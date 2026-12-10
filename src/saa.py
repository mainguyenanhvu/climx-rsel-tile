"""Spatially-Adaptive Analogs (SAA) for ClimX.
Partitions the domain into climate zones (k-means on 30-year climatology of tas/pr)
and selects analogs independently per zone with zone-specific K.
"""
import os
import sys
import argparse
import numpy as np
import torch
from sklearn.cluster import KMeans

# Use v6 environment
ROOT = os.environ.get('CLIMX_ROOT', os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + '/arsen_v5')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import v6 emu for base functionality
from arsen_v6 import emu as v6emu
from arsen_v6 import gidx

DEV = os.environ.get('CLIMX_DEV', 'cuda')
DOMAIN = os.environ.get('CLIMX_DOMAIN', 'land')
CL = f'{ROOT}/cland' if DOMAIN == 'land' else f'{ROOT}/cocean'
_M = np.load(f'{ROOT}/landmask.npy').reshape(-1)
LAND = np.where(_M >= 0)[0] if DOMAIN == 'land' else np.where(_M < 0)[0]
C = len(LAND)
VARS = ['tas', 'tasmax', 'tasmin', 'pr']
SEAS = [(0, 90), (90, 181), (181, 273), (273, 365)]

# Zone configuration
N_ZONES = 8
ZONE_CACHE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/cache/zones_land.npz' if DOMAIN == 'land' else f'{ROOT}/v3/zones_ocean.npz'


def month_to_day(a):
    """(12, C) -> (365, C) periodic linear interpolation between mid-months."""
    LEN = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    MID = np.cumsum(LEN) - LEN / 2
    x = np.r_[MID[-1] - 365, MID, MID[0] + 365]
    xx = np.arange(365) + .5
    j = np.searchsorted(x, xx) - 1
    w = (xx - x[j]) / (x[j + 1] - x[j])
    aa = np.concatenate([a[-1:], a, a[:1]], 0)
    return (aa[j] * (1 - w[:, None]) + aa[j + 1] * w[:, None]).astype('f4')


def compute_climatology(var):
    """Compute 1961-1990 climatology for a variable over land cells (from stats file)."""
    # Stats file: (83 years, 12 months, C) for 1932-2014
    # 1961-1990 -> indices 29:59 (30 years)
    stats = np.load(f'{CL}/hist_{var}_stats.npz')
    monthly_mean = stats['mean']  # (83, 12, C)
    clim = monthly_mean[29:59].mean(axis=(0, 1)).astype('f4')  # (C,)
    if var == 'pr':
        clim = clim * 86400.0  # convert to mm/day
    return clim


def compute_zones():
    """Compute climate zones via k-means on 30-year climatology of tas and pr."""
    if os.path.exists(ZONE_CACHE):
        z = np.load(ZONE_CACHE)
        return z['zone_id'], z['zone_centers']
    
    # Load 1961-1990 climatology for tas and pr (from stats file)
    tas_clim = compute_climatology('tas')  # (C,)
    pr_clim = compute_climatology('pr')    # (C,) already in mm/day
    
    # Standardize features
    features = np.stack([tas_clim, pr_clim], axis=1)  # (C, 2)
    features = (features - features.mean(0)) / (features.std(0) + 1e-8)
    
    # K-means clustering
    kmeans = KMeans(n_clusters=N_ZONES, random_state=42, n_init=10)
    zone_id = kmeans.fit_predict(features)  # (C,)
    zone_centers = kmeans.cluster_centers_  # (N_ZONES, 2)
    
    # Save cache
    os.makedirs(os.path.dirname(ZONE_CACHE), exist_ok=True)
    np.savez(ZONE_CACHE, zone_id=zone_id, zone_centers=zone_centers)
    
    return zone_id, zone_centers


def compute_zone_gmt(zone_id, var='tas'):
    """Compute zone-level annual GMST for all candidate years.
    Returns dict: scenario -> (n_years, N_ZONES) zone GMST.
    Uses cland files (already land-subsetted).
    """
    keys = ['hist'] + ['ssp126', 'ssp370', 'ssp585']
    zone_gmt = {}
    
    for k in keys:
        data = np.load(f'{CL}/{k}_{var}.npy', mmap_mode='r')
        n_years = data.shape[0] // 365
        zgmt = np.zeros((n_years, N_ZONES), dtype='f4')
        for z in range(N_ZONES):
            mask = (zone_id == z)
            if mask.any():
                zgmt[:, z] = data[:n_years*365].reshape(n_years, 365, -1)[:, :, mask].mean(axis=(1, 2))
        zone_gmt[k] = zgmt
    
    return zone_gmt


def spatially_adaptive_predict(target, train, K=160, log=False):
    """
    SAA prediction: partition into zones, select analogs independently per zone
    with zone-specific K, then combine.
    """
    import time
    
    t0 = time.time()
    
    # Get v6 configuration
    cfg = v6emu.v6_cfg(target, train)
    K = cfg.get('K', K)
    
    # Compute zones
    zone_id, zone_centers = compute_zones()
    zone_sizes = np.bincount(zone_id, minlength=N_ZONES)
    
    # Zone-specific K allocation
    total_cells = zone_sizes.sum()
    K_z = np.maximum(20, (K * np.sqrt(zone_sizes / total_cells)).astype(int))
    K_z = np.minimum(K_z, K)  # Cap at global K
    if log:
        print(f"Zone sizes: {zone_sizes}, K_z: {K_z}, sum K_z: {K_z.sum()}", flush=True)
    
    # Use forc_components like v6 does for pat_g='forc1'
    FC = v6emu.forc_components(train)
    
    # Fit patterns (same as v6 with pat_g='forc1')
    PT = v6emu.fit_patterns(train, gfun=lambda k: FC[k].sum(1), sp_t=0.0, sp_p=0.0)
    
    # Fit extra (SO2 orthogonalized)
    EX, EP = v6emu.fit_extra(train, FC, cfg.get('extra_kind', 'so2'))
    EP = {v: torch.tensor(a * cfg.get('extra', 0.5), device=DEV) for v, a in EP.items()}
    
    # Fit quantiles for QDM
    QF = v6emu.fit_quant(train, FC, vars_=cfg.get('qdm', ('pr',)), linear=cfg.get('qlinear', False))
    
    # Pool
    pool = v6emu.Pool(['hist'] + train)
    
    # Compute zone-level GMST for all candidates
    zone_gmt = compute_zone_gmt(zone_id, 'tas')  # dict: scenario -> (n_years, N_ZONES)
    
    # Build candidate list with zone GMST vectors
    cand = []
    cand_zone_gmt = []  # list of (N_ZONES,) vectors
    for k in ['hist'] + train:
        gs = zone_gmt[k]  # (n_years, N_ZONES)
        yrs = np.arange(v6emu.FIRST[k], v6emu.FIRST[k] + len(gs))
        for j, (y, g_vec) in enumerate(zip(yrs, gs)):
            if k == 'hist' and y < 1933:
                continue
            cand.append((k, int(y), j))
            cand_zone_gmt.append(g_vec)
    
    cand_zone_gmt = np.stack(cand_zone_gmt)  # (n_cand, N_ZONES)
    n_cand = len(cand)
    
    # Target zone GMST
    import gm
    G, _ = gm.fit_predict(train, taus=(5.0, 200.0), cols=(0, 1))
    Gt_global = G[target] + v6emu.shared_resid(train, 1.0) * np.exp(-np.arange(86) / 3.0)
    Gt_global = Gt_global[:86]
    
    # Compute target zone GMST: scale historical zone GMST by global GMST ratio
    hist_zone_gmt = zone_gmt['hist']  # (n_hist_years, N_ZONES)
    hist_global_gmt = hist_zone_gmt.mean(axis=1)  # (n_hist_years,)
    base_global = hist_global_gmt[(1961-1932):(1991-1932)].mean()
    base_zone = hist_zone_gmt[(1961-1932):(1991-1932)].mean(axis=0)  # (N_ZONES,)
    
    # Scale: zone_anomaly = base_zone + (Gt_global - base_global) * (base_zone / base_global)
    Gt_zone = base_zone + (Gt_global[:, None] - base_global) * (base_zone / base_global)  # (86, N_ZONES)
    
    # Center if needed
    center = cfg.get('center', 0.5)
    if center:
        mst = {v: {k: np.load(f'{CL}/{k}_{v}_stats.npz')['mean'] for k in ['hist']+train} for v in VARS if v != 'pr'}
        LT = v6emu.fit_lti_level(target, train, G) if os.environ.get('CLIMX_LTI_LEVEL', '') == '1' else None
    
    thr = v6emu.thresholds()
    rng = np.random.default_rng(0)
    
    out = {k: np.zeros((86, C), 'f4') for k in gidx.INDEX}
    Gt_out = Gt_global
    
    # For each target year
    for i in range(86):
        gt_zone = Gt_zone[i]  # (N_ZONES,)
        gt_global = Gt_global[i]
        
        # Collect predictions per zone
        zone_preds = {k: np.zeros((C,), 'f8') for k in gidx.INDEX}
        
        for z in range(N_ZONES):
            mask = (zone_id == z)
            if not mask.any():
                continue
            zone_cells = np.where(mask)[0]
            n_zone_cells = len(zone_cells)
            
            # Zone-level GMST for candidates and target
            cand_gmt_z = cand_zone_gmt[:, z]  # (n_cand,)
            target_gmt_z = gt_zone[z]
            
            # Distance in this zone
            dist = np.abs(cand_gmt_z - target_gmt_z)
            
            # Select K_z nearest
            kz = K_z[z]
            idx = np.argpartition(dist, kz)[:kz]
            idx = idx[np.argsort(dist[idx])]
            
            # Weight by inverse distance (with floor)
            w = 1.0 / (dist[idx] + 1e-3)
            w = w / w.sum()
            
            # Accumulate weighted predictions for this zone
            year_sum = {kk: np.zeros((n_zone_cells,), 'f8') for kk in gidx.INDEX}
            
            for w_j, (sc, yr, cand_idx) in zip(w, [cand[j] for j in idx]):
                # Get daily weather for this candidate year
                fld = {}
                gs_global = cand_zone_gmt[cand_idx].mean()  # approximate global GMST for this candidate
                dG = gt_global - gs_global
                
                for v in VARS:
                    x = pool.get(sc, yr, v, 365, 4)  # (369, C)
                    x = x[:, mask]  # (369, n_zone_cells)
                    
                    if v in ['tas', 'tasmax', 'tasmin']:
                        mu = PT[v]['a'] + PT[v]['b'] * gt_global
                        mu = mu[mask]  # (n_zone_cells,)
                        shift = PT[v]['b'] * dG
                        if 'c' in PT[v]:
                            mu = mu + PT[v]['c'] * (gt_global - 288.0)**2
                        if cfg.get('extra', 0):
                            shift = shift + EP[v][mask] * float(EX[sc][cand_idx])
                        x = mu + shift * cfg.get('t_shrink', 0.9) + (x - mu) * torch.exp(PT[v]['bs'] * dG)
                    else:
                        # pr: QDM
                        if v in QF:
                            a, b = QF[v]
                            a_z = a[mask]
                            b_z = b[mask]
                            xa = x - x.mean(0, keepdim=True)
                            xa = v6emu.qdm_p(xa, a_z, b_z, gs_global, gt_global)
                            x = x.mean(0, keepdim=True) + xa
                        x = x * cfg.get('pr_shrink', 1.0)
                    
                    if center:
                        x = x - torch.tensor(mst[v][target][mask], device=DEV) * center
                    
                    fld[v] = x
                
                # Compute indices for this zone
                tas = fld['tas']
                tx = torch.maximum(fld['tasmax'], tas)
                tn = torch.minimum(fld['tasmin'], tas)
                pr = fld['pr']
                
                prev = pr[:, :4] if i > 0 else None
                o = gidx.compute(tx[:, :365], tn[:, :365], tas[:, :365], pr[:, 4:369], thr, prev)
                
                for kk in gidx.INDEX:
                    year_sum[kk] += o[kk].double().cpu().numpy() * w_j
            
            # Accumulate to global output
            for kk in gidx.INDEX:
                zone_preds[kk][mask] = year_sum[kk]
        
        # Each cell belongs to exactly one zone, so just assign
        for kk in gidx.INDEX:
            out[kk][i] = zone_preds[kk].astype('f4')
        
        if log and i % 20 == 0:
            print(f'  year {i}/86 done', flush=True)
    
    if log:
        print(f'Total time: {time.time() - t0:.1f}s', flush=True)
    
    return out, Gt_out


def run_saa(target, train, **cfg):
    """Main entry point matching v6 run signature."""
    return spatially_adaptive_predict(target, train, cfg.get('K', 160), cfg.get('log', False))


def main():
    parser = argparse.ArgumentParser(description='SAA ClimX emulator')
    parser.add_argument('--target', default='ssp245', help='Target scenario')
    parser.add_argument('--train', nargs='+', default=['ssp126', 'ssp370', 'ssp585'], help='Training scenarios')
    parser.add_argument('--K', type=int, default=160, help='Number of analogs')
    parser.add_argument('--output', default=None, help='Output .npz path')
    parser.add_argument('--log', action='store_true', help='Verbose logging')
    args = parser.parse_args()
    
    pred, Gt = run_saa(args.target, args.train, K=args.K, log=args.log)
    
    if args.output:
        np.savez(args.output, Gt=Gt, **pred)
        print(f"Saved to {args.output}")
    
    # Print summary
    for k in ['TXx', 'TNn', 'SU', 'FD', 'ID', 'TR', 'GSL', 'WSDI', 'CSDI', 'Rx5day', 'CDD', 'CWD', 'R95p', 'SDII', 'R10mm']:
        if k in pred:
            arr = pred[k]
            print(f"  {k}: mean={arr.mean():.4f}, std={arr.std():.4f}")


if __name__ == '__main__':
    main()
