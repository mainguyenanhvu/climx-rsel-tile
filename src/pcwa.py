"""Pattern-Correlation-Weighted Analogs (PCWA) for ClimX.
Extends v6 analog_predict by weighting K nearest analogs by spatial pattern correlation
with the target year's expected forced pattern from pattern-scaled correction.
"""
import os
import sys
import argparse
import numpy as np
import torch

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
    """Compute 1961-1990 climatology for a variable over land cells."""
    hist_data = np.load(f'{CL}/hist_{var}.npy', mmap_mode='r')
    s = (1961 - 1932) * 365
    e = (1991 - 1932) * 365
    clim = hist_data[s:e, LAND].mean(axis=0).astype('f4')  # (C,)
    return clim


def pattern_correlation_weighted_predict(target, train, K=160, log=False):
    """
    PCWA prediction: weight K nearest analogs by spatial pattern correlation
    with target's expected forced pattern.
    """
    import gm
    import time
    
    t0 = time.time()
    
    # Get v6 configuration
    cfg = v6emu.v6_cfg(target, train)
    K = cfg.get('K', K)
    
    # Use forc_components like v6 does for pat_g='forc1'
    FC = v6emu.forc_components(train)
    
    # Fit patterns (same as v6 with pat_g='forc1')
    PT = v6emu.fit_patterns(train, gfun=lambda k: FC[k].sum(1), sp_t=0.0, sp_p=0.0)
    
    # Fit extra (SO2 orthogonalized)
    EX, EP = v6emu.fit_extra(train, FC, kind=cfg.get('extra_kind', 'so2'))
    extra = cfg.get('extra', 0.0)
    
    # Fit quantiles for QDM
    QF = v6emu.fit_quant(train, FC, vars_=cfg.get('qdm', ('pr',)), linear=cfg.get('qlinear', False))
    
    # Thresholds
    thr = v6emu.thresholds()
    
    # GMST predictions
    Gt = cfg['Gt_override'] if 'Gt_override' in cfg else gm.fit_predict(train)[0][target]
    
    # Compute 1961-1990 climatology for temperature variables
    clim_tas = compute_climatology('tas')
    clim_tasmax = compute_climatology('tasmax')
    clim_tasmin = compute_climatology('tasmin')
    
    # Build pool of training years
    pool_keys = ['hist'] + train
    pool = v6emu.Pool(pool_keys)
    
    # Pre-compute pool year GMSTs and indices for analog selection
    # Use the same GMST as v6 for analog selection (forc1 sum)
    pool_gmst = []
    pool_indices = []  # (scenario, year_idx_in_scenario)
    for k in pool_keys:
        gs = FC[k].sum(1)  # This is the GMST predictor used in v6
        for i in range(len(gs)):
            pool_gmst.append(gs[i])
            pool_indices.append((k, i))
    pool_gmst = np.array(pool_gmst)
    
    # Pre-compute anomaly patterns for all pool years (temperature vars only)
    if log:
        print(f"Pre-computing anomaly patterns for {len(pool_indices)} pool years...", flush=True)
    
    pool_anomalies_tas = []
    pool_anomalies_tasmax = []
    pool_anomalies_tasmin = []
    
    # Convert climatology to Kelvin tensors
    clim_tas_k = torch.from_numpy(clim_tas + 273.15).float().to(DEV)
    clim_tasmax_k = torch.from_numpy(clim_tasmax + 273.15).float().to(DEV)
    clim_tasmin_k = torch.from_numpy(clim_tasmin + 273.15).float().to(DEV)
    
    for (sc, yi) in pool_indices:
        # Get daily data for this year
        tas = pool.get(sc, yi, 'tas', n=365, prev=0)  # (365, C) in Kelvin
        tasmax = pool.get(sc, yi, 'tasmax', n=365, prev=0)
        tasmin = pool.get(sc, yi, 'tasmin', n=365, prev=0)
        
        # Anomaly = daily - climatology (broadcast)
        anom_tas = (tas - clim_tas_k[None, :]).cpu().numpy()
        anom_tasmax = (tasmax - clim_tasmax_k[None, :]).cpu().numpy()
        anom_tasmin = (tasmin - clim_tasmin_k[None, :]).cpu().numpy()
        
        pool_anomalies_tas.append(anom_tas)
        pool_anomalies_tasmax.append(anom_tasmax)
        pool_anomalies_tasmin.append(anom_tasmin)
    
    pool_anomalies_tas = np.stack(pool_anomalies_tas)  # (N_pool, 365, C)
    pool_anomalies_tasmax = np.stack(pool_anomalies_tasmax)
    pool_anomalies_tasmin = np.stack(pool_anomalies_tasmin)
    
    # Pre-compute forced response patterns for temperature variables
    # PT[v]['b'] is (365, C) - pattern per degree GMT
    pat_tas = PT['tas']['b']  # (365, C)
    pat_tasmax = PT['tasmax']['b']
    pat_tasmin = PT['tasmin']['b']
    
    # Output accumulator
    out = {k: np.zeros((86, C), dtype='f8') for k in gidx.INDEX}
    
    # For each target year
    for i in range(86):
        # Target GMST for analog selection (use forc1 like v6)
        gs = float(FC[target].sum(1)[i])
        gt = float(Gt[i])
        dG = gt - gs
        
        # Target's expected forced pattern (anomaly from pattern scaling)
        forced_pat_tas = pat_tas * dG
        forced_pat_tasmax = pat_tasmax * dG
        forced_pat_tasmin = pat_tasmin * dG
        
        # Select K nearest analogs by GMST distance
        dist = np.abs(pool_gmst - gs)
        idx = np.argsort(dist)[:K]
        
        # Compute pattern correlation weights
        weights = np.zeros(K, dtype='f8')
        for j, pidx in enumerate(idx):
            # Cosine similarity over land cells, averaged over 3 temp vars
            anom_tas = pool_anomalies_tas[pidx].mean(axis=0)  # (C,)
            anom_tasmax = pool_anomalies_tasmax[pidx].mean(axis=0)
            anom_tasmin = pool_anomalies_tasmin[pidx].mean(axis=0)
            
            forced_tas = forced_pat_tas.mean(axis=0)
            forced_tasmax = forced_pat_tasmax.mean(axis=0)
            forced_tasmin = forced_pat_tasmin.mean(axis=0)
            
            # Cosine similarity
            def cos_sim(a, b):
                na = np.linalg.norm(a)
                nb = np.linalg.norm(b)
                if na == 0 or nb == 0:
                    return 0.0
                return np.dot(a, b) / (na * nb)
            
            w = (cos_sim(anom_tas, forced_tas) + 
                 cos_sim(anom_tasmax, forced_tasmax) + 
                 cos_sim(anom_tasmin, forced_tasmin)) / 3.0
            
            # Shift to positive (cosine can be negative)
            weights[j] = max(w, 0.0) + 1e-6
        
        # Normalize weights
        weights = weights / weights.sum()
        
        # Now run v6 prediction for these K analogs with custom weights
        Kc = K
        
        # Get correction for centering
        correction = {}
        if cfg.get('center', 0) > 0:
            center = cfg['center']
            for v in ['tas', 'tasmax', 'tasmin']:
                mu = PT[v]['a'] + PT[v]['b'] * gs
                correction[v] = center * (mu - mu.mean())
        
        # QDM params
        qdm_vars = cfg.get('qdm', ('pr',))
        qlinear = cfg.get('qlinear', False)
        t_shrink = cfg.get('t_shrink', 1.0)
        var_scale = True
        prcap = (0.01, 100.0)
        pr_shrink = 1.0
        
        year_sum = {k: np.zeros(C, dtype='f8') for k in gidx.INDEX}
        
        for j, pidx in enumerate(idx):
            sc, yi = pool_indices[pidx]
            w = weights[j]
            
            # Get data for this analog year
            fld = {}
            for v in VARS:
                x = pool.get(sc, yi, v, n=365, prev=4)
                
                if v == 'pr':
                    x = x * 86400.0
                
                if v == 'pr' and v in qdm_vars:
                    # QDM for pr
                    a, b = QF[v]
                    x = v6emu.qdm_pr(x, a, b, gs, gt, linear=qlinear)
                elif v != 'pr':
                    # Temperature shift
                    if var_scale:
                        mu = PT[v]['a'] + PT[v]['b'] * gs
                        if 'c' in PT[v]:  # quadratic
                            mu = mu + PT[v]['c'] * (gs - 288.0)**2
                        if extra:
                            mu = mu + EP[v] * float(EX[sc][yi])
                        r = torch.exp(PT[v]['bs'] * dG)
                        shift = (PT[v]['a'] + PT[v]['b'] * gt) - mu
                        if 'c' in PT[v]:
                            shift = shift + PT[v]['c'] * (gt - 288.0)**2
                        if extra:
                            shift = shift + EP[v] * float(EX[sc][yi])
                        x = mu + shift * t_shrink + (x - mu) * r
                    else:
                        x = x + (PT[v]['a'] + PT[v]['b'] * gt) - (PT[v]['a'] + PT[v]['b'] * gs)
                    
                    if cfg.get('center', 0) > 0:
                        x = x - correction[v]
                
                fld[v] = x
            
            # Compute indices
            tas = fld['tas']
            tx = torch.maximum(fld['tasmax'], tas)
            tn = torch.minimum(fld['tasmin'], tas)
            pr = fld['pr']
            
            prev = pr[:, :4] if i > 0 else None
            o = gidx.compute(tx[:, :365], tn[:, :365], tas[:, :365], pr[:, 4:369], thr, prev)
            
            for kk in gidx.INDEX:
                year_sum[kk] += o[kk].double().cpu().numpy() * w
        
        for kk in gidx.INDEX:
            out[kk][i] = year_sum[kk].astype('f4')
        
        if log and i % 20 == 0:
            print(f'  year {i}/86 done', flush=True)
    
    if log:
        print(f'Total time: {time.time() - t0:.1f}s', flush=True)
    
    return out, Gt


def run_pcwa(target, train, **cfg):
    """Main entry point matching v6 run signature."""
    return pattern_correlation_weighted_predict(target, train, cfg.get('K', 160), cfg.get('log', False))


def main():
    parser = argparse.ArgumentParser(description='PCWA ClimX emulator')
    parser.add_argument('--target', default='ssp245', help='Target scenario')
    parser.add_argument('--train', nargs='+', default=['ssp126', 'ssp370', 'ssp585'], help='Training scenarios')
    parser.add_argument('--K', type=int, default=160, help='Number of analogs')
    parser.add_argument('--output', default=None, help='Output .npz path')
    parser.add_argument('--log', action='store_true', help='Verbose logging')
    args = parser.parse_args()
    
    pred, Gt = run_pcwa(args.target, args.train, K=args.K, log=args.log)
    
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
