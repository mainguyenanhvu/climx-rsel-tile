"""Pattern ERF-Mahalanobis Analogs (PEM) for ClimX.
Extends v6 analog_predict by selecting analogs using Mahalanobis distance on 6D ERF vector
[ERF_CO2, ERF_CH4, ERF_N2O, ERF_CFC, ERF_CF2CL2, ERF_SO2] instead of 1D GMST distance.
"""
import os
import sys
import argparse
import numpy as np
import torch
from scipy.linalg import pinvh

# Use v6 environment
ROOT = os.environ.get('CLIMX_ROOT', os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + '/arsen_v5')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import v6 emu for base functionality
from arsen_v6 import emu as v6emu
from arsen_v6 import gidx
import gm

DEV = os.environ.get('CLIMX_DEV', 'cuda')
DOMAIN = os.environ.get('CLIMX_DOMAIN', 'land')
CL = f'{ROOT}/cland' if DOMAIN == 'land' else f'{ROOT}/cocean'
_M = np.load(f'{ROOT}/landmask.npy').reshape(-1)
LAND = np.where(_M >= 0)[0] if DOMAIN == 'land' else np.where(_M < 0)[0]
C = len(LAND)
VARS = ['tas', 'tasmax', 'tasmin', 'pr']

# ERF columns in pergas mode: [lnCO2, dsqrtCH4, dsqrtN2O, dCFC11eq, dCFC12, SO2, BC, OM]
# We use first 6: [ERF_CO2, ERF_CH4, ERF_N2O, ERF_CFC, ERF_CF2CL2, ERF_SO2]
ERF_COLS = 6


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


def compute_erf_vector(f_raw):
    """
    Compute 6D ERF vector from raw forcing.
    f_raw columns: [CO2, CH4, N2O, CFC11eq, CF2CL2, SO2, SO4_PR, BC_AX, BC_N, OM_NI]
    ERF_MODE='pergas' gives: ln(CO2/CO2_0), dsqrt CH4, dsqrt N2O, dCFC11eq, dCFC12, SO2, BC, OM (8 cols)
    We return first 6 columns.
    """
    erf_cols = gm.erf(f_raw)  # (nyears, 8) in pergas mode
    return erf_cols[:, :ERF_COLS]


def build_erf_matrix(train_scenarios):
    """Build ERF matrix for all training pool years (hist + train SSPs)."""
    erf_list = []
    year_info = []  # (scenario, year_index, absolute_year)
    
    # Historical
    fyh, fh = v6emu.forcing('hist')
    erf_h = compute_erf_vector(fh)
    for i, y in enumerate(fyh):
        if y >= 1933:  # same hist_from as v6
            erf_list.append(erf_h[i])
            year_info.append(('hist', i, int(y)))
    
    # Training SSPs
    for sc in train_scenarios:
        fy, f = v6emu.forcing(sc)
        erf_s = compute_erf_vector(f)
        for i, y in enumerate(fy):
            erf_list.append(erf_s[i])
            year_info.append((sc, i, int(y)))
    
    erf_matrix = np.stack(erf_list, axis=0)  # (N_pool, 6)
    return erf_matrix, year_info


def compute_mahalanobis_distances(target_erf, pool_erf, cov_reg=1e-3):
    """
    Compute Mahalanobis distances from target_erf to each pool_erf.
    target_erf: (86, 6) - ERF for each target year
    pool_erf: (N_pool, 6) - ERF for each pool year
    Returns: (86, N_pool) distance matrix
    """
    # Regularized covariance from pool
    cov = np.cov(pool_erf, rowvar=False) + cov_reg * np.eye(ERF_COLS)
    inv_cov = pinvh(cov)
    
    diff = pool_erf[None, :, :] - target_erf[:, None, :]  # (86, N_pool, 6)
    # Mahalanobis: sqrt(diff @ inv_cov @ diff.T) but vectorized
    dist = np.sqrt(np.einsum('ijk,kl,ijl->ij', diff, inv_cov, diff))
    return dist


def pem_predict(target, train, K=45, log=False):
    """
    PEM prediction: select K nearest analogs by Mahalanobis distance on 6D ERF vector.
    Rest same as v6 (pattern scaling, QDM, indices).
    """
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
    EX, EP = v6emu.fit_extra(train, FC, 'so2')
    extra = cfg.get('extra', 0.5)
    EXn = {v: a * extra for v, a in EX.items()}
    EPn = {v: torch.tensor(a * extra, device=DEV) for v, a in EP.items()}
    
    # Fit GMST (for pattern scaling)
    if cfg.get('gmodel', 'erf') == 'erf':
        G, _ = gm.fit_predict(train, taus=(5.0, 200.0), cols=(0, 1))
    else:
        G = v6emu.fit_gmst(train, cfg.get('alpha', 10.0))
    
    Gt = G[target][:86]
    if 'Gt_override' in cfg:
        Gt = np.asarray(cfg['Gt_override'])[:86]
    
    # Fit quantiles for QDM
    QF = v6emu.fit_quant(train, FC, tuple(cfg.get('qdm', ('pr',))), linear=cfg.get('qlinear', False)) if cfg.get('qdm') else {}
    
    # Thresholds for indices
    thr = v6emu.thresholds()
    
    # Build pool
    pool = v6emu.Pool(['hist'] + train)
    
    # Build ERF matrix for pool
    if log:
        print('Building ERF matrix for pool...', flush=True)
    pool_erf, year_info = build_erf_matrix(train)
    N_pool = len(pool_erf)
    if log:
        print(f'Pool size: {N_pool}', flush=True)
    
    # Build ERF for target years
    fy_t, f_t = v6emu.forcing(target)
    target_erf = compute_erf_vector(f_t)  # (nyears_target, 6)
    # We need first 86 years (2015-2100)
    target_erf = target_erf[:86]
    
    # Compute Mahalanobis distances
    if log:
        print('Computing Mahalanobis distances...', flush=True)
    dist = compute_mahalanobis_distances(target_erf, pool_erf)
    
    # Select K nearest for each target year
    if log:
        print(f'Selecting K={K} nearest analogs per target year...', flush=True)
    
    # Pre-convert pattern tensors
    PT_torch = {v: {k: torch.from_numpy(a).to(DEV) for k, a in PT[v].items()} for v in VARS}
    
    # Correction for centering
    center = cfg.get('center', 0)
    correction = {}
    if center:
        mst = {v: {k: np.load(f'{CL}/{k}_{v}_stats.npz')['mean'] for k in ['hist'] + train} for v in VARS if v != 'pr'}
        LT = v6emu.fit_lti_level(target, train, G) if hasattr(v6emu, 'LTI_LEVEL') and v6emu.LTI_LEVEL else None
    
    out = {k: np.zeros((86, C), dtype='f4') for k in gidx.INDEX}
    
    prcap = cfg.get('prcap', (0.5, 2.0))
    t_shrink = cfg.get('t_shrink', 1.0)
    pr_shrink = cfg.get('pr_shrink', 1.0)
    qstrength = cfg.get('qstrength', 1.0)
    qlinear = cfg.get('qlinear', False)
    var_scale = cfg.get('var_scale', True)
    quadratic = cfg.get('quadratic', 0.0)
    same_w = cfg.get('same_w', lambda i: 0.0)
    
    for i in range(86):
        gt = float(Gt[i])
        
        # Get K nearest pool indices
        idx = np.argpartition(dist[i], K)[:K]
        idx = idx[np.argsort(dist[i][idx])]
        
        year_sum = {k: np.zeros(C, dtype='f8') for k in gidx.INDEX}
        
        for j, pool_idx in enumerate(idx):
            sc, yi, y = year_info[pool_idx]
            
            # Weight from same_w (v6 uses 0.6 * exp(-i/1.5) for i-th member)
            w = 1.0 / K
            if j == 0:
                w += same_w(i)
            
            # Get pool year's GMST
            gs_pool = v6emu.gmst(sc)[yi]
            dG = gt - gs_pool
            
            fld = {}
            for v in VARS:
                mu = PT_torch[v]['a'] + PT_torch[v]['b'] * gt
                if quadratic:
                    mu = mu + PT_torch[v]['c'] * (gt - 288.0)**2
                if extra:
                    mu = mu + EPn[v] * float(EX[sc][yi])
                
                r = torch.exp(PT_torch[v]['bs'] * dG)
                
                x = pool.get(sc, y, v, 365, prev=4 if v == 'pr' else 0)
                
                if v == 'pr' and 'pr' in QF:
                    xp = x[4:]
                    y_qdm = v6emu.qdm_pr(xp, *QF['pr'], gs_pool, gt, linear=qlinear, strength=qstrength)
                    x = torch.cat([x[:4] * (y_qdm[-4:] / xp[-4:].clamp(min=1e-6)).clamp(0, 10), y_qdm], 0)
                elif v != 'pr' and v in QF:
                    mu_s = PT_torch[v]['a'] + PT_torch[v]['b'] * gs_pool
                    x = mu_s + (mu - mu_s) + v6emu.qdm_t(x - mu_s, *QF[v], gs_pool, gt)
                elif v == 'pr':
                    f = torch.exp((mu - PT_torch[v]['a'] - PT_torch[v]['b'] * gs_pool) * pr_shrink).clamp(*prcap)
                    f = torch.cat([f[-4:], f], 0)
                    x = x * f
                else:
                    if var_scale:
                        shift = mu - (PT_torch[v]['a'] + PT_torch[v]['b'] * gs_pool)
                        if quadratic:
                            shift = shift + PT_torch[v]['c'] * (gt**2 - gs_pool**2)
                        if extra:
                            shift = shift + EPn[v] * (float(EX[target][i]) - float(EX[sc][yi]))
                        x = mu + shift * t_shrink + (x - mu) * r
                    else:
                        x = x + (mu - (PT_torch[v]['a'] + PT_torch[v]['b'] * gs_pool))
                    
                    if center:
                        x = x - torch.tensor(mst[v][target][LAND], device=DEV) * center
                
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


def run_pem(target, train, **cfg):
    """Main entry point matching v6 run signature."""
    return pem_predict(target, train, cfg.get('K', 45), cfg.get('log', False))


def main():
    parser = argparse.ArgumentParser(description='PEM ClimX emulator')
    parser.add_argument('--target', default='ssp245', help='Target scenario')
    parser.add_argument('--train', nargs='+', default=['ssp126', 'ssp370', 'ssp585'], help='Training scenarios')
    parser.add_argument('--K', type=int, default=45, help='Number of analogs')
    parser.add_argument('--output', default=None, help='Output .npz path')
    parser.add_argument('--log', action='store_true', help='Verbose logging')
    args = parser.parse_args()
    
    pred, Gt = run_pem(args.target, args.train, K=args.K, log=args.log)
    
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
