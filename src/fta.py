"""Forcing-Trajectory Analogs (FTA) for ClimX.
Selects K=45 nearest analogs using Euclidean distance on a 5-year forcing trajectory vector
(5 years x 6 ERF components = 30D vector) [GMT, ERF_CO2, ERF_CH4, ERF_N2O, ERF_CFC, SO2].
"""
import os
import sys
import argparse
import time
import numpy as np
import torch

ROOT = os.environ.get('CLIMX_ROOT', os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + '/arsen_v5')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from arsen_v6 import emu as v6emu
from arsen_v6 import gidx
import gm

DEV = os.environ.get('CLIMX_DEV', 'cuda')
DOMAIN = os.environ.get('CLIMX_DOMAIN', 'land')
_M = np.load(f'{ROOT}/landmask.npy').reshape(-1)
LAND = np.where(_M >= 0)[0] if DOMAIN == 'land' else np.where(_M < 0)[0]
C = len(LAND)
VARS = ['tas', 'tasmax', 'tasmin', 'pr']

ERF_COLS = 6
WINDOW = 5  # 5-year trajectory window: [t-2, t-1, t, t+1, t+2]


def compute_erf_vector(f_raw):
    """Compute 6D ERF vector from raw forcing."""
    erf_cols = gm.erf(f_raw)  # (nyears, 8) in pergas mode
    return erf_cols[:, :ERF_COLS]


def erf_to_trajectory(erf_matrix, window=WINDOW):
    """
    Convert (N, 6) ERF matrix to (N, 30) trajectory matrix.
    Pads edges with edge values for t-2 < 0 or t+2 >= N.
    """
    half = window // 2
    padded = np.pad(erf_matrix, ((half, half), (0, 0)), mode='edge')
    N = len(erf_matrix)
    trajectories = np.zeros((N, window * ERF_COLS), dtype=np.float32)
    for i in range(N):
        trajectories[i] = padded[i : i + window].reshape(-1)
    return trajectories


def build_trajectory_matrix(train_scenarios):
    """Build 30D trajectory matrix for all training pool years (hist + train SSPs)."""
    traj_list = []
    year_info = []  # (scenario, year_index, absolute_year)
    
    # Historical
    fyh, fh = v6emu.forcing('hist')
    erf_h = compute_erf_vector(fh)
    traj_h = erf_to_trajectory(erf_h)
    for i, y in enumerate(fyh):
        if y >= 1933:  # match hist_from in v6
            traj_list.append(traj_h[i])
            year_info.append(('hist', i, int(y)))
    
    # Training SSPs
    for sc in train_scenarios:
        fy, f = v6emu.forcing(sc)
        erf_s = compute_erf_vector(f)
        traj_s = erf_to_trajectory(erf_s)
        for i, y in enumerate(fy):
            traj_list.append(traj_s[i])
            year_info.append((sc, i, int(y)))
    
    traj_matrix = np.stack(traj_list, axis=0)  # (N_pool, 30)
    return traj_matrix, year_info


def compute_trajectory_distances(target_traj, pool_traj):
    """
    Compute Euclidean distance from target_traj (N_target, 30) to pool_traj (N_pool, 30).
    Returns: (N_target, N_pool)
    """
    diff = pool_traj[None, :, :] - target_traj[:, None, :]  # (N_target, N_pool, 30)
    dist = np.sqrt(np.mean(diff ** 2, axis=-1))  # RMS distance over trajectory vector
    return dist


def fta_predict(target, train, K=45, log=False):
    """
    FTA prediction: select K nearest analogs by 5-year forcing trajectory distance.
    Rest same as v6.
    """
    t0 = time.time()
    
    cfg = v6emu.v6_cfg(target, train)
    K = cfg.get('K', K)
    
    FC = v6emu.forc_components(train)
    PT = v6emu.fit_patterns(train, gfun=lambda k: FC[k].sum(1), sp_t=0.0, sp_p=0.0)
    
    EX, EP = v6emu.fit_extra(train, FC, 'so2')
    extra = cfg.get('extra', 0.5)
    EPn = {v: torch.tensor(a * extra, device=DEV) for v, a in EP.items()}
    
    if cfg.get('gmodel', 'erf') == 'erf':
        G, _ = gm.fit_predict(train, taus=(5.0, 200.0), cols=(0, 1))
    else:
        G = v6emu.fit_gmst(train, cfg.get('alpha', 10.0))
    
    Gt = G[target][:86]
    if 'Gt_override' in cfg:
        Gt = np.asarray(cfg['Gt_override'])[:86]
    
    QF = v6emu.fit_quant(train, FC, tuple(cfg.get('qdm', ('pr',))), linear=cfg.get('qlinear', False)) if cfg.get('qdm') else {}
    thr = v6emu.thresholds()
    pool = v6emu.Pool(['hist'] + train)
    
    if log:
        print('Building trajectory matrix for pool...', flush=True)
    pool_traj, year_info = build_trajectory_matrix(train)
    
    fy_t, f_t = v6emu.forcing(target)
    erf_t = compute_erf_vector(f_t)[:86]
    target_traj = erf_to_trajectory(erf_t)
    
    dist = compute_trajectory_distances(target_traj, pool_traj)
    
    PT_torch = {v: {k: torch.tensor(PT[v][k], device=DEV) for k in PT[v]} for v in PT}
    center = cfg.get('center', 0.5)
    
    if center:
        mst = v6emu.monthly_spatial_trends(train, FC)
    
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
        
        idx = np.argpartition(dist[i], K)[:K]
        idx = idx[np.argsort(dist[i][idx])]
        
        year_sum = {k: np.zeros(C, dtype='f8') for k in gidx.INDEX}
        
        for j, pool_idx in enumerate(idx):
            sc, yi, y = year_info[pool_idx]
            w = 1.0 / K
            if j == 0:
                w += same_w(i)
            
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


def run_fta(target, train, **cfg):
    return fta_predict(target, train, cfg.get('K', 45), cfg.get('log', False))


def main():
    parser = argparse.ArgumentParser(description='FTA ClimX emulator')
    parser.add_argument('--target', default='ssp245', help='Target scenario')
    parser.add_argument('--train', nargs='+', default=['ssp126', 'ssp370', 'ssp585'], help='Training scenarios')
    parser.add_argument('--K', type=int, default=45, help='Number of analogs')
    parser.add_argument('--output', default=None, help='Output .npz path')
    parser.add_argument('--log', action='store_true', help='Verbose logging')
    args = parser.parse_args()
    
    pred, Gt = run_fta(args.target, args.train, K=args.K, log=args.log)
    
    if args.output:
        np.savez(args.output, Gt=Gt, **pred)
        print(f"Saved to {args.output}")
    
    for k in ['TXx', 'TNn', 'SU', 'FD', 'ID', 'TR', 'GSL', 'WSDI', 'CSDI', 'Rx5day', 'CDD', 'CWD', 'R95p', 'SDII', 'R10mm']:
        if k in pred:
            arr = pred[k]
            print(f"  {k}: mean={arr.mean():.4f}, std={arr.std():.4f}")


if __name__ == '__main__':
    main()
