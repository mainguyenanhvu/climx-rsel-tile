import numpy as np
COUNTS = ["SU", "TR", "FD", "ID", "GSL", "WSDI", "CSDI", "CDD", "CWD", "R10mm"]
def smoother(T, sig, deg=1):
    t = np.arange(T, dtype=float); S = np.zeros((T, T))
    for i in range(T):
        w = np.exp(-0.5 * ((t - i) / sig) ** 2); x = (t - i) / T
        X = np.stack([x ** d for d in range(deg + 1)], 1); A = X.T @ (w[:, None] * X)
        S[i] = np.linalg.solve(A, X.T * w)[0]
    return S
def smooth_series(S, a, count):
    """a (T, ...) float; count=True rescales the 364-day final year (2100) to 365 days around the smoothing."""
    T = a.shape[0]; b = a.astype(np.float64).copy()
    if count: b[-1] *= 365.0 / 364.0
    o = (S @ b.reshape(T, -1)).reshape(a.shape)
    if count: o[-1] *= 364.0 / 365.0
    return o
