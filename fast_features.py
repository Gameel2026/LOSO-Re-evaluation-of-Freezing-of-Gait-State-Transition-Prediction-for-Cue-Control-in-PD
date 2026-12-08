import numpy as np
from scipy import signal, stats

from fog_pipeline import EPS, extract_features

def _row_mode(q):
    n, m = q.shape
    s = np.sort(q, axis=1)
    new = np.ones_like(s, dtype=bool)
    new[:, 1:] = s[:, 1:] != s[:, :-1]
    flat_new = new.ravel()
    gid = np.cumsum(flat_new) - 1
    counts = np.bincount(gid)
    vals = s.ravel()[flat_new]
    runs_per_row = new.sum(1)
    row_start = np.r_[0, np.cumsum(runs_per_row)[:-1]]
    row_max = np.maximum.reduceat(counts, row_start)
    row_of_run = np.repeat(np.arange(n), runs_per_row)
    best = counts == row_max[row_of_run]
    first = np.flatnonzero(best)
    _, pick = np.unique(row_of_run[first], return_index=True)
    return vals[first[pick]]

def _axis_features(x, cfg):
    mode = _row_mode(np.round(x / cfg.mode_resolution)) * cfg.mode_resolution
    mean = x.mean(1)
    med = np.median(x, 1)
    st = [mean, med, mode, x.min(1), x.max(1), np.ptp(x, 1),
          stats.hmean(np.abs(x) + EPS, axis=1), x.std(1, ddof=1), x.var(1, ddof=1),
          np.mean(np.abs(x - mean[:, None]), 1), np.mean(np.abs(x - med[:, None]), 1),
          stats.kurtosis(x, axis=1, fisher=False), stats.skew(x, axis=1), np.sqrt(np.mean(x ** 2, 1))]
    f, P = signal.periodogram(x, fs=cfg.fs, nfft=cfg.nfft, window="hann", detrend="constant", axis=1)
    df_ = f[1] - f[0]

    def bp(lo, hi):
        return P[:, (f >= lo) & (f < hi)].sum(1) * df_

    loco, frz = bp(*cfg.loco_band), bp(*cfg.freeze_band)
    tot = P.sum(1, keepdims=True)
    p = P / (tot + EPS)
    mean_f = (f * p).sum(1)
    mag = np.sqrt(P)
    mag = mag / (mag.sum(1, keepdims=True) + EPS)
    centroid = (f * mag).sum(1)
    sd = np.sqrt(((f[None, :] - mean_f[:, None]) ** 2 * p).sum(1)) + EPS
    cs = np.cumsum(P, 1)
    medi = np.minimum(np.argmax(cs >= 0.5 * tot, axis=1), len(f) - 1)
    sp = [loco, frz, frz / (loco + EPS), frz + loco, mean_f, f[medi], centroid,
          ((f[None, :] - mean_f[:, None]) ** 4 * p).sum(1) / sd ** 4,
          -(p * np.log2(p + EPS)).sum(1) / np.log2(P.shape[1]), f[np.argmax(P, 1)]]
    return np.column_stack(st + sp)

def fast_extract(windows, cfg, chunk=20000):
    out = []
    for i in range(0, len(windows), chunk):
        w = windows[i:i + chunk]
        out.append(np.hstack([_axis_features(w[:, :, a], cfg) for a in range(w.shape[2])]))

    return np.nan_to_num(np.vstack(out), nan=0.0, posinf=0.0, neginf=0.0)

def check(windows, cfg):
    ref = extract_features(windows, cfg).to_numpy(float)
    new = fast_extract(windows, cfg)
    bad = ~np.isclose(ref, new, rtol=1e-7, atol=1e-9)
    cols = extract_features(windows[:1], cfg).columns
    return int(bad.sum()), sorted({cols[j] for j in np.flatnonzero(bad.any(0))})
