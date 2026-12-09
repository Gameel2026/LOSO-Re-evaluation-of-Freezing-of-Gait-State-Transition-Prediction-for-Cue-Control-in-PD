import numpy as np
from scipy.stats import norm

import mx3_twente as m3

LEVELS = np.array([0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 0.999])
HGAPS = (0.0, 0.1, 0.2, 0.3)
TIE_SMOOTH, TIE_RAND = 1e-5, 1e-8
GAP_W = m3.GAPS[m3.PRIMARY_GAP]
METRICS = {"coverage_%": ("detected", "episodes", 100.0, 1.0, False),
           "timely_lead1_%": ("timely_lead1", "episodes", 100.0, 1.0, False),
           "cue_on_%": ("on_windows", "windows", 100.0, None, False),
           "false_deliveries_per_h": ("fd", "windows", 1.0, None, True)}

def _index(ev):
    if not hasattr(ev, "_si"):
        ev._si = np.searchsorted(ev.subjects, ev.subj)
        ev._esi = np.searchsorted(ev.subjects, ev.esubj)
        ev._ns = len(ev.subjects)
    return ev._si, ev._esi, ev._ns

def false_deliveries(ev, cue):
    si, _, ns = _index(ev)
    c = ev.deliveries(cue, GAP_W)
    prev = np.r_[False, c[:-1]] & ~ev.first
    rs = c & ~prev
    nr = int(rs.sum())
    if nr == 0:
        return np.zeros(ns)
    rid = np.cumsum(rs) * c
    z = np.bincount(rid[c], weights=ev.zone[c].astype(float), minlength=nr + 1)[1:]
    return np.bincount(si[rs], weights=(z == 0).astype(float), minlength=ns)

def light_counts(ev, cue):
    si, esi, ns = _index(ev)
    c = np.r_[0, np.cumsum(cue)]
    det = (c[ev.ee] - c[ev.es]) > 0
    bk = np.where(ev.back >= 0, cue[np.maximum(ev.back, 0)], False)
    streak = np.cumprod(bk, axis=1).sum(1)
    lead1 = ev.has_pre & bk[:, 0] & (streak >= 2) & (streak <= m3.PRE_W)
    return {"episodes": np.bincount(esi, minlength=ns).astype(float),
            "detected": np.bincount(esi, weights=det.astype(float), minlength=ns),
            "timely_lead1": np.bincount(esi, weights=lead1.astype(float), minlength=ns),
            "on_windows": np.bincount(si, weights=cue.astype(float), minlength=ns),
            "windows": np.bincount(si, minlength=ns).astype(float),
            "fd": false_deliveries(ev, cue)}

def cue_stats(ev, cue):
    prev = np.r_[False, cue[:-1]] & ~ev.first
    runs = int((cue & ~prev).sum())
    return float(cue.mean()), (float(cue.sum()) / runs if runs else 1.0)

def tiebreak(ev, score, u):
    s = np.asarray(score, float)
    cs = np.r_[0.0, np.cumsum(s)]
    i = np.arange(ev.n)
    a = np.maximum(i - m3.CTX + 1, ev.seg_start)
    return s + TIE_SMOOTH * (cs[i + 1] - cs[a]) / (i + 1 - a) + TIE_RAND * u

def cue_at(ev, s, th, g):
    return ev.hyst(s, th, max(th - g, 0.0))

SMOOTH = (1, 2, 4, 8)

def smooth(ev, score, k):
    s = np.asarray(score, float)
    if k == 1:
        return s
    cs = np.r_[0.0, np.cumsum(s)]
    i = np.arange(ev.n)
    a = np.maximum(i - k + 1, ev.seg_start)
    return (cs[i + 1] - cs[a]) / (i + 1 - a)

def relative(ev, score, w):
    s = np.asarray(score, float)
    return 1.0 / (1.0 + np.exp(-4.0 * (s - smooth(ev, s, w))))

def prepare(ev, score, u):
    return {k: tiebreak(ev, smooth(ev, score, k), u) for k in SMOOTH}

def fa_rate(ev, cue):
    return float(false_deliveries(ev, cue).sum() / (ev.n * 0.5 / 3600))

def candidates(ev_tr, S_tr, target, with_fa=True):
    cands = []
    for k, s_tr in S_tr.items():
        vals = np.r_[np.unique(s_tr), np.inf]
        for g in HGAPS:
            lo, hi = 0, len(vals) - 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if cue_at(ev_tr, s_tr, vals[mid], g).mean() > target:
                    lo = mid
                else:
                    hi = mid
            best = None
            for q in (lo, hi):
                cue = cue_at(ev_tr, s_tr, vals[q], g)
                on = float(cue.mean())
                if best is None or abs(on - target) < best[0]:
                    best = (abs(on - target), float(vals[q]), on, cue)
            dist, th, on, cue = best
            cands.append({"smooth": k, "theta_on": th, "gap": g, "oof_cue_on": on, "dist": dist,
                          "oof_timely_lead1_%": float(m3.fast_metrics(ev_tr, cue)["timely_lead1_%"]),
                          "oof_false_deliveries_per_h": fa_rate(ev_tr, cue) if with_fa else np.nan})
    return cands

def select(cands, target, fa_budget=None):
    tol = max(0.005, 0.05 * target)
    ok = [c for c in cands if c["dist"] <= tol]
    if not ok:
        return min(cands, key=lambda c: (c["dist"], c["smooth"], c["gap"]))
    fa = (lambda c: c["oof_false_deliveries_per_h"]) if fa_budget is not None else (lambda c: 0.0)
    rank = lambda c: (round(c["oof_timely_lead1_%"], 9), -fa(c), -c["dist"], -c["smooth"], -c["gap"])
    if fa_budget is None:
        return max(ok, key=rank)
    okf = [c for c in ok if fa(c) <= fa_budget + 1e-9]
    if okf:
        return max(okf, key=rank)
    return min(ok, key=lambda c: (fa(c), -c["oof_timely_lead1_%"], c["dist"]))

def match(ev_tr, S_tr, target, fa_budget=None):
    return select(candidates(ev_tr, S_tr, target, fa_budget is not None), target, fa_budget)

def markov_fast(n, rng, p, L):
    p = float(min(max(p, 1e-4), 0.95))
    L = float(max(L, 1.0, 1.0001 * p / (1 - p)))
    p_off, p_up = 1.0 / L, p / (L * (1 - p))
    out = np.zeros(n + 1, np.int64)
    pos, state = 0, rng.random() < p
    pair = 1.0 / p_off + 1.0 / p_up
    while pos < n:
        k = int((n - pos) / pair * 1.2) + 64
        a, b = rng.geometric(p_off, k), rng.geometric(p_up, k)
        seq = np.empty(2 * k, np.int64)
        seq[0::2], seq[1::2] = (a, b) if state else (b, a)
        ends = pos + np.cumsum(seq)
        starts = ends - seq
        on = slice(0, None, 2) if state else slice(1, None, 2)
        s, e = np.minimum(starts[on], n), np.minimum(ends[on], n)
        np.add.at(out, s, 1)
        np.add.at(out, e, -1)
        pos = int(ends[-1])
    return np.cumsum(out)[:-1] > 0

def bca_levels(num, den, scale, floor, hours, rng, n_boot, levels, idx=None):
    num, den = np.asarray(num, float), np.asarray(den, float)
    n = len(num)

    def stat(sn, sd):
        if hours:
            return sn / (sd * 0.5 / 3600)
        sd = np.maximum(sd, floor) if floor is not None else sd
        return scale * sn / sd
    theta = float(stat(num.sum(), den.sum()))
    if idx is None:
        idx = rng.integers(0, n, (n_boot, n))
    boots = stat(num[idx].sum(1), den[idx].sum(1))
    jack = stat(num.sum() - num, den.sum() - den)
    z0 = norm.ppf(np.clip((boots < theta).mean() + 0.5 * (boots == theta).mean(), 1e-6, 1 - 1e-6))
    d = jack.mean() - jack
    acc = (d ** 3).sum() / (6 * ((d ** 2).sum() ** 1.5) + 1e-12)
    levels = np.atleast_1d(np.asarray(levels, float))
    out = []
    for q in ((1 - levels) / 2, (1 + levels) / 2):
        z = norm.ppf(q)
        a2 = norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z)))
        out.append(np.quantile(boots, np.clip(a2, 0, 1)))
    return theta, out[0], out[1]

def _parts(cnt, metric, other=None):
    k, dk, scale, floor, hours = METRICS[metric]
    num = cnt[k] if other is None else cnt[k] - other[k]
    return num, cnt[dk], scale, floor, hours

def calibrate(ev, params, items, rng, reps=400, n_boot=2000):
    rec = {key: {"lo": [], "hi": [], "num": 0.0, "den": 0.0} for key, *_ in items}
    for r in range(2 * reps):
        cnt = {nm: light_counts(ev, markov_fast(ev.n, rng, *pl)) for nm, pl in params.items()}
        idx = rng.integers(0, ev._ns, (n_boot, ev._ns))
        for key, a, b, metric in items:
            num, den, scale, floor, hours = _parts(cnt[a], metric, None if b is None else cnt[b])
            _, lo, hi = bca_levels(num, den, scale, floor, hours, rng, n_boot, LEVELS, idx)
            rec[key]["lo"].append(lo)
            rec[key]["hi"].append(hi)
            rec[key]["num"] += num.sum()
            rec[key]["den"] += den.sum()
    out = {}
    for key, a, b, metric in items:
        _, _, scale, floor, hours = METRICS[metric]
        R = rec[key]
        truth = R["num"] / (R["den"] * 0.5 / 3600) if hours else scale * R["num"] / max(R["den"], 1e-12)
        lo, hi = np.array(R["lo"]), np.array(R["hi"])
        inside = (lo <= truth + 1e-9) & (hi >= truth - 1e-9)
        sel, ver = inside[:reps].mean(0), inside[reps:].mean(0)
        need = 0.95 + 1.2816 * np.sqrt(0.95 * 0.05 / reps)
        j = int(np.argmax(sel >= need)) if (sel >= need).any() else len(LEVELS) - 1
        out[key] = {"level": float(LEVELS[j]), "coverage_at_95": float(inside[:, 0].mean()),
                    "coverage_at_level_verified": float(ver[j]), "level_reached_95": bool((sel >= need).any())}
    return out

def calibrated_intervals(ev, cues, contrasts, rng, reps=400, n_cal=2000, n_boot=5000, metrics=tuple(METRICS)):
    cnt = {nm: light_counts(ev, c) for nm, c in cues.items()}
    params = {nm: cue_stats(ev, c) for nm, c in cues.items()}
    items = [(f"{nm}|{m}", nm, None, m) for nm in cues for m in metrics]
    items += [(f"{lab}|{m}", a, b, m) for lab, a, b, m in contrasts]
    cal = calibrate(ev, params, items, rng, reps=reps, n_boot=n_cal)
    rows = []
    for key, a, b, metric in items:
        num, den, scale, floor, hours = _parts(cnt[a], metric, None if b is None else cnt[b])
        lv = cal[key]["level"]
        th, lo, hi = bca_levels(num, den, scale, floor, hours, rng, n_boot, [0.95, lv])
        rows.append({"controller": key.split("|")[0], "metric": metric, "estimate": th,
                     "ci_low": float(lo[1]), "ci_high": float(hi[1]), "level": lv,
                     "ci95_low_uncalibrated": float(lo[0]), "ci95_high_uncalibrated": float(hi[0]),
                     **{k: v for k, v in cal[key].items() if k != "level"}})
    return rows
