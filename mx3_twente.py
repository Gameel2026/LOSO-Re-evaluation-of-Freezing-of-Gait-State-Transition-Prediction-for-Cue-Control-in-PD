import argparse
import glob
import json
import os
import pickle
import platform
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import signal
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import GroupKFold

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from fog_pipeline import Config, bandpass
from fast_features import fast_extract

PLAN_COMMIT = "8e45203"
QUICK = os.environ.get("MX3_QUICK") == "1"

FS, W, CTX = 60, 30, 8
PRE_W, POST_W = 8, 6
FOG_MIN = 18
SPEC_MIN = 0.70
K_FEATS = 23
N_TREES = 10 if QUICK else 100
MI_ROWS = 15000
NOFOG_RATIO = 3
SEEDS = [42, 1, 2, 3, 4]
PRIMARY_SEED = 42
GRID = [(round(a, 2), round(b, 2)) for a in np.arange(0.30, 0.91, 0.05) for b in np.arange(0.10, a + 1e-9, 0.10)]
SINGLE = [(round(t, 2), round(t, 2)) for t in np.arange(0.10, 0.91, 0.05)]
GAPS = {"1 s": 2, "2 s": 4, "4 s": 8}
PRIMARY_GAP = "2 s"
N_NULL_REPS = 20 if QUICK else 400
N_REF_SURR = 20 if QUICK else 200
N_TEST_SURR = 50 if QUICK else 1000
N_FLIP = 2000 if QUICK else 100000
N_BOOT = 500 if QUICK else 5000
ACTS = ["Sitting", "Standing", "Walking", "Making", "Small", "Lying"]
LOCO = [2, 3, 4]
FOG_TYPES = ["Shuffling", "Trembling", "Akinesia", "Festination"]
CFG = Config(fs=FS, causal_filter=True)
TWENTE = os.path.join(ROOT, "Twente dataset")
FOGSTAR = os.path.join(ROOT, "FoG STAR", "sensor_data.csv")
OUT = os.path.join(ROOT, "results_mx3_quick" if QUICK else "results_mx3")
CK = os.path.join(OUT, "checkpoints")
OFFSETS = [60, 15, 30, 45, 75, 90, 105] + [k for k in range(1, 120) if k not in (15, 30, 45, 60, 75, 90, 105)]

def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(OUT, "run_log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")

def save_csv(df, name):
    df.to_csv(os.path.join(OUT, name), index=False)

def meta_fields(s):
    p = str(s).split(" | ")
    a = p[2].split("(")[0]
    return (ACTS.index(a) if a in ACTS else -1), (FOG_TYPES.index(a) if a in FOG_TYPES else -1)

def overlap(t0, t1, s):
    return np.clip(np.minimum(t1, s + 120) - np.maximum(t0, s), 0, None)

def recover(fog_starts, nonfog_starts, L):
    U0, U1 = fog_starts[0], fog_starts[-1] + 120
    a = np.arange(U0, min(U0 + 91, U1))
    c = np.arange(max(U1 - 90, U0 + 1), U1 + 1)
    T0, T1 = np.meshgrid(a, c, indexing="ij")
    ok = T1 > T0
    for s in fog_starts:
        ok &= overlap(T0, T1, s) >= 30
    for s in (U0 - 15, fog_starts[-1] + 15):
        if s >= 0 and s + 120 <= L:
            ok &= overlap(T0, T1, s) < 30
    for s in nonfog_starts:
        if s + 120 > U0 - 120 and s < U1 + 120:
            ok &= overlap(T0, T1, s) < 30
    if not ok.any():
        return min(U0 + 83, U1 - 1), max(U1 - 83, U0 + 1), -1, -1, False
    i, j = np.nonzero(ok)
    f0, f1 = np.unique(a[i]), np.unique(c[j])
    return int(np.median(f0)), int(np.median(f1)), int(np.ptp(f0)), int(np.ptp(f1)), True

def restore(X, y, act, ftype):
    segs = []
    cur = {"parts": [X[0]], "starts": [0], "lab": [y[0]], "act": [act[0]], "ft": [ftype[0]], "L": 120}
    for i in range(len(X) - 1):
        k = next((k for k in OFFSETS if np.array_equal(X[i, k:], X[i + 1, :120 - k])), None)
        if k is None:
            segs.append(cur)
            cur = {"parts": [X[i + 1]], "starts": [0], "lab": [y[i + 1]], "act": [act[i + 1]],
                   "ft": [ftype[i + 1]], "L": 120}
            continue
        cur["parts"].append(X[i + 1][120 - k:])
        cur["starts"].append(cur["L"] + k - 120)
        cur["L"] += k
        cur["lab"].append(y[i + 1])
        cur["act"].append(act[i + 1])
        cur["ft"].append(ftype[i + 1])
    segs.append(cur)
    out = []
    for sg in segs:
        st, lab, ac, ft, L = (np.array(sg["starts"]), np.array(sg["lab"]), np.array(sg["act"]),
                              np.array(sg["ft"]), sg["L"])
        acts = np.full(L, -1)
        for s, a_ in zip(st[lab == 0], ac[lab == 0]):
            acts[s:s + 120] = np.where(acts[s:s + 120] < 0, a_, acts[s:s + 120])
        eps = []
        fs, nf = st[lab == 1], st[lab == 0]
        if len(fs):
            ftr = ft[lab == 1]
            brk = np.flatnonzero(np.diff(fs) > 15) + 1
            for run, tr in zip(np.split(fs, brk), np.split(ftr, brk)):
                t0, t1, w0, w1, feas = recover(run, nf, L)
                v = tr[tr >= 0]
                eps.append({"union_onset": int(run[0]), "union_offset": int(run[-1] + 120), "onset": t0,
                            "offset": t1, "onset_width": w0, "offset_width": w1, "feasible": feas,
                            "fog_type": int(np.bincount(v).argmax()) if len(v) else -1})
        out.append((np.concatenate(sg["parts"]), acts, eps, L))
    return out

def fog_windows(eps, n, kind="recovered"):
    L = n * W
    m = np.zeros(L, bool)
    typ = np.full(L, -1)
    for e in eps:
        if kind == "union":
            a, b = e["union_onset"], e["union_offset"]
        elif kind == "early":
            a, b = e["onset"] - 7, e["offset"]
        elif kind == "late":
            a, b = e["onset"] + 7, e["offset"]
        else:
            a, b = e["onset"], e["offset"]
        a, b = max(0, a), min(L, b)
        if b > a:
            m[a:b] = True
            typ[a:b] = e["fog_type"]
    fw = m.reshape(n, W).sum(1) >= FOG_MIN
    tw = np.array([np.bincount(t[t >= 0]).argmax() if (t >= 0).any() else -1 for t in typ.reshape(n, W)])
    return fw, np.where(fw, tw, -1)

def build_cohort():
    path = os.path.join(CK, "cohort.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    files = sorted(glob.glob(os.path.join(TWENTE, "PD*_AllActivities_FOG.npz")))
    if QUICK:
        files = files[:6]
    rows, sig, segeps, info = [], {}, {}, []
    for subj, f in enumerate(files, start=1):
        d = np.load(f, allow_pickle=True)
        X, y = d["xTensor"], d["yTensor"].astype(int)
        md = d["Metadata"]
        af = np.array([meta_fields(s) for s in md])
        pid = str(md[0]).split(" | ")[0].split("_")[1].split("[")[0]
        segs = restore(X, y, af[:, 0], af[:, 1])
        kept = n_ep = n_flag = 0
        for s, (x, acts, eps, L) in enumerate(segs):
            n = L // W
            if n < 2 * CTX:
                continue
            kept += 1
            sig[(subj, s)] = bandpass(x[:n * W], CFG).astype(np.float32)
            segeps[(subj, s)] = (eps, n)
            fw, tw = fog_windows(eps, n)
            aw = acts[:n * W].reshape(n, W)
            for k in range(n):
                v = aw[k][aw[k] >= 0]
                rows.append((subj, s, k, 2 if fw[k] else 1,
                             np.bincount(v, minlength=len(ACTS)).argmax() if len(v) else -1, tw[k]))
            n_ep += len(eps)
            n_flag += sum(e["onset_width"] > 30 or not e["feasible"] for e in eps)
        info.append({"file": os.path.basename(f), "patient_code_in_metadata": pid, "subject": subj,
                     "release_windows": len(X), "segments_kept": kept, "episodes": n_ep,
                     "episodes_flagged_onset_width_over_0.5s": n_flag})
        log(f"loaded {os.path.basename(f)} ({pid}): {kept} segments, {n_ep} episodes")
    meta = pd.DataFrame(rows, columns=["subject", "seg", "pos", "y2", "act", "fog_type"])

    a = meta["act"].where(meta["act"] >= 0)
    ff = a.groupby([meta["subject"], meta["seg"]]).ffill()
    fill = (meta["act"] < 0) & (meta["y2"] == 1) & ff.notna()
    meta["act_carried"] = fill
    meta.loc[fill, "act"] = ff[fill].astype(int)

    ref = a.groupby([meta["subject"], meta["seg"]]).ffill()
    ref = ref.groupby([meta["subject"], meta["seg"]]).bfill()
    meta["act_ref"] = ref.fillna(1).astype(int)
    info = pd.DataFrame(info)
    info["hours"] = meta.groupby("subject").size().reindex(info.subject).to_numpy() * 0.5 / 3600
    log(f"cohort: {meta.subject.nunique()} patients, {len(meta) * 0.5 / 3600:.1f} h, "
        f"activity carried forward for {int(fill.sum())} windows")
    out = (meta, sig, segeps, info)
    pickle.dump(out, open(path, "wb"), protocol=4)
    return out

def relabel(meta, y2, pre_w=PRE_W, post_w=POST_W):
    y4 = np.where(y2 == 2, 2, 0)
    for _, idx in meta.groupby(["subject", "seg"], sort=False).indices.items():
        f = y2[idx] == 2
        e = np.flatnonzero(np.diff(np.r_[0, f.astype(np.int8), 0]))
        eps = list(zip(e[::2], e[1::2]))
        pre_start = []
        for m, (s, _) in enumerate(eps):
            prev_end = eps[m - 1][1] if m else 0
            pre = min(pre_w, s - prev_end)
            y4[idx[s - pre:s]] = 1
            pre_start.append(s - pre)
        for m, (_, t) in enumerate(eps):
            limit = pre_start[m + 1] if m + 1 < len(eps) else len(idx)
            y4[idx[t:t + min(post_w, limit - t)]] = 3
    return y4

def context(F, meta, k=CTX):
    M = np.zeros_like(F)
    S = np.zeros_like(F)
    for _, idx in meta.groupby(["subject", "seg"], sort=False).indices.items():
        x = F[idx].astype(np.float64)
        c1 = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, 0)])
        c2 = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x * x, 0)])
        i = np.arange(len(idx))
        st = np.maximum(0, i - k + 1)
        cnt = (i + 1 - st)[:, None]
        mu = (c1[i + 1] - c1[st]) / cnt
        var = np.clip((c2[i + 1] - c2[st]) / cnt - mu * mu, 0, None)
        M[idx], S[idx] = mu, np.sqrt(var)
    return np.hstack([F, M, S]).astype(np.float32)

def window_stack(meta, sig, cols):
    out = np.zeros((len(meta), W, len(cols)), np.float32)
    for (s, g), idx in meta.groupby(["subject", "seg"], sort=False).indices.items():
        x = sig[(s, g)][:, cols]
        out[idx] = x[:(meta["pos"].to_numpy()[idx].max() + 1) * W].reshape(-1, W, len(cols))[meta["pos"].to_numpy()[idx]]
    return out

def magnitude_windows(meta, sig):
    out = np.zeros((len(meta), W, 2), np.float32)
    for (s, g), idx in meta.groupby(["subject", "seg"], sort=False).indices.items():
        x = sig[(s, g)]
        m = np.c_[np.linalg.norm(x[:, :3], axis=1), np.linalg.norm(x[:, 3:], axis=1)]
        out[idx] = m.reshape(-1, W, 2)[meta["pos"].to_numpy()[idx]]
    return out

def features(meta, sig, name):
    path = os.path.join(CK, f"features_{name}.npy")
    if os.path.exists(path):
        return np.load(path, mmap_mode="r")
    if name in ("ACC", "AG", "AG4"):
        fa = os.path.join(CK, "features_ACC.npy")
        if not os.path.exists(fa):
            np.save(fa, fast_extract(window_stack(meta, sig, [0, 1, 2]), CFG).astype(np.float32))
        fg = os.path.join(CK, "features_GYR.npy")
        if not os.path.exists(fg):
            np.save(fg, fast_extract(window_stack(meta, sig, [3, 4, 5]), CFG).astype(np.float32))
        if name == "ACC":
            return np.load(fa, mmap_mode="r")
        AG = np.hstack([np.load(fa), np.load(fg)])
        np.save(os.path.join(CK, "features_AG.npy"), AG)
        if name == "AG":
            return np.load(os.path.join(CK, "features_AG.npy"), mmap_mode="r")
        np.save(path, context(AG, meta))
        return np.load(path, mmap_mode="r")
    if name == "MAG4":
        np.save(path, context(fast_extract(magnitude_windows(meta, sig), CFG).astype(np.float32), meta))
        return np.load(path, mmap_mode="r")
    raise ValueError(name)

_FI_CACHE = {}

def freeze_index(meta, sig, axis):
    if axis in _FI_CACHE:
        return _FI_CACHE[axis]
    FI = np.zeros(len(meta), np.float32)
    PW = np.zeros(len(meta), np.float32)
    for (s, g), idx in meta.groupby(["subject", "seg"], sort=False).indices.items():
        x = sig[(s, g)][:, axis].astype(np.float64)
        pos = meta["pos"].to_numpy()[idx]
        ends = (pos + 1) * W
        n = 8 * W
        xp = np.r_[np.zeros(n), x]
        segs = np.stack([xp[e:e + n] for e in ends])
        f, P = signal.periodogram(segs, fs=FS, nfft=256, window="hann", detrend="constant", axis=1)
        loco = P[:, (f >= 0.5) & (f < 3)].sum(1)
        frz = P[:, (f >= 3) & (f < 8)].sum(1)
        FI[idx] = frz / (loco + 1e-12)
        PW[idx] = frz + loco
    _FI_CACHE[axis] = (FI, PW)
    return FI, PW

def loco_power_by_axis(meta, sig, subjects, axes=3):
    p = np.zeros(axes)
    for (s, g), x in sig.items():
        if s in subjects and len(x) >= 256:
            f, P = signal.welch(x[:, :axes], fs=FS, nperseg=256, axis=0)
            p += P[(f >= 0.5) & (f < 3)].sum(0)
    return p

def mi_rank(X, y, seed):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y)) if len(y) <= MI_ROWS else np.sort(rng.choice(len(y), MI_ROWS, replace=False))
    Xs, ys = np.asarray(X[idx], np.float64), y[idx]
    chunks = np.array_split(np.arange(Xs.shape[1]), min(8, Xs.shape[1]))
    mi = Parallel(n_jobs=-1)(delayed(mutual_info_classif)(Xs[:, c], ys, random_state=seed) for c in chunks)
    return np.argsort(-np.concatenate(mi), kind="stable")

def training_rows(rows, y, seed):
    pos = rows[y[rows] == 1]
    neg = rows[y[rows] == 0]
    rng = np.random.default_rng(seed)
    if len(neg) > NOFOG_RATIO * len(pos):
        neg = rng.choice(neg, NOFOG_RATIO * len(pos), replace=False)
    return np.sort(np.r_[pos, neg])

def fit_predict(X, y, rows, pred_idx, seed, Xp=None):
    tr = training_rows(rows, y, seed)
    Xtr = np.asarray(X[tr], np.float32)
    feats = mi_rank(Xtr, y[tr], seed)[:K_FEATS]
    yt = y[tr]
    w = np.where(yt == 1, len(yt) / (2 * max(yt.sum(), 1)), len(yt) / (2 * max((yt == 0).sum(), 1)))
    rf = RandomForestClassifier(n_estimators=N_TREES, n_jobs=-1, random_state=seed)
    rf.fit(Xtr[:, feats], yt, sample_weight=w)
    del Xtr
    Xpred = np.asarray(X[pred_idx], np.float32)[:, feats] if Xp is None else np.asarray(Xp, np.float32)[:, feats]
    P = rf.predict_proba(Xpred)
    return (P[:, list(rf.classes_).index(1)] if 1 in rf.classes_ else np.zeros(len(pred_idx))), feats

def nested_scores(X, y, eligible, groups, train_pat, test_idx, seed, exclude=None, Xtest=None):
    tr_all = np.flatnonzero(np.isin(groups, train_pat))
    ok = eligible if exclude is None else (eligible & ~exclude)
    oof = np.zeros(len(y), np.float32)
    pats = np.array(sorted(train_pat))
    for a, bb in GroupKFold(3).split(pats, groups=pats):
        rows = np.flatnonzero(np.isin(groups, pats[a]) & ok)
        pred = np.flatnonzero(np.isin(groups, pats[bb]))
        oof[pred], _ = fit_predict(X, y, rows, pred, seed)
    rows = np.flatnonzero(np.isin(groups, train_pat) & ok)
    test, feats = fit_predict(X, y, rows, test_idx, seed, Xp=Xtest)
    return oof[tr_all], tr_all, test, feats

class Ev:
    def __init__(self, meta, y2, idx):
        m = meta.iloc[idx]
        self.n = len(idx)
        key = m["subject"].astype(str) + "_" + m["seg"].astype(str)
        self.sid = pd.factorize(key)[0]
        self.first = np.r_[True, self.sid[1:] != self.sid[:-1]]
        self.subj = m["subject"].to_numpy()
        self.fog = y2[idx] == 2
        self.act = m["act"].to_numpy()
        self.ftype = m["fog_type"].to_numpy()
        starts = np.flatnonzero(self.first)
        ends = np.r_[starts[1:], self.n]
        self.seg_start = np.repeat(starts, ends - starts)
        self.seg_len = np.repeat(ends - starts, ends - starts)
        zone = np.zeros(self.n, bool)
        eps = []
        for a, b in zip(starts, ends):
            f = self.fog[a:b]
            e = np.flatnonzero(np.diff(np.r_[0, f.astype(np.int8), 0]))
            prev = None
            for s, t in zip(e[::2] + a, e[1::2] + a):
                zone[max(a, s - PRE_W):min(b, t + POST_W)] = True
                eps.append((s, t, a, prev[0] if prev else -1, prev[1] if prev else -1))
                prev = (s, t)
        self.zone = zone
        E = np.array(eps, int).reshape(-1, 5)
        self.es, self.ee, self.ea, self.ps, self.pe = E.T
        self.esubj = self.subj[self.es] if len(E) else np.array([], int)
        self.subjects = np.unique(self.subj)
        self.has_pre = self.es > self.ea
        back = self.es[:, None] - 1 - np.arange(PRE_W + 1)[None, :]
        self.back = np.where(back >= self.ea[:, None], back, -1)

    def hyst(self, score, on, off):
        lab = np.where(score >= on, 1, np.where(score < off, 0, -1))
        lab[self.first & (lab == -1)] = 0
        i = np.maximum.accumulate(np.where(lab >= 0, np.arange(self.n), 0))
        return lab[i] == 1

    def per(self, v, by):
        return pd.Series(v.astype(float), index=by).groupby(level=0).sum().reindex(self.subjects, fill_value=0).to_numpy()

    def deliveries(self, cue, gap):
        c = cue.copy()
        if gap > 1:
            prev_on = np.maximum.accumulate(np.where(cue, np.arange(self.n), -10 ** 9))
            nxt = np.minimum.accumulate(np.where(cue, np.arange(self.n), 10 ** 9)[::-1])[::-1]
            fill = (~cue) & (prev_on >= self.seg_start) & (nxt < self.seg_start + self.seg_len) & \
                   (nxt - prev_on - 1 < gap)
            c |= fill
        return c

    def false_starts(self, c):
        prev = np.r_[False, c[:-1]] & ~self.first
        rs = c & ~prev
        rid = np.cumsum(rs) * c
        nr = int(rs.sum())
        if nr == 0:
            return np.zeros(len(self.subjects))
        z = np.bincount(rid[c], weights=self.zone[c].astype(float), minlength=nr + 1)[1:]
        return self.per((z == 0), self.subj[np.flatnonzero(rs)])

    def counts(self, cue, ep_mask=None):
        m = np.ones(len(self.es), bool) if ep_mask is None else ep_mask
        c = np.r_[0, np.cumsum(cue)]
        det = (c[self.ee] - c[self.es]) > 0
        bk = np.where(self.back >= 0, cue[np.maximum(self.back, 0)], False)
        streak = np.cumprod(bk, axis=1).sum(1)
        pre = self.has_pre & bk[:, 0]
        lead = streak
        timely = pre & (lead <= PRE_W)
        lead1 = pre & (lead >= 2) & (lead <= PRE_W)
        out = {"subject": self.subjects,
               "episodes": self.per(m, self.esubj), "episodes_with_pre": self.per(m & self.has_pre, self.esubj),
               "detected": self.per(m & det, self.esubj), "timely": self.per(m & timely, self.esubj),
               "timely_lead1": self.per(m & lead1, self.esubj),
               "windows": self.per(np.ones(self.n, bool), self.subj),
               "nonfog_windows": self.per(~self.fog, self.subj),
               "on_windows": self.per(cue, self.subj),
               "false_runs": self.false_starts(cue)}
        for g, k in GAPS.items():
            out[f"false_deliveries_{g}"] = self.false_starts(self.deliveries(cue, k))
        return pd.DataFrame(out)

def pooled(c, gap=PRIMARY_GAP):
    e = max(c["episodes"].sum(), 1)
    h = c["windows"].sum() * 0.5 / 3600
    hn = c["nonfog_windows"].sum() * 0.5 / 3600
    return {"episodes": int(c["episodes"].sum()),
            "coverage_%": 100 * c["detected"].sum() / e,
            "timely_lead1_%": 100 * c["timely_lead1"].sum() / e,
            "timely_any_%": 100 * c["timely"].sum() / e,
            "cue_on_%": 100 * c["on_windows"].sum() / c["windows"].sum(),
            "false_deliveries_per_h": c[f"false_deliveries_{gap}"].sum() / h,
            "false_deliveries_per_nonfog_h": c[f"false_deliveries_{gap}"].sum() / hn,
            "false_runs_per_h": c["false_runs"].sum() / h}

def equal_weight(c):
    e = c["episodes"].to_numpy()
    h = c["windows"].to_numpy() * 0.5 / 3600
    k = e > 0
    return {"coverage_%": 100 * np.mean(c["detected"].to_numpy()[k] / e[k]),
            "timely_lead1_%": 100 * np.mean(c["timely_lead1"].to_numpy()[k] / e[k]),
            "cue_on_%": 100 * np.mean(c["on_windows"] / c["windows"]),
            "false_deliveries_per_h": np.mean(c[f"false_deliveries_{PRIMARY_GAP}"].to_numpy() / h)}

def window_rates(y, p):
    t = y.astype(bool)
    tp, fp, fn = (p & t).sum(), (p & ~t).sum(), (~p & t).sum()
    sens = tp / max(t.sum(), 1)
    spec = (~p & ~t).sum() / max((~t).sum(), 1)
    return sens, spec, 2 * tp / max(2 * tp + fp + fn, 1)

def select_rule(ev, score, y, grid, spec_min=SPEC_MIN):
    best, bv = grid[0], (-1, -1.0)
    for th in grid:
        sens, spec, f1 = window_rates(y, ev.hyst(score, *th))
        v = (1, f1) if spec >= spec_min else (0, 0.5 * (sens + spec))
        if v > bv:
            best, bv = th, v
    return best

class Refs:
    def __init__(self, ev, act_ref):
        self.ev, self.act = ev, act_ref
        self.pos = np.arange(ev.n) - ev.seg_start
        seg_ids = np.unique(ev.sid)
        self.seg_of = ev.sid
        self.nseg = len(seg_ids)
        self.seglen_by_id = np.bincount(ev.sid)

        key = ev.subj.astype(np.int64) * 100 + act_ref
        self.gid = pd.factorize(key)[0]
        order = np.lexsort((np.arange(ev.n), self.gid))
        self.order = order
        self.glen = np.bincount(self.gid)
        self.gstart = np.r_[0, np.cumsum(self.glen)[:-1]]
        rank = np.empty(ev.n, int)
        rank[order] = np.arange(ev.n) - self.gstart[self.gid[order]]
        self.rank = rank

    def shifted(self, cue, rng, max_shift=None):
        L = self.seglen_by_id
        if max_shift is None:
            k = (rng.random(self.nseg) * (L - 1)).astype(int) + 1
            k[L < 16] = 0
        else:
            k = rng.integers(1, max_shift + 1, self.nseg) * rng.choice([-1, 1], self.nseg)
        src = self.ev.seg_start + (self.pos - k[self.seg_of]) % self.ev.seg_len
        return cue[src]

    def activity_shift(self, cue, rng):
        L = self.glen
        k = (rng.random(len(L)) * np.maximum(L - 1, 1)).astype(int) + 1
        k[L < 2] = 0
        g = self.gid
        src = self.order[self.gstart[g] + (self.rank - k[g]) % L[g]]
        return cue[src]

    def surrogate(self, name, cue, rng):
        if name == "R-CS":
            return self.shifted(cue, rng)
        if name == "R-J4":
            return self.shifted(cue, rng, max_shift=8)
        return self.activity_shift(cue, rng)

def fast_metrics(ev, cue):
    c = np.r_[0, np.cumsum(cue)]
    e = max(len(ev.es), 1)
    det = (c[ev.ee] - c[ev.es]) > 0
    bk = np.where(ev.back >= 0, cue[np.maximum(ev.back, 0)], False)
    streak = np.cumprod(bk, axis=1).sum(1)
    lead1 = ev.has_pre & bk[:, 0] & (streak >= 2) & (streak <= PRE_W)
    return {"coverage_%": 100 * det.sum() / e, "timely_lead1_%": 100 * lead1.sum() / e}

def surrogate_test(refs, name, cue, n, rng):
    obs = fast_metrics(refs.ev, cue)
    null = [fast_metrics(refs.ev, refs.surrogate(name, cue, rng)) for _ in range(n)]
    out = {}
    for k in obs:
        v = np.array([d[k] for d in null])
        out[k] = (obs[k], float(v.mean()), float(np.quantile(v, 0.95)), (1 + int((v >= obs[k]).sum())) / (1 + n))
    return out

def markov(n, rng, p_on, mean_on=6.0):
    p_off = 1 / mean_on
    p_up = p_off * p_on / (1 - p_on)
    out = np.zeros(n, bool)
    i, state = 0, rng.random() < p_on
    while i < n:
        L = rng.geometric(p_off if state else p_up)
        out[i:i + L] = state
        i += L
        state = not state
    return out

def gen_G0(ev, rng):
    return markov(ev.n, rng, rng.uniform(0.2, 0.4))

def gen_GACT(ev, act, rng):
    loco = np.isin(act, LOCO)
    prev = np.r_[False, loco[:-1]] & ~ev.first
    prev_known = np.r_[False, act[:-1] >= 0] & ~ev.first
    trans = loco & ~prev & prev_known
    starts = np.flatnonzero((trans & (rng.random(ev.n) < 0.7)) | (loco & (rng.random(ev.n) < 0.02)))
    lens = rng.geometric(1 / 6.0, len(starts))
    ends = np.minimum(starts + lens, ev.seg_start[starts] + ev.seg_len[starts])
    d = np.zeros(ev.n + 1, int)
    np.add.at(d, starts, 1)
    np.add.at(d, ends, -1)
    return np.cumsum(d)[:-1] > 0

def gen_GANT(ev, rng):
    cue = gen_G0(ev, rng)
    pick = ev.has_pre & (rng.random(len(ev.es)) < 0.4)
    for s, a in zip(ev.es[pick], ev.ea[pick]):
        k = rng.integers(2, 7)
        cue[max(a, s - k):s + 2] = True
    return cue

def bca(stat_fn, parts, rng, n_boot=N_BOOT, alpha=0.05):
    n = len(next(iter(parts.values())))
    theta = stat_fn(parts)
    idx = rng.integers(0, n, (n_boot, n))
    boots = np.array([stat_fn({k: v[i] for k, v in parts.items()}) for i in idx])
    jack = np.array([stat_fn({k: np.delete(v, j) for k, v in parts.items()}) for j in range(n)])
    z0 = norm.ppf(np.clip((boots < theta).mean() + 0.5 * (boots == theta).mean(), 1e-6, 1 - 1e-6))
    d = jack.mean() - jack
    acc = (d ** 3).sum() / (6 * ((d ** 2).sum() ** 1.5) + 1e-12)
    out = []
    for q in (alpha / 2, 1 - alpha / 2):
        z = norm.ppf(q)
        a2 = norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z)))
        out.append(float(np.quantile(boots, np.clip(a2, 0, 1))))
    return theta, out[0], out[1]

def stat_pooled(metric):
    def f(p):
        if metric == "coverage_%":
            return 100 * p["detected"].sum() / max(p["episodes"].sum(), 1)
        if metric == "timely_lead1_%":
            return 100 * p["timely_lead1"].sum() / max(p["episodes"].sum(), 1)
        if metric == "cue_on_%":
            return 100 * p["on_windows"].sum() / p["windows"].sum()
        return p[f"false_deliveries_{PRIMARY_GAP}"].sum() / (p["windows"].sum() * 0.5 / 3600)
    return f

def stage_refs():
    meta, sig, segeps, info = build_cohort()
    save_csv(info, "cohort_description.csv")
    y2 = meta["y2"].to_numpy()
    ev = Ev(meta, y2, np.arange(len(meta)))
    refs = Refs(ev, meta["act_ref"].to_numpy())
    act = meta["act"].to_numpy()
    rng = np.random.default_rng(20261208)
    gens = {"G0": lambda: gen_G0(ev, rng), "G-ACT": lambda: gen_GACT(ev, act, rng), "G-ANT": lambda: gen_GANT(ev, rng)}
    rows, calib = [], []
    for g, fn in gens.items():
        t0 = time.time()
        for rep in range(N_NULL_REPS):
            cue = fn()
            for r in ("R-CS", "R-J4", "R-ACT"):
                res = surrogate_test(refs, r, cue, N_REF_SURR, rng)
                for k, (obs, mu, q95, p) in res.items():
                    rows.append({"generator": g, "rep": rep, "reference": r, "metric": k, "p": p})
            if g == "G0":
                c = ev.counts(markov(ev.n, rng, 0.30))
                parts = {k: c[k].to_numpy() for k in ("episodes", "detected", "timely_lead1", "on_windows",
                                                      "windows", f"false_deliveries_{PRIMARY_GAP}")}
                rec = {"rep": rep}
                for m in ("coverage_%", "timely_lead1_%", "cue_on_%", "false_deliveries_per_h"):
                    th, lo, hi = bca(stat_pooled(m), parts, rng, n_boot=min(N_BOOT, 2000))
                    rec.update({f"{m}_est": th, f"{m}_lo": lo, f"{m}_hi": hi})
                calib.append(rec)
        log(f"refs: generator {g} done ({(time.time() - t0) / 60:.1f} min)")
        save_csv(pd.DataFrame(rows), "refs_raw_pvalues.csv")
    df = pd.DataFrame(rows)
    rate = df.assign(rej=df.p <= 0.05).groupby(["generator", "reference", "metric"])["rej"].mean().unstack(0)
    tol = 0.05 + 2 * np.sqrt(0.05 * 0.95 / N_NULL_REPS)
    rate["eligible"] = (rate["G0"] <= tol) & (rate["G-ACT"] <= tol)
    rate = rate.reset_index()
    save_csv(rate, "refs_validation.csv")
    primary = {}
    for m, g in rate.groupby("metric"):
        el = g[g.eligible]
        if len(el) == 0:
            primary[m] = None
        else:
            el = el.assign(tie=(el.reference == "R-ACT").astype(int)).sort_values(["G-ANT", "tie"], ascending=False)
            primary[m] = el.iloc[0]["reference"]
    json.dump({"primary_reference": primary, "tolerance": tol, "plan_commit": PLAN_COMMIT},
              open(os.path.join(OUT, "refs_primary.json"), "w"), indent=2)
    cal = pd.DataFrame(calib)
    cov = {}
    for m in ("coverage_%", "timely_lead1_%", "cue_on_%", "false_deliveries_per_h"):
        truth = cal[f"{m}_est"].mean()
        cov[m] = float(((cal[f"{m}_lo"] <= truth) & (cal[f"{m}_hi"] >= truth)).mean())
    json.dump({"bca_95_coverage_under_G0": cov, "reps": len(cal)}, open(os.path.join(OUT, "refs_interval_calibration.json"), "w"), indent=2)
    log(f"refs: primary reference per metric {primary}; BCa coverage under G0 {cov}")

def move_target(meta):
    act = meta["act"].to_numpy()
    y = np.isin(act, LOCO).astype(int)
    for _, idx in meta.groupby(["subject", "seg"], sort=False).indices.items():
        a = act[idx]
        lo = np.isin(a, LOCO)
        tr = np.flatnonzero(lo[1:] & ~lo[:-1] & (a[:-1] >= 0)) + 1
        for t in tr:
            y[idx[max(0, t - PRE_W):t]] = 1
    return y

def run(meta, sig, seed, rep="AG4", pre_w=PRE_W, with_move=True, with_fi=True, with_single=True, tag=None):
    tag = tag or f"{rep}_pre{pre_w}_seed{seed}"
    path = os.path.join(CK, f"run_{tag}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    X = features(meta, sig, rep)
    y2 = meta["y2"].to_numpy()
    y4 = relabel(meta, y2, pre_w, POST_W)
    yu = (y4 != 0).astype(int)
    ym = move_target(meta)
    groups = meta["subject"].to_numpy()
    eligible = meta["pos"].to_numpy() >= CTX - 1
    n = len(meta)
    cues = {k: np.zeros(n, bool) for k in ("controller", "single", "move", "fi")}
    score = np.zeros(n, np.float32)
    oof_store, choices = {}, []
    for s in np.unique(groups):
        fck = os.path.join(CK, f"fold_{tag}_{s}.pkl")
        if os.path.exists(fck):
            res = pickle.load(open(fck, "rb"))
        else:
            t0 = time.time()
            te = np.flatnonzero(groups == s)
            train_pat = np.unique(groups[groups != s])
            oof, tr_all, test, feats = nested_scores(X, yu, eligible, groups, train_pat, te, seed)
            ev_tr = Ev(meta, y2, tr_all)
            th = select_rule(ev_tr, oof, yu[tr_all], GRID)
            res = {"subject": s, "test_idx": te, "test_score": test, "oof": oof, "tr_all": tr_all,
                   "th": th, "feats": feats}
            if with_single:
                res["th_single"] = select_rule(ev_tr, oof, yu[tr_all], SINGLE)
            if with_move:
                moof, _, mtest, _ = nested_scores(X, ym, eligible, groups, train_pat, te, seed, exclude=(y2 == 2))
                target = ev_tr.hyst(oof, *th).mean()
                on = [ev_tr.hyst(moof, *g).mean() for g in GRID]
                res["th_move"] = GRID[int(np.argmin(np.abs(np.array(on) - target)))]
                res["move_score"] = mtest
                res["move_oof_cue_on"] = float(min(on, key=lambda v: abs(v - target)))
                res["ctrl_oof_cue_on"] = float(target)
            if with_fi:
                tp = set(train_pat.tolist())
                axis = int(np.argmax(loco_power_by_axis(meta, sig, tp)))
                FIa, PWa = freeze_index(meta, sig, axis)
                fq = np.quantile(FIa[tr_all], np.arange(0.50, 0.99, 0.04))
                pq = np.quantile(PWa[tr_all], [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
                best, bv = (fq[0], pq[0]), (-1, -1.0)
                for a_ in fq:
                    for b_ in pq:
                        sens, spec, f1 = window_rates(yu[tr_all], (FIa[tr_all] >= a_) & (PWa[tr_all] >= b_))
                        v = (1, f1) if spec >= SPEC_MIN else (0, 0.5 * (sens + spec))
                        if v > bv:
                            best, bv = (a_, b_), v
                res["fi"] = {"axis": axis, "th": best}
                res["fi_cue"] = (FIa[te] >= best[0]) & (PWa[te] >= best[1])
            res["seconds"] = time.time() - t0
            pickle.dump(res, open(fck, "wb"), protocol=4)
            log(f"[{tag}] patient {s}: {res['seconds']:.0f} s, th={res['th']}")
        te = res["test_idx"]
        ev_te = Ev(meta, y2, te)
        score[te] = res["test_score"]
        cues["controller"][te] = ev_te.hyst(res["test_score"], *res["th"])
        if with_single:
            cues["single"][te] = ev_te.hyst(res["test_score"], *res["th_single"])
        if with_move:
            cues["move"][te] = ev_te.hyst(res["move_score"], *res["th_move"])
        if with_fi:
            cues["fi"][te] = res["fi_cue"]
        oof_store[s] = (res["oof"], res["tr_all"])
        choices.append({k: (str(v) if isinstance(v, (tuple, dict, list, np.ndarray)) else v)
                        for k, v in res.items() if k not in ("test_idx", "test_score", "oof", "tr_all",
                                                             "move_score", "fi_cue")})
    out = {"cues": cues, "score": score, "oof": oof_store, "choices": pd.DataFrame(choices), "tag": tag}
    pickle.dump(out, open(path, "wb"), protocol=4)
    return out

def metrics_table(meta, y2, cues, label, ep_mask_fn=None):
    ev = Ev(meta, y2, np.arange(len(meta)))
    rows, per = [], []
    m = ep_mask_fn(ev) if ep_mask_fn else None
    for name, cue in cues.items():
        c = ev.counts(cue, m)
        for g in GAPS:
            row = {"analysis": label, "controller": name, "merge_gap": g, **pooled(c, g)}
            if g == PRIMARY_GAP:
                row.update({f"equal_weight_{k}": v for k, v in equal_weight(c).items()})
            rows.append(row)
        per.append(c.assign(controller=name, analysis=label))
    return pd.DataFrame(rows), pd.concat(per)

def fragmentation_refs(meta, y2, cue, rng):
    ev = Ev(meta, y2, np.arange(len(meta)))
    runs_on = np.diff(np.flatnonzero(np.diff(np.r_[0, cue.astype(np.int8), 0])))[::2]
    rand = markov(ev.n, rng, max(min(cue.mean(), 0.95), 0.01), max(runs_on.mean() if len(runs_on) else 6, 1.01))
    return {"continuous cue": np.ones(ev.n, bool), "random cue (matched cue-on and run length)": rand}

def sign_flip(diff, denom, rng, n=N_FLIP):
    obs = diff.sum() / denom
    s = rng.choice([-1, 1], (n, len(diff)))
    null = (s * diff[None, :]).sum(1) / denom
    return obs, (1 + int((null >= obs).sum())) / (1 + n)

def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run_max = 0
    for r, i in enumerate(order):
        run_max = max(run_max, (len(p) - r) * p[i])
        adj[i] = min(1.0, run_max)
    return adj

def hypotheses(meta, out, seed, rng):
    y2 = meta["y2"].to_numpy()
    ev = Ev(meta, y2, np.arange(len(meta)))
    prim = json.load(open(os.path.join(OUT, "refs_primary.json")))["primary_reference"]
    refs = Refs(ev, meta["act_ref"].to_numpy())
    cue = out["cues"]
    rows = []
    for h, metric in (("H1 detection", "coverage_%"), ("H2 anticipation", "timely_lead1_%")):
        r = prim.get(metric)
        if r is None:
            rows.append({"hypothesis": h, "comparison": "no eligible chance reference", "p_raw": np.nan})
            continue
        obs, mu, q95, p = surrogate_test(refs, r, cue["controller"], N_TEST_SURR, rng)[metric]
        rows.append({"hypothesis": h, "comparison": f"controller vs {r}", "observed": obs,
                     "reference_mean": mu, "reference_95th": q95, "difference": obs - mu, "p_raw": p})
    cc, cm = ev.counts(cue["controller"]), ev.counts(cue["move"])
    E = cc["episodes"].sum()
    obs, p = sign_flip((cc["timely_lead1"] - cm["timely_lead1"]).to_numpy(), E / 100, rng)
    parts = {"a": cc["timely_lead1"].to_numpy(), "b": cm["timely_lead1"].to_numpy(), "e": cc["episodes"].to_numpy()}
    th, lo, hi = bca(lambda q: 100 * (q["a"].sum() - q["b"].sum()) / max(q["e"].sum(), 1), parts, rng)
    rows.append({"hypothesis": "H3 beyond movement", "comparison": "controller - B-MOVE, timely lead >= 1 s (pp)",
                 "observed": obs, "ci_low": lo, "ci_high": hi, "p_raw": p})
    cs = ev.counts(cue["single"])
    hours = cc["windows"].sum() * 0.5 / 3600
    k = f"false_deliveries_{PRIMARY_GAP}"
    obs, p = sign_flip((cs[k] - cc[k]).to_numpy(), hours, rng)
    parts = {"a": cs[k].to_numpy(), "b": cc[k].to_numpy(), "w": cc["windows"].to_numpy()}
    th, lo, hi = bca(lambda q: (q["a"].sum() - q["b"].sum()) / (q["w"].sum() * 0.5 / 3600), parts, rng)
    parts2 = {"a": cc["timely_lead1"].to_numpy(), "b": cs["timely_lead1"].to_numpy(), "e": cc["episodes"].to_numpy()}
    t2, lo2, hi2 = bca(lambda q: 100 * (q["a"].sum() - q["b"].sum()) / max(q["e"].sum(), 1), parts2, rng)
    rows.append({"hypothesis": "H4 hysteresis", "comparison": "single threshold - hysteresis, false deliveries/h",
                 "observed": obs, "ci_low": lo, "ci_high": hi, "p_raw": p,
                 "cost_timely_lead1_pp (hysteresis - single)": t2, "cost_ci_low": lo2, "cost_ci_high": hi2})
    df = pd.DataFrame(rows)
    ok = df["p_raw"].notna()
    df.loc[ok, "p_holm"] = holm(df.loc[ok, "p_raw"].to_numpy())
    df["result"] = np.where(df["p_holm"] <= 0.05, "supported", np.where(ok, "not supported", "not tested"))
    df["seed"] = seed
    return df

def interval_table(meta, cues, rng, label):
    y2 = meta["y2"].to_numpy()
    ev = Ev(meta, y2, np.arange(len(meta)))
    rows = []
    for name, cue in cues.items():
        c = ev.counts(cue)
        parts = {k: c[k].to_numpy() for k in ("episodes", "detected", "timely_lead1", "on_windows", "windows",
                                              f"false_deliveries_{PRIMARY_GAP}")}
        for m in ("coverage_%", "timely_lead1_%", "cue_on_%", "false_deliveries_per_h"):
            th, lo, hi = bca(stat_pooled(m), parts, rng)
            rows.append({"analysis": label, "controller": name, "metric": m, "estimate": th, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)

def stage_primary(seeds=(PRIMARY_SEED,)):
    if not os.path.exists(os.path.join(OUT, "refs_primary.json")):
        sys.exit("Run the 'refs' stage first (plan section 6).")
    meta, sig, segeps, info = build_cohort()
    y2 = meta["y2"].to_numpy()
    for seed in seeds:
        t0 = time.time()
        rng = np.random.default_rng(seed + 1000)
        out = run(meta, sig, seed, with_fi=(seed == PRIMARY_SEED))
        cues = {"controller (hysteresis)": out["cues"]["controller"], "single threshold": out["cues"]["single"],
                "B-MOVE": out["cues"]["move"]}
        if seed == PRIMARY_SEED:
            cues["freeze index (Baechlin 2010)"] = out["cues"]["fi"]
            cues.update(fragmentation_refs(meta, y2, out["cues"]["controller"], rng))
        mt, per = metrics_table(meta, y2, cues, f"seed {seed}")
        save_csv(mt, f"metrics_seed{seed}.csv")
        save_csv(per, f"per_patient_seed{seed}.csv")
        save_csv(out["choices"], f"choices_seed{seed}.csv")
        hyp = hypotheses(meta, out, seed, rng)
        save_csv(hyp, f"hypotheses_seed{seed}.csv")
        save_csv(interval_table(meta, {k: v for k, v in cues.items() if "cue" not in k or "controller" in k},
                                rng, f"seed {seed}"), f"intervals_seed{seed}.csv")
        info_run = {"plan_commit": PLAN_COMMIT, "seed": seed, "minutes": (time.time() - t0) / 60,
                    "fold_seconds_total": float(out["choices"]["seconds"].sum()),
                    "machine": platform.platform(), "processor": platform.processor(), "cpus": os.cpu_count(),
                    "python": sys.version.split()[0]}
        json.dump(info_run, open(os.path.join(OUT, f"runtime_seed{seed}.json"), "w"), indent=2)
        log(f"seed {seed} done: " + "; ".join(f"{r.hypothesis}: {r.result}" for r in hyp.itertuples()))

def fogstar_cohort():
    ch = [f"ankleR_{s}_{a}" for s in ("acc", "gyro") for a in "xyz"]
    df = pd.read_csv(FOGSTAR, usecols=ch + ["timestamp", "fog", "activity", "subjectID", "sessionID", "taskID"])
    sos = signal.butter(3, (0.3, 15.0), btype="bandpass", fs=FS, output="sos")
    amap = {1: 2, 2: 0, 3: 1, 4: 1, 5: 0, 6: 3, 7: 3}
    rows, sig = [], {}
    for (s, ses, task), g in df.groupby(["subjectID", "sessionID", "taskID"], sort=False):
        t = g["timestamp"].to_numpy()
        finite = np.isfinite(g[ch].to_numpy(float)).all(1)

        brk = np.flatnonzero((np.diff(t) > 1.5 / FS) | (finite[1:] != finite[:-1])) + 1
        parts = [p_ for p_ in np.split(np.arange(len(g)), brk) if finite[p_[0]]]
        for k, part in enumerate(parts):
            n = len(part) // W
            if n < 2 * CTX:
                continue
            x = g[ch].to_numpy(float)[part][:n * W]
            x[:, :3] *= 9.80665
            key = (int(s), int(ses * 10000 + task * 100 + k))
            sig[key] = bandpass(signal.sosfiltfilt(sos, x, axis=0), CFG).astype(np.float32)
            f = g["fog"].to_numpy()[part][:n * W].reshape(n, W).sum(1) >= FOG_MIN
            a = g["activity"].to_numpy()[part][:n * W].reshape(n, W)
            am = [amap.get(int(np.bincount(r).argmax()), -1) for r in a]
            rows += [(key[0], key[1], i, 2 if f[i] else 1, am[i], -1) for i in range(n)]
    meta = pd.DataFrame(rows, columns=["subject", "seg", "pos", "y2", "act", "fog_type"])
    meta["act_ref"] = meta["act"].clip(lower=0)
    return meta, sig

def transfer(meta, sig, rep):
    X = features(meta, sig, rep)
    y2 = meta["y2"].to_numpy()
    yu = (relabel(meta, y2) != 0).astype(int)
    groups = meta["subject"].to_numpy()
    eligible = meta["pos"].to_numpy() >= CTX - 1
    pats = np.unique(groups)
    fm, fsig = fogstar_cohort()
    if rep == "AG4":
        XF = context(np.hstack([fast_extract(window_stack(fm, fsig, [0, 1, 2]), CFG),
                                fast_extract(window_stack(fm, fsig, [3, 4, 5]), CFG)]).astype(np.float32), fm)
    else:
        XF = context(fast_extract(magnitude_windows(fm, fsig), CFG).astype(np.float32), fm)
    oof, tr_all, test, feats = nested_scores(X, yu, eligible, groups, pats, np.arange(len(fm)),
                                             PRIMARY_SEED, Xtest=XF)
    th = select_rule(Ev(meta, y2, tr_all), oof, yu[tr_all], GRID)
    fy2 = fm["y2"].to_numpy()
    fev = Ev(fm, fy2, np.arange(len(fm)))
    cue = fev.hyst(test, *th)
    pt = loco_power_by_axis(meta, sig, set(pats.tolist()), axes=6)
    pf = loco_power_by_axis(fm, fsig, set(fm["subject"].unique().tolist()), axes=6)
    pt = np.r_[pt[:3] / pt[:3].sum(), pt[3:] / pt[3:].sum()]
    pf = np.r_[pf[:3] / pf[:3].sum(), pf[3:] / pf[3:].sum()]
    orient = {"twente_axis_share_locomotor_power": pt.round(4).tolist(),
              "fogstar_axis_share_locomotor_power": pf.round(4).tolist(),
              "correlation": float(np.corrcoef(pt, pf)[0, 1])}
    return fm, fy2, cue, [float(v) for v in th], orient

def stage_secondary():
    meta, sig, segeps, info = build_cohort()
    y2 = meta["y2"].to_numpy()
    rng = np.random.default_rng(4242)
    prim = run(meta, sig, PRIMARY_SEED)
    tables, pers = [], []

    for rep in ("ACC", "AG"):
        o = run(meta, sig, PRIMARY_SEED, rep=rep, with_move=False, with_fi=False, with_single=False)
        t, p = metrics_table(meta, y2, {f"controller {rep}": o["cues"]["controller"]}, f"representation {rep}")
        tables.append(t)

    for floor in (0.60, 0.80):
        cue = np.zeros(len(meta), bool)
        yu = (relabel(meta, y2) != 0).astype(int)
        for s, (oof, tr_all) in prim["oof"].items():
            th = select_rule(Ev(meta, y2, tr_all), oof, yu[tr_all], GRID, spec_min=floor)
            te = np.flatnonzero(meta["subject"].to_numpy() == s)
            cue[te] = Ev(meta, y2, te).hyst(prim["score"][te], *th)
        tables.append(metrics_table(meta, y2, {"controller": cue}, f"specificity floor {floor:.2f}")[0])

    for pw in (4, 12):
        o = run(meta, sig, PRIMARY_SEED, pre_w=pw, with_move=False, with_fi=False, with_single=False)
        tables.append(metrics_table(meta, y2, {"controller": o["cues"]["controller"]}, f"Pre-FoG {pw / 2:.0f} s")[0])

    for kind in ("union", "early", "late"):
        yv = np.zeros(len(meta), int)
        for (s, g), idx in meta.groupby(["subject", "seg"], sort=False).indices.items():
            eps, n = segeps[(s, g)]
            yv[idx] = np.where(fog_windows(eps, n, kind)[0], 2, 1)
        tables.append(metrics_table(meta, yv, {"controller": prim["cues"]["controller"]}, f"onset {kind}")[0])
    flagged = set()
    for (s, g), (eps, n) in segeps.items():
        for e in eps:
            if e["onset_width"] > 30 or not e["feasible"]:
                flagged.add((s, g, e["onset"] // W))
                flagged.add((s, g, e["onset"] // W + 1))
    pos_key = list(zip(meta["subject"], meta["seg"], meta["pos"]))

    def not_flagged(ev):
        return np.array([pos_key[i] not in flagged for i in ev.es], bool)
    tables.append(metrics_table(meta, y2, {"controller": prim["cues"]["controller"]}, "flagged episodes excluded", not_flagged)[0])

    strata = {
        "pre-onset standing": lambda ev: ev.has_pre & (ev.act[np.maximum(ev.es - 1, 0)] == 1),
        "pre-onset walking/turning/small steps": lambda ev: ev.has_pre & np.isin(ev.act[np.maximum(ev.es - 1, 0)], LOCO),
        "episodes < 2 s": lambda ev: (ev.ee - ev.es) < 4}
    for t_i, t in enumerate(FOG_TYPES):
        strata[f"FoG type {t}"] = (lambda ti: (lambda ev: ev.ftype[ev.es] == ti))(t_i)
    base = {"controller": prim["cues"]["controller"], "B-MOVE": prim["cues"]["move"]}
    for name, fn in strata.items():
        t, p = metrics_table(meta, y2, base, f"stratum: {name}", fn)
        tables.append(t)

    ev_all = Ev(meta, y2, np.arange(len(meta)))
    heavy = pd.Series(ev_all.esubj).value_counts().index[:3].tolist()
    keep = np.flatnonzero(~meta["subject"].isin(heavy).to_numpy())
    m2 = meta.iloc[keep].reset_index(drop=True)
    tables.append(metrics_table(m2, y2[keep], {k: v[keep] for k, v in base.items()},
                                f"without patients {heavy}")[0])
    save_csv(pd.concat(tables), "secondary_metrics.csv")
    log("secondary: tables 1-8 saved")

    if os.path.exists(FOGSTAR):
        tr_rows, notes = [], {}
        prim_ref = json.load(open(os.path.join(OUT, "refs_primary.json")))["primary_reference"]
        for rep in ("AG4", "MAG4"):
            fm, fy2, cue, th, orient = transfer(meta, sig, rep)
            t, p = metrics_table(fm, fy2, {f"transfer {rep}": cue}, "FoG-STAR right ankle")
            fev = Ev(fm, fy2, np.arange(len(fm)))
            frefs = Refs(fev, fm["act_ref"].to_numpy())
            for metric in ("coverage_%", "timely_lead1_%"):
                r = prim_ref.get(metric) or "R-CS"
                obs, mu, q95, pval = surrogate_test(frefs, r, cue, N_TEST_SURR, rng)[metric]
                t[f"{metric} reference ({r}) mean"] = mu
                t[f"{metric} reference p"] = pval
            tr_rows.append(t)
            notes[rep] = {"operating_point": th, "orientation_check": orient}
        save_csv(pd.concat(tr_rows), "secondary_transfer_fogstar.csv")
        json.dump(notes, open(os.path.join(OUT, "secondary_transfer_notes.json"), "w"), indent=2)
        log("secondary: FoG-STAR transfer saved")
    else:
        log("secondary: FoG STAR/sensor_data.csv not found; transfer skipped")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["refs", "primary", "seeds", "secondary"])
    args = ap.parse_args()
    os.makedirs(CK, exist_ok=True)
    log(f"stage {args.stage} started (plan commit {PLAN_COMMIT}{', QUICK TEST' if QUICK else ''})")
    if args.stage == "refs":
        stage_refs()
    elif args.stage == "primary":
        stage_primary()
    elif args.stage == "seeds":
        stage_primary(seeds=[s for s in SEEDS if s != PRIMARY_SEED])
    else:
        stage_secondary()
    log(f"stage {args.stage} finished")
