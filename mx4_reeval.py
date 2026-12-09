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
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import GroupKFold

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import mx3_twente as m3
from fast_features import fast_extract
from fog_pipeline import Config, bandpass

PLAN_COMMIT = "317c15f"
QUICK = os.environ.get("MX4_QUICK") == "1"
CTX, PRE_W, POST_W = 8, 8, 6
K_FEATS, MI_ROWS, SPEC_MIN = 23, 15000, 0.70
N_TREES = 10 if QUICK else 100
SEEDS, PRIMARY_SEED = [42, 1, 2, 3, 4], 42
N_NULL_REPS = 20 if QUICK else 400
N_REF_SURR = 20 if QUICK else 200
N_TEST_SURR = 50 if QUICK else 1000
N_FLIP = 2000 if QUICK else 100000
N_BOOT = 500 if QUICK else 5000
GAP = "2 s"
OUT = os.path.join(ROOT, "results_mx4_quick" if QUICK else "results_mx4")
KAGGLE = os.path.join(ROOT, "kaggle_fog")
FOGSTAR_CSV = os.path.join(ROOT, "FoG STAR", "sensor_data.csv")
LOCO = [2, 3, 4]

def log(cohort, msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + f"[{cohort}] " + msg
    print(line, flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "run_log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")

def runs_of(mask):
    e = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return list(zip(e[::2], e[1::2]))

def rec(subject, run, x, lab, fs, element, act=None, ftype=None, med=None):
    n = len(lab)
    return {"subject": int(subject), "run": int(run), "x": np.asarray(x, np.float64), "lab": lab.astype(np.int8),
            "fs": fs, "element": np.broadcast_to(np.asarray(element, dtype=object), (n,)),
            "act": np.full(n, -1, np.int8) if act is None else np.asarray(act).astype(np.int8),
            "ftype": np.full(n, -1, np.int8) if ftype is None else np.asarray(ftype).astype(np.int8),
            "med": med}

def merge_gaps(lab, fs, gap_s=2.0):
    lab = lab.copy()
    for a, b in runs_of(lab != 0):
        seg = lab[a:b]
        eps = runs_of(seg == 2)
        for (s1, e1), (s2, e2) in zip(eps[:-1], eps[1:]):
            if (s2 - e1) / fs < gap_s:
                seg[e1:s2] = 2
        lab[a:b] = seg
    return lab

def load_kaggle(folder):
    mp = pd.read_csv(os.path.join(KAGGLE, "daphnet_format", "kaggle_subject_mapping.csv"))
    mp = mp[mp.folder == folder]
    tasks = pd.read_csv(os.path.join(KAGGLE, "Competition Dataset", "tasks.csv"))
    out = []
    for r in mp.itertuples(index=False):
        path = os.path.join(KAGGLE, "Competition Dataset", "train", r.kind, r.Id + ".csv")
        if not os.path.exists(path):
            continue
        d = pd.read_csv(path)
        fs = 128 if r.kind == "tdcsfog" else 100
        scale = 1000.0 / 9.80665 if r.kind == "tdcsfog" else 1000.0
        if len(d) < 2 * fs:
            continue
        if r.kind == "notype":
            fog = d["Event"].to_numpy() > 0
            ftype = np.full(len(d), -1)
        else:
            ev = d[["StartHesitation", "Turn", "Walking"]].to_numpy()
            fog = ev.sum(1) > 0
            ftype = np.where(fog, ev.argmax(1), -1)
        valid = np.ones(len(d), bool)
        if r.kind in ("defog", "notype"):
            valid = d["Valid"].astype(bool).to_numpy() & d["Task"].astype(bool).to_numpy()
        lab = np.where(fog, 2, 1)
        lab[~valid] = 0
        lab = merge_gaps(lab, fs)
        x = d[["AccAP", "AccV", "AccML"]].to_numpy(float) * scale
        if r.kind == "tdcsfog":
            element = f"Test {int(r.Test)}"
        else:
            t = np.arange(len(d)) / fs
            element = np.full(len(d), "unassigned", dtype=object)
            for tk in tasks[tasks.Id == r.Id].itertuples(index=False):
                element[(t >= tk.Begin) & (t < tk.End)] = str(tk.Task)
        out.append(rec(int(r.S[1:3]), int(r.S[4:6]), x, lab, fs, element, ftype=ftype, med=str(r.Medication)))
    return out

def load_daphnet():
    from paths import DAPHNET_ROOT
    out = []
    for path in sorted(glob.glob(os.path.join(DAPHNET_ROOT, "S*R*.txt"))):
        a = pd.read_csv(path, sep=r"\s+", header=None).to_numpy(float)
        name = os.path.basename(path)
        s, r = int(name[1:3]), int(name[4:6])
        out.append(rec(s, r, a[:, 1:4], a[:, 10].astype(int), 64, f"run {r}"))
    return out

def load_multimodal():
    from li_io import read_task, subject_from_folder
    from paths import LI_RAW_ROOT
    files = sorted(glob.glob(os.path.join(LI_RAW_ROOT, "**", "task_*.txt"), recursive=True))
    run_no, out = {}, []
    for f in files:
        fo = os.path.relpath(os.path.dirname(f), LI_RAW_ROOT)
        s = subject_from_folder(fo, {})
        arr = read_task(f)
        if arr.shape[1] != 60:
            continue
        run_no[s] = run_no.get(s, 0) + 1
        zero = lambda a: np.mean(np.all(np.abs(a) < 1e-12, axis=1))
        base = 31 if (zero(arr[:, 31:34]) < 0.5 or zero(arr[:, 38:41]) >= 0.5) else 38
        x = arr[:, base:base + 6]
        lab = np.where(arr[:, -1] > 0.5, 2, 1)
        lab[np.all(np.abs(arr[:, base:base + 3]) < 1e-12, axis=1)] = 0
        out.append(rec(s, run_no[s], x, lab, 500, os.path.basename(f)[:-4]))
    return out

def load_fogstar():
    acc = [f"ankle{s}_acc_{a}" for s in "LR" for a in "xyz"]
    gyr = [f"ankle{s}_gyro_{a}" for s in "LR" for a in "xyz"]
    df = pd.read_csv(FOGSTAR_CSV, usecols=acc + gyr + ["timestamp", "fog", "fog_severity", "activity",
                                                       "subjectID", "sessionID", "taskID"])
    fog = pd.to_numeric(df["fog"], errors="coerce").fillna(0).to_numpy() > 0
    sev = pd.to_numeric(df["fog_severity"], errors="coerce").fillna(0).to_numpy().astype(int)
    amap = {1: 2, 2: 0, 3: 1, 4: 1, 5: 0, 6: 3, 7: 3}
    act_all = df["activity"].map(amap).fillna(-1).to_numpy().astype(int)
    subj = df["subjectID"].to_numpy()
    side = {}
    for s in np.unique(subj):
        k = subj == s
        nl = df.loc[k, acc[:3]].isna().any(axis=1).mean()
        nr = df.loc[k, acc[3:]].isna().any(axis=1).mean()
        side[s] = "L" if nl <= nr else "R"
    tim = df["timestamp"].to_numpy()
    run_no, out = {}, []
    for (s, sess, task), idx in df.groupby(["subjectID", "sessionID", "taskID"], sort=True).indices.items():
        idx = np.sort(idx)
        idx = idx[np.argsort(tim[idx], kind="stable")]
        if len(idx) < 120:
            continue
        cols = [f"ankle{side[s]}_acc_{a}" for a in "xyz"] + [f"ankle{side[s]}_gyro_{a}" for a in "xyz"]
        x = df[cols].to_numpy(float)[idx]
        x[:, :3] *= 1000.0
        lab = np.where(fog[idx], 2, 1)
        bad = np.isnan(x).any(1)
        bad = np.convolve(bad.astype(int), np.ones(21, int), mode="same") > 0
        lab[bad] = 0
        x = np.nan_to_num(x)
        run_no[s] = run_no.get(s, 0) + 1
        ft = np.where(fog[idx] & (sev[idx] > 0), sev[idx] - 1, -1)
        out.append(rec(s, run_no[s], x, lab, 60, f"task {int(task)}", act=act_all[idx], ftype=ft))
    return out

COHORTS = {
    "daphnet": {"label": "DAPHNET", "load": load_daphnet, "fs": 64, "groups": [[0, 1, 2]]},
    "multimodal": {"label": "Multimodal FoG", "load": load_multimodal, "fs": 500, "groups": [[0, 1, 2], [3, 4, 5]]},
    "fogstar": {"label": "FoG-STAR", "load": load_fogstar, "fs": 60, "groups": [[0, 1, 2], [3, 4, 5]]},
    "tdcsfog": {"label": "tdcsfog (laboratory)", "load": lambda: load_kaggle("tdcsfog_back"), "fs": 128,
                "groups": [[0, 1, 2]]},
    "defog": {"label": "defog (home)", "load": lambda: load_kaggle("defog_back"), "fs": 100, "groups": [[0, 1, 2]]},
}

def majority(v, ignore=-1):
    v = v[v != ignore]
    if len(v) == 0:
        return ignore
    vals, cnt = np.unique(v, return_counts=True)
    return vals[cnt.argmax()]

def build(cohort):
    ck = os.path.join(OUT, cohort, "checkpoints")
    os.makedirs(ck, exist_ok=True)
    path = os.path.join(ck, "cohort.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    spec = COHORTS[cohort]
    recs = spec["load"]()
    if QUICK:
        keep = sorted({r["subject"] for r in recs})[:6]
        recs = [r for r in recs if r["subject"] in keep]
    fs = spec["fs"]
    W = fs // 2
    cfg = Config(fs=fs, causal_filter=True)
    fog_min = int(round(0.3 * fs))
    rows, sig = [], {}
    codes = {}
    for r in recs:
        for k, (a, b) in enumerate(runs_of(r["lab"] != 0)):
            if b - a < 3 * W:
                continue
            n = (b - a) // W
            seg = r["run"] * 100000 + k
            sig[(r["subject"], seg)] = bandpass(r["x"][a:b], cfg)[:n * W].astype(np.float32)
            lab = r["lab"][a:a + n * W].reshape(n, W)
            el = r["element"][a:a + n * W].reshape(n, W)
            ac = r["act"][a:a + n * W].reshape(n, W)
            ft = r["ftype"][a:a + n * W].reshape(n, W)
            for i in range(n):
                e = majority(np.asarray(el[i], dtype=object), ignore=None)
                rows.append((r["subject"], seg, i, 2 if int((lab[i] == 2).sum()) >= fog_min else 1,
                             int(majority(ac[i])), int(majority(np.where(lab[i] == 2, ft[i], -1))),
                             codes.setdefault(str(e), len(codes)), {"off": 0, "on": 1}.get(str(r["med"]).lower(), -1),
                             r["run"]))
    meta = pd.DataFrame(rows, columns=["subject", "seg", "pos", "y2", "act", "fog_type", "element", "med", "run"])
    if cohort == "fogstar":
        a = meta["act"].where(meta["act"] >= 0)
        ref = a.groupby([meta["subject"], meta["seg"]]).ffill().groupby([meta["subject"], meta["seg"]]).bfill()
        meta["act_ref"] = ref.fillna(1).astype(int)
    else:
        meta["act_ref"] = meta["element"]
        meta["act"] = -1
    assert meta["act_ref"].max() < 100, "too many strata for the reference key"
    info = {"cohort": spec["label"], "patients": int(meta.subject.nunique()), "hours": len(meta) * 0.5 / 3600,
            "fog_windows_%": float(100 * (meta.y2 == 2).mean()), "fs": fs, "elements": {v: k for k, v in codes.items()}}
    out = (meta, sig, info)
    pickle.dump(out, open(path, "wb"), protocol=4)
    log(cohort, f"built: {info['patients']} patients, {info['hours']:.2f} h, FoG {info['fog_windows_%']:.1f}% of windows")
    return out

def features(cohort, meta, sig, rep="F4"):
    ck = os.path.join(OUT, cohort, "checkpoints")
    p4 = os.path.join(ck, "features_F4.npy")
    if not os.path.exists(p4):
        spec = COHORTS[cohort]
        fs, W = spec["fs"], spec["fs"] // 2
        cfg = Config(fs=fs, causal_filter=True)
        blocks = []
        for g in spec["groups"]:
            wins = np.zeros((len(meta), W, len(g)), np.float32)
            for (s, seg), idx in meta.groupby(["subject", "seg"], sort=False).indices.items():
                wins[idx] = sig[(s, seg)][:, g].reshape(-1, W, len(g))[meta["pos"].to_numpy()[idx]]
            blocks.append(fast_extract(wins, cfg).astype(np.float32))
            del wins
        np.save(p4, m3.context(np.hstack(blocks), meta))
    F4 = np.load(p4)
    if rep == "F4":
        return F4
    return np.ascontiguousarray(F4[:, :F4.shape[1] // 3])

def freeze_index(cohort, meta, sig, axis):
    fs = COHORTS[cohort]["fs"]
    W = fs // 2
    n = 8 * W
    nfft = int(2 ** np.ceil(np.log2(n)))
    FI = np.zeros(len(meta), np.float32)
    PW = np.zeros(len(meta), np.float32)
    for (s, seg), idx in meta.groupby(["subject", "seg"], sort=False).indices.items():
        x = np.r_[np.zeros(n), sig[(s, seg)][:, axis].astype(np.float64)]
        ends = (meta["pos"].to_numpy()[idx] + 1) * W
        for c in range(0, len(ends), 2000):
            e = ends[c:c + 2000]
            segs = np.stack([x[k:k + n] for k in e])
            f, P = signal.periodogram(segs, fs=fs, nfft=nfft, window="hann", detrend="constant", axis=1)
            loco = P[:, (f >= 0.5) & (f < 3)].sum(1)
            frz = P[:, (f >= 3) & (f < 8)].sum(1)
            FI[idx[c:c + 2000]] = frz / (loco + 1e-12)
            PW[idx[c:c + 2000]] = frz + loco
    return FI, PW

def loco_axis(cohort, sig, subjects):
    fs = COHORTS[cohort]["fs"]
    p = np.zeros(3)
    for (s, seg), x in sig.items():
        if s in subjects and len(x) >= 4 * fs:
            f, P = signal.welch(x[:, :3], fs=fs, nperseg=4 * fs, axis=0)
            p += P[(f >= 0.5) & (f < 3)].sum(0)
    return int(np.argmax(p))

def mi_rank(X, y, seed):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y)) if len(y) <= MI_ROWS else np.sort(rng.choice(len(y), MI_ROWS, replace=False))
    Xs, ys = np.asarray(X[idx], np.float64), y[idx]
    chunks = np.array_split(np.arange(Xs.shape[1]), min(8, Xs.shape[1]))
    mi = Parallel(n_jobs=-1)(delayed(mutual_info_classif)(Xs[:, c], ys, random_state=seed) for c in chunks)
    return np.argsort(-np.concatenate(mi), kind="stable")

def fit_predict(X, y, rows, pred_idx, seed):
    Xtr = np.asarray(X[rows], np.float32)
    yt = y[rows]
    feats = mi_rank(Xtr, yt, seed)[:K_FEATS]
    w = np.where(yt == 1, len(yt) / (2 * max(yt.sum(), 1)), len(yt) / (2 * max((yt == 0).sum(), 1)))
    rf = RandomForestClassifier(n_estimators=N_TREES, n_jobs=-1, random_state=seed)
    rf.fit(Xtr[:, feats], yt, sample_weight=w)
    del Xtr
    P = rf.predict_proba(np.asarray(X[pred_idx], np.float32)[:, feats])
    return (P[:, list(rf.classes_).index(1)] if 1 in rf.classes_ else np.zeros(len(pred_idx))), feats

def nested(X, y, eligible, groups, train_pat, test_idx, seed):
    tr_all = np.flatnonzero(np.isin(groups, train_pat))
    oof = np.zeros(len(y), np.float32)
    pats = np.array(sorted(train_pat))
    for a, bb in GroupKFold(3).split(pats, groups=pats):
        rows = np.flatnonzero(np.isin(groups, pats[a]) & eligible)
        pred = np.flatnonzero(np.isin(groups, pats[bb]))
        oof[pred], _ = fit_predict(X, y, rows, pred, seed)
    rows = np.flatnonzero(np.isin(groups, train_pat) & eligible)
    test, feats = fit_predict(X, y, rows, test_idx, seed)
    return oof[tr_all], tr_all, test, feats

def run(cohort, meta, sig, seed, rep="F4", pre_w=PRE_W, with_fi=False, with_single=True):
    tag = f"{rep}_pre{pre_w}_seed{seed}"
    ck = os.path.join(OUT, cohort, "checkpoints")
    path = os.path.join(ck, f"run_{tag}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    X = features(cohort, meta, sig, rep)
    y2 = meta["y2"].to_numpy()
    yu = (m3.relabel(meta, y2, pre_w, POST_W) != 0).astype(int)
    groups = meta["subject"].to_numpy()
    eligible = meta["pos"].to_numpy() >= CTX - 1
    n = len(meta)
    cues = {k: np.zeros(n, bool) for k in ("controller", "single", "fi")}
    score = np.zeros(n, np.float32)
    oof_store, choices = {}, []
    fi_cache = {}
    for s in np.unique(groups):
        fck = os.path.join(ck, f"fold_{tag}_{s}.pkl")
        if os.path.exists(fck):
            res = pickle.load(open(fck, "rb"))
        else:
            t0 = time.time()
            te = np.flatnonzero(groups == s)
            train_pat = np.unique(groups[groups != s])
            oof, tr_all, test, feats = nested(X, yu, eligible, groups, train_pat, te, seed)
            ev_tr = m3.Ev(meta, y2, tr_all)
            th = m3.select_rule(ev_tr, oof, yu[tr_all], m3.GRID)
            res = {"subject": s, "test_idx": te, "test_score": test, "oof": oof, "tr_all": tr_all, "th": th,
                   "feats": feats}
            if with_single:
                res["th_single"] = m3.select_rule(ev_tr, oof, yu[tr_all], m3.SINGLE)
            if with_fi:
                axis = loco_axis(cohort, sig, set(train_pat.tolist()))
                if axis not in fi_cache:
                    fi_cache[axis] = freeze_index(cohort, meta, sig, axis)
                FIa, PWa = fi_cache[axis]
                fq = np.quantile(FIa[tr_all], np.arange(0.50, 0.99, 0.04))
                pq = np.quantile(PWa[tr_all], [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
                best, bv = (fq[0], pq[0]), (-1, -1.0)
                for a_ in fq:
                    for b_ in pq:
                        sens, spec, f1 = m3.window_rates(yu[tr_all], (FIa[tr_all] >= a_) & (PWa[tr_all] >= b_))
                        v = (1, f1) if spec >= SPEC_MIN else (0, 0.5 * (sens + spec))
                        if v > bv:
                            best, bv = (a_, b_), v
                res["fi"] = {"axis": axis, "th": [float(best[0]), float(best[1])]}
                res["fi_cue"] = (FIa[te] >= best[0]) & (PWa[te] >= best[1])
            res["seconds"] = time.time() - t0
            pickle.dump(res, open(fck, "wb"), protocol=4)
            log(cohort, f"{tag} patient {s}: {res['seconds']:.0f} s, operating point {res['th']}")
        te = res["test_idx"]
        ev_te = m3.Ev(meta, y2, te)
        score[te] = res["test_score"]
        cues["controller"][te] = ev_te.hyst(res["test_score"], *res["th"])
        if with_single:
            cues["single"][te] = ev_te.hyst(res["test_score"], *res["th_single"])
        if with_fi:
            cues["fi"][te] = res["fi_cue"]
        oof_store[s] = (res["oof"], res["tr_all"])
        choices.append({k: (str(v) if isinstance(v, (tuple, dict, list, np.ndarray)) else v)
                        for k, v in res.items() if k not in ("test_idx", "test_score", "oof", "tr_all", "fi_cue")})
    out = {"cues": cues, "score": score, "oof": oof_store, "choices": pd.DataFrame(choices)}
    pickle.dump(out, open(path, "wb"), protocol=4)
    return out

class FastRefs:

    def __init__(self, ev, act_ref, element=None):
        self.ev = ev
        self.base = m3.Refs(ev, act_ref)
        E = len(ev.es)
        lens = ev.ee - ev.es
        self.ep_idx = np.concatenate([np.arange(a, b) for a, b in zip(ev.es, ev.ee)]) if E else np.zeros(0, int)
        self.ep_ptr = np.r_[0, np.cumsum(lens)[:-1]] if E else np.zeros(0, int)
        self.back_ok = ev.back >= 0
        self.back_idx = np.where(self.back_ok, ev.back, 0)
        self.need = np.r_[self.ep_idx, self.back_idx.ravel()]
        b = self.base
        self.n_ep = len(self.ep_idx)
        self.pos_n = b.pos[self.need]
        self.start_n = ev.seg_start[self.need]
        self.len_n = ev.seg_len[self.need]
        self.seg_n = b.seg_of[self.need]
        self.g_n = b.gid[self.need]
        self.rank_n = b.rank[self.need]
        self.al = None
        if element is not None:
            el = np.asarray(element)
            start = ev.first | np.r_[True, el[1:] != el[:-1]]
            inst = np.cumsum(start) - 1
            ist = np.flatnonzero(start)
            self.al = {"inst_n": inst[self.need], "off_n": (np.arange(ev.n) - ist[inst])[self.need], "ist": ist,
                       "ilen": np.diff(np.r_[ist, ev.n]), "ityp": el[ist], "ipat": ev.subj[ist]}

    def _donors(self, rng):
        a = self.al
        donor = np.arange(len(a["ist"]))
        for t in np.unique(a["ityp"]):
            idx = np.flatnonzero(a["ityp"] == t)
            if len(idx) < 2:
                continue
            for _ in range(20):
                p = rng.permutation(idx)
                d = np.roll(p, -1)
                if not np.any(a["ipat"][p] == a["ipat"][d]):
                    break
            donor[p] = d
        return donor

    def _metrics(self, v):
        ev = self.ev
        e = max(len(ev.es), 1)
        det = np.add.reduceat(v[:self.n_ep].astype(np.int64), self.ep_ptr) > 0 if self.n_ep else np.zeros(0, bool)
        bk = v[self.n_ep:].reshape(self.back_idx.shape) & self.back_ok
        streak = np.cumprod(bk, axis=1).sum(1)
        lead1 = ev.has_pre & bk[:, 0] & (streak >= 2) & (streak <= m3.PRE_W)
        return {"coverage_%": 100 * det.sum() / e, "timely_lead1_%": 100 * lead1.sum() / e}

    def surrogate_values(self, name, cue, rng):
        b = self.base
        if name == "R-ALIGN":
            a = self.al
            j = self._donors(rng)[a["inst_n"]]
            return cue[a["ist"][j] + a["off_n"] % a["ilen"][j]]
        if name in ("R-CS", "R-J4"):
            L = b.seglen_by_id
            if name == "R-CS":
                k = (rng.random(b.nseg) * (L - 1)).astype(int) + 1
                k[L < 16] = 0
            else:
                k = rng.integers(1, 9, b.nseg) * rng.choice([-1, 1], b.nseg)
            src = self.start_n + (self.pos_n - k[self.seg_n]) % self.len_n
        else:
            L = b.glen
            k = (rng.random(len(L)) * np.maximum(L - 1, 1)).astype(int) + 1
            k[L < 2] = 0
            src = b.order[b.gstart[self.g_n] + (self.rank_n - k[self.g_n]) % L[self.g_n]]
        return cue[src]

    def test(self, name, cue, n, rng):
        obs = m3.fast_metrics(self.ev, cue)
        null = [self._metrics(self.surrogate_values(name, cue, rng)) for _ in range(n)]
        out = {}
        for k in obs:
            v = np.array([d[k] for d in null])
            out[k] = (obs[k], float(v.mean()), float(np.quantile(v, 0.95)), (1 + int((v >= obs[k]).sum())) / (1 + n))
        return out

def ratio_bca(num, den, scale, rng, n_boot, floor=None, hours=False, alpha=0.05):
    n = len(num)
    num, den = np.asarray(num, float), np.asarray(den, float)

    def stat(sn, sd):
        if hours:
            return sn / (sd * 0.5 / 3600)
        sd = np.maximum(sd, floor) if floor is not None else sd
        return scale * sn / sd
    theta = float(stat(num.sum(), den.sum()))
    idx = rng.integers(0, n, (n_boot, n))
    boots = stat(num[idx].sum(1), den[idx].sum(1))
    jack = stat(num.sum() - num, den.sum() - den)
    z0 = m3.norm.ppf(np.clip((boots < theta).mean() + 0.5 * (boots == theta).mean(), 1e-6, 1 - 1e-6))
    d = jack.mean() - jack
    acc = (d ** 3).sum() / (6 * ((d ** 2).sum() ** 1.5) + 1e-12)
    out = []
    for q in (alpha / 2, 1 - alpha / 2):
        z = m3.norm.ppf(q)
        a2 = m3.norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z)))
        out.append(float(np.quantile(boots, np.clip(a2, 0, 1))))
    return theta, out[0], out[1]

def metric_bca(c, metric, rng, n_boot):
    if metric == "coverage_%":
        return ratio_bca(c["detected"], c["episodes"], 100, rng, n_boot, floor=1)
    if metric == "timely_lead1_%":
        return ratio_bca(c["timely_lead1"], c["episodes"], 100, rng, n_boot, floor=1)
    if metric == "cue_on_%":
        return ratio_bca(c["on_windows"], c["windows"], 100, rng, n_boot)
    return ratio_bca(c[f"false_deliveries_{GAP}"], c["windows"], 1, rng, n_boot, hours=True)

def gen_gtask(ev, element, rng):
    starts = np.flatnonzero(ev.first | np.r_[True, element[1:] != element[:-1]])
    k = int(rng.integers(0, 21))
    st = starts + k
    st = st[(st < ev.seg_start[starts] + ev.seg_len[starts])]
    lens = rng.geometric(1 / 6.0, len(st))
    ends = np.minimum(st + lens, ev.seg_start[st] + ev.seg_len[st])
    d = np.zeros(ev.n + 1, int)
    np.add.at(d, st, 1)
    np.add.at(d, ends, -1)
    task = np.cumsum(d)[:-1] > 0
    target = rng.uniform(0.2, 0.4)
    bg = m3.markov(ev.n, rng, max(0.01, min(0.9, target - task.mean())))
    return task | bg

def stage_refs(cohort):
    meta, sig, info = build(cohort)
    d = os.path.join(OUT, cohort)
    json.dump(info, open(os.path.join(d, "cohort_description.json"), "w"), indent=2, default=str)
    y2 = meta["y2"].to_numpy()
    ev = m3.Ev(meta, y2, np.arange(len(meta)))
    refs = FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy())
    rng = np.random.default_rng(20261209)
    element = meta["element"].to_numpy()
    gens = {"G0": lambda: m3.gen_G0(ev, rng), "G-TASK": lambda: gen_gtask(ev, element, rng),
            "G-ANT": lambda: m3.gen_GANT(ev, rng)}
    if cohort == "fogstar":
        gens["G-ACT"] = lambda: m3.gen_GACT(ev, meta["act"].to_numpy(), rng)
    rows, calib = [], []
    for g, fn in gens.items():
        t0 = time.time()
        for rep in range(N_NULL_REPS):
            cue = fn()
            for r in ("R-CS", "R-J4", "R-STRAT"):
                for k, (obs, mu, q95, p) in refs.test(r, cue, N_REF_SURR, rng).items():
                    rows.append({"generator": g, "rep": rep, "reference": r, "metric": k, "p": p})
            if g == "G0":
                c = ev.counts(m3.markov(ev.n, rng, 0.30))
                recd = {"rep": rep}
                for m in ("coverage_%", "timely_lead1_%", "cue_on_%", "false_deliveries_per_h"):
                    th, lo, hi = metric_bca(c, m, rng, min(N_BOOT, 2000))
                    recd.update({f"{m}_est": th, f"{m}_lo": lo, f"{m}_hi": hi})
                calib.append(recd)
        log(cohort, f"refs: {g} done ({(time.time() - t0) / 60:.1f} min)")
        pd.DataFrame(rows).to_csv(os.path.join(d, "refs_raw_pvalues.csv"), index=False)
    df = pd.DataFrame(rows)
    rate = df.assign(rej=df.p <= 0.05).groupby(["generator", "reference", "metric"])["rej"].mean().unstack(0)
    tol = 0.05 + 2 * np.sqrt(0.05 * 0.95 / N_NULL_REPS)
    nulls = [g for g in gens if g != "G-ANT"]
    rate["eligible"] = (rate[nulls] <= tol).all(axis=1)
    rate = rate.reset_index()
    rate.to_csv(os.path.join(d, "refs_validation.csv"), index=False)
    primary = {}
    for m, g in rate.groupby("metric"):
        el = g[g.eligible]
        if len(el) == 0:
            primary[m] = None
        else:
            el = el.assign(tie=(el.reference == "R-STRAT").astype(int)).sort_values(["G-ANT", "tie"], ascending=False)
            primary[m] = el.iloc[0]["reference"]
    json.dump({"primary_reference": primary, "tolerance": tol, "plan_commit": PLAN_COMMIT},
              open(os.path.join(d, "refs_primary.json"), "w"), indent=2)
    cal = pd.DataFrame(calib)
    cov = {m: float(((cal[f"{m}_lo"] <= cal[f"{m}_est"].mean()) & (cal[f"{m}_hi"] >= cal[f"{m}_est"].mean())).mean())
           for m in ("coverage_%", "timely_lead1_%", "cue_on_%", "false_deliveries_per_h")}
    json.dump({"bca_95_coverage_under_G0": cov, "reps": len(cal)},
              open(os.path.join(d, "refs_interval_calibration.json"), "w"), indent=2)
    log(cohort, f"refs: primary reference {primary}; BCa coverage under G0 {cov}")

def hypotheses(cohort, meta, out, seed, rng):
    d = os.path.join(OUT, cohort)
    y2 = meta["y2"].to_numpy()
    ev = m3.Ev(meta, y2, np.arange(len(meta)))
    prim = json.load(open(os.path.join(d, "refs_primary.json")))["primary_reference"]
    refs = FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy())
    cue = out["cues"]
    rows = []
    for h, metric in (("K1 detection", "coverage_%"), ("K2 anticipation", "timely_lead1_%")):
        r = prim.get(metric)
        if r is None:
            rows.append({"hypothesis": h, "comparison": "no eligible chance reference", "p_raw": np.nan})
            continue
        obs, mu, q95, p = refs.test(r, cue["controller"], N_TEST_SURR, rng)[metric]
        rows.append({"hypothesis": h, "comparison": f"controller vs {r}", "observed": obs, "reference_mean": mu,
                     "reference_95th": q95, "difference": obs - mu, "p_raw": p})
    cc, cs = ev.counts(cue["controller"]), ev.counts(cue["single"])
    k = f"false_deliveries_{GAP}"
    hours = cc["windows"].sum() * 0.5 / 3600
    obs, p = m3.sign_flip((cs[k] - cc[k]).to_numpy(), hours, rng, n=N_FLIP)
    th, lo, hi = ratio_bca((cs[k] - cc[k]).to_numpy(), cc["windows"].to_numpy(), 1, rng, N_BOOT, hours=True)
    t2, lo2, hi2 = ratio_bca((cc["timely_lead1"] - cs["timely_lead1"]).to_numpy(), cc["episodes"].to_numpy(), 100,
                             rng, N_BOOT, floor=1)
    rows.append({"hypothesis": "K3 hysteresis", "comparison": "single threshold - hysteresis, false deliveries/h",
                 "observed": obs, "ci_low": lo, "ci_high": hi, "p_raw": p,
                 "cost_timely_lead1_pp (hysteresis - single)": t2, "cost_ci_low": lo2, "cost_ci_high": hi2})
    df = pd.DataFrame(rows)
    df.insert(0, "cohort", COHORTS[cohort]["label"])
    df["seed"] = seed
    return df

def intervals(meta, cues, rng, label):
    y2 = meta["y2"].to_numpy()
    ev = m3.Ev(meta, y2, np.arange(len(meta)))
    rows = []
    for name, cue in cues.items():
        c = ev.counts(cue)
        for m in ("coverage_%", "timely_lead1_%", "cue_on_%", "false_deliveries_per_h"):
            th, lo, hi = metric_bca(c, m, rng, N_BOOT)
            rows.append({"analysis": label, "controller": name, "metric": m, "estimate": th, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)

def stage_primary(cohort, seeds=(PRIMARY_SEED,)):
    d = os.path.join(OUT, cohort)
    if not os.path.exists(os.path.join(d, "refs_primary.json")):
        sys.exit(f"Run 'refs --cohort {cohort}' first (plan section 5).")
    meta, sig, info = build(cohort)
    y2 = meta["y2"].to_numpy()
    for seed in seeds:
        t0 = time.time()
        rng = np.random.default_rng(seed + 1000)
        out = run(cohort, meta, sig, seed, with_fi=(seed == PRIMARY_SEED))
        cues = {"controller (hysteresis)": out["cues"]["controller"], "single threshold": out["cues"]["single"]}
        if seed == PRIMARY_SEED:
            cues["freeze index (Baechlin 2010)"] = out["cues"]["fi"]
            cues.update(m3.fragmentation_refs(meta, y2, out["cues"]["controller"], rng))
        mt, per = m3.metrics_table(meta, y2, cues, f"seed {seed}")
        mt.insert(0, "cohort", info["cohort"])
        mt.to_csv(os.path.join(d, f"metrics_seed{seed}.csv"), index=False)
        per.to_csv(os.path.join(d, f"per_patient_seed{seed}.csv"), index=False)
        out["choices"].to_csv(os.path.join(d, f"choices_seed{seed}.csv"), index=False)
        hyp = hypotheses(cohort, meta, out, seed, rng)
        hyp.to_csv(os.path.join(d, f"hypotheses_seed{seed}.csv"), index=False)
        main = {k: v for k, v in cues.items() if not k.startswith(("continuous", "random"))}
        intervals(meta, main, rng, f"seed {seed}").to_csv(os.path.join(d, f"intervals_seed{seed}.csv"), index=False)
        json.dump({"plan_commit": PLAN_COMMIT, "cohort": cohort, "seed": seed, "minutes": (time.time() - t0) / 60,
                   "fold_seconds_total": float(out["choices"]["seconds"].sum()), "machine": platform.node(),
                   "platform": platform.platform(), "processor": platform.processor(), "cpus": os.cpu_count(),
                   "python": sys.version.split()[0]},
                  open(os.path.join(d, f"runtime_seed{seed}.json"), "w"), indent=2)
        log(cohort, f"seed {seed} done: " + "; ".join(f"{r.hypothesis}: p={r.p_raw:.4g}" for r in hyp.itertuples()))

def select_primary(rate):
    primary = {}
    for m, g in rate.groupby("metric"):
        el = g[g.eligible]
        if len(el) == 0:
            primary[m] = None
        else:
            el = el.assign(tie=(el.reference == "R-STRAT").astype(int)).sort_values(["G-ANT", "tie"], ascending=False)
            primary[m] = el.iloc[0]["reference"]
    return primary

def stage_refs_align(cohort):
    d = os.path.join(OUT, cohort)
    meta, sig, info = build(cohort)
    y2 = meta["y2"].to_numpy()
    ev = m3.Ev(meta, y2, np.arange(len(meta)))
    element = meta["element"].to_numpy()
    refs = FastRefs(ev, meta["act_ref"].to_numpy(), element)
    rng = np.random.default_rng(20261212)
    gens = {"G0": lambda: m3.gen_G0(ev, rng), "G-TASK": lambda: gen_gtask(ev, element, rng),
            "G-ANT": lambda: m3.gen_GANT(ev, rng)}
    if cohort == "fogstar":
        gens["G-ACT"] = lambda: m3.gen_GACT(ev, meta["act"].to_numpy(), rng)
    rows = []
    for g, fn in gens.items():
        t0 = time.time()
        for rep in range(N_NULL_REPS):
            for k, (obs, mu, q95, p) in refs.test("R-ALIGN", fn(), N_REF_SURR, rng).items():
                rows.append({"generator": g, "rep": rep, "reference": "R-ALIGN", "metric": k, "p": p})
        log(cohort, f"refs R-ALIGN: {g} done ({(time.time() - t0) / 60:.1f} min)")
    for f in ("refs_validation.csv", "refs_primary.json"):
        first = os.path.join(d, f.replace(".", "_first.", 1))
        if not os.path.exists(first):
            os.replace(os.path.join(d, f), first)
    df = pd.concat([pd.read_csv(os.path.join(d, "refs_raw_pvalues.csv")), pd.DataFrame(rows)], ignore_index=True)
    df.to_csv(os.path.join(d, "refs_raw_pvalues_with_align.csv"), index=False)
    rate = df.assign(rej=df.p <= 0.05).groupby(["generator", "reference", "metric"])["rej"].mean().unstack(0)
    tol = 0.05 + 2 * np.sqrt(0.05 * 0.95 / N_NULL_REPS)
    nulls = [g for g in gens if g != "G-ANT"]
    rate["eligible"] = (rate[nulls] <= tol).all(axis=1)
    rate = rate.reset_index()
    rate.to_csv(os.path.join(d, "refs_validation.csv"), index=False)
    primary = select_primary(rate)
    json.dump({"primary_reference": primary, "tolerance": tol, "plan_commit": PLAN_COMMIT},
              open(os.path.join(d, "refs_primary.json"), "w"), indent=2)
    log(cohort, f"refs with R-ALIGN: primary reference {primary}")

def stage_tests(cohort):
    d = os.path.join(OUT, cohort)
    meta, sig, info = build(cohort)
    y2 = meta["y2"].to_numpy()
    ev = m3.Ev(meta, y2, np.arange(len(meta)))
    old = json.load(open(os.path.join(d, "refs_primary_first.json")))["primary_reference"]
    new = json.load(open(os.path.join(d, "refs_primary.json")))["primary_reference"]
    hf, first = os.path.join(d, f"hypotheses_seed{PRIMARY_SEED}.csv"), os.path.join(d, f"hypotheses_seed{PRIMARY_SEED}_first.csv")
    if not os.path.exists(first):
        os.replace(hf, first)
    hyp = pd.read_csv(first)
    cue = pickle.load(open(os.path.join(d, "checkpoints", f"run_F4_pre8_seed{PRIMARY_SEED}.pkl"), "rb"))["cues"]
    refs = FastRefs(ev, meta["act_ref"].to_numpy(), meta["element"].to_numpy())
    rng = np.random.default_rng(PRIMARY_SEED + 3000)
    for h, metric in (("K1 detection", "coverage_%"), ("K2 anticipation", "timely_lead1_%")):
        if old.get(metric) == new.get(metric):
            continue
        i = hyp.index[hyp.hypothesis == h][0]
        r = new.get(metric)
        if r is None:
            row = {"comparison": "no eligible chance reference", "observed": np.nan, "reference_mean": np.nan,
                   "reference_95th": np.nan, "difference": np.nan, "p_raw": np.nan}
        else:
            obs, mu, q95, p = refs.test(r, cue["controller"], N_TEST_SURR, rng)[metric]
            row = {"comparison": f"controller vs {r}", "observed": obs, "reference_mean": mu,
                   "reference_95th": q95, "difference": obs - mu, "p_raw": p}
        for k, v in row.items():
            hyp.loc[i, k] = v
    hyp.to_csv(hf, index=False)
    log(cohort, "tests: " + "; ".join(f"{r.hypothesis}: {r.comparison}, p={r.p_raw:.4g}" for r in hyp.itertuples()))

def stage_secondary(cohort):
    d = os.path.join(OUT, cohort)
    meta, sig, info = build(cohort)
    y2 = meta["y2"].to_numpy()
    prim = run(cohort, meta, sig, PRIMARY_SEED, with_fi=True)
    tables = []
    o = run(cohort, meta, sig, PRIMARY_SEED, rep="F05", with_single=False)
    tables.append(m3.metrics_table(meta, y2, {"controller": o["cues"]["controller"]}, "window features only")[0])
    yu = (m3.relabel(meta, y2) != 0).astype(int)
    for floor in (0.60, 0.80):
        cue = np.zeros(len(meta), bool)
        for s, (oof, tr_all) in prim["oof"].items():
            th = m3.select_rule(m3.Ev(meta, y2, tr_all), oof, yu[tr_all], m3.GRID, spec_min=floor)
            te = np.flatnonzero(meta["subject"].to_numpy() == s)
            cue[te] = m3.Ev(meta, y2, te).hyst(prim["score"][te], *th)
        tables.append(m3.metrics_table(meta, y2, {"controller": cue}, f"specificity floor {floor:.2f}")[0])
    for pw in (4, 12):
        o = run(cohort, meta, sig, PRIMARY_SEED, pre_w=pw, with_single=False)
        tables.append(m3.metrics_table(meta, y2, {"controller": o["cues"]["controller"]}, f"Pre-FoG {pw / 2:.0f} s")[0])
    base = {"controller": prim["cues"]["controller"]}
    med = meta["med"].to_numpy()
    strata = {"episodes < 2 s": lambda ev: (ev.ee - ev.es) < 4}
    if (med >= 0).any():
        strata["medication OFF"] = lambda ev: med[ev.es] == 0
        strata["medication ON"] = lambda ev: med[ev.es] == 1
    names = ({"tdcsfog": ["start hesitation", "turn", "walking"], "defog": ["start hesitation", "turn", "walking"],
              "fogstar": ["shuffling", "trembling", "akinesia"]}).get(cohort, [])
    for i, nm in enumerate(names):
        strata[f"FoG type {nm}"] = (lambda ti: (lambda ev: ev.ftype[ev.es] == ti))(i)
    for nm, fn in strata.items():
        tables.append(m3.metrics_table(meta, y2, base, f"stratum: {nm}", fn)[0])
    ev_all = m3.Ev(meta, y2, np.arange(len(meta)))
    heavy = pd.Series(ev_all.esubj).value_counts().index[:3].tolist()
    keep = np.flatnonzero(~meta["subject"].isin(heavy).to_numpy())
    m2 = meta.iloc[keep].reset_index(drop=True)
    tables.append(m3.metrics_table(m2, y2[keep], {"controller": base["controller"][keep]},
                                   f"without patients {heavy}")[0])
    t = pd.concat(tables)
    t.insert(0, "cohort", info["cohort"])
    t.to_csv(os.path.join(d, "secondary_metrics.csv"), index=False)
    log(cohort, "secondary analyses saved")

def stage_final():
    rows = []
    for c in COHORTS:
        f = os.path.join(OUT, c, f"hypotheses_seed{PRIMARY_SEED}.csv")
        if not os.path.exists(f):
            sys.exit(f"Primary stage of '{c}' is missing; run it first.")
        rows.append(pd.read_csv(f))
    df = pd.concat(rows, ignore_index=True)
    ok = df["p_raw"].notna()
    df["p_holm_15"] = m3.holm(df["p_raw"].fillna(1.0).to_numpy())
    df.loc[~ok, "p_holm_15"] = np.nan
    df["result"] = np.where(df["p_holm_15"] <= 0.05, "supported", np.where(ok, "not supported", "not tested"))
    df.to_csv(os.path.join(OUT, "hypotheses_all_cohorts_seed42.csv"), index=False)
    print(df[["cohort", "hypothesis", "p_raw", "p_holm_15", "result"]].to_string(index=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["refs", "primary", "seeds", "secondary", "all", "final", "align"])
    ap.add_argument("--cohort", choices=list(COHORTS))
    a = ap.parse_args()
    if a.stage != "final" and not a.cohort:
        sys.exit("--cohort is required for this stage")
    os.makedirs(OUT, exist_ok=True)
    if a.stage == "final":
        stage_final()
        sys.exit(0)
    log(a.cohort, f"stage {a.stage} started (plan commit {PLAN_COMMIT}{', QUICK TEST' if QUICK else ''}) on {platform.node()}")
    if a.stage == "align":
        stage_refs_align(a.cohort)
        stage_tests(a.cohort)
        log(a.cohort, "stage align finished")
        sys.exit(0)
    stages = ["refs", "primary", "seeds", "secondary"] if a.stage == "all" else [a.stage]
    for st in stages:
        if st == "refs":
            if os.path.exists(os.path.join(OUT, a.cohort, "refs_primary.json")):
                log(a.cohort, "refs already done; skipped")
                continue
            stage_refs(a.cohort)
        elif st == "primary":
            stage_primary(a.cohort)
        elif st == "seeds":
            stage_primary(a.cohort, seeds=[s for s in SEEDS if s != PRIMARY_SEED])
        else:
            stage_secondary(a.cohort)
        log(a.cohort, f"stage {st} finished")
