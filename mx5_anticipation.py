import argparse
import json
import os
import pickle
import platform
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import mx3_twente as m3
import mx4_reeval as m4

PLAN_COMMIT = "832cec8"
QUICK = os.environ.get("MX5_QUICK") == "1"
SEEDS, PRIMARY_SEED = [42, 1, 2, 3, 4], 42
N_TEST_SURR = 50 if QUICK else 1000
N_FLIP = 2000 if QUICK else 100000
N_BOOT = 500 if QUICK else 5000
OUT = os.path.join(ROOT, "results_mx5_quick" if QUICK else "results_mx5")
CTX = m3.CTX
LABEL = {"twente": "Twente (semi-free living)", "fogstar": "FoG-STAR", "tdcsfog": "tdcsfog (laboratory)"}

def log(cohort, msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + f"[{cohort}] " + msg
    print(line, flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "run_log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")

def cohort_parts(cohort):
    if cohort == "twente":
        meta, sig, segeps, info = m3.build_cohort()
        X = m3.features(meta, sig, "AG4")
        ck = m3.CK
        return {"meta": meta, "sig": sig, "X": X, "fit": m3.fit_predict,
                "run_pkl": lambda s: os.path.join(ck, f"run_AG4_pre8_seed{s}.pkl"),
                "fold_pkl": lambda s, p: os.path.join(ck, f"fold_AG4_pre8_seed{s}_{p}.pkl"),
                "refs": os.path.join(m3.OUT, "refs_primary.json"), "move": "registered"}
    meta, sig, info = m4.build(cohort)
    X = m4.features(cohort, meta, sig, "F4")
    ck = os.path.join(m4.OUT, cohort, "checkpoints")
    return {"meta": meta, "sig": sig, "X": X, "fit": m4.fit_predict,
            "run_pkl": lambda s: os.path.join(ck, f"run_F4_pre8_seed{s}.pkl"),
            "fold_pkl": lambda s, p: os.path.join(ck, f"fold_F4_pre8_seed{s}_{p}.pkl"),
            "refs": os.path.join(m4.OUT, cohort, "refs_primary.json"),
            "move": "train" if cohort == "fogstar" else None}

def nested_scores(fit, X, y, rows_ok, groups, train_pat, test_idx, seed):
    tr_all = np.flatnonzero(np.isin(groups, train_pat))
    oof = np.zeros(len(y), np.float32)
    pats = np.array(sorted(train_pat))
    for a, bb in GroupKFold(3).split(pats, groups=pats):
        rows = np.flatnonzero(np.isin(groups, pats[a]) & rows_ok)
        pred = np.flatnonzero(np.isin(groups, pats[bb]))
        oof[pred], _ = fit(X, y, rows, pred, seed)
    rows = np.flatnonzero(np.isin(groups, train_pat) & rows_ok)
    test, feats = fit(X, y, rows, test_idx, seed)
    return oof[tr_all], tr_all, test, feats

def anticipation_point(ev_tr, oof, target):
    cand = []
    for th in m3.GRID:
        cue = ev_tr.hyst(oof, *th)
        cand.append((th, float(cue.mean()), m3.fast_metrics(ev_tr, cue)["timely_lead1_%"]))
    ok = [c for c in cand if c[1] <= target + 1e-12]
    if not ok:
        return min(cand, key=lambda c: (c[1], -c[0][0]))
    return sorted(ok, key=lambda c: (-c[2], c[1], -c[0][0]))[0]

def run_seed(cohort, parts, seed):
    meta, X, fit = parts["meta"], parts["X"], parts["fit"]
    y2 = meta["y2"].to_numpy()
    y4 = m3.relabel(meta, y2)
    groups = meta["subject"].to_numpy()
    eligible = meta["pos"].to_numpy() >= CTX - 1
    y_pre = (y4 == 1).astype(int)
    ok_pre = eligible & np.isin(y4, [0, 1])
    y_move = m3.move_target(meta) if parts["move"] == "train" else None
    ok_move = eligible & (y2 != 2)
    ck = os.path.join(OUT, cohort, "checkpoints")
    os.makedirs(ck, exist_ok=True)
    n = len(meta)
    cue_a = np.zeros(n, bool)
    cue_m = np.zeros(n, bool) if y_move is not None else None
    choices = []
    for s in np.unique(groups):
        fck = os.path.join(ck, f"fold_seed{seed}_{s}.pkl")
        if os.path.exists(fck):
            res = pickle.load(open(fck, "rb"))
        else:
            t0 = time.time()
            te = np.flatnonzero(groups == s)
            train_pat = np.unique(groups[groups != s])
            dres = pickle.load(open(parts["fold_pkl"](seed, s), "rb"))
            ev_tr = m3.Ev(meta, y2, dres["tr_all"])
            target = float(ev_tr.hyst(dres["oof"], *dres["th"]).mean())
            oof, tr_all, test, feats = nested_scores(fit, X, y_pre, ok_pre, groups, train_pat, te, seed)
            assert np.array_equal(tr_all, dres["tr_all"])
            th, on_oof, lead_oof = anticipation_point(ev_tr, oof, target)
            th = tuple(float(v) for v in th)
            res = {"subject": s, "test_idx": te, "test_score": test, "oof": oof, "th": th, "target_cue_on": target,
                   "oof_cue_on": on_oof, "oof_timely_lead1_%": lead_oof, "feats": feats}
            if y_move is not None:
                moof, _, mtest, _ = nested_scores(fit, X, y_move, ok_move, groups, train_pat, te, seed)
                on = [float(ev_tr.hyst(moof, *g).mean()) for g in m3.GRID]
                j = int(np.argmin(np.abs(np.array(on) - target)))
                res.update({"move_score": mtest, "th_move": tuple(float(v) for v in m3.GRID[j]),
                            "move_oof_cue_on": on[j]})
            res["seconds"] = time.time() - t0
            pickle.dump(res, open(fck, "wb"), protocol=4)
            log(cohort, f"seed {seed} patient {s}: {res['seconds']:.0f} s, A operating point {th}, "
                        f"target cue-on {target:.3f}")
        te = res["test_idx"]
        ev_te = m3.Ev(meta, y2, te)
        cue_a[te] = ev_te.hyst(res["test_score"], *res["th"])
        if cue_m is not None:
            cue_m[te] = ev_te.hyst(res["move_score"], *res["th_move"])
        choices.append({k: (str(v) if isinstance(v, (tuple, list, np.ndarray)) else v)
                        for k, v in res.items() if k not in ("test_idx", "test_score", "oof", "move_score")})
    d_out = pickle.load(open(parts["run_pkl"](seed), "rb"))
    cues = {"A anticipation controller": cue_a, "D detection controller": d_out["cues"]["controller"]}
    if parts["move"] == "registered":
        cues["B-MOVE"] = d_out["cues"]["move"]
    elif cue_m is not None:
        cues["B-MOVE"] = cue_m
    cues["A or D (combined cue)"] = cue_a | d_out["cues"]["controller"]
    return cues, pd.DataFrame(choices)

def hypotheses(cohort, parts, cues, seed, rng):
    meta = parts["meta"]
    y2 = meta["y2"].to_numpy()
    ev = m3.Ev(meta, y2, np.arange(len(meta)))
    rows = []
    ref = json.load(open(parts["refs"]))["primary_reference"].get("timely_lead1_%")
    if ref is None:
        rows.append({"hypothesis": "A1 vs chance", "comparison": "no eligible chance reference", "p_raw": np.nan})
    else:
        refs = m4.FastRefs(ev, meta["act_ref"].to_numpy())
        obs, mu, q95, p = refs.test(ref, cues["A anticipation controller"], N_TEST_SURR, rng)["timely_lead1_%"]
        rows.append({"hypothesis": "A1 vs chance", "comparison": f"A vs {ref}", "observed": obs,
                     "reference_mean": mu, "reference_95th": q95, "difference": obs - mu, "p_raw": p})
    ca = ev.counts(cues["A anticipation controller"])
    E = ca["episodes"].sum()
    for h, other in (("A2 vs detection controller", "D detection controller"), ("A3 vs B-MOVE", "B-MOVE")):
        if other not in cues:
            continue
        co = ev.counts(cues[other])
        diff = (ca["timely_lead1"] - co["timely_lead1"]).to_numpy()
        obs, p = m3.sign_flip(diff, E / 100, rng, n=N_FLIP)
        th, lo, hi = m4.ratio_bca(diff, ca["episodes"].to_numpy(), 100, rng, N_BOOT, floor=1)
        rows.append({"hypothesis": h, "comparison": f"A - {other}, timely lead >= 1 s (pp)", "observed": obs,
                     "ci_low": lo, "ci_high": hi, "p_raw": p})
    df = pd.DataFrame(rows)
    df.insert(0, "cohort", LABEL[cohort])
    df["seed"] = seed
    return df

def lead_distribution(meta, cues):
    y2 = meta["y2"].to_numpy()
    ev = m3.Ev(meta, y2, np.arange(len(meta)))
    rows = []
    for name, cue in cues.items():
        bk = np.where(ev.back >= 0, cue[np.maximum(ev.back, 0)], False)
        streak = np.cumprod(bk, axis=1).sum(1)
        on = ev.has_pre & bk[:, 0]
        for L in range(1, m3.PRE_W + 2):
            lab = f"{L * 0.5:.1f} s" if L <= m3.PRE_W else f">= {L * 0.5:.1f} s"
            rows.append({"controller": name, "lead": lab, "episodes": int((on & (streak == L)).sum())})
        rows.append({"controller": name, "lead": "not on before onset", "episodes": int((ev.has_pre & ~on).sum())})
    return pd.DataFrame(rows)

def stage_run(cohort):
    parts = cohort_parts(cohort)
    meta = parts["meta"]
    y2 = meta["y2"].to_numpy()
    d = os.path.join(OUT, cohort)
    os.makedirs(d, exist_ok=True)
    for seed in SEEDS:
        if not os.path.exists(parts["run_pkl"](seed)):
            log(cohort, f"seed {seed}: detection-controller run not found; skipped")
            continue
        t0 = time.time()
        rng = np.random.default_rng(seed + 5000)
        cues, choices = run_seed(cohort, parts, seed)
        choices.to_csv(os.path.join(d, f"choices_seed{seed}.csv"), index=False)
        mt, per = m3.metrics_table(meta, y2, cues, f"seed {seed}")
        mt.insert(0, "cohort", LABEL[cohort])
        mt.to_csv(os.path.join(d, f"metrics_seed{seed}.csv"), index=False)
        per.to_csv(os.path.join(d, f"per_patient_seed{seed}.csv"), index=False)
        hyp = hypotheses(cohort, parts, cues, seed, rng)
        hyp.to_csv(os.path.join(d, f"hypotheses_seed{seed}.csv"), index=False)
        rows = []
        ev = m3.Ev(meta, y2, np.arange(len(meta)))
        for name, cue in cues.items():
            c = ev.counts(cue)
            for m in ("coverage_%", "timely_lead1_%", "cue_on_%", "false_deliveries_per_h"):
                th, lo, hi = m4.metric_bca(c, m, rng, N_BOOT)
                rows.append({"controller": name, "metric": m, "estimate": th, "ci_low": lo, "ci_high": hi})
        ca, cd = ev.counts(cues["A anticipation controller"]), ev.counts(cues["D detection controller"])
        k = "false_deliveries_2 s"
        th, lo, hi = m4.ratio_bca((ca[k] - cd[k]).to_numpy(), ca["windows"].to_numpy(), 1, rng, N_BOOT, hours=True)
        rows.append({"controller": "A - D", "metric": "false_deliveries_per_h difference", "estimate": th,
                     "ci_low": lo, "ci_high": hi})
        pd.DataFrame(rows).to_csv(os.path.join(d, f"intervals_seed{seed}.csv"), index=False)
        lead_distribution(meta, cues).to_csv(os.path.join(d, f"lead_distribution_seed{seed}.csv"), index=False)
        if seed == PRIMARY_SEED:
            ev_all = m3.Ev(meta, y2, np.arange(len(meta)))
            heavy = pd.Series(ev_all.esubj).value_counts().index[:3].tolist()
            keep = np.flatnonzero(~meta["subject"].isin(heavy).to_numpy())
            m2 = meta.iloc[keep].reset_index(drop=True)
            t = m3.metrics_table(m2, y2[keep], {k: v[keep] for k, v in cues.items()},
                                 f"without patients {heavy}")[0]
            t.insert(0, "cohort", LABEL[cohort])
            t.to_csv(os.path.join(d, "secondary_without_heaviest_seed42.csv"), index=False)
        json.dump({"plan_commit": PLAN_COMMIT, "cohort": cohort, "seed": seed, "minutes": (time.time() - t0) / 60,
                   "machine": platform.node(), "platform": platform.platform(), "cpus": os.cpu_count(),
                   "python": sys.version.split()[0]},
                  open(os.path.join(d, f"runtime_seed{seed}.json"), "w"), indent=2)
        log(cohort, f"seed {seed} done: " + "; ".join(f"{r.hypothesis}: p={r.p_raw:.4g}" for r in hyp.itertuples()))

def stage_final():
    rows = []
    for c in LABEL:
        f = os.path.join(OUT, c, f"hypotheses_seed{PRIMARY_SEED}.csv")
        if not os.path.exists(f):
            sys.exit(f"seed-42 results of '{c}' are missing; run that cohort first.")
        rows.append(pd.read_csv(f))
    df = pd.concat(rows, ignore_index=True)
    ok = df["p_raw"].notna()
    df["p_holm_8"] = m3.holm(df["p_raw"].fillna(1.0).to_numpy())
    df.loc[~ok, "p_holm_8"] = np.nan
    df["result"] = np.where(df["p_holm_8"] <= 0.05, "supported", np.where(ok, "not supported", "not tested"))
    df.to_csv(os.path.join(OUT, "hypotheses_all_cohorts_seed42.csv"), index=False)
    print(df[["cohort", "hypothesis", "observed", "p_raw", "p_holm_8", "result"]].to_string(index=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", nargs="?", default="run", choices=["run", "final"])
    ap.add_argument("--cohort", choices=list(LABEL))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.stage == "final":
        stage_final()
    else:
        if not a.cohort:
            sys.exit("--cohort is required")
        log(a.cohort, f"stage run started (plan commit {PLAN_COMMIT}{', QUICK TEST' if QUICK else ''}) on {platform.node()}")
        stage_run(a.cohort)
        log(a.cohort, "stage run finished")
