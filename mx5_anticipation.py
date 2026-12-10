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
import mx_burden as mb

PLAN_COMMIT = "832cec8"
QUICK = os.environ.get("MX5_QUICK") == "1"
SEEDS, PRIMARY_SEED = [42, 1, 2, 3, 4], 42
N_TEST_SURR = 50 if QUICK else 1000
N_FLIP = 2000 if QUICK else 100000
N_BOOT = 500 if QUICK else 5000
N_CAL, N_CAL_BOOT = (20, 300) if QUICK else (400, 2000)
CURVE = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)
FA_MULT = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
A_, D_, M_ = "A anticipation controller", "D* detection model", "B-MOVE*"
BR_, DR_ = "BRACE", "D*-REL (ablation)"
REL_W = (30, 60, 120)
PAIRS = ((A_, D_), (A_, M_), (BR_, D_), (BR_, A_), (BR_, DR_), (DR_, D_), (BR_, M_))
DEV, VAL = ("tdcsfog", "fogstar", "twente"), ("multimodal", "daphnet", "defog")
ORIG = ("twente", "fogstar", "tdcsfog")
OUT = os.path.join(ROOT, "results_mx5_quick" if QUICK else "results_mx5")
CTX = m3.CTX
LABEL = {"twente": "Twente (semi-free living)", "fogstar": "FoG-STAR", "tdcsfog": "tdcsfog (laboratory)",
         "multimodal": "Multimodal FoG", "daphnet": "DAPHNET", "defog": "defog (home)"}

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
        refs = m4.FastRefs(ev, meta["act_ref"].to_numpy(),
                           meta["element"].to_numpy() if "element" in meta else None)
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

def stage_run(cohort, seeds=SEEDS, parts=None):
    parts = parts or cohort_parts(cohort)
    meta = parts["meta"]
    y2 = meta["y2"].to_numpy()
    d = os.path.join(OUT, cohort)
    os.makedirs(d, exist_ok=True)
    for seed in seeds:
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

def oof_only(fit, X, y, rows_ok, groups, train_pat, seed):
    tr_all = np.flatnonzero(np.isin(groups, train_pat))
    oof = np.zeros(len(y), np.float32)
    pats = np.array(sorted(train_pat))
    for a, bb in GroupKFold(3).split(pats, groups=pats):
        rows = np.flatnonzero(np.isin(groups, pats[a]) & rows_ok)
        pred = np.flatnonzero(np.isin(groups, pats[bb]))
        oof[pred], _ = fit(X, y, rows, pred, seed)
    return oof[tr_all]

def budget_fold(cohort, parts, seed, s, u):
    ck = os.path.join(OUT, cohort, "checkpoints")
    fck = os.path.join(ck, f"bracea_seed{seed}_{s}.pkl")
    if os.path.exists(fck):
        return pickle.load(open(fck, "rb"))
    t0 = time.time()
    meta = parts["meta"]
    y2 = meta["y2"].to_numpy()
    groups = meta["subject"].to_numpy()
    a = pickle.load(open(os.path.join(ck, f"fold_seed{seed}_{s}.pkl"), "rb"))
    d = pickle.load(open(parts["fold_pkl"](seed, s), "rb"))
    tr_all, te = d["tr_all"], a["test_idx"]
    ev_tr, ev_te = m3.Ev(meta, y2, tr_all), m3.Ev(meta, y2, te)
    d_oof_cue = ev_tr.hyst(d["oof"], *d["th"])
    target, fa_budget = float(d_oof_cue.mean()), mb.fa_rate(ev_tr, d_oof_cue)
    scores = {A_: {"score": (a["oof"], a["test_score"])}, D_: {"score": (d["oof"], d["test_score"])}}
    for name, (oof, test) in ((BR_, (a["oof"], a["test_score"])), (DR_, (d["oof"], d["test_score"]))):
        scores[name] = {"absolute": (oof, test)}
        scores[name].update({f"rel{w}": (mb.relative(ev_tr, oof, w), mb.relative(ev_te, test, w)) for w in REL_W})
    if parts["move"] is not None:
        mtest = d["move_score"] if parts["move"] == "registered" else a["move_score"]
        mck = os.path.join(ck, f"move_oof_seed{seed}_{s}.npy")
        if os.path.exists(mck):
            moof = np.load(mck)
        else:
            eligible = meta["pos"].to_numpy() >= CTX - 1
            train_pat = np.unique(groups[groups != s])
            moof = oof_only(parts["fit"], parts["X"], m3.move_target(meta), eligible & (y2 != 2), groups,
                            train_pat, seed)
            np.save(mck, moof)
        scores[M_] = {"score": (moof, mtest)}
    res = {"subject": s, "test_idx": te, "target": target, "fa_budget": fa_budget, "points": {}, "cues": {}}
    for name, fams in scores.items():
        S_tr = {fm: mb.prepare(ev_tr, oof, u[tr_all]) for fm, (oof, test) in fams.items()}
        S_te = {fm: mb.prepare(ev_te, test, u[te]) for fm, (oof, test) in fams.items()}

        def cands_at(t, with_fa):
            out = []
            for fm in fams:
                for c in mb.candidates(ev_tr, S_tr[fm], t, with_fa):
                    c["family"] = fm
                    out.append(c)
            return out
        cands = cands_at(target, True)
        picks = [("dual", "primary", mb.select(cands, target, fa_budget)),
                 ("burden", "primary", mb.select(cands, target, None))]
        picks += [("frontier", f"x{m:g}", mb.select(cands, target, m * fa_budget)) for m in FA_MULT]
        picks += [("burden", f"{t:.2f}", mb.select(cands_at(t, False), t, None)) for t in CURVE]
        for variant, key, pt in picks:
            res["points"][(variant, name, key)] = pt
            res["cues"][(variant, name, key)] = mb.cue_at(ev_te, S_te[pt["family"]][pt["smooth"]], pt["theta_on"],
                                                          pt["gap"])
    res["seconds"] = time.time() - t0
    pickle.dump(res, open(fck, "wb"), protocol=4)
    log(cohort, f"budget seed {seed} patient {s}: {res['seconds']:.0f} s, target cue-on {target:.3f}, "
                f"false-delivery budget {fa_budget:.1f}/h")
    return res

def budget_tests(parts, ev, cues, rng):
    ref = json.load(open(parts["refs"]))["primary_reference"].get("timely_lead1_%")
    refs = None if ref is None else m4.FastRefs(ev, parts["meta"]["act_ref"].to_numpy(),
                                                parts["meta"]["element"].to_numpy() if "element" in parts["meta"] else None)
    cnt = {n: mb.light_counts(ev, c) for n, c in cues.items()}
    E = cnt[A_]["episodes"].sum()
    rows = []
    for x, tests, g in ((A_, (("A2 vs detection model", D_), ("A3 vs movement model", M_)), rng),
                        (BR_, (("B2 BRACE vs detection model", D_), ("B4 BRACE vs A", A_),
                               ("B5 BRACE vs D*-REL", DR_)),
                         np.random.default_rng(20261213))):
        h1 = "A1 vs chance" if x == A_ else "B1 BRACE vs chance"
        if refs is None:
            rows.append({"hypothesis": h1, "comparison": "no eligible chance reference", "p_raw": np.nan})
        else:
            obs, mu, q95, p = refs.test(ref, cues[x], N_TEST_SURR, g)["timely_lead1_%"]
            rows.append({"hypothesis": h1, "comparison": f"{'A' if x == A_ else 'BRACE'} vs {ref}", "observed": obs,
                         "reference_mean": mu, "reference_95th": q95, "difference": obs - mu, "p_raw": p})
        for h, other in tests:
            if other in cues:
                obs, p = m3.sign_flip(cnt[x]["timely_lead1"] - cnt[other]["timely_lead1"], E / 100, g, n=N_FLIP)
                rows.append({"hypothesis": h, "comparison": f"{x} - {other}, timely lead >= 1 s (pp)",
                             "observed": obs, "p_raw": p})
    return rows

def interp_counts(xs, counts, x):
    o = np.argsort(xs)
    xs, counts = np.asarray(xs)[o], np.asarray(counts)[o]
    x = float(np.clip(x, xs[0], xs[-1]))
    j = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2))
    w = 0.0 if xs[j + 1] == xs[j] else (x - xs[j]) / (xs[j + 1] - xs[j])
    return (1 - w) * counts[j] + w * counts[j + 1]

def stage_budget(cohort, seeds=SEEDS, parts=None):
    parts = parts or cohort_parts(cohort)
    meta = parts["meta"]
    y2 = meta["y2"].to_numpy()
    groups = meta["subject"].to_numpy()
    ev = m3.Ev(meta, y2, np.arange(len(meta)))
    u = np.random.default_rng(20261210).random(len(meta))
    d = os.path.join(OUT, cohort)
    for seed in seeds:
        ck = os.path.join(d, "checkpoints")
        if not all(os.path.exists(os.path.join(ck, f"fold_seed{seed}_{s}.pkl")) for s in np.unique(groups)):
            continue
        t0 = time.time()
        rng = np.random.default_rng(seed + 7000)
        folds = [budget_fold(cohort, parts, seed, s, u) for s in np.unique(groups)]
        keys = list(folds[0]["cues"])
        allc = {k: np.zeros(len(meta), bool) for k in keys}
        for f in folds:
            for k in keys:
                allc[k][f["test_idx"]] = f["cues"][k]
        pd.DataFrame([{"subject": f["subject"], "variant": k[0], "controller": k[1], "target": k[2],
                       "target_cue_on": float(k[2]) if k[0] == "burden" and k[2] != "primary" else f["target"],
                       "false_delivery_budget_per_h": (f["fa_budget"] if k[0] == "dual" else
                                                       float(k[2][1:]) * f["fa_budget"] if k[0] == "frontier" else np.nan),
                       **f["points"][k]}
                      for f in folds for k in keys]).to_csv(os.path.join(d, f"budget_points_seed{seed}.csv"),
                                                             index=False)
        d_reg = pickle.load(open(parts["run_pkl"](seed), "rb"))["cues"]["controller"]
        log_parts = []
        for variant in ("dual", "burden"):
            prim = {k[1]: v for k, v in allc.items() if k[0] == variant and k[2] == "primary"}
            table = dict(prim)
            table["D detection controller (registered operating point)"] = d_reg
            mt, per = m3.metrics_table(meta, y2, table, f"seed {seed}, {variant}")
            mt.insert(0, "cohort", LABEL[cohort])
            mt.to_csv(os.path.join(d, f"{variant}_metrics_seed{seed}.csv"), index=False)
            per.to_csv(os.path.join(d, f"{variant}_per_patient_seed{seed}.csv"), index=False)
            cnt = pd.DataFrame({n: mb.light_counts(ev, c)["timely_lead1"] for n, c in prim.items()})
            cnt.insert(0, "episodes", mb.light_counts(ev, prim[A_])["episodes"])
            cnt.insert(0, "subject", ev.subjects)
            cnt.to_csv(os.path.join(d, f"{variant}_patient_counts_seed{seed}.csv"), index=False)
            hyp = pd.DataFrame(budget_tests(parts, ev, prim, rng))
            if seed == PRIMARY_SEED:
                contrasts = [("A - D*", A_, D_, m) for m in ("timely_lead1_%", "false_deliveries_per_h", "coverage_%")]
                contrasts += [("BRACE - D*", BR_, D_, m) for m in ("timely_lead1_%", "false_deliveries_per_h", "coverage_%")]
                contrasts += [("BRACE - A", BR_, A_, "timely_lead1_%"), ("BRACE - D*-REL", BR_, DR_, "timely_lead1_%")]
                if M_ in prim:
                    contrasts += [("A - B-MOVE*", A_, M_, "timely_lead1_%"), ("D* - B-MOVE*", D_, M_, "timely_lead1_%")]
                iv = pd.DataFrame(mb.calibrated_intervals(ev, prim, contrasts, rng, reps=N_CAL, n_cal=N_CAL_BOOT,
                                                          n_boot=N_BOOT))
                iv.insert(0, "cohort", LABEL[cohort])
                iv.to_csv(os.path.join(d, f"{variant}_intervals_seed42.csv"), index=False)
                for i, r in hyp.iterrows():
                    lab = {"A2 vs detection model": "A - D*", "A3 vs movement model": "A - B-MOVE*",
                           "B2 BRACE vs detection model": "BRACE - D*", "B4 BRACE vs A": "BRACE - A",
                           "B5 BRACE vs D*-REL": "BRACE - D*-REL"}.get(r["hypothesis"])
                    if lab:
                        q = iv[(iv.controller == lab) & (iv.metric == "timely_lead1_%")].iloc[0]
                        hyp.loc[i, ["ci_low", "ci_high", "ci_level"]] = [q.ci_low, q.ci_high, q.level]
            hyp.insert(0, "cohort", LABEL[cohort])
            hyp["seed"] = seed
            hyp.to_csv(os.path.join(d, f"hypotheses_{variant}_seed{seed}.csv"), index=False)
            log_parts.append(f"{variant}: " + "; ".join(f"{r.hypothesis} p={r.p_raw:.4g}" for r in hyp.itertuples()))
        if seed == PRIMARY_SEED:
            names = [n for n in (A_, D_, M_, BR_, DR_) if any(k[1] == n for k in keys)]
            pairs = [(x, o) for x, o in PAIRS if x in names and o in names]
            E = mb.light_counts(ev, allc[("burden", A_, "primary")])["episodes"].sum()
            for variant, pts, xname in (("burden", ["primary"] + [f"{t:.2f}" for t in CURVE], "cue-on"),
                                        ("frontier", [f"x{m:g}" for m in FA_MULT], "false-delivery rate")):
                rows, lead, xv, pcount = [], {}, {}, {}
                for n in names:
                    for key in pts:
                        c = allc[(variant, n, key)]
                        lc = mb.light_counts(ev, c)
                        lead[(n, key)] = lc["timely_lead1"]
                        xv[(n, key)] = float(c.mean()) if variant == "burden" else \
                            float(lc["fd"].sum() / (lc["windows"].sum() * 0.5 / 3600))
                        pcount[f"{n} | {key}"] = lc["timely_lead1"]
                        rows.append({"controller": n, "point": key, **m3.pooled(ev.counts(c))})
                tab = pd.DataFrame(rows)
                tab.insert(0, "cohort", LABEL[cohort])
                tab.to_csv(os.path.join(d, f"{'burden_curve' if variant == 'burden' else 'frontier'}_seed42.csv"),
                           index=False)
                pc = pd.DataFrame(pcount)
                pc.insert(0, "episodes", mb.light_counts(ev, allc[("burden", A_, "primary")])["episodes"])
                pc.insert(0, "subject", ev.subjects)
                pc.to_csv(os.path.join(d, f"{variant}_points_patient_counts_seed42.csv"), index=False)
                trows = []
                for x, o in pairs:
                    for key in pts:
                        obs, p = m3.sign_flip(lead[(x, key)] - lead[(o, key)], E / 100, rng, n=N_FLIP)
                        trows.append({"comparison": f"{x} - {o}", "point": key, "observed": obs, "p_sign_flip": p})
                    obs, p = m3.sign_flip(np.mean([lead[(x, k)] - lead[(o, k)] for k in pts], axis=0), E / 100, rng,
                                          n=N_FLIP)
                    trows.append({"comparison": f"{x} - {o}", "point": "mean", "observed": obs, "p_sign_flip": p})
                    xs, cs = [xv[(o, k)] for k in pts], [lead[(o, k)] for k in pts]
                    per = [lead[(x, k)] - interp_counts(xs, cs, xv[(x, k)]) for k in pts]
                    obs, p = m3.sign_flip(np.mean(per, axis=0), E / 100, rng, n=N_FLIP)
                    trows.append({"comparison": f"{x} - {o} at {x}'s held-out {xname} ({o} interpolated, held at its "
                                                f"last point beyond its range)", "point": "mean", "observed": obs,
                                  "p_sign_flip": p})
                pd.DataFrame(trows).to_csv(os.path.join(d, f"{'burden_curve' if variant == 'burden' else 'frontier'}"
                                                           f"_tests_seed42.csv"), index=False)
        log(cohort, f"budget seed {seed} done ({(time.time() - t0) / 60:.1f} min): " + " | ".join(log_parts))

def stage_pooled():
    rows, rng = [], np.random.default_rng(9000)
    for variant in ("dual", "burden"):
        tabs = [pd.read_csv(f) for c in ORIG
                for f in [os.path.join(OUT, c, f"{variant}_patient_counts_seed{PRIMARY_SEED}.csv")] if os.path.exists(f)]
        for o in (D_, M_):
            use = [t for t in tabs if o in t]
            if not use:
                continue
            diff = np.concatenate([(t[A_] - t[o]).to_numpy() for t in use])
            E = sum(t["episodes"].sum() for t in use)
            obs, p = m3.sign_flip(diff, E / 100, rng, n=N_FLIP)
            rows.append({"variant": variant, "comparison": f"A - {o}, cohorts pooled (pp)", "cohorts": len(use),
                         "patients": len(diff), "episodes": int(E), "observed": obs, "p_sign_flip": p})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "pooled_cohorts_seed42.csv"), index=False)
    return df

def holm_family(name, cohorts=ORIG, prefix="A"):
    rows = []
    for c in cohorts:
        f = os.path.join(OUT, c, f"{name}_seed{PRIMARY_SEED}.csv")
        if not os.path.exists(f):
            sys.exit(f"seed-42 results of '{c}' are missing; run that cohort first.")
        rows.append(pd.read_csv(f))
    df = pd.concat(rows, ignore_index=True)
    df = df[df["hypothesis"].str.startswith(prefix)].reset_index(drop=True)
    ok = df["p_raw"].notna()
    df["p_holm"] = m3.holm(df["p_raw"].fillna(1.0).to_numpy())
    df.loc[~ok, "p_holm"] = np.nan
    df["result"] = np.where(df["p_holm"] <= 0.05, "supported", np.where(ok, "not supported", "not tested"))
    return df

def stage_brace_final():
    have = [c for c in LABEL if os.path.exists(os.path.join(OUT, c, "frontier_points_patient_counts_seed42.csv"))]
    rows, rng = [], np.random.default_rng(9100)
    for c in have:
        ft = pd.read_csv(os.path.join(OUT, c, "frontier_tests_seed42.csv"))
        hd = pd.read_csv(os.path.join(OUT, c, "hypotheses_dual_seed42.csv"))
        if "point" not in ft:
            continue
        for comp in (f"{BR_} - {D_}", f"{BR_} - {A_}", f"{BR_} - {DR_}", f"{DR_} - {D_}", f"{A_} - {D_}"):
            q = ft[(ft.comparison == comp) & (ft.point == "mean")]
            if len(q):
                rows.append({"cohort": LABEL[c], "set": "validation" if c in VAL else "development",
                             "test": f"frontier mean: {comp}", "observed": q.observed.iloc[0], "p_raw": q.p_sign_flip.iloc[0]})
        for h in ("B1 BRACE vs chance", "B2 BRACE vs detection model", "B4 BRACE vs A", "B5 BRACE vs D*-REL"):
            q = hd[hd.hypothesis == h]
            if len(q):
                rows.append({"cohort": LABEL[c], "set": "validation" if c in VAL else "development",
                             "test": f"strict budget: {h}", "observed": q.observed.iloc[0], "p_raw": q.p_raw.iloc[0]})
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("no BRACE results yet; run the budget stage first.")
    main = (df["set"] == "validation") & (df["test"] == f"frontier mean: {BR_} - {D_}")
    if main.any():
        df.loc[main, "p_holm_validation"] = m3.holm(df.loc[main, "p_raw"].fillna(1.0).to_numpy())
    df.to_csv(os.path.join(OUT, "brace_results_seed42.csv"), index=False)
    pooled = []
    for label, cs in (("validation", [c for c in have if c in VAL]), ("development", [c for c in have if c in DEV]),
                      ("all", have)):
        for variant, key in (("frontier", "mean"), ("frontier", "x1")):
            diffs, E = [], 0.0
            for c in cs:
                t = pd.read_csv(os.path.join(OUT, c, f"{variant}_points_patient_counts_seed42.csv"))
                keys = [f"x{m:g}" for m in FA_MULT] if key == "mean" else [key]
                diffs.append(np.mean([t[f"{BR_} | {k}"] - t[f"{D_} | {k}"] for k in keys], axis=0))
                E += t["episodes"].sum()
            if diffs:
                obs, p = m3.sign_flip(np.concatenate(diffs), E / 100, rng, n=N_FLIP)
                pooled.append({"cohorts": label, "n_cohorts": len(cs), "comparison": f"BRACE - D*, frontier {key}",
                               "patients": int(sum(len(x) for x in diffs)), "episodes": int(E), "observed": obs,
                               "p_sign_flip": p})
    pd.DataFrame(pooled).to_csv(os.path.join(OUT, "brace_pooled_seed42.csv"), index=False)
    print(df.to_string(index=False))
    print(pd.DataFrame(pooled).to_string(index=False))

def stage_final():
    df = holm_family("hypotheses_dual")
    df.to_csv(os.path.join(OUT, "hypotheses_all_cohorts_seed42.csv"), index=False)
    print(df[["cohort", "hypothesis", "observed", "p_raw", "p_holm", "result"]].to_string(index=False))
    holm_family("hypotheses_burden").to_csv(os.path.join(OUT, "hypotheses_burden_only_all_cohorts_seed42.csv"),
                                             index=False)
    holm_family("hypotheses").to_csv(os.path.join(OUT, "hypotheses_first_operating_rule_all_cohorts_seed42.csv"),
                                      index=False)
    print(stage_pooled().to_string(index=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", nargs="?", default="all", choices=["all", "run", "budget", "final", "brace"])
    ap.add_argument("--cohort", choices=list(LABEL))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.stage in ("final", "brace"):
        stage_final() if a.stage == "final" else stage_brace_final()
        sys.exit(0)
    if not a.cohort:
        sys.exit("--cohort is required")
    log(a.cohort, f"stage {a.stage} started (plan commit {PLAN_COMMIT}{', QUICK TEST' if QUICK else ''}) on {platform.node()}")
    parts = cohort_parts(a.cohort)
    for seed in SEEDS:
        if a.stage in ("all", "run"):
            stage_run(a.cohort, [seed], parts)
        if a.stage in ("all", "budget"):
            stage_budget(a.cohort, [seed], parts)
    log(a.cohort, f"stage {a.stage} finished")
