import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import mx3_twente as m3
import mx4_reeval as m4
import mx_burden as mb

QUICK = m3.QUICK or m4.QUICK
N_CAL, N_CAL_BOOT, N_BOOT = (20, 300, 500) if QUICK else (400, 2000, 5000)
HY, SI, MV, FI = "controller (hysteresis)", "single threshold", "B-MOVE", "freeze index (Baechlin 2010)"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", choices=["mx3", "mx4"], required=True)
    ap.add_argument("--cohort", choices=list(m4.COHORTS))
    a = ap.parse_args()
    contrasts = [("single threshold - hysteresis", SI, HY, "false_deliveries_per_h"),
                 ("hysteresis - single threshold", HY, SI, "timely_lead1_%")]
    if a.study == "mx3":
        meta, sig, segeps, info = m3.build_cohort()
        c = pickle.load(open(os.path.join(m3.CK, f"run_AG4_pre8_seed{m3.PRIMARY_SEED}.pkl"), "rb"))["cues"]
        cues = {HY: c["controller"], SI: c["single"], MV: c["move"], FI: c["fi"]}
        contrasts.append(("controller - B-MOVE", HY, MV, "timely_lead1_%"))
        out, label = m3.OUT, "Twente (semi-free living)"
    else:
        if not a.cohort:
            sys.exit("--cohort is required for mx4")
        meta, sig, info = m4.build(a.cohort)
        ck = os.path.join(m4.OUT, a.cohort, "checkpoints")
        c = pickle.load(open(os.path.join(ck, f"run_F4_pre8_seed{m4.PRIMARY_SEED}.pkl"), "rb"))["cues"]
        cues = {HY: c["controller"], SI: c["single"], FI: c["fi"]}
        out, label = os.path.join(m4.OUT, a.cohort), m4.COHORTS[a.cohort]["label"]
    ev = m3.Ev(meta, meta["y2"].to_numpy(), np.arange(len(meta)))
    rows = mb.calibrated_intervals(ev, cues, contrasts, np.random.default_rng(20261211),
                                   reps=N_CAL, n_cal=N_CAL_BOOT, n_boot=N_BOOT)
    df = pd.DataFrame(rows)
    df.insert(0, "cohort", label)
    df.to_csv(os.path.join(out, "intervals_calibrated_seed42.csv"), index=False)
    print(df[["controller", "metric", "estimate", "ci_low", "ci_high", "level", "coverage_at_95",
              "coverage_at_level_verified"]].round(3).to_string(index=False))

if __name__ == "__main__":
    main()
