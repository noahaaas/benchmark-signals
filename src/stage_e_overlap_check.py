"""Sensitivity check for Stage E: drop the Epoch predictors that share content with SecureBio's index.

SecureBio's Bio Capabilities Index includes biology subsets of GPQA and Humanity's Last Exam; the Epoch predictor set
includes GPQA Diamond and HLE. This reruns the leave-one-model-out test with those two columns removed.

Usage: python -I src/stage_e_overlap_check.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from stage_e import BENCH, build, evaluate

ROOT = Path(__file__).resolve().parents[1]
P, T = ROOT / "data" / "processed", ROOT / "outputs" / "tables"
DROP = ["GPQA diamond", "HLE"]

X = pd.read_csv(P / "cohort_frontier.csv", index_col=0)
dates = pd.read_csv(P / "group_meta.csv", index_col=0, parse_dates=["release_date"]).release_date
sb = pd.read_csv(P / "securebio_long.csv")
rows = []
for target in BENCH:
    for label, Xs in [("all 30 Epoch benchmarks", X), ("without GPQA Diamond and HLE", X.drop(columns=DROP))]:
        Xs = Xs[Xs.notna().sum(axis=1) >= 3]
        A, s = build(Xs, sb, target, 25.0)
        s = s[s.index.isin(A.index)]
        out, _ = evaluate(A, s, dates, 25.0, target)
        rows.append(dict(target=target, predictors=label, n=out["n"], r2=out["r2_lowrank"], lo=out["r2_lowrank_lo"],
                         hi=out["r2_lowrank_hi"], mae=out["mae_lowrank"], spearman=out["spearman_lowrank"]))
O = pd.DataFrame(rows)
O.to_csv(T / "stage_e_overlap_check.csv", index=False)
print(O.round(3).to_string(index=False))
