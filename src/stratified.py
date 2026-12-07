"""Stratified view of the general-capability effect (companion to Figure 1).

For each benchmark pair (>= 30 shared models), split the shared models into thirds by general
capability (the leave-pair-out score from stage_a.py, i.e. estimated without the two benchmarks),
compute the Spearman correlation inside each third, and average the three (Fisher z, weighted by n - 3).
A pair that agrees only because strong models are strong everywhere shows a high raw correlation and a
low within-third correlation.

Usage: python -I src/stratified.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import lowrank
from stage_a import leave_pair_out_g

ROOT = Path(__file__).resolve().parents[1]
P, T = ROOT / "data" / "processed", ROOT / "outputs" / "tables"
MIN_N = 30
EXAMPLE = ("ARC-AGI-2", "OTIS Mock AIME 2024-2025")


def main():
    X = pd.read_csv(P / "cohort_frontier.csv", index_col=0)
    cols, A = list(X.columns), X.values
    Z, _, _ = lowrank.standardize(A)
    rows, example = [], None
    for a in range(len(cols)):
        for c in range(a + 1, len(cols)):
            m = ~np.isnan(A[:, a]) & ~np.isnan(A[:, c])
            if m.sum() < MIN_N:
                continue
            g = leave_pair_out_g(Z, a, c)
            m &= ~np.isnan(g)
            if m.sum() < MIN_N:
                continue
            x, y, gg = A[m, a], A[m, c], g[m]
            third = pd.qcut(stats.rankdata(gg), 3, labels=False)
            zs, ws = [], []
            for t in range(3):
                k = third == t
                r = stats.spearmanr(x[k], y[k]).statistic
                if np.isfinite(r) and k.sum() > 3:
                    zs.append(np.arctanh(np.clip(r, -0.999, 0.999))); ws.append(k.sum() - 3)
            rows.append(dict(b1=cols[a], b2=cols[c], n=int(m.sum()), raw=stats.spearmanr(x, y).statistic,
                             within_thirds=float(np.tanh(np.average(zs, weights=ws)))))
            if (cols[a], cols[c]) in (EXAMPLE, EXAMPLE[::-1]):
                example = pd.DataFrame({"model": X.index[m], "x": x if cols[a] == EXAMPLE[0] else y,
                                        "y": y if cols[a] == EXAMPLE[0] else x, "g": gg, "third": third})
    R = pd.DataFrame(rows)
    R.to_csv(T / "stratified_pairs.csv", index=False)
    example.to_csv(T / "stratified_example.csv", index=False)
    ex = example.groupby("third").apply(lambda d: stats.spearmanr(d.x, d.y).statistic)
    summ = dict(pairs=len(R), min_shared_models=MIN_N, median_raw=round(float(R.raw.median()), 3),
                median_within_thirds=round(float(R.within_thirds.median()), 3),
                example=dict(pair=EXAMPLE, n=len(example), raw=round(float(stats.spearmanr(example.x, example.y).statistic), 3),
                             within_each_third=[round(float(v), 3) for v in ex.values]))
    (T / "stratified_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
