"""Ranking accuracy by PREDICTED gap: what a reader holding two estimates can act on.

Pairs of held-out test models from the same fit (Stage D, observed sets drawn at random, low-rank 1-factor model)
are compared on a benchmark neither had observed. Pairs are binned by the absolute gap between the two ESTIMATES,
and accuracy = share of pairs where the model estimated higher was actually higher (measured ties dropped).
Uncertainty: 95% bootstrap interval resampling models (all pairs of a drawn model go with it).

Usage: python -I src/ranking_by_predicted_gap.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "outputs" / "tables"
BINS = [0, 5, 15, 100]
LABELS = ["< 5 points", "5-15 points", "> 15 points"]
N_BOOT, SEED = 500, 20261205

R = pd.read_csv(T / "stage_d_predictions.csv.gz")
R = R[(R.method == "lowrank_k1") & (R.select == "random") & R.scenario.isin(["random", "temporal"])]
rows = []
for (sc, m, rep, fold), g in R.groupby(["scenario", "m", "rep", "fold"]):
    for b, gb in g.groupby("bench"):
        if len(gb) < 2:
            continue
        t, p, mod = gb.truth.values, gb.pred.values, gb.model.values
        i, j = np.triu_indices(len(t), 1)
        keep = t[i] != t[j]
        i, j = i[keep], j[keep]
        rows.append(pd.DataFrame(dict(scenario=sc, m=m, bench=b, a=mod[i], b=mod[j],
                                      pgap=np.abs(p[i] - p[j]) * 100, tgap=np.abs(t[i] - t[j]) * 100,
                                      correct=(np.sign(p[i] - p[j]) == np.sign(t[i] - t[j])).astype(float))))
D = pd.concat(rows, ignore_index=True)
D["pbin"] = pd.cut(D.pgap, BINS, labels=LABELS, right=False)
rng = np.random.default_rng(SEED)
out = []
for (sc, m), g in D.groupby(["scenario", "m"]):
    models = np.unique(np.r_[g.a.values, g.b.values])
    for lab in LABELS:
        h = g[g.pbin == lab]
        if not len(h):
            continue
        vals = []
        for _ in range(N_BOOT):
            s = set(rng.choice(models, len(models)))
            hh = h[h.a.isin(s) & h.b.isin(s)]
            if len(hh):
                vals.append(hh.correct.mean())
        out.append(dict(scenario=sc, m=m, predicted_gap=lab, accuracy=h.correct.mean(), n_pairs=len(h),
                        share_of_pairs=len(h) / len(g), lo=np.percentile(vals, 2.5), hi=np.percentile(vals, 97.5)))
O = pd.DataFrame(out)
O.to_csv(T / "ranking_by_predicted_gap.csv", index=False)
print(O[O.m == 3].round(3).to_string(index=False))
