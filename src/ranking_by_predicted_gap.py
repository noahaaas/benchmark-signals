"""Ranking accuracy by PREDICTED gap: what a reader holding two estimates can act on.

Pairs of held-out test models from the same fit (Stage D, observed sets drawn at random, low-rank 1-factor model)
are compared on a benchmark neither had observed (kind="both": two estimates). Check (kind="mixed"): model A's real
score against model B's estimate, i.e. one model measured and one estimated; the reader's gap is |real A - estimate B|.
Check (kind="new_vs_old", temporal scenario only): a brand-new model's estimate against the real score of an older
model (released before the cut-off, i.e. one the fit was trained on).
Estimates are capped at 0-100%, so two can tie; a tie gives the reader no ranking and counts as a coin flip (0.5). Pairs are binned by the absolute gap between the two ESTIMATES,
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

def score(est_gap, true_gap):
    """1 if the estimated order matches the real order, 0 if reversed, 0.5 if the estimates tie."""
    return np.where(est_gap == 0, 0.5, (np.sign(est_gap) == np.sign(true_gap)).astype(float))


X = pd.read_csv(ROOT / "data" / "processed" / "cohort_frontier.csv", index_col=0)
meta = pd.read_csv(ROOT / "data" / "processed" / "group_meta.csv", index_col=0, parse_dates=["release_date"]).loc[X.index]
OLD = X.index[meta.release_date < pd.Timestamp("2026-07-01")]
R = pd.read_csv(T / "stage_d_predictions.csv.gz", low_memory=False)
R = R[(R.method == "lowrank_k1") & (R.select == "random") & R.scenario.isin(["random", "temporal"])]
rows = []
for (sc, m, rep, fold), g in R[R.m == 3].groupby(["scenario", "m", "rep", "fold"]):
    for b, gb in g.groupby("bench"):
        if len(gb) < 2:
            continue
        t, p, mod = gb.truth.values, gb.pred.values, gb.model.values
        i, j = np.triu_indices(len(t), 1)
        keep = t[i] != t[j]
        i, j = i[keep], j[keep]
        rows.append(pd.DataFrame(dict(kind="both", scenario=sc, m=m, bench=b, a=mod[i], b=mod[j],
                                      pgap=np.abs(p[i] - p[j]) * 100, tgap=np.abs(t[i] - t[j]) * 100,
                                      correct=score(p[i] - p[j], t[i] - t[j]))))
        # mixed: both orders (A measured, B estimated) and (B measured, A estimated)
        for x, y in ((i, j), (j, i)):
            rows.append(pd.DataFrame(dict(kind="mixed", scenario=sc, m=m, bench=b, a=mod[x], b=mod[y],
                                          pgap=np.abs(t[x] - p[y]) * 100, tgap=np.abs(t[x] - t[y]) * 100,
                                          correct=score(t[x] - p[y], t[x] - t[y]))))
        if sc == "temporal":
            old = X.loc[OLD, b].dropna()
            to, mo = old.values, old.index.values
            ii, jj = np.meshgrid(np.arange(len(to)), np.arange(len(t)), indexing="ij")
            ii, jj = ii.ravel(), jj.ravel()
            k = to[ii] != t[jj]
            ii, jj = ii[k], jj[k]
            rows.append(pd.DataFrame(dict(kind="new_vs_old", scenario=sc, m=m, bench=b, a=mo[ii], b=mod[jj],
                                          pgap=np.abs(to[ii] - p[jj]) * 100, tgap=np.abs(to[ii] - t[jj]) * 100,
                                          correct=score(to[ii] - p[jj], to[ii] - t[jj]))))
D = pd.concat(rows, ignore_index=True)
D["pbin"] = pd.cut(D.pgap, BINS, labels=LABELS, right=False)
rng = np.random.default_rng(SEED)
out = []
D = D[D.m == 3]  # the setting reported in the note and figure
for (kind, sc, m), g in D.groupby(["kind", "scenario", "m"]):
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
        out.append(dict(kind=kind, scenario=sc, m=m, predicted_gap=lab, accuracy=h.correct.mean(), n_pairs=len(h),
                        share_of_pairs=len(h) / len(g), lo=np.percentile(vals, 2.5), hi=np.percentile(vals, 97.5)))
O = pd.DataFrame(out)
O.to_csv(T / "ranking_by_predicted_gap.csv", index=False)
print(O.round(3).to_string(index=False))

# Finer curve for the figure: accuracy by 2-point bins of the estimated gap (two estimates), plus share of comparisons
C = D[(D.kind == "both") | (D.kind == "new_vs_old")].copy()
C.loc[C.kind == "new_vs_old", "scenario"] = "new_vs_old"
edges = np.r_[np.arange(0, 30, 2), 100]
C["bin"] = pd.cut(C.pgap, edges, right=False)
K = C.groupby(["scenario", "bin"], observed=True).agg(accuracy=("correct", "mean"), n_pairs=("correct", "size")).reset_index()
K["lo_edge"] = [b.left for b in K.bin]; K["hi_edge"] = [b.right for b in K.bin]
K["share"] = K.n_pairs / K.groupby("scenario").n_pairs.transform("sum")
K.drop(columns="bin").to_csv(T / "ranking_by_gap_curve.csv", index=False)
