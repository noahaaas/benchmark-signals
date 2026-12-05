"""Phase 1 data audit: coverage, missingness, overlap, metadata.

Usage: python -I src/audit.py
Reads data/processed/scores_long.csv; writes outputs/tables/audit_*.csv,
outputs/figures/audit_missingness_heatmap.png and outputs/audit_summary.txt,
plus data/processed/matrix_group.csv (model group x benchmark, best score) and group_meta.csv.
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from bench_info import category, short

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
T, F, P = ROOT / "outputs" / "tables", ROOT / "outputs" / "figures", ROOT / "data" / "processed"
T.mkdir(parents=True, exist_ok=True); F.mkdir(parents=True, exist_ok=True)

d = pd.read_csv(P / "scores_long.csv", parse_dates=["release_date"])
lines = []
def say(s=""):
    lines.append(str(s)); print(s)

Mv = d.pivot(index="model", columns="benchmark", values="score")
say(f"Model versions: {Mv.shape[0]}   Benchmarks: {Mv.shape[1]}")
say(f"Observed version x benchmark cells: {Mv.notna().sum().sum()} of {Mv.size} ({100*Mv.notna().values.mean():.1f}%)")
say(f"Versions without a model group in model_metadata (own group): {d.loc[d.model_group.eq(d.model) & ~d.group_matched_by_name, 'model'].nunique()}")
say(f"Versions without any release date: {d.loc[d.release_date.isna(), 'model'].nunique()}")
say(f"Cells with >1 raw row (max kept): {(d.n_rows > 1).sum()}; spread >0.05: {((d.n_rows > 1) & (d.score - d.score_min > 0.05)).sum()}")

# Collapse versions/settings (e.g. reasoning effort) to model group, keeping the best score.
dg = d[d.release_date.notna()]
B = dg.groupby(["model_group", "benchmark"]).score.max().unstack()
O = B.notna()
meta = dg.groupby("model_group").agg(release_date=("release_date", "min"), developer=("developer", "first"),
                                     accessibility=("accessibility", "first"), n_versions=("model", "nunique"))
say(f"\nModel groups (versions collapsed, best score kept): {B.shape[0]}; cells observed {100*O.values.mean():.1f}%")
nb = O.sum(axis=1)
say(f"Benchmarks per model group: median {nb.median():.0f}, 75th pct {nb.quantile(.75):.0f}, 90th pct {nb.quantile(.9):.0f}, max {nb.max()}")

J = O.T.astype(int) @ O.astype(int)
bench = pd.DataFrame({
    "short": [short(b) for b in B.columns], "category": [category(b) for b in B.columns],
    "n_model_groups": O.sum(), "n_versions": d.groupby("benchmark").model.nunique(),
    "score_min": B.min(), "score_median": B.median(), "score_max": B.max(),
    "first_model": dg.groupby("benchmark").release_date.min().dt.date,
    "median_model_date": dg.groupby("benchmark").release_date.median().dt.date,
    "partners_joint_ge20": ((J >= 20).sum() - (np.diag(J) >= 20)),
}, index=B.columns)
bm = d.groupby("benchmark")[["in_eci", "random_baseline", "score_ceiling", "benchmark_release_date", "superseded_by"]].first()
bench = bench.join(bm).sort_values("n_model_groups", ascending=False)
bench.to_csv(T / "audit_benchmarks.csv")
J.to_csv(T / "audit_pairwise_joint_n.csv")
say("\n" + bench[["category", "n_model_groups", "median_model_date", "partners_joint_ge20", "score_min", "score_max"]].round(2).to_string())

m = meta.join(nb.rename("n_bench"))
m["year"] = m.release_date.dt.year
say("\nBenchmarks per model group, by release year:\n" + m.groupby("year").n_bench.agg(["count", "median", "max"]).to_string())
top = m.developer.value_counts().head(10).index
say("\nBy developer (top 10):\n" + m[m.developer.isin(top)].groupby("developer").n_bench.agg(["count", "median"]).sort_values("count", ascending=False).to_string())
say("\nBy accessibility:\n" + m.groupby(m.accessibility.fillna("unknown")).n_bench.agg(["count", "median"]).to_string())

def greedy(start, k=20):
    S, rows = [start], [(1, int(O[start].sum()), start)]
    while len(S) < k:
        n, c = max((int(O[S + [c]].all(axis=1).sum()), c) for c in B.columns if c not in S)
        S.append(c); rows.append((len(S), n, c))
    return pd.DataFrame(rows, columns=["k", "complete_models", "added"])
blocks = pd.concat({s: greedy(s) for s in ["GPQA diamond", "MMLU"]}, names=["start"]).reset_index(level=0)
blocks.to_csv(T / "audit_complete_case_blocks.csv", index=False)
say("\nComplete-case trade-off (greedy):\n" + blocks.to_string(index=False))

# Missingness heatmap: model groups by release date x benchmarks by median model date
keep_b = bench.index[bench.n_model_groups >= 10]
order_b = bench.loc[keep_b].sort_values("median_model_date").index
order_m = meta.sort_values("release_date").index
order_m = order_m[O.loc[order_m, order_b].any(axis=1).values]
H = O.loc[order_m, order_b]
fig, ax = plt.subplots(figsize=(12, 11))
ax.imshow(H.T.values, aspect="auto", cmap="Greys", interpolation="nearest")
ax.set_yticks(range(len(order_b))); ax.set_yticklabels([short(b) for b in order_b], fontsize=6.5)
dates = meta.loc[order_m, "release_date"]
ticks, labels = [], []
for y in range(2019, 2027):
    idx = np.where(dates.dt.year.values >= y)[0]
    if len(idx) and (not ticks or idx[0] - ticks[-1] > 8):
        ticks.append(idx[0]); labels.append(str(y))
ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=8)
ax.set_xlabel(f"{len(order_m)} model groups, ordered by release date (tick = first model released that year)")
ax.set_title(f"Which models have scores on which benchmarks?  {100*H.values.mean():.0f}% of cells observed "
             f"({len(order_b)} benchmarks with 10+ models)", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(F / "audit_missingness_heatmap.png", dpi=200); plt.close(fig)

(ROOT / "outputs" / "audit_summary.txt").write_text("\n".join(lines))
B.to_csv(P / "matrix_group.csv")
meta.to_csv(P / "group_meta.csv")
