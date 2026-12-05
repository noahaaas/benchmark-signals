"""Summarize Stage D predictions: accuracy, calibration, per-benchmark failures, and ranking accuracy.

Usage: python -I src/stage_d_summary.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from bench_info import short

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "outputs" / "tables"
SEED = 20261205
N_BOOT = 500


def boot_ci(df, stat, rng, unit="model"):
    ids = df[unit].unique()
    g = {k: v for k, v in df.groupby(unit)}
    vals = []
    for _ in range(N_BOOT):
        s = rng.choice(ids, len(ids))
        vals.append(stat(pd.concat([g[i] for i in s])))
    return np.percentile(vals, [2.5, 97.5])


def main():
    rng = np.random.default_rng(SEED)
    R = pd.read_csv(T / "stage_d_predictions.csv.gz")
    R["err"] = R.pred - R.truth
    R["ae"] = R.err.abs()
    keys = ["scenario", "select", "m", "method"]
    base = R[R.method == "mean"].set_index(["scenario", "select", "m", "rep", "fold", "model", "bench"]).err.rename("err_mean")
    R = R.join(base, on=["scenario", "select", "m", "rep", "fold", "model", "bench"])

    rows = []
    for k, g in R.groupby(keys):
        mae = g.ae.mean()
        skill = 1 - (g.err ** 2).sum() / (g.err_mean ** 2).sum()
        lo, hi = boot_ci(g, lambda d: d.ae.mean(), rng)
        r = dict(zip(keys, k), n_cells=len(g), n_models=g.model.nunique(), mae_pts=100 * mae, mae_lo=100 * lo, mae_hi=100 * hi,
                 rmse_pts=100 * np.sqrt((g.err ** 2).mean()), skill_vs_mean=skill,
                 ridge_fallback_rate=g.fallback.mean() if k[3] == "ridge" else np.nan)
        if "lo" in g and g.lo.notna().any():
            gg = g.dropna(subset=["lo"])
            r["coverage80"] = ((gg.truth >= gg.lo) & (gg.truth <= gg.hi)).mean()
            r["interval_width_pts"] = 100 * (gg.hi - gg.lo).mean()
        rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(T / "stage_d_accuracy.csv", index=False)

    # Per-benchmark accuracy (random scenario, random selection, m = 3, low-rank k=1)
    g = R[(R.scenario == "random") & (R.select == "random") & (R.m == 3) & (R.method == "lowrank_k1")]
    pb = (g.groupby("bench").apply(lambda d: pd.Series(dict(
        n_cells=len(d), mae_pts=100 * d.ae.mean(),
        skill_vs_mean=1 - (d.err ** 2).sum() / (d.err_mean ** 2).sum(),
        coverage80=((d.truth >= d.lo) & (d.truth <= d.hi)).mean()))).reset_index())
    pb["label"] = pb.bench.map(short)
    pb.sort_values("skill_vs_mean").to_csv(T / "stage_d_per_benchmark_m3.csv", index=False)

    # Ranking accuracy: two test models, scored on DIFFERENT randomly chosen observed sets, compared on a
    # benchmark that neither had in its observed set. Correct if the predicted order matches the true order.
    rk = []
    sub = R[(R.select == "random") & R.scenario.isin(["random", "temporal", "developer"])].copy()
    sub["run_dev"] = sub.get("developer", pd.Series("", index=sub.index)).fillna("")  # pairs only within one fit
    for (sc, m, meth, rep, fold, _), g in sub.groupby(["scenario", "m", "method", "rep", "fold", "run_dev"]):
        for b, gb in g.groupby("bench"):
            if len(gb) < 2:
                continue
            t, p = gb.truth.values, gb.pred.values
            i, j = np.triu_indices(len(t), 1)
            gap = np.abs(t[i] - t[j])
            keep = gap > 0
            correct = (np.sign(p[i] - p[j]) == np.sign(t[i] - t[j]))[keep]
            ties = (p[i] == p[j])[keep]
            rk.append(pd.DataFrame(dict(scenario=sc, m=m, method=meth, bench=b, gap=gap[keep], correct=np.where(ties, 0.5, correct.astype(float)))))
    RK = pd.concat(rk, ignore_index=True)
    RK["gap_bin"] = pd.cut(100 * RK.gap, [0, 5, 15, 100], labels=["< 5 points", "5-15 points", "> 15 points"])
    rank_tab = RK.groupby(["scenario", "method", "m", "gap_bin"], observed=True).agg(accuracy=("correct", "mean"), n_pairs=("correct", "size")).reset_index()
    rank_all = RK.groupby(["scenario", "method", "m"]).agg(accuracy=("correct", "mean"), n_pairs=("correct", "size")).reset_index()
    rank_all["gap_bin"] = "all pairs"
    pd.concat([rank_tab, rank_all]).to_csv(T / "stage_d_ranking.csv", index=False)
    share = RK[(RK.scenario == "random") & (RK.method == "lowrank_k1") & (RK.m == 3)].gap_bin.value_counts(normalize=True).round(3).to_dict()

    # Headline numbers
    def get(sc, sel, m, meth, col):
        q = S[(S.scenario == sc) & (S.select == sel) & (S.m == m) & (S.method == meth)]
        return round(float(q[col].iloc[0]), 3) if len(q) else None
    head = {}
    for sc, sel in [("random", "random"), ("temporal", "random"), ("developer", "random")]:
        for m in [1, 3, 8]:
            for meth in ["mean", "corr_proxy", "ridge", "lowrank_k1", "lowrank_k3"]:
                head[f"{sc}_m{m}_{meth}_mae"] = get(sc, sel, m, meth, "mae_pts")
            head[f"{sc}_m{m}_lowrank_k1_skill"] = get(sc, sel, m, "lowrank_k1", "skill_vs_mean")
            head[f"{sc}_m{m}_lowrank_k1_cov80"] = get(sc, sel, m, "lowrank_k1", "coverage80")
            head[f"{sc}_m{m}_lowrank_k1_width"] = get(sc, sel, m, "lowrank_k1", "interval_width_pts")
    for meth in ["mean", "corr_proxy", "ridge", "lowrank_k1", "lowrank_k3"]:
        head[f"old_to_new_{meth}_mae"] = get("old_to_new", "old benchmarks", -1, meth, "mae_pts")
        head[f"old_to_new_{meth}_skill"] = get("old_to_new", "old benchmarks", -1, meth, "skill_vs_mean")
    head["old_to_new_lowrank_k1_cov80"] = get("old_to_new", "old benchmarks", -1, "lowrank_k1", "coverage80")
    for sel in ["random", "central", "diverse"]:
        for m in [1, 3, 5]:
            head[f"select_{sel}_m{m}_lowrank_k1_mae"] = get("random", sel, m, "lowrank_k1", "mae_pts")
    ra = rank_tab[(rank_tab.scenario == "random") & (rank_tab.method == "lowrank_k1")]
    head["ranking_random_lowrank_k1"] = {f"m{m}": {str(b): round(float(a), 3) for b, a in zip(g.gap_bin, g.accuracy)} for m, g in ra.groupby("m")}
    head["ranking_gap_share_m3"] = {str(k): v for k, v in share.items()}
    head["worst_benchmarks_m3"] = pb.sort_values("skill_vs_mean").head(6)[["label", "mae_pts", "skill_vs_mean"]].round(3).to_dict(orient="records")
    head["best_benchmarks_m3"] = pb.sort_values("skill_vs_mean").tail(5)[["label", "mae_pts", "skill_vs_mean"]].round(3).to_dict(orient="records")
    dev = S[(S.scenario == "developer")]
    (T / "stage_d_summary.json").write_text(json.dumps(head, indent=1))
    print(json.dumps(head, indent=1))
    by_dev = R[(R.scenario == "developer") & (R.method == "lowrank_k1") & (R.m == 3)]
    if "developer" in by_dev:
        print(by_dev.groupby("developer").apply(lambda d: pd.Series(dict(mae=100 * d.ae.mean(), bias=100 * d.err.mean(), n=d.model.nunique()))).round(2))


if __name__ == "__main__":
    main()
