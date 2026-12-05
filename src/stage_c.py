"""Stage C: what does each benchmark add beyond the rest?

Two separate measures (never combined into one score):

 (1) Uniqueness: the share of a benchmark's variance NOT captured by the shared low-rank structure.
     * 30 benchmarks: 1 - out-of-sample R^2 when the benchmark's own held-out cells are predicted
       from the k-dimensional model fitted on everything else (10-fold over observed cells, 3 repeats).
       This is "how predictable is this benchmark from the shared dimensions".
     * 12-benchmark complete-case core: factor-analysis uniqueness (1-factor minres) from stage_b,
       as the textbook comparison.
 (2) Incremental predictive value: how much worse the OTHER benchmarks' held-out cells are predicted
     when benchmark j is removed from the data, on exactly the same held-out cells.
     * 30 benchmarks: low-rank model (k dims), delta RMSE in z-units; uncertainty from a bootstrap
       over models of the per-model mean squared-error difference.
     * Core: ridge regression of each target on the other benchmarks, leave-one-model-out CV;
       delta MAE / RMSE / R^2 when j is dropped from the predictors (each model group is one row,
       so no model appears in both train and test).

Usage: python -I src/stage_c.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import lowrank
from bench_info import category, short

ROOT = Path(__file__).resolve().parents[1]
P, T = ROOT / "data" / "processed", ROOT / "outputs" / "tables"
SEED = 20261205
K = 1           # primary: one shared dimension (stage B: k=1 gives most of the held-out gain)
K_ALT = 3       # sensitivity: the k with the lowest held-out error in stage B
N_REP, N_FOLD, N_BOOT = 3, 10, 1000


def cv_cells(Z, rng):
    obs = np.argwhere(~np.isnan(Z))
    for rep in range(N_REP):
        perm = rng.permutation(len(obs))
        for f, te in enumerate(np.array_split(perm, N_FOLD)):
            yield rep, f, obs[te]


def lowrank_analysis(X, k, rng):
    cols = list(X.columns)
    Z, _, _ = lowrank.standardize(X.values)
    p = len(cols)
    rec = []          # per held-out cell: model, bench, err_full, err_without_j for each j
    for rep, f, te in cv_cells(Z, rng):
        Ztr = Z.copy(); ii, jj = te[:, 0], te[:, 1]; Ztr[ii, jj] = np.nan
        truth = Z[ii, jj]
        U, V, b = lowrank.fit(Ztr, k=k, lam=1.0, iters=150, seed=rep)
        full = lowrank.predict(U, V, b)[ii, jj]
        d = dict(rep=rep, fold=f, model=ii, bench=jj, truth=truth, pred_full=full)
        for j in range(p):
            keep = [c for c in range(p) if c != j]
            Uj, Vj, bj = lowrank.fit(Ztr[:, keep], k=k, lam=1.0, iters=60, init=(U, V[keep], b[keep]))
            Pj = np.full(Z.shape, np.nan); Pj[:, keep] = lowrank.predict(Uj, Vj, bj)
            d[f"pred_wo_{j}"] = Pj[ii, jj]
        rec.append(pd.DataFrame(d))
    R = pd.concat(rec, ignore_index=True)
    rows = []
    for j, bname in enumerate(cols):
        own = R[R.bench == j]
        sse = ((own.truth - own.pred_full) ** 2).mean()
        r2_own = 1 - sse / own.truth.var(ddof=0)
        oth = R[(R.bench != j)]
        e_full = (oth.truth - oth.pred_full) ** 2
        e_wo = (oth.truth - oth[f"pred_wo_{j}"]) ** 2
        diff = (e_wo - e_full).groupby(oth.model).mean()   # per model, then bootstrap over models
        base = e_full.groupby(oth.model).mean()
        boots = []
        mids = diff.index.values
        for _ in range(N_BOOT):
            s = rng.choice(mids, len(mids))
            boots.append(np.sqrt(base.loc[s].mean() + diff.loc[s].mean()) - np.sqrt(base.loc[s].mean()))
        # Model-weighted (each model counts once), matching the bootstrap unit.
        d_rmse = np.sqrt(base.mean() + diff.mean()) - np.sqrt(base.mean())
        rows.append(dict(benchmark=bname, label=short(bname), category=category(bname), n_models=int(X[bname].notna().sum()),
                         heldout_r2_own=r2_own, uniqueness_oos=1 - r2_own,
                         delta_rmse_others=d_rmse, delta_rmse_lo=np.percentile(boots, 2.5), delta_rmse_hi=np.percentile(boots, 97.5),
                         rmse_others_full=np.sqrt(e_full.mean())))
    # Uncertainty for own-benchmark R^2: bootstrap over models
    for r in rows:
        j = cols.index(r["benchmark"])
        own = R[R.bench == j]
        g = own.groupby("model")
        sse_m = g.apply(lambda x: ((x.truth - x.pred_full) ** 2).sum()); n_m = g.size()
        mids = sse_m.index.values; vals = []
        var = own.truth.var(ddof=0)
        for _ in range(N_BOOT):
            s = rng.choice(mids, len(mids))
            vals.append(1 - (sse_m.loc[s].sum() / n_m.loc[s].sum()) / var)
        r["heldout_r2_own_lo"], r["heldout_r2_own_hi"] = np.percentile(vals, [2.5, 97.5])
    return pd.DataFrame(rows), R


def ridge_core(Xc, rng):
    cols = list(Xc.columns)
    A = Xc.values
    n, p = A.shape
    alphas = np.logspace(-2, 3, 30)

    def loo_pred(t, preds):
        out = np.empty(n)
        for i in range(n):
            tr = np.r_[0:i, i + 1:n]
            sc = StandardScaler().fit(A[tr][:, preds])
            m = RidgeCV(alphas=alphas).fit(sc.transform(A[tr][:, preds]), A[tr, t])
            out[i] = m.predict(sc.transform(A[i:i + 1, preds]))[0]
        return out

    metrics = lambda y, yh: dict(mae=np.mean(np.abs(y - yh)), rmse=np.sqrt(np.mean((y - yh) ** 2)),
                                 r2=1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))
    full = {}
    rows = []
    for t in range(p):
        preds = [c for c in range(p) if c != t]
        full[t] = loo_pred(t, preds)
        rows.append(dict(target=cols[t], label=short(cols[t]), **{f"{k}_full": v for k, v in metrics(A[:, t], full[t]).items()}))
    pred_tab = pd.DataFrame(rows)
    inc = []
    for j in range(p):
        d_mae, d_rmse, d_r2, per_model = [], [], [], np.zeros(n)
        for t in range(p):
            if t == j:
                continue
            preds = [c for c in range(p) if c not in (t, j)]
            wo = loo_pred(t, preds)
            mf, mw = metrics(A[:, t], full[t]), metrics(A[:, t], wo)
            d_mae.append(mw["mae"] - mf["mae"]); d_rmse.append(mw["rmse"] - mf["rmse"]); d_r2.append(mf["r2"] - mw["r2"])
            per_model += (np.abs(A[:, t] - wo) - np.abs(A[:, t] - full[t])) / (p - 1)
        boots = [per_model[rng.integers(0, n, n)].mean() for _ in range(N_BOOT)]
        inc.append(dict(benchmark=cols[j], label=short(cols[j]), delta_mae_mean=np.mean(d_mae), delta_rmse_mean=np.mean(d_rmse),
                        delta_r2_mean=np.mean(d_r2), delta_mae_lo=np.percentile(boots, 2.5), delta_mae_hi=np.percentile(boots, 97.5)))
    return pred_tab, pd.DataFrame(inc)


def main():
    rng = np.random.default_rng(SEED)
    X = pd.read_csv(P / "cohort_frontier.csv", index_col=0)
    out = {}
    for k in (K, K_ALT):
        tab, R = lowrank_analysis(X, k, rng)
        tab.to_csv(T / f"stage_c_lowrank_k{k}.csv", index=False)
        R[["rep", "fold", "model", "bench", "truth", "pred_full"]].to_csv(T / f"stage_c_heldout_cells_k{k}.csv", index=False)
        out[f"k{k}"] = dict(median_heldout_r2_own=round(float(tab.heldout_r2_own.median()), 3),
                            n_delta_ci_above_0=int((tab.delta_rmse_lo > 0).sum()))
        print(f"k={k}\n", tab.sort_values("uniqueness_oos", ascending=False)[["label", "n_models", "heldout_r2_own", "heldout_r2_own_lo", "heldout_r2_own_hi", "delta_rmse_others", "delta_rmse_lo", "delta_rmse_hi"]].round(3).to_string())
    Xc = pd.read_csv(P / "core_complete_case.csv", index_col=0)
    pt, inc = ridge_core(Xc, rng)
    fa = pd.read_csv(T / "stage_b_core_loadings.csv").query("n_factors == 1")[["benchmark", "uniqueness"]]
    core = pt.merge(inc, left_on=["target", "label"], right_on=["benchmark", "label"]).merge(fa, on="benchmark")
    core.to_csv(T / "stage_c_core_ridge.csv", index=False)
    print(core[["label", "uniqueness", "r2_full", "mae_full", "delta_mae_mean", "delta_mae_lo", "delta_mae_hi", "delta_r2_mean"]].round(4).to_string())
    (T / "stage_c_summary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
