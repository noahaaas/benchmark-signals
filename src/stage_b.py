"""Stage B: how many latent dimensions do the benchmarks share?

Three complementary views:
 1. Complete-case core: the largest set of benchmarks that a reasonable number of models all have
    (chosen greedily from the audit). Exploratory factor analysis (minimum residual, oblimin) with
    parallel analysis and a scree plot; PCA for comparison. Scores are rank-based inverse-normal
    transformed within benchmark (robust to ceiling/floor effects); raw z-scores as a check.
 2. Pairwise view over the 18 best-covered benchmarks: PCA of the pairwise Spearman matrix
    (made positive definite with the nearest-correlation-matrix projection), to compare with Epoch's
    "first component is about half the variance" result.
 3. Sparse view over all 30 benchmarks: low-rank models with k = 0..5 dimensions, fitted on observed
    cells only, compared by held-out error on cells hidden by 10-fold cross-validation. This counts
    dimensions by whether they help predict scores nobody showed the model.

Usage: python -I src/stage_b.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import factor_analyzer.factor_analyzer as _fa_mod
from factor_analyzer import FactorAnalyzer

# factor_analyzer 0.5.1 passes `force_all_finite`, which scikit-learn >= 1.8 renamed to `ensure_all_finite`.
_orig_check_array = _fa_mod.check_array
def _check_array(*a, **kw):
    if "force_all_finite" in kw:
        kw["ensure_all_finite"] = kw.pop("force_all_finite")
    return _orig_check_array(*a, **kw)
_fa_mod.check_array = _check_array
from scipy import stats
from statsmodels.stats.correlation_tools import corr_nearest

sys.path.insert(0, str(Path(__file__).parent))
import lowrank
from bench_info import short

ROOT = Path(__file__).resolve().parents[1]
P, T = ROOT / "data" / "processed", ROOT / "outputs" / "tables"
SEED = 20261205
CORE_MIN_MODELS = 40


def inv_normal(col):
    r = stats.rankdata(col)
    return stats.norm.ppf((r - 0.5) / len(r))


def parallel_analysis(n, p, n_iter=500, rng=None, q=95):
    """Eigenvalues of correlation matrices of random normal data (n x p): q-th percentile."""
    ev = np.empty((n_iter, p))
    for i in range(n_iter):
        R = np.corrcoef(rng.standard_normal((n, p)), rowvar=False)
        ev[i] = np.sort(np.linalg.eigvalsh(R))[::-1]
    return np.percentile(ev, q, axis=0)


def choose_core(X):
    """Greedy: add the benchmark that keeps the most complete models, stop before < CORE_MIN_MODELS."""
    O = X.notna()
    S = [O.sum().idxmax()]
    while True:
        cand = [(int(O[S + [c]].all(axis=1).sum()), c) for c in X.columns if c not in S]
        n, c = max(cand)
        if n < CORE_MIN_MODELS:
            break
        S.append(c)
    return S


def efa_block(Xc, rng, label):
    out = {}
    for tname, M in [("inverse_normal", np.column_stack([inv_normal(Xc[:, j]) for j in range(Xc.shape[1])])),
                     ("zscore", (Xc - Xc.mean(0)) / Xc.std(0, ddof=1))]:
        R = np.corrcoef(M, rowvar=False)
        ev = np.sort(np.linalg.eigvalsh(R))[::-1]
        pa = parallel_analysis(*M.shape, rng=rng)
        n_pa = int(np.argmax(ev < pa)) if (ev < pa).any() else len(ev)
        # Factor analysis eigenvalues (reduced correlation matrix) for the PA comparison as well
        o = dict(eigenvalues=ev.round(3).tolist(), pa95=pa.round(3).tolist(), n_factors_parallel=n_pa,
                 pc1_share=round(float(ev[0] / ev.sum()), 3), pc2_share=round(float(ev[1] / ev.sum()), 3),
                 n_eigen_gt1=int((ev > 1).sum()))
        sols = {}
        for k in sorted({1, max(1, n_pa), 2}):
            fa = FactorAnalyzer(n_factors=k, method="minres", rotation="oblimin" if k > 1 else None)
            fa.fit(M)
            sols[k] = dict(loadings=np.round(fa.loadings_, 3).tolist(), uniqueness=np.round(fa.get_uniquenesses(), 3).tolist(),
                           communality=np.round(fa.get_communalities(), 3).tolist(),
                           variance_explained=np.round(fa.get_factor_variance()[1], 3).tolist())
            if k > 1 and hasattr(fa, "phi_") and fa.phi_ is not None:
                sols[k]["factor_correlations"] = np.round(fa.phi_, 3).tolist()
        o["solutions"] = sols
        out[tname] = o
    return out


def main():
    rng = np.random.default_rng(SEED)
    X = pd.read_csv(P / "cohort_frontier.csv", index_col=0)
    res = {}

    # 1. complete-case core
    core = choose_core(X)
    Xc = X[core].dropna()
    res["core"] = dict(benchmarks=[short(c) for c in core], n_models=len(Xc), **efa_block(Xc.values, rng, "core"))
    Xc.to_csv(P / "core_complete_case.csv")
    # loadings table for the 1-factor and PA-chosen solutions
    rows = []
    for k, s in res["core"]["inverse_normal"]["solutions"].items():
        for j, b in enumerate(core):
            rows.append(dict(n_factors=k, benchmark=b, label=short(b), uniqueness=s["uniqueness"][j],
                             communality=s["communality"][j], **{f"F{f+1}": s["loadings"][j][f] for f in range(k)}))
    pd.DataFrame(rows).to_csv(T / "stage_b_core_loadings.csv", index=False)

    # Bootstrap stability of 1-factor loadings and of the PA count on the core
    B = 500
    L1 = np.empty((B, len(core))); npa = []
    M0 = np.column_stack([inv_normal(Xc.values[:, j]) for j in range(len(core))])
    for b in range(B):
        idx = rng.integers(0, len(Xc), len(Xc))
        Mb = np.column_stack([inv_normal(Xc.values[idx, j]) for j in range(len(core))])
        fa = FactorAnalyzer(n_factors=1, method="minres", rotation=None).fit(Mb)
        l = fa.loadings_[:, 0]; L1[b] = l if l.sum() > 0 else -l
        ev = np.sort(np.linalg.eigvalsh(np.corrcoef(Mb, rowvar=False)))[::-1]
        pa = parallel_analysis(*Mb.shape, n_iter=50, rng=rng)
        npa.append(int(np.argmax(ev < pa)) if (ev < pa).any() else len(ev))
    boot = pd.DataFrame({"benchmark": core, "label": [short(c) for c in core], "loading_median": np.median(L1, 0),
                         "loading_lo": np.percentile(L1, 2.5, 0), "loading_hi": np.percentile(L1, 97.5, 0)})
    boot.to_csv(T / "stage_b_core_loading_bootstrap.csv", index=False)
    res["core"]["bootstrap_parallel_analysis_counts"] = pd.Series(npa).value_counts().sort_index().to_dict()

    # 2. pairwise PCA over the min50 cohort
    X50 = pd.read_csv(P / "cohort_frontier_min50.csv", index_col=0)
    R = X50.corr(method="spearman", min_periods=10)
    nmiss = int(R.isna().values.sum() // 2)
    Rf = corr_nearest(R.fillna(R.stack().median()).values, threshold=1e-6)  # missing pairs (few) -> median, then PD projection
    ev = np.sort(np.linalg.eigvalsh(Rf))[::-1]
    res["pairwise18"] = dict(benchmarks=len(R), missing_pairs_filled_with_median=nmiss,
                             pc1_share=round(float(ev[0] / ev.sum()), 3), pc2_share=round(float(ev[1] / ev.sum()), 3),
                             eigenvalues=ev.round(3).tolist(),
                             pa95=parallel_analysis(int(X50.notna().sum().median()), len(R), rng=rng).round(3).tolist())

    # 3. sparse low-rank: k by held-out cell error (10-fold over observed cells), 3 repeats
    A = X.values
    Z, mu, sd = lowrank.standardize(A)
    obs = np.argwhere(~np.isnan(Z))
    cv = []
    for rep in range(3):
        perm = rng.permutation(len(obs)); folds = np.array_split(perm, 10)
        for f, te in enumerate(folds):
            Ztr = Z.copy(); ii, jj = obs[te, 0], obs[te, 1]; Ztr[ii, jj] = np.nan
            truth = Z[ii, jj]
            colmean = np.nanmean(Ztr, axis=0)
            cv.append(dict(rep=rep, fold=f, k=0, rmse=float(np.sqrt(np.mean((truth - colmean[jj]) ** 2)))))
            for k in range(1, 6):
                U, V, b = lowrank.fit(Ztr, k=k, lam=1.0, iters=150, seed=rep)
                pred = lowrank.predict(U, V, b)[ii, jj]
                cv.append(dict(rep=rep, fold=f, k=k, rmse=float(np.sqrt(np.mean((truth - pred) ** 2)))))
    cvd = pd.DataFrame(cv)
    cvd.to_csv(T / "stage_b_lowrank_cv.csv", index=False)
    s = cvd.groupby("k").rmse.agg(["mean", "std"]).round(4)
    res["sparse_lowrank_cv"] = s.reset_index().to_dict(orient="records")
    # share of observed variance (z units, =1 per benchmark) explained by k dims in held-out cells
    res["sparse_lowrank_cv_r2"] = {int(k): round(1 - v ** 2, 3) for k, v in s["mean"].items()}

    (T / "stage_b_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v if k != "core" else {kk: vv for kk, vv in v.items() if kk in ("benchmarks", "n_models", "bootstrap_parallel_analysis_counts")}) for k, v in res.items()}, indent=1))
    for t in ["inverse_normal", "zscore"]:
        o = res["core"][t]
        print(t, "PA factors:", o["n_factors_parallel"], "PC1 share:", o["pc1_share"], "PC2:", o["pc2_share"], "eig:", o["eigenvalues"][:4], "pa:", o["pa95"][:4])


if __name__ == "__main__":
    main()
