"""Stage A: pairwise correlation structure of the benchmark collection.

For each benchmark pair (jointly observed models only):
  * Spearman (primary) and Pearson (robustness) correlations, n, bootstrap 95% CI;
  * partial Spearman controlling for model release date;
  * partial Spearman controlling for general capability g, where g is a one-dimensional
    low-rank score fitted WITHOUT the two benchmarks in the pair (so the control is not built
    from the scores being correlated).
Pairs with fewer than MIN_N jointly observed models are reported as missing.

Usage: python -I src/stage_a.py [cohort_name]   (default: frontier)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from bench_info import category, short
import lowrank

ROOT = Path(__file__).resolve().parents[1]
P, T = ROOT / "data" / "processed", ROOT / "outputs" / "tables"
MIN_N = 10
N_BOOT = 1000
SEED = 20261205


def rank(x):
    return stats.rankdata(x)


def partial_spearman(x, y, z):
    """Spearman correlation of x and y after removing a linear effect of rank(z) from rank(x), rank(y)."""
    rx, ry, rz = rank(x), rank(y), rank(z)
    A = np.c_[np.ones_like(rz), rz]
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return np.corrcoef(ex, ey)[0, 1]


def boot_ci(x, y, rng, n_boot=N_BOOT):
    n = len(x)
    rx, ry = rank(x), rank(y)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = np.empty(n_boot)
    for b in range(n_boot):
        i = idx[b]
        vals[b] = stats.spearmanr(x[i], y[i]).statistic
    vals = vals[np.isfinite(vals)]
    return np.percentile(vals, [2.5, 97.5])


def leave_pair_out_g(Z, j1, j2, min_other=3):
    """Rank-1 general score from all benchmarks except j1, j2; NaN for models with < min_other of them."""
    keep = [c for c in range(Z.shape[1]) if c not in (j1, j2)]
    Zk = Z[:, keep]
    U, V, b = lowrank.fit(Zk, k=1, lam=1.0, iters=100)
    g = U[:, 0]
    if np.nanmean(V[:, 0]) < 0:
        g = -g
    g[(~np.isnan(Zk)).sum(1) < min_other] = np.nan
    return g


def main(name="frontier"):
    X = pd.read_csv(P / f"cohort_{name}.csv", index_col=0)
    meta = pd.read_csv(P / "group_meta.csv", index_col=0, parse_dates=["release_date"]).loc[X.index]
    date = meta.release_date.map(pd.Timestamp.toordinal).values.astype(float)
    cols = list(X.columns)
    A = X.values
    Z, _, _ = lowrank.standardize(A)
    rng = np.random.default_rng(SEED)
    rows = []
    for a in range(len(cols)):
        for c in range(a + 1, len(cols)):
            m = ~np.isnan(A[:, a]) & ~np.isnan(A[:, c])
            n = int(m.sum())
            r = dict(b1=cols[a], b2=cols[c], n=n)
            if n >= MIN_N:
                x, y = A[m, a], A[m, c]
                r["spearman"] = stats.spearmanr(x, y).statistic
                r["pearson"] = stats.pearsonr(x, y).statistic
                r["ci_lo"], r["ci_hi"] = boot_ci(x, y, rng)
                r["partial_date"] = partial_spearman(x, y, date[m])
                g = leave_pair_out_g(Z, a, c)
                mg = m & ~np.isnan(g)
                r["n_g"] = int(mg.sum())
                if mg.sum() >= MIN_N:
                    r["partial_g"] = partial_spearman(A[mg, a], A[mg, c], g[mg])
            rows.append(r)
    pairs = pd.DataFrame(rows)
    pairs["cat1"] = pairs.b1.map(category); pairs["cat2"] = pairs.b2.map(category)
    pairs["same_category"] = pairs.cat1 == pairs.cat2
    pairs.to_csv(T / f"stage_a_pairs_{name}.csv", index=False)

    def mat(col):
        M = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
        for _, r in pairs.iterrows():
            M.loc[r.b1, r.b2] = M.loc[r.b2, r.b1] = r.get(col, np.nan)
        return M
    for col in ["spearman", "pearson", "partial_date", "partial_g", "n"]:
        M = mat(col)
        if col == "n":
            v = M.to_numpy(dtype=float, copy=True); np.fill_diagonal(v, X.notna().sum().values)
            M = pd.DataFrame(v, index=cols, columns=cols)
        M.to_csv(T / f"stage_a_matrix_{col}_{name}.csv")

    ok = pairs.dropna(subset=["spearman"])
    summ = dict(cohort=name, benchmarks=len(cols), models=len(X), pairs_total=len(pairs), pairs_with_n_ge_10=len(ok),
                median_pair_n=float(ok.n.median()))
    for col in ["spearman", "pearson", "partial_date", "partial_g"]:
        v = ok[col].dropna()
        summ[f"median_{col}"] = round(float(v.median()), 3)
        summ[f"share_{col}_gt_0.7"] = round(float((v > 0.7).mean()), 3)
        summ[f"share_{col}_ci_or_value_lt_0.3"] = round(float((v < 0.3).mean()), 3)
    summ["median_spearman_same_category"] = round(float(ok[ok.same_category].spearman.median()), 3)
    summ["median_spearman_diff_category"] = round(float(ok[~ok.same_category].spearman.median()), 3)
    summ["n_same_category_pairs"] = int(ok.same_category.sum())
    summ["share_ci_lo_gt_0"] = round(float((ok.ci_lo > 0).mean()), 3)
    summ["median_ci_width"] = round(float((ok.ci_hi - ok.ci_lo).median()), 3)
    (T / f"stage_a_summary_{name}.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "frontier")
