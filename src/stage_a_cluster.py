"""Stage A (continued): clusters in what benchmarks share beyond general capability, and their stability.

Clustering input: the matrix of partial Spearman correlations controlling for leave-pair-out g
(from stage_a.py). Pairs with < 10 jointly observed models are set to 0 for clustering only
(i.e. "no evidence of extra overlap"); they are marked in the figures.
Linkage: average, distance = 1 - r. Clusters are cut where the average within-cluster residual
correlation exceeds CUT_R.

Stability: N_BOOT bootstrap resamples of models; in each, the full leave-pair-out partial-g matrix
is recomputed (rank-1 fits warm-started from the resample's all-benchmark fit to keep run time down).
A shortcut using one rank-1 fit for all pairs was tried and rejected: when both benchmarks of a
pair are in the fit, the general factor absorbs their shared variance (e.g. ARC-AGI / ARC-AGI-2
residual r = 0.29 vs 0.84 leave-pair-out).

Usage: python -I src/stage_a_cluster.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage, leaves_list
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).parent))
import lowrank
from bench_info import short

ROOT = Path(__file__).resolve().parents[1]
P, T = ROOT / "data" / "processed", ROOT / "outputs" / "tables"
CUT_R = 0.4
N_BOOT = 100
SEED = 20261205
MIN_N = 10


def partial_g_matrix(A, min_other=3):
    """Leave-pair-out partial Spearman matrix (same definition as stage_a.py), warm-started fits."""
    from stage_a import partial_spearman
    Z, _, _ = lowrank.standardize(A)
    U0, V0, b0 = lowrank.fit(Z, k=1, lam=1.0, iters=100)
    p = A.shape[1]
    R = np.full((p, p), np.nan); np.fill_diagonal(R, 1)
    for a in range(p):
        for c in range(a + 1, p):
            m = ~np.isnan(A[:, a]) & ~np.isnan(A[:, c])
            if m.sum() < MIN_N:
                continue
            keep = [j for j in range(p) if j not in (a, c)]
            Zk = Z[:, keep]
            U, V, _ = lowrank.fit(Zk, k=1, lam=1.0, iters=40, init=(U0, V0[keep], b0[keep]))
            g = U[:, 0] * (1 if np.nanmean(V[:, 0]) >= 0 else -1)
            g[(~np.isnan(Zk)).sum(1) < min_other] = np.nan
            mg = m & ~np.isnan(g)
            if mg.sum() >= MIN_N and np.ptp(g[mg]) > 0:
                R[a, c] = R[c, a] = partial_spearman(A[mg, a], A[mg, c], g[mg])
    return R


def residual_corr(A, rng_idx=None):
    """Pairwise Spearman of rank-1 residuals (observed cells only)."""
    Z, _, _ = lowrank.standardize(A)
    U, V, b = lowrank.fit(Z, k=1, lam=1.0, iters=100)
    E = Z - lowrank.predict(U, V, b)
    E[np.isnan(Z)] = np.nan
    p = A.shape[1]
    R = np.full((p, p), np.nan)
    np.fill_diagonal(R, 1)
    for a in range(p):
        for c in range(a + 1, p):
            m = ~np.isnan(E[:, a]) & ~np.isnan(E[:, c])
            if m.sum() >= MIN_N:
                R[a, c] = R[c, a] = stats.spearmanr(E[m, a], E[m, c]).statistic
    return R


def cluster(R):
    D = 1 - np.nan_to_num(R, nan=0.0)
    np.fill_diagonal(D, 0)
    D = np.clip((D + D.T) / 2, 0, 2)
    L = linkage(squareform(D, checks=False), method="average")
    return L, fcluster(L, t=1 - CUT_R, criterion="distance")


def main():
    X = pd.read_csv(P / "cohort_frontier.csv", index_col=0)
    cols = list(X.columns)
    A = X.values
    Rg = pd.read_csv(T / "stage_a_matrix_partial_g_frontier.csv", index_col=0).loc[cols, cols].values
    L, lab = cluster(Rg)
    order = leaves_list(L)

    Rw = partial_g_matrix(A)  # warm-started version on the full data, checked against stage_a.py
    iu = np.triu_indices(len(cols), 1)
    ok = ~np.isnan(Rg[iu]) & ~np.isnan(Rw[iu])
    agree = stats.pearsonr(Rg[iu][ok], Rw[iu][ok]).statistic
    _, lab_ref = cluster(Rw)

    rng = np.random.default_rng(SEED)
    co = np.zeros((len(cols), len(cols)))
    aris = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(A), len(A))
        Rb = partial_g_matrix(A[idx])
        _, lb = cluster(Rb)
        co += (lb[:, None] == lb[None, :])
        aris.append(adjusted_rand_score(lab_ref, lb))
    co /= N_BOOT

    clusters = []
    for k in np.unique(lab):
        members = [cols[i] for i in np.where(lab == k)[0]]
        if len(members) < 2:
            continue
        ii = [cols.index(m) for m in members]
        sub = Rg[np.ix_(ii, ii)][np.triu_indices(len(ii), 1)]
        cosub = co[np.ix_(ii, ii)][np.triu_indices(len(ii), 1)]
        clusters.append(dict(members=[short(m) for m in members], mean_residual_r=round(float(np.nanmean(sub)), 2),
                             mean_bootstrap_coassignment=round(float(cosub.mean()), 2)))
    clusters.sort(key=lambda c: -c["mean_residual_r"])
    out = dict(cut_residual_r=CUT_R, n_clusters_ge2=len(clusters),
               singletons=[short(cols[i]) for i in range(len(cols)) if (lab == lab[i]).sum() == 1],
               warmstart_vs_stage_a_agreement_r=round(float(agree), 3),
               bootstrap_ARI_median=round(float(np.median(aris)), 3),
               bootstrap_ARI_iqr=[round(float(np.percentile(aris, 25)), 3), round(float(np.percentile(aris, 75)), 3)],
               clusters=clusters)
    (T / "stage_a_clusters.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(co, index=cols, columns=cols).to_csv(T / "stage_a_bootstrap_coassignment.csv")
    pd.Series([cols[i] for i in order]).to_csv(T / "stage_a_cluster_order.csv", index=False, header=["benchmark"])
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
