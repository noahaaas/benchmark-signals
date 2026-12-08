"""Stage D: can we fill in (and compare on) benchmarks a model was never scored on?

Test models: model groups in the frontier cohort with >= MIN_OBS observed benchmarks.
For each test model we keep m of its observed scores (the "observed set"), hide the rest, and
predict the hidden ones. Hidden cells are never used for fitting, standardization or calibration;
every model is evaluated only when it is outside the training data (grouped by model).

Scenarios (assumptions documented; synthetic missingness is not proof of how real gaps arise):
  random      5-fold over test models x 5 repeats; observed set drawn at random.
  temporal    test = models released on/after 2026-07-01; training = only models released before.
  developer   test = all models from one developer; training excludes that developer entirely.
  old_to_new  observed set = the model's scores on benchmarks released before 2025-06-01;
              hidden = benchmarks released 2025-09-01 or later.
How the observed set is chosen (random scenario only): random, "central" (benchmarks most
predictable from the shared dimension, stage C), "diverse" (one per residual family, stage A).

Methods: benchmark mean; best single correlated proxy (linear fit); low-rank k=1 and k=3;
ridge on the observed set (complete cases only; falls back to the mean when < 10 training models).
Prediction intervals (low-rank): in every fit, 20% of the training models that have >= MIN_OBS scores
are treated exactly like test models (same observed-set rule, the rest of their scores hidden from
the fit). The 10th/90th percentiles of their standardized residuals give an 80% interval
(pooled across benchmarks, rescaled by each benchmark's SD). A first version calibrated on random
hidden cells of fully observed training models gave 51% coverage instead of 80%: errors for a
model seen on 3 benchmarks are much larger than for a model seen on 25.

Usage: python -I src/stage_d.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV

sys.path.insert(0, str(Path(__file__).parent))
import lowrank
from bench_info import short

ROOT = Path(__file__).resolve().parents[1]
P, T = ROOT / "data" / "processed", ROOT / "outputs" / "tables"
SEED = 20261205
MIN_OBS = 10
M_GRID = [1, 2, 3, 5, 8]
N_FOLD, N_REP = 5, 5


class Data:
    def __init__(self):
        self.X = pd.read_csv(P / "cohort_frontier.csv", index_col=0)
        self.meta = pd.read_csv(P / "group_meta.csv", index_col=0, parse_dates=["release_date"]).loc[self.X.index]
        self.cols = list(self.X.columns)
        self.A = self.X.values
        self.nobs = (~np.isnan(self.A)).sum(1)
        bm = pd.read_csv(ROOT / "data" / "raw" / "epoch_2026-12-05" / "benchmark_metadata.csv").set_index("benchmark")
        self.brel = pd.to_datetime(bm.release_date.reindex(self.cols))
        c = pd.read_csv(T / "stage_c_lowrank_k1.csv").set_index("benchmark")
        self.centrality = c.heldout_r2_own.reindex(self.cols).values
        fam = json.loads((T / "stage_a_clusters.json").read_text())["clusters"]
        lab2b = {short(b): b for b in self.cols}
        self.family = {}
        for i, f in enumerate(fam):
            for m in f["members"]:
                self.family[lab2b[m]] = i
        nxt = len(fam)
        for b in self.cols:
            if b not in self.family:
                self.family[b] = nxt; nxt += 1


def choose_observed(D, i, m, how, rng):
    have = np.where(~np.isnan(D.A[i]))[0]
    if how == "random":
        return rng.choice(have, m, replace=False)
    if how == "central":
        return have[np.argsort(-D.centrality[have])][:m]
    if how == "diverse":  # most central member of each family, families in order of their best member
        fams = {}
        for j in have[np.argsort(-D.centrality[have])]:
            fams.setdefault(D.family[D.cols[j]], []).append(j)
        order = [v[0] for v in sorted(fams.values(), key=lambda v: -D.centrality[v[0]])]
        rest = [j for j in have[np.argsort(-D.centrality[have])] if j not in order]
        return np.array((order + rest)[:m])
    raise ValueError(how)


def predict_all(D, train_rows, test_obs, rng, obs_rule, ks=(1, 3)):
    """train_rows: models whose full data is training. test_obs: dict test row -> observed cols.
    obs_rule(i): observed-set rule, applied to calibration models too.
    Returns dict method -> (pred matrix in score units, lo offsets, hi offsets per benchmark)."""
    A = D.A
    train_rows = np.asarray(train_rows)
    W = np.full_like(A, np.nan)
    W[train_rows] = A[train_rows]
    for i, js in test_obs.items():
        W[i, js] = A[i, js]
    rich = train_rows[D.nobs[train_rows] >= MIN_OBS]
    cal_models = rich[rng.random(len(rich)) < 0.20]
    cal_hidden = []
    for i in cal_models:
        js = obs_rule(i)
        if js is None or len(js) == 0:
            continue
        hid = [t for t in range(len(D.cols)) if t not in set(js) and not np.isnan(A[i, t])]
        W[i, hid] = np.nan
        cal_hidden += [(i, t) for t in hid]
    cal_hidden = np.array(cal_hidden, dtype=int).reshape(-1, 2)
    mu = np.nanmean(W, 0); sd = np.nanstd(W, 0, ddof=1); sd[~(sd > 0)] = 1
    Z = (W - mu) / sd
    out = {"mean": (np.tile(mu, (len(A), 1)), None, None)}
    for k in ks:
        U, V, b = lowrank.fit(Z, k=k, lam=1.0, iters=100, seed=int(rng.integers(1e6)))
        Pz = lowrank.predict(U, V, b)
        Ps = np.clip(Pz * sd + mu, 0, 1)  # scores are fractions correct: an estimate can't leave 0-100%
        lo = hi = None
        if len(cal_hidden) >= 20:
            cr, cc = cal_hidden[:, 0], cal_hidden[:, 1]
            zres = (A[cr, cc] - Ps[cr, cc]) / sd[cc]
            ql, qh = np.percentile(zres, [10, 90])
            lo, hi = ql * sd, qh * sd
        out[f"lowrank_k{k}"] = (Ps, lo, hi)
    # correlation proxy and ridge, per test cell
    Pc = np.full_like(A, np.nan); Pr = np.full_like(A, np.nan)
    Tr = W[train_rows]
    rho_cache = {}
    for i, js in test_obs.items():
        for t in range(len(D.cols)):
            if t in js or np.isnan(A[i, t]):
                continue
            best, bs = -1, None
            for s in js:
                key = (t, s)
                if key not in rho_cache:
                    mm = ~np.isnan(Tr[:, t]) & ~np.isnan(Tr[:, s])
                    rho_cache[key] = (stats.spearmanr(Tr[mm, t], Tr[mm, s]).statistic if mm.sum() >= 10 else np.nan, mm)
                r, mm = rho_cache[key]
                if np.isfinite(r) and abs(r) > best:
                    best, bs = abs(r), s
            if bs is None:
                Pc[i, t] = mu[t]
            else:
                mm = rho_cache[(t, bs)][1]
                sl, ic = np.polyfit(Tr[mm, bs], Tr[mm, t], 1)
                Pc[i, t] = ic + sl * A[i, bs]
            mm = ~np.isnan(Tr[:, t]) & (~np.isnan(Tr[:, js])).all(1)
            if mm.sum() >= max(10, len(js) + 3):
                rg = RidgeCV(alphas=np.logspace(-3, 2, 20)).fit(Tr[mm][:, js], Tr[mm, t])
                Pr[i, t] = rg.predict(A[i:i + 1, js])[0]
            else:
                Pr[i, t] = np.nan  # recorded as fallback, then filled with the mean
    out["corr_proxy"] = (np.clip(Pc, 0, 1), None, None)
    out["ridge"] = (np.clip(Pr, 0, 1), None, None)
    return out


def collect(D, preds, test_obs, meta_row):
    rows = []
    for i, js in test_obs.items():
        for t in range(len(D.cols)):
            if t in js or np.isnan(D.A[i, t]):
                continue
            for meth, (Pm, lo, hi) in preds.items():
                p = Pm[i, t]
                fb = False
                if meth == "ridge" and np.isnan(p):
                    p, fb = preds["mean"][0][i, t], True
                r = dict(meta_row, model=D.X.index[i], bench=D.cols[t], method=meth, truth=D.A[i, t], pred=p, fallback=fb)
                if lo is not None and np.isfinite(lo[t]):
                    r["lo"], r["hi"] = p + lo[t], p + hi[t]
                rows.append(r)
    return rows


def main():
    rng = np.random.default_rng(SEED)
    D = Data()
    test = np.where(D.nobs >= MIN_OBS)[0]
    allrows = []

    # random scenario
    for rep in range(N_REP):
        folds = np.array_split(rng.permutation(test), N_FOLD)
        for f, fold in enumerate(folds):
            train = np.setdiff1d(np.arange(len(D.A)), fold)
            for m in M_GRID:
                for how in ["random", "central", "diverse"]:
                    rule = lambda i, m=m, how=how: choose_observed(D, i, m, how, rng)
                    obs = {i: rule(i) for i in fold}
                    preds = predict_all(D, train, obs, rng, rule)
                    allrows += collect(D, preds, obs, dict(scenario="random", select=how, m=m, rep=rep, fold=f))
        print("random rep", rep, "done", flush=True)

    # temporal
    cut = pd.Timestamp("2026-07-01")
    rd = D.meta.release_date.values
    ttest = test[rd[test] >= cut]
    train = np.where(rd < cut)[0]
    for rep in range(N_REP):
        for m in M_GRID:
            rule = lambda i, m=m: choose_observed(D, i, m, "random", rng)
            obs = {i: rule(i) for i in ttest}
            preds = predict_all(D, train, obs, rng, rule)
            allrows += collect(D, preds, obs, dict(scenario="temporal", select="random", m=m, rep=rep, fold=0))
    print("temporal done", flush=True)

    # developer
    for dev in ["OpenAI", "Anthropic", "Google DeepMind"]:
        isdev = (D.meta.developer == dev).values
        dtest = test[isdev[test]]
        train = np.where(~isdev)[0]
        for rep in range(N_REP):
            for m in M_GRID:
                rule = lambda i, m=m: choose_observed(D, i, m, "random", rng)
                obs = {i: rule(i) for i in dtest}
                preds = predict_all(D, train, obs, rng, rule)
                allrows += collect(D, preds, obs, dict(scenario="developer", select="random", m=m, rep=rep, fold=0, developer=dev))
    print("developer done", flush=True)

    # old -> new benchmarks
    old = np.where(D.brel < pd.Timestamp("2025-06-01"))[0]
    new = set(np.where(D.brel >= pd.Timestamp("2025-09-01"))[0])
    for rep in range(N_REP):
        folds = np.array_split(rng.permutation(test), N_FOLD)
        for f, fold in enumerate(folds):
            train = np.setdiff1d(np.arange(len(D.A)), fold)
            def rule(i):
                js = np.array([j for j in old if not np.isnan(D.A[i, j])], dtype=int)
                return js if len(js) >= 2 and any((not np.isnan(D.A[i, t])) for t in new) else None
            obs = {i: rule(i) for i in fold}
            obs = {i: js for i, js in obs.items() if js is not None}
            preds = predict_all(D, train, obs, rng, rule)
            rows = collect(D, preds, obs, dict(scenario="old_to_new", select="old benchmarks", m=-1, rep=rep, fold=f))
            allrows += [r for r in rows if D.cols.index(r["bench"]) in new]
    print("old_to_new done", flush=True)

    R = pd.DataFrame(allrows)
    R["n_observed"] = R.m
    R.to_csv(T / "stage_d_predictions.csv.gz", index=False, compression="gzip")
    print(len(R), "prediction rows written")


if __name__ == "__main__":
    main()
