"""Stage E: out-of-sample test on SecureBio's biology benchmarks (not part of the Epoch data).

For each SecureBio measure T (VCT, HPCT, MBCT, WCB, Bio Capabilities Index):
  * T is added as a 31st column to the Epoch frontier matrix (matched model families only).
  * Leave-one-model-out: for each model with a T score, its T score is hidden, the one-factor low-rank model is
    refitted on everything else, and T is predicted from that model's Epoch scores. No T score of the predicted
    model is ever used.
  * Baselines: the mean of T (no information), and a linear fit of T on release date (age only).
  * 80% intervals: jackknife+ style, from the leave-one-out residuals of the OTHER models.
  * Temporal test: fit on models released before 2026-07-01 only, predict T for models released after.
Refusal filter: rows with refusal > threshold are excluded (25% primary; 10% and 50% sensitivity).

Usage: python -I src/stage_e.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import lowrank

ROOT = Path(__file__).resolve().parents[1]
P, T = ROOT / "data" / "processed", ROOT / "outputs" / "tables"
BENCH = ["VCT", "HPCT", "MBCT", "WCB", "BCI"]
CUT = pd.Timestamp("2026-07-01")


def build(X, sb, target, max_ref):
    s = sb[(sb.benchmark == target) & sb.in_cohort & (sb.refusal_pct <= max_ref)]
    s = s.groupby("epoch_group").accuracy_pct.max()   # one row per family (max, as for Epoch)
    A = X.copy()
    A["__T"] = s.reindex(A.index)
    return A, s


def loo(A, rows, k=1):
    Z, mu, sd = lowrank.standardize(A.values)
    t = A.shape[1] - 1
    U0, V0, b0 = lowrank.fit(Z, k=k, lam=1.0, iters=150)
    pred = {}
    for i in rows:
        Zi = Z.copy(); Zi[i, t] = np.nan
        U, V, b = lowrank.fit(Zi, k=k, lam=1.0, iters=60, init=(U0, V0, b0))
        pred[i] = lowrank.predict(U, V, b)[i, t] * sd[t] + mu[t]
    return pred


def evaluate(A, s, dates, max_ref, target):
    idx = {m: i for i, m in enumerate(A.index)}
    rows = [idx[m] for m in s.index]
    # need Epoch scores for the model: at least 3 Epoch benchmarks observed
    nobs = (~np.isnan(A.values[:, :-1])).sum(1)
    rows = [i for i in rows if nobs[i] >= 3]
    y = A.values[rows, -1]
    p = np.array([v for v in loo(A, rows).values()])
    # baselines, leave-one-out as well
    n = len(rows)
    mean_pred = np.array([(y.sum() - y[j]) / (n - 1) for j in range(n)])
    d = np.array([dates[A.index[i]].toordinal() for i in rows], float)
    date_pred = np.empty(n)
    for j in range(n):
        m = np.arange(n) != j
        sl, ic = np.polyfit(d[m], y[m], 1)
        date_pred[j] = ic + sl * d[j]
    res = y - p
    lo = np.empty(n); hi = np.empty(n)
    for j in range(n):
        r = np.delete(res, j)
        lo[j], hi[j] = p[j] + np.percentile(r, 10), p[j] + np.percentile(r, 90)
    r2 = lambda yh: 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)
    out = dict(target=target, max_refusal=max_ref, n=n,
               r2_lowrank=r2(p), r2_date=r2(date_pred), r2_mean=r2(mean_pred),
               mae_lowrank=np.mean(np.abs(res)), mae_date=np.mean(np.abs(y - date_pred)), mae_mean=np.mean(np.abs(y - mean_pred)),
               spearman_lowrank=stats.spearmanr(p, y).statistic, coverage80=np.mean((y >= lo) & (y <= hi)),
               interval_width=np.mean(hi - lo), sd_target=np.std(y, ddof=1))
    # bootstrap CI for r2_lowrank over models
    rng = np.random.default_rng(20261205)
    bs = []
    for _ in range(2000):
        k = rng.integers(0, n, n)
        yy, pp = y[k], p[k]
        bs.append(1 - np.sum((yy - pp) ** 2) / np.sum((yy - yy.mean()) ** 2))
    out["r2_lowrank_lo"], out["r2_lowrank_hi"] = np.percentile(bs, [2.5, 97.5])
    per = pd.DataFrame(dict(model=A.index[rows], actual=y, predicted=p, lo=lo, hi=hi, date_pred=date_pred,
                            release=[dates[A.index[i]].date() for i in rows]))
    return out, per


def temporal(A, s, dates, target):
    old = [m for m in A.index if dates[m] < CUT]
    new = [m for m in s.index if dates[m] >= CUT]
    B = A.copy()
    B.loc[new, "__T"] = np.nan
    Z, mu, sd = lowrank.standardize(B.values)
    U, V, b = lowrank.fit(Z, k=1, lam=1.0, iters=150)
    P_ = lowrank.predict(U, V, b)[:, -1] * sd[-1] + mu[-1]
    idx = {m: i for i, m in enumerate(A.index)}
    y = s.loc[new].values
    p = np.array([P_[idx[m]] for m in new])
    if len(new) < 5:
        return None
    return dict(target=target, n_new=len(new), mae=float(np.mean(np.abs(y - p))), bias=float(np.mean(p - y)),
                spearman=float(stats.spearmanr(p, y).statistic),
                r2=float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)))


def main():
    X = pd.read_csv(P / "cohort_frontier.csv", index_col=0)
    meta = pd.read_csv(P / "group_meta.csv", index_col=0, parse_dates=["release_date"])
    dates = meta.release_date
    sb = pd.read_csv(P / "securebio_long.csv")
    summ, pers, temps = [], [], []
    for target in BENCH:
        for max_ref in ([10.0, 25.0, 50.0] if target != "BCI" else [25.0]):
            A, s = build(X, sb, target, max_ref)
            out, per = evaluate(A, s, dates, max_ref, target)
            summ.append(out)
            if max_ref == 25.0:
                per["target"] = target
                pers.append(per)
                t = temporal(A, s, dates, target)
                if t:
                    temps.append(t)
        print(target, "done", flush=True)
    S = pd.DataFrame(summ)
    S.to_csv(T / "stage_e_summary.csv", index=False)
    pd.concat(pers).to_csv(T / "stage_e_predictions.csv", index=False)
    pd.DataFrame(temps).to_csv(T / "stage_e_temporal.csv", index=False)
    print(S.round(3).to_string())
    print(pd.DataFrame(temps).round(3).to_string())


if __name__ == "__main__":
    main()
