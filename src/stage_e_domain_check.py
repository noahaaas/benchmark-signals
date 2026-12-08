"""Does a domain-relevant benchmark predict SecureBio's biology scores better than general capability?

For each SecureBio measure, on the models that have a GPQA Diamond score (the closest Epoch benchmark to biology
knowledge), compare leave-one-model-out predictions from:
  general        one-factor low-rank fit on all 30 Epoch benchmarks (as in Stage E)
  GPQA only      linear fit of the SecureBio score on GPQA Diamond
  GPQA + HLE     linear fit on GPQA Diamond and HLE (models with both)
  general + GPQA linear fit on the general prediction and GPQA Diamond: does the domain benchmark add anything?
Every fit leaves the predicted model out. Bootstrap 95% intervals over models for the R2 difference vs general.

Usage: python -I src/stage_e_domain_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from stage_e import BENCH, build, loo

ROOT = Path(__file__).resolve().parents[1]
P, T = ROOT / "data" / "processed", ROOT / "outputs" / "tables"
X = pd.read_csv(P / "cohort_frontier.csv", index_col=0)
sb = pd.read_csv(P / "securebio_long.csv")
rng = np.random.default_rng(20261208)


def loo_ols(F, y):
    F = np.c_[np.ones(len(y)), F]
    out = np.empty(len(y))
    for j in range(len(y)):
        m = np.arange(len(y)) != j
        beta = np.linalg.lstsq(F[m], y[m], rcond=None)[0]
        out[j] = F[j] @ beta
    return out


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


rows = []
for target in BENCH:
    A, s = build(X, sb, target, 25.0)
    idx = {m: i for i, m in enumerate(A.index)}
    nobs = (~np.isnan(A.values[:, :-1])).sum(1)
    models = [m for m in s.index if nobs[idx[m]] >= 3 and not np.isnan(A.loc[m, "GPQA diamond"])]
    rws = [idx[m] for m in models]
    gen = np.array(list(loo(A, rws).values()))
    y = A.values[rws, -1]
    gpqa = A.loc[models, "GPQA diamond"].values
    preds = {"general": gen, "GPQA only": loo_ols(gpqa[:, None], y), "general + GPQA": loo_ols(np.c_[gen, gpqa], y)}
    hle = A.loc[models, "HLE"].values
    both = ~np.isnan(hle)
    for name, p in preds.items():
        d = [r2(y[k], p[k]) - r2(y[k], gen[k]) for k in (rng.integers(0, len(y), len(y)) for _ in range(2000))]
        rows.append(dict(target=target, predictors=name, n=len(y), r2=r2(y, p), mae=np.mean(np.abs(y - p)),
                         diff_vs_general=r2(y, p) - r2(y, gen), diff_lo=np.percentile(d, 2.5), diff_hi=np.percentile(d, 97.5)))
    if both.sum() >= 15:
        yb, gb = y[both], gen[both]
        p = loo_ols(np.c_[gpqa[both], hle[both]], yb)
        d = [r2(yb[k], p[k]) - r2(yb[k], gb[k]) for k in (rng.integers(0, len(yb), len(yb)) for _ in range(2000))]
        rows.append(dict(target=target, predictors="GPQA + HLE (vs general on same models)", n=int(both.sum()), r2=r2(yb, p),
                         mae=np.mean(np.abs(yb - p)), diff_vs_general=r2(yb, p) - r2(yb, gb),
                         diff_lo=np.percentile(d, 2.5), diff_hi=np.percentile(d, 97.5)))
O = pd.DataFrame(rows)
O.to_csv(T / "stage_e_domain_check.csv", index=False)
print(O.round(3).to_string(index=False))
