"""Define the analysis cohorts and write the benchmark inclusion table.

Primary ("frontier") cohort, set after inspecting the audit:
  * model groups released on or after 2025-01-01 (the period most benchmarks cover);
  * benchmarks scored on at least 30 of those model groups;
  * benchmarks Epoch marks as superseded by a newer version are excluded (the newer version stays),
    so that two versions of the same test don't count as two signals.
Sensitivity cohorts: thresholds of 20 and 50 model groups, and a start date of 2024-07-01.
Classic cohort (reported separately): pre-2024 benchmarks on models released before 2024-07-01.

Usage: python -I src/cohort.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from bench_info import category, short

ROOT = Path(__file__).resolve().parents[1]
P, T = ROOT / "data" / "processed", ROOT / "outputs" / "tables"

B = pd.read_csv(P / "matrix_group.csv", index_col=0)
meta = pd.read_csv(P / "group_meta.csv", index_col=0, parse_dates=["release_date"])
bm = pd.read_csv(ROOT / "data" / "raw" / "epoch_2026-12-05" / "benchmark_metadata.csv").set_index("benchmark")
superseded = set(bm.index[bm.superseded_by.notna()])


def cohort(start="2025-01-01", min_models=30, end=None, drop_superseded=True, min_benchmarks_per_model=3):
    keep = meta.release_date >= start
    if end:
        keep &= meta.release_date < end
    X = B.loc[B.index.intersection(meta.index[keep])]
    n = X.notna().sum()
    cols = [c for c in n.index[n >= min_models] if not (drop_superseded and c in superseded)]
    X = X[cols]
    X = X[X.notna().sum(axis=1) >= min_benchmarks_per_model]
    return X


COHORTS = {
    "frontier": dict(),
    "frontier_min20": dict(min_models=20),
    "frontier_min50": dict(min_models=50),
    "frontier_from2024H2": dict(start="2024-07-01"),
    "classic": dict(start="2019-01-01", end="2024-07-01", min_models=25),
}

if __name__ == "__main__":
    summary = {}
    for name, kw in COHORTS.items():
        X = cohort(**kw)
        if name == "classic":  # keep only the pre-2024 benchmark family
            X = X[[c for c in X.columns if c in ["MMLU", "Winogrande", "ARC AI2", "HellaSwag", "PIQA", "OpenBookQA",
                                                 "TriviaQA", "GSM8K", "BBH", "LAMBADA", "MATH level 5"]]]
            X = X[X.notna().sum(axis=1) >= 3]
        X.to_csv(P / f"cohort_{name}.csv")
        O = X.notna(); J = O.T.astype(int) @ O.astype(int)
        iu = np.triu_indices(len(J), 1)
        summary[name] = dict(benchmarks=X.shape[1], models=X.shape[0], observed_pct=round(100 * O.values.mean(), 1),
                             median_pair_n=int(np.median(J.values[iu])), pairs_lt10=int((J.values[iu] < 10).sum()),
                             n_pairs=len(iu[0]))
        print(name, summary[name])
    (T / "cohort_summary.json").write_text(json.dumps(summary, indent=2))

    # Inclusion table for the primary cohort: every benchmark in the data, with the reason.
    Xf = cohort()
    keep = meta.release_date >= "2025-01-01"
    nf = B.loc[B.index.intersection(meta.index[keep])].notna().sum()
    audit = pd.read_csv(T / "audit_benchmarks.csv", index_col=0)
    rows = []
    for b in B.columns:
        if b in Xf.columns:
            reason = "Included"
        elif b in superseded:
            reason = f"Excluded: superseded by {bm.loc[b, 'superseded_by']}"
        elif nf.get(b, 0) < 30:
            reason = f"Excluded: {int(nf.get(b, 0))} model groups since 2025 (< 30)"
        else:
            reason = "Excluded"
        rows.append(dict(benchmark=b, label=short(b), category=category(b),
                         models_since_2025=int(nf.get(b, 0)), models_all_time=int(B[b].notna().sum()),
                         score_range=f"{audit.loc[b, 'score_min']:.2f}-{audit.loc[b, 'score_max']:.2f}",
                         random_baseline=bm.loc[b, "random_baseline"] if b in bm.index else np.nan,
                         decision=reason))
    tab = pd.DataFrame(rows).sort_values(["decision", "models_since_2025"], ascending=[False, False])
    tab.to_csv(T / "benchmark_inclusion.csv", index=False)
    print(tab.decision.str.split(":").str[0].value_counts())
