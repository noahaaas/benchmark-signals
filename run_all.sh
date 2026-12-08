#!/usr/bin/env bash
# Rebuild every table and figure from the raw Epoch AI download. About 40 minutes on 2 CPU cores.
set -euo pipefail
cd "$(dirname "$0")"
PY="python3 -I -W ignore"
$PY src/load.py              # raw files -> tidy long table
$PY src/audit.py             # coverage, missingness, model-group matrix
$PY src/cohort.py            # analysis cohorts + benchmark inclusion table
for c in frontier frontier_min50 frontier_min20 frontier_from2024H2 classic; do
  $PY src/stage_a.py "$c"    # pairwise correlations, raw / date-adjusted / g-adjusted
done
$PY src/category_test.py    # same- vs cross-category agreement, permutation test
$PY src/stage_a_cluster.py   # residual families + bootstrap stability
$PY src/stage_b.py           # factor analysis, PCA, low-rank dimension count
$PY src/stage_c.py           # distinctiveness and incremental predictive value
$PY src/securebio_load.py    # SecureBio biology scores -> Epoch model families
$PY src/stage_e.py           # out-of-sample test on SecureBio benchmarks
$PY src/stage_d.py           # proxy prediction under four missingness scenarios
$PY src/stage_d_summary.py   # accuracy, calibration, ranking tables
$PY src/ranking_by_predicted_gap.py  # ranking accuracy by estimated gap (figure 4)
$PY src/stage_e_overlap_check.py    # SecureBio test without GPQA Diamond and HLE
$PY src/stage_e_domain_check.py     # SecureBio test: domain benchmark (GPQA) vs general capability
$PY src/figures.py all       # figures 1, 1b, 2-5 (PNG + SVG)
