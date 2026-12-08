# Thirty Benchmarks, How Many Signals?

**Full write-up:** [docs/research_note.md](docs/research_note.md) ("Thirty Benchmarks, How Many Signals?").

An independent analysis of redundancy, unique information and proxy coverage in AI benchmark scores,
using the Epoch AI Benchmarking Hub (download of 5 December 2026).

**Questions**

1. How much do 30 frontier benchmarks overlap, and what does each one add?
2. Can models be compared on benchmarks they were not all scored on?

**Headline results** (30 benchmarks × 207 model families released 2025-26)

- Median rank correlation between benchmarks: **0.80**; 0.68 after controlling for release date;
  **0.14** after controlling for a general-capability score built from the other benchmarks.
- One dimension explains 74-83% of the variation (factor analysis, PCA, low-rank cross-validation).
  Only a few pairs share extra signal that survives resampling (ARC-AGI / ARC-AGI-2, the FrontierMath tiers,
  MATH L5 / OTIS Mock AIME).
- Creative Writing and GeoBench are barely predictable from the rest (held-out R² ≈ 0.1), yet removing them barely
  changes predictions of other benchmarks. The most useful benchmarks for prediction are the widely run "bridges"
  (OTIS Mock AIME, GPQA Diamond).
- With 3 observed benchmarks, hidden scores are predicted within 8.7 points on average (vs 17 for the benchmark
  average). Two models scored on different benchmarks are ranked correctly 95% of the time when they differ by
  >15 points, 66% when within 5. For the newest models errors rise to 11 points and 80% intervals cover only 66%.

- **Out-of-sample check on SecureBio's private biology benchmarks** (91 matched model families): general capability
  from the Epoch benchmarks predicts the Virology Capabilities Test with held-out R² 0.83 (average miss 3.1 points);
  molecular biology and human-pathogen tests are less predictable (0.64-0.69), and some open-weight models score well
  above their prediction.

The full write-up is [docs/research_note.md](docs/research_note.md); `outputs/figures/` holds the figures (PNG and SVG).

## Reproduce

```bash
pip install -r requirements.txt   # Python 3.13
./run_all.sh                      # ~40 minutes on 2 CPU cores; all seeds fixed
```

## Layout

| Path | Contents |
| --- | --- |
| `data/raw/epoch_2026-12-05/` | The Epoch download, unchanged (CC BY 4.0, see its README) |
| `data/processed/` | Tidy scores, model-family matrix, cohort matrices |
| `src/load.py` | Raw files → tidy table (score columns, scaling, deduplication, model families) |
| `src/audit.py` | Coverage, missingness heatmap, complete-case blocks |
| `src/cohort.py` | Cohort rules and the benchmark inclusion table |
| `src/stage_a.py`, `stage_a_cluster.py` | Pairwise correlations (raw, date- and g-adjusted), families, bootstrap stability |
| `src/stage_b.py` | Factor analysis, parallel analysis, PCA, low-rank dimension count |
| `src/stage_c.py` | Distinctiveness and incremental predictive value |
| `src/stage_d.py`, `stage_d_summary.py` | Proxy prediction under four missingness scenarios; accuracy, calibration, ranking |
| `src/securebio_load.py`, `stage_e.py` | SecureBio dashboard scores matched to Epoch families; out-of-sample prediction |
| `data/raw/securebio_2026-12-07/` | SecureBio biology benchmark scores as read from the public dashboard (see its README) |
| `src/lowrank.py` | Low-rank model fitted on observed cells only |
| `src/figures.py` | Figures 1-4 |
| `outputs/tables/` | Every reported statistic, machine-readable |

## Method notes

- Settings variants of one model (e.g. reasoning-effort levels) are merged into one model family, keeping the best
  score, so no model sits on both sides of a train/test split.
- Missing scores are never imputed for correlations; every pair reports its sample size, and pairs with < 10 shared
  models are treated as missing. Predicted scores are always labelled as predicted.
- The general-capability control for a pair is fitted without the two benchmarks being compared.
- Proxy tests hide scores from fitting, standardization and calibration alike; uncertainty ranges are calibrated on
  training models given the same treatment as test models.

## Authorship

Designed and interpreted by Noa Haas. Code and first drafts were written with an AI assistant (Claude) under her direction.

## Data credit

Epoch AI, ‘Capabilities & benchmarking’. Published online at epoch.ai. Retrieved from https://epoch.ai/benchmarks
(5 December 2026). Licensed CC BY 4.0.

SecureBio, AI Benchmarks dashboard, https://securebio.org/benchmarks/ (retrieved 7 December 2026).
