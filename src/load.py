"""Load the Epoch AI Benchmarking Hub download into a tidy long table.

Source: https://epoch.ai/benchmarks -> "Download data" (benchmark_data.zip), retrieved 2026-12-05.
Raw files are never modified. Every transformation is listed in this file.

Usage: python -I src/load.py [raw_data_dir]
Writes data/processed/scores_long_all_rows.csv (every raw row) and
data/processed/scores_long.csv (one row per model version x benchmark).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT / "data" / "raw" / "epoch_2026-12-05"

# Benchmarks with a data file but no score column in benchmark_metadata.csv.
# file -> (benchmark name, score column, multiplier to get a 0-1 score)
EXTRAS = {
    "swe_bench_verified.csv": ("SWE-Bench verified", "Best score (across scorers)", 1.0),
    "hle_external.csv": ("HLE", "Accuracy", None),
    "scicode_external.csv": ("SciCode", "Score", None),
    "critpt_external.csv": ("CritPt", "Accuracy", None),
    "enigma_eval_external.csv": ("EnigmaEval", "Accuracy", None),
    "deepswe_external.csv": ("DeepSWE", "Pass@1", None),
    "cursorbench_external.csv": ("CursorBench", "Score", None),
    "live_bench_external.csv": ("LiveBench", "Global average", None),
    "lech_mazur_writing_external.csv": ("Lech Mazur Writing", "Mean score", 0.1),
    "video_mme_external.csv": ("VideoMME", "Overall (no subtitles)", None),
    "science_qa_external.csv": ("ScienceQA", "Score", None),
}
# Files deliberately not loaded, with reasons (reported in the audit).
SKIPPED = {
    "bool_q_external.csv": "Duplicate of a SuperGLUE task (Epoch also excludes it).",
    "common_sense_qa_2_external.csv": "10 rows, almost all pre-2022 models.",
    "webdev_arena_external.csv": "Arena Elo depends on the opponent pool, not a fixed task.",
    "vending_bench_2_external.csv": "Dollar outcome, unbounded and heavy-tailed.",
    "ale_bench_external.csv": "Unbounded contest-performance score.",
    "forecastbench_external.csv": "Score direction and scale differ from accuracy-style metrics.",
    "btf3_external.csv": "Brier/RPS scores (lower is better), 15 rows.",
    "frontiermath_erdos.csv": "19 rows, released Sep 2026.",
    "spireclimb_sts1_a20_heart.csv": "Sub-variant of SpireClimb (the combined score is loaded).",
    "spireclimb_sts2_a10.csv": "Sub-variant of SpireClimb (the combined score is loaded).",
    "mindcube_external.csv": "5 rows.", "spatialviz_bench_external.csv": "8 rows.",
    "algotune_external.csv": "18 rows, unbounded speed-up score.",
    "gbaeval_external.csv": "28 rows; kept out for scope.", "gdp_pdf_external.csv": "24 rows; kept out for scope.",
    "blueprint_bench_2_external.csv": "Score scale unclear (raw and normalized versions).",
}


def to_num(s):
    return pd.to_numeric(s.astype(str).str.strip().str.rstrip("%").replace({"": np.nan, "nan": np.nan}), errors="coerce")


def read_one(f: Path, name: str, col: str, mult):
    d = pd.read_csv(f, encoding="utf-8-sig", low_memory=False)
    v = to_num(d[col])
    if mult is None:  # percent vs fraction decided from the data, recorded in the audit
        mult = 0.01 if v.max() > 1.5 else 1.0
    return pd.DataFrame({"benchmark": name, "model": d["Model version"].astype(str).str.strip(),
                         "score": v * mult, "file_release_date": d.get("Release date"),
                         "file_org": d.get("Organization"), "raw_file": f.name, "multiplier": mult})


def main(raw_dir=DEFAULT_RAW):
    raw = Path(raw_dir)
    bm = pd.read_csv(raw / "benchmark_metadata.csv")
    parts = []
    for _, r in bm.dropna(subset=["source_file", "score_column"]).iterrows():
        parts.append(read_one(raw / r.source_file, r.benchmark, r.score_column, float(r.scale)))
    for f, (name, col, mult) in EXTRAS.items():
        if (raw / f).exists():
            parts.append(read_one(raw / f, name, col, mult))
    df = pd.concat(parts, ignore_index=True)
    df = df[df.model.ne("nan") & df.score.notna()]
    out = ROOT / "data" / "processed"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "scores_long_all_rows.csv", index=False)

    # Several rows can exist for one model version x benchmark (scaffolds, harnesses, sources).
    # Following Epoch's own pipeline, the maximum is kept; row count and spread are recorded.
    tidy = (df.groupby(["model", "benchmark"])
              .agg(score=("score", "max"), n_rows=("score", "size"), score_min=("score", "min"),
                   file_release_date=("file_release_date", "first"), file_org=("file_org", "first"))
              .reset_index())
    # One version (deepseek-r1-0528-qwen3-8b) appears twice with dates a day apart; keep the first.
    mm = pd.read_csv(raw / "model_metadata.csv").dropna(subset=["model_version"]).drop_duplicates("model_version")
    mm = mm.rename(columns={"model_version": "model", "date": "release_date", "organization": "developer"})
    tidy = tidy.merge(mm[["model", "model_group", "release_date", "developer", "accessibility", "training_compute_flop"]],
                      on="model", how="left")
    # Fall back to the dates/orgs in the benchmark file where model_metadata has none (flagged).
    tidy["release_date_from_file"] = tidy.release_date.isna() & tidy.file_release_date.notna()
    tidy["release_date"] = pd.to_datetime(tidy.release_date.fillna(tidy.file_release_date), errors="coerce")
    tidy["developer"] = tidy.developer.fillna(tidy.file_org).astype(str).str.split(",").str[0].str.strip().replace("nan", np.nan)
    # Unmatched versions: match to an existing group by normalized name (e.g. "DeepSeek-V3" ~ "DeepSeek V3"),
    # otherwise the version is its own group. Both cases are flagged.
    norm = lambda s: s.astype(str).str.lower().str.replace(r"[^a-z0-9.]", "", regex=True)
    groups = mm.model_group.dropna().drop_duplicates()
    gmap = dict(zip(norm(groups), groups))
    tidy["group_matched_by_name"] = tidy.model_group.isna() & norm(tidy.model).map(gmap).notna()
    tidy["model_group"] = tidy.model_group.fillna(norm(tidy.model).map(gmap)).fillna(tidy.model)
    bmeta = bm.set_index("benchmark")[["in_eci", "random_baseline", "score_ceiling", "release_date", "superseded_by"]]
    bmeta = bmeta.rename(columns={"release_date": "benchmark_release_date"})
    tidy = tidy.merge(bmeta, left_on="benchmark", right_index=True, how="left")
    tidy.drop(columns=["file_release_date", "file_org"]).to_csv(out / "scores_long.csv", index=False)
    print(f"raw rows={len(df)} tidy={len(tidy)} versions={tidy.model.nunique()} "
          f"groups={tidy.model_group.nunique()} benchmarks={tidy.benchmark.nunique()}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RAW)
