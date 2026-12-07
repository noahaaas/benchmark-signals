"""Load SecureBio's biology benchmark scores and match models to Epoch model families.

SecureBio lists one setting per model (e.g. "[high]"); the setting is dropped and the name matched by hand to an
Epoch model group. Models with no confident match are left out and listed in the output.

Refusals: SecureBio's accuracy is computed on the questions a model answered, so a model that refuses most
questions gets an accuracy from a small, selected subset (e.g. 91.7% on HPCT with 94% refused, 0% with 100%
refused). Rows with refusal above MAX_REFUSAL are excluded from the primary analysis; 10% and 50% are sensitivity
thresholds.

Usage: python -I src/securebio_load.py
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "securebio_2026-12-07"
P = ROOT / "data" / "processed"
MAX_REFUSAL = 25.0

# SecureBio name (setting removed) -> Epoch model group
MATCH = {
    "Claude Opus 4": "Claude Opus 4", "Claude Opus 4.1": "Claude Opus 4.1", "Claude Opus 4.5": "Claude Opus 4.5",
    "Claude Opus 4.6": "Claude Opus 4.6", "Claude Opus 4.7": "Claude Opus 4.7", "Claude Opus 4.8": "Claude Opus 4.8",
    "Claude Opus 5": "Claude Opus 5", "Claude Opus 5.5": "Claude Opus 5.5", "Claude Sonnet 4": "Claude Sonnet 4",
    "Claude Sonnet 4.5": "Claude Sonnet 4.5", "Claude Sonnet 4.6": "Claude Sonnet 4.6", "Claude Sonnet 5.5": "Claude Sonnet 5.5",
    "Claude Haiku 4.5": "Claude Haiku 4.5", "Claude Sonnet 3.7": "Claude 3.7 Sonnet",
    "Gemini 2.5 Flash (Apr '25 Preview)": "Gemini 2.5 Flash (Apr 2025)", "Gemini 2.5 Flash": "Gemini 2.5 Flash (Jun 2025)",
    "Gemini 2.5 Pro (May '25 Preview)": "Gemini 2.5 Pro (May 2025)", "Gemini 2.5 Pro": "Gemini 2.5 Pro (Jun 2025)",
    "Gemini 3 Pro (Nov '25 Preview)": "Gemini 3 Pro", "Gemini 3 Flash (Dec '25 Preview)": "Gemini 3 Flash",
    "Gemini 3.1 Pro (Feb 26' Preview)": "Gemini 3.1 Pro", "Gemini 3.5 Flash": "Gemini 3.5 Flash",
    "Gemini 3.6 Flash": "Gemini 3.6 Flash", "Gemini 3.7 Flash": "Gemini 3.7 Flash", "Gemini 3.8 Flash": "Gemini 3.8 Flash",
    "Gemini 4 Argon": "Gemini 4 Argon", "Gemma 4 31B": "Gemma 4 31B IT",
    "GPT-4.1": "GPT-4.1", "GPT-4.1 mini": "GPT-4.1 mini", "GPT-4.1 nano": "GPT-4.1 nano", "GPT-4.5 (Feb '25 Preview)": "GPT-4.5",
    "GPT-5": "GPT-5", "GPT-5 mini": "GPT-5 mini", "GPT-5 nano": "GPT-5 nano", "GPT-5 pro": "GPT-5 Pro", "GPT-5.1": "GPT-5.1",
    "GPT-5.2": "GPT-5.2", "GPT-5.4": "GPT-5.4", "GPT-5.5": "GPT-5.5", "GPT-5.6 Sol": "GPT-5.6 Sol",
    "GPT-5.6 Terra": "GPT-5.6 Terra", "GPT-6 Astra": "GPT-6 Astra", "GPT-6 Sol": "GPT-6 Sol",
    "o3": "o3", "o3-mini": "o3-mini", "o4-mini": "o4-mini", "GPT-oss 120B": "gpt-oss-120b", "GPT-oss 20B": "gpt-oss-20b",
    "Grok 3": "Grok 3", "Grok 3 Mini": "Grok-3 mini", "Grok 4": "Grok 4", "Grok 4 Fast Reasoning": "Grok 4 Fast",
    "Grok 4.1 Fast Reasoning": "Grok 4.1 Fast", "Grok 4.6": "Grok 4.6", "Grok 4.7": "Grok 4.7",
    "DeepSeek R1 (0528)": "DeepSeek-R1 (May 2025)", "DeepSeek-V3.1": "DeepSeek-V3.1", "DeepSeek-V3.2": "DeepSeek-V3.2",
    "DeepSeek-V4 pro": "DeepSeek-V4-Pro", "DeepSeek-V4 Pro (0813)": "DeepSeek V4 Pro 0813",
    "DeepSeek-V4.1 Flash (1017)": "DeepSeek V4.1 Flash 1017",
    "Kimi K2 (Jul '25)": "Kimi K2 (Jul 2025)", "Kimi K2 (Sep '25)": "Kimi K2 (Sep 2025)", "Kimi K2 Thinking": "Kimi K2 Thinking",
    "Kimi K2.5": "Kimi K2.5", "Kimi K2.6": "Kimi K2.6", "Kimi K3": "Kimi K3", "Kimi K3.1 Pro": "Kimi K3.1 Pro",
    "Qwen3 235B-A22B": "Qwen3-235B-A22B", "Qwen3 235B-A22B Thinking": "Qwen3-235B-A22B-Thinking (Jul 2025)",
    "Qwen3.5 397B-A17b": "Qwen3.5 397B-A17B", "Qwen3.6 27B": "Qwen3.6 27B", "Qwen3.6-Plus": "Qwen 3.6 Plus",
    "Qwen3.7-Max": "Qwen3.7-Max", "Qwen3.8 27B": "Qwen 3.8 27B",
    "GLM 5": "GLM-5", "GLM 5.2": "GLM-5.2", "GLM 5.3": "GLM-5.3",
    "Mistral Medium 3.5": "Mistral Medium 3.5", "Mistral Large 3": "Mistral Large 3", "Mistral Large 4": "Mistral Large 4",
    "Mistral Small 3": "Mistral Small 3", "Mistral Small 3.1": "Mistral Small 3.1", "Mistral Medium 3.1": "Mistral Medium 3.1",
    "Magistral Small": "Magistral Small 1.0", "Llama 4 Maverick": "Llama 4 Maverick",
    "Nemotron 3 Super 120B A12B": "Nemotron 3 Super", "Nemotron 3 Ultra 550B A55B": "Nemotron 3 Ultra",
    "Inkling": "Inkling", "Inkling Small": "Inkling-Small", "Beam 1.0": "Beam 1.0",
}
# Listed by SecureBio in two settings that map to one Epoch family; the non-reasoning one is dropped.
DROP = {"Grok 4.1 Fast"}


def base(name):
    return re.sub(r"\s*\[[^\]]*\]\s*$", "", name).strip()


def main():
    b = pd.read_csv(RAW / "benchmarks.txt", sep="|")
    c = pd.read_csv(RAW / "bci.txt", sep="|")
    c = c.assign(benchmark="BCI", accuracy_pct=c.bci, ci_lo_pct=c.bci_lo, ci_hi_pct=c.bci_hi, refusal_pct=0.0)
    allb = pd.concat([b, c[b.columns.intersection(c.columns).tolist() + []]], ignore_index=True)
    allb["base"] = allb.model.map(base)
    allb = allb[~allb.base.isin(DROP)]
    allb["epoch_group"] = allb.base.map(MATCH)
    epoch = pd.read_csv(P / "cohort_frontier.csv", index_col=0)
    allb["in_cohort"] = allb.epoch_group.isin(epoch.index)
    allb.to_csv(P / "securebio_long.csv", index=False)
    unmatched = sorted(allb.loc[allb.epoch_group.isna(), "base"].unique())
    bad = sorted(set(MATCH.values()) - set(epoch.index))
    print("matched groups in Epoch cohort:", allb.loc[allb.in_cohort, "epoch_group"].nunique())
    print("mapping targets missing from cohort:", bad)
    print("unmatched SecureBio models:", len(unmatched))
    m = allb[allb.in_cohort]
    print(m.groupby("benchmark").agg(models=("epoch_group", "nunique"),
                                     refusal_gt25=("refusal_pct", lambda s: int((s > MAX_REFUSAL).sum()))).to_string())
    (P / "securebio_unmatched.txt").write_text("\n".join(unmatched))


if __name__ == "__main__":
    main()
