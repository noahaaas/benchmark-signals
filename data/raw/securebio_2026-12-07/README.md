# SecureBio benchmark scores (retrieved 2026-12-07)

Read from the public SecureBio AI Benchmarks dashboard (https://securebio.org/benchmarks/ and
https://securebio.org/benchmarks/details/), which shows SecureBio's own evaluations in interactive Plotly charts.
Values were taken from the charts' hover text in the built-in browser, unchanged, and transcribed to these files.
Transcription was checked against the live page: per-benchmark row counts and sums of accuracy and refusal
match exactly (VCT 68 / 2491.2 / 448.8; HPCT 109 / 5240.1 / 1498.1; MBCT 103 / 4761.6 / 423.2;
WCB 80 / 3404.6 / 702.5; BCI 112 models, sum 12608.918).

- `bci.txt`: Bio Capabilities Index per model (scaled so Claude 3.5 Sonnet = 100, GPT-4 = 70) with SecureBio's interval.
- `benchmarks.txt`: VCT (multimodal, v1), HPCT, MBCT and WCB accuracy (%), interval, number of runs and refusal rate (%).

The benchmark questions are not public. Credit: SecureBio, AI Benchmarks dashboard.
