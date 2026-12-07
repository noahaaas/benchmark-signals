"""Same-category vs cross-category agreement, raw and adjusted, with a permutation test.

The test shuffles category labels across BENCHMARKS (not pairs), so the dependence between pairs
that share a benchmark is kept. Gap = median(same-category pairs) - median(cross-category pairs).

Usage: python -I src/category_test.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from bench_info import category

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "outputs" / "tables"
N_PERM, SEED = 5000, 20261205

p = pd.read_csv(T / "stage_a_pairs_frontier.csv").dropna(subset=["spearman"])
bs = sorted(set(p.b1) | set(p.b2))
cats = np.array([category(b) for b in bs])
idx = {b: i for i, b in enumerate(bs)}
rng = np.random.default_rng(SEED)
out = {}
for col in ["spearman", "partial_date", "partial_g"]:
    q = p.dropna(subset=[col])
    i1, i2, v = q.b1.map(idx).values, q.b2.map(idx).values, q[col].values

    def gap(c):
        s = c[i1] == c[i2]
        return float(np.median(v[s]) - np.median(v[~s]))

    s = cats[i1] == cats[i2]
    obs = gap(cats)
    null = np.array([gap(rng.permutation(cats)) for _ in range(N_PERM)])
    out[col] = dict(median_same=round(float(np.median(v[s])), 3), median_cross=round(float(np.median(v[~s])), 3),
                    n_same=int(s.sum()), n_cross=int((~s).sum()), gap=round(obs, 3),
                    permutation_p=round(float((null >= obs).mean()), 4))
(T / "category_test.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
