"""Publication figures. Each function reads saved outputs only, so figures can be rebuilt without rerunning analyses.

Usage: python -I src/figures.py [fig1|fig2|fig3|fig4|all]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).parent))
from bench_info import category, short

ROOT = Path(__file__).resolve().parents[1]
T, F = ROOT / "outputs" / "tables", ROOT / "outputs" / "figures"
F.mkdir(parents=True, exist_ok=True)

# Palette (reference instance from the dataviz method): diverging blue <-> red, gray midpoint.
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#dddddd", "#ffffff"
BLUE, BLUE_D, RED, RED_D, MID = "#257de0", "#0e3d7e", "#ec4647", "#9b1c1d", "#efefef"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3 (all-pairs safe)
DIV = LinearSegmentedColormap.from_list("div", [RED_D, RED, MID, BLUE, BLUE_D])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(F / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig1():
    order = pd.read_csv(T / "stage_a_cluster_order.csv").benchmark.tolist()
    raw = pd.read_csv(T / "stage_a_matrix_spearman_frontier.csv", index_col=0).loc[order, order]
    pg = pd.read_csv(T / "stage_a_matrix_partial_g_frontier.csv", index_col=0).loc[order, order]
    n = pd.read_csv(T / "stage_a_matrix_n_frontier.csv", index_col=0).loc[order, order]
    summ = json.loads((T / "stage_a_summary_frontier.json").read_text())
    labels = [short(b) for b in order]
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.6), gridspec_kw=dict(wspace=0.04))
    panels = [(raw, f"A. Raw rank correlations (median {summ['median_spearman']:.2f})",
               "Almost every pair moves together"),
              (pg, f"B. After removing general capability (median {summ['median_partial_g']:.2f})",
               "What is left: a few small families")]
    for ax, (M, title, sub) in zip(axes, panels):
        V = M.values.astype(float).copy()
        np.fill_diagonal(V, np.nan)
        im = ax.imshow(V, cmap=DIV, vmin=-1, vmax=1, interpolation="nearest")
        miss = np.isnan(V) & ~np.eye(len(V), dtype=bool)
        yy, xx = np.where(miss)
        ax.scatter(xx, yy, marker="x", s=10, c="#b0b0b0", linewidths=0.6)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels if ax is axes[0] else [], fontsize=7)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{title}\n", loc="left", fontsize=10.5, fontweight="bold")
        ax.text(0, -1.2, sub, fontsize=9, color=INK2)
    cax = fig.add_axes([0.915, 0.30, 0.008, 0.4])
    cb = fig.colorbar(im, cax=cax); cb.outline.set_visible(False)
    cb.set_label("Spearman correlation across models", color=INK2, fontsize=8); cb.ax.tick_params(labelsize=7, length=0)
    fig.suptitle("Thirty benchmarks, how many independent signals?", x=0.125, y=1.0, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.125, -0.06,
             f"{summ['models']} model families released 2025-26, Epoch AI Benchmarking Hub (Dec 2026). Each cell is one benchmark pair, "
             f"computed on the models that have both scores (median n = {summ['median_pair_n']:.0f}). "
             "× = fewer than 10 shared models.\nPanel B controls for a general-capability score estimated from the other 28 benchmarks. "
             "Order: hierarchical clustering of panel B.",
             fontsize=7.5, color=INK2)
    save(fig, "fig1_overlap")


def fig2():
    c = pd.read_csv(T / "stage_c_lowrank_k1.csv")
    c["uniq"] = 1 - c.heldout_r2_own
    c["u_lo"], c["u_hi"] = 1 - c.heldout_r2_own_hi, 1 - c.heldout_r2_own_lo
    c = c.sort_values("uniq")
    y = np.arange(len(c))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 8.6), sharey=True, gridspec_kw=dict(wspace=0.08, width_ratios=[1.2, 1]))
    a1.barh(y, c.uniq.clip(lower=0), height=0.6, color=S1)
    a1.errorbar(c.uniq, y, xerr=[c.uniq - c.u_lo, c.u_hi - c.uniq], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=0)
    a1.set_yticks(y); a1.set_yticklabels([f"{l}  (n={n})" for l, n in zip(c.label, c.n_models)], fontsize=8)
    a1.set_xlim(0, 1.25); a1.set_xticks([0, 0.25, 0.5, 0.75, 1])
    a1.set_xlabel("Share of the benchmark's variation NOT predicted\nby the shared dimension (1 − held-out R²)")
    a1.set_title("A. How distinctive is each benchmark?", loc="left", fontsize=10.5, fontweight="bold")
    s = 100  # show incremental value in hundredths of a standard deviation
    a2.barh(y, c.delta_rmse_others * s, height=0.6, color=S2)
    a2.errorbar(c.delta_rmse_others * s, y, xerr=[(c.delta_rmse_others - c.delta_rmse_lo) * s, (c.delta_rmse_hi - c.delta_rmse_others) * s],
                fmt="none", ecolor=INK2, elinewidth=0.8, capsize=0)
    a2.axvline(0, color=INK2, lw=0.8)
    a2.set_xlabel("Increase in prediction error for the OTHER 29 benchmarks\nwhen this one is removed (hundredths of an SD)")
    a2.set_title("B. How much does it help predict the rest?", loc="left", fontsize=10.5, fontweight="bold")
    for ax in (a1, a2):
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
    fig.suptitle("Beyond general capability: which benchmarks contribute something different?", x=0.02, y=0.955, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.02, -0.035,
             "One-dimensional low-rank model fitted to observed scores only; held-out cells from 10-fold cross-validation × 3 repeats. "
             "Bars: point estimates; lines: 95% bootstrap intervals over models.\n"
             "A and B are different quantities and are not combined. High distinctiveness can mean a separate skill, noisy scoring, "
             "or few models (n = model families scored).", fontsize=7.5, color=INK2)
    save(fig, "fig2_unique_information")


def fig1b():
    """Same-category vs cross-category pairs, raw and after each adjustment."""
    p = pd.read_csv(T / "stage_a_pairs_frontier.csv").dropna(subset=["spearman"])
    steps = [("spearman", "Raw"), ("partial_date", "Model release date\nremoved"), ("partial_g", "General capability\nremoved")]
    groups = [(True, "Same category", S2), (False, "Different category", S1)]
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(figsize=(9, 5.4))
    meds = {}
    for xi, (col, _) in enumerate(steps):
        for k, (same, lab, colr) in enumerate(groups):
            v = p.loc[p.same_category == same, col].dropna().values
            x = xi + (-0.17 if same else 0.17)
            ax.scatter(x + rng.uniform(-0.09, 0.09, len(v)), v, s=9 if not same else 14, color=colr,
                       alpha=0.35 if not same else 0.6, linewidths=0)
            m = np.median(v); meds[(col, same)] = m
            ax.plot([x - 0.13, x + 0.13], [m, m], color=INK, lw=2.2, solid_capstyle="round")
            ax.text(x + (0.15 if not same else -0.15), m, f"{m:.2f}", va="center", ha="left" if not same else "right",
                    fontsize=9, fontweight="bold", color=INK)
    for same, lab, colr in groups:
        ax.plot([-0.17 if same else 0.17, 2 + (-0.17 if same else 0.17)], [meds[("spearman", same)], meds[("partial_g", same)]],
                color=colr, lw=0.8, ls=":", alpha=0)  # spacing only
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(3)); ax.set_xticklabels([s[1] for s in steps], fontsize=9.5)
    ax.set_ylim(-0.8, 1.05); ax.set_ylabel("Rank correlation between two benchmarks")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=0)
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, ms=6, label=f"{l} pairs (n = {int((p.same_category == s).sum())})")
               for s, l, c in groups]
    handles.append(plt.Line2D([], [], color=INK, lw=2.2, label="Median"))
    ax.legend(handles=handles, loc="lower left", fontsize=8, frameon=False)
    gap_raw = meds[("spearman", True)] - meds[("spearman", False)]
    gap_g = meds[("partial_g", True)] - meds[("partial_g", False)]
    fig.suptitle("Category only shows once general capability is removed", x=0.02, y=1.02, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.02, 0.955, f"Raw, same-category pairs agree only slightly more than other pairs (gap {gap_raw:.2f}). After removing overall model strength,\n"
             f"almost all agreement is gone, but what remains sits mostly within categories (gap {gap_g:.2f}).", fontsize=9, color=INK2, va="top")
    fig.text(0.02, -0.06, "Each dot is one benchmark pair (371 pairs with 10+ shared models; 30 benchmarks, 207 model families released 2025-26). "
             "Categories assigned by hand from\nbenchmark documentation: math, coding, science, knowledge, reasoning, agentic and others. "
             "Pairs share benchmarks, so they are not independent observations.", fontsize=7.5, color=INK2)
    fig.subplots_adjust(top=0.84)
    save(fig, "fig1b_category")


def fig5():
    """Out-of-sample test on SecureBio's biology benchmarks."""
    S = pd.read_csv(T / "stage_e_summary.csv")
    S = S[S.max_refusal == 25.0].set_index("target")
    p = pd.read_csv(T / "stage_e_predictions.csv")
    c = pd.read_csv(T / "stage_c_lowrank_k1.csv")
    epoch_median = c.heldout_r2_own.median()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.3))
    v = p[p.target == "VCT"].copy()
    v["res"] = v.actual - v.predicted
    a1.plot([0, 70], [0, 70], color=INK2, lw=0.8, ls="--")
    a1.vlines(v.predicted, v.lo, v.hi, color="#bcd3ef", lw=1.2, zorder=1)
    a1.scatter(v.predicted, v.actual, s=26, color=S1, edgecolors=SURFACE, linewidths=0.8, zorder=2)
    lab = pd.concat([v.nsmallest(2, "res"), v.nlargest(2, "res")])
    for _, r in lab.iterrows():
        a1.annotate(r.model, (r.predicted, r.actual), xytext=(6, -3 if r.res < 0 else 3), textcoords="offset points",
                    fontsize=7.5, color=INK, va="center")
    a1.set_xlim(5, 65); a1.set_ylim(5, 65)
    a1.set_xlabel("VCT score predicted from Epoch benchmarks only (%)"); a1.set_ylabel("VCT score measured by SecureBio (%)")
    s = S.loc["VCT"]
    a1.set_title(f"A. Virology (VCT): predicted vs measured, {int(s.n)} models", loc="left", fontsize=10.5, fontweight="bold")
    a1.text(6.5, 61, f"Held-out R² {s.r2_lowrank:.2f}  ·  average miss {s.mae_lowrank:.1f} points\n"
            f"{(v.res.abs() > 5).mean()*100:.0f}% of models missed by more than 5 points", fontsize=8.5, color=INK2, va="top")
    names = {"BCI": "Bio Capabilities Index", "VCT": "Virology (VCT)", "WCB": "World-Class Biology",
             "HPCT": "Human Pathogens (HPCT)", "MBCT": "Molecular Biology (MBCT)"}
    order = S.sort_values("r2_lowrank").index
    y = np.arange(len(order))
    a2.barh(y + 0.18, S.loc[order, "r2_lowrank"], height=0.34, color=S1, label="Predicted from the 30 Epoch benchmarks")
    a2.errorbar(S.loc[order, "r2_lowrank"], y + 0.18, xerr=[S.loc[order, "r2_lowrank"] - S.loc[order, "r2_lowrank_lo"],
                S.loc[order, "r2_lowrank_hi"] - S.loc[order, "r2_lowrank"]], fmt="none", ecolor=INK2, elinewidth=0.8)
    a2.barh(y - 0.18, S.loc[order, "r2_date"], height=0.34, color="#c9c9c9", label="Predicted from model release date only")
    a2.axvline(epoch_median, color=INK, lw=1, ls=":")
    a2.text(epoch_median - 0.01, -0.62, f"typical Epoch\nbenchmark ({epoch_median:.2f})", fontsize=7.5, color=INK, ha="right", va="bottom")
    a2.set_yticks(y); a2.set_yticklabels([f"{names[t]}  (n={int(S.loc[t, 'n'])})" for t in order], fontsize=8.5)
    a2.set_xlim(0, 1); a2.set_ylim(-0.7, len(order) - 0.4); a2.set_xlabel("Held-out R² (share of variation predicted)")
    a2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.12), ncol=2, fontsize=7.5, frameon=False)
    a2.set_title("B. How predictable is each SecureBio measure?", loc="left", fontsize=10.5, fontweight="bold")
    for ax in (a1, a2):
        ax.tick_params(length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    a1.grid(color=GRID, lw=0.6); a1.set_axisbelow(True)
    a2.grid(axis="x", color=GRID, lw=0.6); a2.set_axisbelow(True)
    for sp in ("left",):
        a2.spines[sp].set_visible(False)
    fig.suptitle("Out-of-sample test: can general capability predict SecureBio's biology benchmarks?", x=0.07, y=1.0,
                 ha="left", fontsize=13, fontweight="bold")
    fig.text(0.07, -0.07, "Leave-one-model-out: each model's SecureBio score is hidden and predicted from its Epoch scores and other models' data. "
             "Vertical lines in A: 80% ranges. Bars in B: 95% bootstrap intervals.\nScores with more than 25% of questions refused are excluded. "
             "SecureBio data: securebio.org/benchmarks (retrieved 7 Dec 2026); Epoch AI Benchmarking Hub (5 Dec 2026).",
             fontsize=7.5, color=INK2)
    save(fig, "fig5_securebio_out_of_sample")


def fig5a():
    """Brief version, panel A alone: VCT predicted vs measured (few words; the note explains)."""
    S = pd.read_csv(T / "stage_e_summary.csv")
    s = S[(S.max_refusal == 25.0) & (S.target == "VCT")].iloc[0]
    p = pd.read_csv(T / "stage_e_predictions.csv")
    v = p[p.target == "VCT"].copy()
    v["res"] = v.actual - v.predicted
    fig, a1 = plt.subplots(figsize=(7.2, 5.4))
    a1.plot([0, 70], [0, 70], color=INK2, lw=0.9, ls="--")
    a1.text(58, 61.5, "perfect\nprediction", fontsize=8, color=INK2, ha="center", va="bottom", rotation=0)
    a1.vlines(v.predicted, v.lo, v.hi, color="#bcd3ef", lw=1.2, zorder=1)
    a1.scatter(v.predicted, v.actual, s=30, color=S1, edgecolors=SURFACE, linewidths=0.8, zorder=2)
    lab = pd.concat([v.nsmallest(2, "res"), v.nlargest(2, "res")])
    for _, r in lab.iterrows():
        a1.annotate(r.model, (r.predicted, r.actual), xytext=(-6, 4) if r.res > 0 else (6, -3), textcoords="offset points",
                    fontsize=8, color=INK, va="bottom" if r.res > 0 else "center", ha="right" if r.res > 0 else "left")
    a1.text(6.5, 61, f"R² {s.r2_lowrank:.2f}  ·  average miss {s.mae_lowrank:.1f} points  ·  {int(s.n)} models",
            fontsize=9, color=INK, va="top")
    a1.set_xlim(5, 65); a1.set_ylim(5, 65)
    a1.set_xlabel("Predicted from general capability (%)", fontsize=10.5)
    a1.set_ylabel("Measured by SecureBio (%)", fontsize=10.5)
    a1.tick_params(length=0)
    for sp in ("top", "right"):
        a1.spines[sp].set_visible(False)
    a1.grid(color=GRID, lw=0.6); a1.set_axisbelow(True)
    fig.suptitle("Virology scores track general capability", x=0.02, y=0.97, ha="left", fontsize=13, fontweight="bold")
    save(fig, "fig5a_vct_predicted_vs_measured")


def fig5b():
    """Brief version, panel B alone: predictability of each SecureBio measure, vs release date only."""
    S = pd.read_csv(T / "stage_e_summary.csv")
    S = S[S.max_refusal == 25.0].set_index("target")
    c = pd.read_csv(T / "stage_c_lowrank_k1.csv")
    epoch_median = c.heldout_r2_own.median()
    names = {"BCI": "Bio Capabilities Index", "VCT": "Virology", "WCB": "World-Class Biology",
             "HPCT": "Human Pathogens", "MBCT": "Molecular Biology"}
    order = S.sort_values("r2_lowrank").index
    y = np.arange(len(order))
    fig, a2 = plt.subplots(figsize=(8.8, 4.4))
    a2.barh(y + 0.18, S.loc[order, "r2_lowrank"], height=0.34, color=S1, label="General capability")
    a2.errorbar(S.loc[order, "r2_lowrank"], y + 0.18, xerr=[S.loc[order, "r2_lowrank"] - S.loc[order, "r2_lowrank_lo"],
                S.loc[order, "r2_lowrank_hi"] - S.loc[order, "r2_lowrank"]], fmt="none", ecolor=INK2, elinewidth=0.8)
    a2.barh(y - 0.18, S.loc[order, "r2_date"], height=0.34, color="#c9c9c9", label="Release date only")
    for yi, t in zip(y, order):
        a2.text(S.loc[t, "r2_lowrank_hi"] + 0.015, yi + 0.18, f"{S.loc[t, 'r2_lowrank']:.2f}", va="center", fontsize=9,
                fontweight="bold", color=INK)
        a2.text(S.loc[t, "r2_date"] + 0.015, yi - 0.18, f"{S.loc[t, 'r2_date']:.2f}", va="center", fontsize=8.5, color=INK2)
    a2.axvline(epoch_median, color=INK, lw=1, ls=":")
    a2.text(epoch_median + 0.01, len(order) - 0.45, f"typical Epoch benchmark ({epoch_median:.2f})", fontsize=7.5, color=INK, va="center")
    a2.set_yticks(y); a2.set_yticklabels([names[t] for t in order], fontsize=10)
    a2.set_xlim(0, 1); a2.set_ylim(-0.6, len(order) - 0.2)
    a2.set_xlabel("Share of variation predicted (R²)", fontsize=10.5)
    a2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2, fontsize=9, frameon=False,
              title="Predicted from:", title_fontsize=9, alignment="left")
    a2.tick_params(length=0)
    for sp in ("top", "right", "left"):
        a2.spines[sp].set_visible(False)
    a2.grid(axis="x", color=GRID, lw=0.6); a2.set_axisbelow(True)
    fig.suptitle("Every biology test is predicted far better than release date allows",
                 x=0.02, y=0.99, ha="left", fontsize=13, fontweight="bold")
    save(fig, "fig5b_securebio_predictability")


def fig5_brief():
    """Brief version of Figure 5: virology predicted vs measured (A) and all five measures vs release date (B), wide."""
    S = pd.read_csv(T / "stage_e_summary.csv")
    S = S[S.max_refusal == 25.0].set_index("target")
    s = S.loc["VCT"]
    p = pd.read_csv(T / "stage_e_predictions.csv")
    v = p[p.target == "VCT"].copy(); v["res"] = v.actual - v.predicted
    c = pd.read_csv(T / "stage_c_lowrank_k1.csv"); epoch_median = c.heldout_r2_own.median()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.85), gridspec_kw=dict(width_ratios=[1, 1.25], wspace=0.42))
    a1.plot([0, 70], [0, 70], color=INK2, lw=0.9, ls="--")
    a1.text(13, 8.5, "perfect prediction", fontsize=8, color=INK2, ha="left", va="center")
    a1.vlines(v.predicted, v.lo, v.hi, color="#bcd3ef", lw=1.2, zorder=1)
    a1.scatter(v.predicted, v.actual, s=26, color=S1, edgecolors=SURFACE, linewidths=0.8, zorder=2)
    lab = pd.concat([v.nsmallest(2, "res"), v.nlargest(2, "res")])
    for _, r in lab.iterrows():
        a1.annotate(r.model, (r.predicted, r.actual), xytext=(-6, 4) if r.res > 0 else (6, -3), textcoords="offset points",
                    fontsize=7.5, color=INK, va="bottom" if r.res > 0 else "center", ha="right" if r.res > 0 else "left")
    a1.text(6.5, 63, f"R² {s.r2_lowrank:.2f} · average miss {s.mae_lowrank:.1f} pts\n{int(s.n)} models", fontsize=8.5, color=INK, va="top", ha="left")
    a1.set_xlim(5, 65); a1.set_ylim(5, 65)
    a1.set_xlabel("Predicted from general capability (%)"); a1.set_ylabel("Measured by SecureBio (%)")
    a1.set_title("A. Virology scores track general capability", loc="left", fontsize=11, fontweight="bold", color=INK)
    a1.tick_params(length=0)
    for sp in ("top", "right"): a1.spines[sp].set_visible(False)
    a1.grid(color=GRID, lw=0.6); a1.set_axisbelow(True)
    names = {"BCI": "Bio Capabilities Index", "VCT": "Virology", "WCB": "World-Class Biology",
             "HPCT": "Human Pathogens", "MBCT": "Molecular Biology"}
    order = S.sort_values("r2_lowrank").index; y = np.arange(len(order))
    a2.barh(y + 0.18, S.loc[order, "r2_lowrank"], height=0.34, color=S1, label="General capability")
    a2.errorbar(S.loc[order, "r2_lowrank"], y + 0.18, xerr=[S.loc[order, "r2_lowrank"] - S.loc[order, "r2_lowrank_lo"],
                S.loc[order, "r2_lowrank_hi"] - S.loc[order, "r2_lowrank"]], fmt="none", ecolor=INK2, elinewidth=0.8)
    a2.barh(y - 0.18, S.loc[order, "r2_date"], height=0.34, color="#c9c9c9", label="Release date only")
    for yi, t in zip(y, order):
        a2.text(S.loc[t, "r2_lowrank_hi"] + 0.015, yi + 0.18, f"{S.loc[t, 'r2_lowrank']:.2f}", va="center", fontsize=8.5, fontweight="bold", color=INK)
        a2.text(S.loc[t, "r2_date"] + 0.015, yi - 0.18, f"{S.loc[t, 'r2_date']:.2f}", va="center", fontsize=8, color=INK2)
    a2.axvline(epoch_median, color=INK, lw=1, ls=":")
    a2.text(epoch_median + 0.01, len(order) - 0.45, f"typical Epoch benchmark ({epoch_median:.2f})", fontsize=7.5, color=INK, va="center")
    a2.set_yticks(y); a2.set_yticklabels([names[t] for t in order])
    a2.set_xlim(0, 1); a2.set_ylim(-0.6, len(order) - 0.2)
    a2.set_xlabel("Share of variation predicted (R²)")
    a2.legend(loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=2, fontsize=8.5, frameon=False, title="Predicted from:", title_fontsize=8.5)
    a2.set_title("B. Every biology test beats release date", loc="left", fontsize=11, fontweight="bold", color=INK)
    a2.tick_params(length=0)
    for sp in ("top", "right", "left"): a2.spines[sp].set_visible(False)
    a2.grid(axis="x", color=GRID, lw=0.6); a2.set_axisbelow(True)
    save(fig, "fig5_brief")


METH = [("corr_proxy", "Best single proxy", S2), ("ridge", "Ridge regression", S3), ("lowrank_k1", "Low-rank (1 factor)", S1)]


def fig3():
    S = pd.read_csv(T / "stage_d_accuracy.csv")
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.8), gridspec_kw=dict(wspace=0.32, width_ratios=[1, 1, 1, 0.75]))
    scen = [("random", "A. Random gaps"), ("developer", "B. Unseen developer"), ("temporal", "C. Newest models (Jul-Dec 2026)")]
    ymax = 28
    for ax, (sc, title) in zip(axes[:3], scen):
        q = S[(S.scenario == sc) & (S.select == "random")]
        base = q[q.method == "mean"].sort_values("m")
        ax.plot(base.m, base.mae_pts, color="#9c9c9c", lw=1.5, ls="--")
        ax.text(base.m.iloc[-1] + 0.2, base.mae_pts.iloc[-1], "Benchmark\naverage", color=INK2, fontsize=7.5, va="center")
        for meth, lab, col in METH:
            g = q[q.method == meth].sort_values("m")
            ax.fill_between(g.m, g.mae_lo, g.mae_hi, color=col, alpha=0.15, lw=0)
            ax.plot(g.m, g.mae_pts, color=col, lw=2, marker="o", ms=4.5, markeredgecolor=SURFACE, markeredgewidth=1)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.set_xticks([1, 2, 3, 5, 8]); ax.set_xlim(0.6, 10.2); ax.set_ylim(0, ymax)
        ax.set_xlabel("Benchmarks observed for the model")
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Average error on hidden scores\n(percentage points)")
    handles = [plt.Line2D([], [], color=c, lw=2, marker="o", ms=4.5, label=l) for _, l, c in METH]
    handles.append(plt.Line2D([], [], color="#9c9c9c", lw=1.5, ls="--", label="Benchmark average (no proxy)"))
    axes[0].legend(handles=handles, loc="lower left", fontsize=7.5, frameon=False)
    # D. calibration
    ax = axes[3]
    cv = [("random", "random", 3, "Random gaps"), ("developer", "random", 3, "Unseen developer"),
          ("old_to_new", "old benchmarks", -1, "Old tests → new tests"), ("temporal", "random", 3, "Newest models")]
    vals = [S[(S.scenario == a) & (S.select == b) & (S.m == m) & (S.method == "lowrank_k1")].coverage80.iloc[0] for a, b, m, _ in cv]
    y = np.arange(len(cv))[::-1]
    ax.barh(y, np.array(vals) * 100, height=0.55, color=S1)
    for yi, v in zip(y, vals):
        ax.text(v * 100 + 1.5, yi, f"{v*100:.0f}%", va="center", fontsize=8.5)
    ax.axvline(80, color=INK, lw=1, ls=":")
    ax.set_ylim(-0.9, len(cv) - 0.5)
    ax.text(79, -0.7, "target 80%", fontsize=7.5, ha="right", color=INK)
    ax.set_yticks(y); ax.set_yticklabels([c[3] for c in cv], fontsize=8.5)
    ax.set_xlim(0, 100); ax.set_xlabel("Hidden scores inside the 80% range")
    ax.set_title("D. Are the error bars honest?", loc="left", fontsize=10, fontweight="bold")
    ax.tick_params(length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    axes[3].set_position([axes[3].get_position().x0 + 0.045, axes[3].get_position().y0,
                          axes[3].get_position().width - 0.045, axes[3].get_position().height])
    fig.suptitle("How much evaluation coverage can we recover from a smaller benchmark set?", x=0.1, y=1.04, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.1, -0.1,
             "Test models: 110 model families with 10+ of the 30 benchmarks. For each, m scores are kept and the rest hidden, then predicted from "
             "other models (never from the hidden scores). Bands: 95% bootstrap intervals over models.\n"
             "B: OpenAI, Anthropic and Google DeepMind each held out in turn. C: fitted only on models released before Jul 2026. "
             "D: low-rank model, m = 3 (old → new: all pre-mid-2025 benchmarks observed, 2025-Q4+ benchmarks hidden).",
             fontsize=7.5, color=INK2)
    save(fig, "fig3_proxy_coverage")


def fig4():
    """Plain-language figure: ranking accuracy against the gap between two models' estimates (few words; the
    caption in the note explains the axes). Typical models vs brand-new models, with how common each gap is below."""
    K = pd.read_csv(T / "ranking_by_gap_curve.csv")
    light = "#84b9f3"
    fig, (ax, ah) = plt.subplots(2, 1, figsize=(10, 3.6), sharex=True,
                                 gridspec_kw=dict(height_ratios=[3.2, 1], hspace=0.1))
    for x0, x1 in [(0, 5), (15, 30)]:
        ax.axvspan(x0, x1, color="#f4f4f4" if x0 == 0 else "#eef5fd", lw=0, zorder=0)
    for sc, col, lab in [("random", S1, "Typical models"), ("temporal", light, "Brand-new models"),
                         ("new_vs_old", "#e8732c", "Brand-new vs older, measured model")]:
        k = K[K.scenario == sc]
        mid = np.where(k.hi_edge > 30, 29, (k.lo_edge + k.hi_edge) / 2)
        ax.plot(mid, k.accuracy * 100, color=col, lw=2.2, marker="o", ms=5, label=lab, zorder=3)
    ax.axhline(50, color=INK, lw=1, ls=":")
    ax.text(29.6, 49, "coin flip", ha="right", va="top", fontsize=8.5, color=INK)
    ax.set_ylim(45, 102); ax.set_yticks([50, 60, 70, 80, 90, 100])
    ax.set_yticklabels([f"{v}%" for v in [50, 60, 70, 80, 90, 100]])
    ax.set_ylabel("Rank estimation accuracy", fontsize=10.5)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.14), fontsize=9, frameon=False)
    ax.tick_params(length=0)
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)
    k = K[K.scenario == "random"]
    w = np.where(k.hi_edge > 30, 2, k.hi_edge - k.lo_edge)
    left = np.where(k.hi_edge > 30, 28, k.lo_edge)
    ah.bar(left + 0.1, k.share * 100, width=w - 0.2, align="edge", color="#c8c8c8")
    ah.text(29, k.share.values[-1] * 100 + 0.8, "all gaps\nover 28", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ah.set_ylabel("Share of\ncomparisons", fontsize=9)
    ah.set_ylim(0, 32); ah.set_yticks([0, 10, 20]); ah.set_yticklabels(["0%", "10%", "20%"], fontsize=8)
    ah.set_xlim(0, 30); ah.set_xticks([0, 5, 10, 15, 20, 25, 30]); ah.set_xticklabels(["0", "5", "10", "15", "20", "25", "30+"])
    ah.set_xlabel("Estimation delta (points)", fontsize=10.5)
    ah.tick_params(length=0)
    for sp in ("top", "right", "left"):
        ah.spines[sp].set_visible(False)
    fig.suptitle("When can you trust an estimated ranking?", x=0.02, y=0.97, ha="left", fontsize=13, fontweight="bold")
    save(fig, "fig4_plain_language")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in [("fig1", fig1), ("fig1b", fig1b), ("fig2", fig2), ("fig5", fig5), ("fig3", fig3), ("fig4", fig4), ("fig5a", fig5a), ("fig5b", fig5b), ("fig5_brief", fig5_brief)]:
        if which in (name, "all"):
            fn()
