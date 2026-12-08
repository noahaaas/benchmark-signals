"""Draft alternatives for Figure 4 (ranking trust by estimated gap). Outputs to outputs/figures/drafts/.

Usage: python -I src/fig4_options.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figures import INK, INK2, GRID, T, ROOT  # noqa: E402

OUT = ROOT / "outputs" / "figures" / "drafts"
OUT.mkdir(parents=True, exist_ok=True)
DARK, LIGHT, WRONG = "#257de0", "#84b9f3", "#ec4647"
TITLE = "Two AI models took different tests. When can you trust the estimated ranking?"
SUB = ("Each model was scored on just 3 benchmarks, chosen at random. We estimated both models on a test neither had taken,\n"
       "grouped the comparisons by how far apart the two estimates were, and checked against their real scores.")
FOOT = "30 AI benchmarks, 110 model families, Epoch AI Benchmarking Hub (Dec 2026)."

r = pd.read_csv(T / "ranking_by_predicted_gap.csv")
r = r[r.kind == "both"]
BANDS = ["< 5 points", "5-15 points", "> 15 points"]
NAMES = ["Close\n(under 5 points)", "Moderately apart\n(5 to 15 points)", "Far apart\n(over 15 points)"]
typ = r[r.scenario == "random"].set_index("predicted_gap").loc[BANDS]
new = r[r.scenario == "temporal"].set_index("predicted_gap").loc[BANDS]


def clean(ax, keep=("bottom",)):
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(sp in keep)
    ax.tick_params(length=0)


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220 if ext == "png" else None, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def head(fig, y=1.07):
    fig.suptitle(TITLE, x=0.02, y=y, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.02, 0.975, SUB, fontsize=9, color=INK2, va="bottom")


def option_a():
    """Vertical columns: close -> far, left to right, so trust visibly climbs."""
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    x = np.arange(3)
    for off, src, col, bold in [(-0.19, typ, DARK, True), (0.19, new, LIGHT, False)]:
        v, lo, hi = src.accuracy.values * 100, src.lo.values * 100, src.hi.values * 100
        ax.bar(x + off, v, width=0.36, color=col)
        ax.errorbar(x + off, v, yerr=[v - lo, hi - v], fmt="none", ecolor=INK2, elinewidth=0.8)
        for xi, vi, hii in zip(x + off, v, hi):
            ax.text(xi, hii + 1.5, f"{vi:.0f}%", ha="center", fontsize=10.5 if bold else 9,
                    fontweight="bold" if bold else "normal", color=INK if bold else INK2)
    ax.axhline(50, color=INK, lw=1, ls=":")
    ax.text(2.62, 51, "coin flip", fontsize=8, color=INK, ha="right", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n{s*100:.0f}% of comparisons" for n, s in zip(NAMES, typ.share_of_pairs)], fontsize=9.5)
    for lab in ax.get_xticklabels():
        lab.set_linespacing(1.4)
    ax.set_ylim(0, 104); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("How often the model estimated\nhigher was actually higher")
    ax.set_xlabel("How far apart the two estimates were", labelpad=10)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    clean(ax)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=DARK, label="Typical models"),
                       plt.Rectangle((0, 0), 1, 1, color=LIGHT, label="Brand-new models (estimated only from older ones)")],
              loc="upper left", bbox_to_anchor=(-0.02, -0.27), ncol=2, fontsize=8, frameon=False)
    head(fig)
    fig.text(0.02, -0.17, FOOT + " Lines: 95% bootstrap intervals over models.", fontsize=7.5, color=INK2)
    save(fig, "fig4_option_a_vertical")


def option_b():
    """Waffle: out of 100 comparisons in each band, how many rankings came out wrong."""
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.4))
    for ax, b, name in zip(axes, BANDS, NAMES):
        wrong = int(round((1 - typ.loc[b, "accuracy"]) * 100))
        wrong_new = int(round((1 - new.loc[b, "accuracy"]) * 100))
        k = 0
        for row in range(10):
            for col in range(10):
                c = WRONG if k < wrong else DARK
                ax.add_patch(plt.Rectangle((col, 9 - row), 0.82, 0.82, color=c, lw=0))
                k += 1
        ax.set_xlim(-0.2, 10); ax.set_ylim(-0.2, 10); ax.set_aspect("equal"); ax.axis("off")
        ax.text(4.9, 10.5, name.replace("\n", " "), ha="center", fontsize=10, fontweight="bold", color=INK)
        ax.text(4.9, -0.9, f"{wrong} of 100 wrong", ha="center", va="top", fontsize=12, fontweight="bold", color=INK)
        ax.text(4.9, -2.3, f"brand-new models: {wrong_new} of 100\n{typ.loc[b, 'share_of_pairs']*100:.0f}% of all comparisons",
                ha="center", va="top", fontsize=8.5, color=INK2, linespacing=1.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=DARK, label="Ranking right"),
               plt.Rectangle((0, 0), 1, 1, color=WRONG, label="Ranking wrong")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, -0.22), ncol=2, fontsize=8.5, frameon=False)
    fig.subplots_adjust(wspace=0.25, top=0.86, bottom=0.08, left=0.02, right=0.98)
    fig.suptitle(TITLE, x=0.02, y=1.165, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.02, 1.0, SUB, fontsize=9, color=INK2, va="bottom")
    fig.text(0.02, -0.28, FOOT + " Each square is one comparison in 100 from that group (typical models).",
             fontsize=7.5, color=INK2)
    save(fig, "fig4_option_b_waffle")


def option_c():
    """Continuous curve: accuracy vs estimated gap, with how common each gap is underneath."""
    K = pd.read_csv(T / "ranking_by_gap_curve.csv")
    fig, (ax, ah) = plt.subplots(2, 1, figsize=(8.8, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1], hspace=0.12))
    for sc, col, lab in [("random", DARK, "Typical models"), ("temporal", LIGHT, "Brand-new models (estimated only from older ones)")]:
        k = K[K.scenario == sc]
        mid = np.where(k.hi_edge > 30, 29, (k.lo_edge + k.hi_edge) / 2)
        ax.plot(mid, k.accuracy * 100, color=col, lw=2, marker="o", ms=4.5, label=lab)
    for x0, x1 in [(0, 5), (15, 30)]:
        ax.axvspan(x0, x1, color="#f3f3f3" if x0 == 0 else "#eef5fd", lw=0, zorder=0)
    ax.text(2.5, 101, "close call", ha="center", fontsize=8, color=INK2)
    ax.text(22.5, 101, "trustworthy", ha="center", fontsize=8, color=INK2)
    ax.axhline(50, color=INK, lw=1, ls=":"); ax.text(29.5, 51, "coin flip", ha="right", fontsize=8, color=INK)
    ax.axhline(90, color=INK2, lw=0.6, ls="--")
    ax.annotate("9 in 10 right once the estimates\nare about 14 points apart", xy=(14.5, 90), xytext=(17, 70),
                fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.set_ylim(45, 105); ax.set_yticks([50, 60, 70, 80, 90, 100]); ax.set_yticklabels([f"{v}%" for v in [50, 60, 70, 80, 90, 100]])
    ax.set_ylabel("Estimated-higher model\nwas actually higher")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.1), fontsize=8, frameon=False)
    clean(ax, keep=())
    k = K[K.scenario == "random"]
    w = np.where(k.hi_edge > 30, 2, k.hi_edge - k.lo_edge)
    left = np.where(k.hi_edge > 30, 28, k.lo_edge)
    ah.bar(left + 0.1, k.share * 100, width=w - 0.2, align="edge", color="#c8c8c8")
    ah.text(29, k.share.values[-1] * 100 + 1, f"{k.share.values[-1]*100:.0f}%\n(28+)", ha="center", fontsize=7.5, color=INK2)
    ah.set_ylabel("Share of\ncomparisons", fontsize=8.5)
    ah.set_ylim(0, 30); ah.set_yticks([0, 10, 20]); ah.set_yticklabels(["0%", "10%", "20%"], fontsize=8)
    ah.set_xlim(0, 30); ah.set_xticks([0, 5, 10, 15, 20, 25, 30]); ah.set_xticklabels(["0", "5", "10", "15", "20", "25", "30+"])
    ah.set_xlabel("How far apart the two estimates were (percentage points)")
    clean(ah)
    head(fig)
    fig.text(0.02, -0.04, FOOT + " Points: 2-point bins; the last bin pools gaps of 28 points and more.", fontsize=7.5, color=INK2)
    save(fig, "fig4_option_c_curve")


def option_d():
    """Squares along an accuracy axis: one strip of 100 comparisons per group and model type.
    Each column of 2 squares spans 2 percentage points; filled = ranking right, pale = ranking wrong."""
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    rows = list(zip(BANDS, NAMES))[::-1]  # far apart on top
    ys = np.arange(len(rows))[::-1] * 1.6
    sq, gap = 1.0, 0.25  # in percentage-point units along x; each column = 2 points
    for y0, (b, name) in zip(ys, rows):
        for k, (src, col, bold) in enumerate([(typ, DARK, True), (new, LIGHT, False)]):
            n_right = int(round(src.loc[b, "accuracy"] * 100))
            yb = y0 + (0.28 if k == 0 else -0.42)
            for i in range(100):
                c, r_ = divmod(i, 2)
                filled = i < n_right
                ax.add_patch(plt.Rectangle((c * 2 + 0.2, yb + r_ * 0.2), 1.6, 0.16,
                                           facecolor=col if filled else "#ececec", lw=0))
            ax.text(101.5, yb + 0.18, f"{n_right} of 100 right", va="center", fontsize=10 if bold else 9,
                    fontweight="bold" if bold else "normal", color=INK if bold else INK2)
    ax.axvline(50, color=INK, lw=1, ls=":", zorder=3)
    ax.text(50.6, ys[0] + 0.85, "coin flip", fontsize=8, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{n}\n{typ.loc[b, 'share_of_pairs']*100:.0f}% of comparisons" for b, n in rows], fontsize=9.5)
    for lab in ax.get_yticklabels():
        lab.set_linespacing(1.4)
    ax.set_ylabel("How far apart the two estimates were", labelpad=10)
    ax.set_xlim(0, 118); ax.set_ylim(ys[-1] - 0.8, ys[0] + 1.0)
    ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("How often the model estimated higher was actually higher (each square = 1 comparison in 100)")
    clean(ax)
    ax.spines["bottom"].set_bounds(0, 100)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=DARK, label="Typical models"),
                       plt.Rectangle((0, 0), 1, 1, color=LIGHT, label="Brand-new models (estimated only from older ones)"),
                       plt.Rectangle((0, 0), 1, 1, color="#ececec", label="Ranking wrong")],
              loc="upper left", bbox_to_anchor=(-0.02, -0.16), ncol=3, fontsize=8, frameon=False)
    head(fig, y=1.085)
    fig.text(0.02, -0.13, FOOT, fontsize=7.5, color=INK2)
    save(fig, "fig4_option_d_squares")


def option_e():
    """Option B with axes and few words: each 10x10 grid is 100 comparisons, right rankings filled from the bottom,
    so the height of the blue reads off the accuracy axis."""
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    labels = ["Under 5", "5 to 15", "Over 15"]
    cell, pad, step = 1.0, 0.16, 13.5
    for gi, b in enumerate(BANDS):
        n_right = int(round(typ.loc[b, "accuracy"] * 100))
        x0 = gi * step
        for k in range(100):
            row, col = divmod(k, 10)
            ax.add_patch(plt.Rectangle((x0 + col + pad / 2, row + pad / 2), cell - pad, cell - pad,
                                       facecolor=DARK if k < n_right else WRONG, lw=0))
        ax.text(x0 + 5, 10.3, f"{n_right}%", ha="center", va="bottom",
                fontsize=12, fontweight="bold", color=INK)
    ax.axhline(5, color=INK, lw=1, ls=":", zorder=3)
    ax.text(2 * step + 10.5, 5, "coin\nflip", va="center", fontsize=8, color=INK)
    ax.set_xlim(-0.5, 2 * step + 13); ax.set_ylim(0, 11.2)
    ax.set_xticks([gi * step + 5 for gi in range(3)]); ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_yticks([0, 2.5, 5, 7.5, 10]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Rank estimation accuracy", fontsize=10.5)
    ax.set_xlabel("Estimation delta between the two models (points)", fontsize=10.5, labelpad=8)
    clean(ax, keep=())
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=DARK, label="Ranking right"),
                       plt.Rectangle((0, 0), 1, 1, color=WRONG, label="Ranking wrong")],
              loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2, fontsize=9, frameon=False)
    fig.suptitle("When can you trust an estimated ranking?", x=0.02, y=1.0, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.02, -0.12, "Each square: 1 comparison in 100. Epoch AI Benchmarking Hub, Dec 2026.", ha="left",
             fontsize=7.5, color=INK2)
    save(fig, "fig4_option_e_squares_axes")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in [("a", option_a), ("b", option_b), ("c", option_c), ("d", option_d), ("e", option_e)]:
        if which in (name, "all"):
            fn()
