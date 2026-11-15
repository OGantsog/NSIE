"""Charts for the Medium post. Numbers are copied from sleepstage-model/docs/experiments/*.md|json."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e6e5e0"
XGB, DEEP, ENS = "#2a78d6", "#eb6834", "#1baf7a"
EXPERT = "#a3a29c"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
})


def title(fig, main, sub):
    fig.text(0.03, 0.965, main, fontsize=15, fontweight="bold", color=INK, va="top")
    fig.text(0.03, 0.905, sub, fontsize=10.5, color=INK2, va="top")


def rounded_bar(ax, x, h, w, color, r=0.012):
    """Bar with rounded data-end, anchored square on the baseline."""
    ax.add_patch(FancyBboxPatch((x - w / 2, 0), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                linewidth=0, facecolor=color, mutation_aspect=1))
    ax.add_patch(plt.Rectangle((x - w / 2, 0), w, min(h, r * 2), linewidth=0, facecolor=color))


def save(fig, name):
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


# 1 ── Per-class F1, cross-validation (exp 01 vs 02, 37 nights) ───────────────
stages = ["Wake", "N1", "N2", "N3", "REM"]
f1_xgb = [0.887, 0.469, 0.883, 0.890, 0.850]
f1_deep = [0.892, 0.496, 0.851, 0.861, 0.816]
fig, ax = plt.subplots(figsize=(8, 4.6))
fig.subplots_adjust(top=0.76, bottom=0.12, left=0.07, right=0.97)
title(fig, "The two models make different mistakes",
      "Per-stage F1, subject-wise 5-fold CV, 37 nights / 20 subjects")
w = 0.36
for i, (a, b) in enumerate(zip(f1_xgb, f1_deep)):
    rounded_bar(ax, i - w / 2 - 0.01, a, w, XGB)
    rounded_bar(ax, i + w / 2 + 0.01, b, w, DEEP)
    ax.text(i - w / 2 - 0.01, a + 0.015, f"{a:.2f}", ha="center", fontsize=9, color=INK2)
    ax.text(i + w / 2 + 0.01, b + 0.015, f"{b:.2f}", ha="center", fontsize=9, color=INK2)
ax.set_xlim(-0.6, 4.6)
ax.set_ylim(0, 1.0)
ax.set_xticks(range(5), stages, fontsize=11, color=INK)
ax.tick_params(axis="x", length=0)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.tick_params(axis="y", length=0, labelsize=9)
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (XGB, DEEP)]
fig.legend(handles, ["XGBoost (features)", "CNN + BiGRU (raw signal)"], loc="upper left",
           bbox_to_anchor=(0.025, 0.86), ncol=2, frameon=False, fontsize=10, labelcolor=INK)
save(fig, "fig1_per_class_f1.png")


# 2 ── κ: cross-validation vs external test (exp 01/02 vs 03) ────────────────
fig, ax = plt.subplots(figsize=(8, 5))
fig.subplots_adjust(top=0.80, bottom=0.10, left=0.09, right=0.70)
title(fig, "The deep model did not travel well",
      "Cohen's κ: CV on 20 young subjects  →  116 unseen nights from 60 older subjects")
series = [("XGBoost", XGB, 0.795, 0.716), ("Ensemble", ENS, 0.807, 0.700),
          ("CNN + BiGRU", DEEP, 0.770, 0.594)]
for name, c, cv, ext in series:
    ax.plot([0, 1], [cv, ext], color=c, linewidth=2.2, solid_capstyle="round", zorder=3)
    ax.scatter([0, 1], [cv, ext], s=70, color=c, edgecolor=SURFACE, linewidth=2, zorder=4)
    ax.text(-0.04, cv, f"{cv:.3f}", ha="right", va="center", fontsize=9.5, color=INK2)
    ax.text(1.04, ext, f"{name}  {ext:.3f}   (−{cv - ext:.2f})", ha="left", va="center",
            fontsize=10.5, color=INK)
ax.set_xlim(-0.25, 1.0)
ax.set_ylim(0.55, 0.85)
ax.set_xticks([0, 1], ["Cross-validation\n(37 nights)", "External test\n(116 nights)"], color=INK)
ax.tick_params(axis="x", length=0)
ax.tick_params(axis="y", length=0, labelsize=9)
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.set_clip_on(False)
for t in ax.texts:
    t.set_clip_on(False)
save(fig, "fig2_cv_vs_external.png")


# 3 ── Confusion matrix, XGBoost v2 (exp 04, 153 nights), row-normalised ─────
cm = np.array([[60481, 4061, 525, 64, 810],
               [3199, 11096, 5435, 76, 1716],
               [693, 5454, 58418, 2691, 1876],
               [85, 27, 1991, 10924, 12],
               [609, 1874, 2193, 16, 21143]], dtype=float)
cmn = cm / cm.sum(1, keepdims=True)
ramp = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("blue", ramp)
fig, ax = plt.subplots(figsize=(7, 6.2))
fig.subplots_adjust(top=0.80, bottom=0.10, left=0.15, right=0.97)
title(fig, "Where the final model still disagrees with experts",
      "XGBoost v2, out-of-fold, 153 nights / 78 subjects. Row = expert, share of each row")
ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
for i in range(5):
    for j in range(5):
        v = cmn[i, j]
        ax.text(j, i, f"{v * 100:.0f}%", ha="center", va="center", fontsize=11,
                color="#ffffff" if v > 0.5 else INK, fontweight="bold" if i == j else "normal")
for k in range(6):
    ax.axhline(k - 0.5, color=SURFACE, linewidth=2)
    ax.axvline(k - 0.5, color=SURFACE, linewidth=2)
ax.set_xticks(range(5), stages, color=INK)
ax.set_yticks(range(5), stages, color=INK)
ax.tick_params(length=0)
ax.set_xlabel("Predicted", labelpad=8)
ax.set_ylabel("Expert", labelpad=8)
ax.xaxis.set_label_position("top")
ax.xaxis.tick_top()
for s in ax.spines.values():
    s.set_visible(False)
save(fig, "fig3_confusion_v2.png")


# 4 ── HMM smoothing vs night structure (exp 01, median per night) ───────────
groups = ["Expert", "XGBoost", "XGBoost + HMM"]
colors = [EXPERT, XGB, "#6250d6"]
transitions = [112, 104, 49]
awakenings = [12, 14, 5]
fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.4))
fig.subplots_adjust(top=0.74, bottom=0.12, left=0.04, right=0.98, wspace=0.25)
title(fig, "Smoothing makes the night look calmer than it was",
      "Median per night, 37 nights. HMM smoothing barely changes κ (±0.005) but erases real awakenings")
for ax, vals, name in zip(axes, [transitions, awakenings], ["Stage transitions", "Awakenings"]):
    top = max(vals) * 1.18
    for i, (v, c) in enumerate(zip(vals, colors)):
        ax.bar(i, v, 0.6, color=c, linewidth=0)
        ax.text(i, v + top * 0.025, f"{v}", ha="center", fontsize=11, color=INK)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(0, top)
    ax.set_xticks(range(3), groups, fontsize=10, color=INK)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0)
    ax.set_title(name, loc="left", fontsize=11.5, color=INK, pad=10)
save(fig, "fig4_hmm_night_structure.png")
print("ok", sorted(p.name for p in OUT.iterdir()))
