#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
plot_fig47_gaussian_robustness.py

Figure 4-7: Gaussian-noise robustness
(a) Noise Sigma vs Combined Accuracy
(b) Noise Sigma vs Broken Recall

Data source:
stage11d4c_multi_realization_noise_robustness/
multi_realization_summary_mean_std.csv

Plots mean ± SD across 5 independent noise realizations.
"""

from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("/root/autodl-tmp")
SRC = ROOT / "runs/stage11d4c_multi_realization_noise_robustness/multi_realization_summary_mean_std.csv"
OUTDIR = ROOT / "runs/paper_fig47_gaussian_robustness"
OUTDIR.mkdir(parents=True, exist_ok=True)

PNG = OUTDIR / "fig4_7_gaussian_noise_robustness.png"
PDF = OUTDIR / "fig4_7_gaussian_noise_robustness.pdf"
CSV = OUTDIR / "fig4_7_plot_data.csv"

METHOD_MAP = {
    "A4": "Proposed",
    "FullyTrained-YOLOv8m": "YOLOv8m",
}

if not SRC.exists():
    raise FileNotFoundError(f"Source CSV not found:\n{SRC}")

df = pd.read_csv(SRC, encoding="utf-8-sig")
df = df[df["method"].isin(METHOD_MAP.keys())].copy()
df["display_method"] = df["method"].map(METHOD_MAP)
df["sigma"] = pd.to_numeric(df["sigma"], errors="coerce")

required = [
    "method",
    "sigma",
    "combined_automatic_accuracy_mean",
    "combined_automatic_accuracy_std_across_realizations",
    "broken_recall_mean",
    "broken_recall_std_across_realizations",
]
missing = [c for c in required if c not in df.columns]
if missing:
    raise RuntimeError(f"Missing required columns: {missing}")

df = df.sort_values(["display_method", "sigma"])
df.to_csv(CSV, index=False, encoding="utf-8-sig")

df["combined_mean_pct"] = df["combined_automatic_accuracy_mean"] * 100
df["combined_std_pct"] = df["combined_automatic_accuracy_std_across_realizations"] * 100
df["broken_mean_pct"] = df["broken_recall_mean"] * 100
df["broken_std_pct"] = df["broken_recall_std_across_realizations"] * 100

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "axes.linewidth": 1.0,
})

fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), dpi=200)

markers = {"Proposed": "o", "YOLOv8m": "s"}
linestyles = {"Proposed": "-", "YOLOv8m": "--"}

ax = axes[0]
for method in ["Proposed", "YOLOv8m"]:
    sub = df[df["display_method"] == method].sort_values("sigma")
    x = sub["sigma"].to_numpy()
    y = sub["combined_mean_pct"].to_numpy()
    e = sub["combined_std_pct"].to_numpy()

    line, = ax.plot(
        x, y,
        marker=markers[method],
        linestyle=linestyles[method],
        linewidth=2.0,
        markersize=6.5,
        label=method,
    )
    ax.fill_between(
        x, y - e, y + e,
        alpha=0.16,
        color=line.get_color(),
        linewidth=0,
    )

ax.set_xlabel(r"Gaussian Noise $\sigma$")
ax.set_ylabel("Combined Accuracy (%)")
ax.set_title("(a) Combined Accuracy")
ax.set_xticks(sorted(df["sigma"].unique()))
ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
ax.legend(frameon=False, loc="best")

ax = axes[1]
for method in ["Proposed", "YOLOv8m"]:
    sub = df[df["display_method"] == method].sort_values("sigma")
    x = sub["sigma"].to_numpy()
    y = sub["broken_mean_pct"].to_numpy()
    e = sub["broken_std_pct"].to_numpy()

    line, = ax.plot(
        x, y,
        marker=markers[method],
        linestyle=linestyles[method],
        linewidth=2.0,
        markersize=6.5,
        label=method,
    )
    ax.fill_between(
        x, y - e, y + e,
        alpha=0.16,
        color=line.get_color(),
        linewidth=0,
    )

ax.set_xlabel(r"Gaussian Noise $\sigma$")
ax.set_ylabel("Broken Recall (%)")
ax.set_title("(b) Broken Recall")
ax.set_xticks(sorted(df["sigma"].unique()))
ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
ax.legend(frameon=False, loc="best")

plt.tight_layout(w_pad=2.0)
fig.savefig(PNG, dpi=600, bbox_inches="tight")
fig.savefig(PDF, bbox_inches="tight")
plt.close(fig)

print("=" * 90)
print("DONE")
print("=" * 90)
print(f"Source : {SRC}")
print(f"PNG    : {PNG}")
print(f"PDF    : {PDF}")
print(f"Data   : {CSV}")
