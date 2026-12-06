from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO


VERSION = "stage11c1_v1_20260809"

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

STAGE9B2B = RUNS / "stage9b2b_matched_seed_system_ablation_evaluation_v2"
STAGE11A2 = RUNS / "stage11a2_reinference_risk_coverage"
STAGE11B1 = RUNS / "stage11b1_unified_3class_detector_baseline"
STAGE11B2 = RUNS / "stage11b2_paired_statistics_and_efficiency"

OUT = RUNS / "stage11c1_paper_ready_figures_tables"

ABLATION_SUMMARY = STAGE9B2B / "matched_ablation_summary_mean_std.csv"
RISK_SUMMARY = STAGE11A2 / "risk_coverage_summary_mean_std.csv"
PAIRED_STATS = STAGE11B2 / "image_cluster_paired_statistics.csv"
PER_SEED_PAIRED = STAGE11B2 / "paired_statistics_per_seed.csv"
EFFICIENCY_SUMMARY = STAGE11B2 / "benchmark_system_summary_mean_std.csv"
BRANCH_BENCH = STAGE11B2 / "benchmark_branch_per_seed.csv"
A4_UNIFIED_TABLE = (
    STAGE11B2 / "paper_ready_a4_vs_unified_accuracy_efficiency.csv"
)
WEIGHT_MANIFEST = STAGE9B2B / "matched_seed_weight_manifest.csv"

DEVICE = os.getenv("DEVICE", "0")
SEED_FOR_FLOPS = int(os.getenv("SEED_FOR_FLOPS", "42"))

VARIANTS = ["A3", "A4", "A5", "A7"]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def require(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)


def clear_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ======================================================================================
# GFLOPs recovery
# ======================================================================================

def resolve_weight_paths() -> dict[str, tuple[Path, int]]:
    require(WEIGHT_MANIFEST)

    weights = pd.read_csv(WEIGHT_MANIFEST)
    rows = weights[weights["seed"].astype(int) == SEED_FOR_FLOPS]

    if len(rows) != 1:
        raise RuntimeError(
            f"seed={SEED_FOR_FLOPS}在matched_seed_weight_manifest中应恰好1行"
        )

    row = rows.iloc[0]

    unified = (
        STAGE11B1
        / "training"
        / f"seed_{SEED_FOR_FLOPS}"
        / "unified_yolov8m_3class"
        / "weights"
        / "best.pt"
    )

    result = {
        "A4_hn_seg": (
            Path(str(row["hn_seg"])).resolve(),
            640,
        ),
        "A4_baseline_det": (
            Path(str(row["baseline_det"])).resolve(),
            960,
        ),
        "Unified_YOLOv8m_3class": (
            unified.resolve(),
            960,
        ),
    }

    for _, (path, _) in result.items():
        require(path)

    return result


def try_get_flops(
    weight: Path,
    imgsz: int,
) -> dict[str, Any]:
    model = YOLO(str(weight))

    params = int(
        sum(p.numel() for p in model.model.parameters())
    )

    gflops = math.nan
    method = "failed"
    error_messages: list[str] = []

    # Preferred Ultralytics helper.
    try:
        from ultralytics.utils.torch_utils import get_flops

        value = get_flops(
            model.model,
            imgsz=imgsz,
        )
        value = float(value)

        if np.isfinite(value) and value > 0:
            gflops = value
            method = "ultralytics.utils.torch_utils.get_flops"
    except Exception as exc:
        error_messages.append(
            "get_flops: " + repr(exc)
        )

    # Fallback to model.info() return value if available.
    if not np.isfinite(gflops):
        try:
            info = model.model.info(
                verbose=False,
                imgsz=imgsz,
            )

            if (
                isinstance(info, (tuple, list))
                and len(info) >= 4
            ):
                candidate = float(info[-1])

                if np.isfinite(candidate) and candidate > 0:
                    gflops = candidate
                    method = "model.model.info"
        except Exception as exc:
            error_messages.append(
                "model.info(imgsz): " + repr(exc)
            )

    # Second fallback without imgsz argument.
    if not np.isfinite(gflops):
        try:
            info = model.model.info(
                verbose=False,
            )

            if (
                isinstance(info, (tuple, list))
                and len(info) >= 4
            ):
                candidate = float(info[-1])

                if np.isfinite(candidate) and candidate > 0:
                    gflops = candidate
                    method = "model.model.info_default"
        except Exception as exc:
            error_messages.append(
                "model.info(default): " + repr(exc)
            )

    del model
    clear_memory()

    return {
        "weight": str(weight),
        "imgsz": imgsz,
        "parameters": params,
        "gflops": gflops,
        "flops_method": method,
        "errors": " | ".join(error_messages),
    }


def recover_flops() -> pd.DataFrame:
    rows = []

    for role, (weight, imgsz) in resolve_weight_paths().items():
        print(
            f"GFLOPs恢复：{role} | "
            f"imgsz={imgsz} | {weight}"
        )

        result = try_get_flops(
            weight,
            imgsz,
        )
        result["model_role"] = role
        rows.append(result)

        print(
            f"  params={result['parameters']} | "
            f"GFLOPs={result['gflops']} | "
            f"method={result['flops_method']}"
        )

    return pd.DataFrame(rows)


# ======================================================================================
# Paper tables
# ======================================================================================

def build_main_system_table() -> pd.DataFrame:
    require(ABLATION_SUMMARY)
    require(A4_UNIFIED_TABLE)

    ablation = pd.read_csv(
        ABLATION_SUMMARY
    ).copy()

    variant_col = (
        "variant_id"
        if "variant_id" in ablation.columns
        else "variant"
    )

    ablation[variant_col] = (
        ablation[variant_col]
        .astype(str)
        .str.upper()
    )

    rows = []

    for variant in VARIANTS:
        group = ablation[
            ablation[variant_col] == variant
        ]

        if len(group) != 1:
            raise RuntimeError(
                f"{variant}在消融summary中应恰好1行"
            )

        row = group.iloc[0]

        rows.append(
            {
                "method": variant,
                "architecture": (
                    "heterogeneous seg+det"
                ),
                "coverage_mean": row[
                    "anomaly_coverage_mean"
                ],
                "coverage_std": row[
                    "anomaly_coverage_std"
                ],
                "selective_accuracy_mean": row[
                    "selective_accuracy_mean"
                ],
                "selective_accuracy_std": row[
                    "selective_accuracy_std"
                ],
                "accepted_errors_mean": row[
                    "accepted_errors_mean"
                ],
                "accepted_errors_std": row[
                    "accepted_errors_std"
                ],
                "broken_recall_mean": row[
                    "broken_recall_mean"
                ],
                "broken_recall_std": row[
                    "broken_recall_std"
                ],
                "foreign_recall_mean": row[
                    "foreign_recall_mean"
                ],
                "foreign_recall_std": row[
                    "foreign_recall_std"
                ],
                "bird_recall_mean": row[
                    "bird_recall_mean"
                ],
                "bird_recall_std": row[
                    "bird_recall_std"
                ],
                "normal_fpr_mean": row[
                    "normal_fpr_mean"
                ],
                "normal_fpr_std": row[
                    "normal_fpr_std"
                ],
                "combined_accuracy_mean": row[
                    "combined_automatic_accuracy_mean"
                ],
                "combined_accuracy_std": row[
                    "combined_automatic_accuracy_std"
                ],
            }
        )

    unified = pd.read_csv(
        A4_UNIFIED_TABLE
    ).copy()

    uni = unified[
        unified["method"].eq(
            "Unified-YOLOv8m-3class"
        )
    ]

    if len(uni) != 1:
        raise RuntimeError(
            "paper_ready_a4_vs_unified中找不到唯一Unified行"
        )

    row = uni.iloc[0]

    rows.append(
        {
            "method": "Unified-YOLOv8m-3class",
            "architecture": "single 3-class detector",
            "coverage_mean": row[
                "coverage_mean"
            ],
            "coverage_std": math.nan,
            "selective_accuracy_mean": row[
                "selective_accuracy_mean"
            ],
            "selective_accuracy_std": math.nan,
            "accepted_errors_mean": row[
                "accepted_errors_mean"
            ],
            "accepted_errors_std": math.nan,
            "broken_recall_mean": row[
                "broken_recall_mean"
            ],
            "broken_recall_std": math.nan,
            "foreign_recall_mean": row[
                "foreign_recall_mean"
            ],
            "foreign_recall_std": math.nan,
            "bird_recall_mean": row[
                "bird_recall_mean"
            ],
            "bird_recall_std": math.nan,
            "normal_fpr_mean": row[
                "normal_fpr_mean"
            ],
            "normal_fpr_std": math.nan,
            "combined_accuracy_mean": row[
                "combined_accuracy_mean"
            ],
            "combined_accuracy_std": math.nan,
        }
    )

    return pd.DataFrame(rows)


def build_paired_statistics_table() -> pd.DataFrame:
    require(PAIRED_STATS)

    paired = pd.read_csv(
        PAIRED_STATS
    )

    keep = [
        "metric",
        "n_clusters",
        "mean_delta",
        "ci95_low",
        "ci95_high",
        "signflip_p",
    ]

    return paired[keep].copy()


def build_efficiency_table(
    flops: pd.DataFrame,
) -> pd.DataFrame:
    require(EFFICIENCY_SUMMARY)

    efficiency = pd.read_csv(
        EFFICIENCY_SUMMARY
    ).copy()

    flops_by_role = {
        row["model_role"]: row
        for _, row in flops.iterrows()
    }

    seg_g = flops_by_role[
        "A4_hn_seg"
    ]["gflops"]
    det_g = flops_by_role[
        "A4_baseline_det"
    ]["gflops"]
    uni_g = flops_by_role[
        "Unified_YOLOv8m_3class"
    ]["gflops"]

    if np.isfinite(seg_g) and np.isfinite(det_g):
        a4_g = float(seg_g + det_g)
    else:
        a4_g = math.nan

    systems = {
        "A4_heterogeneous_sequential": a4_g,
        "A4_heterogeneous_ideal_parallel_lower_bound": a4_g,
        "Unified_YOLOv8m_3class": uni_g,
    }

    rows = []

    for system, gflops in systems.items():
        group = efficiency[
            efficiency["system"].eq(system)
        ]

        if len(group) != 1:
            raise RuntimeError(
                f"效率summary缺少{system}"
            )

        row = group.iloc[0]

        rows.append(
            {
                "system": system,
                "latency_ms_per_image_mean": row[
                    "latency_ms_per_image_mean"
                ],
                "latency_ms_per_image_std": row[
                    "latency_ms_per_image_std"
                ],
                "throughput_images_per_s_mean": row[
                    "throughput_images_per_s_mean"
                ],
                "throughput_images_per_s_std": row[
                    "throughput_images_per_s_std"
                ],
                "parameters_million": row[
                    "parameters_mean"
                ]
                / 1e6,
                "gflops": gflops,
                "peak_cuda_memory_mib_mean": row[
                    "peak_cuda_memory_mib_mean"
                ],
                "latency_interpretation": row[
                    "latency_interpretation"
                ],
            }
        )

    return pd.DataFrame(rows)


# ======================================================================================
# Figures
# ======================================================================================

def save_bar(
    labels: list[str],
    values: list[float],
    ylabel: str,
    title: str,
    filename: str,
    percent: bool = False,
) -> None:
    fig, ax = plt.subplots(
        figsize=(7.2, 5.0)
    )

    x = np.arange(len(labels))
    bars = ax.bar(
        x,
        values,
        width=0.66,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(
        axis="y",
        alpha=0.25,
    )

    for bar, value in zip(
        bars,
        values,
    ):
        if percent:
            text = f"{value * 100:.2f}%"
        else:
            text = f"{value:.3f}"

        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            bar.get_height(),
            text,
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(
        OUT / filename,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_ablation_figures(
    main: pd.DataFrame,
) -> None:
    ablation = main[
        main["method"].isin(VARIANTS)
    ].copy()

    labels = ablation["method"].tolist()

    save_bar(
        labels,
        ablation[
            "normal_fpr_mean"
        ].tolist(),
        ylabel="Normal FPR",
        title="Normal False-Positive Rate",
        filename="fig_ablation_normal_fpr.png",
        percent=True,
    )

    save_bar(
        labels,
        ablation[
            "combined_accuracy_mean"
        ].tolist(),
        ylabel="Combined Automatic Accuracy",
        title="Combined Automatic Accuracy",
        filename="fig_ablation_combined_accuracy.png",
        percent=True,
    )

    save_bar(
        labels,
        ablation[
            "selective_accuracy_mean"
        ].tolist(),
        ylabel="Selective Accuracy",
        title="Selective Accuracy",
        filename="fig_ablation_selective_accuracy.png",
        percent=True,
    )

    save_bar(
        labels,
        ablation[
            "coverage_mean"
        ].tolist(),
        ylabel="Anomaly Coverage",
        title="Anomaly Coverage",
        filename="fig_ablation_anomaly_coverage.png",
        percent=True,
    )


def plot_a4_vs_unified(
    main: pd.DataFrame,
) -> None:
    comparison = main[
        main["method"].isin(
            ["A4", "Unified-YOLOv8m-3class"]
        )
    ].copy()

    labels = comparison["method"].replace(
        {
            "Unified-YOLOv8m-3class": "Unified",
        }
    ).tolist()

    metrics = [
        (
            "coverage_mean",
            "Anomaly Coverage",
            "fig_a4_vs_unified_coverage.png",
        ),
        (
            "broken_recall_mean",
            "Broken-strand Recall",
            "fig_a4_vs_unified_broken_recall.png",
        ),
        (
            "normal_fpr_mean",
            "Normal FPR",
            "fig_a4_vs_unified_normal_fpr.png",
        ),
        (
            "combined_accuracy_mean",
            "Combined Automatic Accuracy",
            "fig_a4_vs_unified_combined_accuracy.png",
        ),
    ]

    for metric, ylabel, filename in metrics:
        save_bar(
            labels,
            comparison[metric].tolist(),
            ylabel=ylabel,
            title=f"A4 vs Unified: {ylabel}",
            filename=filename,
            percent=True,
        )


def plot_paired_deltas(
    paired: pd.DataFrame,
) -> None:
    labels = []
    means = []
    lower = []
    upper = []

    label_map = {
        "combined_accuracy_delta_a4_minus_unified": "Combined",
        "normal_fpr_delta_unified_minus_a4": "Normal FPR\n(Unified-A4)",
        "broken_recall_delta_a4_minus_unified": "Broken recall",
        "foreign_recall_delta_a4_minus_unified": "Foreign recall",
        "bird_recall_delta_a4_minus_unified": "Bird recall",
    }

    for _, row in paired.iterrows():
        metric = row["metric"]

        if metric not in label_map:
            continue

        labels.append(
            label_map[metric]
        )
        means.append(
            float(row["mean_delta"])
        )
        lower.append(
            float(row["mean_delta"])
            - float(row["ci95_low"])
        )
        upper.append(
            float(row["ci95_high"])
            - float(row["mean_delta"])
        )

    fig, ax = plt.subplots(
        figsize=(8.0, 5.2)
    )

    x = np.arange(len(labels))

    ax.errorbar(
        x,
        means,
        yerr=np.vstack(
            [lower, upper]
        ),
        fmt="o",
        capsize=5,
        linewidth=1.4,
    )

    ax.axhline(
        0.0,
        linewidth=1.0,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Paired Mean Difference")
    ax.set_title(
        "A4 vs Unified: Image-cluster Paired Effects"
    )
    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()
    fig.savefig(
        OUT / "fig_a4_vs_unified_paired_effects.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_risk_coverage() -> None:
    require(RISK_SUMMARY)

    risk = pd.read_csv(
        RISK_SUMMARY
    )

    for y_col, y_label, filename in [
        (
            "selective_accuracy_mean",
            "Selective Accuracy",
            "fig_risk_coverage_selective_accuracy.png",
        ),
        (
            "combined_automatic_accuracy_mean",
            "Combined Automatic Accuracy",
            "fig_risk_coverage_combined_accuracy.png",
        ),
        (
            "selective_risk_mean",
            "Selective Risk",
            "fig_risk_coverage_selective_risk.png",
        ),
    ]:
        fig, ax = plt.subplots(
            figsize=(7.2, 5.0)
        )

        for variant in ["A3", "A4", "A7"]:
            group = risk[
                risk["variant_id"].eq(
                    variant
                )
            ].sort_values(
                "anomaly_coverage_mean"
            )

            if group.empty:
                continue

            ax.plot(
                group[
                    "anomaly_coverage_mean"
                ],
                group[y_col],
                linewidth=1.7,
                label=variant,
            )

        ax.set_xlabel(
            "Anomaly Coverage"
        )
        ax.set_ylabel(y_label)
        ax.set_title(
            f"Risk–Coverage: {y_label}"
        )
        ax.grid(
            True,
            alpha=0.25,
        )
        ax.legend(
            frameon=False,
        )

        fig.tight_layout()
        fig.savefig(
            OUT / filename,
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)


def plot_efficiency(
    efficiency: pd.DataFrame,
) -> None:
    subset = efficiency[
        efficiency["system"].isin(
            [
                "A4_heterogeneous_sequential",
                "Unified_YOLOv8m_3class",
            ]
        )
    ].copy()

    subset["label"] = subset[
        "system"
    ].replace(
        {
            "A4_heterogeneous_sequential": "A4",
            "Unified_YOLOv8m_3class": "Unified",
        }
    )

    save_bar(
        subset["label"].tolist(),
        subset[
            "latency_ms_per_image_mean"
        ].tolist(),
        ylabel="Latency (ms/image)",
        title="Inference Latency",
        filename="fig_efficiency_latency.png",
        percent=False,
    )

    save_bar(
        subset["label"].tolist(),
        subset[
            "parameters_million"
        ].tolist(),
        ylabel="Parameters (M)",
        title="Model Parameters",
        filename="fig_efficiency_parameters.png",
        percent=False,
    )

    if np.isfinite(
        subset["gflops"]
    ).all():
        save_bar(
            subset["label"].tolist(),
            subset[
                "gflops"
            ].tolist(),
            ylabel="GFLOPs",
            title="Computational Complexity",
            filename="fig_efficiency_gflops.png",
            percent=False,
        )


# ======================================================================================
# Main
# ======================================================================================

def main() -> None:
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 118)
    print(
        "Stage 11C-1 最终论文图表 + GFLOPs修复"
    )
    print("=" * 118)
    print(f"脚本版本：{VERSION}")
    print(f"输出目录：{OUT}")
    print(
        "说明：不训练、不重新推理固定201张，"
        "仅整理已完成实验并恢复模型GFLOPs。"
    )

    for path in [
        ABLATION_SUMMARY,
        RISK_SUMMARY,
        PAIRED_STATS,
        EFFICIENCY_SUMMARY,
        A4_UNIFIED_TABLE,
        WEIGHT_MANIFEST,
    ]:
        require(path)

    flops = recover_flops()
    flops.to_csv(
        OUT / "model_flops_recovered.csv",
        index=False,
        encoding="utf-8-sig",
    )

    main_table = build_main_system_table()
    main_table.to_csv(
        OUT / "table_main_system_performance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    paired_table = build_paired_statistics_table()
    paired_table.to_csv(
        OUT / "table_a4_vs_unified_paired_statistics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    efficiency = build_efficiency_table(
        flops
    )
    efficiency.to_csv(
        OUT / "table_efficiency.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plot_ablation_figures(
        main_table
    )
    plot_a4_vs_unified(
        main_table
    )
    plot_paired_deltas(
        paired_table
    )
    plot_risk_coverage()
    plot_efficiency(
        efficiency
    )

    a4 = main_table[
        main_table["method"].eq("A4")
    ].iloc[0]
    unified = main_table[
        main_table["method"].eq(
            "Unified-YOLOv8m-3class"
        )
    ].iloc[0]

    seq_eff = efficiency[
        efficiency["system"].eq(
            "A4_heterogeneous_sequential"
        )
    ].iloc[0]
    uni_eff = efficiency[
        efficiency["system"].eq(
            "Unified_YOLOv8m_3class"
        )
    ].iloc[0]

    summary = {
        "version": VERSION,
        "a4_vs_unified": {
            "combined_accuracy_delta": float(
                a4["combined_accuracy_mean"]
                - unified["combined_accuracy_mean"]
            ),
            "broken_recall_delta": float(
                a4["broken_recall_mean"]
                - unified["broken_recall_mean"]
            ),
            "coverage_delta": float(
                a4["coverage_mean"]
                - unified["coverage_mean"]
            ),
            "normal_fpr_delta_a4_minus_unified": float(
                a4["normal_fpr_mean"]
                - unified["normal_fpr_mean"]
            ),
            "latency_ratio_a4_over_unified": float(
                seq_eff[
                    "latency_ms_per_image_mean"
                ]
                / uni_eff[
                    "latency_ms_per_image_mean"
                ]
            ),
            "parameter_ratio_a4_over_unified": float(
                seq_eff[
                    "parameters_million"
                ]
                / uni_eff[
                    "parameters_million"
                ]
            ),
        },
        "flops_recovery": flops.to_dict(
            orient="records"
        ),
        "paper_outputs": [
            "table_main_system_performance.csv",
            "table_a4_vs_unified_paired_statistics.csv",
            "table_efficiency.csv",
            "fig_ablation_normal_fpr.png",
            "fig_ablation_combined_accuracy.png",
            "fig_ablation_selective_accuracy.png",
            "fig_ablation_anomaly_coverage.png",
            "fig_a4_vs_unified_coverage.png",
            "fig_a4_vs_unified_broken_recall.png",
            "fig_a4_vs_unified_normal_fpr.png",
            "fig_a4_vs_unified_combined_accuracy.png",
            "fig_a4_vs_unified_paired_effects.png",
            "fig_risk_coverage_selective_accuracy.png",
            "fig_risk_coverage_combined_accuracy.png",
            "fig_risk_coverage_selective_risk.png",
            "fig_efficiency_latency.png",
            "fig_efficiency_parameters.png",
            "fig_efficiency_gflops.png",
        ],
    }

    write_json(
        OUT / "stage11c1_summary.json",
        summary,
    )

    print("\n" + "=" * 118)
    print("Stage 11C-1 核心结果")
    print("=" * 118)

    print(
        f"A4-Unified Combined Δ = "
        f"{summary['a4_vs_unified']['combined_accuracy_delta']:.6f}"
    )
    print(
        f"A4-Unified Broken Recall Δ = "
        f"{summary['a4_vs_unified']['broken_recall_delta']:.6f}"
    )
    print(
        f"A4-Unified Coverage Δ = "
        f"{summary['a4_vs_unified']['coverage_delta']:.6f}"
    )
    print(
        f"A4/Unified latency ratio = "
        f"{summary['a4_vs_unified']['latency_ratio_a4_over_unified']:.3f}x"
    )
    print(
        f"A4/Unified parameter ratio = "
        f"{summary['a4_vs_unified']['parameter_ratio_a4_over_unified']:.3f}x"
    )

    print("\nGFLOPs恢复：")
    print(
        flops[
            [
                "model_role",
                "imgsz",
                "parameters",
                "gflops",
                "flops_method",
            ]
        ].to_string(
            index=False
        )
    )

    print("\n效率表：")
    print(
        efficiency.to_string(
            index=False
        )
    )

    print("\n结果目录：", OUT)


if __name__ == "__main__":
    main()
