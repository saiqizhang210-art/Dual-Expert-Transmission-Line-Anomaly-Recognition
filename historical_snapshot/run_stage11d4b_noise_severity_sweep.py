from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


VERSION = "stage11d4b_noise_severity_sweep_v1_20260810"

ROOT = Path("/root/autodl-tmp")
BASE_SCRIPT = ROOT / "run_stage11d4_corruption_robustness.py"

OUT = (
    ROOT
    / "runs"
    / "stage11d4b_noise_severity_sweep"
)
TMP_ROOT = OUT / "_temporary_noise_images"

SIGMAS = [
    0.0,
    4.0,
    8.0,
    12.0,
    16.0,
    20.0,
    24.0,
    28.0,
]

SEEDS = [42, 43, 44]

BOOTSTRAP_REPS = int(
    os.getenv(
        "BOOTSTRAP_REPS",
        "20000",
    )
)
SIGNFLIP_REPS = int(
    os.getenv(
        "SIGNFLIP_REPS",
        "20000",
    )
)
STATS_SEED = int(
    os.getenv(
        "STATS_SEED",
        "20260810",
    )
)

KEEP_NOISE_IMAGES = int(
    os.getenv(
        "KEEP_NOISE_IMAGES",
        "0",
    )
)


def load_base_module():
    if not BASE_SCRIPT.is_file():
        raise FileNotFoundError(
            "Stage11D4 base script not found: "
            f"{BASE_SCRIPT}\n"
            "Please keep the already-run D4 script at this path."
        )

    spec = importlib.util.spec_from_file_location(
        "stage11d4_base",
        BASE_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import {BASE_SCRIPT}"
        )

    module = importlib.util.module_from_spec(
        spec
    )
    spec.loader.exec_module(
        module
    )

    return module


def condition_name(
    sigma: float,
) -> str:
    return (
        f"noise_sigma_{int(round(sigma)):02d}"
    )


def build_conditions() -> list[
    dict[str, Any]
]:
    return [
        {
            "name": condition_name(
                sigma
            ),
            "family": "noise",
            "severity": sigma,
            "sigma": sigma,
        }
        for sigma in SIGMAS
    ]


def prepare_noise_images(
    base,
    fixed: pd.DataFrame,
    sigma: float,
) -> tuple[
    list[str],
    Path | None,
]:
    # sigma=0 uses original images exactly.
    if sigma == 0:
        return (
            fixed[
                "image_path"
            ]
            .astype(str)
            .tolist(),
            None,
        )

    name = condition_name(
        sigma
    )

    condition_dir = (
        TMP_ROOT / name
    )

    condition_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = []

    for index, row in fixed.iterrows():
        src = Path(
            str(
                row["image_path"]
            )
        )

        bgr = cv2.imread(
            str(src),
            cv2.IMREAD_COLOR,
        )

        if bgr is None:
            raise RuntimeError(
                f"Cannot read: {src}"
            )

        rng = base.deterministic_rng(
            str(src),
            name,
        )

        noise = rng.normal(
            0.0,
            sigma,
            size=bgr.shape,
        )

        noisy = np.clip(
            bgr.astype(
                np.float32
            )
            + noise,
            0,
            255,
        ).astype(
            np.uint8
        )

        # PNG avoids an extra JPEG-compression confound.
        dst = (
            condition_dir
            / f"{index:03d}_{src.stem}.png"
        )

        ok = cv2.imwrite(
            str(dst),
            noisy,
        )

        if not ok:
            raise RuntimeError(
                f"Cannot write: {dst}"
            )

        output.append(
            str(dst)
        )

    return (
        output,
        condition_dir,
    )


def add_predictions(
    base,
    scores: pd.DataFrame,
) -> pd.DataFrame:
    frame = scores.copy()

    frame[
        "prediction_name"
    ] = [
        base.winner(
            row.score_broken,
            row.score_foreign,
            row.score_bird,
        )
        for row in frame.itertuples()
    ]

    return frame


def combined_success(
    frame: pd.DataFrame,
) -> np.ndarray:
    gt = frame[
        "gt_name"
    ].to_numpy(
        dtype=object
    )
    pred = frame[
        "prediction_name"
    ].to_numpy(
        dtype=object
    )

    normal = gt == "normal"

    success = np.zeros(
        len(frame),
        dtype=float,
    )

    success[normal] = (
        pred[normal]
        == "review"
    ).astype(float)

    success[~normal] = (
        pred[~normal]
        == gt[~normal]
    ).astype(float)

    return success


def metric_indicator(
    frame: pd.DataFrame,
    metric: str,
) -> tuple[
    np.ndarray,
    np.ndarray,
]:
    gt = frame[
        "gt_name"
    ].to_numpy(
        dtype=object
    )
    pred = frame[
        "prediction_name"
    ].to_numpy(
        dtype=object
    )

    if metric == "combined_accuracy":
        return (
            np.ones(
                len(frame),
                dtype=bool,
            ),
            combined_success(
                frame
            ),
        )

    if metric == "broken_recall":
        mask = gt == "broken"

        return (
            mask,
            (
                pred
                == "broken"
            ).astype(float),
        )

    if metric == "normal_fpr":
        mask = gt == "normal"

        return (
            mask,
            (
                pred
                != "review"
            ).astype(float),
        )

    if metric == "anomaly_coverage":
        mask = gt != "normal"

        return (
            mask,
            (
                pred
                != "review"
            ).astype(float),
        )

    raise ValueError(
        metric
    )


def bootstrap_ci(
    values: np.ndarray,
    rng: np.random.Generator,
) -> tuple[
    float,
    float,
]:
    values = np.asarray(
        values,
        dtype=float,
    )
    values = values[
        np.isfinite(values)
    ]

    n = len(values)

    if n == 0:
        return (
            math.nan,
            math.nan,
        )

    samples = np.empty(
        BOOTSTRAP_REPS,
        dtype=float,
    )

    for i in range(
        BOOTSTRAP_REPS
    ):
        ids = rng.integers(
            0,
            n,
            size=n,
        )

        samples[i] = float(
            values[ids].mean()
        )

    lo, hi = np.quantile(
        samples,
        [
            0.025,
            0.975,
        ],
    )

    return (
        float(lo),
        float(hi),
    )


def signflip_p(
    values: np.ndarray,
    rng: np.random.Generator,
) -> float:
    values = np.asarray(
        values,
        dtype=float,
    )
    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return math.nan

    if np.allclose(
        values,
        0.0,
    ):
        return 1.0

    observed = abs(
        float(
            values.mean()
        )
    )

    extreme = 0

    for _ in range(
        SIGNFLIP_REPS
    ):
        signs = rng.choice(
            np.array(
                [-1.0, 1.0]
            ),
            size=len(values),
            replace=True,
        )

        statistic = abs(
            float(
                np.mean(
                    values
                    * signs
                )
            )
        )

        if (
            statistic
            >= observed
            - 1e-15
        ):
            extreme += 1

    return (
        extreme + 1
    ) / (
        SIGNFLIP_REPS + 1
    )


def paired_image_cluster_stats(
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    metrics = [
        "combined_accuracy",
        "broken_recall",
        "normal_fpr",
        "anomaly_coverage",
    ]

    rows = []

    for sigma_index, sigma in enumerate(
        SIGMAS
    ):
        name = condition_name(
            sigma
        )

        subset = predictions[
            predictions[
                "condition"
            ].eq(name)
        ].copy()

        a4 = subset[
            subset[
                "method"
            ].eq("A4")
        ].copy()

        y8 = subset[
            subset[
                "method"
            ].eq(
                "FullyTrained-YOLOv8m"
            )
        ].copy()

        keys = [
            "seed",
            "image_path",
            "gt_name",
        ]

        a4 = a4.sort_values(
            keys
        ).reset_index(
            drop=True
        )
        y8 = y8.sort_values(
            keys
        ).reset_index(
            drop=True
        )

        if not a4[
            keys
        ].equals(
            y8[
                keys
            ]
        ):
            raise RuntimeError(
                f"Pairing mismatch at sigma={sigma}"
            )

        for metric_index, metric in enumerate(
            metrics
        ):
            mask_a4, value_a4 = (
                metric_indicator(
                    a4,
                    metric,
                )
            )
            mask_y8, value_y8 = (
                metric_indicator(
                    y8,
                    metric,
                )
            )

            if not np.array_equal(
                mask_a4,
                mask_y8,
            ):
                raise RuntimeError(
                    f"{metric}: mask mismatch"
                )

            paired = a4[
                [
                    "seed",
                    "image_path",
                    "gt_name",
                ]
            ].copy()

            paired[
                "use"
            ] = mask_a4
            paired[
                "a4_value"
            ] = value_a4
            paired[
                "y8_value"
            ] = value_y8
            paired[
                "delta_a4_minus_y8"
            ] = (
                value_a4
                - value_y8
            )

            paired = paired[
                paired["use"]
            ].copy()

            # Same image is evaluated under 3 final-stage seeds.
            # Cluster by image so seed repeats are not treated
            # as independent observations.
            clustered = (
                paired.groupby(
                    [
                        "image_path",
                        "gt_name",
                    ],
                    as_index=False,
                )[
                    [
                        "a4_value",
                        "y8_value",
                        "delta_a4_minus_y8",
                    ]
                ]
                .mean()
            )

            delta = clustered[
                "delta_a4_minus_y8"
            ].to_numpy(
                dtype=float
            )

            rng_boot = (
                np.random.default_rng(
                    STATS_SEED
                    + sigma_index
                    * 1000
                    + metric_index
                    * 10
                    + 1
                )
            )

            rng_perm = (
                np.random.default_rng(
                    STATS_SEED
                    + sigma_index
                    * 1000
                    + metric_index
                    * 10
                    + 2
                )
            )

            ci_low, ci_high = (
                bootstrap_ci(
                    delta,
                    rng_boot,
                )
            )

            p = signflip_p(
                delta,
                rng_perm,
            )

            rows.append(
                {
                    "sigma": sigma,
                    "condition": name,
                    "metric": metric,
                    "direction": (
                        "A4-FullyTrained-YOLOv8m"
                    ),
                    "n_image_clusters": int(
                        len(clustered)
                    ),
                    "a4_mean": float(
                        clustered[
                            "a4_value"
                        ].mean()
                    ),
                    "y8_mean": float(
                        clustered[
                            "y8_value"
                        ].mean()
                    ),
                    "mean_delta": float(
                        delta.mean()
                    ),
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "signflip_p": p,
                }
            )

    return pd.DataFrame(
        rows
    )


def make_gap_table(
    summary: pd.DataFrame,
) -> pd.DataFrame:
    metrics = [
        "combined_automatic_accuracy_mean",
        "anomaly_coverage_mean",
        "selective_accuracy_mean",
        "broken_recall_mean",
        "normal_fpr_mean",
    ]

    rows = []

    for sigma in SIGMAS:
        name = condition_name(
            sigma
        )

        subset = summary[
            summary[
                "condition"
            ].eq(name)
        ]

        a4 = subset[
            subset[
                "method"
            ].eq("A4")
        ].iloc[0]

        y8 = subset[
            subset[
                "method"
            ].eq(
                "FullyTrained-YOLOv8m"
            )
        ].iloc[0]

        row = {
            "sigma": sigma,
            "condition": name,
        }

        for metric in metrics:
            row[
                f"A4_{metric}"
            ] = float(
                a4[metric]
            )
            row[
                f"Y8_{metric}"
            ] = float(
                y8[metric]
            )
            row[
                f"gap_A4_minus_Y8_{metric}"
            ] = float(
                a4[metric]
                - y8[metric]
            )

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


def degradation_vs_clean(
    summary: pd.DataFrame,
) -> pd.DataFrame:
    metrics = [
        "combined_automatic_accuracy_mean",
        "broken_recall_mean",
        "normal_fpr_mean",
        "anomaly_coverage_mean",
    ]

    rows = []

    for method, group in summary.groupby(
        "method"
    ):
        clean = group[
            group[
                "condition"
            ].eq(
                condition_name(
                    0.0
                )
            )
        ].iloc[0]

        for _, row in group.iterrows():
            output = {
                "method": method,
                "sigma": float(
                    row["severity"]
                ),
                "condition": row[
                    "condition"
                ],
            }

            for metric in metrics:
                current = float(
                    row[metric]
                )
                baseline = float(
                    clean[metric]
                )

                output[
                    metric
                ] = current
                output[
                    f"delta_vs_sigma0_{metric}"
                ] = (
                    current
                    - baseline
                )

            rows.append(
                output
            )

    return pd.DataFrame(
        rows
    )


def linear_crossings(
    gap: pd.DataFrame,
    column: str,
) -> list[float]:
    frame = gap.sort_values(
        "sigma"
    )

    x = frame[
        "sigma"
    ].to_numpy(
        dtype=float
    )
    y = frame[
        column
    ].to_numpy(
        dtype=float
    )

    crossings = []

    for i in range(
        len(x) - 1
    ):
        x1, x2 = (
            x[i],
            x[i + 1],
        )
        y1, y2 = (
            y[i],
            y[i + 1],
        )

        if y1 == 0:
            crossings.append(
                float(x1)
            )
            continue

        if (
            y1 * y2 < 0
            and y2 != y1
        ):
            xc = (
                x1
                + (
                    0.0 - y1
                )
                * (
                    x2 - x1
                )
                / (
                    y2 - y1
                )
            )

            crossings.append(
                float(xc)
            )

    return crossings


def plot_curve(
    summary: pd.DataFrame,
    metric: str,
    ylabel: str,
    filename: str,
) -> None:
    fig, ax = plt.subplots(
        figsize=(7.0, 4.8)
    )

    for method in [
        "A4",
        "FullyTrained-YOLOv8m",
    ]:
        group = (
            summary[
                summary[
                    "method"
                ].eq(method)
            ]
            .sort_values(
                "severity"
            )
        )

        ax.plot(
            group["severity"],
            group[metric],
            marker="o",
            linewidth=2.0,
            label=method,
        )

    ax.set_xlabel(
        "Gaussian noise standard deviation σ"
    )
    ax.set_ylabel(
        ylabel
    )
    ax.set_xticks(
        SIGMAS
    )
    ax.grid(
        alpha=0.25
    )
    ax.legend(
        frameon=False
    )

    fig.tight_layout()

    fig.savefig(
        OUT / filename,
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        OUT
        / filename.replace(
            ".png",
            ".pdf",
        ),
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_gap(
    gap: pd.DataFrame,
) -> None:
    fig, ax = plt.subplots(
        figsize=(7.0, 4.8)
    )

    column = (
        "gap_A4_minus_Y8_"
        "combined_automatic_accuracy_mean"
    )

    ax.plot(
        gap["sigma"],
        gap[column],
        marker="o",
        linewidth=2.0,
    )

    ax.axhline(
        0.0,
        linewidth=1.0,
    )

    ax.set_xlabel(
        "Gaussian noise standard deviation σ"
    )
    ax.set_ylabel(
        "Combined accuracy gap (A4 − Fully-trained YOLOv8m)"
    )
    ax.set_xticks(
        SIGMAS
    )
    ax.grid(
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(
        OUT
        / "fig_d4b_combined_gap_a4_minus_y8.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        OUT
        / "fig_d4b_combined_gap_a4_minus_y8.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


def main() -> None:
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    base = load_base_module()

    # Reuse D4's exact model discovery, fixed201 loading,
    # prediction policy and metric definitions.
    base.OUT = OUT
    base.TMP_ROOT = TMP_ROOT
    base.CONDITIONS = build_conditions()
    base.REUSE_CACHE = int(
        os.getenv(
            "REUSE_CACHE",
            str(
                base.REUSE_CACHE
            ),
        )
    )

    fixed = base.load_fixed201()

    model_audit = []

    for seed in SEEDS:
        a4_seg = base.discover_a4_seg(
            seed
        )
        a4_det = base.a4_det_weight(
            seed
        )
        fully = (
            base.discover_fully_trained_y8(
                seed
            )
        )

        model_audit.append(
            {
                "seed": seed,
                "a4_seg": str(
                    a4_seg
                ),
                "a4_det": str(
                    a4_det
                ),
                "fully_y8": str(
                    fully
                ),
            }
        )

    pd.DataFrame(
        model_audit
    ).to_csv(
        OUT
        / "model_path_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    score_frames = []

    for sigma in SIGMAS:
        name = condition_name(
            sigma
        )

        print(
            "\n"
            + "=" * 110
        )
        print(
            f"GAUSSIAN NOISE σ={sigma:g}"
        )
        print(
            "=" * 110
        )

        paths, temp_dir = (
            prepare_noise_images(
                base,
                fixed,
                sigma,
            )
        )

        for seed in SEEDS:
            print(
                f"[A4] sigma={sigma:g} seed={seed}"
            )

            score_frames.append(
                base.infer_a4(
                    seed,
                    paths,
                    fixed,
                    name,
                )
            )

            print(
                "[FullyTrained-YOLOv8m] "
                f"sigma={sigma:g} seed={seed}"
            )

            score_frames.append(
                base.infer_unified(
                    seed,
                    paths,
                    fixed,
                    name,
                )
            )

        if (
            temp_dir is not None
            and not KEEP_NOISE_IMAGES
        ):
            shutil.rmtree(
                temp_dir,
                ignore_errors=True,
            )

    scores = pd.concat(
        score_frames,
        ignore_index=True,
    )

    scores.to_csv(
        OUT
        / "noise_branch_scores_all.csv",
        index=False,
        encoding="utf-8-sig",
    )

    predictions = add_predictions(
        base,
        scores,
    )

    predictions.to_csv(
        OUT
        / "noise_predictions_all.csv",
        index=False,
        encoding="utf-8-sig",
    )

    per_seed = base.evaluate_all(
        scores
    )

    summary = base.summary_mean_std(
        per_seed
    )

    per_seed.to_csv(
        OUT
        / "noise_metrics_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary.to_csv(
        OUT
        / "noise_metrics_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    degradation = degradation_vs_clean(
        summary
    )

    degradation.to_csv(
        OUT
        / "noise_degradation_vs_sigma0.csv",
        index=False,
        encoding="utf-8-sig",
    )

    gap = make_gap_table(
        summary
    )

    gap.to_csv(
        OUT
        / "noise_a4_vs_fully_y8_gap.csv",
        index=False,
        encoding="utf-8-sig",
    )

    paired = paired_image_cluster_stats(
        predictions
    )

    paired.to_csv(
        OUT
        / "noise_paired_image_cluster_statistics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    combined_gap_col = (
        "gap_A4_minus_Y8_"
        "combined_automatic_accuracy_mean"
    )

    broken_gap_col = (
        "gap_A4_minus_Y8_"
        "broken_recall_mean"
    )

    crossings = {
        "combined_accuracy_linear_crossings_sigma": (
            linear_crossings(
                gap,
                combined_gap_col,
            )
        ),
        "broken_recall_linear_crossings_sigma": (
            linear_crossings(
                gap,
                broken_gap_col,
            )
        ),
    }

    (
        OUT
        / "noise_crossover_audit.json"
    ).write_text(
        json.dumps(
            crossings,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    plot_curve(
        summary,
        "combined_automatic_accuracy_mean",
        "Combined automatic accuracy",
        "fig_d4b_noise_combined_accuracy.png",
    )

    plot_curve(
        summary,
        "broken_recall_mean",
        "Broken-strand recall",
        "fig_d4b_noise_broken_recall.png",
    )

    plot_curve(
        summary,
        "normal_fpr_mean",
        "Normal false-positive rate",
        "fig_d4b_noise_normal_fpr.png",
    )

    plot_curve(
        summary,
        "anomaly_coverage_mean",
        "Anomaly coverage",
        "fig_d4b_noise_coverage.png",
    )

    plot_gap(
        gap
    )

    metadata = {
        "version": VERSION,
        "experiment": (
            "Gaussian-noise severity sweep: "
            "A4 vs fully-trained Unified YOLOv8m"
        ),
        "sigmas": SIGMAS,
        "image_encoding": (
            "sigma=0 uses original images; "
            "sigma>0 corrupted copies are saved as lossless PNG "
            "during inference to avoid extra JPEG confounding"
        ),
        "fixed_thresholds": {
            "broken": base.TAU_B,
            "foreign": base.TAU_F,
            "bird": base.TAU_N,
        },
        "winner_rule": (
            "raw maximum confidence among classes "
            "passing the fixed class-specific thresholds"
        ),
        "important_interpretation": [
            (
                "No model retraining and no threshold retuning "
                "are performed."
            ),
            (
                "The same deterministic noisy image is shared "
                "by both methods and all seeds at a given sigma."
            ),
            (
                "Primary evidence is the full severity-response curve, "
                "degradation from sigma=0, and the A4-minus-Unified gap."
            ),
            (
                "Any interpolated crossover is descriptive only; "
                "it is not a newly tuned operating point."
            ),
        ],
    }

    (
        OUT
        / "stage11d4b_metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n"
        + "=" * 118
    )
    print(
        "NOISE SEVERITY SUMMARY"
    )
    print(
        "=" * 118
    )

    print(
        summary[
            [
                "method",
                "severity",
                "combined_automatic_accuracy_mean",
                "anomaly_coverage_mean",
                "selective_accuracy_mean",
                "broken_recall_mean",
                "foreign_recall_mean",
                "bird_recall_mean",
                "normal_fpr_mean",
            ]
        ]
        .sort_values(
            [
                "severity",
                "method",
            ]
        )
        .to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 118
    )
    print(
        "A4 MINUS FULLY-TRAINED YOLOv8m"
    )
    print(
        "=" * 118
    )

    print(
        gap[
            [
                "sigma",
                combined_gap_col,
                broken_gap_col,
                (
                    "gap_A4_minus_Y8_"
                    "normal_fpr_mean"
                ),
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 118
    )
    print(
        "PAIRED IMAGE-CLUSTER STATISTICS"
    )
    print(
        "=" * 118
    )

    print(
        paired.to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 118
    )
    print(
        "DESCRIPTIVE CROSSOVER AUDIT"
    )
    print(
        "=" * 118
    )
    print(
        json.dumps(
            crossings,
            ensure_ascii=False,
            indent=2,
        )
    )

    print(
        "\nResults:",
        OUT,
    )


if __name__ == "__main__":
    main()
