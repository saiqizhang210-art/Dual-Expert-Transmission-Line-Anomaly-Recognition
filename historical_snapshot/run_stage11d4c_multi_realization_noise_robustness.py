from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import shutil
from itertools import product
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


VERSION = "stage11d4c_multi_realization_noise_robustness_v1_20260816"

ROOT = Path("/root/autodl-tmp")
BASE_SCRIPT = ROOT / "run_stage11d4_corruption_robustness.py"
OUT = ROOT / "runs" / "stage11d4c_multi_realization_noise_robustness"
TMP = OUT / "_tmp_noise"

SEEDS = [42, 43, 44]
SIGMAS = [8.0, 16.0, 20.0, 24.0]
REALIZATIONS = [1, 2, 3, 4, 5]

REUSE_CACHE = int(os.getenv("REUSE_CACHE", "1"))
KEEP_NOISE_IMAGES = int(os.getenv("KEEP_NOISE_IMAGES", "0"))
BOOTSTRAP_REPS = int(os.getenv("BOOTSTRAP_REPS", "20000"))
SIGNFLIP_REPS = int(os.getenv("SIGNFLIP_REPS", "20000"))
STATS_SEED = int(os.getenv("STATS_SEED", "20260816"))


def load_base():
    if not BASE_SCRIPT.is_file():
        raise FileNotFoundError(BASE_SCRIPT)

    spec = importlib.util.spec_from_file_location(
        "stage11d4_base",
        BASE_SCRIPT,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {BASE_SCRIPT}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cond_name(sigma: float, realization: int) -> str:
    return f"noise_sigma_{int(round(sigma)):02d}_r{realization:02d}"


def rng_for(image_path: str, sigma: float, realization: int):
    token = (
        f"{image_path}|sigma={sigma:.6f}|"
        f"realization={realization}|stage11d4c"
    ).encode("utf-8")
    digest = hashlib.sha256(token).digest()
    seed = int.from_bytes(digest[:8], "little", signed=False)
    return np.random.default_rng(seed)


def make_noise_images(
    fixed: pd.DataFrame,
    sigma: float,
    realization: int,
) -> tuple[list[str], Path]:
    name = cond_name(sigma, realization)
    out_dir = TMP / name
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = []

    for idx, row in fixed.iterrows():
        src = Path(str(row["image_path"]))
        img = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Cannot read {src}")

        rng = rng_for(str(src), sigma, realization)
        noise = rng.normal(0.0, sigma, size=img.shape)

        noisy = np.clip(
            img.astype(np.float32) + noise,
            0,
            255,
        ).astype(np.uint8)

        dst = out_dir / f"{idx:03d}_{src.stem}.png"
        if not cv2.imwrite(str(dst), noisy):
            raise RuntimeError(f"Cannot write {dst}")

        paths.append(str(dst))

    return paths, out_dir


def add_meta(
    frame: pd.DataFrame,
    sigma: float,
    realization: int,
) -> pd.DataFrame:
    out = frame.copy()
    out["sigma"] = float(sigma)
    out["realization"] = int(realization)
    return out


def add_predictions(base, frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["prediction_name"] = [
        base.winner(
            row.score_broken,
            row.score_foreign,
            row.score_bird,
        )
        for row in out.itertuples()
    ]
    return out


def eval_per_seed(base, scores: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for (method, sigma, realization, seed), group in scores.groupby(
        ["method", "sigma", "realization", "seed"],
        sort=True,
    ):
        row = {
            "method": method,
            "sigma": float(sigma),
            "realization": int(realization),
            "seed": int(seed),
        }
        row.update(base.evaluate(group))
        rows.append(row)

    return pd.DataFrame(rows)


def realization_means(per_seed: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "anomaly_coverage",
        "selective_accuracy",
        "accepted_errors",
        "broken_recall",
        "foreign_recall",
        "bird_recall",
        "macro_recall",
        "normal_fpr",
        "combined_automatic_accuracy",
    ]

    rows = []

    for (method, sigma, realization), group in per_seed.groupby(
        ["method", "sigma", "realization"],
        sort=True,
    ):
        row = {
            "method": method,
            "sigma": float(sigma),
            "realization": int(realization),
            "n_model_seeds": int(group["seed"].nunique()),
        }

        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1))

        rows.append(row)

    return pd.DataFrame(rows)


def across_realizations(realization_df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "anomaly_coverage_mean",
        "selective_accuracy_mean",
        "accepted_errors_mean",
        "broken_recall_mean",
        "foreign_recall_mean",
        "bird_recall_mean",
        "macro_recall_mean",
        "normal_fpr_mean",
        "combined_automatic_accuracy_mean",
    ]

    rows = []

    for (method, sigma), group in realization_df.groupby(
        ["method", "sigma"],
        sort=True,
    ):
        row = {
            "method": method,
            "sigma": float(sigma),
            "n_realizations": int(group["realization"].nunique()),
        }

        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce")
            short = metric.removesuffix("_mean")
            row[f"{short}_mean"] = float(values.mean())
            row[f"{short}_std_across_realizations"] = float(
                values.std(ddof=1)
            )
            row[f"{short}_min_across_realizations"] = float(
                values.min()
            )
            row[f"{short}_max_across_realizations"] = float(
                values.max()
            )

        rows.append(row)

    return pd.DataFrame(rows)


def gap_per_realization(realization_df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "combined_automatic_accuracy",
        "broken_recall",
        "normal_fpr",
        "anomaly_coverage",
        "selective_accuracy",
    ]

    rows = []

    for sigma, realization in product(SIGMAS, REALIZATIONS):
        subset = realization_df[
            realization_df["sigma"].eq(sigma)
            & realization_df["realization"].eq(realization)
        ]

        a4 = subset[subset["method"].eq("A4")]
        y8 = subset[
            subset["method"].eq("FullyTrained-YOLOv8m")
        ]

        if len(a4) != 1 or len(y8) != 1:
            raise RuntimeError(
                f"Pairing failed sigma={sigma}, r={realization}"
            )

        a4 = a4.iloc[0]
        y8 = y8.iloc[0]

        row = {
            "sigma": float(sigma),
            "realization": int(realization),
        }

        for metric in metrics:
            col = f"{metric}_mean"
            av = float(a4[col])
            yv = float(y8[col])

            row[f"A4_{metric}"] = av
            row[f"Y8_{metric}"] = yv
            row[f"gap_A4_minus_Y8_{metric}"] = av - yv

        rows.append(row)

    return pd.DataFrame(rows)


def bootstrap_ci(values: np.ndarray, seed: int) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return math.nan, math.nan

    rng = np.random.default_rng(seed)
    means = np.empty(BOOTSTRAP_REPS, dtype=float)

    for i in range(BOOTSTRAP_REPS):
        ids = rng.integers(0, len(values), size=len(values))
        means[i] = float(values[ids].mean())

    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def exact_signflip(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    n = len(values)
    if n == 0:
        return math.nan

    if np.allclose(values, 0):
        return 1.0

    observed = abs(float(values.mean()))
    extreme = 0
    total = 2 ** n

    for mask in range(total):
        signs = np.ones(n, dtype=float)

        for i in range(n):
            if (mask >> i) & 1:
                signs[i] = -1.0

        statistic = abs(float(np.mean(values * signs)))

        if statistic >= observed - 1e-15:
            extreme += 1

    return extreme / total


def summarize_gaps(gap: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "combined_automatic_accuracy",
        "broken_recall",
        "normal_fpr",
        "anomaly_coverage",
        "selective_accuracy",
    ]

    rows = []

    for si, sigma in enumerate(SIGMAS):
        subset = gap[gap["sigma"].eq(sigma)]

        for mi, metric in enumerate(metrics):
            col = f"gap_A4_minus_Y8_{metric}"
            values = subset[col].to_numpy(dtype=float)

            lo, hi = bootstrap_ci(
                values,
                STATS_SEED + si * 100 + mi,
            )

            rows.append(
                {
                    "sigma": float(sigma),
                    "metric": metric,
                    "n_realizations": len(values),
                    "mean_gap": float(values.mean()),
                    "std_gap": float(values.std(ddof=1)),
                    "min_gap": float(values.min()),
                    "max_gap": float(values.max()),
                    "a4_better_count": int(np.sum(values > 0)),
                    "equal_count": int(np.sum(values == 0)),
                    "y8_better_count": int(np.sum(values < 0)),
                    "bootstrap_ci95_low": lo,
                    "bootstrap_ci95_high": hi,
                    "exact_signflip_p": exact_signflip(values),
                }
            )

    return pd.DataFrame(rows)


def combined_success(frame: pd.DataFrame) -> np.ndarray:
    gt = frame["gt_name"].to_numpy(dtype=object)
    pred = frame["prediction_name"].to_numpy(dtype=object)

    normal = gt == "normal"

    success = np.zeros(len(frame), dtype=float)
    success[normal] = (pred[normal] == "review").astype(float)
    success[~normal] = (pred[~normal] == gt[~normal]).astype(float)

    return success


def metric_indicator(
    frame: pd.DataFrame,
    metric: str,
) -> tuple[np.ndarray, np.ndarray]:
    gt = frame["gt_name"].to_numpy(dtype=object)
    pred = frame["prediction_name"].to_numpy(dtype=object)

    if metric == "combined_accuracy":
        return np.ones(len(frame), dtype=bool), combined_success(frame)

    if metric == "broken_recall":
        mask = gt == "broken"
        return mask, (pred == "broken").astype(float)

    if metric == "normal_fpr":
        mask = gt == "normal"
        return mask, (pred != "review").astype(float)

    if metric == "anomaly_coverage":
        mask = gt != "normal"
        return mask, (pred != "review").astype(float)

    raise ValueError(metric)


def pooled_image_cluster_stats(
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    metrics = [
        "combined_accuracy",
        "broken_recall",
        "normal_fpr",
        "anomaly_coverage",
    ]

    rows = []

    for si, sigma in enumerate(SIGMAS):
        subset = predictions[predictions["sigma"].eq(sigma)].copy()

        a4 = subset[subset["method"].eq("A4")].copy()
        y8 = subset[
            subset["method"].eq("FullyTrained-YOLOv8m")
        ].copy()

        keys = [
            "seed",
            "realization",
            "image_path",
            "gt_name",
        ]

        a4 = a4.sort_values(keys).reset_index(drop=True)
        y8 = y8.sort_values(keys).reset_index(drop=True)

        if not a4[keys].equals(y8[keys]):
            raise RuntimeError(
                f"Prediction pairing mismatch at sigma={sigma}"
            )

        for mi, metric in enumerate(metrics):
            mask_a4, value_a4 = metric_indicator(a4, metric)
            mask_y8, value_y8 = metric_indicator(y8, metric)

            if not np.array_equal(mask_a4, mask_y8):
                raise RuntimeError(
                    f"Metric mask mismatch: {metric}, sigma={sigma}"
                )

            paired = a4[
                ["seed", "realization", "image_path", "gt_name"]
            ].copy()

            paired["use"] = mask_a4
            paired["a4_value"] = value_a4
            paired["y8_value"] = value_y8
            paired["delta"] = value_a4 - value_y8
            paired = paired[paired["use"]].copy()

            clustered = (
                paired.groupby(
                    ["image_path", "gt_name"],
                    as_index=False,
                )[
                    ["a4_value", "y8_value", "delta"]
                ]
                .mean()
            )

            delta = clustered["delta"].to_numpy(dtype=float)

            lo, hi = bootstrap_ci(
                delta,
                STATS_SEED + 1000 + si * 100 + mi,
            )

            rng = np.random.default_rng(
                STATS_SEED + 2000 + si * 100 + mi
            )

            observed = abs(float(delta.mean()))
            extreme = 0

            if np.allclose(delta, 0):
                p = 1.0
            else:
                for _ in range(SIGNFLIP_REPS):
                    signs = rng.choice(
                        np.array([-1.0, 1.0]),
                        size=len(delta),
                        replace=True,
                    )
                    statistic = abs(
                        float(np.mean(delta * signs))
                    )
                    if statistic >= observed - 1e-15:
                        extreme += 1

                p = (extreme + 1) / (SIGNFLIP_REPS + 1)

            rows.append(
                {
                    "sigma": float(sigma),
                    "metric": metric,
                    "direction": "A4-FullyTrained-YOLOv8m",
                    "n_image_clusters": len(clustered),
                    "repeats_per_image": (
                        len(SEEDS) * len(REALIZATIONS)
                    ),
                    "a4_mean": float(
                        clustered["a4_value"].mean()
                    ),
                    "y8_mean": float(
                        clustered["y8_value"].mean()
                    ),
                    "mean_delta": float(delta.mean()),
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "signflip_p": float(p),
                }
            )

    return pd.DataFrame(rows)


def plot_summary(
    summary: pd.DataFrame,
    metric: str,
    ylabel: str,
    filename: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.8))

    mean_col = f"{metric}_mean"
    std_col = f"{metric}_std_across_realizations"

    for method in ["A4", "FullyTrained-YOLOv8m"]:
        group = (
            summary[summary["method"].eq(method)]
            .sort_values("sigma")
        )

        ax.errorbar(
            group["sigma"],
            group[mean_col],
            yerr=group[std_col],
            marker="o",
            linewidth=1.8,
            capsize=4,
            label=method,
        )

    ax.set_xlabel("Gaussian noise standard deviation σ")
    ax.set_ylabel(ylabel)
    ax.set_xticks(SIGMAS)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(
        OUT / filename,
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT / filename.replace(".png", ".pdf"),
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_realization_gaps(
    gap: pd.DataFrame,
    metric: str,
    ylabel: str,
    filename: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.8))

    col = f"gap_A4_minus_Y8_{metric}"

    for realization in REALIZATIONS:
        group = (
            gap[gap["realization"].eq(realization)]
            .sort_values("sigma")
        )

        ax.plot(
            group["sigma"],
            group[col],
            marker="o",
            linewidth=1.2,
            alpha=0.8,
            label=f"R{realization}",
        )

    ax.axhline(0.0, linewidth=1.0)
    ax.set_xlabel("Gaussian noise standard deviation σ")
    ax.set_ylabel(ylabel)
    ax.set_xticks(SIGMAS)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=5)

    fig.tight_layout()
    fig.savefig(
        OUT / filename,
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT / filename.replace(".png", ".pdf"),
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    base = load_base()
    base.OUT = OUT
    base.TMP_ROOT = TMP
    base.REUSE_CACHE = REUSE_CACHE

    fixed = base.load_fixed201()

    audit_rows = []

    for seed in SEEDS:
        audit_rows.append(
            {
                "seed": seed,
                "a4_seg": str(
                    base.discover_a4_seg(seed)
                ),
                "a4_det": str(
                    base.a4_det_weight(seed)
                ),
                "fully_y8": str(
                    base.discover_fully_trained_y8(seed)
                ),
            }
        )

    pd.DataFrame(audit_rows).to_csv(
        OUT / "model_path_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    all_scores = []

    for sigma, realization in product(SIGMAS, REALIZATIONS):
        name = cond_name(sigma, realization)

        print("\n" + "=" * 110)
        print(
            f"GAUSSIAN NOISE sigma={sigma:g} | "
            f"realization={realization}"
        )
        print("=" * 110)

        paths, temp_dir = make_noise_images(
            fixed,
            sigma,
            realization,
        )

        for seed in SEEDS:
            print(
                f"[A4] sigma={sigma:g} "
                f"r={realization} seed={seed}"
            )
            a4 = base.infer_a4(
                seed,
                paths,
                fixed,
                name,
            )
            all_scores.append(
                add_meta(
                    a4,
                    sigma,
                    realization,
                )
            )

            print(
                f"[FullyTrained-YOLOv8m] sigma={sigma:g} "
                f"r={realization} seed={seed}"
            )
            y8 = base.infer_unified(
                seed,
                paths,
                fixed,
                name,
            )
            all_scores.append(
                add_meta(
                    y8,
                    sigma,
                    realization,
                )
            )

        if (
            not KEEP_NOISE_IMAGES
            and temp_dir.is_dir()
        ):
            shutil.rmtree(
                temp_dir,
                ignore_errors=True,
            )

    scores = pd.concat(
        all_scores,
        ignore_index=True,
    )

    scores.to_csv(
        OUT / "multi_realization_noise_scores_all.csv",
        index=False,
        encoding="utf-8-sig",
    )

    predictions = add_predictions(
        base,
        scores,
    )
    predictions.to_csv(
        OUT / "multi_realization_noise_predictions_all.csv",
        index=False,
        encoding="utf-8-sig",
    )

    per_seed = eval_per_seed(
        base,
        scores,
    )
    per_seed.to_csv(
        OUT / "metrics_per_seed_per_realization.csv",
        index=False,
        encoding="utf-8-sig",
    )

    realization_df = realization_means(
        per_seed
    )
    realization_df.to_csv(
        OUT / "metrics_per_realization_mean_over_model_seeds.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = across_realizations(
        realization_df
    )
    summary.to_csv(
        OUT / "multi_realization_summary_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    gap = gap_per_realization(
        realization_df
    )
    gap.to_csv(
        OUT / "a4_minus_fully_y8_gap_per_realization.csv",
        index=False,
        encoding="utf-8-sig",
    )

    gap_stats = summarize_gaps(
        gap
    )
    gap_stats.to_csv(
        OUT / "a4_minus_fully_y8_gap_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pooled = pooled_image_cluster_stats(
        predictions
    )
    pooled.to_csv(
        OUT / "pooled_image_cluster_statistics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plot_summary(
        summary,
        "combined_automatic_accuracy",
        "Combined automatic accuracy",
        "fig_d4c_combined_accuracy_mean_std.png",
    )
    plot_summary(
        summary,
        "broken_recall",
        "Broken-strand recall",
        "fig_d4c_broken_recall_mean_std.png",
    )
    plot_summary(
        summary,
        "normal_fpr",
        "Normal false-positive rate",
        "fig_d4c_normal_fpr_mean_std.png",
    )
    plot_realization_gaps(
        gap,
        "combined_automatic_accuracy",
        "Combined accuracy gap (A4 - Fully-trained YOLOv8m)",
        "fig_d4c_combined_gap_by_realization.png",
    )
    plot_realization_gaps(
        gap,
        "broken_recall",
        "Broken recall gap (A4 - Fully-trained YOLOv8m)",
        "fig_d4c_broken_gap_by_realization.png",
    )

    metadata = {
        "version": VERSION,
        "sigmas": SIGMAS,
        "realizations": REALIZATIONS,
        "model_seeds": SEEDS,
        "fixed_thresholds": {
            "broken": base.TAU_B,
            "foreign": base.TAU_F,
            "bird": base.TAU_N,
        },
        "noise": (
            "Deterministic zero-mean Gaussian noise; "
            "5 independent realizations per sigma; "
            "lossless PNG temporary images."
        ),
        "statistics": {
            "realization_level": (
                "Mean over 3 model seeds first, then mean/std "
                "across 5 noise realizations."
            ),
            "realization_gap_test": (
                "Exact two-sided sign-flip over n=5 realizations; "
                "coarse p-value resolution, used as consistency check."
            ),
            "pooled_image_cluster": (
                "Average 3 model seeds x 5 realizations per image, "
                "then paired image-cluster bootstrap/sign-flip."
            ),
        },
        "no_retraining": True,
        "no_threshold_retuning": True,
    }

    (
        OUT / "stage11d4c_metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 120)
    print("MULTI-REALIZATION SUMMARY")
    print("=" * 120)
    print(
        summary[
            [
                "method",
                "sigma",
                "combined_automatic_accuracy_mean",
                "combined_automatic_accuracy_std_across_realizations",
                "broken_recall_mean",
                "broken_recall_std_across_realizations",
                "normal_fpr_mean",
                "normal_fpr_std_across_realizations",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 120)
    print("GAP CONSISTENCY SUMMARY ACROSS 5 REALIZATIONS")
    print("=" * 120)
    print(
        gap_stats.to_string(index=False)
    )

    print("\n" + "=" * 120)
    print("POOLED IMAGE-CLUSTER PAIRED STATISTICS")
    print("=" * 120)
    print(
        pooled.to_string(index=False)
    )

    print("\nResults:", OUT)


if __name__ == "__main__":
    main()
