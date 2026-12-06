from __future__ import annotations

import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO


VERSION = "stage11b2_v1_20260809"

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

STAGE9B2B = RUNS / "stage9b2b_matched_seed_system_ablation_evaluation_v2"
STAGE11A2 = RUNS / "stage11a2_reinference_risk_coverage"
STAGE11B1 = RUNS / "stage11b1_unified_3class_detector_baseline"

A4_PRED = STAGE11A2 / "base_policy_per_image_predictions.csv"
UNIFIED_PRED = STAGE11B1 / "unified_fixed201_per_image_predictions.csv"
WEIGHT_MANIFEST = STAGE9B2B / "matched_seed_weight_manifest.csv"
FIXED_MANIFEST = STAGE9B2B / "fixed_system_test_manifest.csv"

OUT = RUNS / "stage11b2_paired_statistics_and_efficiency"

SEEDS = [42, 43, 44]

DEVICE = os.getenv("DEVICE", "0")
BENCH_REPEATS = int(os.getenv("BENCH_REPEATS", "3"))
WARMUP_IMAGES = int(os.getenv("WARMUP_IMAGES", "8"))

SEG_IMGSZ = int(os.getenv("SEG_IMGSZ", "640"))
DET_IMGSZ = int(os.getenv("DET_IMGSZ", "960"))
UNIFIED_IMGSZ = int(os.getenv("UNIFIED_IMGSZ", "960"))

SEG_BATCH = int(os.getenv("SEG_BATCH", "16"))
DET_BATCH = int(os.getenv("DET_BATCH", "8"))
UNIFIED_BATCH = int(os.getenv("UNIFIED_BATCH", "8"))

PREDICT_CONF = float(os.getenv("PREDICT_CONF", "0.001"))
PREDICT_IOU = float(os.getenv("PREDICT_IOU", "0.70"))

BOOTSTRAP_REPS = int(os.getenv("BOOTSTRAP_REPS", "50000"))
SIGNFLIP_REPS = int(os.getenv("SIGNFLIP_REPS", "100000"))
STAT_SEED = int(os.getenv("STAT_SEED", "20260809"))


# ======================================================================================
# Utilities
# ======================================================================================

def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def normalize_class(value: Any) -> str:
    text = str(value).strip().lower()
    text = text.replace("-", "_").replace(" ", "_")
    mapping = {
        "broken": "broken",
        "broken_strand": "broken",
        "brokenstrand": "broken",
        "strand": "broken",
        "断股": "broken",
        "foreign": "foreign",
        "foreign_object": "foreign",
        "foreignobject": "foreign",
        "异物": "foreign",
        "bird": "bird",
        "bird_nest": "bird",
        "birdnest": "bird",
        "nest": "bird",
        "鸟巢": "bird",
        "normal": "normal",
        "negative": "normal",
        "background": "normal",
        "none": "normal",
        "正常": "normal",
        "review": "review",
        "uncertain": "review",
    }
    return mapping.get(text, text)


def exact_mcnemar_p(b: int, c: int) -> float:
    # b = A4 correct / Unified wrong
    # c = A4 wrong / Unified correct
    n = b + c
    if n == 0:
        return 1.0
    lower = min(b, c)
    tail = sum(math.comb(n, k) for k in range(lower + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def bootstrap_mean_ci(
    values: np.ndarray,
    seed: int,
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return math.nan, math.nan, math.nan

    rng = np.random.default_rng(seed)
    n = values.size

    # Chunked bootstrap keeps memory modest.
    chunk = 5000
    reps_done = 0
    boot = np.empty(BOOTSTRAP_REPS, dtype=float)

    while reps_done < BOOTSTRAP_REPS:
        current = min(chunk, BOOTSTRAP_REPS - reps_done)
        indices = rng.integers(0, n, size=(current, n))
        boot[reps_done : reps_done + current] = values[indices].mean(axis=1)
        reps_done += current

    return (
        float(values.mean()),
        float(np.quantile(boot, 0.025)),
        float(np.quantile(boot, 0.975)),
    )


def signflip_pvalue(
    values: np.ndarray,
    seed: int,
) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    values = values[np.abs(values) > 1e-15]

    if values.size == 0:
        return 1.0

    observed = abs(float(values.mean()))

    # Exact enumeration when possible.
    if values.size <= 20:
        total = 2 ** values.size
        extreme = 0
        for mask in range(total):
            signs = np.ones(values.size, dtype=float)
            for i in range(values.size):
                if (mask >> i) & 1:
                    signs[i] = -1.0
            stat = abs(float((values * signs).mean()))
            if stat >= observed - 1e-15:
                extreme += 1
        return extreme / total

    rng = np.random.default_rng(seed)
    extreme = 0

    # Random sign-flip test across independent image clusters.
    for _ in range(SIGNFLIP_REPS):
        signs = rng.choice([-1.0, 1.0], size=values.size)
        stat = abs(float((values * signs).mean()))
        if stat >= observed:
            extreme += 1

    return (extreme + 1) / (SIGNFLIP_REPS + 1)


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ======================================================================================
# Load and align A4 and Unified predictions
# ======================================================================================

def load_a4_predictions() -> pd.DataFrame:
    if not A4_PRED.is_file():
        raise FileNotFoundError(A4_PRED)

    frame = pd.read_csv(A4_PRED)

    required = {
        "seed",
        "variant_id",
        "image_path",
        "gt_name",
        "prediction",
    }
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(
            f"A4逐图预测缺列：{sorted(missing)}"
        )

    frame["variant_id"] = frame["variant_id"].astype(str).str.upper()
    frame = frame[
        frame["variant_id"].eq("A4")
        & frame["seed"].astype(int).isin(SEEDS)
    ].copy()

    frame["seed"] = frame["seed"].astype(int)
    frame["gt_name"] = frame["gt_name"].map(normalize_class)
    frame["a4_prediction"] = frame["prediction"].map(normalize_class)

    return frame[
        [
            "seed",
            "image_path",
            "gt_name",
            "a4_prediction",
        ]
    ].copy()


def load_unified_predictions() -> pd.DataFrame:
    if not UNIFIED_PRED.is_file():
        raise FileNotFoundError(UNIFIED_PRED)

    frame = pd.read_csv(UNIFIED_PRED)

    required = {
        "seed",
        "image_path",
        "gt_name",
        "prediction_name",
    }
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(
            f"Unified逐图预测缺列：{sorted(missing)}"
        )

    frame = frame[
        frame["seed"].astype(int).isin(SEEDS)
    ].copy()

    frame["seed"] = frame["seed"].astype(int)
    frame["gt_name"] = frame["gt_name"].map(normalize_class)
    frame["unified_prediction"] = frame["prediction_name"].map(normalize_class)

    return frame[
        [
            "seed",
            "image_path",
            "gt_name",
            "unified_prediction",
        ]
    ].copy()


def align_predictions() -> pd.DataFrame:
    a4 = load_a4_predictions()
    unified = load_unified_predictions()

    merged = a4.merge(
        unified,
        on=["seed", "image_path"],
        how="inner",
        suffixes=("_a4", "_unified"),
        validate="one_to_one",
    )

    if len(merged) != 201 * len(SEEDS):
        raise RuntimeError(
            f"A4与Unified配对后应为603行，当前为{len(merged)}"
        )

    gt_match = merged["gt_name_a4"].eq(merged["gt_name_unified"])
    if not gt_match.all():
        bad = merged.loc[
            ~gt_match,
            [
                "seed",
                "image_path",
                "gt_name_a4",
                "gt_name_unified",
            ],
        ]
        bad.to_csv(
            OUT / "ERROR_gt_mismatch.csv",
            index=False,
            encoding="utf-8-sig",
        )
        raise RuntimeError(
            "A4与Unified真实标签不一致，见ERROR_gt_mismatch.csv"
        )

    merged["gt_name"] = merged["gt_name_a4"]
    merged = merged.drop(
        columns=["gt_name_a4", "gt_name_unified"]
    )

    # Same definition as Stage 9B-2B Combined Automatic Accuracy:
    # anomaly: only correct accepted class counts as correct;
    # normal: any review/no-alarm counts as correct normal.
    is_normal = merged["gt_name"].eq("normal")

    merged["a4_combined_correct"] = np.where(
        is_normal,
        merged["a4_prediction"].eq("review"),
        merged["a4_prediction"].eq(merged["gt_name"]),
    ).astype(int)

    merged["unified_combined_correct"] = np.where(
        is_normal,
        merged["unified_prediction"].eq("review"),
        merged["unified_prediction"].eq(merged["gt_name"]),
    ).astype(int)

    merged["a4_normal_false_alarm"] = (
        is_normal & ~merged["a4_prediction"].eq("review")
    ).astype(int)

    merged["unified_normal_false_alarm"] = (
        is_normal & ~merged["unified_prediction"].eq("review")
    ).astype(int)

    merged["a4_anomaly_accepted"] = (
        ~is_normal & ~merged["a4_prediction"].eq("review")
    ).astype(int)

    merged["unified_anomaly_accepted"] = (
        ~is_normal & ~merged["unified_prediction"].eq("review")
    ).astype(int)

    merged["a4_anomaly_correct"] = (
        ~is_normal & merged["a4_prediction"].eq(merged["gt_name"])
    ).astype(int)

    merged["unified_anomaly_correct"] = (
        ~is_normal & merged["unified_prediction"].eq(merged["gt_name"])
    ).astype(int)

    merged["combined_correct_delta_a4_minus_unified"] = (
        merged["a4_combined_correct"]
        - merged["unified_combined_correct"]
    )

    merged["normal_fp_delta_unified_minus_a4"] = (
        merged["unified_normal_false_alarm"]
        - merged["a4_normal_false_alarm"]
    )

    return merged


# ======================================================================================
# Paired statistics
# ======================================================================================

def per_seed_paired_statistics(
    paired: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for seed in SEEDS:
        group = paired[paired["seed"] == seed].copy()

        a4_correct = group["a4_combined_correct"].to_numpy(dtype=bool)
        unified_correct = group["unified_combined_correct"].to_numpy(dtype=bool)

        a4_only = int(np.sum(a4_correct & ~unified_correct))
        unified_only = int(np.sum(~a4_correct & unified_correct))

        normal = group["gt_name"].eq("normal").to_numpy(dtype=bool)
        a4_fp = group["a4_normal_false_alarm"].to_numpy(dtype=bool)
        unified_fp = group["unified_normal_false_alarm"].to_numpy(dtype=bool)

        # For FPR, "A4 resolves Unified FP" = Unified FP and A4 no FP.
        fp_resolved_by_a4 = int(np.sum(normal & unified_fp & ~a4_fp))
        fp_introduced_by_a4 = int(np.sum(normal & ~unified_fp & a4_fp))

        row = {
            "seed": seed,
            "n_images": len(group),
            "a4_combined_correct": int(a4_correct.sum()),
            "unified_combined_correct": int(unified_correct.sum()),
            "combined_accuracy_delta_a4_minus_unified": float(
                a4_correct.mean() - unified_correct.mean()
            ),
            "a4_only_correct": a4_only,
            "unified_only_correct": unified_only,
            "combined_mcnemar_exact_p": exact_mcnemar_p(
                a4_only,
                unified_only,
            ),
            "a4_normal_fp": int(a4_fp[normal].sum()),
            "unified_normal_fp": int(unified_fp[normal].sum()),
            "normal_fp_resolved_by_a4": fp_resolved_by_a4,
            "normal_fp_introduced_by_a4": fp_introduced_by_a4,
            "normal_fp_mcnemar_exact_p": exact_mcnemar_p(
                fp_resolved_by_a4,
                fp_introduced_by_a4,
            ),
        }

        for class_name in ["broken", "foreign", "bird"]:
            mask = group["gt_name"].eq(class_name).to_numpy(dtype=bool)
            a4_class_correct = (
                group["a4_prediction"].to_numpy(dtype=object)
                == class_name
            )
            unified_class_correct = (
                group["unified_prediction"].to_numpy(dtype=object)
                == class_name
            )

            a4_recall = float(a4_class_correct[mask].mean())
            unified_recall = float(unified_class_correct[mask].mean())

            a4_only_class = int(
                np.sum(
                    mask
                    & a4_class_correct
                    & ~unified_class_correct
                )
            )
            unified_only_class = int(
                np.sum(
                    mask
                    & ~a4_class_correct
                    & unified_class_correct
                )
            )

            row[f"{class_name}_a4_recall"] = a4_recall
            row[f"{class_name}_unified_recall"] = unified_recall
            row[f"{class_name}_recall_delta_a4_minus_unified"] = (
                a4_recall - unified_recall
            )
            row[f"{class_name}_a4_only_correct"] = a4_only_class
            row[f"{class_name}_unified_only_correct"] = unified_only_class
            row[f"{class_name}_mcnemar_exact_p"] = exact_mcnemar_p(
                a4_only_class,
                unified_only_class,
            )

        rows.append(row)

    return pd.DataFrame(rows)


def image_cluster_statistics(
    paired: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Each physical image is the independent cluster; three seed outcomes are
    # averaged inside the image before bootstrap/sign-flip.
    detail_rows = []

    for image_path, group in paired.groupby("image_path"):
        if group["seed"].nunique() != 3:
            raise RuntimeError(
                f"{image_path}没有3个种子的配对结果"
            )

        gt = group["gt_name"].iloc[0]

        detail_rows.append(
            {
                "image_path": image_path,
                "gt_name": gt,
                "combined_correct_delta_a4_minus_unified": float(
                    group[
                        "combined_correct_delta_a4_minus_unified"
                    ].mean()
                ),
                "normal_fp_delta_unified_minus_a4": (
                    float(
                        group[
                            "normal_fp_delta_unified_minus_a4"
                        ].mean()
                    )
                    if gt == "normal"
                    else math.nan
                ),
                "a4_correct_rate_across_seeds": float(
                    group["a4_combined_correct"].mean()
                ),
                "unified_correct_rate_across_seeds": float(
                    group["unified_combined_correct"].mean()
                ),
            }
        )

    details = pd.DataFrame(detail_rows)

    summary_rows = []

    comparisons = [
        (
            "combined_accuracy_delta_a4_minus_unified",
            details["combined_correct_delta_a4_minus_unified"].to_numpy(
                dtype=float
            ),
        ),
        (
            "normal_fpr_delta_unified_minus_a4",
            details.loc[
                details["gt_name"].eq("normal"),
                "normal_fp_delta_unified_minus_a4",
            ].to_numpy(dtype=float),
        ),
    ]

    for class_name in ["broken", "foreign", "bird"]:
        class_rows = []
        for image_path, group in paired[
            paired["gt_name"].eq(class_name)
        ].groupby("image_path"):
            delta = (
                group["a4_prediction"].eq(class_name).astype(int)
                - group["unified_prediction"].eq(class_name).astype(int)
            ).mean()
            class_rows.append(float(delta))

        comparisons.append(
            (
                f"{class_name}_recall_delta_a4_minus_unified",
                np.asarray(class_rows, dtype=float),
            )
        )

    for index, (metric, values) in enumerate(comparisons):
        mean, ci_low, ci_high = bootstrap_mean_ci(
            values,
            seed=STAT_SEED + index * 100,
        )
        p_value = signflip_pvalue(
            values,
            seed=STAT_SEED + index * 100 + 1,
        )

        summary_rows.append(
            {
                "metric": metric,
                "cluster_unit": "physical_image",
                "n_clusters": int(np.isfinite(values).sum()),
                "mean_delta": mean,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "signflip_p": p_value,
            }
        )

    return details, pd.DataFrame(summary_rows)


def seed_delta_summary(
    per_seed: pd.DataFrame,
) -> pd.DataFrame:
    metrics = [
        "combined_accuracy_delta_a4_minus_unified",
        "broken_recall_delta_a4_minus_unified",
        "foreign_recall_delta_a4_minus_unified",
        "bird_recall_delta_a4_minus_unified",
    ]

    rows = []
    for metric in metrics:
        values = per_seed[metric].to_numpy(dtype=float)
        rows.append(
            {
                "metric": metric,
                "seed42": values[0],
                "seed43": values[1],
                "seed44": values[2],
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "positive_seeds": int(np.sum(values > 0)),
                "nonnegative_seeds": int(np.sum(values >= 0)),
            }
        )

    return pd.DataFrame(rows)


# ======================================================================================
# Runtime / model-complexity benchmark
# ======================================================================================

def unified_weight(seed: int) -> Path:
    path = (
        STAGE11B1
        / "training"
        / f"seed_{seed}"
        / "unified_yolov8m_3class"
        / "weights"
        / "best.pt"
    )
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def matched_weight_row(
    weights: pd.DataFrame,
    seed: int,
) -> pd.Series:
    rows = weights[
        weights["seed"].astype(int).eq(seed)
    ]
    if len(rows) != 1:
        raise RuntimeError(
            f"seed={seed} matched_seed_weight_manifest应为1行"
        )
    return rows.iloc[0]


def model_complexity(
    model: YOLO,
) -> tuple[int, float]:
    params = int(
        sum(p.numel() for p in model.model.parameters())
    )

    gflops = math.nan

    # Ultralytics model.info() commonly returns:
    # (layers, parameters, gradients, GFLOPs)
    try:
        info = model.model.info(
            verbose=False,
            imgsz=None,
        )
        if isinstance(info, (tuple, list)) and len(info) >= 4:
            gflops = float(info[-1])
    except Exception:
        try:
            info = model.model.info(verbose=False)
            if isinstance(info, (tuple, list)) and len(info) >= 4:
                gflops = float(info[-1])
        except Exception:
            pass

    return params, gflops


def exhaust_prediction(
    model: YOLO,
    image_paths: list[str],
    imgsz: int,
    batch: int,
) -> None:
    results = model.predict(
        source=image_paths,
        imgsz=imgsz,
        batch=batch,
        conf=PREDICT_CONF,
        iou=PREDICT_IOU,
        device=DEVICE,
        half=True,
        save=False,
        verbose=False,
        stream=True,
    )

    for _ in results:
        pass


def benchmark_model(
    seed: int,
    model_role: str,
    weight: Path,
    image_paths: list[str],
    imgsz: int,
    batch: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    print(
        f"Benchmark seed={seed} | {model_role} | "
        f"imgsz={imgsz} | batch={batch}"
    )
    print(f"权重：{weight}")

    model = YOLO(str(weight))

    warmup_paths = image_paths[: max(1, min(WARMUP_IMAGES, len(image_paths)))]

    # Warm up twice.
    exhaust_prediction(
        model,
        warmup_paths,
        imgsz=imgsz,
        batch=min(batch, len(warmup_paths)),
    )
    exhaust_prediction(
        model,
        warmup_paths,
        imgsz=imgsz,
        batch=min(batch, len(warmup_paths)),
    )
    cuda_sync()

    params, gflops = model_complexity(model)

    repeat_rows = []

    for repeat in range(1, BENCH_REPEATS + 1):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        cuda_sync()
        start = time.perf_counter()

        exhaust_prediction(
            model,
            image_paths,
            imgsz=imgsz,
            batch=batch,
        )

        cuda_sync()
        elapsed = time.perf_counter() - start

        peak_mib = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
            if torch.cuda.is_available()
            else math.nan
        )

        repeat_rows.append(
            {
                "seed": seed,
                "model_role": model_role,
                "repeat": repeat,
                "images": len(image_paths),
                "imgsz": imgsz,
                "batch": batch,
                "wall_seconds": elapsed,
                "wall_ms_per_image": elapsed / len(image_paths) * 1000.0,
                "throughput_images_per_s": len(image_paths) / elapsed,
                "peak_cuda_memory_mib": peak_mib,
                "parameters": params,
                "gflops": gflops,
                "weight": str(weight),
            }
        )

    repeats = pd.DataFrame(repeat_rows)

    summary = {
        "seed": seed,
        "model_role": model_role,
        "imgsz": imgsz,
        "batch": batch,
        "parameters": params,
        "gflops": gflops,
        "wall_ms_per_image_mean": float(
            repeats["wall_ms_per_image"].mean()
        ),
        "wall_ms_per_image_std": float(
            repeats["wall_ms_per_image"].std(ddof=1)
        ),
        "throughput_images_per_s_mean": float(
            repeats["throughput_images_per_s"].mean()
        ),
        "throughput_images_per_s_std": float(
            repeats["throughput_images_per_s"].std(ddof=1)
        ),
        "peak_cuda_memory_mib_mean": float(
            repeats["peak_cuda_memory_mib"].mean()
        ),
        "peak_cuda_memory_mib_max": float(
            repeats["peak_cuda_memory_mib"].max()
        ),
        "weight": str(weight),
    }

    del model
    clear_memory()

    return repeats, summary


def benchmark_all() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not WEIGHT_MANIFEST.is_file():
        raise FileNotFoundError(WEIGHT_MANIFEST)
    if not FIXED_MANIFEST.is_file():
        raise FileNotFoundError(FIXED_MANIFEST)

    weights = pd.read_csv(WEIGHT_MANIFEST)
    fixed = pd.read_csv(FIXED_MANIFEST)

    if len(fixed) != 201:
        raise RuntimeError(
            f"固定测试集应为201张，当前为{len(fixed)}"
        )

    image_paths = fixed["image_path"].astype(str).tolist()

    missing = [
        path for path in image_paths
        if not Path(path).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"固定测试集有{len(missing)}张图像不存在"
        )

    repeat_frames = []
    summary_rows = []

    for seed in SEEDS:
        row = matched_weight_row(weights, seed)

        a4_seg = Path(str(row["hn_seg"]))
        a4_det = Path(str(row["baseline_det"]))
        uni = unified_weight(seed)

        for path in [a4_seg, a4_det, uni]:
            if not path.is_file():
                raise FileNotFoundError(path)

        for role, weight, imgsz, batch in [
            (
                "A4_hn_seg",
                a4_seg,
                SEG_IMGSZ,
                SEG_BATCH,
            ),
            (
                "A4_baseline_det",
                a4_det,
                DET_IMGSZ,
                DET_BATCH,
            ),
            (
                "Unified_YOLOv8m_3class",
                uni,
                UNIFIED_IMGSZ,
                UNIFIED_BATCH,
            ),
        ]:
            repeats, summary = benchmark_model(
                seed=seed,
                model_role=role,
                weight=weight,
                image_paths=image_paths,
                imgsz=imgsz,
                batch=batch,
            )
            repeat_frames.append(repeats)
            summary_rows.append(summary)

    repeats_all = pd.concat(
        repeat_frames,
        ignore_index=True,
    )
    summary_all = pd.DataFrame(summary_rows)

    system_rows = []

    for seed in SEEDS:
        seg = summary_all[
            (summary_all["seed"] == seed)
            & (summary_all["model_role"] == "A4_hn_seg")
        ].iloc[0]
        det = summary_all[
            (summary_all["seed"] == seed)
            & (summary_all["model_role"] == "A4_baseline_det")
        ].iloc[0]
        uni = summary_all[
            (summary_all["seed"] == seed)
            & (
                summary_all["model_role"]
                == "Unified_YOLOv8m_3class"
            )
        ].iloc[0]

        a4_seq_ms = (
            float(seg["wall_ms_per_image_mean"])
            + float(det["wall_ms_per_image_mean"])
        )
        a4_parallel_lb_ms = max(
            float(seg["wall_ms_per_image_mean"]),
            float(det["wall_ms_per_image_mean"]),
        )

        system_rows.extend(
            [
                {
                    "seed": seed,
                    "system": "A4_heterogeneous_sequential",
                    "latency_ms_per_image": a4_seq_ms,
                    "throughput_images_per_s": 1000.0 / a4_seq_ms,
                    "parameters": int(seg["parameters"])
                    + int(det["parameters"]),
                    "gflops": (
                        float(seg["gflops"]) + float(det["gflops"])
                        if np.isfinite(seg["gflops"])
                        and np.isfinite(det["gflops"])
                        else math.nan
                    ),
                    "peak_cuda_memory_mib": max(
                        float(seg["peak_cuda_memory_mib_max"]),
                        float(det["peak_cuda_memory_mib_max"]),
                    ),
                    "latency_interpretation": (
                        "Measured branch latencies summed; "
                        "represents sequential execution."
                    ),
                },
                {
                    "seed": seed,
                    "system": "A4_heterogeneous_ideal_parallel_lower_bound",
                    "latency_ms_per_image": a4_parallel_lb_ms,
                    "throughput_images_per_s": 1000.0 / a4_parallel_lb_ms,
                    "parameters": int(seg["parameters"])
                    + int(det["parameters"]),
                    "gflops": (
                        float(seg["gflops"]) + float(det["gflops"])
                        if np.isfinite(seg["gflops"])
                        and np.isfinite(det["gflops"])
                        else math.nan
                    ),
                    "peak_cuda_memory_mib": (
                        float(seg["peak_cuda_memory_mib_max"])
                        + float(det["peak_cuda_memory_mib_max"])
                    ),
                    "latency_interpretation": (
                        "Theoretical lower bound max(Tseg,Tdet); "
                        "not an actually measured concurrent GPU runtime."
                    ),
                },
                {
                    "seed": seed,
                    "system": "Unified_YOLOv8m_3class",
                    "latency_ms_per_image": float(
                        uni["wall_ms_per_image_mean"]
                    ),
                    "throughput_images_per_s": float(
                        uni["throughput_images_per_s_mean"]
                    ),
                    "parameters": int(uni["parameters"]),
                    "gflops": float(uni["gflops"]),
                    "peak_cuda_memory_mib": float(
                        uni["peak_cuda_memory_mib_max"]
                    ),
                    "latency_interpretation": (
                        "Measured single-model runtime."
                    ),
                },
            ]
        )

    return (
        repeats_all,
        summary_all,
        pd.DataFrame(system_rows),
    )


def aggregate_system_efficiency(
    system_rows: pd.DataFrame,
) -> pd.DataFrame:
    metrics = [
        "latency_ms_per_image",
        "throughput_images_per_s",
        "parameters",
        "gflops",
        "peak_cuda_memory_mib",
    ]

    rows = []

    for system, group in system_rows.groupby("system"):
        row: dict[str, Any] = {
            "system": system,
            "n_seeds": group["seed"].nunique(),
        }

        for metric in metrics:
            values = pd.to_numeric(
                group[metric],
                errors="coerce",
            )
            row[f"{metric}_mean"] = float(
                values.mean()
            )
            row[f"{metric}_std"] = float(
                values.std(ddof=1)
            )

        row["latency_interpretation"] = (
            group["latency_interpretation"].iloc[0]
        )
        rows.append(row)

    return pd.DataFrame(rows)


# ======================================================================================
# Paper-ready combined table
# ======================================================================================

def paper_ready_table(
    paired: pd.DataFrame,
    efficiency: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for method, pred_col in [
        ("A4", "a4_prediction"),
        ("Unified-YOLOv8m-3class", "unified_prediction"),
    ]:
        seed_rows = []

        for seed in SEEDS:
            group = paired[paired["seed"] == seed].copy()
            truth = group["gt_name"].to_numpy(dtype=object)
            pred = group[pred_col].to_numpy(dtype=object)

            normal = truth == "normal"
            anomaly = ~normal
            accepted = anomaly & (pred != "review")
            correct = accepted & (pred == truth)

            anomaly_images = int(anomaly.sum())
            normal_images = int(normal.sum())
            anomaly_accepted = int(accepted.sum())
            anomaly_correct = int(correct.sum())
            normal_fp = int(
                np.sum(normal & (pred != "review"))
            )

            class_recalls = {}
            for class_name in ["broken", "foreign", "bird"]:
                mask = truth == class_name
                class_recalls[class_name] = float(
                    np.mean(pred[mask] == class_name)
                )

            seed_rows.append(
                {
                    "coverage": anomaly_accepted / anomaly_images,
                    "selective_accuracy": (
                        anomaly_correct / anomaly_accepted
                        if anomaly_accepted
                        else math.nan
                    ),
                    "accepted_errors": (
                        anomaly_accepted - anomaly_correct
                    ),
                    "broken_recall": class_recalls["broken"],
                    "foreign_recall": class_recalls["foreign"],
                    "bird_recall": class_recalls["bird"],
                    "normal_fpr": normal_fp / normal_images,
                    "combined": (
                        anomaly_correct
                        + (normal_images - normal_fp)
                    )
                    / (anomaly_images + normal_images),
                }
            )

        seed_df = pd.DataFrame(seed_rows)

        if method == "A4":
            eff_system = "A4_heterogeneous_sequential"
        else:
            eff_system = "Unified_YOLOv8m_3class"

        eff = efficiency[
            efficiency["system"] == eff_system
        ].iloc[0]

        rows.append(
            {
                "method": method,
                "coverage_mean": seed_df["coverage"].mean(),
                "selective_accuracy_mean": seed_df[
                    "selective_accuracy"
                ].mean(),
                "accepted_errors_mean": seed_df[
                    "accepted_errors"
                ].mean(),
                "broken_recall_mean": seed_df[
                    "broken_recall"
                ].mean(),
                "foreign_recall_mean": seed_df[
                    "foreign_recall"
                ].mean(),
                "bird_recall_mean": seed_df[
                    "bird_recall"
                ].mean(),
                "normal_fpr_mean": seed_df[
                    "normal_fpr"
                ].mean(),
                "combined_accuracy_mean": seed_df[
                    "combined"
                ].mean(),
                "latency_ms_per_image_mean": eff[
                    "latency_ms_per_image_mean"
                ],
                "parameters_million": eff[
                    "parameters_mean"
                ]
                / 1e6,
                "gflops_mean": eff[
                    "gflops_mean"
                ],
                "peak_cuda_memory_mib_mean": eff[
                    "peak_cuda_memory_mib_mean"
                ],
            }
        )

    return pd.DataFrame(rows)


# ======================================================================================
# Main
# ======================================================================================

def main() -> None:
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 118)
    print("Stage 11B-2 A4 vs Unified：配对统计 + 计算效率")
    print("=" * 118)
    print(f"脚本版本：{VERSION}")
    print(f"输出目录：{OUT}")
    print(
        "说明：不训练、不修改权重、不重新调阈值。"
        "固定201张仅用于最终配对比较和推理效率测量。"
    )

    paired = align_predictions()

    print("\n配对数据审计：")
    print(
        f"rows={len(paired)} | "
        f"unique_images={paired['image_path'].nunique()} | "
        f"seeds={sorted(paired['seed'].unique().tolist())}"
    )
    print(
        "gt counts =",
        paired.drop_duplicates("image_path")[
            "gt_name"
        ].value_counts().to_dict(),
    )

    paired.to_csv(
        OUT / "paired_a4_vs_unified_per_image.csv",
        index=False,
        encoding="utf-8-sig",
    )

    per_seed_stats = per_seed_paired_statistics(
        paired
    )
    per_seed_stats.to_csv(
        OUT / "paired_statistics_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    cluster_details, cluster_summary = (
        image_cluster_statistics(paired)
    )
    cluster_details.to_csv(
        OUT / "image_cluster_paired_details.csv",
        index=False,
        encoding="utf-8-sig",
    )
    cluster_summary.to_csv(
        OUT / "image_cluster_paired_statistics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    seed_summary = seed_delta_summary(
        per_seed_stats
    )
    seed_summary.to_csv(
        OUT / "three_seed_paired_delta_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 118)
    print("A4 vs Unified 每种子配对统计")
    print("=" * 118)

    for _, row in per_seed_stats.iterrows():
        print(
            f"seed={int(row['seed'])} | "
            f"Combined Δ(A4-Unified)="
            f"{row['combined_accuracy_delta_a4_minus_unified']:.6f} | "
            f"A4-only-correct={int(row['a4_only_correct'])} | "
            f"Unified-only-correct={int(row['unified_only_correct'])} | "
            f"McNemar_p={row['combined_mcnemar_exact_p']:.6f} | "
            f"Broken Δ={row['broken_recall_delta_a4_minus_unified']:.6f} | "
            f"Normal FP {int(row['unified_normal_fp'])} -> "
            f"{int(row['a4_normal_fp'])}"
        )

    print("\n" + "=" * 118)
    print("图像聚类配对统计")
    print("=" * 118)

    for _, row in cluster_summary.iterrows():
        print(
            f"{row['metric']} | "
            f"mean_delta={row['mean_delta']:.6f} | "
            f"CI95=[{row['ci95_low']:.6f}, {row['ci95_high']:.6f}] | "
            f"signflip_p={row['signflip_p']:.6f}"
        )

    print("\n" + "=" * 118)
    print("推理效率Benchmark")
    print("=" * 118)

    repeats, branch_summary, system_rows = (
        benchmark_all()
    )

    repeats.to_csv(
        OUT / "benchmark_repeat_level.csv",
        index=False,
        encoding="utf-8-sig",
    )
    branch_summary.to_csv(
        OUT / "benchmark_branch_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )
    system_rows.to_csv(
        OUT / "benchmark_system_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    efficiency = aggregate_system_efficiency(
        system_rows
    )
    efficiency.to_csv(
        OUT / "benchmark_system_summary_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    paper = paper_ready_table(
        paired,
        efficiency,
    )
    paper.to_csv(
        OUT / "paper_ready_a4_vs_unified_accuracy_efficiency.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 118)
    print("系统效率三种子均值")
    print("=" * 118)
    print(
        efficiency[
            [
                "system",
                "latency_ms_per_image_mean",
                "throughput_images_per_s_mean",
                "parameters_mean",
                "gflops_mean",
                "peak_cuda_memory_mib_mean",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 118)
    print("论文就绪：A4 vs Unified 精度-效率表")
    print("=" * 118)
    print(paper.to_string(index=False))

    report = {
        "version": VERSION,
        "experiment": (
            "Paired A4 vs unified-detector comparison "
            "with inference-efficiency benchmark"
        ),
        "seeds": SEEDS,
        "fixed_test_images": 201,
        "training_performed": False,
        "thresholds_retuned": False,
        "paired_statistics": per_seed_stats.to_dict(
            orient="records"
        ),
        "image_cluster_statistics": cluster_summary.to_dict(
            orient="records"
        ),
        "three_seed_delta_summary": seed_summary.to_dict(
            orient="records"
        ),
        "efficiency_summary": efficiency.to_dict(
            orient="records"
        ),
        "paper_ready_table": paper.to_dict(
            orient="records"
        ),
        "important_interpretation": [
            (
                "Combined paired correctness follows the same "
                "Stage 9B-2B definition: correct anomaly class or "
                "normal image without any accepted anomaly."
            ),
            (
                "Image-cluster bootstrap treats the 201 physical "
                "images as independent units and averages the three "
                "seed outcomes inside each image."
            ),
            (
                "A4 sequential latency is measured as Tseg+Tdet."
            ),
            (
                "A4 ideal-parallel latency is only the theoretical "
                "lower bound max(Tseg,Tdet), not a measured "
                "concurrent single-GPU runtime."
            ),
        ],
    }

    write_json(
        OUT / "stage11b2_report.json",
        report,
    )

    print("\n结果目录：", OUT)

    for name in [
        "paired_a4_vs_unified_per_image.csv",
        "paired_statistics_per_seed.csv",
        "image_cluster_paired_statistics.csv",
        "three_seed_paired_delta_summary.csv",
        "benchmark_repeat_level.csv",
        "benchmark_branch_per_seed.csv",
        "benchmark_system_per_seed.csv",
        "benchmark_system_summary_mean_std.csv",
        "paper_ready_a4_vs_unified_accuracy_efficiency.csv",
        "stage11b2_report.json",
    ]:
        print(OUT / name)


if __name__ == "__main__":
    main()
