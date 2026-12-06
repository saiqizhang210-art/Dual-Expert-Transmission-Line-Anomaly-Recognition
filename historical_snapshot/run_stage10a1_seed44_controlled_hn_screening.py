from __future__ import annotations

import csv
import gc
import json
import math
import os
import random
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from ultralytics import YOLO


ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

DATA_ROOT = RUNS / "stage10a05_controlled_hn_datasets"

BASELINE_WEIGHT = Path(
    os.getenv(
        "BASELINE_WEIGHT",
        str(
            RUNS
            / "stage9b2a_matched_seed_pre_hn_baseline_training_v2"
            / "seed_44"
            / "seg_training"
            / "baseline_seg_seed44"
            / "weights"
            / "best.pt"
        ),
    )
)

TEMPLATE_ARGS = Path(
    os.getenv(
        "TEMPLATE_ARGS",
        str(
            RUNS
            / "stage7c_3seed_leakage_free_v3"
            / "seed_44"
            / "seg_training"
            / "seg_seed44"
            / "args.yaml"
        ),
    )
)

CLEAN_NORMAL_CSV = (
    RUNS
    / "stage10a025_hn_duplicate_overlap_and_control_feasibility_audit"
    / "clean_development_pool.csv"
)

OUT = RUNS / "stage10a1_seed44_controlled_hn_screening"

SEED = int(os.getenv("SEED", "44"))
DEVICE = os.getenv("DEVICE", "0")
WORKERS = int(os.getenv("WORKERS", "8"))
BATCH_OVERRIDE = os.getenv("BATCH", "")
EPOCHS_OVERRIDE = os.getenv("EPOCHS", "")
PATIENCE_OVERRIDE = os.getenv("PATIENCE", "")

PREDICT_CONF = float(os.getenv("PREDICT_CONF", "0.001"))
PREDICT_IOU = float(os.getenv("PREDICT_IOU", "0.70"))
DECISION_THRESHOLD = float(os.getenv("DECISION_THRESHOLD", "0.30"))
BOOTSTRAP_REPS = int(os.getenv("BOOTSTRAP_REPS", "20000"))

VERSION = "stage10a1_v1_20260802"

VARIANTS = [
    {
        "name": "B0_pre_hn_baseline_reference",
        "data_yaml": (
            DATA_ROOT
            / "C0_random_negative_exposure_control"
            / "data.yaml"
        ),
        "train": False,
        "description": (
            "Matched pre-HN seed44 baseline model; "
            "reference only, not retrained."
        ),
    },
    {
        "name": "C0_random_negative_exposure_control",
        "data_yaml": (
            DATA_ROOT
            / "C0_random_negative_exposure_control"
            / "data.yaml"
        ),
        "train": True,
        "description": (
            "Same base data plus 83 ordinary-negative "
            "repeat exposures."
        ),
    },
    {
        "name": "C1_unique_hn_exposure_matched",
        "data_yaml": (
            DATA_ROOT
            / "C1_unique_hn_exposure_matched"
            / "data.yaml"
        ),
        "train": True,
        "description": (
            "Same base data plus 63 unique HN images "
            "and 20 ordinary-negative repeat exposures."
        ),
    },
    {
        "name": "C2_original_weighted_hn_reproduction",
        "data_yaml": (
            DATA_ROOT
            / "C2_original_weighted_hn_reproduction"
            / "data.yaml"
        ),
        "train": True,
        "description": (
            "Same base data plus 63 unique HN images "
            "and 20 targeted HN repeat exposures."
        ),
    },
]

TRAIN_ARG_KEYS = [
    "imgsz",
    "epochs",
    "batch",
    "patience",
    "save_period",
    "cache",
    "workers",
    "pretrained",
    "optimizer",
    "verbose",
    "deterministic",
    "single_cls",
    "rect",
    "cos_lr",
    "close_mosaic",
    "resume",
    "amp",
    "fraction",
    "profile",
    "freeze",
    "multi_scale",
    "overlap_mask",
    "mask_ratio",
    "dropout",
    "val",
    "plots",
    "lr0",
    "lrf",
    "momentum",
    "weight_decay",
    "warmup_epochs",
    "warmup_momentum",
    "warmup_bias_lr",
    "box",
    "cls",
    "dfl",
    "nbs",
    "hsv_h",
    "hsv_s",
    "hsv_v",
    "degrees",
    "translate",
    "scale",
    "shear",
    "perspective",
    "flipud",
    "fliplr",
    "bgr",
    "mosaic",
    "mixup",
    "cutmix",
    "copy_paste",
    "copy_paste_mode",
    "auto_augment",
    "erasing",
    "crop_fraction",
]


def read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)

    value = yaml.safe_load(
        path.read_text(encoding="utf-8")
    )

    if not isinstance(value, dict):
        raise ValueError(f"YAML不是字典：{path}")

    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.unlink(missing_ok=True)
        return

    fields: list[str] = []

    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def set_reproducibility(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def extract_training_args() -> dict[str, Any]:
    source = read_yaml(TEMPLATE_ARGS)
    output: dict[str, Any] = {}

    for key in TRAIN_ARG_KEYS:
        if key in source:
            output[key] = source[key]

    output["device"] = DEVICE
    output["workers"] = WORKERS
    output["seed"] = SEED
    output["deterministic"] = True
    output["exist_ok"] = True
    output["plots"] = True
    output["verbose"] = True
    output["resume"] = False

    if BATCH_OVERRIDE:
        output["batch"] = int(BATCH_OVERRIDE)

    if EPOCHS_OVERRIDE:
        output["epochs"] = int(EPOCHS_OVERRIDE)

    if PATIENCE_OVERRIDE:
        output["patience"] = int(PATIENCE_OVERRIDE)

    required = ["imgsz", "epochs", "batch"]

    for key in required:
        if key not in output:
            raise KeyError(
                f"模板训练参数缺少：{key}"
            )

    return output


def dataset_manifest(
    data_yaml: Path,
) -> list[dict[str, str]]:
    path = data_yaml.parent / "dataset_manifest.csv"
    return read_csv(path)


def val_image_rows(
    data_yaml: Path,
) -> list[dict[str, str]]:
    rows = dataset_manifest(data_yaml)

    output = [
        row
        for row in rows
        if row["split"] == "val"
    ]

    if len(output) != 51:
        raise RuntimeError(
            f"验证图像数量应为51，当前为{len(output)}"
        )

    return sorted(
        output,
        key=lambda row: row["destination_image_path"],
    )


def metric_value(
    metrics: Any,
    task: str,
    attribute: str,
) -> float:
    component = getattr(metrics, task, None)

    if component is None:
        return float("nan")

    value = getattr(component, attribute, None)

    if value is None:
        return float("nan")

    return float(value)


def evaluate_standard_val(
    weight: Path,
    data_yaml: Path,
    train_args: dict[str, Any],
) -> dict[str, float]:
    model = YOLO(str(weight))

    metrics = model.val(
        data=str(data_yaml),
        split="val",
        imgsz=int(train_args["imgsz"]),
        batch=int(train_args["batch"]),
        device=DEVICE,
        workers=WORKERS,
        conf=0.001,
        iou=PREDICT_IOU,
        plots=False,
        save_json=False,
        verbose=False,
    )

    output = {
        "box_precision": metric_value(
            metrics,
            "box",
            "mp",
        ),
        "box_recall": metric_value(
            metrics,
            "box",
            "mr",
        ),
        "box_map50": metric_value(
            metrics,
            "box",
            "map50",
        ),
        "box_map50_95": metric_value(
            metrics,
            "box",
            "map",
        ),
        "mask_precision": metric_value(
            metrics,
            "seg",
            "mp",
        ),
        "mask_recall": metric_value(
            metrics,
            "seg",
            "mr",
        ),
        "mask_map50": metric_value(
            metrics,
            "seg",
            "map50",
        ),
        "mask_map50_95": metric_value(
            metrics,
            "seg",
            "map",
        ),
    }

    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return output


def predict_max_scores(
    weight: Path,
    image_paths: list[str],
    imgsz: int,
    batch: int,
) -> list[float]:
    model = YOLO(str(weight))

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

    scores: list[float] = []

    for result in results:
        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            scores.append(0.0)
            continue

        confidences = (
            boxes.conf.detach()
            .float()
            .cpu()
            .numpy()
        )
        scores.append(
            float(confidences.max())
        )

    if len(scores) != len(image_paths):
        raise RuntimeError(
            f"预测数量不一致：{len(scores)}/{len(image_paths)}"
        )

    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return scores


def summarize_scores(
    scores: list[float],
) -> dict[str, float]:
    array = np.asarray(scores, dtype=float)

    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p90": float(np.quantile(array, 0.90)),
        "p95": float(np.quantile(array, 0.95)),
        "maximum": float(array.max()),
        "false_positive_count": int(
            np.sum(array >= DECISION_THRESHOLD)
        ),
        "false_positive_rate": float(
            np.mean(array >= DECISION_THRESHOLD)
        ),
    }


def evaluate_image_level_val(
    weight: Path,
    data_yaml: Path,
    train_args: dict[str, Any],
) -> tuple[
    dict[str, float],
    list[dict[str, Any]],
]:
    rows = val_image_rows(data_yaml)
    paths = [
        row["destination_image_path"]
        for row in rows
    ]
    scores = predict_max_scores(
        weight,
        paths,
        imgsz=int(train_args["imgsz"]),
        batch=int(train_args["batch"]),
    )

    detailed: list[dict[str, Any]] = []

    for row, score in zip(rows, scores):
        is_positive = int(row["is_positive"])

        detailed.append(
            {
                "image_path": row["destination_image_path"],
                "source_image_path": row["source_image_path"],
                "source_image": row["source_image"],
                "is_positive": is_positive,
                "max_score": score,
                "predicted_positive": int(
                    score >= DECISION_THRESHOLD
                ),
            }
        )

    positive = [
        row
        for row in detailed
        if row["is_positive"] == 1
    ]
    negative = [
        row
        for row in detailed
        if row["is_positive"] == 0
    ]

    metrics = {
        "val_positive_images": len(positive),
        "val_negative_images": len(negative),
        "val_image_recall_at_030": (
            sum(
                row["predicted_positive"]
                for row in positive
            )
            / len(positive)
        ),
        "val_image_false_negative_count_at_030": sum(
            row["predicted_positive"] == 0
            for row in positive
        ),
        "val_negative_fpr_at_030": (
            sum(
                row["predicted_positive"]
                for row in negative
            )
            / len(negative)
        ),
        "val_negative_fp_count_at_030": sum(
            row["predicted_positive"]
            for row in negative
        ),
    }

    return metrics, detailed


def evaluate_clean_normals(
    weight: Path,
    train_args: dict[str, Any],
    variant_name: str,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
]:
    rows = read_csv(CLEAN_NORMAL_CSV)

    if len(rows) != 53:
        raise RuntimeError(
            f"清洁正常开发集应为53张，当前为{len(rows)}"
        )

    rows = sorted(
        rows,
        key=lambda row: row["image_path"],
    )
    paths = [
        row["image_path"]
        for row in rows
    ]
    scores = predict_max_scores(
        weight,
        paths,
        imgsz=int(train_args["imgsz"]),
        batch=int(train_args["batch"]),
    )

    detailed: list[dict[str, Any]] = []

    for row, score in zip(rows, scores):
        detailed.append(
            {
                "variant": variant_name,
                "image": row["image"],
                "image_path": row["image_path"],
                "scene_key": row["scene_key"],
                "baseline_difficulty_band": row["difficulty_band"],
                "baseline_reference_score": float(
                    row["max_confidence"]
                ),
                "evaluated_max_score": score,
                "false_positive_at_030": int(
                    score >= DECISION_THRESHOLD
                ),
            }
        )

    overall = summarize_scores(
        [
            row["evaluated_max_score"]
            for row in detailed
        ]
    )

    subgroup_rows: list[dict[str, Any]] = []

    for subgroup, allowed in [
        (
            "hard_and_semi",
            {
                "hard_false_alarm",
                "semi_hard",
            },
        ),
        (
            "low_confusion",
            {"low_confusion"},
        ),
        (
            "easy",
            {"easy_or_no_proposal"},
        ),
    ]:
        subgroup_scores = [
            row["evaluated_max_score"]
            for row in detailed
            if row["baseline_difficulty_band"]
            in allowed
        ]

        values = summarize_scores(
            subgroup_scores
        )
        values["subgroup"] = subgroup
        subgroup_rows.append(values)

    output: dict[str, Any] = {
        "clean_normal_count": overall["count"],
        "clean_normal_mean_score": overall["mean"],
        "clean_normal_median_score": overall["median"],
        "clean_normal_p90_score": overall["p90"],
        "clean_normal_p95_score": overall["p95"],
        "clean_normal_max_score": overall["maximum"],
        "clean_normal_fp_count_at_030": overall[
            "false_positive_count"
        ],
        "clean_normal_fpr_at_030": overall[
            "false_positive_rate"
        ],
    }

    for row in subgroup_rows:
        prefix = row["subgroup"]

        for key, value in row.items():
            if key == "subgroup":
                continue

            output[f"{prefix}_{key}"] = value

    return output, detailed


def exact_mcnemar_p(
    resolved: int,
    introduced: int,
) -> float:
    discordant = resolved + introduced

    if discordant == 0:
        return 1.0

    lower = min(resolved, introduced)
    probability = sum(
        math.comb(discordant, k)
        for k in range(lower + 1)
    ) / (2 ** discordant)

    return min(1.0, 2.0 * probability)


def bootstrap_mean_difference(
    left: np.ndarray,
    right: np.ndarray,
    seed: int,
) -> tuple[float, float, float]:
    if left.shape != right.shape:
        raise ValueError("配对数组长度不同")

    rng = np.random.default_rng(seed)
    differences = right - left
    n = differences.size

    bootstrap = np.empty(
        BOOTSTRAP_REPS,
        dtype=float,
    )

    for index in range(BOOTSTRAP_REPS):
        sample_indices = rng.integers(
            0,
            n,
            size=n,
        )
        bootstrap[index] = float(
            differences[sample_indices].mean()
        )

    return (
        float(differences.mean()),
        float(np.quantile(bootstrap, 0.025)),
        float(np.quantile(bootstrap, 0.975)),
    )


def paired_comparison(
    left_name: str,
    right_name: str,
    score_rows: list[dict[str, Any]],
    seed: int,
) -> dict[str, Any]:
    left_rows = {
        row["image_path"]: row
        for row in score_rows
        if row["variant"] == left_name
    }
    right_rows = {
        row["image_path"]: row
        for row in score_rows
        if row["variant"] == right_name
    }

    if set(left_rows) != set(right_rows):
        raise RuntimeError(
            f"{left_name}与{right_name}图像集合不一致"
        )

    paths = sorted(left_rows)
    left = np.asarray(
        [
            float(
                left_rows[path]["evaluated_max_score"]
            )
            for path in paths
        ],
        dtype=float,
    )
    right = np.asarray(
        [
            float(
                right_rows[path]["evaluated_max_score"]
            )
            for path in paths
        ],
        dtype=float,
    )

    left_fp = left >= DECISION_THRESHOLD
    right_fp = right >= DECISION_THRESHOLD

    resolved = int(
        np.sum(left_fp & ~right_fp)
    )
    introduced = int(
        np.sum(~left_fp & right_fp)
    )
    unchanged_fp = int(
        np.sum(left_fp & right_fp)
    )
    unchanged_correct = int(
        np.sum(~left_fp & ~right_fp)
    )

    difference, ci_low, ci_high = (
        bootstrap_mean_difference(
            left,
            right,
            seed=seed,
        )
    )

    tolerance = 1e-12

    return {
        "left_variant": left_name,
        "right_variant": right_name,
        "n_images": len(paths),
        "left_fp_count": int(left_fp.sum()),
        "right_fp_count": int(right_fp.sum()),
        "fp_count_difference_right_minus_left": int(
            right_fp.sum() - left_fp.sum()
        ),
        "resolved_fp": resolved,
        "introduced_fp": introduced,
        "unchanged_fp": unchanged_fp,
        "unchanged_correct": unchanged_correct,
        "mcnemar_exact_p": exact_mcnemar_p(
            resolved,
            introduced,
        ),
        "mean_score_difference_right_minus_left": difference,
        "mean_score_difference_ci95_low": ci_low,
        "mean_score_difference_ci95_high": ci_high,
        "images_score_lower_in_right": int(
            np.sum(right < left - tolerance)
        ),
        "images_score_higher_in_right": int(
            np.sum(right > left + tolerance)
        ),
        "images_score_equal": int(
            np.sum(
                np.abs(right - left)
                <= tolerance
            )
        ),
    }


def locate_best_weight(
    train_result: Any,
    run_dir: Path,
) -> Path:
    candidate = run_dir / "weights" / "best.pt"

    if candidate.is_file():
        return candidate.resolve()

    trainer = getattr(
        train_result,
        "trainer",
        None,
    )

    if trainer is not None:
        best = getattr(
            trainer,
            "best",
            None,
        )

        if best and Path(best).is_file():
            return Path(best).resolve()

    matches = sorted(
        OUT.glob(
            f"training/{run_dir.name}/weights/best.pt"
        )
    )

    if matches:
        return matches[0].resolve()

    raise FileNotFoundError(
        f"找不到best.pt：{run_dir}"
    )


def train_variant(
    variant: dict[str, Any],
    train_args: dict[str, Any],
) -> Path:
    name = variant["name"]
    data_yaml = Path(
        variant["data_yaml"]
    )

    model = YOLO(
        str(BASELINE_WEIGHT)
    )

    kwargs = dict(train_args)
    kwargs.update(
        {
            "data": str(data_yaml),
            "project": str(
                OUT / "training"
            ),
            "name": name,
        }
    )

    result = model.train(**kwargs)

    run_dir = OUT / "training" / name
    best = locate_best_weight(
        result,
        run_dir,
    )

    del result
    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return best


def main() -> None:
    print("=" * 118)
    print("Stage 10A-1 seed44受控HN筛选")
    print("=" * 118)
    print(f"脚本版本：{VERSION}")
    print(f"训练种子：{SEED}")
    print(f"基线权重：{BASELINE_WEIGHT}")
    print(f"训练参数模板：{TEMPLATE_ARGS}")
    print(f"输出目录：{OUT}")
    print("正式固定62张分割测试集和201张系统测试集：本阶段均不使用")

    required = [
        BASELINE_WEIGHT,
        TEMPLATE_ARGS,
        CLEAN_NORMAL_CSV,
    ]

    for variant in VARIANTS:
        required.append(
            Path(variant["data_yaml"])
        )
        required.append(
            Path(variant["data_yaml"]).parent
            / "dataset_manifest.csv"
        )

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    set_reproducibility(SEED)
    train_args = extract_training_args()

    write_json(
        OUT / "shared_training_args.json",
        train_args,
    )

    print("\n共享训练参数：")
    for key in sorted(train_args):
        print(f"{key}={train_args[key]}")

    model_rows: list[dict[str, Any]] = []
    all_clean_score_rows: list[
        dict[str, Any]
    ] = []
    all_val_image_rows: list[
        dict[str, Any]
    ] = []
    weights: dict[str, str] = {}

    for variant in VARIANTS:
        name = variant["name"]
        data_yaml = Path(
            variant["data_yaml"]
        )

        print("\n" + "=" * 118)
        print(f"处理：{name}")
        print("=" * 118)
        print(variant["description"])
        print(f"数据：{data_yaml}")

        if variant["train"]:
            weight = train_variant(
                variant,
                train_args,
            )
        else:
            weight = BASELINE_WEIGHT.resolve()

        weights[name] = str(weight)

        print(f"评价权重：{weight}")

        standard = evaluate_standard_val(
            weight,
            data_yaml,
            train_args,
        )
        val_image_metrics, val_details = (
            evaluate_image_level_val(
                weight,
                data_yaml,
                train_args,
            )
        )
        clean_metrics, clean_details = (
            evaluate_clean_normals(
                weight,
                train_args,
                name,
            )
        )

        for row in val_details:
            row["variant"] = name

        all_val_image_rows.extend(
            val_details
        )
        all_clean_score_rows.extend(
            clean_details
        )

        model_row = {
            "variant": name,
            "trained": int(
                variant["train"]
            ),
            "weight": str(weight),
            "data_yaml": str(data_yaml),
            "description": variant[
                "description"
            ],
            **standard,
            **val_image_metrics,
            **clean_metrics,
        }
        model_rows.append(model_row)

        print(
            f"mask mAP50-95="
            f"{standard['mask_map50_95']:.6f} | "
            f"mask recall="
            f"{standard['mask_recall']:.6f} | "
            f"val image recall@0.30="
            f"{val_image_metrics['val_image_recall_at_030']:.6f}"
        )
        print(
            f"clean normal FP="
            f"{clean_metrics['clean_normal_fp_count_at_030']}/53 | "
            f"FPR="
            f"{clean_metrics['clean_normal_fpr_at_030']:.6f} | "
            f"mean score="
            f"{clean_metrics['clean_normal_mean_score']:.6f} | "
            f"p95="
            f"{clean_metrics['clean_normal_p95_score']:.6f}"
        )

    comparisons = [
        (
            "B0_pre_hn_baseline_reference",
            "C0_random_negative_exposure_control",
        ),
        (
            "C0_random_negative_exposure_control",
            "C1_unique_hn_exposure_matched",
        ),
        (
            "C1_unique_hn_exposure_matched",
            "C2_original_weighted_hn_reproduction",
        ),
        (
            "B0_pre_hn_baseline_reference",
            "C1_unique_hn_exposure_matched",
        ),
        (
            "B0_pre_hn_baseline_reference",
            "C2_original_weighted_hn_reproduction",
        ),
    ]

    paired_rows = [
        paired_comparison(
            left,
            right,
            all_clean_score_rows,
            seed=SEED + index,
        )
        for index, (left, right) in enumerate(
            comparisons,
            start=1,
        )
    ]

    write_csv(
        OUT / "seed44_model_screening_summary.csv",
        model_rows,
    )
    write_csv(
        OUT / "clean_normal_image_scores.csv",
        all_clean_score_rows,
    )
    write_csv(
        OUT / "validation_image_level_predictions.csv",
        all_val_image_rows,
    )
    write_csv(
        OUT / "paired_clean_normal_comparisons.csv",
        paired_rows,
    )

    report = {
        "experiment": (
            "Stage 10A-1 seed44 controlled "
            "hard-negative screening"
        ),
        "script_version": VERSION,
        "seed": SEED,
        "decision_threshold": DECISION_THRESHOLD,
        "predict_conf": PREDICT_CONF,
        "predict_iou": PREDICT_IOU,
        "bootstrap_repetitions": BOOTSTRAP_REPS,
        "fixed_test_usage": {
            "segmentation_test_62_used": False,
            "system_test_201_used": False,
            "note": (
                "Only shared training validation data and the "
                "53-image clean normal development pool are used."
            ),
        },
        "shared_training_args": train_args,
        "weights": weights,
        "model_summaries": model_rows,
        "paired_clean_normal_comparisons": paired_rows,
        "interpretation_limits": [
            (
                "C0 vs C1 tests HN novelty/content plus diversity "
                "against repeated exposure to existing ordinary negatives; "
                "it does not fully isolate hardness from new-image diversity."
            ),
            (
                "C1 vs C2 cleanly tests targeted HN reweighting "
                "because unique source images and total records are matched."
            ),
            (
                "The 53-image clean normal development pool contains "
                "only seven baseline hard/semi-hard images, so this stage "
                "is screening rather than final statistical confirmation."
            ),
        ],
    }

    write_json(
        OUT
        / "stage10a1_seed44_screening_report.json",
        report,
    )

    print("\n" + "=" * 118)
    print("Stage 10A-1 seed44模型汇总")
    print("=" * 118)

    for row in model_rows:
        print(
            f"{row['variant']} | "
            f"mask_P={row['mask_precision']:.6f} | "
            f"mask_R={row['mask_recall']:.6f} | "
            f"mask_mAP50={row['mask_map50']:.6f} | "
            f"mask_mAP50-95={row['mask_map50_95']:.6f} | "
            f"val_img_R@030="
            f"{row['val_image_recall_at_030']:.6f} | "
            f"clean_FP="
            f"{row['clean_normal_fp_count_at_030']}/53 | "
            f"clean_FPR="
            f"{row['clean_normal_fpr_at_030']:.6f} | "
            f"clean_mean="
            f"{row['clean_normal_mean_score']:.6f} | "
            f"clean_p95="
            f"{row['clean_normal_p95_score']:.6f}"
        )

    print("\n" + "=" * 118)
    print("Stage 10A-1 清洁正常池配对比较")
    print("=" * 118)

    for row in paired_rows:
        print(
            f"{row['left_variant']} -> "
            f"{row['right_variant']} | "
            f"FP {row['left_fp_count']} -> "
            f"{row['right_fp_count']} | "
            f"resolved={row['resolved_fp']} | "
            f"introduced={row['introduced_fp']} | "
            f"McNemar_p="
            f"{row['mcnemar_exact_p']:.6f} | "
            f"mean_score_delta="
            f"{row['mean_score_difference_right_minus_left']:.6f} | "
            f"CI95=["
            f"{row['mean_score_difference_ci95_low']:.6f}, "
            f"{row['mean_score_difference_ci95_high']:.6f}]"
        )

    print("\n结果目录：", OUT)
    print(OUT / "seed44_model_screening_summary.csv")
    print(OUT / "paired_clean_normal_comparisons.csv")
    print(OUT / "stage10a1_seed44_screening_report.json")


if __name__ == "__main__":
    main()
