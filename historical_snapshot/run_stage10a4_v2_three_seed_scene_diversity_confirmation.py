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
from ultralytics import YOLO


ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

STAGE9B2A = (
    RUNS
    / "stage9b2a_matched_seed_pre_hn_baseline_training_v2"
)
STAGE10A1 = (
    RUNS
    / "stage10a1_seed44_controlled_hn_screening"
)
STAGE10A2 = (
    RUNS
    / "stage10a2_three_seed_c0_vs_c1_confirmation"
)
STAGE10A3 = (
    RUNS
    / "stage10a3_seed43_scene_balanced_hn_diagnostic"
)
CONTROL_ROOT = RUNS / "stage10a05_controlled_hn_datasets"
C0_ROOT = CONTROL_ROOT / "C0_random_negative_exposure_control"
SHARED_VAL_MANIFEST = C0_ROOT / "dataset_manifest.csv"

DATA_ROOT = STAGE10A3 / "datasets"
CLEAN_NORMAL_CSV = (
    RUNS
    / "stage10a025_hn_duplicate_overlap_and_control_feasibility_audit"
    / "clean_development_pool.csv"
)

OUT = (
    RUNS
    / "stage10a4_three_seed_scene_diversity_confirmation"
)

SEEDS = [42, 43, 44]
TRAIN_SEEDS = [42, 44]

R33 = "R33_random_hn_subset"
SB33 = "SB33_one_hn_per_scene"
B0 = "B0_pre_hn_baseline_reference"
C0 = "C0_random_negative_exposure_control"
C1 = "C1_unique_hn_exposure_matched"

TRAIN_VARIANTS = [R33, SB33]
REFERENCE_VARIANTS = [B0, C0, C1]
ALL_VARIANTS = REFERENCE_VARIANTS + TRAIN_VARIANTS

DEVICE = os.getenv("DEVICE", "0")
WORKERS = int(os.getenv("WORKERS", "8"))
REUSE_SEED43 = int(os.getenv("REUSE_SEED43", "1"))

PREDICT_CONF = float(os.getenv("PREDICT_CONF", "0.001"))
PREDICT_IOU = float(os.getenv("PREDICT_IOU", "0.70"))
DECISION_THRESHOLD = float(os.getenv("DECISION_THRESHOLD", "0.30"))

BOOTSTRAP_REPS = int(os.getenv("BOOTSTRAP_REPS", "50000"))
SIGNFLIP_REPS = int(os.getenv("SIGNFLIP_REPS", "100000"))
STAT_SEED = int(os.getenv("STAT_SEED", "20260804"))

VERSION = "stage10a4_v2_20260803"


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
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


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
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


def clear_memory() -> None:
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def data_yaml(variant: str) -> Path:
    path = DATA_ROOT / variant / "data.yaml"

    if not path.is_file():
        raise FileNotFoundError(path)

    return path.resolve()


def train_manifest(variant: str) -> Path:
    path = DATA_ROOT / variant / "train_manifest.csv"

    if not path.is_file():
        raise FileNotFoundError(path)

    return path.resolve()


def shared_val_manifest() -> Path:
    if not SHARED_VAL_MANIFEST.is_file():
        raise FileNotFoundError(SHARED_VAL_MANIFEST)

    return SHARED_VAL_MANIFEST.resolve()


def baseline_weight(seed: int) -> Path:
    path = (
        STAGE9B2A
        / f"seed_{seed}"
        / "seg_training"
        / f"baseline_seg_seed{seed}"
        / "weights"
        / "best.pt"
    )

    if not path.is_file():
        raise FileNotFoundError(path)

    return path.resolve()


def c0_c1_weight(
    seed: int,
    variant: str,
) -> Path:
    if seed == 44:
        path = (
            STAGE10A1
            / "training"
            / variant
            / "weights"
            / "best.pt"
        )
    else:
        path = (
            STAGE10A2
            / "training"
            / f"seed_{seed}"
            / variant
            / "weights"
            / "best.pt"
        )

    if not path.is_file():
        raise FileNotFoundError(path)

    return path.resolve()


def stage10a3_weight(variant: str) -> Path:
    path = (
        STAGE10A3
        / "training"
        / variant
        / "weights"
        / "best.pt"
    )

    if not path.is_file():
        raise FileNotFoundError(path)

    return path.resolve()


def new_weight(
    seed: int,
    variant: str,
) -> Path:
    return (
        OUT
        / "training"
        / f"seed_{seed}"
        / variant
        / "weights"
        / "best.pt"
    )


def shared_training_args(
    seed: int,
) -> dict[str, Any]:
    source = STAGE10A1 / "shared_training_args.json"
    args = read_json(source)

    for key in [
        "imgsz",
        "epochs",
        "batch",
    ]:
        if key not in args:
            raise KeyError(
                f"共享训练参数缺少：{key}"
            )

    args["device"] = DEVICE
    args["workers"] = WORKERS
    args["seed"] = seed
    args["deterministic"] = True
    args["exist_ok"] = True
    args["plots"] = True
    args["verbose"] = True
    args["resume"] = False

    return args


def verify_dataset_match() -> dict[str, Any]:
    rows: dict[str, list[dict[str, str]]] = {
        variant: read_csv(train_manifest(variant))
        for variant in TRAIN_VARIANTS
    }
    val_rows = [
        row
        for row in read_csv(shared_val_manifest())
        if row["split"] == "val"
    ]

    if len(val_rows) != 51:
        raise RuntimeError(
            f"共享验证集应为51张，当前为{len(val_rows)}"
        )

    summary: dict[str, Any] = {}

    for variant, train in rows.items():
        hn = [
            row
            for row in train
            if row["role"] == "selected_unique_hn"
        ]

        summary[variant] = {
            "train_records": len(train),
            "val_records": len(val_rows),
            "positive_records": sum(
                int(row["is_positive"])
                for row in train
            ),
            "negative_records": sum(
                int(row["is_positive"]) == 0
                for row in train
            ),
            "hn_records": len(hn),
            "hn_unique_sha256": len(
                {row["source_sha256"] for row in hn}
            ),
            "hn_unique_scenes": len(
                {row["source_scene_key"] for row in hn}
            ),
            "ordinary_repeat_records": sum(
                row["role"] == "ordinary_negative_reexposure"
                for row in train
            ),
            "val_source_keys": sorted(
                row.get("source_sha256")
                or row.get("source_image_path")
                or row["destination_image_path"]
                for row in val_rows
            ),
        }

    left = summary[R33]
    right = summary[SB33]

    checks = {
        "train_records_equal_512": left["train_records"] == right["train_records"] == 512,
        "positive_records_equal_280": left["positive_records"] == right["positive_records"] == 280,
        "negative_records_equal_232": left["negative_records"] == right["negative_records"] == 232,
        "hn_records_equal_33": left["hn_records"] == right["hn_records"] == 33,
        "hn_unique_sources_equal_33": left["hn_unique_sha256"] == right["hn_unique_sha256"] == 33,
        "ordinary_repeats_equal_50": left["ordinary_repeat_records"] == right["ordinary_repeat_records"] == 50,
        "validation_records_equal_51": left["val_records"] == right["val_records"] == 51,
        "validation_sources_identical": left["val_source_keys"] == right["val_source_keys"],
        "sb33_covers_33_scenes": right["hn_unique_scenes"] == 33,
    }

    report = {
        "summary": summary,
        "checks": checks,
        "manifest_note": (
            "Stage10A-3 stores training rows in train_manifest.csv; "
            "shared validation rows come from the controlled C0 manifest."
        ),
    }

    write_json(OUT / "dataset_match_audit.json", report)

    if not all(checks.values()):
        failed = [key for key, value in checks.items() if not value]
        raise RuntimeError(
            "数据严格匹配检查失败：" + ", ".join(failed)
        )

    return report


def train_variant(
    seed: int,
    variant: str,
) -> Path:
    set_reproducibility(seed)

    model = YOLO(
        str(baseline_weight(seed))
    )
    args = shared_training_args(seed)
    args.update(
        {
            "data": str(data_yaml(variant)),
            "project": str(
                OUT
                / "training"
                / f"seed_{seed}"
            ),
            "name": variant,
        }
    )

    print("\n" + "=" * 118)
    print(
        f"训练 seed={seed} | "
        f"variant={variant}"
    )
    print("=" * 118)
    print(
        f"初始化权重：{baseline_weight(seed)}"
    )
    print(f"训练数据：{data_yaml(variant)}")

    model.train(**args)

    best = new_weight(seed, variant)

    if not best.is_file():
        raise FileNotFoundError(best)

    del model
    clear_memory()

    print(f"best.pt：{best}")
    return best.resolve()


def resolve_weight(
    seed: int,
    variant: str,
) -> Path:
    if variant == B0:
        return baseline_weight(seed)

    if variant in {C0, C1}:
        return c0_c1_weight(
            seed,
            variant,
        )

    if (
        seed == 43
        and REUSE_SEED43
        and variant in TRAIN_VARIANTS
    ):
        return stage10a3_weight(variant)

    path = new_weight(seed, variant)

    if not path.is_file():
        raise FileNotFoundError(path)

    return path.resolve()


def metric_value(
    metrics: Any,
    task: str,
    attribute: str,
) -> float:
    component = getattr(
        metrics,
        task,
        None,
    )

    if component is None:
        return float("nan")

    value = getattr(
        component,
        attribute,
        None,
    )

    if value is None:
        return float("nan")

    return float(value)


def evaluate_standard_val(
    weight: Path,
    yaml_path: Path,
    args: dict[str, Any],
) -> dict[str, float]:
    model = YOLO(str(weight))

    metrics = model.val(
        data=str(yaml_path),
        split="val",
        imgsz=int(args["imgsz"]),
        batch=int(args["batch"]),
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
    clear_memory()

    return output


def predict_max_scores(
    weight: Path,
    image_paths: list[str],
    args: dict[str, Any],
) -> list[float]:
    model = YOLO(str(weight))

    results = model.predict(
        source=image_paths,
        imgsz=int(args["imgsz"]),
        batch=int(args["batch"]),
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

        confidence = (
            boxes.conf.detach()
            .float()
            .cpu()
            .numpy()
        )
        scores.append(
            float(confidence.max())
        )

    if len(scores) != len(image_paths):
        raise RuntimeError(
            f"预测结果数量错误："
            f"{len(scores)}/{len(image_paths)}"
        )

    del model
    clear_memory()

    return scores


def shared_val_rows() -> list[dict[str, str]]:
    rows = read_csv(shared_val_manifest())
    val = [row for row in rows if row["split"] == "val"]

    if len(val) != 51:
        raise RuntimeError(
            f"验证集应为51张，当前为{len(val)}"
        )

    return sorted(
        val,
        key=lambda row: (
            row.get("source_image_path", ""),
            row["destination_image_path"],
        ),
    )


def evaluate_val_image_level(
    seed: int,
    variant: str,
    weight: Path,
    args: dict[str, Any],
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
]:
    rows = shared_val_rows()
    paths = [
        row["destination_image_path"]
        for row in rows
    ]
    scores = predict_max_scores(
        weight,
        paths,
        args,
    )

    details: list[dict[str, Any]] = []

    for row, score in zip(rows, scores):
        is_positive = int(
            row["is_positive"]
        )
        predicted = int(
            score >= DECISION_THRESHOLD
        )

        details.append(
            {
                "seed": seed,
                "variant": variant,
                "image_path": (
                    row[
                        "destination_image_path"
                    ]
                ),
                "source_image_path": (
                    row["source_image_path"]
                ),
                "source_image": row[
                    "source_image"
                ],
                "is_positive": is_positive,
                "max_score": score,
                "predicted_positive": predicted,
            }
        )

    positives = [
        row
        for row in details
        if row["is_positive"] == 1
    ]
    negatives = [
        row
        for row in details
        if row["is_positive"] == 0
    ]

    metrics = {
        "val_positive_images": len(
            positives
        ),
        "val_negative_images": len(
            negatives
        ),
        "val_image_recall_at_030": (
            sum(
                row["predicted_positive"]
                for row in positives
            )
            / len(positives)
        ),
        "val_image_fn_count_at_030": sum(
            row["predicted_positive"] == 0
            for row in positives
        ),
        "val_negative_fpr_at_030": (
            sum(
                row["predicted_positive"]
                for row in negatives
            )
            / len(negatives)
        ),
        "val_negative_fp_count_at_030": sum(
            row["predicted_positive"]
            for row in negatives
        ),
    }

    return metrics, details


def evaluate_clean_normals(
    seed: int,
    variant: str,
    weight: Path,
    args: dict[str, Any],
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
]:
    rows = read_csv(CLEAN_NORMAL_CSV)

    if len(rows) != 53:
        raise RuntimeError(
            "清洁正常开发集应为53张，"
            f"当前为{len(rows)}"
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
        args,
    )

    details: list[dict[str, Any]] = []

    for row, score in zip(rows, scores):
        details.append(
            {
                "seed": seed,
                "variant": variant,
                "image": row["image"],
                "image_path": row[
                    "image_path"
                ],
                "scene_key": row[
                    "scene_key"
                ],
                "baseline_difficulty_band": (
                    row["difficulty_band"]
                ),
                "baseline_reference_score": (
                    float(
                        row[
                            "max_confidence"
                        ]
                    )
                ),
                "evaluated_max_score": score,
                "false_positive_at_030": int(
                    score
                    >= DECISION_THRESHOLD
                ),
            }
        )

    array = np.asarray(
        [
            row["evaluated_max_score"]
            for row in details
        ],
        dtype=float,
    )
    fp = (
        array >= DECISION_THRESHOLD
    )

    metrics = {
        "clean_normal_images": len(
            details
        ),
        "clean_normal_fp_count_at_030": int(
            fp.sum()
        ),
        "clean_normal_fpr_at_030": float(
            fp.mean()
        ),
        "clean_normal_mean_score": float(
            array.mean()
        ),
        "clean_normal_median_score": float(
            np.median(array)
        ),
        "clean_normal_p90_score": float(
            np.quantile(array, 0.90)
        ),
        "clean_normal_p95_score": float(
            np.quantile(array, 0.95)
        ),
        "clean_normal_max_score": float(
            array.max()
        ),
    }

    return metrics, details


def evaluate_models() -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    model_rows: list[
        dict[str, Any]
    ] = []
    clean_rows: list[
        dict[str, Any]
    ] = []
    val_rows: list[
        dict[str, Any]
    ] = []

    for seed in SEEDS:
        args = shared_training_args(seed)

        for variant in ALL_VARIANTS:
            weight = resolve_weight(
                seed,
                variant,
            )
            yaml_path = data_yaml(
                variant
                if variant in TRAIN_VARIANTS
                else SB33
            )

            print("\n" + "=" * 118)
            print(
                f"评价 seed={seed} | "
                f"variant={variant}"
            )
            print("=" * 118)
            print(f"权重：{weight}")

            standard = evaluate_standard_val(
                weight,
                yaml_path,
                args,
            )
            val_metrics, val_details = (
                evaluate_val_image_level(
                    seed,
                    variant,
                    weight,
                    args,
                )
            )
            clean_metrics, clean_details = (
                evaluate_clean_normals(
                    seed,
                    variant,
                    weight,
                    args,
                )
            )

            row = {
                "seed": seed,
                "variant": variant,
                "weight": str(weight),
                "data_yaml": str(
                    yaml_path
                ),
                **standard,
                **val_metrics,
                **clean_metrics,
            }
            model_rows.append(row)
            val_rows.extend(val_details)
            clean_rows.extend(
                clean_details
            )

            print(
                f"mask_P="
                f"{row['mask_precision']:.6f} | "
                f"mask_R="
                f"{row['mask_recall']:.6f} | "
                f"mask_mAP50-95="
                f"{row['mask_map50_95']:.6f} | "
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

    return (
        model_rows,
        clean_rows,
        val_rows,
    )


def exact_mcnemar_p(
    resolved: int,
    introduced: int,
) -> float:
    discordant = (
        resolved + introduced
    )

    if discordant == 0:
        return 1.0

    lower = min(
        resolved,
        introduced,
    )
    probability = sum(
        math.comb(
            discordant,
            index,
        )
        for index in range(
            lower + 1
        )
    ) / (2 ** discordant)

    return min(
        1.0,
        2.0 * probability,
    )


def bootstrap_paired_mean(
    differences: np.ndarray,
    seed: int,
) -> tuple[
    float,
    float,
    float,
]:
    rng = np.random.default_rng(seed)
    n = differences.size
    values = np.empty(
        BOOTSTRAP_REPS,
        dtype=float,
    )

    for index in range(
        BOOTSTRAP_REPS
    ):
        selected = rng.integers(
            0,
            n,
            size=n,
        )
        values[index] = float(
            differences[selected].mean()
        )

    return (
        float(differences.mean()),
        float(
            np.quantile(
                values,
                0.025,
            )
        ),
        float(
            np.quantile(
                values,
                0.975,
            )
        ),
    )


def paired_seed_comparisons(
    clean_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output: list[
        dict[str, Any]
    ] = []

    for seed in SEEDS:
        random_rows = {
            row["image_path"]: row
            for row in clean_rows
            if row["seed"] == seed
            and row["variant"] == R33
        }
        scene_rows = {
            row["image_path"]: row
            for row in clean_rows
            if row["seed"] == seed
            and row["variant"] == SB33
        }

        if set(random_rows) != set(
            scene_rows
        ):
            raise RuntimeError(
                f"seed{seed}的R33与SB33"
                "图像集合不一致"
            )

        paths = sorted(random_rows)
        left = np.asarray(
            [
                float(
                    random_rows[path][
                        "evaluated_max_score"
                    ]
                )
                for path in paths
            ],
            dtype=float,
        )
        right = np.asarray(
            [
                float(
                    scene_rows[path][
                        "evaluated_max_score"
                    ]
                )
                for path in paths
            ],
            dtype=float,
        )

        left_fp = (
            left >= DECISION_THRESHOLD
        )
        right_fp = (
            right >= DECISION_THRESHOLD
        )

        resolved = int(
            np.sum(
                left_fp & ~right_fp
            )
        )
        introduced = int(
            np.sum(
                ~left_fp & right_fp
            )
        )

        difference, ci_low, ci_high = (
            bootstrap_paired_mean(
                right - left,
                seed=STAT_SEED + seed,
            )
        )

        output.append(
            {
                "seed": seed,
                "left_variant": R33,
                "right_variant": SB33,
                "n_images": len(paths),
                "left_fp_count": int(
                    left_fp.sum()
                ),
                "right_fp_count": int(
                    right_fp.sum()
                ),
                "fp_difference_right_minus_left": int(
                    right_fp.sum()
                    - left_fp.sum()
                ),
                "resolved_fp": resolved,
                "introduced_fp": introduced,
                "mcnemar_exact_p": (
                    exact_mcnemar_p(
                        resolved,
                        introduced,
                    )
                ),
                "mean_score_difference_right_minus_left": (
                    difference
                ),
                "mean_score_difference_ci95_low": ci_low,
                "mean_score_difference_ci95_high": ci_high,
                "images_score_lower_in_right": int(
                    np.sum(right < left)
                ),
                "images_score_higher_in_right": int(
                    np.sum(right > left)
                ),
                "images_score_equal": int(
                    np.sum(right == left)
                ),
            }
        )

    return output


def mean_std(
    values: list[float],
) -> tuple[float, float]:
    if len(values) == 1:
        return float(values[0]), 0.0

    return (
        float(statistics.mean(values)),
        float(statistics.stdev(values)),
    )


def aggregate_models(
    model_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    metrics = [
        "mask_precision",
        "mask_recall",
        "mask_map50",
        "mask_map50_95",
        "val_image_recall_at_030",
        "val_image_fn_count_at_030",
        "clean_normal_fp_count_at_030",
        "clean_normal_fpr_at_030",
        "clean_normal_mean_score",
        "clean_normal_p95_score",
    ]

    output: list[
        dict[str, Any]
    ] = []

    for variant in ALL_VARIANTS:
        rows = [
            row
            for row in model_rows
            if row["variant"] == variant
        ]

        if len(rows) != len(SEEDS):
            raise RuntimeError(
                f"{variant}应有3个种子，"
                f"当前为{len(rows)}"
            )

        summary: dict[str, Any] = {
            "variant": variant,
            "n_seeds": len(rows),
        }

        for metric in metrics:
            mean, std = mean_std(
                [
                    float(row[metric])
                    for row in rows
                ]
            )
            summary[
                f"{metric}_mean"
            ] = mean
            summary[
                f"{metric}_std"
            ] = std

        output.append(summary)

    return output


def signflip_pvalue(
    values: np.ndarray,
    seed: int,
) -> float:
    nonzero = values[
        np.abs(values) > 1e-15
    ]

    if nonzero.size == 0:
        return 1.0

    observed = abs(
        float(nonzero.mean())
    )

    if nonzero.size <= 20:
        total = 2 ** nonzero.size
        extreme = 0

        for mask in range(total):
            signs = np.ones(
                nonzero.size,
                dtype=float,
            )

            for index in range(
                nonzero.size
            ):
                if (
                    mask
                    >> index
                ) & 1:
                    signs[index] = -1.0

            statistic = abs(
                float(
                    (
                        nonzero
                        * signs
                    ).mean()
                )
            )

            if (
                statistic
                >= observed - 1e-15
            ):
                extreme += 1

        return extreme / total

    rng = np.random.default_rng(seed)
    extreme = 0

    for _ in range(
        SIGNFLIP_REPS
    ):
        signs = rng.choice(
            [-1.0, 1.0],
            size=nonzero.size,
        )
        statistic = abs(
            float(
                (
                    nonzero
                    * signs
                ).mean()
            )
        )

        if statistic >= observed:
            extreme += 1

    return (
        extreme + 1
    ) / (
        SIGNFLIP_REPS + 1
    )


def image_cluster_statistics(
    clean_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    records: dict[
        tuple[str, int, str],
        dict[str, Any],
    ] = {}

    for row in clean_rows:
        if row["variant"] not in {
            R33,
            SB33,
        }:
            continue

        key = (
            row["image_path"],
            int(row["seed"]),
            row["variant"],
        )
        records[key] = row

    images = sorted(
        {
            row["image_path"]
            for row in clean_rows
            if row["variant"] == R33
        }
    )

    if len(images) != 53:
        raise RuntimeError(
            f"应有53个独立正常图像，"
            f"当前为{len(images)}"
        )

    cluster_rows: list[
        dict[str, Any]
    ] = []

    for image_path in images:
        score_differences: list[
            float
        ] = []
        fpr_differences: list[
            float
        ] = []

        for seed in SEEDS:
            random_row = records[
                (
                    image_path,
                    seed,
                    R33,
                )
            ]
            scene_row = records[
                (
                    image_path,
                    seed,
                    SB33,
                )
            ]

            score_differences.append(
                float(
                    scene_row[
                        "evaluated_max_score"
                    ]
                )
                - float(
                    random_row[
                        "evaluated_max_score"
                    ]
                )
            )
            fpr_differences.append(
                int(
                    scene_row[
                        "false_positive_at_030"
                    ]
                )
                - int(
                    random_row[
                        "false_positive_at_030"
                    ]
                )
            )

        cluster_rows.append(
            {
                "image_path": image_path,
                "image": Path(
                    image_path
                ).name,
                "score_delta_mean_across_seeds": float(
                    np.mean(
                        score_differences
                    )
                ),
                "fpr_delta_mean_across_seeds": float(
                    np.mean(
                        fpr_differences
                    )
                ),
                "score_delta_seed42": score_differences[0],
                "score_delta_seed43": score_differences[1],
                "score_delta_seed44": score_differences[2],
                "fpr_delta_seed42": fpr_differences[0],
                "fpr_delta_seed43": fpr_differences[1],
                "fpr_delta_seed44": fpr_differences[2],
            }
        )

    score_cluster = np.asarray(
        [
            row[
                "score_delta_mean_across_seeds"
            ]
            for row in cluster_rows
        ],
        dtype=float,
    )
    fpr_cluster = np.asarray(
        [
            row[
                "fpr_delta_mean_across_seeds"
            ]
            for row in cluster_rows
        ],
        dtype=float,
    )

    score_mean, score_low, score_high = (
        bootstrap_paired_mean(
            score_cluster,
            seed=STAT_SEED + 100,
        )
    )
    fpr_mean, fpr_low, fpr_high = (
        bootstrap_paired_mean(
            fpr_cluster,
            seed=STAT_SEED + 200,
        )
    )

    summary = [
        {
            "metric": "normal_fpr_delta_SB33_minus_R33",
            "cluster_unit": "image",
            "n_image_clusters": len(
                cluster_rows
            ),
            "n_seed_image_pairs": (
                len(cluster_rows)
                * len(SEEDS)
            ),
            "mean_delta": fpr_mean,
            "ci95_low": fpr_low,
            "ci95_high": fpr_high,
            "signflip_p": signflip_pvalue(
                fpr_cluster,
                seed=STAT_SEED + 300,
            ),
        },
        {
            "metric": "normal_score_delta_SB33_minus_R33",
            "cluster_unit": "image",
            "n_image_clusters": len(
                cluster_rows
            ),
            "n_seed_image_pairs": (
                len(cluster_rows)
                * len(SEEDS)
            ),
            "mean_delta": score_mean,
            "ci95_low": score_low,
            "ci95_high": score_high,
            "signflip_p": signflip_pvalue(
                score_cluster,
                seed=STAT_SEED + 400,
            ),
        },
    ]

    write_csv(
        OUT
        / "image_cluster_r33_vs_sb33_details.csv",
        cluster_rows,
    )

    return summary


def confirmation_gate(
    model_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    cluster_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    by_key = {
        (
            int(row["seed"]),
            row["variant"],
        ): row
        for row in model_rows
    }

    per_seed: dict[
        int,
        dict[str, float],
    ] = {}

    for seed in SEEDS:
        random_row = by_key[
            (seed, R33)
        ]
        scene_row = by_key[
            (seed, SB33)
        ]

        per_seed[seed] = {
            "fpr_delta": (
                float(
                    scene_row[
                        "clean_normal_fpr_at_030"
                    ]
                )
                - float(
                    random_row[
                        "clean_normal_fpr_at_030"
                    ]
                )
            ),
            "mean_score_delta": (
                float(
                    scene_row[
                        "clean_normal_mean_score"
                    ]
                )
                - float(
                    random_row[
                        "clean_normal_mean_score"
                    ]
                )
            ),
            "val_image_recall_delta": (
                float(
                    scene_row[
                        "val_image_recall_at_030"
                    ]
                )
                - float(
                    random_row[
                        "val_image_recall_at_030"
                    ]
                )
            ),
            "mask_recall_delta": (
                float(
                    scene_row[
                        "mask_recall"
                    ]
                )
                - float(
                    random_row[
                        "mask_recall"
                    ]
                )
            ),
            "mask_map50_95_delta": (
                float(
                    scene_row[
                        "mask_map50_95"
                    ]
                )
                - float(
                    random_row[
                        "mask_map50_95"
                    ]
                )
            ),
        }

    seeds_fpr_not_worse = sum(
        values["fpr_delta"]
        <= 1e-12
        for values in per_seed.values()
    )
    seeds_fpr_better = sum(
        values["fpr_delta"]
        < -1e-12
        for values in per_seed.values()
    )
    seeds_mean_score_lower = sum(
        values["mean_score_delta"]
        < 0
        for values in per_seed.values()
    )

    mean_fpr_delta = float(
        statistics.mean(
            values["fpr_delta"]
            for values in per_seed.values()
        )
    )
    mean_score_delta = float(
        statistics.mean(
            values[
                "mean_score_delta"
            ]
            for values in per_seed.values()
        )
    )
    mean_mask_recall_delta = float(
        statistics.mean(
            values[
                "mask_recall_delta"
            ]
            for values in per_seed.values()
        )
    )
    mean_mask_map_delta = float(
        statistics.mean(
            values[
                "mask_map50_95_delta"
            ]
            for values in per_seed.values()
        )
    )

    no_val_image_recall_loss = all(
        values[
            "val_image_recall_delta"
        ]
        >= -1e-12
        for values in per_seed.values()
    )

    total_resolved = sum(
        int(row["resolved_fp"])
        for row in paired_rows
    )
    total_introduced = sum(
        int(row["introduced_fp"])
        for row in paired_rows
    )

    pass_gate = (
        seeds_fpr_not_worse >= 2
        and seeds_mean_score_lower >= 2
        and mean_fpr_delta < 0
        and mean_score_delta < 0
        and no_val_image_recall_loss
        and mean_mask_recall_delta >= -0.02
        and mean_mask_map_delta >= -0.005
        and total_introduced
        <= total_resolved
    )

    cluster_by_metric = {
        row["metric"]: row
        for row in cluster_rows
    }

    return {
        "pass_three_seed_scene_diversity_gate": bool(
            pass_gate
        ),
        "seeds_fpr_not_worse": int(
            seeds_fpr_not_worse
        ),
        "seeds_fpr_better": int(
            seeds_fpr_better
        ),
        "seeds_mean_score_lower": int(
            seeds_mean_score_lower
        ),
        "mean_fpr_delta_SB33_minus_R33": (
            mean_fpr_delta
        ),
        "mean_score_delta_SB33_minus_R33": (
            mean_score_delta
        ),
        "mean_mask_recall_delta_SB33_minus_R33": (
            mean_mask_recall_delta
        ),
        "mean_mask_map50_95_delta_SB33_minus_R33": (
            mean_mask_map_delta
        ),
        "no_val_image_recall_loss": bool(
            no_val_image_recall_loss
        ),
        "total_resolved_fp": int(
            total_resolved
        ),
        "total_introduced_fp": int(
            total_introduced
        ),
        "per_seed_deltas": per_seed,
        "cluster_fpr_statistics": (
            cluster_by_metric[
                "normal_fpr_delta_SB33_minus_R33"
            ]
        ),
        "cluster_score_statistics": (
            cluster_by_metric[
                "normal_score_delta_SB33_minus_R33"
            ]
        ),
        "prelocked_criteria": {
            "fpr_not_worse_in_at_least_2_of_3_seeds": True,
            "normal_mean_score_lower_in_at_least_2_of_3_seeds": True,
            "mean_fpr_delta_below_zero": True,
            "mean_score_delta_below_zero": True,
            "no_validation_image_recall_loss": True,
            "mean_mask_recall_delta_at_least_minus_0_02": True,
            "mean_mask_map50_95_delta_at_least_minus_0_005": True,
            "introduced_fp_not_more_than_resolved_fp": True,
        },
        "interpretation": (
            "Passing supports scene-diverse HN selection as a "
            "stable training mechanism and justifies testing a "
            "scene-aware curriculum. It does not yet establish "
            "the curriculum method itself or permit fixed-test "
            "model selection."
        ),
    }


def main() -> None:
    print("=" * 118)
    print(
        "Stage 10A-4 三随机种子场景多样性HN确认"
    )
    print("=" * 118)
    print(f"脚本版本：{VERSION}")
    print(f"训练种子：{TRAIN_SEEDS}")
    print(
        f"复用seed43结果："
        f"{bool(REUSE_SEED43)}"
    )
    print(f"输出目录：{OUT}")
    print(
        "固定62张分割测试集与201张系统测试集："
        "均不使用"
    )
    print(
        "主比较：R33随机33张HN vs "
        "SB33每个源场景1张HN"
    )

    required = [
        data_yaml(R33),
        data_yaml(SB33),
        train_manifest(R33),
        train_manifest(SB33),
        shared_val_manifest(),
        CLEAN_NORMAL_CSV,
        STAGE10A1
        / "shared_training_args.json",
    ]

    for seed in SEEDS:
        required.extend(
            [
                baseline_weight(seed),
                c0_c1_weight(seed, C0),
                c0_c1_weight(seed, C1),
            ]
        )

    if REUSE_SEED43:
        required.extend(
            [
                stage10a3_weight(R33),
                stage10a3_weight(SB33),
            ]
        )

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    audit = verify_dataset_match()

    print("\n" + "=" * 118)
    print("Stage 10A-4 数据严格匹配审计")
    print("=" * 118)

    for variant in TRAIN_VARIANTS:
        row = audit["summary"][
            variant
        ]
        print(
            f"{variant} | "
            f"train={row['train_records']} | "
            f"positive={row['positive_records']} | "
            f"negative={row['negative_records']} | "
            f"HN={row['hn_records']} | "
            f"HN_scenes="
            f"{row['hn_unique_scenes']} | "
            f"ordinary_repeat="
            f"{row['ordinary_repeat_records']}"
        )

    for seed in TRAIN_SEEDS:
        for variant in TRAIN_VARIANTS:
            train_variant(
                seed,
                variant,
            )

    (
        model_rows,
        clean_rows,
        val_rows,
    ) = evaluate_models()

    paired_rows = paired_seed_comparisons(
        clean_rows
    )
    aggregate_rows = aggregate_models(
        model_rows
    )
    cluster_rows = image_cluster_statistics(
        clean_rows
    )
    gate = confirmation_gate(
        model_rows,
        paired_rows,
        cluster_rows,
    )

    write_csv(
        OUT / "per_seed_model_metrics.csv",
        model_rows,
    )
    write_csv(
        OUT
        / "per_seed_r33_vs_sb33_paired.csv",
        paired_rows,
    )
    write_csv(
        OUT
        / "three_seed_aggregate_summary.csv",
        aggregate_rows,
    )
    write_csv(
        OUT
        / "image_cluster_r33_vs_sb33_statistics.csv",
        cluster_rows,
    )
    write_csv(
        OUT
        / "clean_normal_image_scores.csv",
        clean_rows,
    )
    write_csv(
        OUT
        / "validation_image_level_predictions.csv",
        val_rows,
    )
    write_json(
        OUT / "confirmation_gate.json",
        gate,
    )

    report = {
        "experiment": (
            "Stage 10A-4 three-seed "
            "scene-diverse hard-negative confirmation"
        ),
        "script_version": VERSION,
        "seeds": SEEDS,
        "trained_seeds": TRAIN_SEEDS,
        "reused_seed43": bool(
            REUSE_SEED43
        ),
        "fixed_test_usage": {
            "segmentation_test_62_used": False,
            "system_test_201_used": False,
        },
        "dataset_audit": audit,
        "per_seed_metrics": model_rows,
        "per_seed_paired": paired_rows,
        "aggregate": aggregate_rows,
        "image_cluster_statistics": cluster_rows,
        "confirmation_gate": gate,
        "interpretation_limits": [
            (
                "The experiment confirms only scene-diverse "
                "HN selection, not curriculum learning."
            ),
            (
                "R33 and SB33 have matched HN count, "
                "ordinary-negative exposure and total records."
            ),
            (
                "The 53-image clean normal pool is a "
                "development set, not the fixed test set."
            ),
            (
                "A positive result permits a later "
                "predefined curriculum experiment without "
                "using fixed-test results for selection."
            ),
        ],
    }
    write_json(
        OUT / "stage10a4_three_seed_report.json",
        report,
    )

    print("\n" + "=" * 118)
    print(
        "Stage 10A-4 每种子R33 vs SB33"
    )
    print("=" * 118)

    by_key = {
        (
            int(row["seed"]),
            row["variant"],
        ): row
        for row in model_rows
    }

    for comparison in paired_rows:
        seed = int(
            comparison["seed"]
        )
        random_row = by_key[
            (seed, R33)
        ]
        scene_row = by_key[
            (seed, SB33)
        ]

        print(
            f"seed={seed} | "
            f"FP "
            f"{comparison['left_fp_count']} -> "
            f"{comparison['right_fp_count']} | "
            f"resolved="
            f"{comparison['resolved_fp']} | "
            f"introduced="
            f"{comparison['introduced_fp']} | "
            f"mean_score_delta="
            f"{comparison['mean_score_difference_right_minus_left']:.6f} | "
            f"val_img_R "
            f"{random_row['val_image_recall_at_030']:.6f} -> "
            f"{scene_row['val_image_recall_at_030']:.6f} | "
            f"mask_R "
            f"{random_row['mask_recall']:.6f} -> "
            f"{scene_row['mask_recall']:.6f} | "
            f"mask_mAP50-95 "
            f"{random_row['mask_map50_95']:.6f} -> "
            f"{scene_row['mask_map50_95']:.6f}"
        )

    print("\n" + "=" * 118)
    print("Stage 10A-4 三种子均值")
    print("=" * 118)

    for row in aggregate_rows:
        print(
            f"{row['variant']} | "
            f"mask_R="
            f"{row['mask_recall_mean']:.6f}"
            f"±{row['mask_recall_std']:.6f} | "
            f"mask_mAP50-95="
            f"{row['mask_map50_95_mean']:.6f}"
            f"±{row['mask_map50_95_std']:.6f} | "
            f"val_img_R="
            f"{row['val_image_recall_at_030_mean']:.6f}"
            f"±{row['val_image_recall_at_030_std']:.6f} | "
            f"clean_FP="
            f"{row['clean_normal_fp_count_at_030_mean']:.3f}"
            f"±{row['clean_normal_fp_count_at_030_std']:.3f} | "
            f"clean_FPR="
            f"{row['clean_normal_fpr_at_030_mean']:.6f}"
            f"±{row['clean_normal_fpr_at_030_std']:.6f} | "
            f"clean_mean="
            f"{row['clean_normal_mean_score_mean']:.6f}"
            f"±{row['clean_normal_mean_score_std']:.6f}"
        )

    print("\n" + "=" * 118)
    print(
        "Stage 10A-4 图像聚类配对统计"
    )
    print("=" * 118)

    for row in cluster_rows:
        print(
            f"{row['metric']} | "
            f"mean_delta="
            f"{row['mean_delta']:.6f} | "
            f"CI95=["
            f"{row['ci95_low']:.6f}, "
            f"{row['ci95_high']:.6f}] | "
            f"signflip_p="
            f"{row['signflip_p']:.6f}"
        )

    print("\n" + "=" * 118)
    print("Stage 10A-4 确认门槛")
    print("=" * 118)

    for key, value in gate.items():
        if key in {
            "per_seed_deltas",
            "prelocked_criteria",
            "cluster_fpr_statistics",
            "cluster_score_statistics",
        }:
            print(
                f"{key}="
                + json.dumps(
                    value,
                    ensure_ascii=False,
                )
            )
        else:
            print(f"{key}={value}")

    print("\n结果目录：", OUT)

    for filename in [
        "per_seed_model_metrics.csv",
        "per_seed_r33_vs_sb33_paired.csv",
        "three_seed_aggregate_summary.csv",
        "image_cluster_r33_vs_sb33_statistics.csv",
        "confirmation_gate.json",
        "stage10a4_three_seed_report.json",
    ]:
        print(OUT / filename)


if __name__ == "__main__":
    main()
