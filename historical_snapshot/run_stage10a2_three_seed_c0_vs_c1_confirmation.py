from __future__ import annotations

import csv
import gc
import json
import math
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from ultralytics import YOLO


ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

DATA_ROOT = RUNS / "stage10a05_controlled_hn_datasets"
STAGE10A1 = RUNS / "stage10a1_seed44_controlled_hn_screening"
OUT = RUNS / "stage10a2_three_seed_c0_vs_c1_confirmation"

CLEAN_NORMAL_CSV = (
    RUNS
    / "stage10a025_hn_duplicate_overlap_and_control_feasibility_audit"
    / "clean_development_pool.csv"
)

BASELINE_ROOT = (
    RUNS
    / "stage9b2a_matched_seed_pre_hn_baseline_training_v2"
)

SEEDS = [42, 43, 44]
DEVICE = os.getenv("DEVICE", "0")
WORKERS = int(os.getenv("WORKERS", "8"))
BOOTSTRAP_REPS = int(os.getenv("BOOTSTRAP_REPS", "50000"))
SIGNFLIP_REPS = int(os.getenv("SIGNFLIP_REPS", "100000"))
PREDICT_CONF = float(os.getenv("PREDICT_CONF", "0.001"))
PREDICT_IOU = float(os.getenv("PREDICT_IOU", "0.70"))
DECISION_THRESHOLD = float(os.getenv("DECISION_THRESHOLD", "0.30"))
REUSE_SEED44 = os.getenv("REUSE_SEED44", "1") == "1"

VERSION = "stage10a2_v1_20260802"

VARIANTS = {
    "B0_pre_hn_baseline_reference": {
        "train": False,
        "data_yaml": (
            DATA_ROOT
            / "C0_random_negative_exposure_control"
            / "data.yaml"
        ),
        "description": "Matched pre-HN baseline reference.",
    },
    "C0_random_negative_exposure_control": {
        "train": True,
        "data_yaml": (
            DATA_ROOT
            / "C0_random_negative_exposure_control"
            / "data.yaml"
        ),
        "description": (
            "Base data plus 83 repeated ordinary-negative exposures."
        ),
    },
    "C1_unique_hn_exposure_matched": {
        "train": True,
        "data_yaml": (
            DATA_ROOT
            / "C1_unique_hn_exposure_matched"
            / "data.yaml"
        ),
        "description": (
            "Base data plus 63 unique hard negatives and "
            "20 repeated ordinary-negative exposures."
        ),
    },
}


def read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)

    value = yaml.safe_load(path.read_text(encoding="utf-8"))

    if not isinstance(value, dict):
        raise ValueError(f"YAML不是字典：{path}")

    return value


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

    with path.open("r", encoding="utf-8-sig", newline="") as file:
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

    with path.open("w", encoding="utf-8-sig", newline="") as file:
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


def baseline_weight(seed: int) -> Path:
    path = (
        BASELINE_ROOT
        / f"seed_{seed}"
        / "seg_training"
        / f"baseline_seg_seed{seed}"
        / "weights"
        / "best.pt"
    )

    if not path.is_file():
        raise FileNotFoundError(path)

    return path.resolve()


def shared_training_args() -> dict[str, Any]:
    path = STAGE10A1 / "shared_training_args.json"
    args = read_json(path)

    for key in ["imgsz", "epochs", "batch"]:
        if key not in args:
            raise KeyError(f"共享训练参数缺少：{key}")

    args["device"] = DEVICE
    args["workers"] = WORKERS
    args["deterministic"] = True
    args["exist_ok"] = True
    args["plots"] = True
    args["verbose"] = True
    args["resume"] = False

    return args


def val_rows(data_yaml: Path) -> list[dict[str, str]]:
    manifest = read_csv(data_yaml.parent / "dataset_manifest.csv")
    rows = [row for row in manifest if row["split"] == "val"]

    if len(rows) != 51:
        raise RuntimeError(f"验证集应为51张，当前为{len(rows)}")

    return sorted(rows, key=lambda row: row["destination_image_path"])


def metric_value(metrics: Any, task: str, attribute: str) -> float:
    component = getattr(metrics, task, None)

    if component is None:
        return float("nan")

    value = getattr(component, attribute, None)

    if value is None:
        return float("nan")

    return float(value)


def clear_memory() -> None:
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def evaluate_standard_val(
    weight: Path,
    data_yaml: Path,
    args: dict[str, Any],
) -> dict[str, float]:
    model = YOLO(str(weight))

    metrics = model.val(
        data=str(data_yaml),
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
        "box_precision": metric_value(metrics, "box", "mp"),
        "box_recall": metric_value(metrics, "box", "mr"),
        "box_map50": metric_value(metrics, "box", "map50"),
        "box_map50_95": metric_value(metrics, "box", "map"),
        "mask_precision": metric_value(metrics, "seg", "mp"),
        "mask_recall": metric_value(metrics, "seg", "mr"),
        "mask_map50": metric_value(metrics, "seg", "map50"),
        "mask_map50_95": metric_value(metrics, "seg", "map"),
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
        scores.append(float(confidence.max()))

    if len(scores) != len(image_paths):
        raise RuntimeError(
            f"预测数量错误：{len(scores)}/{len(image_paths)}"
        )

    del model
    clear_memory()
    return scores


def evaluate_val_image_level(
    weight: Path,
    data_yaml: Path,
    args: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = val_rows(data_yaml)
    paths = [row["destination_image_path"] for row in rows]
    scores = predict_max_scores(weight, paths, args)

    details: list[dict[str, Any]] = []

    for row, score in zip(rows, scores):
        is_positive = int(row["is_positive"])
        predicted = int(score >= DECISION_THRESHOLD)

        details.append(
            {
                "image_path": row["destination_image_path"],
                "source_image_path": row["source_image_path"],
                "source_image": row["source_image"],
                "is_positive": is_positive,
                "max_score": score,
                "predicted_positive": predicted,
            }
        )

    positives = [row for row in details if row["is_positive"] == 1]
    negatives = [row for row in details if row["is_positive"] == 0]

    metrics = {
        "val_positive_images": len(positives),
        "val_negative_images": len(negatives),
        "val_image_recall_at_030": (
            sum(row["predicted_positive"] for row in positives)
            / len(positives)
        ),
        "val_image_fn_count_at_030": sum(
            row["predicted_positive"] == 0
            for row in positives
        ),
        "val_negative_fpr_at_030": (
            sum(row["predicted_positive"] for row in negatives)
            / len(negatives)
        ),
        "val_negative_fp_count_at_030": sum(
            row["predicted_positive"] for row in negatives
        ),
    }

    return metrics, details


def evaluate_clean_normals(
    weight: Path,
    args: dict[str, Any],
    seed: int,
    variant: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = read_csv(CLEAN_NORMAL_CSV)

    if len(rows) != 53:
        raise RuntimeError(
            f"清洁正常开发集应为53张，当前为{len(rows)}"
        )

    rows = sorted(rows, key=lambda row: row["image_path"])
    paths = [row["image_path"] for row in rows]
    scores = predict_max_scores(weight, paths, args)

    details: list[dict[str, Any]] = []

    for row, score in zip(rows, scores):
        details.append(
            {
                "seed": seed,
                "variant": variant,
                "image": row["image"],
                "image_path": row["image_path"],
                "scene_key": row["scene_key"],
                "baseline_difficulty_band": row["difficulty_band"],
                "baseline_reference_score": float(row["max_confidence"]),
                "evaluated_max_score": score,
                "false_positive_at_030": int(
                    score >= DECISION_THRESHOLD
                ),
            }
        )

    array = np.asarray(
        [row["evaluated_max_score"] for row in details],
        dtype=float,
    )
    fp = array >= DECISION_THRESHOLD

    metrics = {
        "clean_normal_images": len(details),
        "clean_normal_fp_count_at_030": int(fp.sum()),
        "clean_normal_fpr_at_030": float(fp.mean()),
        "clean_normal_mean_score": float(array.mean()),
        "clean_normal_median_score": float(np.median(array)),
        "clean_normal_p90_score": float(np.quantile(array, 0.90)),
        "clean_normal_p95_score": float(np.quantile(array, 0.95)),
        "clean_normal_max_score": float(array.max()),
    }

    for subgroup, allowed in [
        ("hard_and_semi", {"hard_false_alarm", "semi_hard"}),
        ("low_confusion", {"low_confusion"}),
        ("easy", {"easy_or_no_proposal"}),
    ]:
        subgroup_values = np.asarray(
            [
                row["evaluated_max_score"]
                for row in details
                if row["baseline_difficulty_band"] in allowed
            ],
            dtype=float,
        )

        subgroup_fp = subgroup_values >= DECISION_THRESHOLD

        metrics[f"{subgroup}_count"] = int(subgroup_values.size)
        metrics[f"{subgroup}_fp_count_at_030"] = int(subgroup_fp.sum())
        metrics[f"{subgroup}_mean_score"] = float(subgroup_values.mean())
        metrics[f"{subgroup}_median_score"] = float(
            np.median(subgroup_values)
        )

    return metrics, details


def train_variant(
    seed: int,
    variant: str,
    data_yaml: Path,
    args: dict[str, Any],
) -> Path:
    model = YOLO(str(baseline_weight(seed)))

    train_args = dict(args)
    train_args["seed"] = seed
    train_args["data"] = str(data_yaml)
    train_args["project"] = str(OUT / "training" / f"seed_{seed}")
    train_args["name"] = variant

    model.train(**train_args)

    best = (
        OUT
        / "training"
        / f"seed_{seed}"
        / variant
        / "weights"
        / "best.pt"
    )

    if not best.is_file():
        raise FileNotFoundError(best)

    del model
    clear_memory()
    return best.resolve()


def seed44_reuse_weight(variant: str) -> Path:
    path = (
        STAGE10A1
        / "training"
        / variant
        / "weights"
        / "best.pt"
    )

    if not path.is_file():
        raise FileNotFoundError(path)

    return path.resolve()


def exact_mcnemar_p(resolved: int, introduced: int) -> float:
    discordant = resolved + introduced

    if discordant == 0:
        return 1.0

    lower = min(resolved, introduced)
    probability = sum(
        math.comb(discordant, k)
        for k in range(lower + 1)
    ) / (2 ** discordant)

    return min(1.0, 2.0 * probability)


def per_seed_pair(
    seed: int,
    score_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    c0 = {
        row["image_path"]: row
        for row in score_rows
        if int(row["seed"]) == seed
        and row["variant"] == "C0_random_negative_exposure_control"
    }
    c1 = {
        row["image_path"]: row
        for row in score_rows
        if int(row["seed"]) == seed
        and row["variant"] == "C1_unique_hn_exposure_matched"
    }

    if set(c0) != set(c1):
        raise RuntimeError(f"seed{seed}的C0/C1图像集合不一致")

    paths = sorted(c0)
    score0 = np.asarray(
        [float(c0[path]["evaluated_max_score"]) for path in paths]
    )
    score1 = np.asarray(
        [float(c1[path]["evaluated_max_score"]) for path in paths]
    )
    fp0 = score0 >= DECISION_THRESHOLD
    fp1 = score1 >= DECISION_THRESHOLD

    resolved = int(np.sum(fp0 & ~fp1))
    introduced = int(np.sum(~fp0 & fp1))

    return {
        "seed": seed,
        "n_images": len(paths),
        "c0_fp_count": int(fp0.sum()),
        "c1_fp_count": int(fp1.sum()),
        "fp_difference_c1_minus_c0": int(fp1.sum() - fp0.sum()),
        "resolved_fp": resolved,
        "introduced_fp": introduced,
        "mcnemar_exact_p": exact_mcnemar_p(resolved, introduced),
        "mean_score_c0": float(score0.mean()),
        "mean_score_c1": float(score1.mean()),
        "mean_score_difference_c1_minus_c0": float(
            (score1 - score0).mean()
        ),
        "images_score_lower_in_c1": int(np.sum(score1 < score0)),
        "images_score_higher_in_c1": int(np.sum(score1 > score0)),
        "images_score_equal": int(np.sum(score1 == score0)),
    }


def image_cluster_arrays(
    score_rows: list[dict[str, Any]],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    grouped: dict[str, dict[tuple[int, str], float]] = defaultdict(dict)

    for row in score_rows:
        variant = row["variant"]

        if variant not in {
            "C0_random_negative_exposure_control",
            "C1_unique_hn_exposure_matched",
        }:
            continue

        grouped[row["image_path"]][
            (int(row["seed"]), variant)
        ] = float(row["evaluated_max_score"])

    paths = sorted(grouped)
    c0 = np.zeros((len(paths), len(SEEDS)), dtype=float)
    c1 = np.zeros((len(paths), len(SEEDS)), dtype=float)

    for image_index, path in enumerate(paths):
        for seed_index, seed in enumerate(SEEDS):
            c0[image_index, seed_index] = grouped[path][
                (seed, "C0_random_negative_exposure_control")
            ]
            c1[image_index, seed_index] = grouped[path][
                (seed, "C1_unique_hn_exposure_matched")
            ]

    return paths, c0, c1


def cluster_bootstrap(
    c0: np.ndarray,
    c1: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_images = c0.shape[0]

    score_diff_by_image = (c1 - c0).mean(axis=1)
    fp0 = (c0 >= DECISION_THRESHOLD).mean(axis=1)
    fp1 = (c1 >= DECISION_THRESHOLD).mean(axis=1)
    fpr_diff_by_image = fp1 - fp0

    score_boot = np.empty(BOOTSTRAP_REPS, dtype=float)
    fpr_boot = np.empty(BOOTSTRAP_REPS, dtype=float)

    for index in range(BOOTSTRAP_REPS):
        sampled = rng.integers(0, n_images, size=n_images)
        score_boot[index] = float(score_diff_by_image[sampled].mean())
        fpr_boot[index] = float(fpr_diff_by_image[sampled].mean())

    return {
        "mean_score_difference_c1_minus_c0": float(
            score_diff_by_image.mean()
        ),
        "mean_score_difference_ci95_low": float(
            np.quantile(score_boot, 0.025)
        ),
        "mean_score_difference_ci95_high": float(
            np.quantile(score_boot, 0.975)
        ),
        "mean_fpr_difference_c1_minus_c0": float(
            fpr_diff_by_image.mean()
        ),
        "mean_fpr_difference_ci95_low": float(
            np.quantile(fpr_boot, 0.025)
        ),
        "mean_fpr_difference_ci95_high": float(
            np.quantile(fpr_boot, 0.975)
        ),
    }


def cluster_signflip_p(
    c0: np.ndarray,
    c1: np.ndarray,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    score_diff = (c1 - c0).mean(axis=1)

    fp_diff = (
        (c1 >= DECISION_THRESHOLD).astype(float)
        - (c0 >= DECISION_THRESHOLD).astype(float)
    ).mean(axis=1)

    observed_score = abs(float(score_diff.mean()))
    observed_fpr = abs(float(fp_diff.mean()))

    score_extreme = 0
    fpr_extreme = 0

    for _ in range(SIGNFLIP_REPS):
        signs = rng.choice(
            np.asarray([-1.0, 1.0]),
            size=score_diff.size,
        )

        if abs(float((score_diff * signs).mean())) >= observed_score:
            score_extreme += 1

        if abs(float((fp_diff * signs).mean())) >= observed_fpr:
            fpr_extreme += 1

    return {
        "cluster_signflip_p_score": (
            score_extreme + 1
        ) / (SIGNFLIP_REPS + 1),
        "cluster_signflip_p_fpr": (
            fpr_extreme + 1
        ) / (SIGNFLIP_REPS + 1),
    }


def aggregate_summary(
    model_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []

    for variant in VARIANTS:
        rows = [
            row
            for row in model_rows
            if row["variant"] == variant
        ]

        numeric_keys = [
            "mask_precision",
            "mask_recall",
            "mask_map50",
            "mask_map50_95",
            "val_image_recall_at_030",
            "clean_normal_fp_count_at_030",
            "clean_normal_fpr_at_030",
            "clean_normal_mean_score",
            "clean_normal_p95_score",
        ]

        summary: dict[str, Any] = {
            "variant": variant,
            "n_seeds": len(rows),
        }

        for key in numeric_keys:
            values = np.asarray(
                [float(row[key]) for row in rows],
                dtype=float,
            )
            summary[f"{key}_mean"] = float(values.mean())
            summary[f"{key}_std"] = float(
                values.std(ddof=1)
            )

        output.append(summary)

    return output


def screening_gate(
    model_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    aggregate: list[dict[str, Any]],
) -> dict[str, Any]:
    by_variant = {
        row["variant"]: row
        for row in aggregate
    }

    c0 = by_variant["C0_random_negative_exposure_control"]
    c1 = by_variant["C1_unique_hn_exposure_matched"]

    seeds_fpr_not_worse = sum(
        row["c1_fp_count"] <= row["c0_fp_count"]
        for row in paired_rows
    )
    seeds_fpr_better = sum(
        row["c1_fp_count"] < row["c0_fp_count"]
        for row in paired_rows
    )
    seeds_score_lower = sum(
        row["mean_score_difference_c1_minus_c0"] < 0
        for row in paired_rows
    )

    c0_rows = {
        int(row["seed"]): row
        for row in model_rows
        if row["variant"] == "C0_random_negative_exposure_control"
    }
    c1_rows = {
        int(row["seed"]): row
        for row in model_rows
        if row["variant"] == "C1_unique_hn_exposure_matched"
    }

    recall_losses = {
        seed: (
            float(c1_rows[seed]["val_image_recall_at_030"])
            - float(c0_rows[seed]["val_image_recall_at_030"])
        )
        for seed in SEEDS
    }

    mask_recall_mean_delta = (
        c1["mask_recall_mean"]
        - c0["mask_recall_mean"]
    )
    mask_map_mean_delta = (
        c1["mask_map50_95_mean"]
        - c0["mask_map50_95_mean"]
    )
    fpr_mean_delta = (
        c1["clean_normal_fpr_at_030_mean"]
        - c0["clean_normal_fpr_at_030_mean"]
    )
    score_mean_delta = (
        c1["clean_normal_mean_score_mean"]
        - c0["clean_normal_mean_score_mean"]
    )

    no_image_recall_loss = all(
        delta >= -1e-12
        for delta in recall_losses.values()
    )
    no_material_mask_recall_loss = mask_recall_mean_delta >= -0.02

    pass_gate = (
        seeds_fpr_not_worse >= 2
        and seeds_score_lower >= 2
        and fpr_mean_delta <= 0
        and score_mean_delta <= 0
        and no_image_recall_loss
        and no_material_mask_recall_loss
    )

    return {
        "pass_three_seed_screening_gate": bool(pass_gate),
        "seeds_fpr_not_worse": int(seeds_fpr_not_worse),
        "seeds_fpr_better": int(seeds_fpr_better),
        "seeds_mean_score_lower": int(seeds_score_lower),
        "mean_fpr_delta_c1_minus_c0": float(fpr_mean_delta),
        "mean_score_delta_c1_minus_c0": float(score_mean_delta),
        "mean_mask_recall_delta_c1_minus_c0": float(
            mask_recall_mean_delta
        ),
        "mean_mask_map50_95_delta_c1_minus_c0": float(
            mask_map_mean_delta
        ),
        "per_seed_val_image_recall_delta": recall_losses,
        "no_val_image_recall_loss": bool(no_image_recall_loss),
        "no_material_mask_recall_loss": bool(
            no_material_mask_recall_loss
        ),
        "gate_interpretation": (
            "Passing supports retaining unique-HN training for "
            "further method exploration. It does not prove that "
            "hardness alone, rather than new-image diversity, "
            "caused the improvement."
        ),
    }


def main() -> None:
    print("=" * 118)
    print("Stage 10A-2 C0与C1三随机种子确认")
    print("=" * 118)
    print(f"脚本版本：{VERSION}")
    print(f"种子：{SEEDS}")
    print(f"复用seed44：{REUSE_SEED44}")
    print(f"输出目录：{OUT}")
    print("固定62张分割测试集与201张系统测试集：均不使用")

    required = [
        CLEAN_NORMAL_CSV,
        STAGE10A1 / "shared_training_args.json",
    ]

    for variant in VARIANTS.values():
        required.append(Path(variant["data_yaml"]))
        required.append(
            Path(variant["data_yaml"]).parent
            / "dataset_manifest.csv"
        )

    for seed in SEEDS:
        required.append(baseline_weight(seed))

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    OUT.mkdir(parents=True, exist_ok=True)

    args = shared_training_args()
    write_json(OUT / "shared_training_args.json", args)

    model_rows: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []
    val_prediction_rows: list[dict[str, Any]] = []
    weights: dict[str, dict[str, str]] = defaultdict(dict)

    for seed in SEEDS:
        set_reproducibility(seed)

        for variant_name, variant in VARIANTS.items():
            print("\n" + "=" * 118)
            print(f"seed={seed} | variant={variant_name}")
            print("=" * 118)

            data_yaml = Path(variant["data_yaml"])

            if not variant["train"]:
                weight = baseline_weight(seed)
            elif seed == 44 and REUSE_SEED44:
                weight = seed44_reuse_weight(variant_name)
            else:
                weight = train_variant(
                    seed,
                    variant_name,
                    data_yaml,
                    args,
                )

            weights[str(seed)][variant_name] = str(weight)
            print(f"权重：{weight}")

            standard = evaluate_standard_val(
                weight,
                data_yaml,
                args,
            )
            val_metrics, val_details = evaluate_val_image_level(
                weight,
                data_yaml,
                args,
            )
            clean_metrics, clean_details = evaluate_clean_normals(
                weight,
                args,
                seed,
                variant_name,
            )

            for row in val_details:
                row["seed"] = seed
                row["variant"] = variant_name

            val_prediction_rows.extend(val_details)
            score_rows.extend(clean_details)

            model_row = {
                "seed": seed,
                "variant": variant_name,
                "trained": int(variant["train"]),
                "weight": str(weight),
                "data_yaml": str(data_yaml),
                **standard,
                **val_metrics,
                **clean_metrics,
            }
            model_rows.append(model_row)

            print(
                f"mask_R={standard['mask_recall']:.6f} | "
                f"mask_mAP50-95={standard['mask_map50_95']:.6f} | "
                f"val_img_R@030="
                f"{val_metrics['val_image_recall_at_030']:.6f} | "
                f"clean_FP="
                f"{clean_metrics['clean_normal_fp_count_at_030']}/53 | "
                f"clean_mean="
                f"{clean_metrics['clean_normal_mean_score']:.6f}"
            )

    paired_rows = [
        per_seed_pair(seed, score_rows)
        for seed in SEEDS
    ]

    paths, c0, c1 = image_cluster_arrays(score_rows)
    cluster_results = cluster_bootstrap(c0, c1, seed=20260802)
    cluster_results.update(
        cluster_signflip_p(c0, c1, seed=20260803)
    )
    cluster_results["n_image_clusters"] = len(paths)
    cluster_results["n_seeds_per_image"] = len(SEEDS)

    aggregate_rows = aggregate_summary(model_rows)
    gate = screening_gate(
        model_rows,
        paired_rows,
        aggregate_rows,
    )

    write_csv(OUT / "per_seed_model_metrics.csv", model_rows)
    write_csv(OUT / "clean_normal_image_scores.csv", score_rows)
    write_csv(
        OUT / "validation_image_level_predictions.csv",
        val_prediction_rows,
    )
    write_csv(OUT / "per_seed_c0_vs_c1_paired.csv", paired_rows)
    write_csv(OUT / "three_seed_aggregate_summary.csv", aggregate_rows)
    write_csv(
        OUT / "image_cluster_c0_vs_c1_statistics.csv",
        [cluster_results],
    )
    write_json(OUT / "screening_gate.json", gate)

    report = {
        "experiment": (
            "Stage 10A-2 three-seed C0 versus C1 confirmation"
        ),
        "script_version": VERSION,
        "seeds": SEEDS,
        "fixed_test_usage": {
            "segmentation_test_62_used": False,
            "system_test_201_used": False,
        },
        "weights": dict(weights),
        "per_seed_metrics": model_rows,
        "per_seed_paired_results": paired_rows,
        "aggregate_summary": aggregate_rows,
        "image_cluster_statistics": cluster_results,
        "screening_gate": gate,
        "interpretation_limit": (
            "C0 and C1 match total exposure, positive records, "
            "negative records, validation data, initialization by seed, "
            "and training budget. C1 also adds 63 new unique images, "
            "so the contrast identifies the value of the unique-HN "
            "training package, not hardness isolated from diversity."
        ),
    }
    write_json(OUT / "stage10a2_three_seed_report.json", report)

    print("\n" + "=" * 118)
    print("Stage 10A-2 每种子C0 vs C1")
    print("=" * 118)

    for row in paired_rows:
        print(
            f"seed={row['seed']} | "
            f"FP {row['c0_fp_count']} -> {row['c1_fp_count']} | "
            f"resolved={row['resolved_fp']} | "
            f"introduced={row['introduced_fp']} | "
            f"McNemar_p={row['mcnemar_exact_p']:.6f} | "
            f"mean_score_delta="
            f"{row['mean_score_difference_c1_minus_c0']:.6f}"
        )

    print("\n" + "=" * 118)
    print("Stage 10A-2 三种子均值")
    print("=" * 118)

    for row in aggregate_rows:
        print(
            f"{row['variant']} | "
            f"mask_R="
            f"{row['mask_recall_mean']:.6f}±"
            f"{row['mask_recall_std']:.6f} | "
            f"mask_mAP50-95="
            f"{row['mask_map50_95_mean']:.6f}±"
            f"{row['mask_map50_95_std']:.6f} | "
            f"clean_FP="
            f"{row['clean_normal_fp_count_at_030_mean']:.3f}±"
            f"{row['clean_normal_fp_count_at_030_std']:.3f} | "
            f"clean_FPR="
            f"{row['clean_normal_fpr_at_030_mean']:.6f}±"
            f"{row['clean_normal_fpr_at_030_std']:.6f} | "
            f"clean_mean="
            f"{row['clean_normal_mean_score_mean']:.6f}±"
            f"{row['clean_normal_mean_score_std']:.6f}"
        )

    print("\n" + "=" * 118)
    print("Stage 10A-2 图像聚类配对统计")
    print("=" * 118)
    print(
        f"mean_FPR_delta="
        f"{cluster_results['mean_fpr_difference_c1_minus_c0']:.6f} | "
        f"CI95=["
        f"{cluster_results['mean_fpr_difference_ci95_low']:.6f}, "
        f"{cluster_results['mean_fpr_difference_ci95_high']:.6f}] | "
        f"signflip_p="
        f"{cluster_results['cluster_signflip_p_fpr']:.6f}"
    )
    print(
        f"mean_score_delta="
        f"{cluster_results['mean_score_difference_c1_minus_c0']:.6f} | "
        f"CI95=["
        f"{cluster_results['mean_score_difference_ci95_low']:.6f}, "
        f"{cluster_results['mean_score_difference_ci95_high']:.6f}] | "
        f"signflip_p="
        f"{cluster_results['cluster_signflip_p_score']:.6f}"
    )

    print("\n" + "=" * 118)
    print("Stage 10A-2 筛选门槛")
    print("=" * 118)

    for key, value in gate.items():
        print(f"{key}={value}")

    print("\n结果目录：", OUT)
    print(OUT / "per_seed_model_metrics.csv")
    print(OUT / "per_seed_c0_vs_c1_paired.csv")
    print(OUT / "three_seed_aggregate_summary.csv")
    print(OUT / "image_cluster_c0_vs_c1_statistics.csv")
    print(OUT / "screening_gate.json")
    print(OUT / "stage10a2_three_seed_report.json")


if __name__ == "__main__":
    main()
