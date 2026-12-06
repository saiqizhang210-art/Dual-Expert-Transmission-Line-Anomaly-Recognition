from __future__ import annotations

import csv
import gc
import json
import os
import re
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO


ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

STAGE4 = RUNS / "stage4_parallel_branch_conflict_fusion_20260719_133424"
HN_ROOT = RUNS / "stage7c_3seed_leakage_free_v3"
BASELINE_ROOT = (
    RUNS / "stage9b2a_matched_seed_pre_hn_baseline_training_v2"
)
OUT = RUNS / "stage9b2b_matched_seed_system_ablation_evaluation_v2"

SEEDS = [42, 43, 44]

B, F, N, NORMAL, REVIEW = 0, 1, 2, 3, 4
CLASS_NAMES = {
    B: "broken_strand",
    F: "foreign_object",
    N: "bird_nest",
    NORMAL: "normal",
    REVIEW: "normal_or_review",
}
THRESHOLDS = {
    B: 0.30,
    F: 0.25,
    N: 0.25,
}

DEVICE = os.getenv("DEVICE", "0")
WORKERS = int(os.getenv("WORKERS", "8"))
SEG_BATCH = int(os.getenv("SEG_BATCH", "16"))
DET_BATCH = int(os.getenv("DET_BATCH", "8"))
FORCE_REINFER = os.getenv("FORCE_REINFER", "0") == "1"

PREDICT_CONF = 0.001
PREDICT_IOU = 0.70
MAX_DET = 300

VERSION = "stage9b2b_v2_20260802"

VARIANTS = [
    {
        "id": "A3",
        "name": "Matched baseline",
        "seg": "baseline",
        "det": "baseline",
        "description": (
            "Matched-seed pre-HN segmentation and detector."
        ),
    },
    {
        "id": "A4",
        "name": "Segmentation HN only",
        "seg": "hn",
        "det": "baseline",
        "description": (
            "Matched-seed HN segmentation and pre-HN detector."
        ),
    },
    {
        "id": "A5",
        "name": "Detector HN only",
        "seg": "baseline",
        "det": "hn",
        "description": (
            "Matched-seed pre-HN segmentation and HN detector."
        ),
    },
    {
        "id": "A7",
        "name": "Full method",
        "seg": "hn",
        "det": "hn",
        "description": (
            "Matched-seed HN segmentation and HN detector."
        ),
    },
]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.unlink(missing_ok=True)
        return

    fieldnames: list[str] = []

    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def scene_key(filename: str) -> str:
    stem = Path(filename).stem

    for pattern in [
        r"^hardneg_patch_\d+_(.+?)_x\d+_y\d+$",
        r"^(.+?)_x\d+_y\d+$",
    ]:
        match = re.match(pattern, stem)

        if match:
            return match.group(1).lower()

    match = re.search(
        r"(\d{10,}-ganta)",
        stem,
        flags=re.IGNORECASE,
    )

    return (
        match.group(1).lower()
        if match
        else stem.lower()
    )


def build_fixed_test_rows() -> list[dict[str, Any]]:
    anomaly_path = STAGE4 / "test_branch_predictions.json"

    if not anomaly_path.is_file():
        raise FileNotFoundError(anomaly_path)

    rows: list[dict[str, Any]] = []

    for record in read_json(anomaly_path):
        gt_classes = record.get("gt_classes", [])

        if len(gt_classes) != 1:
            continue

        image_path = Path(record["image_path"]).resolve()

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        rows.append(
            {
                "image": record["image"],
                "image_path": str(image_path),
                "gt": int(gt_classes[0]),
                "type": "anomaly",
            }
        )

    anomaly_count = len(rows)

    if anomaly_count != 86:
        raise RuntimeError(
            f"固定异常测试集应为86张，当前为{anomaly_count}张"
        )

    split_path = HN_ROOT / "normal_scene_split.json"

    if not split_path.is_file():
        raise FileNotFoundError(split_path)

    test_scenes = {
        str(value).lower()
        for value in read_json(split_path)["test_scene_keys"]
    }

    stage6b_dirs = sorted(
        (
            path
            for path in STAGE4.glob("stage6b_true_normal_eval_*")
            if path.is_dir()
            and (path / "validation_normal_predictions.json").is_file()
            and (path / "test_normal_predictions.json").is_file()
        ),
        key=lambda path: path.stat().st_mtime,
    )

    if not stage6b_dirs:
        raise FileNotFoundError(
            f"未找到Stage 6B正常评价目录：{STAGE4}"
        )

    stage6b = stage6b_dirs[-1]

    for filename in [
        "validation_normal_predictions.json",
        "test_normal_predictions.json",
    ]:
        for record in read_json(stage6b / filename):
            if scene_key(record["image"]) not in test_scenes:
                continue

            image_path = Path(record["image_path"]).resolve()

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            rows.append(
                {
                    "image": record["image"],
                    "image_path": str(image_path),
                    "gt": NORMAL,
                    "type": "normal",
                }
            )

    unique: dict[str, dict[str, Any]] = {}

    for row in rows:
        path = row["image_path"]

        if path in unique:
            if int(unique[path]["gt"]) != int(row["gt"]):
                raise RuntimeError(
                    f"同一图像存在冲突标签：{path}"
                )
            continue

        unique[path] = row

    rows = list(unique.values())
    normal_count = sum(row["gt"] == NORMAL for row in rows)

    if len(rows) != 201 or normal_count != 115:
        raise RuntimeError(
            f"固定系统测试集错误：total={len(rows)}, "
            f"anomaly={len(rows)-normal_count}, normal={normal_count}"
        )

    support = {
        class_id: sum(row["gt"] == class_id for row in rows)
        for class_id in [B, F, N]
    }

    expected_support = {
        B: 59,
        F: 15,
        N: 12,
    }

    if support != expected_support:
        raise RuntimeError(
            f"异常类别支持数不匹配：{support}，预期{expected_support}"
        )

    return sorted(
        rows,
        key=lambda row: (
            row["type"],
            row["image_path"],
        ),
    )


def weight_paths(seed: int) -> dict[str, Path]:
    paths = {
        "baseline_seg": (
            BASELINE_ROOT
            / f"seed_{seed}"
            / "seg_training"
            / f"baseline_seg_seed{seed}"
            / "weights"
            / "best.pt"
        ),
        "baseline_det": (
            BASELINE_ROOT
            / f"seed_{seed}"
            / "det_training"
            / f"baseline_det_seed{seed}"
            / "weights"
            / "best.pt"
        ),
        "hn_seg": (
            HN_ROOT
            / f"seed_{seed}"
            / "seg_training"
            / f"seg_seed{seed}"
            / "weights"
            / "best.pt"
        ),
        "hn_det": (
            HN_ROOT
            / f"seed_{seed}"
            / "det_training"
            / f"det_seed{seed}"
            / "weights"
            / "best.pt"
        ),
    }

    for label, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"seed{seed}缺少{label}权重：{path}"
            )

    return {
        key: path.resolve()
        for key, path in paths.items()
    }


def cache_metadata(
    weight: Path,
    task: str,
    image_paths: list[str],
) -> dict[str, Any]:
    stat = weight.stat()

    return {
        "weight": str(weight),
        "weight_size": stat.st_size,
        "weight_mtime_ns": stat.st_mtime_ns,
        "task": task,
        "image_count": len(image_paths),
        "image_paths": image_paths,
        "imgsz": 640 if task == "segment" else 960,
        "batch": SEG_BATCH if task == "segment" else DET_BATCH,
        "conf": PREDICT_CONF,
        "iou": PREDICT_IOU,
        "max_det": MAX_DET,
        "half": True,
    }


def valid_cache(
    cache_path: Path,
    meta_path: Path,
    expected_meta: dict[str, Any],
) -> bool:
    if FORCE_REINFER:
        return False

    if not cache_path.is_file() or not meta_path.is_file():
        return False

    try:
        cached_meta = read_json(meta_path)
        cache = read_json(cache_path)
    except Exception:
        return False

    comparable_keys = [
        "weight",
        "weight_size",
        "weight_mtime_ns",
        "task",
        "image_count",
        "image_paths",
        "imgsz",
        "conf",
        "iou",
        "max_det",
        "half",
    ]

    if any(
        cached_meta.get(key) != expected_meta.get(key)
        for key in comparable_keys
    ):
        return False

    return all(
        image_path in cache
        for image_path in expected_meta["image_paths"]
    )


def infer_scores(
    seed: int,
    task: str,
    weight: Path,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    cache_dir = OUT / "baseline_score_cache" / f"seed_{seed}"
    cache_path = cache_dir / f"{task}_scores.json"
    meta_path = cache_dir / f"{task}_scores_meta.json"

    image_paths = [
        row["image_path"]
        for row in rows
    ]

    metadata = cache_metadata(
        weight,
        task,
        image_paths,
    )

    if valid_cache(
        cache_path,
        meta_path,
        metadata,
    ):
        print(
            f"[读取缓存] seed{seed} {task}: {cache_path}"
        )
        return read_json(cache_path)

    print("\n" + "=" * 118)
    print(f"基线推理：seed{seed} | {task}")
    print("=" * 118)
    print(f"权重：{weight}")
    print(f"固定测试图像：{len(image_paths)}")
    print(
        f"imgsz={metadata['imgsz']} | "
        f"batch={metadata['batch']} | device={DEVICE}"
    )

    model = YOLO(str(weight))

    if str(model.task) != task:
        raise ValueError(
            f"模型任务不匹配：{weight}，"
            f"当前={model.task}，预期={task}"
        )

    results = model.predict(
        source=image_paths,
        imgsz=metadata["imgsz"],
        batch=metadata["batch"],
        conf=PREDICT_CONF,
        iou=PREDICT_IOU,
        max_det=MAX_DET,
        device=DEVICE,
        half=True,
        save=False,
        verbose=False,
        stream=True,
    )

    scores: dict[str, Any] = {}
    count = 0

    for index, result in enumerate(results):
        if index >= len(image_paths):
            raise RuntimeError(
                "推理结果数量超过输入图像数量："
                f"index={index}, inputs={len(image_paths)}"
            )

        # Ultralytics在传入Python路径列表时，部分版本会把result.path
        # 写成/root/image0.jpg之类的临时占位名，而不是原始文件路径。
        # 结果顺序仍与输入列表一致，因此这里按索引绑定固定测试图像，
        # 不再使用result.path做错误的严格路径校验。
        expected_path = image_paths[index]
        boxes = result.boxes

        if task == "segment":
            score = 0.0

            if boxes is not None and len(boxes) > 0:
                score = float(
                    boxes.conf.detach().float().max().cpu()
                )

            scores[expected_path] = score

        else:
            foreign = 0.0
            bird = 0.0

            if boxes is not None and len(boxes) > 0:
                classes = (
                    boxes.cls.detach().long().cpu().numpy()
                )
                confidences = (
                    boxes.conf.detach().float().cpu().numpy()
                )

                for class_id, confidence in zip(
                    classes,
                    confidences,
                ):
                    if int(class_id) == 0:
                        foreign = max(
                            foreign,
                            float(confidence),
                        )
                    elif int(class_id) == 1:
                        bird = max(
                            bird,
                            float(confidence),
                        )

            scores[expected_path] = {
                "foreign": foreign,
                "bird": bird,
            }

        count += 1

    if count != len(image_paths):
        raise RuntimeError(
            f"推理结果数量错误：{count}/{len(image_paths)}"
        )

    write_json(cache_path, scores)
    write_json(meta_path, metadata)

    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return scores


def cache_lookup(
    cache: dict[str, Any],
    image_path: str,
) -> Any:
    if image_path in cache:
        return cache[image_path]

    resolved_index = {
        str(Path(key).resolve()): value
        for key, value in cache.items()
    }

    if image_path in resolved_index:
        return resolved_index[image_path]

    basename_matches = [
        value
        for key, value in cache.items()
        if Path(key).name == Path(image_path).name
    ]

    if len(basename_matches) == 1:
        return basename_matches[0]

    raise KeyError(
        f"缓存中找不到唯一图像：{image_path}"
    )


def load_hn_scores(
    seed: int,
    rows: list[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    seg_path = HN_ROOT / f"seed_{seed}" / "seg_scores.json"
    det_path = HN_ROOT / f"seed_{seed}" / "det_scores.json"

    if not seg_path.is_file() or not det_path.is_file():
        raise FileNotFoundError(
            f"seed{seed}缺少HN缓存：\n{seg_path}\n{det_path}"
        )

    seg_cache = read_json(seg_path)
    det_cache = read_json(det_path)
    output: dict[str, dict[str, float]] = {}

    for row in rows:
        path = row["image_path"]
        seg_value = cache_lookup(
            seg_cache,
            path,
        )
        det_value = cache_lookup(
            det_cache,
            path,
        )

        output[path] = {
            "broken": float(seg_value),
            "foreign": float(det_value["foreign"]),
            "bird": float(det_value["bird"]),
        }

    return output


def combine_scores(
    row: dict[str, Any],
    variant: dict[str, Any],
    baseline_seg: dict[str, Any],
    baseline_det: dict[str, Any],
    hn_scores: dict[str, dict[str, float]],
) -> dict[int, float]:
    path = row["image_path"]

    broken = (
        float(baseline_seg[path])
        if variant["seg"] == "baseline"
        else float(hn_scores[path]["broken"])
    )

    if variant["det"] == "baseline":
        detector = baseline_det[path]
        foreign = float(detector["foreign"])
        bird = float(detector["bird"])
    else:
        foreign = float(hn_scores[path]["foreign"])
        bird = float(hn_scores[path]["bird"])

    return {
        B: broken,
        F: foreign,
        N: bird,
    }


def decide(scores: dict[int, float]) -> int:
    active = [
        class_id
        for class_id in [B, F, N]
        if scores[class_id] >= THRESHOLDS[class_id]
    ]

    if not active:
        return REVIEW

    return max(
        active,
        key=lambda class_id: (
            scores[class_id],
            -class_id,
        ),
    )


def evaluate_variant(
    seed: int,
    variant: dict[str, Any],
    rows: list[dict[str, Any]],
    baseline_seg: dict[str, Any],
    baseline_det: dict[str, Any],
    hn_scores: dict[str, dict[str, float]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    support = {
        B: 0,
        F: 0,
        N: 0,
    }
    correct = {
        B: 0,
        F: 0,
        N: 0,
    }
    false_positive = {
        B: 0,
        F: 0,
        N: 0,
    }

    accepted = 0
    anomaly_correct = 0
    accepted_errors = 0
    normal_images = 0
    details: list[dict[str, Any]] = []

    confusion = {
        (gt, pred): 0
        for gt in [B, F, N, NORMAL]
        for pred in [B, F, N, REVIEW]
    }

    for row in rows:
        scores = combine_scores(
            row,
            variant,
            baseline_seg,
            baseline_det,
            hn_scores,
        )
        prediction = decide(scores)
        gt = int(row["gt"])

        confusion[(gt, prediction)] += 1

        if gt == NORMAL:
            normal_images += 1

            if prediction != REVIEW:
                false_positive[prediction] += 1

        else:
            support[gt] += 1

            if prediction != REVIEW:
                accepted += 1

                if prediction == gt:
                    correct[gt] += 1
                    anomaly_correct += 1
                else:
                    accepted_errors += 1

        details.append(
            {
                "variant_id": variant["id"],
                "variant_name": variant["name"],
                "seed": seed,
                "image": row["image"],
                "image_path": row["image_path"],
                "type": row["type"],
                "gt": gt,
                "gt_name": CLASS_NAMES[gt],
                "prediction": prediction,
                "prediction_name": CLASS_NAMES[prediction],
                "broken_score": scores[B],
                "foreign_score": scores[F],
                "bird_score": scores[N],
                "is_review": int(prediction == REVIEW),
                "is_accepted_error": int(
                    gt != NORMAL
                    and prediction != REVIEW
                    and prediction != gt
                ),
                "is_normal_false_alarm": int(
                    gt == NORMAL
                    and prediction != REVIEW
                ),
            }
        )

    anomaly_images = sum(support.values())
    normal_false_alarms = sum(false_positive.values())

    recalls = {
        class_id: (
            correct[class_id] / support[class_id]
            if support[class_id]
            else 0.0
        )
        for class_id in [B, F, N]
    }

    selective_accuracy = (
        anomaly_correct / accepted
        if accepted
        else 0.0
    )

    metrics = {
        "variant_id": variant["id"],
        "variant_name": variant["name"],
        "seed": seed,
        "anomaly_images": anomaly_images,
        "normal_images": normal_images,
        "anomaly_accepted": accepted,
        "anomaly_reviewed": anomaly_images - accepted,
        "anomaly_correct": anomaly_correct,
        "accepted_errors": accepted_errors,
        "anomaly_coverage": accepted / anomaly_images,
        "review_rate": (
            anomaly_images - accepted
        ) / anomaly_images,
        "selective_accuracy": selective_accuracy,
        "selective_risk": 1.0 - selective_accuracy,
        "broken_recall": recalls[B],
        "foreign_recall": recalls[F],
        "bird_recall": recalls[N],
        "macro_recall": float(
            np.mean(list(recalls.values()))
        ),
        "normal_false_alarms": normal_false_alarms,
        "normal_fpr": normal_false_alarms / normal_images,
        "false_broken": false_positive[B],
        "false_foreign": false_positive[F],
        "false_bird": false_positive[N],
        "combined_automatic_accuracy": (
            anomaly_correct
            + normal_images
            - normal_false_alarms
        ) / (anomaly_images + normal_images),
    }

    confusion_rows = [
        {
            "variant_id": variant["id"],
            "variant_name": variant["name"],
            "seed": seed,
            "gt": gt,
            "gt_name": CLASS_NAMES[gt],
            "prediction": prediction,
            "prediction_name": CLASS_NAMES[prediction],
            "count": count,
        }
        for (gt, prediction), count in confusion.items()
    ]

    return metrics, details, confusion_rows


def mean_std(values: list[float]) -> tuple[float, float]:
    if len(values) == 1:
        return float(values[0]), 0.0

    return (
        statistics.mean(values),
        statistics.stdev(values),
    )


METRIC_NAMES = [
    "accepted_errors",
    "anomaly_coverage",
    "review_rate",
    "selective_accuracy",
    "selective_risk",
    "broken_recall",
    "foreign_recall",
    "bird_recall",
    "macro_recall",
    "normal_false_alarms",
    "normal_fpr",
    "false_broken",
    "false_foreign",
    "false_bird",
    "combined_automatic_accuracy",
]


def summarize(
    per_seed_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []

    for variant in VARIANTS:
        rows = [
            row
            for row in per_seed_rows
            if row["variant_id"] == variant["id"]
        ]

        summary: dict[str, Any] = {
            "variant_id": variant["id"],
            "variant_name": variant["name"],
            "description": variant["description"],
            "number_of_seeds": len(rows),
        }

        for metric in METRIC_NAMES:
            mean_value, std_value = mean_std(
                [
                    float(row[metric])
                    for row in rows
                ]
            )
            summary[f"{metric}_mean"] = mean_value
            summary[f"{metric}_std"] = std_value

        output.append(summary)

    return output


def paired_delta_rows(
    per_seed_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_key = {
        (row["variant_id"], int(row["seed"])): row
        for row in per_seed_rows
    }

    comparisons = [
        ("A4-A3", "Segmentation HN main effect", "A4", "A3"),
        ("A5-A3", "Detector HN main effect", "A5", "A3"),
        ("A7-A4", "Detector HN conditional effect", "A7", "A4"),
        ("A7-A5", "Segmentation HN conditional effect", "A7", "A5"),
        ("A7-A3", "Full method effect", "A7", "A3"),
    ]

    output: list[dict[str, Any]] = []

    for code, label, source, reference in comparisons:
        for metric in METRIC_NAMES:
            values = [
                float(by_key[(source, seed)][metric])
                - float(by_key[(reference, seed)][metric])
                for seed in SEEDS
            ]
            mean_value, std_value = mean_std(values)

            output.append(
                {
                    "comparison": code,
                    "label": label,
                    "source_variant": source,
                    "reference_variant": reference,
                    "metric": metric,
                    "delta_seed42": values[0],
                    "delta_seed43": values[1],
                    "delta_seed44": values[2],
                    "delta_mean": mean_value,
                    "delta_std": std_value,
                }
            )

    for metric in METRIC_NAMES:
        values = []

        for seed in SEEDS:
            interaction = (
                float(by_key[("A7", seed)][metric])
                - float(by_key[("A4", seed)][metric])
                - float(by_key[("A5", seed)][metric])
                + float(by_key[("A3", seed)][metric])
            )
            values.append(interaction)

        mean_value, std_value = mean_std(values)

        output.append(
            {
                "comparison": "interaction",
                "label": "Segmentation HN × Detector HN interaction",
                "source_variant": "A7-A4-A5+A3",
                "reference_variant": "",
                "metric": metric,
                "delta_seed42": values[0],
                "delta_seed43": values[1],
                "delta_seed44": values[2],
                "delta_mean": mean_value,
                "delta_std": std_value,
            }
        )

    return output


def verify_a7(
    per_seed_rows: list[dict[str, Any]],
) -> list[str]:
    expected = {
        42: {
            "normal_fpr": 3 / 115,
            "anomaly_coverage": 79 / 86,
            "accepted_errors": 1,
            "broken_recall": 54 / 59,
            "foreign_recall": 13 / 15,
            "bird_recall": 11 / 12,
        },
        43: {
            "normal_fpr": 2 / 115,
            "anomaly_coverage": 78 / 86,
            "accepted_errors": 1,
            "broken_recall": 54 / 59,
            "foreign_recall": 12 / 15,
            "bird_recall": 11 / 12,
        },
        44: {
            "normal_fpr": 6 / 115,
            "anomaly_coverage": 77 / 86,
            "accepted_errors": 0,
            "broken_recall": 52 / 59,
            "foreign_recall": 14 / 15,
            "bird_recall": 11 / 12,
        },
    }

    warnings: list[str] = []

    for seed in SEEDS:
        row = next(
            item
            for item in per_seed_rows
            if item["variant_id"] == "A7"
            and int(item["seed"]) == seed
        )

        for metric, target in expected[seed].items():
            if abs(float(row[metric]) - target) > 1e-9:
                warnings.append(
                    f"A7 seed{seed} {metric}不匹配："
                    f"actual={row[metric]}, expected={target}"
                )

    return warnings


def paper_table(
    summaries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for summary in summaries:
        row = {
            "Variant": summary["variant_id"],
            "Configuration": summary["variant_name"],
        }

        for label, metric, percent in [
            ("Normal FPR", "normal_fpr", True),
            ("Coverage", "anomaly_coverage", True),
            ("Selective Acc.", "selective_accuracy", True),
            ("Broken recall", "broken_recall", True),
            ("Foreign recall", "foreign_recall", True),
            ("Bird-nest recall", "bird_recall", True),
            (
                "Combined accuracy",
                "combined_automatic_accuracy",
                True,
            ),
        ]:
            mean_value = summary[f"{metric}_mean"]
            std_value = summary[f"{metric}_std"]

            if percent:
                mean_value *= 100
                std_value *= 100

            row[label] = (
                f"{mean_value:.2f} ± {std_value:.2f}"
            )

        row["Accepted errors"] = (
            f"{summary['accepted_errors_mean']:.2f} "
            f"± {summary['accepted_errors_std']:.2f}"
        )
        rows.append(row)

    return rows


def main() -> None:
    print("=" * 118)
    print("Stage 9B-2B V2 匹配随机种子系统级正式消融")
    print("=" * 118)
    print(f"脚本版本：{VERSION}")
    print(f"设备：{DEVICE}")
    print(f"输出目录：{OUT}")

    OUT.mkdir(parents=True, exist_ok=True)

    rows = build_fixed_test_rows()

    print(
        "\n固定系统测试集："
        f"异常=86（断股59、异物15、鸟巢12），"
        f"正常=115，合计=201"
    )

    write_csv(
        OUT / "fixed_system_test_manifest.csv",
        rows,
    )

    manifest_rows: list[dict[str, Any]] = []
    per_seed_rows: list[dict[str, Any]] = []
    all_details: list[dict[str, Any]] = []
    all_confusions: list[dict[str, Any]] = []

    for seed in SEEDS:
        paths = weight_paths(seed)

        manifest_rows.append(
            {
                "seed": seed,
                **{
                    key: str(value)
                    for key, value in paths.items()
                },
            }
        )

        baseline_seg = infer_scores(
            seed,
            "segment",
            paths["baseline_seg"],
            rows,
        )
        baseline_det = infer_scores(
            seed,
            "detect",
            paths["baseline_det"],
            rows,
        )
        hn_scores = load_hn_scores(
            seed,
            rows,
        )

        for variant in VARIANTS:
            metrics, details, confusions = evaluate_variant(
                seed,
                variant,
                rows,
                baseline_seg,
                baseline_det,
                hn_scores,
            )
            per_seed_rows.append(metrics)
            all_details.extend(details)
            all_confusions.extend(confusions)

            print(
                f"seed{seed} {variant['id']} | "
                f"FPR={metrics['normal_fpr']:.4f} | "
                f"Coverage={metrics['anomaly_coverage']:.4f} | "
                f"SelAcc={metrics['selective_accuracy']:.4f} | "
                f"Errors={metrics['accepted_errors']} | "
                f"Rb={metrics['broken_recall']:.4f} | "
                f"Rf={metrics['foreign_recall']:.4f} | "
                f"Rn={metrics['bird_recall']:.4f} | "
                f"Combined="
                f"{metrics['combined_automatic_accuracy']:.4f}"
            )

        write_csv(
            OUT / "per_seed_ablation_metrics_partial.csv",
            per_seed_rows,
        )

    summaries = summarize(per_seed_rows)
    deltas = paired_delta_rows(per_seed_rows)
    warnings = verify_a7(per_seed_rows)

    if warnings:
        write_json(
            OUT / "a7_reproduction_failure.json",
            warnings,
        )
        raise RuntimeError(
            "A7未能复现Stage 7C正式结果，停止生成正式结论：\n"
            + "\n".join(warnings)
        )

    write_csv(
        OUT / "matched_seed_weight_manifest.csv",
        manifest_rows,
    )
    write_csv(
        OUT / "per_seed_matched_ablation_metrics.csv",
        per_seed_rows,
    )
    write_csv(
        OUT / "matched_ablation_summary_mean_std.csv",
        summaries,
    )
    write_csv(
        OUT / "paired_component_effects.csv",
        deltas,
    )
    write_csv(
        OUT / "paper_ready_matched_ablation_table.csv",
        paper_table(summaries),
    )
    write_csv(
        OUT / "confusion_counts_all_variants.csv",
        all_confusions,
    )
    write_csv(
        OUT / "accepted_error_cases.csv",
        [
            row
            for row in all_details
            if row["is_accepted_error"]
        ],
    )
    write_csv(
        OUT / "normal_false_alarm_cases.csv",
        [
            row
            for row in all_details
            if row["is_normal_false_alarm"]
        ],
    )

    report = {
        "experiment": (
            "Stage 9B-2B matched-seed system-level ablation"
        ),
        "script_version": VERSION,
        "seeds": SEEDS,
        "thresholds": {
            CLASS_NAMES[class_id]: value
            for class_id, value in THRESHOLDS.items()
        },
        "fixed_test": {
            "total": 201,
            "broken": 59,
            "foreign_object": 15,
            "bird_nest": 12,
            "normal": 115,
        },
        "variants": VARIANTS,
        "weight_manifest": manifest_rows,
        "per_seed_metrics": per_seed_rows,
        "summary": summaries,
        "paired_effects": deltas,
        "a7_reproduction_warnings": warnings,
    }

    write_json(
        OUT / "stage9b2b_matched_seed_ablation_report.json",
        report,
    )

    print("\n" + "=" * 118)
    print("Stage 9B-2B A7复现审计")
    print("=" * 118)
    print("通过：A7三个种子与Stage 7C正式系统结果完全一致。")

    print("\n" + "=" * 118)
    print("Stage 9B-2B 四组匹配随机种子消融汇总")
    print("=" * 118)

    for summary in summaries:
        print(
            f"{summary['variant_id']} "
            f"{summary['variant_name']} | "
            f"FPR={summary['normal_fpr_mean']:.4f}"
            f"±{summary['normal_fpr_std']:.4f} | "
            f"Coverage={summary['anomaly_coverage_mean']:.4f}"
            f"±{summary['anomaly_coverage_std']:.4f} | "
            f"SelAcc={summary['selective_accuracy_mean']:.4f}"
            f"±{summary['selective_accuracy_std']:.4f} | "
            f"Errors={summary['accepted_errors_mean']:.3f}"
            f"±{summary['accepted_errors_std']:.3f} | "
            f"Rb={summary['broken_recall_mean']:.4f} | "
            f"Rf={summary['foreign_recall_mean']:.4f} | "
            f"Rn={summary['bird_recall_mean']:.4f} | "
            f"Combined="
            f"{summary['combined_automatic_accuracy_mean']:.4f}"
            f"±{summary['combined_automatic_accuracy_std']:.4f}"
        )

    print("\n" + "=" * 118)
    print("Stage 9B-2B 关键配对效应")
    print("=" * 118)

    key_metrics = {
        "normal_fpr",
        "anomaly_coverage",
        "selective_accuracy",
        "accepted_errors",
        "combined_automatic_accuracy",
    }

    for row in deltas:
        if (
            row["comparison"] != "interaction"
            and row["metric"] in key_metrics
        ):
            print(
                f"{row['comparison']} "
                f"{row['metric']} | "
                f"Δ={row['delta_mean']:+.4f}"
                f"±{row['delta_std']:.4f}"
            )

    print("\n结果目录：", OUT)

    for filename in [
        "fixed_system_test_manifest.csv",
        "matched_seed_weight_manifest.csv",
        "per_seed_matched_ablation_metrics.csv",
        "matched_ablation_summary_mean_std.csv",
        "paired_component_effects.csv",
        "paper_ready_matched_ablation_table.csv",
        "confusion_counts_all_variants.csv",
        "accepted_error_cases.csv",
        "normal_false_alarm_cases.csv",
        "stage9b2b_matched_seed_ablation_report.json",
    ]:
        print(OUT / filename)


if __name__ == "__main__":
    main()
