from __future__ import annotations

import csv
import json
import os
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from ultralytics import YOLO


ROOT = Path("/root/autodl-tmp")

STAGE7C = ROOT / "runs" / "stage7c_3seed_leakage_free_v3"
FIXED_DATA_YAML = ROOT / "foreign_bird_large_2class_seed42" / "data.yaml"

OUT = (
    ROOT
    / "runs"
    / "stage9a2_three_seed_detector_unified_fixed_test_map_evaluation"
)

ULTRALYTICS_OUT = OUT / "ultralytics_validation_runs"

SEEDS = [42, 43, 44]

IMGSZ = 960
BATCH = int(os.getenv("BATCH", "8"))
WORKERS = int(os.getenv("WORKERS", "8"))
DEVICE = os.getenv("DEVICE", "0")

SCRIPT_VERSION = "stage9a2_v1_20260802"


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        value = yaml.safe_load(file)
    return value if isinstance(value, dict) else {}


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


def to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def safe_list(value: Any) -> list[float]:
    if value is None:
        return []

    return [
        float(item)
        for item in np.asarray(value, dtype=float).reshape(-1)
    ]


def names_as_dict(model: YOLO) -> dict[int, str]:
    names = model.names

    if isinstance(names, dict):
        return {
            int(class_id): str(class_name)
            for class_id, class_name in names.items()
        }

    return {
        class_id: str(class_name)
        for class_id, class_name in enumerate(names)
    }


def validate_fixed_data_yaml() -> dict[str, Any]:
    if not FIXED_DATA_YAML.is_file():
        raise FileNotFoundError(
            f"固定检测数据集YAML不存在：{FIXED_DATA_YAML}"
        )

    data = read_yaml(FIXED_DATA_YAML)

    for required_key in ["train", "val", "test", "names"]:
        if required_key not in data:
            raise ValueError(
                f"固定数据集YAML缺少字段 {required_key}："
                f"{FIXED_DATA_YAML}"
            )

    names = data["names"]

    if isinstance(names, dict):
        class_names = [
            str(names[key])
            for key in sorted(names, key=lambda value: int(value))
        ]
    elif isinstance(names, list):
        class_names = [str(value) for value in names]
    else:
        raise ValueError(
            f"无法识别YAML中的names字段：{FIXED_DATA_YAML}"
        )

    expected = ["foreign_object", "bird_nest"]

    if class_names != expected:
        raise ValueError(
            "固定检测数据集类别顺序不符合预期。\n"
            f"当前：{class_names}\n"
            f"预期：{expected}"
        )

    return data


def find_detector_weight(seed: int) -> Path:
    expected = (
        STAGE7C
        / f"seed_{seed}"
        / "det_training"
        / f"det_seed{seed}"
        / "weights"
        / "best.pt"
    )

    if expected.is_file():
        return expected.resolve()

    seed_dir = STAGE7C / f"seed_{seed}"

    candidates = sorted(
        seed_dir.rglob("weights/best.pt")
    )

    detector_weights: list[Path] = []

    for weight in candidates:
        try:
            model = YOLO(str(weight))
        except Exception:
            continue

        if str(model.task) == "detect":
            detector_weights.append(weight.resolve())

    if len(detector_weights) == 1:
        return detector_weights[0]

    if not detector_weights:
        raise FileNotFoundError(
            f"seed{seed}没有找到检测模型best.pt：{seed_dir}"
        )

    raise RuntimeError(
        f"seed{seed}发现多个检测模型，无法唯一确定：\n"
        + "\n".join(str(path) for path in detector_weights)
    )


def validate_weight_classes(
    model: YOLO,
    weight: Path,
) -> dict[int, str]:
    names = names_as_dict(model)

    expected = {
        0: "foreign_object",
        1: "bird_nest",
    }

    if names != expected:
        raise ValueError(
            f"模型类别顺序不符合预期：{weight}\n"
            f"当前：{names}\n"
            f"预期：{expected}"
        )

    return names


def extract_per_class_metrics(
    box_metrics: Any,
    names: dict[int, str],
    seed: int,
) -> list[dict[str, Any]]:
    precision = safe_list(getattr(box_metrics, "p", None))
    recall = safe_list(getattr(box_metrics, "r", None))
    ap50 = safe_list(getattr(box_metrics, "ap50", None))
    map50_95 = safe_list(getattr(box_metrics, "maps", None))

    rows: list[dict[str, Any]] = []

    for class_id in sorted(names):
        rows.append(
            {
                "seed": seed,
                "class_id": class_id,
                "class_name": names[class_id],
                "precision": (
                    precision[class_id]
                    if class_id < len(precision)
                    else float("nan")
                ),
                "recall": (
                    recall[class_id]
                    if class_id < len(recall)
                    else float("nan")
                ),
                "AP50": (
                    ap50[class_id]
                    if class_id < len(ap50)
                    else float("nan")
                ),
                "mAP50_95": (
                    map50_95[class_id]
                    if class_id < len(map50_95)
                    else float("nan")
                ),
            }
        )

    return rows


def evaluate_seed(
    seed: int,
    weight: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model = YOLO(str(weight))

    if str(model.task) != "detect":
        raise ValueError(
            f"权重不是检测模型：{weight}，task={model.task}"
        )

    names = validate_weight_classes(model, weight)

    print("\n" + "=" * 112)
    print(f"Stage 9A-2 固定测试集检测评价 | seed{seed}")
    print("=" * 112)
    print(f"权重：{weight}")
    print(f"固定YAML：{FIXED_DATA_YAML}")
    print("固定划分：test")
    print(f"imgsz={IMGSZ} | batch={BATCH} | device={DEVICE}")

    metrics = model.val(
        data=str(FIXED_DATA_YAML),
        split="test",
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        half=True,
        plots=False,
        save_json=False,
        project=str(ULTRALYTICS_OUT),
        name=f"detector_seed{seed}_fixed_test",
        exist_ok=True,
        verbose=True,
    )

    box = getattr(metrics, "box", None)

    if box is None:
        raise RuntimeError(
            f"seed{seed}评估结果中没有metrics.box"
        )

    speed = getattr(metrics, "speed", {}) or {}

    summary = {
        "seed": seed,
        "weight": str(weight),
        "data_yaml": str(FIXED_DATA_YAML),
        "split": "test",
        "imgsz": IMGSZ,
        "batch": BATCH,
        "precision": to_float(getattr(box, "mp", None)),
        "recall": to_float(getattr(box, "mr", None)),
        "mAP50": to_float(getattr(box, "map50", None)),
        "mAP50_95": to_float(getattr(box, "map", None)),
        "preprocess_ms_per_image": to_float(speed.get("preprocess")),
        "inference_ms_per_image": to_float(speed.get("inference")),
        "postprocess_ms_per_image": to_float(speed.get("postprocess")),
    }

    class_rows = extract_per_class_metrics(
        box,
        names,
        seed,
    )

    print(
        f"seed{seed}结果："
        f"P={summary['precision']:.4f} | "
        f"R={summary['recall']:.4f} | "
        f"mAP50={summary['mAP50']:.4f} | "
        f"mAP50-95={summary['mAP50_95']:.4f}"
    )

    for row in class_rows:
        print(
            f"  {row['class_name']} | "
            f"P={row['precision']:.4f} | "
            f"R={row['recall']:.4f} | "
            f"AP50={row['AP50']:.4f} | "
            f"mAP50-95={row['mAP50_95']:.4f}"
        )

    return summary, class_rows


def mean_std(values: list[float]) -> tuple[float, float]:
    clean = [
        float(value)
        for value in values
        if np.isfinite(value)
    ]

    if not clean:
        return float("nan"), float("nan")

    if len(clean) == 1:
        return clean[0], 0.0

    return statistics.mean(clean), statistics.stdev(clean)


def summarize_overall(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "number_of_seeds": len(rows),
        "data_yaml": str(FIXED_DATA_YAML),
        "split": "test",
        "imgsz": IMGSZ,
    }

    for metric in [
        "precision",
        "recall",
        "mAP50",
        "mAP50_95",
    ]:
        mean_value, std_value = mean_std(
            [to_float(row[metric]) for row in rows]
        )
        summary[f"{metric}_mean"] = mean_value
        summary[f"{metric}_std"] = std_value

    return summary


def summarize_per_class(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []

    for class_id, class_name in [
        (0, "foreign_object"),
        (1, "bird_nest"),
    ]:
        class_rows = [
            row
            for row in rows
            if int(row["class_id"]) == class_id
        ]

        summary: dict[str, Any] = {
            "class_id": class_id,
            "class_name": class_name,
            "number_of_seeds": len(class_rows),
        }

        for metric in [
            "precision",
            "recall",
            "AP50",
            "mAP50_95",
        ]:
            mean_value, std_value = mean_std(
                [to_float(row[metric]) for row in class_rows]
            )
            summary[f"{metric}_mean"] = mean_value
            summary[f"{metric}_std"] = std_value

        output.append(summary)

    return output


def main() -> None:
    print(f"脚本版本：{SCRIPT_VERSION}")

    if not STAGE7C.is_dir():
        raise FileNotFoundError(
            f"Stage 7C目录不存在：{STAGE7C}"
        )

    fixed_yaml_content = validate_fixed_data_yaml()

    OUT.mkdir(parents=True, exist_ok=True)
    ULTRALYTICS_OUT.mkdir(parents=True, exist_ok=True)

    weights = {
        seed: find_detector_weight(seed)
        for seed in SEEDS
    }

    print("\n统一检测评价配置：")
    print(f"固定YAML：{FIXED_DATA_YAML}")
    print(f"YAML test字段：{fixed_yaml_content['test']}")
    print(f"三个种子：{SEEDS}")

    per_seed_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []

    for seed in SEEDS:
        summary, class_rows = evaluate_seed(
            seed,
            weights[seed],
        )

        per_seed_rows.append(summary)
        per_class_rows.extend(class_rows)

        write_csv(
            OUT / "per_seed_detector_metrics_partial.csv",
            per_seed_rows,
        )
        write_csv(
            OUT / "per_class_detector_metrics_partial.csv",
            per_class_rows,
        )

    overall_summary = summarize_overall(per_seed_rows)
    class_summary = summarize_per_class(per_class_rows)

    write_csv(
        OUT / "resolved_detector_weight_manifest.csv",
        [
            {
                "seed": seed,
                "weight": str(weights[seed]),
                "data_yaml": str(FIXED_DATA_YAML),
                "split": "test",
                "imgsz": IMGSZ,
                "batch": BATCH,
            }
            for seed in SEEDS
        ],
    )

    write_csv(
        OUT / "per_seed_detector_fixed_test_metrics.csv",
        per_seed_rows,
    )

    write_csv(
        OUT / "per_class_detector_fixed_test_metrics.csv",
        per_class_rows,
    )

    write_csv(
        OUT / "three_seed_detector_fixed_test_summary.csv",
        [overall_summary],
    )

    write_csv(
        OUT / "per_class_three_seed_detector_summary.csv",
        class_summary,
    )

    report = {
        "experiment": (
            "Stage 9A-2 three-seed detector unified fixed-test "
            "mAP evaluation"
        ),
        "script_version": SCRIPT_VERSION,
        "training_performed": False,
        "test_set_used_for_model_selection": False,
        "fixed_data_yaml": str(FIXED_DATA_YAML),
        "fixed_test_field": fixed_yaml_content["test"],
        "stage7c_input": str(STAGE7C),
        "output_dir": str(OUT),
        "seeds": SEEDS,
        "per_seed_metrics": per_seed_rows,
        "three_seed_summary": overall_summary,
        "per_class_three_seed_summary": class_summary,
    }

    write_json(
        OUT
        / "stage9a2_three_seed_detector_unified_fixed_test_report.json",
        report,
    )

    print("\n" + "=" * 112)
    print("Stage 9A-2 三随机种子检测模型统一固定测试集汇总")
    print("=" * 112)
    print(
        f"Precision="
        f"{overall_summary['precision_mean']:.4f}"
        f"±{overall_summary['precision_std']:.4f}"
    )
    print(
        f"Recall="
        f"{overall_summary['recall_mean']:.4f}"
        f"±{overall_summary['recall_std']:.4f}"
    )
    print(
        f"mAP50="
        f"{overall_summary['mAP50_mean']:.4f}"
        f"±{overall_summary['mAP50_std']:.4f}"
    )
    print(
        f"mAP50-95="
        f"{overall_summary['mAP50_95_mean']:.4f}"
        f"±{overall_summary['mAP50_95_std']:.4f}"
    )

    print("\n逐类别汇总：")

    for row in class_summary:
        print(
            f"{row['class_name']} | "
            f"P={row['precision_mean']:.4f}"
            f"±{row['precision_std']:.4f} | "
            f"R={row['recall_mean']:.4f}"
            f"±{row['recall_std']:.4f} | "
            f"AP50={row['AP50_mean']:.4f}"
            f"±{row['AP50_std']:.4f} | "
            f"mAP50-95={row['mAP50_95_mean']:.4f}"
            f"±{row['mAP50_95_std']:.4f}"
        )

    print("\n结果目录：", OUT)

    for filename in [
        "resolved_detector_weight_manifest.csv",
        "per_seed_detector_fixed_test_metrics.csv",
        "per_class_detector_fixed_test_metrics.csv",
        "three_seed_detector_fixed_test_summary.csv",
        "per_class_three_seed_detector_summary.csv",
        "stage9a2_three_seed_detector_unified_fixed_test_report.json",
    ]:
        print(OUT / filename)


if __name__ == "__main__":
    main()
