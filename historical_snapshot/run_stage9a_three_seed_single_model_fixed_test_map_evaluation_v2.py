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


SCRIPT_VERSION = "stage9a_v2_20260802"

ROOT = Path("/root/autodl-tmp")
STAGE7C = ROOT / "runs" / "stage7c_3seed_leakage_free_v3"
OUT = ROOT / "runs" / "stage9a_three_seed_single_model_map_evaluation"
ULTRA_OUT = OUT / "ultralytics_validation_runs"

SEEDS = [42, 43, 44]
DEVICE = os.getenv("DEVICE", "0")
WORKERS = int(os.getenv("WORKERS", "8"))
SEG_BATCH = int(os.getenv("SEG_BATCH", "16"))
DET_BATCH = int(os.getenv("DET_BATCH", "8"))
SEG_DATA_YAML = os.getenv("SEG_DATA_YAML", "").strip()
DET_DATA_YAML = os.getenv("DET_DATA_YAML", "").strip()

TASK_CONFIG = {
    "segment": {
        "display_name": "broken_strand_segmentation",
        "metric_type": "mask",
        "imgsz": 640,
        "batch": SEG_BATCH,
    },
    "detect": {
        "display_name": "foreign_object_bird_nest_detection",
        "metric_type": "box",
        "imgsz": 960,
        "batch": DET_BATCH,
    },
}

OUT.mkdir(parents=True, exist_ok=True)
ULTRA_OUT.mkdir(parents=True, exist_ok=True)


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
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def to_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_list(value: Any) -> list[float]:
    if value is None:
        return []
    array = np.asarray(value, dtype=float).reshape(-1)
    return [float(item) for item in array]


def class_count_from_yaml(data: dict[str, Any]) -> int | None:
    names = data.get("names")
    if isinstance(names, dict):
        return len(names)
    if isinstance(names, list):
        return len(names)

    nc = data.get("nc")
    try:
        return int(nc)
    except (TypeError, ValueError):
        return None


def resolve_path(raw_value: str, bases: list[Path]) -> Path | None:
    path = Path(os.path.expanduser(str(raw_value)))
    if path.is_absolute() and path.is_file():
        return path.resolve()

    for base in bases:
        candidate = (base / path).resolve()
        if candidate.is_file():
            return candidate
    return None


def discover_weights(seed: int) -> dict[str, Path]:
    seed_dir = STAGE7C / f"seed_{seed}"
    if not seed_dir.is_dir():
        raise FileNotFoundError(f"缺少种子目录：{seed_dir}")

    candidates = sorted(seed_dir.rglob("weights/best.pt"))
    if not candidates:
        raise FileNotFoundError(f"seed{seed}没有找到weights/best.pt")

    grouped: dict[str, list[Path]] = {"segment": [], "detect": []}

    for weight in candidates:
        try:
            model = YOLO(str(weight))
            task = str(model.task)
        except Exception as error:
            print(f"[跳过] 无法读取权重：{weight}\n原因：{error}")
            continue

        if task in grouped:
            grouped[task].append(weight.resolve())

    selected: dict[str, Path] = {}
    for task in ["segment", "detect"]:
        task_weights = grouped[task]
        if not task_weights:
            raise FileNotFoundError(
                f"seed{seed}未找到任务为{task}的best.pt，"
                f"已扫描目录：{seed_dir}"
            )

        task_weights.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        selected[task] = task_weights[0]

        if len(task_weights) > 1:
            print(f"[提示] seed{seed}发现多个{task}权重，采用最近修改的文件：")
            for index, path in enumerate(task_weights, start=1):
                marker = "采用" if index == 1 else "候选"
                print(f"  {marker}: {path}")

    return selected


def data_yaml_from_args(weight: Path, expected_classes: int) -> Path | None:
    args_path = weight.parent.parent / "args.yaml"
    if not args_path.is_file():
        return None

    args = read_yaml(args_path)
    raw_data = args.get("data")
    if not raw_data:
        return None

    candidate = resolve_path(
        str(raw_data),
        [
            args_path.parent,
            STAGE7C,
            ROOT,
            Path.cwd(),
        ],
    )
    if candidate is None:
        return None

    content = read_yaml(candidate)
    if "test" not in content:
        return None

    count = class_count_from_yaml(content)
    if count is not None and count != expected_classes:
        return None

    return candidate


def score_yaml_candidate(
    path: Path,
    seed: int,
    task: str,
    expected_classes: int,
) -> int | None:
    if path.name == "args.yaml":
        return None

    try:
        content = read_yaml(path)
    except Exception:
        return None

    if "test" not in content:
        return None

    count = class_count_from_yaml(content)
    if count is not None and count != expected_classes:
        return None

    lower = str(path).lower()
    score = 0

    if f"seed_{seed}" in lower or f"seed{seed}" in lower:
        score += 10

    if task == "segment":
        for token in ["seg", "segment", "broken"]:
            if token in lower:
                score += 3
    else:
        for token in ["det", "detect", "foreign", "bird"]:
            if token in lower:
                score += 3

    if "leakage" in lower or "clean" in lower:
        score += 2
    if "test" in lower:
        score += 1

    return score


def validate_data_yaml(
    path: Path,
    expected_classes: int,
    task: str,
) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{task}数据集YAML不存在：{path}")

    content = read_yaml(path)
    if "test" not in content:
        raise ValueError(
            f"{task}数据集YAML没有test字段：{path}\n"
            "本实验要求固定测试集，不能自动把val当成test。"
        )

    count = class_count_from_yaml(content)
    if count is not None and count != expected_classes:
        raise ValueError(
            f"{task}数据集YAML类别数不匹配：{path}\n"
            f"模型类别数={expected_classes}，YAML类别数={count}"
        )

    return path.resolve()


def explicit_data_yaml(
    task: str,
    expected_classes: int,
) -> Path | None:
    raw_value = SEG_DATA_YAML if task == "segment" else DET_DATA_YAML
    if not raw_value:
        return None

    return validate_data_yaml(
        Path(os.path.expanduser(raw_value)),
        expected_classes,
        task,
    )


def yaml_search_roots(weight: Path) -> list[Path]:
    roots = [
        weight.parent.parent,
        weight.parent.parent.parent,
        STAGE7C,
        ROOT / "foreign_bird_large_2class_seed42",
        ROOT / "KEEP_FINAL_RESULTS_20260623_144015",
        ROOT / "runs",
        ROOT,
    ]

    unique: list[Path] = []
    seen: set[str] = set()

    for root in roots:
        if not root.exists():
            continue
        key = str(root.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(root.resolve())

    return unique


def discover_data_yaml(
    weight: Path,
    seed: int,
    task: str,
    model_names: dict[int, str],
) -> Path:
    expected_classes = len(model_names)

    explicit = explicit_data_yaml(task, expected_classes)
    if explicit is not None:
        print(f"[采用显式YAML] {task}: {explicit}")
        return explicit

    from_args = data_yaml_from_args(weight, expected_classes)
    if from_args is not None:
        print(f"[采用训练参数YAML] {task}: {from_args}")
        return from_args

    candidates: list[tuple[int, Path]] = []
    scanned: set[str] = set()
    yaml_without_test: list[Path] = []

    for root in yaml_search_roots(weight):
        for pattern in ["*.yaml", "*.yml"]:
            for path in root.rglob(pattern):
                resolved = path.resolve()
                key = str(resolved)
                if key in scanned or path.name == "args.yaml":
                    continue
                scanned.add(key)

                try:
                    content = read_yaml(resolved)
                except Exception:
                    continue

                count = class_count_from_yaml(content)
                if count is not None and count != expected_classes:
                    continue

                if "test" not in content:
                    if "train" in content or "val" in content:
                        yaml_without_test.append(resolved)
                    continue

                score = score_yaml_candidate(
                    resolved,
                    seed,
                    task,
                    expected_classes,
                )
                if score is not None:
                    candidates.append((score, resolved))

    if not candidates:
        args_path = weight.parent.parent / "args.yaml"
        args_data = ""
        if args_path.is_file():
            args_data = str(read_yaml(args_path).get("data", ""))

        examples = "\n".join(
            f"  - {path}"
            for path in yaml_without_test[:15]
        )

        raise FileNotFoundError(
            f"无法为seed{seed}的{task}模型找到含test字段的数据集YAML。\n"
            f"权重：{weight}\n"
            f"训练args.yaml中的data：{args_data or '[空]'}\n"
            f"扫描范围：/root/autodl-tmp\n"
            f"发现但缺少test字段的候选YAML：\n"
            f"{examples or '  [无]'}\n\n"
            "说明：权重本身没有问题，只是固定测试集YAML不在自动搜索范围内，"
            "或现有YAML只有train/val。\n"
            "可在启动时显式指定：\n"
            "  SEG_DATA_YAML=/绝对路径/seg_data.yaml\n"
            "  DET_DATA_YAML=/绝对路径/det_data.yaml"
        )

    candidates.sort(
        key=lambda item: (
            item[0],
            item[1].stat().st_mtime,
        ),
        reverse=True,
    )

    best_score = candidates[0][0]
    best_candidates = [
        path
        for score, path in candidates
        if score == best_score
    ]

    print(f"[自动发现YAML] seed{seed} {task}：")
    for index, candidate in enumerate(best_candidates[:5], start=1):
        marker = "采用" if index == 1 else "候选"
        print(f"  {marker}: {candidate}")

    return best_candidates[0]


def names_as_dict(model: YOLO) -> dict[int, str]:
    names = model.names
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}
    return {index: str(value) for index, value in enumerate(names)}


def extract_metric_block(metrics: Any, metric_type: str) -> Any:
    if metric_type == "mask":
        block = getattr(metrics, "seg", None)
        if block is None:
            raise RuntimeError("分割评估结果中未找到metrics.seg")
        return block

    block = getattr(metrics, "box", None)
    if block is None:
        raise RuntimeError("检测评估结果中未找到metrics.box")
    return block


def metric_summary(block: Any) -> dict[str, float]:
    return {
        "precision": to_float(getattr(block, "mp", None)),
        "recall": to_float(getattr(block, "mr", None)),
        "mAP50": to_float(getattr(block, "map50", None)),
        "mAP50_95": to_float(getattr(block, "map", None)),
    }


def per_class_metrics(
    block: Any,
    names: dict[int, str],
    seed: int,
    task_name: str,
    metric_type: str,
) -> list[dict[str, Any]]:
    precision = safe_list(getattr(block, "p", None))
    recall = safe_list(getattr(block, "r", None))
    ap50 = safe_list(getattr(block, "ap50", None))
    map50_95 = safe_list(getattr(block, "maps", None))

    rows: list[dict[str, Any]] = []
    for class_id in sorted(names):
        rows.append(
            {
                "seed": seed,
                "task": task_name,
                "metric_type": metric_type,
                "class_id": class_id,
                "class_name": names[class_id],
                "precision": precision[class_id] if class_id < len(precision) else float("nan"),
                "recall": recall[class_id] if class_id < len(recall) else float("nan"),
                "AP50": ap50[class_id] if class_id < len(ap50) else float("nan"),
                "mAP50_95": (
                    map50_95[class_id]
                    if class_id < len(map50_95)
                    else float("nan")
                ),
            }
        )
    return rows


def run_one(seed: int, task: str, weight: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    config = TASK_CONFIG[task]
    model = YOLO(str(weight))
    names = names_as_dict(model)
    data_yaml = discover_data_yaml(weight, seed, task, names)

    print("\n" + "=" * 112)
    print(f"开始评价：seed{seed} | {config['display_name']}")
    print("=" * 112)
    print(f"权重：{weight}")
    print(f"数据集YAML：{data_yaml}")
    print("固定划分：test")
    print(f"imgsz={config['imgsz']} | batch={config['batch']} | device={DEVICE}")

    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=config["imgsz"],
        batch=config["batch"],
        device=DEVICE,
        workers=WORKERS,
        half=True,
        plots=False,
        save_json=False,
        project=str(ULTRA_OUT),
        name=f"{config['display_name']}_seed{seed}",
        exist_ok=True,
        verbose=True,
    )

    block = extract_metric_block(metrics, config["metric_type"])
    summary = metric_summary(block)
    speed = getattr(metrics, "speed", {}) or {}

    row: dict[str, Any] = {
        "seed": seed,
        "task": config["display_name"],
        "ultralytics_task": task,
        "metric_type": config["metric_type"],
        "weight": str(weight),
        "data_yaml": str(data_yaml),
        "split": "test",
        "imgsz": config["imgsz"],
        "batch": config["batch"],
        **summary,
        "preprocess_ms_per_image": to_float(speed.get("preprocess")),
        "inference_ms_per_image": to_float(speed.get("inference")),
        "postprocess_ms_per_image": to_float(speed.get("postprocess")),
    }

    if task == "segment":
        box_block = getattr(metrics, "box", None)
        if box_block is not None:
            row["secondary_box_mAP50"] = to_float(getattr(box_block, "map50", None))
            row["secondary_box_mAP50_95"] = to_float(getattr(box_block, "map", None))

    class_rows = per_class_metrics(
        block,
        names,
        seed,
        config["display_name"],
        config["metric_type"],
    )

    print(
        f"结果：P={row['precision']:.4f} | R={row['recall']:.4f} | "
        f"mAP50={row['mAP50']:.4f} | mAP50-95={row['mAP50_95']:.4f} | "
        f"Inference={row['inference_ms_per_image']:.3f} ms/image"
    )

    return row, class_rows


def mean_std(values: list[float]) -> tuple[float, float]:
    clean = [float(value) for value in values if np.isfinite(value)]
    if not clean:
        return float("nan"), float("nan")
    if len(clean) == 1:
        return clean[0], 0.0
    return statistics.mean(clean), statistics.stdev(clean)


def summarize_overall(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    metrics = [
        "precision",
        "recall",
        "mAP50",
        "mAP50_95",
        "preprocess_ms_per_image",
        "inference_ms_per_image",
        "postprocess_ms_per_image",
    ]

    for task_name in sorted({row["task"] for row in rows}):
        task_rows = [row for row in rows if row["task"] == task_name]
        summary: dict[str, Any] = {
            "task": task_name,
            "metric_type": task_rows[0]["metric_type"],
            "number_of_seeds": len(task_rows),
        }

        for metric in metrics:
            mean_value, std_value = mean_std([to_float(row.get(metric)) for row in task_rows])
            summary[f"{metric}_mean"] = mean_value
            summary[f"{metric}_std"] = std_value

        output.append(summary)

    return output


def summarize_per_class(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    metrics = ["precision", "recall", "AP50", "mAP50_95"]

    keys = sorted(
        {
            (
                row["task"],
                row["metric_type"],
                int(row["class_id"]),
                row["class_name"],
            )
            for row in rows
        }
    )

    for task_name, metric_type, class_id, class_name in keys:
        class_rows = [
            row
            for row in rows
            if row["task"] == task_name and int(row["class_id"]) == class_id
        ]
        summary: dict[str, Any] = {
            "task": task_name,
            "metric_type": metric_type,
            "class_id": class_id,
            "class_name": class_name,
            "number_of_seeds": len(class_rows),
        }

        for metric in metrics:
            mean_value, std_value = mean_std(
                [to_float(row.get(metric)) for row in class_rows]
            )
            summary[f"{metric}_mean"] = mean_value
            summary[f"{metric}_std"] = std_value

        output.append(summary)

    return output


def print_summary(rows: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 112)
    print("Stage 9A 三随机种子单模型固定测试集结果")
    print("=" * 112)

    for row in rows:
        print(
            f"{row['task']} | "
            f"P={row['precision_mean']:.4f}±{row['precision_std']:.4f} | "
            f"R={row['recall_mean']:.4f}±{row['recall_std']:.4f} | "
            f"mAP50={row['mAP50_mean']:.4f}±{row['mAP50_std']:.4f} | "
            f"mAP50-95={row['mAP50_95_mean']:.4f}±{row['mAP50_95_std']:.4f} | "
            f"Inference={row['inference_ms_per_image_mean']:.3f}"
            f"±{row['inference_ms_per_image_std']:.3f} ms/image"
        )


def main() -> None:
    print(f"脚本版本：{SCRIPT_VERSION}")
    if not STAGE7C.is_dir():
        raise FileNotFoundError(f"Stage 7C目录不存在：{STAGE7C}")

    manifest_rows: list[dict[str, Any]] = []
    overall_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []

    discovered = {seed: discover_weights(seed) for seed in SEEDS}

    for seed in SEEDS:
        for task in ["segment", "detect"]:
            weight = discovered[seed][task]
            row, current_class_rows = run_one(seed, task, weight)
            overall_rows.append(row)
            class_rows.extend(current_class_rows)
            manifest_rows.append(
                {
                    "seed": seed,
                    "task": row["task"],
                    "weight": row["weight"],
                    "data_yaml": row["data_yaml"],
                    "split": row["split"],
                    "imgsz": row["imgsz"],
                    "batch": row["batch"],
                }
            )

            write_csv(OUT / "per_seed_single_model_metrics_partial.csv", overall_rows)
            write_csv(OUT / "per_class_metrics_partial.csv", class_rows)

    overall_summary = summarize_overall(overall_rows)
    class_summary = summarize_per_class(class_rows)

    write_csv(OUT / "resolved_input_manifest.csv", manifest_rows)
    write_csv(OUT / "per_seed_single_model_metrics.csv", overall_rows)
    write_csv(OUT / "per_class_ap_by_seed.csv", class_rows)
    write_csv(OUT / "three_seed_single_model_summary.csv", overall_summary)
    write_csv(OUT / "per_class_three_seed_summary.csv", class_summary)

    report = {
        "experiment": "Stage 9A three-seed single-model fixed-test mAP evaluation",
        "training_performed": False,
        "internet_download_required": False,
        "stage7c_input": str(STAGE7C),
        "output_dir": str(OUT),
        "seeds": SEEDS,
        "device": DEVICE,
        "workers": WORKERS,
        "evaluation_split": "test",
        "manifest": manifest_rows,
        "per_seed_metrics": overall_rows,
        "three_seed_summary": overall_summary,
        "per_class_three_seed_summary": class_summary,
    }
    write_json(OUT / "stage9a_three_seed_single_model_map_report.json", report)

    print_summary(overall_summary)

    print("\n逐类别三种子结果：")
    for row in class_summary:
        print(
            f"{row['task']} / {row['class_name']} | "
            f"AP50={row['AP50_mean']:.4f}±{row['AP50_std']:.4f} | "
            f"mAP50-95={row['mAP50_95_mean']:.4f}±{row['mAP50_95_std']:.4f}"
        )

    print("\n结果目录：", OUT)
    for filename in [
        "resolved_input_manifest.csv",
        "per_seed_single_model_metrics.csv",
        "per_class_ap_by_seed.csv",
        "three_seed_single_model_summary.csv",
        "per_class_three_seed_summary.csv",
        "stage9a_three_seed_single_model_map_report.json",
    ]:
        print(OUT / filename)


if __name__ == "__main__":
    main()
