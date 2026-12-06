from __future__ import annotations

import csv
import gc
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import yaml
from ultralytics import YOLO


ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

STAGE7C = RUNS / "stage7c_3seed_leakage_free_v3"
STAGE4 = RUNS / "stage4_parallel_branch_conflict_fusion_20260719_133424"

OUT = RUNS / "stage9b2a_matched_seed_pre_hn_baseline_training_v2"

SEG_BASELINE_YAML = Path(
    os.getenv(
        "SEG_BASELINE_YAML",
        str(ROOT / "stage7b_rebuilt_base_seed44_20260719_162130" / "data.yaml"),
    )
)
DET_BASELINE_YAML = Path(
    os.getenv(
        "DET_BASELINE_YAML",
        str(ROOT / "foreign_bird_large_2class_seed42" / "data.yaml"),
    )
)

SEG_FALLBACK_INIT = (
    ROOT
    / "KEEP_FINAL_RESULTS_20260623_144015"
    / "seg517_negative_aware_3runs"
    / "yolov8s_seg_img640_negaware_seed44"
    / "weights"
    / "best.pt"
)
DET_FALLBACK_INIT = (
    RUNS
    / "foreign_bird_large_2class_3runs"
    / "yolov8m_img960_large_seed44"
    / "weights"
    / "best.pt"
)

SEEDS = [42, 43, 44]
DEVICE = os.getenv("DEVICE", "0")
WORKERS = int(os.getenv("WORKERS", "8"))
FORCE_RETRAIN = os.getenv("FORCE_RETRAIN", "0") == "1"

VERSION = "stage9b2a_v2_20260802"

IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

# Only arguments that are valid for Ultralytics training are copied from the
# completed Stage 7C runs. Runtime paths, seed, data and output names are
# always overridden below.
TRAIN_ARG_WHITELIST = {
    "epochs",
    "time",
    "patience",
    "batch",
    "imgsz",
    "save",
    "save_period",
    "cache",
    "pretrained",
    "optimizer",
    "verbose",
    "deterministic",
    "single_cls",
    "rect",
    "cos_lr",
    "close_mosaic",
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
    "pose",
    "kobj",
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
    "copy_paste",
    "copy_paste_mode",
    "auto_augment",
    "erasing",
    "crop_fraction",
}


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


def to_serializable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {
            str(key): to_serializable(child)
            for key, child in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [to_serializable(child) for child in value]
    return value


def resolve_path(value: str | Path, anchors: Iterable[Path]) -> Path | None:
    raw = Path(str(value)).expanduser()

    candidates: list[Path] = []

    if raw.is_absolute():
        candidates.append(raw)
    else:
        for anchor in anchors:
            candidates.append(anchor / raw)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    return None


def find_args_yaml(seed: int, task: str) -> Path:
    if task == "segment":
        expected = (
            STAGE7C
            / f"seed_{seed}"
            / "seg_training"
            / f"seg_seed{seed}"
            / "args.yaml"
        )
        task_keyword = "seg"
    else:
        expected = (
            STAGE7C
            / f"seed_{seed}"
            / "det_training"
            / f"det_seed{seed}"
            / "args.yaml"
        )
        task_keyword = "det"

    if expected.is_file():
        return expected.resolve()

    seed_dir = STAGE7C / f"seed_{seed}"
    candidates = sorted(seed_dir.rglob("args.yaml"))

    filtered: list[Path] = []
    for path in candidates:
        lower = str(path).lower()
        if task_keyword in lower:
            filtered.append(path)

    if len(filtered) == 1:
        return filtered[0].resolve()

    raise FileNotFoundError(
        f"无法唯一找到seed{seed} {task}的args.yaml。\n"
        + "\n".join(str(path) for path in filtered)
    )


def find_hn_best_weight(seed: int, task: str) -> Path:
    if task == "segment":
        expected = (
            STAGE7C
            / f"seed_{seed}"
            / "seg_training"
            / f"seg_seed{seed}"
            / "weights"
            / "best.pt"
        )
    else:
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
    candidates = sorted(seed_dir.rglob("weights/best.pt"))

    matched: list[Path] = []
    for weight in candidates:
        try:
            model = YOLO(str(weight))
        except Exception:
            continue

        if str(model.task) == task:
            matched.append(weight.resolve())

    if len(matched) == 1:
        return matched[0]

    raise FileNotFoundError(
        f"无法唯一找到seed{seed} {task}的HN权重。\n"
        + "\n".join(str(path) for path in matched)
    )


def class_names(data: dict[str, Any]) -> list[str]:
    names = data.get("names")

    if isinstance(names, list):
        return [str(value) for value in names]

    if isinstance(names, dict):
        return [
            str(names[key])
            for key in sorted(names, key=lambda value: int(value))
        ]

    raise ValueError("数据集YAML缺少可识别的names字段")


def dataset_root(data_yaml: Path, data: dict[str, Any]) -> Path:
    root_value = data.get("path")

    if root_value is None:
        return data_yaml.parent.resolve()

    root = Path(str(root_value)).expanduser()

    if not root.is_absolute():
        root = data_yaml.parent / root

    return root.resolve()


def list_images_from_entry(
    entry: Any,
    data_yaml: Path,
    data: dict[str, Any],
) -> list[Path]:
    if entry is None:
        return []

    if isinstance(entry, (list, tuple)):
        output: list[Path] = []
        for item in entry:
            output.extend(
                list_images_from_entry(
                    item,
                    data_yaml,
                    data,
                )
            )
        return sorted(set(output))

    root = dataset_root(data_yaml, data)
    raw = Path(str(entry)).expanduser()

    anchors = [
        root,
        data_yaml.parent,
    ]

    path = resolve_path(raw, anchors)

    if path is None:
        raise FileNotFoundError(
            f"无法解析数据集划分路径：{entry}\n"
            f"YAML：{data_yaml}\n"
            f"数据集根目录：{root}"
        )

    if path.is_dir():
        return sorted(
            candidate.resolve()
            for candidate in path.rglob("*")
            if candidate.is_file()
            and candidate.suffix.lower() in IMAGE_SUFFIXES
        )

    if path.is_file() and path.suffix.lower() == ".txt":
        output: list[Path] = []

        for line in path.read_text(
            encoding="utf-8",
            errors="ignore",
        ).splitlines():
            line = line.strip()

            if not line:
                continue

            image_path = resolve_path(
                line,
                [
                    path.parent,
                    root,
                    data_yaml.parent,
                ],
            )

            if image_path is None:
                raise FileNotFoundError(
                    f"列表中的图像不存在：{line}\n列表：{path}"
                )

            output.append(image_path.resolve())

        return sorted(set(output))

    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
        return [path.resolve()]

    raise ValueError(
        f"不支持的数据集划分格式：{path}"
    )


def inspect_dataset(
    data_yaml: Path,
    expected_names: list[str],
) -> dict[str, Any]:
    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"数据集YAML不存在：{data_yaml}"
        )

    data = read_yaml(data_yaml)
    names = class_names(data)

    if names != expected_names:
        raise ValueError(
            f"类别顺序不符合预期：{data_yaml}\n"
            f"当前：{names}\n"
            f"预期：{expected_names}"
        )

    for split in ["train", "val", "test"]:
        if split not in data:
            raise ValueError(
                f"数据集YAML缺少{split}字段：{data_yaml}"
            )

    split_images = {
        split: list_images_from_entry(
            data[split],
            data_yaml,
            data,
        )
        for split in ["train", "val", "test"]
    }

    train_set = set(split_images["train"])
    val_set = set(split_images["val"])
    test_set = set(split_images["test"])

    overlaps = {
        "train_val_overlap": len(train_set & val_set),
        "train_test_overlap": len(train_set & test_set),
        "val_test_overlap": len(val_set & test_set),
    }

    if any(overlaps.values()):
        raise RuntimeError(
            f"数据集内部存在路径级重叠：{data_yaml}\n{overlaps}"
        )

    return {
        "yaml": str(data_yaml.resolve()),
        "names": names,
        "root": str(dataset_root(data_yaml, data)),
        "train_count": len(split_images["train"]),
        "val_count": len(split_images["val"]),
        "test_count": len(split_images["test"]),
        **overlaps,
        "train_images": split_images["train"],
        "val_images": split_images["val"],
        "test_images": split_images["test"],
    }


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

    if match:
        return match.group(1).lower()

    return stem.lower()


def load_system_test_image_paths() -> list[Path]:
    """
    Reconstruct the exact fixed 201-image system test set:
      - 86 single-label anomaly images from Stage 4
      - 115 independent normal images selected by the Stage 7C scene split

    Do not read every key from seg_scores.json because that cache contains
    additional development/evaluation images.
    """
    anomaly_json = STAGE4 / "test_branch_predictions.json"

    if not anomaly_json.is_file():
        raise FileNotFoundError(anomaly_json)

    anomaly_rows = json.loads(
        anomaly_json.read_text(encoding="utf-8")
    )

    anomaly_paths: list[Path] = []

    for row in anomaly_rows:
        gt_classes = row.get("gt_classes", [])

        if len(gt_classes) != 1:
            continue

        image_path = Path(row["image_path"]).resolve()

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        anomaly_paths.append(image_path)

    anomaly_paths = sorted(set(anomaly_paths))

    if len(anomaly_paths) != 86:
        raise RuntimeError(
            f"固定异常测试集应为86张，当前解析到{len(anomaly_paths)}张"
        )

    normal_split_path = STAGE7C / "normal_scene_split.json"

    if not normal_split_path.is_file():
        raise FileNotFoundError(normal_split_path)

    normal_split = json.loads(
        normal_split_path.read_text(encoding="utf-8")
    )

    normal_test_scenes = {
        str(value).lower()
        for value in normal_split["test_scene_keys"]
    }

    stage6b_candidates = sorted(
        (
            path
            for path in STAGE4.glob("stage6b_true_normal_eval_*")
            if path.is_dir()
            and (path / "validation_normal_predictions.json").is_file()
            and (path / "test_normal_predictions.json").is_file()
        ),
        key=lambda path: path.stat().st_mtime,
    )

    if not stage6b_candidates:
        raise FileNotFoundError(
            f"没有找到Stage 6B正常样本预测目录：{STAGE4}"
        )

    stage6b = stage6b_candidates[-1]
    normal_paths: list[Path] = []

    for filename in [
        "validation_normal_predictions.json",
        "test_normal_predictions.json",
    ]:
        rows = json.loads(
            (stage6b / filename).read_text(encoding="utf-8")
        )

        for row in rows:
            if scene_key(str(row["image"])) not in normal_test_scenes:
                continue

            image_path = Path(row["image_path"]).resolve()

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            normal_paths.append(image_path)

    normal_paths = sorted(set(normal_paths))

    if len(normal_paths) != 115:
        raise RuntimeError(
            f"固定正常测试集应为115张，当前解析到{len(normal_paths)}张"
        )

    paths = sorted(set(anomaly_paths + normal_paths))

    if len(paths) != 201:
        raise RuntimeError(
            f"固定系统测试集应为201张，当前解析到{len(paths)}张"
        )

    print(
        f"固定系统测试集审计：异常={len(anomaly_paths)}，"
        f"正常={len(normal_paths)}，合计={len(paths)}"
    )

    return paths


def resolve_hn_data_yaml(
    args_yaml: Path,
    args: dict[str, Any],
) -> Path:
    data_value = args.get("data")

    if not data_value:
        raise ValueError(
            f"训练参数缺少data字段：{args_yaml}"
        )

    resolved = resolve_path(
        str(data_value),
        [
            args_yaml.parent,
            ROOT,
            Path.cwd(),
        ],
    )

    if resolved is None or not resolved.is_file():
        raise FileNotFoundError(
            f"无法解析HN数据YAML：{data_value}\n来源：{args_yaml}"
        )

    return resolved


def resolve_initial_weight(
    task: str,
    args_yaml: Path,
    args: dict[str, Any],
) -> Path:
    model_value = args.get("model")

    if model_value:
        resolved = resolve_path(
            str(model_value),
            [
                args_yaml.parent,
                ROOT,
                Path.cwd(),
            ],
        )

        if resolved is not None and resolved.is_file():
            model = YOLO(str(resolved))

            if str(model.task) != task:
                raise ValueError(
                    f"初始化权重任务不匹配：{resolved}\n"
                    f"当前task={model.task}，预期={task}"
                )

            return resolved

    fallback = (
        SEG_FALLBACK_INIT
        if task == "segment"
        else DET_FALLBACK_INIT
    )

    if not fallback.is_file():
        raise FileNotFoundError(
            f"args.yaml中的model无法解析，备用初始化权重也不存在。\n"
            f"args model={model_value}\n"
            f"fallback={fallback}"
        )

    model = YOLO(str(fallback))

    if str(model.task) != task:
        raise ValueError(
            f"备用初始化权重任务不匹配：{fallback}"
        )

    return fallback.resolve()


def training_kwargs_from_args(
    args: dict[str, Any],
    baseline_yaml: Path,
    seed: int,
    project: Path,
    name: str,
) -> dict[str, Any]:
    kwargs = {
        key: value
        for key, value in args.items()
        if key in TRAIN_ARG_WHITELIST
    }

    if "epochs" not in kwargs:
        raise ValueError(
            "Stage 7C args.yaml中没有epochs，不能严格复现实验"
        )

    if "imgsz" not in kwargs:
        raise ValueError(
            "Stage 7C args.yaml中没有imgsz，不能严格复现实验"
        )

    if "batch" not in kwargs:
        raise ValueError(
            "Stage 7C args.yaml中没有batch，不能严格复现实验"
        )

    # Never reuse old image caches when changing from the HN dataset back to
    # the baseline dataset.
    kwargs["cache"] = False

    kwargs.update(
        {
            "data": str(baseline_yaml.resolve()),
            "seed": seed,
            "deterministic": True,
            "device": DEVICE,
            "workers": WORKERS,
            "project": str(project),
            "name": name,
            "exist_ok": True,
            "resume": False,
            "save": True,
            "val": True,
            "plots": True,
            "verbose": True,
        }
    )

    return kwargs


def output_best_weight(
    task: str,
    seed: int,
) -> Path:
    if task == "segment":
        return (
            OUT
            / f"seed_{seed}"
            / "seg_training"
            / f"baseline_seg_seed{seed}"
            / "weights"
            / "best.pt"
        )

    return (
        OUT
        / f"seed_{seed}"
        / "det_training"
        / f"baseline_det_seed{seed}"
        / "weights"
        / "best.pt"
    )


def train_one(
    task: str,
    seed: int,
    initial_weight: Path,
    kwargs: dict[str, Any],
) -> Path:
    best_weight = output_best_weight(task, seed)

    if best_weight.is_file() and not FORCE_RETRAIN:
        print(
            f"[跳过训练] 已存在：{best_weight}"
        )
        return best_weight.resolve()

    print("\n" + "=" * 118)
    print(
        f"开始训练匹配基线：seed{seed} | {task}"
    )
    print("=" * 118)
    print(f"初始化权重：{initial_weight}")
    print(f"基线数据集：{kwargs['data']}")
    print(
        f"epochs={kwargs['epochs']} | "
        f"imgsz={kwargs['imgsz']} | "
        f"batch={kwargs['batch']} | "
        f"device={DEVICE}"
    )

    model = YOLO(str(initial_weight))
    model.train(**kwargs)

    if not best_weight.is_file():
        raise FileNotFoundError(
            f"训练完成后没有找到best.pt：{best_weight}"
        )

    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return best_weight.resolve()


def metric_value(obj: Any, name: str) -> float:
    value = getattr(obj, name, float("nan"))

    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def validate_fixed_test(
    task: str,
    seed: int,
    weight: Path,
    data_yaml: Path,
    imgsz: int,
    batch: Any,
) -> dict[str, Any]:
    print("\n" + "-" * 118)
    print(
        f"固定测试集评价：seed{seed} | {task}"
    )
    print("-" * 118)
    print(f"权重：{weight}")
    print(f"YAML：{data_yaml}")
    print(f"split=test | imgsz={imgsz} | batch={batch}")

    model = YOLO(str(weight))

    metrics = model.val(
        data=str(data_yaml.resolve()),
        split="test",
        imgsz=imgsz,
        batch=batch,
        device=DEVICE,
        workers=WORKERS,
        half=True,
        plots=False,
        save_json=False,
        project=str(OUT / "fixed_test_validation"),
        name=f"{task}_seed{seed}",
        exist_ok=True,
        verbose=True,
    )

    if task == "segment":
        primary = getattr(metrics, "seg", None)
        if primary is None:
            raise RuntimeError(
                f"seed{seed}分割评价缺少metrics.seg"
            )
    else:
        primary = getattr(metrics, "box", None)
        if primary is None:
            raise RuntimeError(
                f"seed{seed}检测评价缺少metrics.box"
            )

    speed = getattr(metrics, "speed", {}) or {}

    row = {
        "seed": seed,
        "task": task,
        "weight": str(weight),
        "data_yaml": str(data_yaml.resolve()),
        "split": "test",
        "imgsz": imgsz,
        "batch": batch,
        "precision": metric_value(primary, "mp"),
        "recall": metric_value(primary, "mr"),
        "mAP50": metric_value(primary, "map50"),
        "mAP50_95": metric_value(primary, "map"),
        "inference_ms_per_image": float(
            speed.get("inference", float("nan"))
        ),
    }

    print(
        f"结果：P={row['precision']:.4f} | "
        f"R={row['recall']:.4f} | "
        f"mAP50={row['mAP50']:.4f} | "
        f"mAP50-95={row['mAP50_95']:.4f}"
    )

    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return row


def main() -> None:
    print("=" * 118)
    print("Stage 9B-2A V2 匹配随机种子硬负样本优化前基线训练")
    print("=" * 118)
    print(f"脚本版本：{VERSION}")
    print(f"输出目录：{OUT}")
    print(f"设备：{DEVICE}")
    print(f"强制重训：{FORCE_RETRAIN}")

    if not STAGE7C.is_dir():
        raise FileNotFoundError(STAGE7C)

    OUT.mkdir(parents=True, exist_ok=True)

    seg_yaml_content = read_yaml(SEG_BASELINE_YAML)
    seg_names = class_names(seg_yaml_content)

    if len(seg_names) != 1:
        raise ValueError(
            "分割基线数据集应只有一个类别，当前为："
            + str(seg_names)
        )

    seg_dataset = inspect_dataset(
        SEG_BASELINE_YAML,
        seg_names,
    )
    det_dataset = inspect_dataset(
        DET_BASELINE_YAML,
        ["foreign_object", "bird_nest"],
    )

    system_test_paths = load_system_test_image_paths()
    system_test_basenames = {
        path.name
        for path in system_test_paths
    }

    dataset_audit_rows: list[dict[str, Any]] = []

    for task, audit in [
        ("segment", seg_dataset),
        ("detect", det_dataset),
    ]:
        train_paths = audit["train_images"]
        train_basenames = {
            path.name
            for path in train_paths
        }

        exact_overlap = len(
            set(train_paths) & set(system_test_paths)
        )
        basename_overlap = sorted(
            train_basenames & system_test_basenames
        )

        dataset_audit_rows.append(
            {
                "task": task,
                "baseline_yaml": audit["yaml"],
                "class_names": "|".join(audit["names"]),
                "train_count": audit["train_count"],
                "val_count": audit["val_count"],
                "test_count": audit["test_count"],
                "train_val_overlap": audit["train_val_overlap"],
                "train_test_overlap": audit["train_test_overlap"],
                "val_test_overlap": audit["val_test_overlap"],
                "system_test_exact_path_overlap": exact_overlap,
                "system_test_basename_overlap": len(
                    basename_overlap
                ),
                "basename_overlap_examples": "|".join(
                    basename_overlap[:20]
                ),
            }
        )

        if exact_overlap:
            raise RuntimeError(
                f"{task}基线训练集与固定系统测试集存在"
                f"{exact_overlap}个完全相同路径，停止训练"
            )

        if basename_overlap:
            raise RuntimeError(
                f"{task}基线训练集与固定系统测试集存在"
                f"{len(basename_overlap)}个同名图像，停止训练。\n"
                + "\n".join(basename_overlap[:20])
            )

    write_csv(
        OUT / "dataset_leakage_audit.csv",
        dataset_audit_rows,
    )

    print("\n数据集审计通过：")
    for row in dataset_audit_rows:
        print(
            f"{row['task']} | "
            f"train={row['train_count']} | "
            f"val={row['val_count']} | "
            f"test={row['test_count']} | "
            f"system-test overlap=0"
        )

    manifest_rows: list[dict[str, Any]] = []
    configs: list[dict[str, Any]] = []

    for seed in SEEDS:
        for task, baseline_yaml in [
            ("segment", SEG_BASELINE_YAML),
            ("detect", DET_BASELINE_YAML),
        ]:
            args_yaml = find_args_yaml(seed, task)
            source_args = read_yaml(args_yaml)
            hn_data_yaml = resolve_hn_data_yaml(
                args_yaml,
                source_args,
            )
            initial_weight = resolve_initial_weight(
                task,
                args_yaml,
                source_args,
            )
            hn_best_weight = find_hn_best_weight(
                seed,
                task,
            )

            if task == "segment":
                project = (
                    OUT
                    / f"seed_{seed}"
                    / "seg_training"
                )
                name = f"baseline_seg_seed{seed}"
            else:
                project = (
                    OUT
                    / f"seed_{seed}"
                    / "det_training"
                )
                name = f"baseline_det_seed{seed}"

            kwargs = training_kwargs_from_args(
                source_args,
                baseline_yaml,
                seed,
                project,
                name,
            )

            config = {
                "seed": seed,
                "task": task,
                "args_yaml": args_yaml,
                "hn_data_yaml": hn_data_yaml,
                "baseline_data_yaml": baseline_yaml.resolve(),
                "initial_weight": initial_weight,
                "hn_best_weight": hn_best_weight,
                "training_kwargs": kwargs,
            }
            configs.append(config)

            manifest_rows.append(
                {
                    "seed": seed,
                    "task": task,
                    "source_args_yaml": str(args_yaml),
                    "source_hn_data_yaml": str(hn_data_yaml),
                    "baseline_data_yaml": str(
                        baseline_yaml.resolve()
                    ),
                    "initial_weight": str(initial_weight),
                    "existing_hn_best_weight": str(
                        hn_best_weight
                    ),
                    "output_baseline_best_weight": str(
                        output_best_weight(task, seed)
                    ),
                    "epochs": kwargs["epochs"],
                    "imgsz": kwargs["imgsz"],
                    "batch": kwargs["batch"],
                    "optimizer": kwargs.get(
                        "optimizer",
                        "",
                    ),
                    "lr0": kwargs.get("lr0", ""),
                    "lrf": kwargs.get("lrf", ""),
                    "patience": kwargs.get(
                        "patience",
                        "",
                    ),
                    "close_mosaic": kwargs.get(
                        "close_mosaic",
                        "",
                    ),
                }
            )

    write_csv(
        OUT / "matched_baseline_training_manifest.csv",
        manifest_rows,
    )

    write_json(
        OUT / "resolved_training_configuration.json",
        to_serializable(configs),
    )

    print("\n六组匹配训练配置：")
    for row in manifest_rows:
        print(
            f"seed{row['seed']} {row['task']} | "
            f"epochs={row['epochs']} | "
            f"imgsz={row['imgsz']} | "
            f"batch={row['batch']}"
        )
        print(
            f"  init={row['initial_weight']}"
        )
        print(
            f"  data={row['baseline_data_yaml']}"
        )

    trained_rows: list[dict[str, Any]] = []
    fixed_test_rows: list[dict[str, Any]] = []

    for config in configs:
        seed = int(config["seed"])
        task = str(config["task"])
        kwargs = config["training_kwargs"]

        best_weight = train_one(
            task,
            seed,
            Path(config["initial_weight"]),
            kwargs,
        )

        trained_row = {
            "seed": seed,
            "task": task,
            "baseline_best_weight": str(best_weight),
            "hn_best_weight": str(
                config["hn_best_weight"]
            ),
            "initial_weight": str(
                config["initial_weight"]
            ),
            "baseline_data_yaml": str(
                config["baseline_data_yaml"]
            ),
            "hn_data_yaml": str(
                config["hn_data_yaml"]
            ),
            "epochs": kwargs["epochs"],
            "imgsz": kwargs["imgsz"],
            "batch": kwargs["batch"],
            "status": "OK",
        }
        trained_rows.append(trained_row)

        write_csv(
            OUT / "completed_baseline_models_partial.csv",
            trained_rows,
        )

        fixed_test_row = validate_fixed_test(
            task,
            seed,
            best_weight,
            Path(config["baseline_data_yaml"]),
            int(kwargs["imgsz"]),
            kwargs["batch"],
        )
        fixed_test_rows.append(fixed_test_row)

        write_csv(
            OUT / "baseline_fixed_test_metrics_partial.csv",
            fixed_test_rows,
        )

    write_csv(
        OUT / "completed_baseline_models.csv",
        trained_rows,
    )
    write_csv(
        OUT / "baseline_fixed_test_metrics.csv",
        fixed_test_rows,
    )

    report = {
        "experiment": (
            "Stage 9B-2A matched-seed pre-hard-negative "
            "baseline training"
        ),
        "script_version": VERSION,
        "seeds": SEEDS,
        "device": DEVICE,
        "force_retrain": FORCE_RETRAIN,
        "dataset_audit": dataset_audit_rows,
        "training_manifest": manifest_rows,
        "completed_models": trained_rows,
        "fixed_test_metrics": fixed_test_rows,
        "next_stage": (
            "Stage 9B-2B will infer the 201-image fixed system "
            "test set and evaluate matched A3/A4/A5/A7 ablations."
        ),
    }

    write_json(
        OUT / "stage9b2a_matched_seed_baseline_training_report.json",
        report,
    )

    print("\n" + "=" * 118)
    print("Stage 9B-2A 六个匹配基线模型训练完成")
    print("=" * 118)

    for row in fixed_test_rows:
        print(
            f"seed{row['seed']} {row['task']} | "
            f"P={row['precision']:.4f} | "
            f"R={row['recall']:.4f} | "
            f"mAP50={row['mAP50']:.4f} | "
            f"mAP50-95={row['mAP50_95']:.4f}"
        )

    print("\n结果目录：", OUT)
    for filename in [
        "dataset_leakage_audit.csv",
        "matched_baseline_training_manifest.csv",
        "resolved_training_configuration.json",
        "completed_baseline_models.csv",
        "baseline_fixed_test_metrics.csv",
        "stage9b2a_matched_seed_baseline_training_report.json",
    ]:
        print(OUT / filename)


if __name__ == "__main__":
    main()
