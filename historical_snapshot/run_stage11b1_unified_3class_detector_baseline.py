from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import os
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO


VERSION = "stage11b1_v1_20260809"

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

STAGE9B2A = RUNS / "stage9b2a_matched_seed_pre_hn_baseline_training_v2"
STAGE9B2B = RUNS / "stage9b2b_matched_seed_system_ablation_evaluation_v2"

FIXED_MANIFEST = STAGE9B2B / "fixed_system_test_manifest.csv"
CONFUSION_COUNTS = STAGE9B2B / "confusion_counts_all_variants.csv"
REFERENCE_METRICS = STAGE9B2B / "per_seed_matched_ablation_metrics.csv"

OUT = RUNS / "stage11b1_unified_3class_detector_baseline"
DATASET_ROOT = OUT / "dataset_unified_3class"

SEEDS = [42, 43, 44]

MODEL_INIT = os.getenv("MODEL_INIT", "yolov8m.pt")
DEVICE = os.getenv("DEVICE", "0")
WORKERS = int(os.getenv("WORKERS", "8"))

PREDICT_CONF = float(os.getenv("PREDICT_CONF", "0.001"))
PREDICT_IOU = float(os.getenv("PREDICT_IOU", "0.70"))

TAU_B = float(os.getenv("TAU_B", "0.30"))
TAU_F = float(os.getenv("TAU_F", "0.25"))
TAU_N = float(os.getenv("TAU_N", "0.25"))

FORCE_REBUILD_DATASET = int(os.getenv("FORCE_REBUILD_DATASET", "0"))
REUSE_EXISTING_MODELS = int(os.getenv("REUSE_EXISTING_MODELS", "1"))

UNIFIED_NAMES = {
    0: "broken",
    1: "foreign",
    2: "bird",
}

IMAGE_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}


# ======================================================================================
# Basic utilities
# ======================================================================================

def read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"YAML不是字典：{path}")
    return value


def write_yaml(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(value, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while True:
            block = file.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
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


def normalize_class_name(value: Any) -> str:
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
    }
    return mapping.get(text, text)


def names_dict(data_yaml: dict[str, Any]) -> dict[int, str]:
    names = data_yaml.get("names")
    if isinstance(names, list):
        return {i: normalize_class_name(v) for i, v in enumerate(names)}
    if isinstance(names, dict):
        return {int(k): normalize_class_name(v) for k, v in names.items()}
    raise RuntimeError("data.yaml缺少可解析的names")


# ======================================================================================
# Locate the exact pre-HN baseline datasets used by Stage 9B-2A
# ======================================================================================

def training_args_path(seed: int, branch: str) -> Path:
    if branch == "seg":
        return (
            STAGE9B2A
            / f"seed_{seed}"
            / "seg_training"
            / f"baseline_seg_seed{seed}"
            / "args.yaml"
        )
    if branch == "det":
        return (
            STAGE9B2A
            / f"seed_{seed}"
            / "det_training"
            / f"baseline_det_seed{seed}"
            / "args.yaml"
        )
    raise ValueError(branch)


def resolve_yaml_reference(value: Any, args_path: Path) -> Path:
    raw = Path(str(value))

    candidates = [
        raw,
        ROOT / raw,
        args_path.parent / raw,
        args_path.parent.parent / raw,
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    # Exact basename recovery under /root/autodl-tmp only.
    if raw.name:
        hits = list(ROOT.rglob(raw.name))
        file_hits = [p for p in hits if p.is_file()]
        if len(file_hits) == 1:
            return file_hits[0].resolve()

    raise FileNotFoundError(
        f"无法解析训练args中的data路径：{value}；来源：{args_path}"
    )


def load_branch_dataset_paths() -> tuple[Path, Path, dict[str, Any]]:
    records = []

    for seed in SEEDS:
        for branch in ["seg", "det"]:
            args_path = training_args_path(seed, branch)
            args = read_yaml(args_path)
            if "data" not in args:
                raise KeyError(f"{args_path}缺少data字段")
            resolved = resolve_yaml_reference(args["data"], args_path)
            records.append(
                {
                    "seed": seed,
                    "branch": branch,
                    "args_path": str(args_path),
                    "data_value": str(args["data"]),
                    "data_yaml": str(resolved),
                }
            )

    write_csv(OUT / "source_training_dataset_audit.csv", records)

    seg_paths = {
        row["data_yaml"] for row in records if row["branch"] == "seg"
    }
    det_paths = {
        row["data_yaml"] for row in records if row["branch"] == "det"
    }

    if len(seg_paths) != 1:
        raise RuntimeError(
            "三个seed的baseline segmentation并未使用同一个data.yaml："
            + str(sorted(seg_paths))
        )
    if len(det_paths) != 1:
        raise RuntimeError(
            "三个seed的baseline detector并未使用同一个data.yaml："
            + str(sorted(det_paths))
        )

    det_args = read_yaml(training_args_path(42, "det"))

    return Path(next(iter(seg_paths))), Path(next(iter(det_paths))), det_args


# ======================================================================================
# Resolve YOLO data YAML image lists
# ======================================================================================

def dataset_base(data_yaml_path: Path, data: dict[str, Any]) -> Path:
    raw = data.get("path", "")
    if raw in ("", None):
        return data_yaml_path.parent.resolve()

    p = Path(str(raw))
    if p.is_absolute():
        return p.resolve()

    return (data_yaml_path.parent / p).resolve()


def expand_image_source(item: Any, base: Path, data_yaml_path: Path) -> list[Path]:
    raw = Path(str(item))

    candidates = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.extend(
            [
                base / raw,
                data_yaml_path.parent / raw,
            ]
        )

    source = None
    for candidate in candidates:
        if candidate.exists():
            source = candidate.resolve()
            break

    if source is None:
        raise FileNotFoundError(
            f"无法解析data.yaml中的图像源：{item}；data={data_yaml_path}"
        )

    if source.is_dir():
        return sorted(
            p.resolve()
            for p in source.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )

    if source.is_file() and source.suffix.lower() == ".txt":
        images = []
        for line in source.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            p = Path(line)
            if not p.is_absolute():
                p = (source.parent / p).resolve()
            if not p.is_file():
                raise FileNotFoundError(p)
            images.append(p)
        return images

    if source.is_file() and source.suffix.lower() in IMAGE_SUFFIXES:
        return [source]

    raise RuntimeError(f"不支持的图像源：{source}")


def split_images(data_yaml_path: Path, split: str) -> list[Path]:
    data = read_yaml(data_yaml_path)
    if split not in data:
        raise KeyError(f"{data_yaml_path}缺少{split}字段")

    base = dataset_base(data_yaml_path, data)
    value = data[split]
    items = value if isinstance(value, list) else [value]

    images: list[Path] = []
    for item in items:
        images.extend(expand_image_source(item, base, data_yaml_path))

    # Deduplicate path references, not content yet.
    unique = sorted(dict.fromkeys(images))
    if not unique:
        raise RuntimeError(f"{data_yaml_path}的{split}没有图像")
    return unique


def derive_label_path(image_path: Path) -> Path | None:
    parts = list(image_path.parts)
    candidates: list[Path] = []

    for index, part in enumerate(parts):
        if part.lower() == "images":
            replaced = parts.copy()
            replaced[index] = "labels"
            candidates.append(Path(*replaced).with_suffix(".txt"))

    candidates.extend(
        [
            image_path.parent.parent / "labels" / image_path.parent.name / f"{image_path.stem}.txt",
            image_path.parent.parent / "labels" / f"{image_path.stem}.txt",
            image_path.parent / f"{image_path.stem}.txt",
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    return None


# ======================================================================================
# Convert source labels to unified detection labels
# ======================================================================================

def polygon_to_box(values: list[float]) -> tuple[float, float, float, float]:
    if len(values) < 6 or len(values) % 2 != 0:
        raise ValueError("polygon坐标数量非法")

    xs = np.asarray(values[0::2], dtype=float)
    ys = np.asarray(values[1::2], dtype=float)

    xmin = float(np.clip(xs.min(), 0.0, 1.0))
    xmax = float(np.clip(xs.max(), 0.0, 1.0))
    ymin = float(np.clip(ys.min(), 0.0, 1.0))
    ymax = float(np.clip(ys.max(), 0.0, 1.0))

    xc = (xmin + xmax) / 2.0
    yc = (ymin + ymax) / 2.0
    w = xmax - xmin
    h = ymax - ymin

    return xc, yc, w, h


def parse_label_lines(
    image_path: Path,
    branch: str,
    source_names: dict[int, str],
) -> list[tuple[int, float, float, float, float]]:
    label_path = derive_label_path(image_path)

    if label_path is None:
        # Missing label = negative only if source dataset genuinely used missing empty labels.
        return []

    raw_lines = [
        line.strip()
        for line in label_path.read_text(
            encoding="utf-8",
            errors="ignore",
        ).splitlines()
        if line.strip()
    ]

    outputs: list[tuple[int, float, float, float, float]] = []

    for line in raw_lines:
        parts = line.split()
        if len(parts) < 5:
            continue

        source_class = int(float(parts[0]))
        coords = [float(v) for v in parts[1:]]

        if branch == "seg":
            # All positive segmentation labels should represent broken strands.
            source_name = source_names.get(source_class, "broken")
            normalized = normalize_class_name(source_name)
            if normalized != "broken":
                raise RuntimeError(
                    f"分割数据出现非broken类别：class={source_class}, "
                    f"name={source_name}, image={image_path}"
                )
            target_class = 0

        elif branch == "det":
            if source_class not in source_names:
                raise RuntimeError(
                    f"检测标签class={source_class}不在data.yaml names中：{image_path}"
                )
            normalized = normalize_class_name(source_names[source_class])

            if normalized == "foreign":
                target_class = 1
            elif normalized == "bird":
                target_class = 2
            else:
                raise RuntimeError(
                    f"检测数据出现未知类别：{normalized}；image={image_path}"
                )
        else:
            raise ValueError(branch)

        if len(coords) == 4:
            xc, yc, w, h = coords
        else:
            xc, yc, w, h = polygon_to_box(coords)

        values = np.asarray([xc, yc, w, h], dtype=float)
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"标签出现NaN/Inf：{label_path}")
        if w <= 0 or h <= 0:
            continue

        xc = float(np.clip(xc, 0.0, 1.0))
        yc = float(np.clip(yc, 0.0, 1.0))
        w = float(np.clip(w, 1e-8, 1.0))
        h = float(np.clip(h, 1e-8, 1.0))

        outputs.append((target_class, xc, yc, w, h))

    return outputs


def deduplicate_boxes(
    boxes: Iterable[tuple[int, float, float, float, float]]
) -> list[tuple[int, float, float, float, float]]:
    seen = set()
    output = []

    for box in boxes:
        key = (
            int(box[0]),
            round(float(box[1]), 8),
            round(float(box[2]), 8),
            round(float(box[3]), 8),
            round(float(box[4]), 8),
        )
        if key not in seen:
            seen.add(key)
            output.append(box)

    return output


# ======================================================================================
# Build leakage-free unified detector dataset
# ======================================================================================

def fixed_test_hashes() -> set[str]:
    fixed = pd.read_csv(FIXED_MANIFEST)
    if len(fixed) != 201:
        raise RuntimeError("fixed_system_test_manifest.csv不是201张")

    hashes = set()
    missing = []

    for value in fixed["image_path"].astype(str):
        path = Path(value)
        if not path.is_file():
            missing.append(str(path))
            continue
        hashes.add(sha256(path))

    if missing:
        write_csv(
            OUT / "missing_fixed_test_images.csv",
            [{"image_path": p} for p in missing],
        )
        raise FileNotFoundError(
            f"固定测试集有{len(missing)}张图像不存在"
        )

    if len(hashes) != 201:
        raise RuntimeError(
            f"固定201张测试图像中存在内容重复：unique SHA256={len(hashes)}"
        )

    return hashes


def source_records(
    data_yaml_path: Path,
    branch: str,
    split: str,
) -> list[dict[str, Any]]:
    data = read_yaml(data_yaml_path)
    source_names = names_dict(data)
    images = split_images(data_yaml_path, split)

    rows = []

    for image in images:
        rows.append(
            {
                "branch": branch,
                "source_split": split,
                "image_path": str(image),
                "image_name": image.name,
                "sha256": sha256(image),
                "boxes": parse_label_lines(image, branch, source_names),
            }
        )

    return rows


def combine_records(
    seg_yaml: Path,
    det_yaml: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    raw_records = []

    for branch, yaml_path in [("seg", seg_yaml), ("det", det_yaml)]:
        for split in ["train", "val"]:
            raw_records.extend(source_records(yaml_path, branch, split))

    grouped: dict[str, dict[str, Any]] = {}

    for row in raw_records:
        key = row["sha256"]
        if key not in grouped:
            grouped[key] = {
                "sha256": key,
                "paths": [],
                "branches": set(),
                "source_splits": set(),
                "boxes": [],
            }

        item = grouped[key]
        item["paths"].append(row["image_path"])
        item["branches"].add(row["branch"])
        item["source_splits"].add(row["source_split"])
        item["boxes"].extend(row["boxes"])

    fixed_hashes = fixed_test_hashes()

    overlap_test = sorted(set(grouped) & fixed_hashes)
    if overlap_test:
        write_csv(
            OUT / "ERROR_source_vs_fixed_test_exact_overlap.csv",
            [
                {
                    "sha256": key,
                    "source_paths": " | ".join(grouped[key]["paths"]),
                }
                for key in overlap_test
            ],
        )
        raise RuntimeError(
            f"发现{len(overlap_test)}个训练/验证源图像与固定测试集SHA256完全重叠，"
            "已停止，见ERROR_source_vs_fixed_test_exact_overlap.csv"
        )

    train_records = []
    val_records = []
    cross_split_hashes = []

    for key, item in grouped.items():
        item["boxes"] = deduplicate_boxes(item["boxes"])
        item["branches"] = sorted(item["branches"])
        item["source_splits"] = sorted(item["source_splits"])
        item["source_image_path"] = sorted(item["paths"])[0]

        if "train" in item["source_splits"]:
            assigned = "train"
            if "val" in item["source_splits"]:
                cross_split_hashes.append(key)
        else:
            assigned = "val"

        output = {
            "sha256": item["sha256"],
            "source_image_path": item["source_image_path"],
            "all_source_paths": " | ".join(sorted(item["paths"])),
            "source_branches": " | ".join(item["branches"]),
            "source_splits": " | ".join(item["source_splits"]),
            "assigned_split": assigned,
            "n_boxes": len(item["boxes"]),
            "boxes": item["boxes"],
        }

        if assigned == "train":
            train_records.append(output)
        else:
            val_records.append(output)

    audit = {
        "raw_source_records": len(raw_records),
        "unique_content_images": len(grouped),
        "assigned_train_unique": len(train_records),
        "assigned_val_unique": len(val_records),
        "cross_source_train_val_overlap_unique": len(cross_split_hashes),
        "cross_split_policy": (
            "If the same SHA256 appeared in train of either source dataset and val "
            "of the other, it was assigned to train and removed from unified val."
        ),
        "fixed_test_exact_sha256_overlap": 0,
    }

    if cross_split_hashes:
        write_csv(
            OUT / "cross_source_train_val_overlap_resolved.csv",
            [
                {
                    "sha256": key,
                    "paths": " | ".join(grouped[key]["paths"]),
                    "branches": " | ".join(sorted(grouped[key]["branches"])),
                    "source_splits": " | ".join(sorted(grouped[key]["source_splits"])),
                    "assigned_split": "train",
                }
                for key in cross_split_hashes
            ],
        )

    return train_records, val_records, audit


def materialize_split(
    records: list[dict[str, Any]],
    split: str,
) -> list[dict[str, Any]]:
    rows = []

    image_dir = DATASET_ROOT / "images" / split
    label_dir = DATASET_ROOT / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for index, record in enumerate(
        sorted(records, key=lambda r: r["sha256"]),
        start=1,
    ):
        source = Path(record["source_image_path"])
        filename = f"{split}_{index:05d}_{record['sha256'][:12]}{source.suffix.lower()}"

        dest_image = image_dir / filename
        dest_label = label_dir / f"{Path(filename).stem}.txt"

        if dest_image.exists() or dest_image.is_symlink():
            dest_image.unlink()
        dest_image.symlink_to(source.resolve())

        lines = [
            f"{int(cls)} {xc:.8f} {yc:.8f} {w:.8f} {h:.8f}"
            for cls, xc, yc, w, h in record["boxes"]
        ]
        dest_label.write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8",
        )

        class_counts = defaultdict(int)
        for box in record["boxes"]:
            class_counts[int(box[0])] += 1

        rows.append(
            {
                "split": split,
                "destination_image": str(dest_image),
                "destination_label": str(dest_label),
                "source_image_path": str(source),
                "sha256": record["sha256"],
                "source_branches": record["source_branches"],
                "source_splits": record["source_splits"],
                "n_boxes": len(record["boxes"]),
                "broken_instances": class_counts[0],
                "foreign_instances": class_counts[1],
                "bird_instances": class_counts[2],
            }
        )

    return rows


def build_unified_dataset() -> tuple[Path, dict[str, Any], dict[str, Any]]:
    seg_yaml, det_yaml, det_args = load_branch_dataset_paths()

    data_yaml_path = DATASET_ROOT / "data.yaml"
    manifest_path = DATASET_ROOT / "unified_manifest.csv"

    if (
        data_yaml_path.is_file()
        and manifest_path.is_file()
        and not FORCE_REBUILD_DATASET
    ):
        print("复用已构建统一三类检测数据集：", DATASET_ROOT)
        audit_path = OUT / "unified_dataset_audit.json"
        audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else {}
        return data_yaml_path, audit, det_args

    if DATASET_ROOT.exists():
        shutil.rmtree(DATASET_ROOT)

    train_records, val_records, audit = combine_records(seg_yaml, det_yaml)

    train_rows = materialize_split(train_records, "train")
    val_rows = materialize_split(val_records, "val")
    manifest_rows = train_rows + val_rows

    write_csv(manifest_path, manifest_rows)

    data_yaml = {
        "path": str(DATASET_ROOT),
        "train": "images/train",
        "val": "images/val",
        "names": UNIFIED_NAMES,
        "nc": 3,
    }
    write_yaml(data_yaml_path, data_yaml)

    summary = {
        **audit,
        "seg_source_yaml": str(seg_yaml),
        "det_source_yaml": str(det_yaml),
        "train_images": len(train_rows),
        "val_images": len(val_rows),
        "train_backgrounds": sum(row["n_boxes"] == 0 for row in train_rows),
        "val_backgrounds": sum(row["n_boxes"] == 0 for row in val_rows),
        "train_broken_instances": sum(row["broken_instances"] for row in train_rows),
        "train_foreign_instances": sum(row["foreign_instances"] for row in train_rows),
        "train_bird_instances": sum(row["bird_instances"] for row in train_rows),
        "val_broken_instances": sum(row["broken_instances"] for row in val_rows),
        "val_foreign_instances": sum(row["foreign_instances"] for row in val_rows),
        "val_bird_instances": sum(row["bird_instances"] for row in val_rows),
        "broken_segmentation_labels_converted_to_detection_boxes": True,
        "detector_labels_remapped": {
            "broken": 0,
            "foreign": 1,
            "bird": 2,
        },
    }

    write_json(OUT / "unified_dataset_audit.json", summary)

    return data_yaml_path, summary, det_args


# ======================================================================================
# Training
# ======================================================================================

def filtered_training_args(det_args: dict[str, Any], seed: int) -> dict[str, Any]:
    # Match the existing baseline detector training as closely as possible while
    # avoiding fields that are task/model/output specific.
    keys = [
        "epochs",
        "patience",
        "batch",
        "imgsz",
        "save",
        "save_period",
        "cache",
        "workers",
        "optimizer",
        "verbose",
        "seed",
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
        "split",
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
        "cutmix",
        "copy_paste",
        "copy_paste_mode",
        "auto_augment",
        "erasing",
    ]

    result = {}
    for key in keys:
        if key in det_args and det_args[key] is not None:
            result[key] = det_args[key]

    # Explicit controlled values.
    result["device"] = DEVICE
    result["workers"] = WORKERS
    result["seed"] = seed
    result["deterministic"] = True
    result["resume"] = False
    result["exist_ok"] = True
    result["plots"] = True
    result["verbose"] = True

    # This is a detector, so mask-only parameters are harmless but unnecessary.
    for key in ["overlap_mask", "mask_ratio"]:
        result.pop(key, None)

    return result


def training_output(seed: int) -> Path:
    return OUT / "training" / f"seed_{seed}" / "unified_yolov8m_3class"


def train_seed(
    seed: int,
    data_yaml: Path,
    det_args: dict[str, Any],
) -> Path:
    output = training_output(seed)
    best = output / "weights" / "best.pt"

    if best.is_file() and REUSE_EXISTING_MODELS:
        print(f"复用seed={seed}统一模型：{best}")
        return best

    set_seed(seed)
    model = YOLO(MODEL_INIT)
    args = filtered_training_args(det_args, seed)
    args.update(
        {
            "data": str(data_yaml),
            "project": str(OUT / "training" / f"seed_{seed}"),
            "name": "unified_yolov8m_3class",
        }
    )

    print("\n" + "=" * 118)
    print(f"训练统一三类YOLOv8m | seed={seed}")
    print("=" * 118)
    print(f"初始化：{MODEL_INIT}")
    print(f"数据：{data_yaml}")
    print(
        f"epochs={args.get('epochs')} | imgsz={args.get('imgsz')} | "
        f"batch={args.get('batch')} | optimizer={args.get('optimizer')}"
    )

    model.train(**args)

    if not best.is_file():
        raise FileNotFoundError(best)

    del model
    clear_memory()

    return best.resolve()


# ======================================================================================
# Fixed-201 system evaluation using the same B/F/N thresholds and raw winner rule
# ======================================================================================

def gt_mapping() -> dict[str, str]:
    conf = pd.read_csv(CONFUSION_COUNTS)
    mapping: dict[str, str] = {}

    for _, row in conf[["gt", "gt_name"]].drop_duplicates().iterrows():
        key = str(row["gt"]).strip()
        value = normalize_class_name(row["gt_name"])
        if value not in {"broken", "foreign", "bird", "normal"}:
            raise RuntimeError(f"无法识别gt_name={row['gt_name']}")
        if key in mapping and mapping[key] != value:
            raise RuntimeError(f"gt={key}存在冲突映射")
        mapping[key] = value

    return mapping


def prepare_fixed_test() -> pd.DataFrame:
    fixed = pd.read_csv(FIXED_MANIFEST).copy()
    mapping = gt_mapping()

    fixed["gt_key"] = fixed["gt"].astype(str).str.strip()
    fixed["gt_name"] = fixed["gt_key"].map(mapping)

    if fixed["gt_name"].isna().any():
        raise RuntimeError("固定测试集存在无法映射的gt")

    if len(fixed) != 201:
        raise RuntimeError("固定测试集不是201张")

    return fixed


def unified_model_class_ids(model: YOLO) -> dict[str, int]:
    names = model.names
    if isinstance(names, list):
        names = {i: v for i, v in enumerate(names)}

    output = {}
    for class_id, class_name in names.items():
        normalized = normalize_class_name(class_name)
        if normalized in {"broken", "foreign", "bird"}:
            output[normalized] = int(class_id)

    if set(output) != {"broken", "foreign", "bird"}:
        raise RuntimeError(f"统一模型类别名异常：{model.names}")

    return output


def infer_fixed_test(
    seed: int,
    weight: Path,
    fixed: pd.DataFrame,
    imgsz: int,
    batch: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    model = YOLO(str(weight))
    ids = unified_model_class_ids(model)

    image_paths = fixed["image_path"].astype(str).tolist()

    # Warm-up on first image so wall-clock latency is less distorted.
    _ = model.predict(
        source=image_paths[:1],
        imgsz=imgsz,
        batch=1,
        conf=PREDICT_CONF,
        iou=PREDICT_IOU,
        device=DEVICE,
        half=True,
        save=False,
        verbose=False,
    )

    start = time.perf_counter()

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

    rows = []
    count = 0

    for index, result in enumerate(results):
        count += 1
        scores = {
            "broken": 0.0,
            "foreign": 0.0,
            "bird": 0.0,
        }

        boxes = result.boxes
        if boxes is not None and len(boxes):
            conf = boxes.conf.detach().float().cpu().numpy()
            cls = boxes.cls.detach().long().cpu().numpy()

            for class_name, class_id in ids.items():
                mask = cls == class_id
                if mask.any():
                    scores[class_name] = float(conf[mask].max())

        thresholds = {
            "broken": TAU_B,
            "foreign": TAU_F,
            "bird": TAU_N,
        }

        eligible = [
            class_name
            for class_name in ["broken", "foreign", "bird"]
            if scores[class_name] >= thresholds[class_name]
        ]

        if eligible:
            prediction = max(eligible, key=lambda name: scores[name])
            is_review = 0
        else:
            prediction = "review"
            is_review = 1

        gt_name = fixed.iloc[index]["gt_name"]

        rows.append(
            {
                "seed": seed,
                "image": fixed.iloc[index]["image"],
                "image_path": fixed.iloc[index]["image_path"],
                "type": fixed.iloc[index]["type"],
                "gt": fixed.iloc[index]["gt"],
                "gt_name": gt_name,
                "prediction_name": prediction,
                "broken_score": scores["broken"],
                "foreign_score": scores["foreign"],
                "bird_score": scores["bird"],
                "is_review": is_review,
                "is_accepted_error": int(
                    gt_name != "normal"
                    and prediction != "review"
                    and prediction != gt_name
                ),
                "is_normal_false_alarm": int(
                    gt_name == "normal" and prediction != "review"
                ),
            }
        )

    elapsed = time.perf_counter() - start

    if count != len(fixed):
        raise RuntimeError(
            f"统一模型固定集推理数量错误：{count}/{len(fixed)}"
        )

    params = int(sum(p.numel() for p in model.model.parameters()))

    benchmark = {
        "seed": seed,
        "weight": str(weight),
        "parameters": params,
        "fixed_test_images": len(fixed),
        "wall_time_seconds": elapsed,
        "wall_time_ms_per_image": elapsed / len(fixed) * 1000.0,
        "imgsz": imgsz,
        "batch": batch,
    }

    del model
    clear_memory()

    return pd.DataFrame(rows), benchmark


def system_metrics(predictions: pd.DataFrame) -> dict[str, Any]:
    truth = predictions["gt_name"].to_numpy(dtype=object)
    pred = predictions["prediction_name"].to_numpy(dtype=object)

    normal = truth == "normal"
    anomaly = ~normal

    anomaly_images = int(anomaly.sum())
    normal_images = int(normal.sum())

    accepted = anomaly & (pred != "review")
    correct = accepted & (pred == truth)

    anomaly_accepted = int(accepted.sum())
    anomaly_reviewed = anomaly_images - anomaly_accepted
    anomaly_correct = int(correct.sum())
    accepted_errors = anomaly_accepted - anomaly_correct

    anomaly_coverage = anomaly_accepted / anomaly_images
    review_rate = anomaly_reviewed / anomaly_images
    selective_accuracy = (
        anomaly_correct / anomaly_accepted if anomaly_accepted else math.nan
    )
    selective_risk = (
        accepted_errors / anomaly_accepted if anomaly_accepted else math.nan
    )

    recalls = {}
    for class_name in ["broken", "foreign", "bird"]:
        mask = truth == class_name
        denominator = int(mask.sum())
        numerator = int(np.sum(mask & (pred == class_name)))
        recalls[class_name] = numerator / denominator if denominator else math.nan

    normal_false_alarm_mask = normal & (pred != "review")
    normal_false_alarms = int(normal_false_alarm_mask.sum())
    normal_fpr = normal_false_alarms / normal_images

    false_broken = int(np.sum(normal_false_alarm_mask & (pred == "broken")))
    false_foreign = int(np.sum(normal_false_alarm_mask & (pred == "foreign")))
    false_bird = int(np.sum(normal_false_alarm_mask & (pred == "bird")))

    combined = (
        anomaly_correct + (normal_images - normal_false_alarms)
    ) / (anomaly_images + normal_images)

    return {
        "anomaly_images": anomaly_images,
        "normal_images": normal_images,
        "anomaly_accepted": anomaly_accepted,
        "anomaly_reviewed": anomaly_reviewed,
        "anomaly_correct": anomaly_correct,
        "accepted_errors": accepted_errors,
        "anomaly_coverage": anomaly_coverage,
        "review_rate": review_rate,
        "selective_accuracy": selective_accuracy,
        "selective_risk": selective_risk,
        "broken_recall": recalls["broken"],
        "foreign_recall": recalls["foreign"],
        "bird_recall": recalls["bird"],
        "macro_recall": float(np.mean(list(recalls.values()))),
        "normal_false_alarms": normal_false_alarms,
        "normal_fpr": normal_fpr,
        "false_broken": false_broken,
        "false_foreign": false_foreign,
        "false_bird": false_bird,
        "combined_automatic_accuracy": combined,
    }


def aggregate_mean_std(per_seed: pd.DataFrame) -> dict[str, Any]:
    metrics = [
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

    output: dict[str, Any] = {
        "method": "Unified-YOLOv8m-3class",
        "n_seeds": len(per_seed),
    }

    for metric in metrics:
        values = pd.to_numeric(per_seed[metric], errors="coerce")
        output[f"{metric}_mean"] = float(values.mean())
        output[f"{metric}_std"] = float(values.std(ddof=1))

    return output


def build_comparison_table(unified_summary: dict[str, Any]) -> pd.DataFrame:
    ref = pd.read_csv(REFERENCE_METRICS).copy()
    ref["variant_id"] = ref["variant_id"].astype(str).str.upper()
    ref = ref[
        ref["variant_id"].isin(["A3", "A4", "A7"])
        & ref["seed"].astype(int).isin(SEEDS)
    ].copy()

    rows = []

    for variant in ["A3", "A4", "A7"]:
        group = ref[ref["variant_id"] == variant]

        rows.append(
            {
                "method": variant,
                "architecture": (
                    "YOLOv8s-seg(broken) + YOLOv8m-det(foreign/bird)"
                ),
                "anomaly_coverage_mean": group["anomaly_coverage"].mean(),
                "selective_accuracy_mean": group["selective_accuracy"].mean(),
                "accepted_errors_mean": group["accepted_errors"].mean(),
                "broken_recall_mean": group["broken_recall"].mean(),
                "foreign_recall_mean": group["foreign_recall"].mean(),
                "bird_recall_mean": group["bird_recall"].mean(),
                "normal_fpr_mean": group["normal_fpr"].mean(),
                "combined_automatic_accuracy_mean": group[
                    "combined_automatic_accuracy"
                ].mean(),
            }
        )

    rows.append(
        {
            "method": "Unified-YOLOv8m-3class",
            "architecture": "single YOLOv8m detector, 3 classes",
            "anomaly_coverage_mean": unified_summary["anomaly_coverage_mean"],
            "selective_accuracy_mean": unified_summary["selective_accuracy_mean"],
            "accepted_errors_mean": unified_summary["accepted_errors_mean"],
            "broken_recall_mean": unified_summary["broken_recall_mean"],
            "foreign_recall_mean": unified_summary["foreign_recall_mean"],
            "bird_recall_mean": unified_summary["bird_recall_mean"],
            "normal_fpr_mean": unified_summary["normal_fpr_mean"],
            "combined_automatic_accuracy_mean": unified_summary[
                "combined_automatic_accuracy_mean"
            ],
        }
    )

    return pd.DataFrame(rows)


# ======================================================================================
# Main
# ======================================================================================

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 118)
    print("Stage 11B-1 统一三类单模型基线：YOLOv8m detector")
    print("=" * 118)
    print(f"脚本版本：{VERSION}")
    print(f"输出目录：{OUT}")
    print(f"初始化模型：{MODEL_INIT}")
    print(f"种子：{SEEDS}")
    print(
        "目标：用单个YOLOv8m同时检测 broken / foreign / bird，"
        "与异构双专家A3/A4/A7做同一固定201张系统测试集比较。"
    )
    print(
        "公平性：训练数据只取Stage9B-2A pre-HN baseline的seg/det训练源；"
        "broken segmentation polygon转换为检测框；不使用固定201张测试图做训练或调参。"
    )

    data_yaml, dataset_audit, det_args = build_unified_dataset()

    print("\n" + "=" * 118)
    print("统一三类数据集审计")
    print("=" * 118)
    for key, value in dataset_audit.items():
        print(f"{key}={value}")

    weights = {}
    for seed in SEEDS:
        weights[seed] = train_seed(seed, data_yaml, det_args)

    fixed = prepare_fixed_test()

    per_seed_rows = []
    all_predictions = []
    benchmark_rows = []

    # Use the exact detector training image size/batch for evaluation where possible.
    eval_imgsz = int(det_args.get("imgsz", 960))
    eval_batch = int(det_args.get("batch", 8))
    if eval_batch < 1:
        eval_batch = 8

    for seed in SEEDS:
        print("\n" + "=" * 118)
        print(f"固定201张系统测试 | Unified YOLOv8m | seed={seed}")
        print("=" * 118)

        pred, bench = infer_fixed_test(
            seed,
            weights[seed],
            fixed,
            imgsz=eval_imgsz,
            batch=eval_batch,
        )

        metrics = system_metrics(pred)
        metrics["seed"] = seed
        metrics["method"] = "Unified-YOLOv8m-3class"
        metrics["weight"] = str(weights[seed])

        per_seed_rows.append(metrics)
        all_predictions.append(pred)
        benchmark_rows.append(bench)

        print(
            f"Coverage={metrics['anomaly_coverage']:.6f} | "
            f"SelAcc={metrics['selective_accuracy']:.6f} | "
            f"AcceptedErrors={metrics['accepted_errors']} | "
            f"Rb={metrics['broken_recall']:.6f} | "
            f"Rf={metrics['foreign_recall']:.6f} | "
            f"Rn={metrics['bird_recall']:.6f} | "
            f"NormalFPR={metrics['normal_fpr']:.6f} | "
            f"Combined={metrics['combined_automatic_accuracy']:.6f}"
        )

    per_seed = pd.DataFrame(per_seed_rows).sort_values("seed")
    predictions = pd.concat(all_predictions, ignore_index=True)
    benchmarks = pd.DataFrame(benchmark_rows).sort_values("seed")

    unified_summary = aggregate_mean_std(per_seed)
    comparison = build_comparison_table(unified_summary)

    per_seed.to_csv(
        OUT / "unified_per_seed_system_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    predictions.to_csv(
        OUT / "unified_fixed201_per_image_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    benchmarks.to_csv(
        OUT / "unified_inference_benchmark.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame([unified_summary]).to_csv(
        OUT / "unified_three_seed_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    comparison.to_csv(
        OUT / "paper_ready_unified_vs_heterogeneous.csv",
        index=False,
        encoding="utf-8-sig",
    )

    report = {
        "version": VERSION,
        "experiment": "Unified three-class YOLOv8m detector baseline",
        "seeds": SEEDS,
        "model_init": MODEL_INIT,
        "thresholds": {
            "broken": TAU_B,
            "foreign": TAU_F,
            "bird": TAU_N,
        },
        "winner_rule": "raw maximum among classes passing class-specific thresholds",
        "dataset_audit": dataset_audit,
        "unified_summary": unified_summary,
        "comparison_table": comparison.to_dict(orient="records"),
        "inference_benchmark": benchmarks.to_dict(orient="records"),
        "interpretation_limits": [
            (
                "This baseline tests whether one unified detector can replace the "
                "heterogeneous segmentation+detection expert decomposition."
            ),
            (
                "Broken-strand segmentation labels are converted to bounding boxes, "
                "so the unified baseline gives up mask-level localization by design."
            ),
            (
                "The fixed 201-image system test is used only once for final comparison; "
                "its results must not be used to alter training hyperparameters or thresholds."
            ),
        ],
    }
    write_json(OUT / "stage11b1_report.json", report)

    print("\n" + "=" * 118)
    print("Stage 11B-1 三种子汇总")
    print("=" * 118)
    print(
        f"Unified-YOLOv8m-3class | "
        f"Coverage={unified_summary['anomaly_coverage_mean']:.6f}±"
        f"{unified_summary['anomaly_coverage_std']:.6f} | "
        f"SelAcc={unified_summary['selective_accuracy_mean']:.6f}±"
        f"{unified_summary['selective_accuracy_std']:.6f} | "
        f"AcceptedErrors={unified_summary['accepted_errors_mean']:.3f}±"
        f"{unified_summary['accepted_errors_std']:.3f} | "
        f"Rb={unified_summary['broken_recall_mean']:.6f}±"
        f"{unified_summary['broken_recall_std']:.6f} | "
        f"Rf={unified_summary['foreign_recall_mean']:.6f}±"
        f"{unified_summary['foreign_recall_std']:.6f} | "
        f"Rn={unified_summary['bird_recall_mean']:.6f}±"
        f"{unified_summary['bird_recall_std']:.6f} | "
        f"NormalFPR={unified_summary['normal_fpr_mean']:.6f}±"
        f"{unified_summary['normal_fpr_std']:.6f} | "
        f"Combined={unified_summary['combined_automatic_accuracy_mean']:.6f}±"
        f"{unified_summary['combined_automatic_accuracy_std']:.6f}"
    )

    print("\n" + "=" * 118)
    print("Stage 11B-1 与异构双专家对照")
    print("=" * 118)
    print(comparison.to_string(index=False))

    print("\n结果目录：", OUT)
    for filename in [
        "source_training_dataset_audit.csv",
        "unified_dataset_audit.json",
        "dataset_unified_3class/unified_manifest.csv",
        "unified_per_seed_system_metrics.csv",
        "unified_three_seed_summary.csv",
        "unified_fixed201_per_image_predictions.csv",
        "unified_inference_benchmark.csv",
        "paper_ready_unified_vs_heterogeneous.csv",
        "stage11b1_report.json",
    ]:
        print(OUT / filename)


if __name__ == "__main__":
    main()
