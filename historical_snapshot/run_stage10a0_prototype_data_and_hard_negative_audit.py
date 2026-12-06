from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import yaml
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO


ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

BASELINE_YAML = Path(
    os.getenv(
        "BASELINE_YAML",
        str(
            ROOT
            / "stage9b2_leakage_free_baseline_datasets"
            / "segment"
            / "data.yaml"
        ),
    )
)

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

STAGE4 = RUNS / "stage4_parallel_branch_conflict_fusion_20260719_133424"
STAGE7C = RUNS / "stage7c_3seed_leakage_free_v3"

OUT = RUNS / "stage10a0_prototype_data_and_hard_negative_audit"

DEVICE = os.getenv("DEVICE", "0")
BATCH = int(os.getenv("BATCH", "16"))
WORKERS = int(os.getenv("WORKERS", "8"))
RUN_INFERENCE = os.getenv("RUN_INFERENCE", "1") == "1"
FORCE_REINFER = os.getenv("FORCE_REINFER", "0") == "1"

PREDICT_CONF = float(os.getenv("PREDICT_CONF", "0.001"))
PREDICT_IOU = float(os.getenv("PREDICT_IOU", "0.70"))
MAX_DET = int(os.getenv("MAX_DET", "100"))

HARD_THRESHOLD = float(os.getenv("HARD_THRESHOLD", "0.30"))
SEMI_HARD_THRESHOLD = float(os.getenv("SEMI_HARD_THRESHOLD", "0.10"))
LOW_THRESHOLD = float(os.getenv("LOW_THRESHOLD", "0.01"))

VERSION = "stage10a0_v1_20260802"

IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


def read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)

    value = yaml.safe_load(
        path.read_text(encoding="utf-8")
    )

    if not isinstance(value, dict):
        raise ValueError(f"YAML不是字典：{path}")

    return value


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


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

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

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


def dataset_root(
    yaml_path: Path,
    data: dict[str, Any],
) -> Path:
    value = data.get("path")

    if value is None:
        return yaml_path.parent.resolve()

    path = Path(str(value)).expanduser()

    if not path.is_absolute():
        path = yaml_path.parent / path

    return path.resolve()


def resolve_existing(
    value: str | Path,
    anchors: Iterable[Path],
) -> Path:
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

    raise FileNotFoundError(
        f"无法解析路径：{value}\n"
        + "\n".join(str(candidate) for candidate in candidates)
    )


def list_images_from_entry(
    entry: Any,
    yaml_path: Path,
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
                    yaml_path,
                    data,
                )
            )

        return sorted(set(output))

    root = dataset_root(
        yaml_path,
        data,
    )

    path = resolve_existing(
        str(entry),
        [
            root,
            yaml_path.parent,
        ],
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

            output.append(
                resolve_existing(
                    line,
                    [
                        path.parent,
                        root,
                        yaml_path.parent,
                    ],
                )
            )

        return sorted(set(output))

    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
        return [path.resolve()]

    raise ValueError(f"不支持的数据集路径：{path}")


def load_dataset(
    yaml_path: Path,
) -> dict[str, Any]:
    data = read_yaml(yaml_path)

    splits = {
        split: list_images_from_entry(
            data.get(split),
            yaml_path,
            data,
        )
        for split in ["train", "val", "test"]
    }

    return {
        "yaml": yaml_path.resolve(),
        "data": data,
        "root": dataset_root(
            yaml_path,
            data,
        ),
        "splits": splits,
    }


def label_path(image_path: Path) -> Path | None:
    parts = list(image_path.parts)
    candidates: list[Path] = []

    for index, value in enumerate(parts):
        if value.lower() != "images":
            continue

        label_parts = parts.copy()
        label_parts[index] = "labels"
        candidates.append(
            Path(*label_parts).with_suffix(".txt")
        )

    candidates.extend(
        [
            image_path.parent.parent
            / "labels"
            / image_path.parent.name
            / f"{image_path.stem}.txt",
            image_path.parent
            / f"{image_path.stem}.txt",
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    return None


def label_summary(
    image_path: Path,
) -> dict[str, Any]:
    path = label_path(image_path)

    if path is None:
        return {
            "label_path": "",
            "label_status": "missing",
            "instance_count": 0,
            "is_positive": 0,
        }

    lines = [
        line.strip()
        for line in path.read_text(
            encoding="utf-8",
            errors="ignore",
        ).splitlines()
        if line.strip()
    ]

    valid_lines = []

    for line in lines:
        tokens = line.split()

        if len(tokens) >= 5:
            valid_lines.append(line)

    return {
        "label_path": str(path),
        "label_status": (
            "positive"
            if valid_lines
            else "empty_negative"
        ),
        "instance_count": len(valid_lines),
        "is_positive": int(bool(valid_lines)),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            block = file.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def canonical_key(filename: str) -> str:
    stem = Path(filename).stem.lower()

    stem = re.sub(
        r"(?:_(?:jpg|jpeg|png|bmp|webp))?\.rf\.[0-9a-f]+$",
        "",
        stem,
    )
    stem = re.sub(
        r"_(?:jpg|jpeg|png|bmp|webp)$",
        "",
        stem,
    )

    return stem


def scene_key(filename: str) -> str:
    stem = Path(filename).stem

    for pattern in [
        r"^hardneg_patch_\d+_(.+?)_x\d+_y\d+$",
        r"^(.+?)_x\d+_y\d+$",
    ]:
        match = re.match(
            pattern,
            stem,
        )

        if match:
            return match.group(1).lower()

    match = re.search(
        r"(\d{10,}-ganta)",
        stem,
        flags=re.IGNORECASE,
    )

    if match:
        return match.group(1).lower()

    return canonical_key(filename)


def find_hn_args() -> Path:
    candidates = [
        STAGE7C
        / "seed_44"
        / "seg_training"
        / "seg_seed44"
        / "args.yaml",
        STAGE7C
        / "seed_42"
        / "seg_training"
        / "seg_seed42"
        / "args.yaml",
        STAGE7C
        / "seed_43"
        / "seg_training"
        / "seg_seed43"
        / "args.yaml",
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    discovered = sorted(
        STAGE7C.glob(
            "seed_*/seg_training/*/args.yaml"
        )
    )

    if discovered:
        return discovered[0].resolve()

    raise FileNotFoundError(
        f"没有找到Stage 7C分割训练args.yaml：{STAGE7C}"
    )


def resolve_hn_yaml(
    args_path: Path,
) -> Path:
    args = read_yaml(args_path)
    value = args.get("data")

    if not value:
        raise ValueError(
            f"args.yaml缺少data字段：{args_path}"
        )

    raw = Path(str(value)).expanduser()

    if raw.is_absolute() and raw.is_file():
        return raw.resolve()

    candidates = [
        args_path.parent / raw,
        ROOT / raw,
        Path.cwd() / raw,
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        f"无法解析HN数据YAML：{value}\n"
        + "\n".join(str(path) for path in candidates)
    )


def dataset_manifest_rows(
    task_name: str,
    dataset: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for split, images in dataset["splits"].items():
        for image_path in images:
            summary = label_summary(
                image_path
            )

            rows.append(
                {
                    "dataset": task_name,
                    "split": split,
                    "image": image_path.name,
                    "image_path": str(
                        image_path
                    ),
                    "canonical_key": canonical_key(
                        image_path.name
                    ),
                    "scene_key": scene_key(
                        image_path.name
                    ),
                    **summary,
                }
            )

    return rows


def identify_added_hn_rows(
    baseline_rows: list[dict[str, Any]],
    hn_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    baseline_train = [
        row
        for row in baseline_rows
        if row["split"] == "train"
    ]
    hn_train = [
        row
        for row in hn_rows
        if row["split"] == "train"
    ]

    baseline_paths = {
        str(Path(row["image_path"]).resolve())
        for row in baseline_train
    }
    baseline_names = {
        row["image"].lower()
        for row in baseline_train
    }
    baseline_canonical = {
        row["canonical_key"]
        for row in baseline_train
    }

    potential_added = [
        row
        for row in hn_train
        if str(
            Path(row["image_path"]).resolve()
        ) not in baseline_paths
        and row["image"].lower() not in baseline_names
        and row["canonical_key"] not in baseline_canonical
    ]

    baseline_hashes: set[str] = set()

    for row in baseline_train:
        baseline_hashes.add(
            sha256(
                Path(row["image_path"])
            )
        )

    output: list[dict[str, Any]] = []

    for row in potential_added:
        file_hash = sha256(
            Path(row["image_path"])
        )

        if file_hash in baseline_hashes:
            continue

        output.append(
            {
                **row,
                "sha256": file_hash,
                "addition_status": "hn_train_only",
            }
        )

    return output


def load_normal_dev_pool() -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    Path,
]:
    split_path = STAGE7C / "normal_scene_split.json"
    split = read_json(split_path)

    test_scenes = {
        str(value).lower()
        for value in split["test_scene_keys"]
    }

    stage6b_dirs = sorted(
        (
            path
            for path in STAGE4.glob(
                "stage6b_true_normal_eval_*"
            )
            if path.is_dir()
            and (
                path
                / "validation_normal_predictions.json"
            ).is_file()
            and (
                path
                / "test_normal_predictions.json"
            ).is_file()
        ),
        key=lambda path: path.stat().st_mtime,
    )

    if not stage6b_dirs:
        raise FileNotFoundError(
            "没有找到Stage 6B正常样本目录"
        )

    stage6b = stage6b_dirs[-1]
    all_rows: dict[str, dict[str, Any]] = {}

    for filename in [
        "validation_normal_predictions.json",
        "test_normal_predictions.json",
    ]:
        for record in read_json(
            stage6b / filename
        ):
            path = str(
                Path(record["image_path"]).resolve()
            )

            all_rows[path] = {
                "image": record["image"],
                "image_path": path,
                "scene_key": scene_key(
                    record["image"]
                ),
            }

    dev = [
        row
        for row in all_rows.values()
        if row["scene_key"] not in test_scenes
    ]
    test = [
        row
        for row in all_rows.values()
        if row["scene_key"] in test_scenes
    ]

    dev = sorted(
        dev,
        key=lambda row: row["image_path"],
    )
    test = sorted(
        test,
        key=lambda row: row["image_path"],
    )

    if len(dev) != 116 or len(test) != 115:
        raise RuntimeError(
            f"正常场景划分错误：dev={len(dev)}, test={len(test)}"
        )

    return dev, test, stage6b


def overlap_summary(
    pool_rows: list[dict[str, Any]],
    dataset_rows: list[dict[str, Any]],
    split: str,
) -> dict[str, int]:
    selected = [
        row
        for row in dataset_rows
        if row["split"] == split
    ]

    dataset_paths = {
        str(Path(row["image_path"]).resolve())
        for row in selected
    }
    dataset_names = {
        row["image"].lower()
        for row in selected
    }
    dataset_scenes = {
        row["scene_key"]
        for row in selected
    }

    return {
        "exact_path": sum(
            row["image_path"] in dataset_paths
            for row in pool_rows
        ),
        "same_basename": sum(
            row["image"].lower()
            in dataset_names
            for row in pool_rows
        ),
        "same_scene": sum(
            row["scene_key"]
            in dataset_scenes
            for row in pool_rows
        ),
    }


def difficulty_band(
    score: float,
) -> str:
    if score >= HARD_THRESHOLD:
        return "hard_false_alarm"
    if score >= SEMI_HARD_THRESHOLD:
        return "semi_hard"
    if score >= LOW_THRESHOLD:
        return "low_confusion"
    return "easy_or_no_proposal"


def inference_cache_valid(
    cache_path: Path,
    meta_path: Path,
    image_paths: list[str],
) -> bool:
    if FORCE_REINFER:
        return False

    if not cache_path.is_file() or not meta_path.is_file():
        return False

    try:
        cache = read_json(cache_path)
        meta = read_json(meta_path)
    except Exception:
        return False

    weight_stat = BASELINE_WEIGHT.stat()

    expected = {
        "weight": str(
            BASELINE_WEIGHT.resolve()
        ),
        "weight_size": weight_stat.st_size,
        "weight_mtime_ns": weight_stat.st_mtime_ns,
        "image_paths": image_paths,
        "imgsz": 640,
        "conf": PREDICT_CONF,
        "iou": PREDICT_IOU,
        "max_det": MAX_DET,
    }

    return (
        meta == expected
        and all(path in cache for path in image_paths)
    )


def infer_dev_normal_candidates(
    dev_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    cache_path = (
        OUT
        / "baseline_seed44_dev_normal_predictions.json"
    )
    meta_path = (
        OUT
        / "baseline_seed44_dev_normal_predictions_meta.json"
    )

    image_paths = [
        row["image_path"]
        for row in dev_rows
    ]

    weight_stat = BASELINE_WEIGHT.stat()
    meta = {
        "weight": str(
            BASELINE_WEIGHT.resolve()
        ),
        "weight_size": weight_stat.st_size,
        "weight_mtime_ns": weight_stat.st_mtime_ns,
        "image_paths": image_paths,
        "imgsz": 640,
        "conf": PREDICT_CONF,
        "iou": PREDICT_IOU,
        "max_det": MAX_DET,
    }

    if inference_cache_valid(
        cache_path,
        meta_path,
        image_paths,
    ):
        cache = read_json(cache_path)
    else:
        model = YOLO(
            str(BASELINE_WEIGHT)
        )

        if str(model.task) != "segment":
            raise ValueError(
                f"基线模型不是segment任务：{BASELINE_WEIGHT}"
            )

        results = model.predict(
            source=image_paths,
            imgsz=640,
            batch=BATCH,
            conf=PREDICT_CONF,
            iou=PREDICT_IOU,
            max_det=MAX_DET,
            device=DEVICE,
            half=True,
            save=False,
            verbose=False,
            stream=True,
        )

        cache: dict[str, Any] = {}

        for index, result in enumerate(results):
            if index >= len(image_paths):
                raise RuntimeError(
                    "推理结果多于输入图像"
                )

            path = image_paths[index]
            boxes = result.boxes
            detections: list[dict[str, Any]] = []

            if boxes is not None and len(boxes) > 0:
                confidences = (
                    boxes.conf.detach()
                    .float()
                    .cpu()
                    .numpy()
                )
                xyxy = (
                    boxes.xyxy.detach()
                    .float()
                    .cpu()
                    .numpy()
                )

                for confidence, box in zip(
                    confidences,
                    xyxy,
                ):
                    detections.append(
                        {
                            "confidence": float(
                                confidence
                            ),
                            "x1": float(box[0]),
                            "y1": float(box[1]),
                            "x2": float(box[2]),
                            "y2": float(box[3]),
                        }
                    )

            detections.sort(
                key=lambda item: item["confidence"],
                reverse=True,
            )

            cache[path] = detections

        if len(cache) != len(image_paths):
            raise RuntimeError(
                f"推理数量错误：{len(cache)}/{len(image_paths)}"
            )

        write_json(
            cache_path,
            cache,
        )
        write_json(
            meta_path,
            meta,
        )

    output: list[dict[str, Any]] = []

    by_path = {
        row["image_path"]: row
        for row in dev_rows
    }

    for path in image_paths:
        detections = cache[path]
        max_conf = (
            float(
                detections[0]["confidence"]
            )
            if detections
            else 0.0
        )
        top = (
            detections[0]
            if detections
            else {}
        )

        output.append(
            {
                **by_path[path],
                "max_confidence": max_conf,
                "difficulty_band": difficulty_band(
                    max_conf
                ),
                "detection_count_total": len(
                    detections
                ),
                "count_ge_030": sum(
                    item["confidence"]
                    >= HARD_THRESHOLD
                    for item in detections
                ),
                "count_ge_010": sum(
                    item["confidence"]
                    >= SEMI_HARD_THRESHOLD
                    for item in detections
                ),
                "count_ge_001": sum(
                    item["confidence"]
                    >= LOW_THRESHOLD
                    for item in detections
                ),
                "top_x1": top.get("x1", ""),
                "top_y1": top.get("y1", ""),
                "top_x2": top.get("x2", ""),
                "top_y2": top.get("y2", ""),
            }
        )

    return sorted(
        output,
        key=lambda row: float(
            row["max_confidence"]
        ),
        reverse=True,
    )


def open_rgb(path: Path) -> Image.Image:
    return Image.open(
        path
    ).convert("RGB")


def fit_thumbnail(
    image: Image.Image,
    width: int,
    height: int,
) -> Image.Image:
    image = image.copy()
    image.thumbnail(
        (width, height),
        Image.Resampling.LANCZOS,
    )

    canvas = Image.new(
        "RGB",
        (width, height),
        "white",
    )
    canvas.paste(
        image,
        (
            (width - image.width) // 2,
            (height - image.height) // 2,
        ),
    )

    return canvas


def create_prediction_montage(
    rows: list[dict[str, Any]],
    output_path: Path,
    limit: int = 24,
) -> None:
    selected = rows[:limit]

    if not selected:
        return

    columns = 4
    thumb_w = 360
    thumb_h = 270
    caption_h = 58
    line_h = 18
    total_rows = math.ceil(
        len(selected) / columns
    )

    canvas = Image.new(
        "RGB",
        (
            columns * thumb_w,
            total_rows
            * (thumb_h + caption_h),
        ),
        "white",
    )

    draw = ImageDraw.Draw(
        canvas
    )
    font = ImageFont.load_default()

    for index, row in enumerate(selected):
        column = index % columns
        row_index = index // columns
        x = column * thumb_w
        y = row_index * (
            thumb_h + caption_h
        )

        image = open_rgb(
            Path(row["image_path"])
        )
        original_w, original_h = image.size

        if row.get("top_x1", "") != "":
            draw_image = ImageDraw.Draw(
                image
            )
            draw_image.rectangle(
                [
                    float(row["top_x1"]),
                    float(row["top_y1"]),
                    float(row["top_x2"]),
                    float(row["top_y2"]),
                ],
                outline="red",
                width=max(
                    2,
                    int(
                        min(
                            original_w,
                            original_h,
                        )
                        / 300
                    ),
                ),
            )

        thumb = fit_thumbnail(
            image,
            thumb_w,
            thumb_h,
        )
        canvas.paste(
            thumb,
            (x, y),
        )

        caption = [
            (
                f"{row['difficulty_band']} "
                f"conf={float(row['max_confidence']):.3f}"
            ),
            row["image"][:48],
        ]

        for line_index, line in enumerate(
            caption
        ):
            draw.text(
                (
                    x + 4,
                    y
                    + thumb_h
                    + 4
                    + line_index * line_h,
                ),
                line,
                fill="black",
                font=font,
            )

        draw.rectangle(
            [
                x,
                y,
                x + thumb_w - 1,
                y + thumb_h + caption_h - 1,
            ],
            outline="black",
            width=1,
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    canvas.save(
        output_path,
        quality=92,
    )


def create_image_montage(
    rows: list[dict[str, Any]],
    output_path: Path,
    limit: int = 24,
) -> None:
    selected = rows[:limit]

    if not selected:
        return

    simple_rows = []

    for row in selected:
        simple_rows.append(
            {
                **row,
                "difficulty_band": row.get(
                    "label_status",
                    "hn_added",
                ),
                "max_confidence": 0.0,
                "top_x1": "",
            }
        )

    create_prediction_montage(
        simple_rows,
        output_path,
        limit=limit,
    )


def summarize_manifest(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []

    groups: dict[
        tuple[str, str],
        list[dict[str, Any]],
    ] = defaultdict(list)

    for row in rows:
        groups[
            (
                row["dataset"],
                row["split"],
            )
        ].append(row)

    for (dataset, split), items in sorted(
        groups.items()
    ):
        output.append(
            {
                "dataset": dataset,
                "split": split,
                "images": len(items),
                "positive_images": sum(
                    int(row["is_positive"])
                    for row in items
                ),
                "negative_images": sum(
                    row["label_status"]
                    == "empty_negative"
                    for row in items
                ),
                "missing_labels": sum(
                    row["label_status"]
                    == "missing"
                    for row in items
                ),
                "instances": sum(
                    int(row["instance_count"])
                    for row in items
                ),
                "unique_scenes": len(
                    {
                        row["scene_key"]
                        for row in items
                    }
                ),
            }
        )

    return output


def main() -> None:
    print("=" * 118)
    print("Stage 10A-0 原型学习数据与硬负样本审计")
    print("=" * 118)
    print(f"脚本版本：{VERSION}")
    print(f"基线数据YAML：{BASELINE_YAML}")
    print(f"基线分割权重：{BASELINE_WEIGHT}")
    print(f"输出目录：{OUT}")
    print(f"执行开发正常池推理：{RUN_INFERENCE}")

    if not BASELINE_YAML.is_file():
        raise FileNotFoundError(
            BASELINE_YAML
        )

    if not BASELINE_WEIGHT.is_file():
        raise FileNotFoundError(
            BASELINE_WEIGHT
        )

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    hn_args = find_hn_args()
    hn_yaml = resolve_hn_yaml(
        hn_args
    )

    print(f"HN训练args：{hn_args}")
    print(f"HN数据YAML：{hn_yaml}")

    baseline_dataset = load_dataset(
        BASELINE_YAML
    )
    hn_dataset = load_dataset(
        hn_yaml
    )

    baseline_rows = dataset_manifest_rows(
        "matched_baseline_segment",
        baseline_dataset,
    )
    hn_rows = dataset_manifest_rows(
        "hn_segment",
        hn_dataset,
    )
    all_dataset_rows = (
        baseline_rows + hn_rows
    )

    summary_rows = summarize_manifest(
        all_dataset_rows
    )
    added_hn_rows = identify_added_hn_rows(
        baseline_rows,
        hn_rows,
    )

    dev_normals, test_normals, stage6b = (
        load_normal_dev_pool()
    )

    baseline_dev_overlap = {
        split: overlap_summary(
            dev_normals,
            baseline_rows,
            split,
        )
        for split in ["train", "val", "test"]
    }
    hn_dev_overlap = {
        split: overlap_summary(
            dev_normals,
            hn_rows,
            split,
        )
        for split in ["train", "val", "test"]
    }
    baseline_test_overlap = {
        split: overlap_summary(
            test_normals,
            baseline_rows,
            split,
        )
        for split in ["train", "val", "test"]
    }
    hn_test_overlap = {
        split: overlap_summary(
            test_normals,
            hn_rows,
            split,
        )
        for split in ["train", "val", "test"]
    }

    dev_prediction_rows: list[
        dict[str, Any]
    ] = []

    if RUN_INFERENCE:
        dev_prediction_rows = (
            infer_dev_normal_candidates(
                dev_normals
            )
        )

    write_csv(
        OUT
        / "baseline_and_hn_dataset_manifest.csv",
        all_dataset_rows,
    )
    write_csv(
        OUT
        / "dataset_composition_summary.csv",
        summary_rows,
    )
    write_csv(
        OUT
        / "identified_hn_added_training_images.csv",
        added_hn_rows,
    )
    write_csv(
        OUT
        / "development_normal_pool_manifest.csv",
        dev_normals,
    )
    write_csv(
        OUT
        / "fixed_test_normal_pool_manifest_for_audit_only.csv",
        test_normals,
    )

    if dev_prediction_rows:
        write_csv(
            OUT
            / "baseline_seed44_dev_normal_candidate_scores.csv",
            dev_prediction_rows,
        )

        create_prediction_montage(
            dev_prediction_rows,
            OUT
            / "previews"
            / "dev_normal_top_false_alarm_candidates.jpg",
        )

        for band in [
            "hard_false_alarm",
            "semi_hard",
            "low_confusion",
            "easy_or_no_proposal",
        ]:
            create_prediction_montage(
                [
                    row
                    for row in dev_prediction_rows
                    if row["difficulty_band"]
                    == band
                ],
                OUT
                / "previews"
                / f"dev_normal_{band}.jpg",
            )

    create_image_montage(
        added_hn_rows,
        OUT
        / "previews"
        / "identified_hn_added_training_images.jpg",
    )

    added_status = Counter(
        row["label_status"]
        for row in added_hn_rows
    )
    added_scenes = {
        row["scene_key"]
        for row in added_hn_rows
    }

    difficulty_counts = Counter(
        row["difficulty_band"]
        for row in dev_prediction_rows
    )

    report = {
        "experiment": (
            "Stage 10A-0 prototype-learning "
            "data and hard-negative audit"
        ),
        "script_version": VERSION,
        "baseline_yaml": str(
            BASELINE_YAML.resolve()
        ),
        "baseline_weight": str(
            BASELINE_WEIGHT.resolve()
        ),
        "hn_args": str(hn_args),
        "hn_yaml": str(hn_yaml),
        "stage6b_normal_source": str(
            stage6b
        ),
        "dataset_composition": summary_rows,
        "identified_hn_added_train_images": {
            "total": len(added_hn_rows),
            "label_status_counts": dict(
                added_status
            ),
            "unique_scenes": len(
                added_scenes
            ),
        },
        "normal_pool": {
            "development_images": len(
                dev_normals
            ),
            "fixed_test_images": len(
                test_normals
            ),
            "development_unique_scenes": len(
                {
                    row["scene_key"]
                    for row in dev_normals
                }
            ),
            "fixed_test_unique_scenes": len(
                {
                    row["scene_key"]
                    for row in test_normals
                }
            ),
        },
        "development_normal_difficulty_counts": dict(
            difficulty_counts
        ),
        "thresholds": {
            "hard": HARD_THRESHOLD,
            "semi_hard": SEMI_HARD_THRESHOLD,
            "low": LOW_THRESHOLD,
        },
        "overlap_audit": {
            "development_normals_vs_baseline": baseline_dev_overlap,
            "development_normals_vs_hn": hn_dev_overlap,
            "fixed_test_normals_vs_baseline": baseline_test_overlap,
            "fixed_test_normals_vs_hn": hn_test_overlap,
        },
        "stage10a1_readiness_checks": {
            "has_positive_baseline_train_images": any(
                row["dataset"]
                == "matched_baseline_segment"
                and row["split"] == "train"
                and int(row["is_positive"]) == 1
                for row in baseline_rows
            ),
            "has_identified_hn_added_images": len(
                added_hn_rows
            ) > 0,
            "has_development_hard_or_semihard_normals": (
                difficulty_counts[
                    "hard_false_alarm"
                ]
                + difficulty_counts[
                    "semi_hard"
                ]
            ) > 0,
            "fixed_test_normal_train_scene_overlap_is_zero": (
                baseline_test_overlap[
                    "train"
                ]["same_scene"]
                == 0
                and hn_test_overlap[
                    "train"
                ]["same_scene"]
                == 0
            ),
        },
    }

    write_json(
        OUT
        / "stage10a0_prototype_data_audit_report.json",
        report,
    )

    print("\n" + "=" * 118)
    print("Stage 10A-0 数据组成")
    print("=" * 118)

    for row in summary_rows:
        print(
            f"{row['dataset']} {row['split']} | "
            f"images={row['images']} | "
            f"positive={row['positive_images']} | "
            f"negative={row['negative_images']} | "
            f"missing={row['missing_labels']} | "
            f"instances={row['instances']} | "
            f"scenes={row['unique_scenes']}"
        )

    print("\n" + "=" * 118)
    print("Stage 10A-0 HN新增训练样本")
    print("=" * 118)
    print(
        f"total={len(added_hn_rows)} | "
        f"label_status={dict(added_status)} | "
        f"unique_scenes={len(added_scenes)}"
    )

    print("\n" + "=" * 118)
    print("Stage 10A-0 开发正常池难度分布")
    print("=" * 118)

    if RUN_INFERENCE:
        for band in [
            "hard_false_alarm",
            "semi_hard",
            "low_confusion",
            "easy_or_no_proposal",
        ]:
            print(
                f"{band}="
                f"{difficulty_counts[band]}"
            )
    else:
        print("未执行推理。")

    print("\n" + "=" * 118)
    print("Stage 10A-0 固定测试隔离审计")
    print("=" * 118)
    print(
        "fixed normal test vs baseline train:",
        baseline_test_overlap["train"],
    )
    print(
        "fixed normal test vs HN train:",
        hn_test_overlap["train"],
    )

    print("\n" + "=" * 118)
    print("Stage 10A-1可行性条件")
    print("=" * 118)

    for key, value in report[
        "stage10a1_readiness_checks"
    ].items():
        print(f"{key}={value}")

    print("\n结果目录：", OUT)

    for filename in [
        "dataset_composition_summary.csv",
        "identified_hn_added_training_images.csv",
        "development_normal_pool_manifest.csv",
        "baseline_seed44_dev_normal_candidate_scores.csv",
        "stage10a0_prototype_data_audit_report.json",
    ]:
        print(OUT / filename)

    print(OUT / "previews")


if __name__ == "__main__":
    main()
