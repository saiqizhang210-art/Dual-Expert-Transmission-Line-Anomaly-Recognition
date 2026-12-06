from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO


# =============================================================================
# 固定路径与实验参数
# =============================================================================

ROOT = Path("/root/autodl-tmp")

STAGE4 = (
    ROOT
    / "runs"
    / "stage4_parallel_branch_conflict_fusion_20260719_133424"
)

STAGE6B = (
    STAGE4
    / "stage6b_true_normal_eval_20260719_141655"
)

STAGE6C = (
    STAGE6B
    / "stage6c_scene_level_resplit"
)

BASE_DATA_YAML = (
    ROOT
    / "seg517_negative_aware_3runs_datasets"
    / "seed_44"
    / "data_mixed.yaml"
)

BASE_DATA_YAML = Path('/root/autodl-tmp/stage7b_rebuilt_base_seed44_20260719_162130/data.yaml')

OLD_WEIGHT_CANDIDATES = [
    (
        ROOT
        / "KEEP_FINAL_RESULTS_20260623_144015"
        / "seg517_negative_aware_3runs"
        / "yolov8s_seg_img640_negaware_seed44"
        / "weights"
        / "best.pt"
    ),
    (
        ROOT
        / "runs"
        / "seg517_negative_aware_3runs"
        / "yolov8s_seg_img640_negaware_seed44"
        / "weights"
        / "best.pt"
    ),
]

VAL_ANOMALY_JSON = (
    STAGE4
    / "val_branch_predictions.json"
)

TEST_ANOMALY_JSON = (
    STAGE4
    / "test_branch_predictions.json"
)

VAL_NORMAL_JSON = (
    STAGE6B
    / "validation_normal_predictions.json"
)

TEST_NORMAL_JSON = (
    STAGE6B
    / "test_normal_predictions.json"
)

SCENE_MANIFEST = (
    STAGE6C
    / "scene_level_normal_manifest.csv"
)

STAMP = time.strftime(
    "%Y%m%d_%H%M%S"
)

OUT = (
    ROOT
    / "runs"
    / f"stage7b_scene_hn_finetune_seed44_{STAMP}"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

DATASET_OUT = (
    OUT
    / "augmented_dataset"
)

TRAIN_PROJECT = (
    OUT
    / "training"
)

TRAIN_NAME = (
    "yolov8s_seg_scene_hn_seed44"
)

SEED = 44

IMG_SIZE = 640
MASK_THRESHOLD = 0.50
MIN_MASK_PIXELS = 8

# Balanced类别阈值：微调前固定基线
BASE_TAU_BROKEN = 0.40
TAU_FOREIGN = 0.25
TAU_BIRD = 0.25

# 对开发集中当前被误报为断股的图像额外复制2份
HARD_FP_EXTRA_REPEATS = 2

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

BROKEN = 0
FOREIGN = 1
BIRD = 2
NORMAL = 3
REVIEW = 4

CLASS_NAMES = {
    BROKEN: "broken_strand",
    FOREIGN: "foreign_object",
    BIRD: "bird_nest",
    NORMAL: "normal",
    REVIEW: "normal_or_review",
}

DEVICE = (
    0
    if torch.cuda.is_available()
    else "cpu"
)

USE_HALF = bool(
    torch.cuda.is_available()
)


# =============================================================================
# 基础工具
# =============================================================================

def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(
            f"文件不存在：{path}"
        )

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def read_csv(path: Path):
    if not path.is_file():
        raise FileNotFoundError(
            f"文件不存在：{path}"
        )

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        return list(
            csv.DictReader(file)
        )


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    if not rows:
        if path.exists():
            path.unlink()

        return

    fieldnames: list[str] = []

    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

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
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(
                {
                    key: row.get(
                        key,
                        "",
                    )
                    for key in fieldnames
                }
            )


def read_image(path: Path):
    encoded = np.fromfile(
        str(path),
        dtype=np.uint8,
    )

    image = cv2.imdecode(
        encoded,
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise RuntimeError(
            f"图像读取失败：{path}"
        )

    return image


def save_image(
    path: Path,
    image: np.ndarray,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    success, encoded = cv2.imencode(
        ".jpg",
        image,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            94,
        ],
    )

    if not success:
        raise RuntimeError(
            f"图像保存失败：{path}"
        )

    encoded.tofile(
        str(path)
    )


def choose_old_weight() -> Path:
    for path in OLD_WEIGHT_CANDIDATES:
        if path.is_file():
            return path.resolve()

    raise FileNotFoundError(
        "找不到原断股分割权重：\n"
        + "\n".join(
            str(path)
            for path in OLD_WEIGHT_CANDIDATES
        )
    )


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# =============================================================================
# 基础数据集解析
# =============================================================================

def resolve_dataset_root(
    config: dict,
    yaml_path: Path,
) -> Path:
    raw_path = config.get(
        "path"
    )

    if raw_path is None:
        return yaml_path.parent.resolve()

    path = Path(
        str(raw_path)
    ).expanduser()

    if not path.is_absolute():
        path = (
            yaml_path.parent
            / path
        )

    return path.resolve()


def resolve_spec_path(
    value,
    dataset_root: Path,
):
    if isinstance(
        value,
        list,
    ):
        return [
            resolve_spec_path(
                item,
                dataset_root,
            )
            for item in value
        ]

    path = Path(
        str(value)
    ).expanduser()

    if not path.is_absolute():
        path = (
            dataset_root
            / path
        )

    return str(
        path.resolve()
    )


def expand_image_spec(
    spec,
    dataset_root: Path,
) -> list[Path]:
    if isinstance(
        spec,
        list,
    ):
        images = []

        for item in spec:
            images.extend(
                expand_image_spec(
                    item,
                    dataset_root,
                )
            )

        return images

    path = Path(
        str(spec)
    ).expanduser()

    if not path.is_absolute():
        path = (
            dataset_root
            / path
        )

    path = path.resolve()

    if path.is_dir():
        return sorted(
            image_path.resolve()
            for image_path
            in path.rglob("*")
            if (
                image_path.is_file()
                and image_path.suffix.lower()
                in IMAGE_EXTENSIONS
            )
        )

    if (
        path.is_file()
        and path.suffix.lower()
        == ".txt"
    ):
        images = []

        for line in path.read_text(
            encoding="utf-8",
            errors="ignore",
        ).splitlines():
            line = line.strip()

            if not line:
                continue

            image_path = Path(
                line
            ).expanduser()

            if not image_path.is_absolute():
                candidate_from_txt = (
                    path.parent
                    / image_path
                ).resolve()

                candidate_from_root = (
                    dataset_root
                    / image_path
                ).resolve()

                if candidate_from_txt.is_file():
                    image_path = (
                        candidate_from_txt
                    )
                else:
                    image_path = (
                        candidate_from_root
                    )

            image_path = (
                image_path.resolve()
            )

            if image_path.is_file():
                images.append(
                    image_path
                )

        return images

    if (
        path.is_file()
        and path.suffix.lower()
        in IMAGE_EXTENSIONS
    ):
        return [
            path
        ]

    raise FileNotFoundError(
        f"不能解析训练图像配置：{spec}"
    )


# =============================================================================
# 场景隔离正常样本与困难误报筛选
# =============================================================================

def detector_scores(
    record: dict,
    record_type: str,
) -> dict[int, float]:
    scores = {
        FOREIGN: 0.0,
        BIRD: 0.0,
    }

    key = (
        "det_candidates"
        if record_type == "anomaly"
        else "detections"
    )

    for detection in record.get(
        key,
        [],
    ):
        class_id = int(
            detection.get(
                "class_id",
                -1,
            )
        )

        confidence = float(
            detection.get(
                "confidence",
                0.0,
            )
        )

        if class_id in scores:
            scores[class_id] = max(
                scores[class_id],
                confidence,
            )

    return scores


def balanced_prediction(
    seg_score: float,
    foreign_score: float,
    bird_score: float,
    tau_broken: float = BASE_TAU_BROKEN,
):
    scores = {
        BROKEN: (
            seg_score
            if seg_score
            >= tau_broken
            else 0.0
        ),
        FOREIGN: (
            foreign_score
            if foreign_score
            >= TAU_FOREIGN
            else 0.0
        ),
        BIRD: (
            bird_score
            if bird_score
            >= TAU_BIRD
            else 0.0
        ),
    }

    ranking = sorted(
        scores,
        key=lambda class_id: (
            scores[class_id],
            -class_id,
        ),
        reverse=True,
    )

    prediction = ranking[0]

    if scores[
        prediction
    ] <= 0.0:
        prediction = REVIEW

    return prediction


def load_scene_split_map():
    manifest = read_csv(
        SCENE_MANIFEST
    )

    return {
        str(
            Path(
                row[
                    "image_path"
                ]
            ).resolve()
        ): row[
            "scene_split"
        ]
        for row in manifest
    }


def collect_development_normals():
    split_map = (
        load_scene_split_map()
    )

    all_records = (
        read_json(
            VAL_NORMAL_JSON
        )
        + read_json(
            TEST_NORMAL_JSON
        )
    )

    development_records = []

    for record in all_records:
        image_path = str(
            Path(
                record[
                    "image_path"
                ]
            ).resolve()
        )

        if (
            split_map.get(
                image_path
            )
            != "development"
        ):
            continue

        det_scores = detector_scores(
            record,
            "normal",
        )

        old_seg_score = float(
            record.get(
                "seg_score",
                0.0,
            )
        )

        old_prediction = (
            balanced_prediction(
                old_seg_score,
                det_scores[
                    FOREIGN
                ],
                det_scores[
                    BIRD
                ],
            )
        )

        development_records.append(
            {
                "image": record[
                    "image"
                ],
                "image_path": (
                    image_path
                ),
                "old_seg_score": (
                    old_seg_score
                ),
                "foreign_score": (
                    det_scores[
                        FOREIGN
                    ]
                ),
                "bird_score": (
                    det_scores[
                        BIRD
                    ]
                ),
                "old_prediction": (
                    old_prediction
                ),
                "old_prediction_name": (
                    CLASS_NAMES[
                        old_prediction
                    ]
                ),
                "hard_broken_fp": int(
                    old_prediction
                    == BROKEN
                ),
            }
        )

    return development_records


# =============================================================================
# 构建增量困难负样本训练集
# =============================================================================

def safe_symlink(
    source: Path,
    destination: Path,
) -> None:
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if destination.exists() or destination.is_symlink():
        destination.unlink()

    os.symlink(
        str(
            source.resolve()
        ),
        str(destination),
    )


def build_augmented_dataset(
    development_records: list[dict],
):
    if not BASE_DATA_YAML.is_file():
        raise FileNotFoundError(
            f"基础数据配置不存在：{BASE_DATA_YAML}"
        )

    base_config = yaml.safe_load(
        BASE_DATA_YAML.read_text(
            encoding="utf-8"
        )
    )

    dataset_root = resolve_dataset_root(
        base_config,
        BASE_DATA_YAML,
    )

    base_train_images = (
        expand_image_spec(
            base_config[
                "train"
            ],
            dataset_root,
        )
    )

    # 保序去重
    unique_base_images = []
    seen = set()

    for image_path in base_train_images:
        key = str(
            image_path.resolve()
        )

        if key not in seen:
            seen.add(key)
            unique_base_images.append(
                image_path
            )

    extra_image_dir = (
        DATASET_OUT
        / "images"
        / "train_extra"
    )

    extra_label_dir = (
        DATASET_OUT
        / "labels"
        / "train_extra"
    )

    extra_image_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    extra_label_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    extra_images = []
    manifest_rows = []

    for record in development_records:
        source = Path(
            record[
                "image_path"
            ]
        ).resolve()

        digest = hashlib.sha1(
            str(source).encode(
                "utf-8"
            )
        ).hexdigest()[:14]

        repeat_count = (
            1
            + (
                HARD_FP_EXTRA_REPEATS
                if record[
                    "hard_broken_fp"
                ]
                else 0
            )
        )

        for repeat_index in range(
            repeat_count
        ):
            suffix = (
                ""
                if repeat_index == 0
                else f"_hardrep{repeat_index}"
            )

            destination_image = (
                extra_image_dir
                / (
                    f"scenehn_{digest}"
                    f"{suffix}"
                    f"{source.suffix.lower()}"
                )
            )

            destination_label = (
                extra_label_dir
                / (
                    destination_image.stem
                    + ".txt"
                )
            )

            safe_symlink(
                source,
                destination_image,
            )

            destination_label.write_text(
                "",
                encoding="utf-8",
            )

            extra_images.append(
                destination_image.resolve()
            )

            manifest_rows.append(
                {
                    "source_image": (
                        str(source)
                    ),
                    "training_image": (
                        str(
                            destination_image
                        )
                    ),
                    "hard_broken_fp": (
                        record[
                            "hard_broken_fp"
                        ]
                    ),
                    "repeat_index": (
                        repeat_index
                    ),
                    "old_seg_score": (
                        record[
                            "old_seg_score"
                        ]
                    ),
                }
            )

    all_train_images = (
        unique_base_images
        + extra_images
    )

    train_list = (
        DATASET_OUT
        / "train_images.txt"
    )

    train_list.write_text(
        "\n".join(
            str(path)
            for path in all_train_images
        )
        + "\n",
        encoding="utf-8",
    )

    augmented_yaml = (
        DATASET_OUT
        / "data_stage7b.yaml"
    )

    augmented_config = {
        "path": "/",
        "train": str(
            train_list.resolve()
        ),
        "val": resolve_spec_path(
            base_config[
                "val"
            ],
            dataset_root,
        ),
        "nc": 1,
        "names": {
            0: "broken_strand",
        },
    }

    if base_config.get(
        "test"
    ) is not None:
        augmented_config[
            "test"
        ] = resolve_spec_path(
            base_config[
                "test"
            ],
            dataset_root,
        )

    augmented_yaml.write_text(
        yaml.safe_dump(
            augmented_config,
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    write_csv(
        DATASET_OUT
        / "extra_training_manifest.csv",
        manifest_rows,
    )

    audit = {
        "base_yaml": str(
            BASE_DATA_YAML
        ),
        "base_dataset_root": str(
            dataset_root
        ),
        "base_train_images": len(
            unique_base_images
        ),
        "development_normal_images": len(
            development_records
        ),
        "development_hard_broken_fp_images": sum(
            int(
                row[
                    "hard_broken_fp"
                ]
            )
            for row in development_records
        ),
        "hard_fp_extra_repeats": (
            HARD_FP_EXTRA_REPEATS
        ),
        "extra_training_entries": len(
            extra_images
        ),
        "total_training_entries": len(
            all_train_images
        ),
        "test_scene_images_used_for_training": 0,
        "augmented_yaml": str(
            augmented_yaml
        ),
    }

    (
        DATASET_OUT
        / "dataset_audit.json"
    ).write_text(
        json.dumps(
            audit,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return (
        augmented_yaml,
        audit,
    )


# =============================================================================
# 训练
# =============================================================================

def train_hard_negative_model(
    old_weight: Path,
    data_yaml: Path,
):
    expected_best = (
        TRAIN_PROJECT
        / TRAIN_NAME
        / "weights"
        / "best.pt"
    )

    if expected_best.is_file():
        print(
            f"检测到已完成权重，跳过训练："
            f"{expected_best}"
        )

        return expected_best

    model = YOLO(
        str(old_weight)
    )

    print()
    print("=" * 108)
    print("Stage 7B 开始困难负样本微调")
    print("=" * 108)

    model.train(
        data=str(data_yaml),
        imgsz=IMG_SIZE,
        epochs=30,
        batch=16,
        device=DEVICE,
        workers=8,
        optimizer="AdamW",
        lr0=0.0003,
        lrf=0.10,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=2.0,
        warmup_momentum=0.80,
        patience=10,
        amp=USE_HALF,
        deterministic=True,
        seed=SEED,
        mosaic=0.20,
        close_mosaic=8,
        mixup=0.0,
        copy_paste=0.0,
        degrees=0.0,
        translate=0.05,
        scale=0.25,
        shear=0.0,
        perspective=0.0,
        fliplr=0.50,
        flipud=0.0,
        hsv_h=0.010,
        hsv_s=0.30,
        hsv_v=0.20,
        cache=False,
        rect=False,
        single_cls=True,
        val=True,
        plots=True,
        save=True,
        save_period=-1,
        project=str(
            TRAIN_PROJECT
        ),
        name=TRAIN_NAME,
        exist_ok=True,
        verbose=True,
    )

    if not expected_best.is_file():
        raise FileNotFoundError(
            f"训练完成但未找到best.pt："
            f"{expected_best}"
        )

    return expected_best


# =============================================================================
# 微调后系统级推理与评价
# =============================================================================

def infer_seg_score(
    model: YOLO,
    image_path: Path,
):
    image = read_image(
        image_path
    )

    height, width = image.shape[:2]

    result = model.predict(
        source=image,
        imgsz=IMG_SIZE,
        conf=0.001,
        iou=0.70,
        device=DEVICE,
        half=USE_HALF,
        retina_masks=True,
        max_det=300,
        verbose=False,
    )[0]

    best_score = 0.0

    if (
        result.boxes is None
        or result.masks is None
        or len(result.boxes) == 0
    ):
        return best_score

    confidences = (
        result.boxes.conf
        .detach()
        .float()
        .cpu()
        .numpy()
    )

    classes = (
        result.boxes.cls
        .detach()
        .long()
        .cpu()
        .numpy()
    )

    masks = (
        result.masks.data
        .detach()
        .float()
        .cpu()
        .numpy()
    )

    for confidence, class_id, mask in zip(
        confidences,
        classes,
        masks,
    ):
        if int(class_id) != 0:
            continue

        if mask.shape != (
            height,
            width,
        ):
            mask = cv2.resize(
                mask,
                (
                    width,
                    height,
                ),
                interpolation=cv2.INTER_LINEAR,
            )

        binary_mask = (
            mask
            >= MASK_THRESHOLD
        )

        if int(
            binary_mask.sum()
        ) < MIN_MASK_PIXELS:
            continue

        best_score = max(
            best_score,
            float(confidence),
        )

    return best_score


def build_evaluation_rows():
    split_map = (
        load_scene_split_map()
    )

    rows = []

    for split_name, json_path in [
        (
            "validation",
            VAL_ANOMALY_JSON,
        ),
        (
            "test",
            TEST_ANOMALY_JSON,
        ),
    ]:
        for record in read_json(
            json_path
        ):
            gt_classes = record.get(
                "gt_classes",
                [],
            )

            if len(gt_classes) != 1:
                continue

            det_scores = detector_scores(
                record,
                "anomaly",
            )

            old_seg_score = (
                float(
                    record.get(
                        "seg_confidence",
                        0.0,
                    )
                )
                if bool(
                    record.get(
                        "seg_positive",
                        False,
                    )
                )
                else 0.0
            )

            rows.append(
                {
                    "split": split_name,
                    "record_type": (
                        "anomaly"
                    ),
                    "image": record[
                        "image"
                    ],
                    "image_path": str(
                        Path(
                            record[
                                "image_path"
                            ]
                        ).resolve()
                    ),
                    "overlay_path": (
                        record.get(
                            "overlay_path",
                            "",
                        )
                    ),
                    "gt_class": int(
                        gt_classes[0]
                    ),
                    "old_seg_score": (
                        old_seg_score
                    ),
                    "foreign_score": (
                        det_scores[
                            FOREIGN
                        ]
                    ),
                    "bird_score": (
                        det_scores[
                            BIRD
                        ]
                    ),
                }
            )

    all_normal_records = (
        read_json(
            VAL_NORMAL_JSON
        )
        + read_json(
            TEST_NORMAL_JSON
        )
    )

    for record in all_normal_records:
        image_path = str(
            Path(
                record[
                    "image_path"
                ]
            ).resolve()
        )

        scene_split = split_map.get(
            image_path
        )

        if scene_split is None:
            raise RuntimeError(
                f"正常图像不在场景清单中："
                f"{image_path}"
            )

        split_name = (
            "validation"
            if scene_split
            == "development"
            else "test"
        )

        det_scores = detector_scores(
            record,
            "normal",
        )

        rows.append(
            {
                "split": split_name,
                "record_type": (
                    "normal"
                ),
                "image": record[
                    "image"
                ],
                "image_path": (
                    image_path
                ),
                "overlay_path": "",
                "gt_class": NORMAL,
                "old_seg_score": float(
                    record.get(
                        "seg_score",
                        0.0,
                    )
                ),
                "foreign_score": (
                    det_scores[
                        FOREIGN
                    ]
                ),
                "bird_score": (
                    det_scores[
                        BIRD
                    ]
                ),
            }
        )

    return rows


def add_new_segmentation_scores(
    rows: list[dict],
    model: YOLO,
):
    cache_path = (
        OUT
        / "new_segmentation_scores.json"
    )

    score_cache = {}

    if cache_path.is_file():
        score_cache = read_json(
            cache_path
        )

    unique_paths = sorted(
        {
            row[
                "image_path"
            ]
            for row in rows
        }
    )

    print()
    print("=" * 108)
    print("Stage 7B 微调模型系统级重新推理")
    print("=" * 108)
    print(
        f"待评价图像："
        f"{len(unique_paths)}"
    )

    for index, raw_path in enumerate(
        unique_paths,
        start=1,
    ):
        if raw_path not in score_cache:
            score_cache[
                raw_path
            ] = infer_seg_score(
                model,
                Path(raw_path),
            )

            if index % 25 == 0:
                cache_path.write_text(
                    json.dumps(
                        score_cache,
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )

        if (
            index == 1
            or index % 25 == 0
            or index
            == len(unique_paths)
        ):
            print(
                f"[{index:03d}/"
                f"{len(unique_paths):03d}] "
                f"{Path(raw_path).name}"
            )

    cache_path.write_text(
        json.dumps(
            score_cache,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    for row in rows:
        row[
            "new_seg_score"
        ] = float(
            score_cache[
                row[
                    "image_path"
                ]
            ]
        )

    return rows


def decide_row(
    row: dict,
    seg_field: str,
    tau_broken: float,
):
    scores = {
        BROKEN: (
            float(
                row[
                    seg_field
                ]
            )
            if float(
                row[
                    seg_field
                ]
            )
            >= tau_broken
            else 0.0
        ),
        FOREIGN: (
            float(
                row[
                    "foreign_score"
                ]
            )
            if float(
                row[
                    "foreign_score"
                ]
            )
            >= TAU_FOREIGN
            else 0.0
        ),
        BIRD: (
            float(
                row[
                    "bird_score"
                ]
            )
            if float(
                row[
                    "bird_score"
                ]
            )
            >= TAU_BIRD
            else 0.0
        ),
    }

    ranking = sorted(
        scores,
        key=lambda class_id: (
            scores[class_id],
            -class_id,
        ),
        reverse=True,
    )

    prediction = ranking[0]

    if scores[
        prediction
    ] <= 0.0:
        prediction = REVIEW

    return {
        "prediction": (
            prediction
        ),
        "prediction_name": (
            CLASS_NAMES[
                prediction
            ]
        ),
        "top_score": (
            0.0
            if prediction == REVIEW
            else scores[
                prediction
            ]
        ),
    }


def evaluate_system(
    rows: list[dict],
    seg_field: str,
    tau_broken: float,
    method: str,
):
    support = {
        BROKEN: 0,
        FOREIGN: 0,
        BIRD: 0,
    }

    correct = {
        BROKEN: 0,
        FOREIGN: 0,
        BIRD: 0,
    }

    accepted = 0
    anomaly_correct = 0
    accepted_errors = 0
    normal_total = 0

    false_alarms = {
        BROKEN: 0,
        FOREIGN: 0,
        BIRD: 0,
    }

    details = []

    for row in rows:
        result = decide_row(
            row,
            seg_field,
            tau_broken,
        )

        gt_class = int(
            row[
                "gt_class"
            ]
        )

        prediction = int(
            result[
                "prediction"
            ]
        )

        if gt_class == NORMAL:
            normal_total += 1

            if prediction != REVIEW:
                false_alarms[
                    prediction
                ] += 1

        else:
            support[
                gt_class
            ] += 1

            if prediction != REVIEW:
                accepted += 1

                if prediction == gt_class:
                    anomaly_correct += 1

                    correct[
                        gt_class
                    ] += 1
                else:
                    accepted_errors += 1

        details.append(
            {
                **row,
                **result,
                "method": method,
                "tau_broken": (
                    tau_broken
                ),
                "seg_score_used": float(
                    row[
                        seg_field
                    ]
                ),
            }
        )

    anomaly_total = sum(
        support.values()
    )

    normal_false_alarm_count = sum(
        false_alarms.values()
    )

    recalls = {
        class_id: (
            correct[class_id]
            / support[class_id]
            if support[class_id]
            else 0.0
        )
        for class_id in [
            BROKEN,
            FOREIGN,
            BIRD,
        ]
    }

    selective_accuracy = (
        anomaly_correct
        / accepted
        if accepted
        else 0.0
    )

    summary = {
        "method": method,
        "tau_broken": (
            tau_broken
        ),
        "tau_foreign": (
            TAU_FOREIGN
        ),
        "tau_bird": TAU_BIRD,
        "anomaly_images": (
            anomaly_total
        ),
        "anomaly_accepted": (
            accepted
        ),
        "anomaly_rejected": (
            anomaly_total
            - accepted
        ),
        "anomaly_correct": (
            anomaly_correct
        ),
        "accepted_errors": (
            accepted_errors
        ),
        "anomaly_coverage": (
            accepted
            / anomaly_total
            if anomaly_total
            else 0.0
        ),
        "selective_accuracy": (
            selective_accuracy
        ),
        "selective_risk": (
            1.0
            - selective_accuracy
            if accepted
            else 1.0
        ),
        "broken_recall": (
            recalls[
                BROKEN
            ]
        ),
        "foreign_recall": (
            recalls[
                FOREIGN
            ]
        ),
        "bird_recall": (
            recalls[
                BIRD
            ]
        ),
        "macro_recall": float(
            np.mean(
                list(
                    recalls.values()
                )
            )
        ),
        "normal_images": (
            normal_total
        ),
        "normal_false_alarms": (
            normal_false_alarm_count
        ),
        "normal_fpr": (
            normal_false_alarm_count
            / normal_total
            if normal_total
            else 0.0
        ),
        "normal_specificity": (
            1.0
            - normal_false_alarm_count
            / normal_total
            if normal_total
            else 0.0
        ),
        "false_broken": (
            false_alarms[
                BROKEN
            ]
        ),
        "false_foreign": (
            false_alarms[
                FOREIGN
            ]
        ),
        "false_bird": (
            false_alarms[
                BIRD
            ]
        ),
        "combined_automatic_accuracy": (
            anomaly_correct
            + normal_total
            - normal_false_alarm_count
        )
        / max(
            anomaly_total
            + normal_total,
            1,
        ),
    }

    return (
        summary,
        details,
    )


def create_montage(
    rows: list[dict],
    output_path: Path,
    title: str,
    columns: int = 4,
    limit: int = 80,
):
    rows = rows[:limit]

    if not rows:
        if output_path.exists():
            output_path.unlink()

        return False

    thumb_width = 420
    thumb_height = 280
    label_height = 94
    title_height = 68

    cards = []

    for index, row in enumerate(
        rows,
        start=1,
    ):
        overlay_path = Path(
            row.get(
                "overlay_path",
                "",
            )
        )

        source_path = (
            overlay_path
            if overlay_path.is_file()
            else Path(
                row[
                    "image_path"
                ]
            )
        )

        if not source_path.is_file():
            continue

        image = read_image(
            source_path
        )

        height, width = (
            image.shape[:2]
        )

        scale = min(
            thumb_width / width,
            thumb_height / height,
        )

        resized_width = max(
            1,
            round(
                width * scale
            ),
        )

        resized_height = max(
            1,
            round(
                height * scale
            ),
        )

        resized = cv2.resize(
            image,
            (
                resized_width,
                resized_height,
            ),
            interpolation=cv2.INTER_AREA,
        )

        card = np.full(
            (
                thumb_height
                + label_height,
                thumb_width,
                3,
            ),
            245,
            dtype=np.uint8,
        )

        x = (
            thumb_width
            - resized_width
        ) // 2

        y = (
            thumb_height
            - resized_height
        ) // 2

        card[
            y:y + resized_height,
            x:x + resized_width,
        ] = resized

        lines = [
            (
                f"{index:02d} "
                f"GT="
                f"{CLASS_NAMES[int(row['gt_class'])]} "
                f"PRED="
                f"{row['prediction_name']}"
            ),
            (
                f"oldB="
                f"{float(row['old_seg_score']):.3f} "
                f"newB="
                f"{float(row['new_seg_score']):.3f} "
                f"F="
                f"{float(row['foreign_score']):.3f} "
                f"N="
                f"{float(row['bird_score']):.3f}"
            ),
            row[
                "image"
            ][:58],
        ]

        for text, y_position in zip(
            lines,
            [
                thumb_height + 24,
                thumb_height + 53,
                thumb_height + 82,
            ],
        ):
            cv2.putText(
                card,
                text,
                (
                    7,
                    y_position,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.41,
                (
                    0,
                    0,
                    0,
                ),
                1,
                cv2.LINE_AA,
            )

        cards.append(
            card
        )

    if not cards:
        return False

    row_count = math.ceil(
        len(cards)
        / columns
    )

    canvas = np.full(
        (
            title_height
            + row_count
            * (
                thumb_height
                + label_height
            ),
            columns
            * thumb_width,
            3,
        ),
        255,
        dtype=np.uint8,
    )

    cv2.putText(
        canvas,
        title,
        (
            18,
            43,
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (
            0,
            0,
            0,
        ),
        2,
        cv2.LINE_AA,
    )

    for index, card in enumerate(
        cards
    ):
        row_index, column_index = (
            divmod(
                index,
                columns,
            )
        )

        y1 = (
            title_height
            + row_index
            * card.shape[0]
        )

        x1 = (
            column_index
            * thumb_width
        )

        canvas[
            y1:y1 + card.shape[0],
            x1:x1 + card.shape[1],
        ] = card

    save_image(
        output_path,
        canvas,
    )

    return True


# =============================================================================
# 可选：旧模型和新模型原分割测试集指标
# =============================================================================

def metric_dict(metrics) -> dict:
    output = {}

    results_dict = getattr(
        metrics,
        "results_dict",
        {},
    )

    for key, value in (
        results_dict.items()
    ):
        try:
            output[
                str(key)
            ] = float(value)
        except Exception:
            output[
                str(key)
            ] = str(value)

    return output


def run_segmentation_validation(
    old_weight: Path,
    new_weight: Path,
):
    results = {}

    split_name = "test"

    try:
        old_model = YOLO(
            str(old_weight)
        )

        old_metrics = old_model.val(
            data=str(
                BASE_DATA_YAML
            ),
            split=split_name,
            imgsz=IMG_SIZE,
            batch=16,
            conf=0.001,
            iou=0.70,
            device=DEVICE,
            half=USE_HALF,
            plots=False,
            save_json=False,
            verbose=False,
            project=str(
                OUT
                / "segmentation_validation"
            ),
            name="old_model",
        )

        results[
            "old_model"
        ] = metric_dict(
            old_metrics
        )

        new_model = YOLO(
            str(new_weight)
        )

        new_metrics = new_model.val(
            data=str(
                BASE_DATA_YAML
            ),
            split=split_name,
            imgsz=IMG_SIZE,
            batch=16,
            conf=0.001,
            iou=0.70,
            device=DEVICE,
            half=USE_HALF,
            plots=False,
            save_json=False,
            verbose=False,
            project=str(
                OUT
                / "segmentation_validation"
            ),
            name="new_model",
        )

        results[
            "new_model"
        ] = metric_dict(
            new_metrics
        )

        results[
            "split"
        ] = split_name

    except Exception as error:
        results[
            "warning"
        ] = str(error)

    (
        OUT
        / "segmentation_validation_metrics.json"
    ).write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return results


# =============================================================================
# 主流程
# =============================================================================

def main():
    set_seeds(
        SEED
    )

    old_weight = (
        choose_old_weight()
    )

    development_records = (
        collect_development_normals()
    )

    hard_fp_count = sum(
        int(
            row[
                "hard_broken_fp"
            ]
        )
        for row in development_records
    )

    print("=" * 108)
    print(
        "Stage 7B：场景隔离困难负样本微调"
    )
    print("=" * 108)
    print(f"输出目录：{OUT}")
    print(f"原分割权重：{old_weight}")
    print(
        f"开发场景正常图："
        f"{len(development_records)}"
    )
    print(
        f"开发集断股困难误报："
        f"{hard_fp_count}"
    )
    print(
        "正常测试场景参与训练：0"
    )
    print(
        "异常测试图参与训练：0"
    )

    augmented_yaml, dataset_audit = (
        build_augmented_dataset(
            development_records
        )
    )

    print()
    print("=" * 108)
    print("Stage 7B 数据集审计")
    print("=" * 108)

    print(
        f"基础训练图："
        f"{dataset_audit['base_train_images']}"
    )

    print(
        f"新增训练条目："
        f"{dataset_audit['extra_training_entries']}"
    )

    print(
        f"总训练条目："
        f"{dataset_audit['total_training_entries']}"
    )

    print(
        f"增强数据配置："
        f"{augmented_yaml}"
    )

    new_weight = (
        train_hard_negative_model(
            old_weight,
            augmented_yaml,
        )
    )

    print()
    print("=" * 108)
    print("Stage 7B 微调完成")
    print("=" * 108)
    print(f"新权重：{new_weight}")

    evaluation_rows = (
        build_evaluation_rows()
    )

    new_model = YOLO(
        str(new_weight)
    )

    evaluation_rows = (
        add_new_segmentation_scores(
            evaluation_rows,
            new_model,
        )
    )

    validation_rows = [
        row
        for row in evaluation_rows
        if row[
            "split"
        ] == "validation"
    ]

    test_rows = [
        row
        for row in evaluation_rows
        if row[
            "split"
        ] == "test"
    ]

    old_validation, _ = (
        evaluate_system(
            validation_rows,
            "old_seg_score",
            BASE_TAU_BROKEN,
            "old_balanced",
        )
    )

    old_test, old_test_details = (
        evaluate_system(
            test_rows,
            "old_seg_score",
            BASE_TAU_BROKEN,
            "old_balanced",
        )
    )

    new_fixed_test, _ = (
        evaluate_system(
            test_rows,
            "new_seg_score",
            BASE_TAU_BROKEN,
            "new_model_B040",
        )
    )

    threshold_grid = [
        round(
            float(value),
            3,
        )
        for value in np.arange(
            0.30,
            0.701,
            0.025,
        )
    ]

    validation_grid = []

    for tau_broken in threshold_grid:
        summary, _ = (
            evaluate_system(
                validation_rows,
                "new_seg_score",
                tau_broken,
                "new_candidate",
            )
        )

        summary[
            "safe"
        ] = int(
            summary[
                "accepted_errors"
            ]
            <= old_validation[
                "accepted_errors"
            ]
            and summary[
                "broken_recall"
            ]
            >= old_validation[
                "broken_recall"
            ] - 0.02
            and summary[
                "foreign_recall"
            ]
            >= old_validation[
                "foreign_recall"
            ] - 1e-12
            and summary[
                "bird_recall"
            ]
            >= old_validation[
                "bird_recall"
            ] - 0.03
            and summary[
                "anomaly_coverage"
            ]
            >= old_validation[
                "anomaly_coverage"
            ] - 0.03
            and summary[
                "macro_recall"
            ]
            >= old_validation[
                "macro_recall"
            ] - 0.03
        )

        validation_grid.append(
            summary
        )

    write_csv(
        OUT
        / "validation_broken_threshold_grid.csv",
        validation_grid,
    )

    eligible = [
        row
        for row in validation_grid
        if int(
            row[
                "safe"
            ]
        ) == 1
    ]

    if not eligible:
        raise RuntimeError(
            "微调后没有满足验证集安全约束的"
            "断股阈值。"
        )

    eligible.sort(
        key=lambda row: (
            float(
                row[
                    "normal_fpr"
                ]
            ),
            -float(
                row[
                    "combined_automatic_accuracy"
                ]
            ),
            -float(
                row[
                    "anomaly_coverage"
                ]
            ),
            -float(
                row[
                    "macro_recall"
                ]
            ),
            float(
                row[
                    "tau_broken"
                ]
            ),
        )
    )

    selected_validation = (
        eligible[0]
    )

    selected_tau_broken = float(
        selected_validation[
            "tau_broken"
        ]
    )

    new_test, new_test_details = (
        evaluate_system(
            test_rows,
            "new_seg_score",
            selected_tau_broken,
            "new_val_selected",
        )
    )

    test_comparison = [
        old_test,
        new_fixed_test,
        new_test,
    ]

    write_csv(
        OUT
        / "test_system_comparison.csv",
        test_comparison,
    )

    write_csv(
        OUT
        / "new_selected_test_decisions.csv",
        new_test_details,
    )

    old_by_path = {
        row[
            "image_path"
        ]: row
        for row in old_test_details
    }

    new_by_path = {
        row[
            "image_path"
        ]: row
        for row in new_test_details
    }

    normal_fp_removed = []
    remaining_normal_fp = []
    true_broken_lost = []
    true_broken_recovered = []
    newly_rejected_anomalies = []

    for image_path, new_row in (
        new_by_path.items()
    ):
        old_row = old_by_path[
            image_path
        ]

        gt_class = int(
            new_row[
                "gt_class"
            ]
        )

        old_prediction = int(
            old_row[
                "prediction"
            ]
        )

        new_prediction = int(
            new_row[
                "prediction"
            ]
        )

        if gt_class == NORMAL:
            if (
                old_prediction
                != REVIEW
                and new_prediction
                == REVIEW
            ):
                normal_fp_removed.append(
                    new_row
                )

            if new_prediction != REVIEW:
                remaining_normal_fp.append(
                    new_row
                )

        elif gt_class == BROKEN:
            if (
                old_prediction
                == BROKEN
                and new_prediction
                != BROKEN
            ):
                true_broken_lost.append(
                    new_row
                )

            if (
                old_prediction
                != BROKEN
                and new_prediction
                == BROKEN
            ):
                true_broken_recovered.append(
                    new_row
                )

        if (
            gt_class != NORMAL
            and old_prediction
            != REVIEW
            and new_prediction
            == REVIEW
        ):
            newly_rejected_anomalies.append(
                new_row
            )

    montage_status = {
        "normal_fp_removed": (
            create_montage(
                normal_fp_removed,
                OUT
                / "test_normal_false_alarms_removed_montage.jpg",
                (
                    "Stage 7B: normal false "
                    "alarms removed after fine-tuning"
                ),
            )
        ),
        "remaining_normal_fp": (
            create_montage(
                remaining_normal_fp,
                OUT
                / "test_remaining_normal_false_alarm_montage.jpg",
                (
                    "Stage 7B: remaining "
                    "normal false alarms"
                ),
            )
        ),
        "true_broken_lost": (
            create_montage(
                true_broken_lost,
                OUT
                / "test_true_broken_lost_montage.jpg",
                (
                    "Stage 7B: true broken "
                    "strands lost after fine-tuning"
                ),
            )
        ),
        "true_broken_recovered": (
            create_montage(
                true_broken_recovered,
                OUT
                / "test_true_broken_recovered_montage.jpg",
                (
                    "Stage 7B: true broken "
                    "strands recovered after fine-tuning"
                ),
            )
        ),
        "new_anomaly_rejections": (
            create_montage(
                newly_rejected_anomalies,
                OUT
                / "test_new_anomaly_rejection_montage.jpg",
                (
                    "Stage 7B: anomalies newly "
                    "sent to review"
                ),
            )
        ),
    }

    segmentation_metrics = (
        run_segmentation_validation(
            old_weight,
            new_weight,
        )
    )

    report = {
        "experiment_type": (
            "single-seed pilot"
        ),
        "seed": SEED,
        "scene_level_isolation": {
            "development_normal_images": len(
                development_records
            ),
            "development_hard_broken_fp": (
                hard_fp_count
            ),
            "normal_test_images_used_for_training": 0,
            "anomaly_test_images_used_for_training": 0,
        },
        "old_weight": str(
            old_weight
        ),
        "new_weight": str(
            new_weight
        ),
        "dataset_audit": (
            dataset_audit
        ),
        "old_validation": (
            old_validation
        ),
        "selected_new_validation": (
            selected_validation
        ),
        "selected_tau_broken": (
            selected_tau_broken
        ),
        "test_comparison": (
            test_comparison
        ),
        "normal_false_alarms_removed": len(
            normal_fp_removed
        ),
        "remaining_normal_false_alarms": len(
            remaining_normal_fp
        ),
        "true_broken_lost": len(
            true_broken_lost
        ),
        "true_broken_recovered": len(
            true_broken_recovered
        ),
        "newly_rejected_anomalies": len(
            newly_rejected_anomalies
        ),
        "montages": (
            montage_status
        ),
        "segmentation_validation": (
            segmentation_metrics
        ),
    }

    (
        OUT
        / "stage7b_final_report.json"
    ).write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 112)
    print(
        "Stage 7B 验证集选择出的微调后阈值"
    )
    print("=" * 112)

    print(
        f"B={selected_tau_broken:.3f} | "
        f"F={TAU_FOREIGN:.2f} | "
        f"N={TAU_BIRD:.2f}"
    )

    print(
        f"Val NormalFPR="
        f"{selected_validation['normal_fpr']:.4f} | "
        f"Coverage="
        f"{selected_validation['anomaly_coverage']:.4f} | "
        f"R_broken="
        f"{selected_validation['broken_recall']:.4f} | "
        f"R_foreign="
        f"{selected_validation['foreign_recall']:.4f} | "
        f"R_bird="
        f"{selected_validation['bird_recall']:.4f}"
    )

    print()
    print("=" * 112)
    print(
        "Stage 7B 场景级独立测试对比"
    )
    print("=" * 112)

    for row in test_comparison:
        print(
            f"{row['method']:<20} | "
            f"B={row['tau_broken']:.3f} | "
            f"FPR={row['normal_fpr']:.4f} "
            f"FP={row['normal_false_alarms']} "
            f"FalseBroken={row['false_broken']} | "
            f"Coverage={row['anomaly_coverage']:.4f} | "
            f"Rb={row['broken_recall']:.4f} "
            f"Rf={row['foreign_recall']:.4f} "
            f"Rn={row['bird_recall']:.4f} | "
            f"SelectiveAcc="
            f"{row['selective_accuracy']:.4f} | "
            f"Combined="
            f"{row['combined_automatic_accuracy']:.4f}"
        )

    print()
    print("=" * 112)
    print("Stage 7B 变化统计")
    print("=" * 112)

    print(
        f"移除正常误报："
        f"{len(normal_fp_removed)}"
    )

    print(
        f"剩余正常误报："
        f"{len(remaining_normal_fp)}"
    )

    print(
        f"损失真实断股："
        f"{len(true_broken_lost)}"
    )

    print(
        f"恢复真实断股："
        f"{len(true_broken_recovered)}"
    )

    print(
        f"新增异常拒识："
        f"{len(newly_rejected_anomalies)}"
    )

    print()
    print("=" * 112)
    print("需要查看的精确路径")
    print("=" * 112)

    for filename in [
        "test_normal_false_alarms_removed_montage.jpg",
        "test_remaining_normal_false_alarm_montage.jpg",
        "test_true_broken_lost_montage.jpg",
        "test_true_broken_recovered_montage.jpg",
        "test_new_anomaly_rejection_montage.jpg",
    ]:
        path = (
            OUT
            / filename
        )

        if path.is_file():
            print(path)
        else:
            print(
                f"[未生成] {path}"
            )

    print()
    print(
        f"新权重：{new_weight}"
    )

    print(
        f"最终报告："
        f"{OUT / 'stage7b_final_report.json'}"
    )

    print(
        f"结果目录：{OUT}"
    )


if __name__ == "__main__":
    main()
