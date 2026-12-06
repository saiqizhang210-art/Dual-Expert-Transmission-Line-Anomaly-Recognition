import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO


ROOT = Path("/root/autodl-tmp")

STAGE4 = (
    ROOT
    / "runs"
    / "stage4_parallel_branch_conflict_fusion_20260719_133424"
)


def latest(
    parent,
    pattern,
    required,
):
    candidates = [
        path
        for path in parent.glob(
            pattern
        )
        if all(
            (
                path
                / required_file
            ).is_file()
            for required_file
            in required
        )
    ]

    if not candidates:
        raise FileNotFoundError(
            f"未找到 {parent}/{pattern}"
        )

    candidates.sort(
        key=lambda path:
        path.stat().st_mtime
    )

    return candidates[-1]


STAGE6B = latest(
    STAGE4,
    "stage6b_true_normal_eval_*",
    [
        "validation_normal_predictions.json",
        "test_normal_predictions.json",
    ],
)

STAGE6C = (
    STAGE6B
    / "stage6c_scene_level_resplit"
)

STAGE7B = latest(
    ROOT / "runs",
    "stage7b_scene_hn_finetune_seed44_*",
    [
        "stage7b_final_report.json",
        "new_segmentation_scores.json",
    ],
)

OUT = (
    ROOT
    / "runs"
    / (
        "stage7c_detector_hn_finetune_seed44_"
        + time.strftime(
            "%Y%m%d_%H%M%S"
        )
    )
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

BASE = (
    ROOT
    / "foreign_bird_large_2class_seed42"
)

OLD_W = (
    ROOT
    / "runs"
    / "foreign_bird_large_2class_3runs"
    / "yolov8m_img960_large_seed44"
    / "weights"
    / "best.pt"
)

SEG_REPORT = json.loads(
    (
        STAGE7B
        / "stage7b_final_report.json"
    ).read_text(
        encoding="utf-8"
    )
)

SEG_W = Path(
    SEG_REPORT[
        "new_weight"
    ]
)

SEG_SCORES = {
    str(
        Path(path).resolve()
    ): float(score)
    for path, score
    in json.loads(
        (
            STAGE7B
            / "new_segmentation_scores.json"
        ).read_text(
            encoding="utf-8"
        )
    ).items()
}

VAL_A = (
    STAGE4
    / "val_branch_predictions.json"
)

TEST_A = (
    STAGE4
    / "test_branch_predictions.json"
)

VAL_N = (
    STAGE6B
    / "validation_normal_predictions.json"
)

TEST_N = (
    STAGE6B
    / "test_normal_predictions.json"
)

SCENE = (
    STAGE6C
    / "scene_level_normal_manifest.csv"
)

BROKEN = 0
FOREIGN = 1
BIRD = 2
NORMAL = 3
REVIEW = 4

NAMES = {
    BROKEN: "broken_strand",
    FOREIGN: "foreign_object",
    BIRD: "bird_nest",
    NORMAL: "normal",
    REVIEW: "normal_or_review",
}

TAU_B = 0.30
BASE_F = 0.25
BASE_N = 0.25

GRID = [
    round(
        float(value),
        3,
    )
    for value in np.arange(
        0.15,
        0.551,
        0.025,
    )
]

DEVICE = (
    0
    if torch.cuda.is_available()
    else "cpu"
)

HALF = bool(
    torch.cuda.is_available()
)

IMG = 960
SEED = 44

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(
        SEED
    )


def read_json(path):
    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )


def read_csv(path):
    with Path(path).open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        return list(
            csv.DictReader(file)
        )


def write_csv(
    path,
    rows,
):
    if not rows:
        return

    keys = []

    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)

    with Path(path).open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=keys,
        )

        writer.writeheader()

        writer.writerows(
            {
                key: row.get(
                    key,
                    "",
                )
                for key in keys
            }
            for row in rows
        )


def read_image(path):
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
            f"读图失败：{path}"
        )

    return image


def save_image(
    path,
    image,
):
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
            f"存图失败：{path}"
        )

    encoded.tofile(
        str(path)
    )


def safe_symlink(
    source,
    destination,
):
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if (
        destination.exists()
        or destination.is_symlink()
    ):
        destination.unlink()

    os.symlink(
        str(source.resolve()),
        str(destination),
    )


def list_images(directory):
    extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".tif",
        ".tiff",
        ".webp",
    }

    return sorted(
        path.resolve()
        for path in Path(
            directory
        ).rglob("*")
        if (
            path.is_file()
            and path.suffix.lower()
            in extensions
        )
    )


def find_split_dir(
    kind,
    candidates,
):
    for candidate in candidates:
        path = (
            BASE
            / kind
            / candidate
        )

        if path.is_dir():
            return path.resolve()

    raise FileNotFoundError(
        f"找不到 {kind}/{candidates}"
    )


def old_scores(
    record,
    record_type,
):
    scores = {
        FOREIGN: 0.0,
        BIRD: 0.0,
    }

    key = (
        "det_candidates"
        if record_type
        == "anomaly"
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


scene_map = {
    str(
        Path(
            row[
                "image_path"
            ]
        ).resolve()
    ): row[
        "scene_split"
    ]
    for row in read_csv(
        SCENE
    )
}

all_normals = (
    read_json(VAL_N)
    + read_json(TEST_N)
)

development_normals = []

for record in all_normals:
    image_path = str(
        Path(
            record[
                "image_path"
            ]
        ).resolve()
    )

    if (
        scene_map.get(
            image_path
        )
        != "development"
    ):
        continue

    scores = old_scores(
        record,
        "normal",
    )

    hard_false_alarm = (
        scores[FOREIGN]
        >= BASE_F
        or scores[BIRD]
        >= BASE_N
    )

    development_normals.append(
        {
            "path": image_path,
            "foreign": (
                scores[FOREIGN]
            ),
            "bird": (
                scores[BIRD]
            ),
            "hard": int(
                hard_false_alarm
            ),
        }
    )

print("=" * 108)
print(
    "Stage 7C：检测分支场景隔离"
    "困难负样本微调"
)
print("=" * 108)
print(f"输出目录：{OUT}")
print(f"原检测权重：{OLD_W}")
print(f"固定分割权重：{SEG_W}")
print(
    f"开发正常图："
    f"{len(development_normals)}"
)
print(
    "开发检测困难误报："
    f"{sum(row['hard'] for row in development_normals)}"
)
print("正常测试场景参与训练：0")
print("异常测试图参与训练：0")

train_image_dir = find_split_dir(
    "images",
    ["train"],
)

val_image_dir = find_split_dir(
    "images",
    [
        "valid",
        "val",
    ],
)

test_image_dir = find_split_dir(
    "images",
    ["test"],
)

for directory in [
    BASE
    / "labels"
    / train_image_dir.name,

    BASE
    / "labels"
    / val_image_dir.name,

    BASE
    / "labels"
    / test_image_dir.name,
]:
    if not directory.is_dir():
        raise FileNotFoundError(
            directory
        )

augmented_root = (
    OUT
    / "augmented_dataset"
)

extra_image_dir = (
    augmented_root
    / "images"
    / "train_extra"
)

extra_label_dir = (
    augmented_root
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

base_train_images = list_images(
    train_image_dir
)

extra_images = []
extra_manifest = []

for record in development_normals:
    source = Path(
        record[
            "path"
        ]
    )

    digest = hashlib.sha1(
        str(source).encode()
    ).hexdigest()[:14]

    repeat_count = (
        1
        + (
            3
            if record[
                "hard"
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
            else (
                f"_hardrep"
                f"{repeat_index}"
            )
        )

        destination_image = (
            extra_image_dir
            / (
                f"dethn_{digest}"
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

        extra_manifest.append(
            {
                "source": str(
                    source
                ),
                "training_image": str(
                    destination_image
                ),
                "hard_fp": record[
                    "hard"
                ],
                "repeat": (
                    repeat_index
                ),
                "old_foreign": record[
                    "foreign"
                ],
                "old_bird": record[
                    "bird"
                ],
            }
        )

train_list = (
    augmented_root
    / "train_images.txt"
)

train_list.write_text(
    "\n".join(
        str(path)
        for path in (
            base_train_images
            + extra_images
        )
    )
    + "\n",
    encoding="utf-8",
)

train_yaml = (
    augmented_root
    / "data_stage7c.yaml"
)

eval_yaml = (
    augmented_root
    / "data_original_eval.yaml"
)

train_config = {
    "path": "/",
    "train": str(
        train_list.resolve()
    ),
    "val": str(
        val_image_dir
    ),
    "test": str(
        test_image_dir
    ),
    "nc": 2,
    "names": {
        0: "foreign_object",
        1: "bird_nest",
    },
}

train_yaml.write_text(
    yaml.safe_dump(
        train_config,
        sort_keys=False,
    ),
    encoding="utf-8",
)

eval_config = dict(
    train_config
)

eval_config[
    "train"
] = str(
    train_image_dir
)

eval_yaml.write_text(
    yaml.safe_dump(
        eval_config,
        sort_keys=False,
    ),
    encoding="utf-8",
)

write_csv(
    augmented_root
    / "extra_training_manifest.csv",
    extra_manifest,
)

dataset_audit = {
    "base_train_images": len(
        base_train_images
    ),
    "development_normal_images": len(
        development_normals
    ),
    "development_detector_false_positives": sum(
        row[
            "hard"
        ]
        for row in development_normals
    ),
    "extra_training_entries": len(
        extra_images
    ),
    "total_training_entries": (
        len(base_train_images)
        + len(extra_images)
    ),
    "normal_test_images_used_for_training": 0,
    "anomaly_test_images_used_for_training": 0,
}

(
    augmented_root
    / "dataset_audit.json"
).write_text(
    json.dumps(
        dataset_audit,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("Stage 7C 数据集审计")
print(
    json.dumps(
        dataset_audit,
        ensure_ascii=False,
        indent=2,
    )
)

training_project = (
    OUT
    / "training"
)

training_name = (
    "yolov8m_detector_scene_hn_seed44"
)

best_weight = (
    training_project
    / training_name
    / "weights"
    / "best.pt"
)

if not best_weight.is_file():
    YOLO(
        str(OLD_W)
    ).train(
        data=str(
            train_yaml
        ),
        imgsz=IMG,
        epochs=25,
        batch=8,
        device=DEVICE,
        workers=8,
        optimizer="AdamW",
        lr0=0.0002,
        lrf=0.10,
        weight_decay=0.0005,
        warmup_epochs=2,
        patience=8,
        amp=HALF,
        deterministic=True,
        seed=SEED,
        freeze=10,
        mosaic=0.20,
        close_mosaic=6,
        mixup=0.0,
        copy_paste=0.0,
        translate=0.05,
        scale=0.20,
        fliplr=0.50,
        hsv_h=0.01,
        hsv_s=0.25,
        hsv_v=0.18,
        cache=False,
        val=True,
        plots=True,
        save=True,
        project=str(
            training_project
        ),
        name=training_name,
        exist_ok=True,
        verbose=True,
    )

if not best_weight.is_file():
    raise FileNotFoundError(
        best_weight
    )

print()
print(
    f"新检测权重："
    f"{best_weight}"
)

rows = []

for split_name, json_path in [
    (
        "validation",
        VAL_A,
    ),
    (
        "test",
        TEST_A,
    ),
]:
    for record in read_json(
        json_path
    ):
        gt_classes = record.get(
            "gt_classes",
            [],
        )

        if len(
            gt_classes
        ) != 1:
            continue

        image_path = str(
            Path(
                record[
                    "image_path"
                ]
            ).resolve()
        )

        scores = old_scores(
            record,
            "anomaly",
        )

        rows.append(
            {
                "split": (
                    split_name
                ),
                "image": record[
                    "image"
                ],
                "image_path": (
                    image_path
                ),
                "overlay_path": record.get(
                    "overlay_path",
                    "",
                ),
                "gt": int(
                    gt_classes[0]
                ),
                "seg": SEG_SCORES[
                    image_path
                ],
                "old_f": scores[
                    FOREIGN
                ],
                "old_n": scores[
                    BIRD
                ],
            }
        )

for record in all_normals:
    image_path = str(
        Path(
            record[
                "image_path"
            ]
        ).resolve()
    )

    scene_split = (
        scene_map[
            image_path
        ]
    )

    scores = old_scores(
        record,
        "normal",
    )

    rows.append(
        {
            "split": (
                "validation"
                if scene_split
                == "development"
                else "test"
            ),
            "image": record[
                "image"
            ],
            "image_path": (
                image_path
            ),
            "overlay_path": "",
            "gt": NORMAL,
            "seg": SEG_SCORES[
                image_path
            ],
            "old_f": scores[
                FOREIGN
            ],
            "old_n": scores[
                BIRD
            ],
        }
    )

model = YOLO(
    str(best_weight)
)

raw_names = model.names

name_items = (
    enumerate(
        raw_names
    )
    if isinstance(
        raw_names,
        list,
    )
    else raw_names.items()
)

class_mapping = {}

for class_id, name in name_items:
    normalized = (
        str(name)
        .lower()
        .replace(
            " ",
            "_",
        )
        .replace(
            "-",
            "_",
        )
    )

    if normalized == "foreign_object":
        class_mapping[
            int(class_id)
        ] = FOREIGN

    elif normalized == "bird_nest":
        class_mapping[
            int(class_id)
        ] = BIRD

if set(
    class_mapping.values()
) != {
    FOREIGN,
    BIRD,
}:
    raise RuntimeError(
        model.names
    )

cache_path = (
    OUT
    / "new_detector_scores.json"
)

score_cache = (
    read_json(
        cache_path
    )
    if cache_path.is_file()
    else {}
)

image_paths = sorted(
    {
        row[
            "image_path"
        ]
        for row in rows
    }
)

print()
print(
    "Stage 7C 新检测模型"
    f"系统级重新推理："
    f"{len(image_paths)}张"
)

for index, raw_path in enumerate(
    image_paths,
    start=1,
):
    if raw_path not in score_cache:
        result = model.predict(
            read_image(
                Path(
                    raw_path
                )
            ),
            imgsz=IMG,
            conf=0.01,
            iou=0.70,
            device=DEVICE,
            half=HALF,
            max_det=300,
            verbose=False,
        )[0]

        scores = {
            FOREIGN: 0.0,
            BIRD: 0.0,
        }

        if result.boxes is not None:
            confidences = (
                result.boxes.conf
                .detach()
                .cpu()
                .numpy()
            )

            classes = (
                result.boxes.cls
                .detach()
                .cpu()
                .numpy()
            )

            for confidence, class_id in zip(
                confidences,
                classes,
            ):
                class_id = int(
                    class_id
                )

                if class_id in class_mapping:
                    mapped_class = (
                        class_mapping[
                            class_id
                        ]
                    )

                    scores[
                        mapped_class
                    ] = max(
                        scores[
                            mapped_class
                        ],
                        float(
                            confidence
                        ),
                    )

        score_cache[
            raw_path
        ] = {
            "f": scores[
                FOREIGN
            ],
            "n": scores[
                BIRD
            ],
        }

        if index % 25 == 0:
            cache_path.write_text(
                json.dumps(
                    score_cache,
                    indent=2,
                ),
                encoding="utf-8",
            )

    if (
        index == 1
        or index % 25 == 0
        or index
        == len(image_paths)
    ):
        print(
            f"[{index:03d}/"
            f"{len(image_paths):03d}] "
            f"{Path(raw_path).name}"
        )

cache_path.write_text(
    json.dumps(
        score_cache,
        indent=2,
    ),
    encoding="utf-8",
)

for row in rows:
    row[
        "new_f"
    ] = float(
        score_cache[
            row[
                "image_path"
            ]
        ][
            "f"
        ]
    )

    row[
        "new_n"
    ] = float(
        score_cache[
            row[
                "image_path"
            ]
        ][
            "n"
        ]
    )


def decide(
    row,
    prefix,
    tau_foreign,
    tau_bird,
):
    scores = {
        BROKEN: (
            row[
                "seg"
            ]
            if row[
                "seg"
            ] >= TAU_B
            else 0.0
        ),
        FOREIGN: (
            row[
                prefix
                + "_f"
            ]
            if row[
                prefix
                + "_f"
            ] >= tau_foreign
            else 0.0
        ),
        BIRD: (
            row[
                prefix
                + "_n"
            ]
            if row[
                prefix
                + "_n"
            ] >= tau_bird
            else 0.0
        ),
    }

    prediction = max(
        scores,
        key=lambda class_id: (
            scores[
                class_id
            ],
            -class_id,
        ),
    )

    if scores[
        prediction
    ] <= 0.0:
        prediction = REVIEW

    return prediction


def evaluate(
    data,
    prefix,
    tau_foreign,
    tau_bird,
    method,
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
    correct_anomalies = 0
    accepted_errors = 0
    normal_count = 0

    false_alarms = {
        BROKEN: 0,
        FOREIGN: 0,
        BIRD: 0,
    }

    details = []

    for row in data:
        prediction = decide(
            row,
            prefix,
            tau_foreign,
            tau_bird,
        )

        gt_class = row[
            "gt"
        ]

        if gt_class == NORMAL:
            normal_count += 1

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
                    correct_anomalies += 1

                    correct[
                        gt_class
                    ] += 1

                else:
                    accepted_errors += 1

        details.append(
            {
                **row,
                "prediction": (
                    prediction
                ),
                "prediction_name": (
                    NAMES[
                        prediction
                    ]
                ),
                "method": method,
                "tau_foreign": (
                    tau_foreign
                ),
                "tau_bird": (
                    tau_bird
                ),
            }
        )

    anomaly_total = sum(
        support.values()
    )

    normal_false_alarms = sum(
        false_alarms.values()
    )

    recalls = {
        class_id: (
            correct[
                class_id
            ]
            / support[
                class_id
            ]
            if support[
                class_id
            ]
            else 0.0
        )
        for class_id in [
            BROKEN,
            FOREIGN,
            BIRD,
        ]
    }

    selective_accuracy = (
        correct_anomalies
        / accepted
        if accepted
        else 0.0
    )

    return {
        "method": method,
        "tau_broken": TAU_B,
        "tau_foreign": (
            tau_foreign
        ),
        "tau_bird": (
            tau_bird
        ),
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
            correct_anomalies
        ),
        "accepted_errors": (
            accepted_errors
        ),
        "anomaly_coverage": (
            accepted
            / anomaly_total
        ),
        "selective_accuracy": (
            selective_accuracy
        ),
        "selective_risk": (
            1.0
            - selective_accuracy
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
            normal_count
        ),
        "normal_false_alarms": (
            normal_false_alarms
        ),
        "normal_fpr": (
            normal_false_alarms
            / normal_count
        ),
        "normal_specificity": (
            1.0
            - normal_false_alarms
            / normal_count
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
            correct_anomalies
            + normal_count
            - normal_false_alarms
        )
        / (
            anomaly_total
            + normal_count
        ),
    }, details


validation_rows = [
    row
    for row in rows
    if row[
        "split"
    ] == "validation"
]

test_rows = [
    row
    for row in rows
    if row[
        "split"
    ] == "test"
]

old_validation, _ = evaluate(
    validation_rows,
    "old",
    BASE_F,
    BASE_N,
    "old_detector_baseline",
)

old_test, old_details = evaluate(
    test_rows,
    "old",
    BASE_F,
    BASE_N,
    "old_detector_baseline",
)

new_fixed_test, _ = evaluate(
    test_rows,
    "new",
    BASE_F,
    BASE_N,
    "new_detector_F025_N025",
)

grid_rows = []

for tau_foreign in GRID:
    for tau_bird in GRID:
        summary, _ = evaluate(
            validation_rows,
            "new",
            tau_foreign,
            tau_bird,
            "new_candidate",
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
            ] - 0.01
            and summary[
                "foreign_recall"
            ]
            >= old_validation[
                "foreign_recall"
            ] - 0.03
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

        grid_rows.append(
            summary
        )

write_csv(
    OUT
    / "validation_detector_threshold_grid.csv",
    grid_rows,
)

eligible = [
    row
    for row in grid_rows
    if row[
        "safe"
    ]
]

if not eligible:
    raise RuntimeError(
        "没有满足验证集安全约束的"
        "检测阈值。"
    )

eligible.sort(
    key=lambda row: (
        row[
            "normal_fpr"
        ],
        -row[
            "combined_automatic_accuracy"
        ],
        -row[
            "anomaly_coverage"
        ],
        -row[
            "macro_recall"
        ],
        row[
            "tau_foreign"
        ]
        + row[
            "tau_bird"
        ],
    )
)

selected = eligible[0]

new_test, new_details = evaluate(
    test_rows,
    "new",
    selected[
        "tau_foreign"
    ],
    selected[
        "tau_bird"
    ],
    "new_detector_val_selected",
)

comparison = [
    old_test,
    new_fixed_test,
    new_test,
]

write_csv(
    OUT
    / "test_system_comparison.csv",
    comparison,
)

write_csv(
    OUT
    / "new_selected_test_decisions.csv",
    new_details,
)

old_by_path = {
    row[
        "image_path"
    ]: row
    for row in old_details
}

new_by_path = {
    row[
        "image_path"
    ]: row
    for row in new_details
}

removed = []
remaining = []
neutralized = []
new_errors = []
lost = []

for image_path, new_row in (
    new_by_path.items()
):
    old_row = old_by_path[
        image_path
    ]

    gt_class = new_row[
        "gt"
    ]

    old_prediction = old_row[
        "prediction"
    ]

    new_prediction = new_row[
        "prediction"
    ]

    if gt_class == NORMAL:
        if (
            old_prediction
            != REVIEW
            and new_prediction
            == REVIEW
        ):
            removed.append(
                new_row
            )

        if new_prediction != REVIEW:
            remaining.append(
                new_row
            )

    else:
        if (
            old_prediction
            != REVIEW
            and old_prediction
            != gt_class
            and new_prediction
            == REVIEW
        ):
            neutralized.append(
                new_row
            )

        if (
            new_prediction
            != REVIEW
            and new_prediction
            != gt_class
        ):
            new_errors.append(
                new_row
            )

        if (
            old_prediction
            == gt_class
            and new_prediction
            != gt_class
        ):
            lost.append(
                new_row
            )


def montage(
    data,
    filename,
    title,
):
    if not data:
        return False

    cards = []

    for index, row in enumerate(
        data[:80],
        start=1,
    ):
        overlay = Path(
            row.get(
                "overlay_path",
                "",
            )
        )

        image_path = (
            overlay
            if overlay.is_file()
            else Path(
                row[
                    "image_path"
                ]
            )
        )

        image = read_image(
            image_path
        )

        height, width = (
            image.shape[:2]
        )

        scale = min(
            400 / width,
            260 / height,
        )

        new_width = max(
            1,
            round(
                width * scale
            ),
        )

        new_height = max(
            1,
            round(
                height * scale
            ),
        )

        resized = cv2.resize(
            image,
            (
                new_width,
                new_height,
            ),
        )

        card = np.full(
            (
                340,
                400,
                3,
            ),
            245,
            dtype=np.uint8,
        )

        x = (
            400
            - new_width
        ) // 2

        y = (
            260
            - new_height
        ) // 2

        card[
            y:y + new_height,
            x:x + new_width,
        ] = resized

        lines = [
            (
                f"{index:02d} "
                f"GT={NAMES[row['gt']]} "
                f"PRED={row['prediction_name']}"
            ),
            (
                f"B={row['seg']:.3f} "
                f"oldF={row['old_f']:.3f} "
                f"oldN={row['old_n']:.3f}"
            ),
            (
                f"newF={row['new_f']:.3f} "
                f"newN={row['new_n']:.3f}"
            ),
        ]

        for text, y_position in zip(
            lines,
            [
                282,
                306,
                330,
            ],
        ):
            cv2.putText(
                card,
                text,
                (
                    6,
                    y_position,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.39,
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

    columns = 4

    row_count = math.ceil(
        len(cards)
        / columns
    )

    canvas = np.full(
        (
            65
            + row_count
            * 340,
            columns
            * 400,
            3,
        ),
        255,
        dtype=np.uint8,
    )

    cv2.putText(
        canvas,
        title,
        (
            15,
            40,
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.80,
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

        canvas[
            65
            + row_index
            * 340:
            65
            + (
                row_index
                + 1
            )
            * 340,

            column_index
            * 400:
            (
                column_index
                + 1
            )
            * 400,
        ] = card

    save_image(
        OUT
        / filename,
        canvas,
    )

    return True


montage_status = {
    "removed": montage(
        removed,
        "test_detector_normal_false_alarms_removed_montage.jpg",
        "Stage 7C: detector false alarms removed",
    ),
    "remaining": montage(
        remaining,
        "test_remaining_normal_false_alarm_montage.jpg",
        "Stage 7C: remaining normal false alarms",
    ),
    "neutralized": montage(
        neutralized,
        "test_old_accepted_errors_neutralized_montage.jpg",
        "Stage 7C: old accepted errors neutralized",
    ),
    "new_errors": montage(
        new_errors,
        "test_new_accepted_errors_montage.jpg",
        "Stage 7C: new accepted errors",
    ),
    "lost": montage(
        lost,
        "test_anomalies_lost_montage.jpg",
        "Stage 7C: anomalies lost",
    ),
}

detector_metrics = {}

try:
    for model_name, weight in [
        (
            "old",
            OLD_W,
        ),
        (
            "new",
            best_weight,
        ),
    ]:
        metrics = YOLO(
            str(weight)
        ).val(
            data=str(
                eval_yaml
            ),
            split="test",
            imgsz=IMG,
            batch=8,
            conf=0.001,
            iou=0.70,
            device=DEVICE,
            half=HALF,
            plots=False,
            verbose=False,
            project=str(
                OUT
                / "detector_validation"
            ),
            name=model_name,
        )

        detector_metrics[
            model_name
        ] = {
            str(key): float(
                value
            )
            for key, value
            in metrics.results_dict.items()
        }

except Exception as error:
    detector_metrics[
        "warning"
    ] = str(error)

(
    OUT
    / "detector_validation_metrics.json"
).write_text(
    json.dumps(
        detector_metrics,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

report = {
    "seed": SEED,
    "old_detector_weight": str(
        OLD_W
    ),
    "new_detector_weight": str(
        best_weight
    ),
    "fixed_segmentation_weight": str(
        SEG_W
    ),
    "dataset_audit": (
        dataset_audit
    ),
    "old_validation": (
        old_validation
    ),
    "selected_new_validation": (
        selected
    ),
    "selected_thresholds": {
        "broken": TAU_B,
        "foreign": selected[
            "tau_foreign"
        ],
        "bird": selected[
            "tau_bird"
        ],
    },
    "test_comparison": (
        comparison
    ),
    "normal_false_alarms_removed": len(
        removed
    ),
    "remaining_normal_false_alarms": len(
        remaining
    ),
    "old_accepted_errors_neutralized": len(
        neutralized
    ),
    "new_accepted_errors": len(
        new_errors
    ),
    "anomalies_lost": len(
        lost
    ),
    "montages": (
        montage_status
    ),
    "detector_validation": (
        detector_metrics
    ),
}

(
    OUT
    / "stage7c_final_report.json"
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
    "Stage 7C 验证集选择出的检测阈值"
)
print("=" * 112)

print(
    f"B={TAU_B:.2f} | "
    f"F={selected['tau_foreign']:.3f} | "
    f"N={selected['tau_bird']:.3f}"
)

print(
    f"Val NormalFPR="
    f"{selected['normal_fpr']:.4f} | "
    f"Coverage="
    f"{selected['anomaly_coverage']:.4f} | "
    f"Rb="
    f"{selected['broken_recall']:.4f} | "
    f"Rf="
    f"{selected['foreign_recall']:.4f} | "
    f"Rn="
    f"{selected['bird_recall']:.4f} | "
    f"AcceptedErrors="
    f"{selected['accepted_errors']}"
)

print()
print("=" * 112)
print(
    "Stage 7C 场景级独立测试对比"
)
print("=" * 112)

for row in comparison:
    print(
        f"{row['method']:<28} | "
        f"F={row['tau_foreign']:.3f} "
        f"N={row['tau_bird']:.3f} | "
        f"FPR={row['normal_fpr']:.4f} "
        f"FP={row['normal_false_alarms']} | "
        f"Coverage="
        f"{row['anomaly_coverage']:.4f} | "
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
print("Stage 7C 变化统计")
print("=" * 112)

print(
    f"移除正常误报："
    f"{len(removed)}"
)

print(
    f"剩余正常误报："
    f"{len(remaining)}"
)

print(
    "旧自动接受错误转为复核："
    f"{len(neutralized)}"
)

print(
    f"新自动接受错误："
    f"{len(new_errors)}"
)

print(
    f"损失异常："
    f"{len(lost)}"
)

print()
print("需要查看的精确路径：")

for filename in [
    "test_detector_normal_false_alarms_removed_montage.jpg",
    "test_remaining_normal_false_alarm_montage.jpg",
    "test_old_accepted_errors_neutralized_montage.jpg",
    "test_new_accepted_errors_montage.jpg",
    "test_anomalies_lost_montage.jpg",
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
    f"新检测权重："
    f"{best_weight}"
)

print(
    f"最终报告："
    f"{OUT / 'stage7c_final_report.json'}"
)

print(
    f"结果目录：{OUT}"
)
