from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO


VERSION = "stage11d1e_fully_trained_unified_v1_20260809"

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

STAGE9B2B = RUNS / "stage9b2b_matched_seed_system_ablation_evaluation_v2"
STAGE11B1 = RUNS / "stage11b1_unified_3class_detector_baseline"
STAGE11B2 = RUNS / "stage11b2_paired_statistics_and_efficiency"
STAGE11D1 = RUNS / "stage11d1_external_unified_detector_comparison"

OUT = RUNS / "stage11d1e_fully_trained_unified_baselines"

DATA_YAML = STAGE11B1 / "dataset_unified_3class" / "data.yaml"
FIXED_MANIFEST = STAGE9B2B / "fixed_system_test_manifest.csv"
CONFUSION_COUNTS = STAGE9B2B / "confusion_counts_all_variants.csv"

STANDARD_A4_Y8 = (
    STAGE11B2 / "paper_ready_a4_vs_unified_accuracy_efficiency.csv"
)

SEEDS = [42, 43, 44]

DEVICE = os.getenv("DEVICE", "0")
WORKERS = int(os.getenv("WORKERS", "8"))

MAX_EPOCHS = int(os.getenv("MAX_EPOCHS", "120"))
PATIENCE = int(os.getenv("PATIENCE", "25"))
IMGSZ = int(os.getenv("IMGSZ", "960"))

YOLOV8_BATCH = int(os.getenv("YOLOV8_BATCH", "8"))
YOLO11_BATCH = int(os.getenv("YOLO11_BATCH", "8"))
RTDETR_BATCH = int(os.getenv("RTDETR_BATCH", "4"))

YOLOV8_EVAL_BATCH = int(os.getenv("YOLOV8_EVAL_BATCH", "8"))
YOLO11_EVAL_BATCH = int(os.getenv("YOLO11_EVAL_BATCH", "8"))
RTDETR_EVAL_BATCH = int(os.getenv("RTDETR_EVAL_BATCH", "1"))

PREDICT_CONF = float(os.getenv("PREDICT_CONF", "0.001"))
PREDICT_IOU = float(os.getenv("PREDICT_IOU", "0.70"))

TAU_B = float(os.getenv("TAU_B", "0.30"))
TAU_F = float(os.getenv("TAU_F", "0.25"))
TAU_N = float(os.getenv("TAU_N", "0.25"))

REUSE_EXISTING = int(os.getenv("REUSE_EXISTING", "1"))
DO_LEAKAGE_AUDIT = int(os.getenv("DO_LEAKAGE_AUDIT", "1"))
FORCE_RETRAIN = int(os.getenv("FORCE_RETRAIN", "0"))

YOLOV8_INIT = os.getenv(
    "YOLOV8_INIT",
    str(ROOT / "pretrained" / "yolov8m.pt"),
)
YOLO11_INIT = os.getenv("YOLO11_INIT", "yolo11m.pt")
RTDETR_INIT = os.getenv("RTDETR_INIT", "rtdetr-l.pt")

METHOD_SPECS = {
    "FullyTrained-YOLOv8m": {
        "init": YOLOV8_INIT,
        "train_batch": YOLOV8_BATCH,
        "eval_batch": YOLOV8_EVAL_BATCH,
        "recipe": "matched_yolov8m_recipe",
    },
    "FullyTrained-YOLO11m": {
        "init": YOLO11_INIT,
        "train_batch": YOLO11_BATCH,
        "eval_batch": YOLO11_EVAL_BATCH,
        "recipe": "architecture_native_auto",
    },
    "FullyTrained-RTDETR-L": {
        "init": RTDETR_INIT,
        "train_batch": RTDETR_BATCH,
        "eval_batch": RTDETR_EVAL_BATCH,
        "recipe": "architecture_native_auto",
    },
}

METHODS_RAW = os.getenv("METHODS", "all").strip()
if METHODS_RAW.lower() == "all":
    ACTIVE_METHODS = list(METHOD_SPECS.keys())
else:
    requested = [
        x.strip()
        for x in METHODS_RAW.split(",")
        if x.strip()
    ]
    unknown = [
        x for x in requested
        if x not in METHOD_SPECS
    ]
    if unknown:
        raise ValueError(
            "METHODS包含未知方法："
            f"{unknown}；可选={list(METHOD_SPECS)}"
        )
    ACTIVE_METHODS = requested

SYSTEM_METRICS = [
    "anomaly_coverage",
    "selective_accuracy",
    "accepted_errors",
    "broken_recall",
    "foreign_recall",
    "bird_recall",
    "macro_recall",
    "normal_fpr",
    "combined_automatic_accuracy",
]

IMAGE_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".webp", ".tif", ".tiff",
}


def require(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalize_class(value: Any) -> str:
    s = (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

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

        "review": "review",
    }

    return mapping.get(s, s)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)

    return h.hexdigest()


def gt_mapping() -> dict[str, str]:
    require(CONFUSION_COUNTS)
    frame = pd.read_csv(CONFUSION_COUNTS)

    mapping: dict[str, str] = {}

    for _, row in (
        frame[["gt", "gt_name"]]
        .drop_duplicates()
        .iterrows()
    ):
        key = str(row["gt"]).strip()
        value = normalize_class(row["gt_name"])

        if value not in {
            "broken",
            "foreign",
            "bird",
            "normal",
        }:
            raise RuntimeError(
                f"未知 gt_name={row['gt_name']}"
            )

        if key in mapping and mapping[key] != value:
            raise RuntimeError(
                f"gt={key} 存在冲突映射"
            )

        mapping[key] = value

    return mapping


def load_fixed() -> pd.DataFrame:
    require(FIXED_MANIFEST)

    frame = pd.read_csv(FIXED_MANIFEST).copy()

    if len(frame) != 201:
        raise RuntimeError(
            f"固定测试集应为201张，当前={len(frame)}"
        )

    mapping = gt_mapping()

    frame["gt_key"] = (
        frame["gt"]
        .astype(str)
        .str.strip()
    )
    frame["gt_name"] = (
        frame["gt_key"]
        .map(mapping)
    )

    if frame["gt_name"].isna().any():
        raise RuntimeError(
            "固定201存在无法映射GT"
        )

    missing = [
        p
        for p in frame["image_path"].astype(str)
        if not Path(p).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"固定201缺失{len(missing)}张图片"
        )

    counts = frame["gt_name"].value_counts().to_dict()

    if counts.get("normal", 0) != 115:
        raise RuntimeError(
            f"normal应为115张，当前={counts}"
        )

    anomaly_count = sum(
        counts.get(k, 0)
        for k in ["broken", "foreign", "bird"]
    )

    if anomaly_count != 86:
        raise RuntimeError(
            f"异常图应为86张，当前={counts}"
        )

    return frame


def dataset_root(
    data: dict[str, Any],
    data_yaml: Path,
) -> Path:
    raw = data.get("path")

    if raw is None:
        return data_yaml.parent.resolve()

    root = Path(str(raw))

    if not root.is_absolute():
        root = (
            data_yaml.parent / root
        ).resolve()

    return root


def resolve_dataset_entry(
    entry: Any,
    root: Path,
) -> list[Path]:
    if isinstance(entry, list):
        output: list[Path] = []

        for item in entry:
            output.extend(
                resolve_dataset_entry(
                    item,
                    root,
                )
            )

        return output

    path = Path(str(entry))

    if not path.is_absolute():
        path = (root / path).resolve()

    if path.is_dir():
        return sorted(
            p
            for p in path.rglob("*")
            if (
                p.is_file()
                and p.suffix.lower()
                in IMAGE_SUFFIXES
            )
        )

    if (
        path.is_file()
        and path.suffix.lower() == ".txt"
    ):
        images = []

        for line in (
            path.read_text(
                encoding="utf-8"
            ).splitlines()
        ):
            line = line.strip()

            if not line:
                continue

            image = Path(line)

            if not image.is_absolute():
                image = (
                    path.parent / image
                ).resolve()

            images.append(image)

        return images

    raise FileNotFoundError(path)


def leakage_audit(
    fixed: pd.DataFrame,
) -> dict[str, Any]:
    require(DATA_YAML)

    audit_path = (
        OUT / "dataset_fixed201_leakage_audit.json"
    )

    if (
        audit_path.is_file()
        and REUSE_EXISTING
    ):
        audit = json.loads(
            audit_path.read_text(
                encoding="utf-8"
            )
        )

        if int(
            audit.get(
                "exact_fixed201_overlap",
                -1,
            )
        ) == 0:
            print(
                "复用固定201泄漏审计："
                "exact overlap = 0"
            )
            return audit

    data = yaml.safe_load(
        DATA_YAML.read_text(
            encoding="utf-8"
        )
    ) or {}

    root = dataset_root(
        data,
        DATA_YAML,
    )

    fixed_hashes = {
        sha256_file(Path(p))
        for p
        in fixed["image_path"].astype(str)
    }

    split_info = {}
    overlap_paths = []

    for split in ["train", "val"]:
        if split not in data:
            raise RuntimeError(
                f"{DATA_YAML}缺少{split}"
            )

        images = resolve_dataset_entry(
            data[split],
            root,
        )

        missing = [
            str(p)
            for p in images
            if not p.is_file()
        ]

        if missing:
            raise FileNotFoundError(
                f"{split}缺失{len(missing)}张图片"
            )

        overlap = []

        for image in images:
            if sha256_file(image) in fixed_hashes:
                overlap.append(
                    str(image)
                )

        overlap_paths.extend(overlap)

        split_info[split] = {
            "images": len(images),
            "exact_fixed201_overlap": len(
                overlap
            ),
        }

    audit = {
        "version": VERSION,
        "data_yaml": str(DATA_YAML),
        "fixed201_images": len(fixed),
        "splits": split_info,
        "exact_fixed201_overlap": len(
            overlap_paths
        ),
        "overlap_paths": overlap_paths,
    }

    write_json(
        audit_path,
        audit,
    )

    if overlap_paths:
        raise RuntimeError(
            "统一训练数据与固定201存在"
            f"{len(overlap_paths)}个SHA256完全重叠，"
            "停止正式实验"
        )

    print(
        "泄漏审计通过："
        "Unified train/val 与 fixed201 "
        "SHA256 exact overlap = 0"
    )

    return audit


def method_dir(
    method: str,
    seed: int,
) -> Path:
    return (
        OUT
        / "training"
        / method
        / f"seed_{seed}"
        / method
    )


def best_weight(
    method: str,
    seed: int,
) -> Path:
    return (
        method_dir(
            method,
            seed,
        )
        / "weights"
        / "best.pt"
    )


def last_weight(
    method: str,
    seed: int,
) -> Path:
    return (
        method_dir(
            method,
            seed,
        )
        / "weights"
        / "last.pt"
    )


def results_csv(
    method: str,
    seed: int,
) -> Path:
    return (
        method_dir(
            method,
            seed,
        )
        / "results.csv"
    )


def checkpoint_state(
    path: Path,
) -> dict[str, Any]:
    state = {
        "exists": path.is_file(),
        "epoch": None,
        "optimizer_present": False,
        "finalized": False,
    }

    if not path.is_file():
        return state

    try:
        ckpt = torch.load(
            str(path),
            map_location="cpu",
        )

        if isinstance(ckpt, dict):
            epoch = ckpt.get("epoch")
            optimizer = ckpt.get(
                "optimizer"
            )

            state["epoch"] = (
                int(epoch)
                if epoch is not None
                else None
            )

            state[
                "optimizer_present"
            ] = optimizer is not None

            state["finalized"] = (
                optimizer is None
                and (
                    epoch is None
                    or int(epoch) == -1
                )
            )

    except Exception as exc:
        state["load_error"] = repr(exc)

    return state


def train_kwargs(
    method: str,
    seed: int,
) -> dict[str, Any]:
    spec = METHOD_SPECS[method]

    kwargs: dict[str, Any] = {
        "data": str(DATA_YAML),
        "epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "imgsz": IMGSZ,
        "batch": spec["train_batch"],
        "device": DEVICE,
        "workers": WORKERS,
        "seed": seed,
        "deterministic": True,
        "amp": True,
        "cache": False,
        "project": str(
            OUT
            / "training"
            / method
            / f"seed_{seed}"
        ),
        "name": method,
        "exist_ok": True,
        "plots": True,
        "verbose": True,
    }

    # YOLOv8m is deliberately given the same final-stage
    # detector recipe used by the proposed system's detector.
    if method == "FullyTrained-YOLOv8m":
        kwargs.update(
            {
                "optimizer": "AdamW",
                "lr0": 0.0002,
                "lrf": 0.1,
                "weight_decay": 0.0005,
                "warmup_epochs": 2.0,
                "mosaic": 0.2,
                "close_mosaic": 8,
                "mixup": 0.0,
                "copy_paste": 0.0,
                "fliplr": 0.5,
                "flipud": 0.0,
            }
        )

    # For YOLO11m and RT-DETR-L, keep the architecture-native
    # Ultralytics optimization recipe; only enlarge the training
    # ceiling/patience. This avoids forcing a YOLOv8-specific LR
    # schedule onto a different architecture.
    else:
        kwargs.update(
            {
                "optimizer": "auto",
            }
        )

    return kwargs


def train_one(
    method: str,
    seed: int,
) -> Path:
    spec = METHOD_SPECS[method]

    best = best_weight(
        method,
        seed,
    )
    last = last_weight(
        method,
        seed,
    )

    if FORCE_RETRAIN:
        print(
            f"FORCE_RETRAIN=1："
            f"{method} seed={seed}将重新训练"
        )
    elif REUSE_EXISTING:
        last_state = checkpoint_state(
            last
        )

        if (
            best.is_file()
            and last_state.get(
                "finalized",
                False,
            )
        ):
            print(
                f"复用完整模型："
                f"{method} seed={seed}"
            )
            return best.resolve()

        if (
            last.is_file()
            and last_state.get(
                "optimizer_present",
                False,
            )
            and last_state.get(
                "epoch"
            ) is not None
            and int(
                last_state["epoch"]
            ) >= 0
        ):
            print("\n" + "=" * 118)
            print(
                f"检测到中断训练："
                f"{method} seed={seed}"
            )
            print(
                f"checkpoint epoch="
                f"{last_state['epoch']}"
            )
            print(
                f"从last.pt继续：{last}"
            )
            print("=" * 118)

            clear_memory()

            model = YOLO(str(last))

            model.train(
                resume=True
            )

            del model
            clear_memory()

            require(best)

            final_state = checkpoint_state(
                last
            )

            if not final_state.get(
                "finalized",
                False,
            ):
                raise RuntimeError(
                    f"{method} seed={seed}"
                    "续训后checkpoint未finalize"
                )

            return best.resolve()

    set_seed(seed)
    clear_memory()

    print("\n" + "=" * 118)
    print(
        f"Fully-trained unified："
        f"{method} | seed={seed}"
    )
    print("=" * 118)
    print(
        f"init={spec['init']} | "
        f"imgsz={IMGSZ} | "
        f"batch={spec['train_batch']} | "
        f"max_epochs={MAX_EPOCHS} | "
        f"patience={PATIENCE} | "
        f"recipe={spec['recipe']}"
    )

    model = YOLO(
        spec["init"]
    )

    model.train(
        **train_kwargs(
            method,
            seed,
        )
    )

    del model
    clear_memory()

    require(best)

    return best.resolve()


def convergence_audit(
    method: str,
    seed: int,
) -> dict[str, Any]:
    path = results_csv(
        method,
        seed,
    )

    require(path)

    frame = pd.read_csv(path)
    frame.columns = [
        str(c).strip()
        for c in frame.columns
    ]

    actual_epochs = len(frame)

    metric_candidates = [
        "metrics/mAP50-95(B)",
        "metrics/mAP50(B)",
    ]

    metric = next(
        (
            c
            for c in metric_candidates
            if c in frame.columns
        ),
        None,
    )

    if metric is None:
        raise RuntimeError(
            f"{path}找不到检测mAP列"
        )

    values = pd.to_numeric(
        frame[metric],
        errors="coerce",
    )

    if not values.notna().any():
        raise RuntimeError(
            f"{path}的{metric}全为空"
        )

    best_index = values.idxmax()
    best_epoch = (
        int(
            frame.loc[
                best_index,
                "epoch",
            ]
        )
        + 1
    )

    best_metric = float(
        values.loc[
            best_index
        ]
    )

    final_metric = float(
        values.dropna().iloc[-1]
    )

    reached_cap = (
        actual_epochs >= MAX_EPOCHS
    )

    early_stopped = (
        actual_epochs < MAX_EPOCHS
    )

    distance_best_to_end = (
        actual_epochs
        - best_epoch
    )

    # If training actually reaches the hard cap and the best epoch
    # sits very close to that cap, we should not claim saturation.
    cap_limited_warning = bool(
        reached_cap
        and best_epoch
        >= max(
            1,
            MAX_EPOCHS - 10,
        )
    )

    return {
        "method": method,
        "seed": seed,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "actual_epochs": actual_epochs,
        "best_epoch": best_epoch,
        "best_metric_name": metric,
        "best_metric": best_metric,
        "final_metric": final_metric,
        "early_stopped": early_stopped,
        "reached_epoch_cap": reached_cap,
        "distance_best_epoch_to_training_end": (
            distance_best_to_end
        ),
        "cap_limited_warning": (
            cap_limited_warning
        ),
    }


def class_ids(
    model: YOLO,
) -> dict[str, int]:
    names = model.names

    if isinstance(names, list):
        names = {
            i: name
            for i, name
            in enumerate(names)
        }

    output: dict[str, int] = {}

    for cid, name in names.items():
        normalized = normalize_class(
            name
        )

        if normalized in {
            "broken",
            "foreign",
            "bird",
        }:
            output[normalized] = int(
                cid
            )

    if set(output) != {
        "broken",
        "foreign",
        "bird",
    }:
        raise RuntimeError(
            f"类别映射异常：{model.names}"
        )

    return output


def validation_metrics(
    method: str,
    seed: int,
    weight: Path,
) -> dict[str, Any]:
    cache = (
        OUT
        / "validation_cache"
        / method
        / f"seed_{seed}.json"
    )

    if (
        cache.is_file()
        and REUSE_EXISTING
    ):
        return json.loads(
            cache.read_text(
                encoding="utf-8"
            )
        )

    clear_memory()

    model = YOLO(
        str(weight)
    )

    metrics = model.val(
        data=str(DATA_YAML),
        imgsz=IMGSZ,
        batch=METHOD_SPECS[
            method
        ]["eval_batch"],
        device=DEVICE,
        conf=PREDICT_CONF,
        iou=PREDICT_IOU,
        plots=False,
        save_json=False,
        verbose=False,
    )

    names = metrics.names

    if isinstance(names, list):
        names = {
            i: name
            for i, name
            in enumerate(names)
        }

    box = metrics.box

    row: dict[str, Any] = {
        "method": method,
        "seed": seed,
        "val_precision": float(
            box.mp
        ),
        "val_recall": float(
            box.mr
        ),
        "val_map50": float(
            box.map50
        ),
        "val_map50_95": float(
            box.map
        ),
    }

    ap50 = getattr(
        box,
        "ap50",
        None,
    )
    maps = getattr(
        box,
        "maps",
        None,
    )

    if ap50 is not None:
        ap50 = np.asarray(
            ap50,
            dtype=float,
        )

    if maps is not None:
        maps = np.asarray(
            maps,
            dtype=float,
        )

    for cid, raw_name in names.items():
        name = normalize_class(
            raw_name
        )
        cid = int(cid)

        if name not in {
            "broken",
            "foreign",
            "bird",
        }:
            continue

        if (
            ap50 is not None
            and cid < len(ap50)
        ):
            row[
                f"{name}_map50"
            ] = float(
                ap50[cid]
            )

        if (
            maps is not None
            and cid < len(maps)
        ):
            row[
                f"{name}_map50_95"
            ] = float(
                maps[cid]
            )

    del model
    clear_memory()

    write_json(
        cache,
        row,
    )

    return row


def system_metrics(
    predictions: pd.DataFrame,
) -> dict[str, Any]:
    gt = predictions[
        "gt_name"
    ].to_numpy(
        dtype=object
    )
    pred = predictions[
        "prediction_name"
    ].to_numpy(
        dtype=object
    )

    normal = gt == "normal"
    anomaly = ~normal

    anomaly_images = int(
        anomaly.sum()
    )
    normal_images = int(
        normal.sum()
    )

    accepted = (
        anomaly
        & (pred != "review")
    )

    correct = (
        accepted
        & (pred == gt)
    )

    anomaly_accepted = int(
        accepted.sum()
    )
    anomaly_correct = int(
        correct.sum()
    )

    recalls = {}

    for cls in [
        "broken",
        "foreign",
        "bird",
    ]:
        mask = gt == cls

        recalls[cls] = float(
            np.mean(
                pred[mask] == cls
            )
        )

    normal_fp_mask = (
        normal
        & (pred != "review")
    )

    normal_fp = int(
        normal_fp_mask.sum()
    )

    accepted_errors = (
        anomaly_accepted
        - anomaly_correct
    )

    return {
        "anomaly_images": (
            anomaly_images
        ),
        "normal_images": (
            normal_images
        ),
        "anomaly_accepted": (
            anomaly_accepted
        ),
        "anomaly_reviewed": (
            anomaly_images
            - anomaly_accepted
        ),
        "anomaly_correct": (
            anomaly_correct
        ),
        "accepted_errors": (
            accepted_errors
        ),
        "anomaly_coverage": (
            anomaly_accepted
            / anomaly_images
        ),
        "selective_accuracy": (
            anomaly_correct
            / anomaly_accepted
            if anomaly_accepted
            else math.nan
        ),
        "selective_risk": (
            accepted_errors
            / anomaly_accepted
            if anomaly_accepted
            else math.nan
        ),
        "broken_recall": (
            recalls["broken"]
        ),
        "foreign_recall": (
            recalls["foreign"]
        ),
        "bird_recall": (
            recalls["bird"]
        ),
        "macro_recall": float(
            np.mean(
                list(
                    recalls.values()
                )
            )
        ),
        "normal_false_alarms": (
            normal_fp
        ),
        "normal_fpr": (
            normal_fp
            / normal_images
        ),
        "false_broken": int(
            np.sum(
                normal_fp_mask
                & (pred == "broken")
            )
        ),
        "false_foreign": int(
            np.sum(
                normal_fp_mask
                & (pred == "foreign")
            )
        ),
        "false_bird": int(
            np.sum(
                normal_fp_mask
                & (pred == "bird")
            )
        ),
        "combined_automatic_accuracy": (
            anomaly_correct
            + (
                normal_images
                - normal_fp
            )
        )
        / (
            anomaly_images
            + normal_images
        ),
    }


def fixed_prediction_cache(
    method: str,
    seed: int,
) -> Path:
    return (
        OUT
        / "fixed201_cache"
        / method
        / f"seed_{seed}.csv"
    )


def infer_fixed201(
    method: str,
    seed: int,
    weight: Path,
    fixed: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    dict[str, Any],
]:
    cache = fixed_prediction_cache(
        method,
        seed,
    )
    metrics_cache = (
        cache.parent
        / f"seed_{seed}_metrics.json"
    )

    if (
        cache.is_file()
        and metrics_cache.is_file()
        and REUSE_EXISTING
    ):
        frame = pd.read_csv(
            cache
        )

        if len(frame) == 201:
            metrics = json.loads(
                metrics_cache.read_text(
                    encoding="utf-8"
                )
            )

            print(
                f"复用fixed201："
                f"{method} seed={seed}"
            )

            return frame, metrics

    clear_memory()

    model = YOLO(
        str(weight)
    )
    ids = class_ids(
        model
    )

    image_paths = (
        fixed["image_path"]
        .astype(str)
        .tolist()
    )

    results = model.predict(
        source=image_paths,
        imgsz=IMGSZ,
        batch=METHOD_SPECS[
            method
        ]["eval_batch"],
        conf=PREDICT_CONF,
        iou=PREDICT_IOU,
        device=DEVICE,
        half=True,
        save=False,
        verbose=False,
        stream=True,
    )

    rows = []

    for idx, result in enumerate(
        results
    ):
        scores = {
            "broken": 0.0,
            "foreign": 0.0,
            "bird": 0.0,
        }

        boxes = result.boxes

        if (
            boxes is not None
            and len(boxes)
        ):
            conf = (
                boxes.conf
                .detach()
                .float()
                .cpu()
                .numpy()
            )
            cls = (
                boxes.cls
                .detach()
                .long()
                .cpu()
                .numpy()
            )

            for name, cid in ids.items():
                mask = cls == cid

                if mask.any():
                    scores[name] = float(
                        conf[mask].max()
                    )

        thresholds = {
            "broken": TAU_B,
            "foreign": TAU_F,
            "bird": TAU_N,
        }

        eligible = [
            name
            for name
            in [
                "broken",
                "foreign",
                "bird",
            ]
            if (
                scores[name]
                >= thresholds[name]
            )
        ]

        prediction = (
            max(
                eligible,
                key=lambda name:
                scores[name],
            )
            if eligible
            else "review"
        )

        rows.append(
            {
                "method": method,
                "seed": seed,
                "image": (
                    fixed.iloc[
                        idx
                    ]["image"]
                ),
                "image_path": (
                    fixed.iloc[
                        idx
                    ]["image_path"]
                ),
                "type": (
                    fixed.iloc[
                        idx
                    ]["type"]
                ),
                "gt": (
                    fixed.iloc[
                        idx
                    ]["gt"]
                ),
                "gt_name": (
                    fixed.iloc[
                        idx
                    ]["gt_name"]
                ),
                "prediction_name": (
                    prediction
                ),
                "broken_score": (
                    scores["broken"]
                ),
                "foreign_score": (
                    scores["foreign"]
                ),
                "bird_score": (
                    scores["bird"]
                ),
            }
        )

    del model
    clear_memory()

    frame = pd.DataFrame(
        rows
    )

    if len(frame) != 201:
        raise RuntimeError(
            f"{method} seed={seed}"
            f"fixed201数量={len(frame)}"
        )

    metrics = system_metrics(
        frame
    )

    metrics.update(
        {
            "method": method,
            "seed": seed,
        }
    )

    cache.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame.to_csv(
        cache,
        index=False,
        encoding="utf-8-sig",
    )

    write_json(
        metrics_cache,
        metrics,
    )

    return frame, metrics


def aggregate_mean_std(
    frame: pd.DataFrame,
    group_col: str,
    metric_columns: list[str],
) -> pd.DataFrame:
    rows = []

    for method, group in frame.groupby(
        group_col
    ):
        row: dict[str, Any] = {
            group_col: method,
            "n_seeds": int(
                group["seed"].nunique()
            ),
        }

        for metric in metric_columns:
            if metric not in group.columns:
                continue

            values = pd.to_numeric(
                group[metric],
                errors="coerce",
            )

            row[
                f"{metric}_mean"
            ] = float(
                values.mean()
            )
            row[
                f"{metric}_std"
            ] = float(
                values.std(
                    ddof=1
                )
            )

        rows.append(row)

    return pd.DataFrame(
        rows
    )


def old_external_summary() -> Path | None:
    candidates = [
        STAGE11D1
        / "external_unified_summary_mean_std_v3.csv",

        STAGE11D1
        / "external_unified_summary_mean_std_v2.csv",

        STAGE11D1
        / "external_unified_summary_mean_std.csv",
    ]

    for path in candidates:
        if path.is_file():
            return path

    return None


def build_standard_vs_full(
    full_summary: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    # Standard A4 + Unified YOLOv8m reference.
    if STANDARD_A4_Y8.is_file():
        reference = pd.read_csv(
            STANDARD_A4_Y8
        )

        for _, r in reference.iterrows():
            method = str(
                r.get(
                    "method",
                    "",
                )
            )

            if method not in {
                "A4",
                "Unified-YOLOv8m-3class",
            }:
                continue

            rows.append(
                {
                    "training_regime": (
                        "proposed"
                        if method == "A4"
                        else "standard_25ep"
                    ),
                    "method": method,
                    "anomaly_coverage_mean": r.get(
                        "coverage_mean"
                    ),
                    "selective_accuracy_mean": r.get(
                        "selective_accuracy_mean"
                    ),
                    "accepted_errors_mean": r.get(
                        "accepted_errors_mean"
                    ),
                    "broken_recall_mean": r.get(
                        "broken_recall_mean"
                    ),
                    "foreign_recall_mean": r.get(
                        "foreign_recall_mean"
                    ),
                    "bird_recall_mean": r.get(
                        "bird_recall_mean"
                    ),
                    "normal_fpr_mean": r.get(
                        "normal_fpr_mean"
                    ),
                    "combined_automatic_accuracy_mean": r.get(
                        "combined_accuracy_mean"
                    ),
                }
            )

    # Standard 25-epoch YOLO11m / RT-DETR-L.
    external = old_external_summary()

    if external is not None:
        old = pd.read_csv(
            external
        )

        for _, r in old.iterrows():
            method = str(
                r.get(
                    "method",
                    "",
                )
            )

            if method not in {
                "YOLO11m_3class",
                "RTDETR_L_3class",
            }:
                continue

            rows.append(
                {
                    "training_regime": "standard_25ep",
                    "method": method,
                    "anomaly_coverage_mean": r.get(
                        "anomaly_coverage_mean"
                    ),
                    "selective_accuracy_mean": r.get(
                        "selective_accuracy_mean"
                    ),
                    "accepted_errors_mean": r.get(
                        "accepted_errors_mean"
                    ),
                    "broken_recall_mean": r.get(
                        "broken_recall_mean"
                    ),
                    "foreign_recall_mean": r.get(
                        "foreign_recall_mean"
                    ),
                    "bird_recall_mean": r.get(
                        "bird_recall_mean"
                    ),
                    "normal_fpr_mean": r.get(
                        "normal_fpr_mean"
                    ),
                    "combined_automatic_accuracy_mean": r.get(
                        "combined_automatic_accuracy_mean"
                    ),
                }
            )

    # Fully-trained versions.
    for _, r in full_summary.iterrows():
        rows.append(
            {
                "training_regime": "fully_trained",
                "method": r["method"],
                "anomaly_coverage_mean": r.get(
                    "anomaly_coverage_mean"
                ),
                "selective_accuracy_mean": r.get(
                    "selective_accuracy_mean"
                ),
                "accepted_errors_mean": r.get(
                    "accepted_errors_mean"
                ),
                "broken_recall_mean": r.get(
                    "broken_recall_mean"
                ),
                "foreign_recall_mean": r.get(
                    "foreign_recall_mean"
                ),
                "bird_recall_mean": r.get(
                    "bird_recall_mean"
                ),
                "normal_fpr_mean": r.get(
                    "normal_fpr_mean"
                ),
                "combined_automatic_accuracy_mean": r.get(
                    "combined_automatic_accuracy_mean"
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


def main() -> None:
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    require(DATA_YAML)
    fixed = load_fixed()

    print("=" * 118)
    print(
        "Stage 11D-1E：Fully-trained / "
        "convergence-saturated unified baselines"
    )
    print("=" * 118)
    print(f"version={VERSION}")
    print(f"data={DATA_YAML}")
    print(f"active_methods={ACTIVE_METHODS}")
    print(
        f"max_epochs={MAX_EPOCHS} | "
        f"patience={PATIENCE} | "
        f"imgsz={IMGSZ}"
    )
    print(
        "固定201只用于最终评价；"
        "不参与训练、early stopping、"
        "模型选择或阈值调整。"
    )

    if DO_LEAKAGE_AUDIT:
        audit = leakage_audit(
            fixed
        )
    else:
        audit = {
            "skipped": True,
        }

    convergence_rows = []
    val_rows = []
    fixed_metric_rows = []
    fixed_prediction_frames = []
    weight_rows = []

    for method in ACTIVE_METHODS:
        for seed in SEEDS:
            print("\n" + "#" * 118)
            print(
                f"{method} | seed={seed}"
            )
            print("#" * 118)

            weight = train_one(
                method,
                seed,
            )

            convergence = convergence_audit(
                method,
                seed,
            )
            convergence_rows.append(
                convergence
            )

            print(
                "Convergence | "
                f"actual={convergence['actual_epochs']} | "
                f"best={convergence['best_epoch']} | "
                f"early_stop={convergence['early_stopped']} | "
                f"cap_warning={convergence['cap_limited_warning']}"
            )

            val = validation_metrics(
                method,
                seed,
                weight,
            )
            val_rows.append(
                val
            )

            print(
                "Validation | "
                f"mAP50={val['val_map50']:.6f} | "
                f"mAP50-95={val['val_map50_95']:.6f} | "
                f"broken50={val.get('broken_map50', math.nan):.6f} | "
                f"broken95={val.get('broken_map50_95', math.nan):.6f}"
            )

            pred, metrics = infer_fixed201(
                method,
                seed,
                weight,
                fixed,
            )

            fixed_prediction_frames.append(
                pred
            )
            fixed_metric_rows.append(
                metrics
            )

            print(
                "Fixed201 | "
                f"Coverage={metrics['anomaly_coverage']:.6f} | "
                f"SelAcc={metrics['selective_accuracy']:.6f} | "
                f"Errors={metrics['accepted_errors']} | "
                f"Rb={metrics['broken_recall']:.6f} | "
                f"Rf={metrics['foreign_recall']:.6f} | "
                f"Rn={metrics['bird_recall']:.6f} | "
                f"FPR={metrics['normal_fpr']:.6f} | "
                f"Combined={metrics['combined_automatic_accuracy']:.6f}"
            )

            weight_rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "weight": str(
                        weight
                    ),
                    "init": METHOD_SPECS[
                        method
                    ]["init"],
                    "recipe": METHOD_SPECS[
                        method
                    ]["recipe"],
                    "max_epochs": (
                        MAX_EPOCHS
                    ),
                    "patience": (
                        PATIENCE
                    ),
                    "imgsz": IMGSZ,
                    "train_batch": (
                        METHOD_SPECS[
                            method
                        ]["train_batch"]
                    ),
                }
            )

            # Incremental safety save.
            pd.DataFrame(
                convergence_rows
            ).to_csv(
                OUT
                / "convergence_audit_partial.csv",
                index=False,
                encoding="utf-8-sig",
            )

            pd.DataFrame(
                val_rows
            ).to_csv(
                OUT
                / "validation_metrics_partial.csv",
                index=False,
                encoding="utf-8-sig",
            )

            pd.DataFrame(
                fixed_metric_rows
            ).to_csv(
                OUT
                / "fixed201_metrics_partial.csv",
                index=False,
                encoding="utf-8-sig",
            )

    convergence_df = pd.DataFrame(
        convergence_rows
    ).sort_values(
        ["method", "seed"]
    )

    val_df = pd.DataFrame(
        val_rows
    ).sort_values(
        ["method", "seed"]
    )

    fixed_df = pd.DataFrame(
        fixed_metric_rows
    ).sort_values(
        ["method", "seed"]
    )

    predictions_df = pd.concat(
        fixed_prediction_frames,
        ignore_index=True,
    )

    weights_df = pd.DataFrame(
        weight_rows
    ).sort_values(
        ["method", "seed"]
    )

    convergence_df.to_csv(
        OUT / "convergence_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    val_df.to_csv(
        OUT
        / "threshold_free_validation_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    fixed_df.to_csv(
        OUT
        / "fixed201_system_metrics_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    predictions_df.to_csv(
        OUT
        / "fixed201_predictions_all_models_all_seeds.csv",
        index=False,
        encoding="utf-8-sig",
    )

    weights_df.to_csv(
        OUT / "weight_manifest.csv",
        index=False,
        encoding="utf-8-sig",
    )

    val_metric_cols = [
        c
        for c in val_df.columns
        if c not in {
            "method",
            "seed",
        }
    ]

    val_summary = aggregate_mean_std(
        val_df,
        "method",
        val_metric_cols,
    )

    fixed_summary = aggregate_mean_std(
        fixed_df,
        "method",
        SYSTEM_METRICS,
    )

    val_summary.to_csv(
        OUT
        / "threshold_free_validation_summary_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    fixed_summary.to_csv(
        OUT
        / "fixed201_system_summary_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    standard_vs_full = build_standard_vs_full(
        fixed_summary
    )

    standard_vs_full.to_csv(
        OUT
        / "paper_ready_standard_vs_fully_trained_unified.csv",
        index=False,
        encoding="utf-8-sig",
    )

    cap_warnings = convergence_df[
        convergence_df[
            "cap_limited_warning"
        ].astype(bool)
    ]

    summary = {
        "version": VERSION,
        "data_yaml": str(DATA_YAML),
        "fixed201": {
            "images": 201,
            "anomaly": 86,
            "normal": 115,
            "used_for_training": False,
            "used_for_early_stopping": False,
            "used_for_threshold_selection": False,
        },
        "training_protocol": {
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "imgsz": IMGSZ,
            "seeds": SEEDS,
            "selection": "validation best.pt",
            "goal": (
                "rule out premature 25-epoch termination "
                "of standard unified baselines"
            ),
        },
        "leakage_audit": audit,
        "cap_limited_warnings": (
            cap_warnings[
                [
                    "method",
                    "seed",
                    "actual_epochs",
                    "best_epoch",
                ]
            ].to_dict(
                orient="records"
            )
        ),
        "interpretation_rule": (
            "If any method reaches the 120-epoch cap "
            "and its best epoch lies within the last 10 epochs, "
            "do not claim convergence saturation; extend that "
            "method's cap before final paper conclusions."
        ),
    }

    write_json(
        OUT / "stage11d1e_summary.json",
        summary,
    )

    print("\n" + "=" * 118)
    print(
        "Stage 11D-1E：Convergence audit"
    )
    print("=" * 118)
    print(
        convergence_df[
            [
                "method",
                "seed",
                "actual_epochs",
                "best_epoch",
                "early_stopped",
                "reached_epoch_cap",
                "cap_limited_warning",
            ]
        ].to_string(
            index=False
        )
    )

    print("\n" + "=" * 118)
    print(
        "Threshold-free validation summary"
    )
    print("=" * 118)
    print(
        val_summary.to_string(
            index=False
        )
    )

    print("\n" + "=" * 118)
    print(
        "Fully-trained fixed201 summary"
    )
    print("=" * 118)
    print(
        fixed_summary.to_string(
            index=False
        )
    )

    print("\n" + "=" * 118)
    print(
        "Standard vs Fully-trained comparison"
    )
    print("=" * 118)
    print(
        standard_vs_full.to_string(
            index=False
        )
    )

    if len(cap_warnings):
        print("\n⚠️ 发现cap-limited模型：")
        print(
            cap_warnings[
                [
                    "method",
                    "seed",
                    "actual_epochs",
                    "best_epoch",
                ]
            ].to_string(
                index=False
            )
        )
        print(
            "这些模型暂时不能写成"
            "'fully convergence-saturated'，"
            "需要继续延长训练上限。"
        )
    else:
        print(
            "\n✅ 未发现best epoch贴近硬上限的"
            "cap-limited警告。"
        )

    print(
        "\n结果目录：",
        OUT,
    )


if __name__ == "__main__":
    main()
