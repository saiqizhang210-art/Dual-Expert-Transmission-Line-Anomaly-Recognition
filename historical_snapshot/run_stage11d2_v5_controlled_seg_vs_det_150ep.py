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


VERSION = "stage11d2_v5_controlled_seg_vs_det_150ep_20260810"

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

STAGE7C = RUNS / "stage7c_3seed_leakage_free_v3"
STAGE9B2B = RUNS / "stage9b2b_matched_seed_system_ablation_evaluation_v2"

OUT = RUNS / "stage11d2_v5_controlled_seg_vs_det_150ep"

SOURCE_SEG_YAML = (
    STAGE7C
    / "clean_datasets"
    / "segmentation"
    / "data.yaml"
)

WEIGHT_MANIFEST = (
    STAGE9B2B
    / "matched_seed_weight_manifest.csv"
)

FIXED_MANIFEST = (
    STAGE9B2B
    / "fixed_system_test_manifest.csv"
)

CONFUSION_COUNTS = (
    STAGE9B2B
    / "confusion_counts_all_variants.csv"
)

SEEDS = [42, 43, 44]

DEVICE = os.getenv("DEVICE", "0")
WORKERS = int(os.getenv("WORKERS", "8"))

MAX_EPOCHS = int(os.getenv("MAX_EPOCHS", "150"))
PATIENCE = int(os.getenv("PATIENCE", "35"))
BROKEN_IMGSZ = int(os.getenv("BROKEN_IMGSZ", "640"))
BROKEN_BATCH = int(os.getenv("BROKEN_BATCH", "8"))

FB_IMGSZ = int(os.getenv("FB_IMGSZ", "960"))
FB_EVAL_BATCH = int(os.getenv("FB_EVAL_BATCH", "8"))

PREDICT_CONF = float(os.getenv("PREDICT_CONF", "0.001"))
PREDICT_IOU = float(os.getenv("PREDICT_IOU", "0.70"))

TAU_B = float(os.getenv("TAU_B", "0.30"))
TAU_F = float(os.getenv("TAU_F", "0.25"))
TAU_N = float(os.getenv("TAU_N", "0.25"))

REUSE_EXISTING = int(os.getenv("REUSE_EXISTING", "1"))
FORCE_RETRAIN = int(os.getenv("FORCE_RETRAIN", "0"))

BOOTSTRAP_REPS = int(os.getenv("BOOTSTRAP_REPS", "20000"))
SIGNFLIP_REPS = int(os.getenv("SIGNFLIP_REPS", "20000"))
STATS_SEED = int(os.getenv("STATS_SEED", "20260810"))

SEG_INIT = os.getenv(
    "SEG_INIT",
    str(ROOT / "pretrained" / "yolov8s-seg.pt"),
)

DET_INIT = os.getenv(
    "DET_INIT",
    str(ROOT / "pretrained" / "yolov8s.pt"),
)

CONTROLLED_SYSTEMS = {
    "Controlled-Seg+FBD": "seg",
    "Controlled-Det+FBD": "det",
}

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
                f"未知gt_name={row['gt_name']}"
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
            f"固定201缺失{len(missing)}张"
        )

    counts = frame["gt_name"].value_counts().to_dict()

    if counts.get("normal", 0) != 115:
        raise RuntimeError(
            f"normal应为115张，当前={counts}"
        )

    if sum(
        counts.get(k, 0)
        for k in ["broken", "foreign", "bird"]
    ) != 86:
        raise RuntimeError(
            f"异常图应为86张，当前={counts}"
        )

    return frame


def load_weights() -> pd.DataFrame:
    require(WEIGHT_MANIFEST)

    frame = pd.read_csv(WEIGHT_MANIFEST).copy()

    needed = {
        "seed",
        "baseline_det",
    }

    if not needed.issubset(
        frame.columns
    ):
        raise RuntimeError(
            "weight manifest缺少列："
            f"{needed - set(frame.columns)}"
        )

    frame["seed"] = frame[
        "seed"
    ].astype(int)

    for seed in SEEDS:
        if len(
            frame[
                frame["seed"].eq(seed)
            ]
        ) != 1:
            raise RuntimeError(
                f"seed={seed}权重清单不是唯一行"
            )

    return frame


def baseline_fb_weight(
    weights: pd.DataFrame,
    seed: int,
) -> Path:
    row = weights[
        weights["seed"].eq(seed)
    ].iloc[0]

    path = Path(
        str(
            row["baseline_det"]
        )
    ).resolve()

    require(path)

    return path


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
            data_yaml.parent
            / root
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
        path = (
            root / path
        ).resolve()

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

        for raw in (
            path.read_text(
                encoding="utf-8"
            ).splitlines()
        ):
            raw = raw.strip()

            if not raw:
                continue

            image = Path(raw)

            if not image.is_absolute():
                image = (
                    path.parent
                    / image
                ).resolve()

            images.append(image)

        return images

    raise FileNotFoundError(path)


def source_dataset() -> tuple[
    dict[str, Any],
    Path,
]:
    require(SOURCE_SEG_YAML)

    data = yaml.safe_load(
        SOURCE_SEG_YAML.read_text(
            encoding="utf-8"
        )
    ) or {}

    root = dataset_root(
        data,
        SOURCE_SEG_YAML,
    )

    return data, root


def infer_label_path(
    image: Path,
) -> Path:
    parts = list(
        image.parts
    )

    if "images" in parts:
        idx = (
            len(parts)
            - 1
            - parts[::-1].index(
                "images"
            )
        )

        parts[idx] = "labels"

        return Path(
            *parts
        ).with_suffix(
            ".txt"
        )

    candidates = [
        (
            image.parent.parent
            / "labels"
            / f"{image.stem}.txt"
        ),
        (
            image.parent
            / "labels"
            / f"{image.stem}.txt"
        ),
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise RuntimeError(
        f"无法推断label路径：{image}"
    )


def seg_line_to_bbox(
    line: str,
) -> str:
    tokens = line.strip().split()

    if not tokens:
        return ""

    values = [
        float(x)
        for x in tokens[1:]
    ]

    # Already bbox format.
    if len(values) == 4:
        x, y, w, h = values

        return (
            f"0 {x:.8f} {y:.8f} "
            f"{w:.8f} {h:.8f}"
        )

    if (
        len(values) < 6
        or len(values) % 2 != 0
    ):
        raise RuntimeError(
            "无法转换segmentation label："
            f"{line[:160]}"
        )

    xs = np.asarray(
        values[0::2],
        dtype=float,
    )
    ys = np.asarray(
        values[1::2],
        dtype=float,
    )

    x1 = float(
        np.clip(
            xs.min(),
            0.0,
            1.0,
        )
    )
    x2 = float(
        np.clip(
            xs.max(),
            0.0,
            1.0,
        )
    )
    y1 = float(
        np.clip(
            ys.min(),
            0.0,
            1.0,
        )
    )
    y2 = float(
        np.clip(
            ys.max(),
            0.0,
            1.0,
        )
    )

    x = (
        x1 + x2
    ) / 2.0
    y = (
        y1 + y2
    ) / 2.0
    w = max(
        0.0,
        x2 - x1,
    )
    h = max(
        0.0,
        y2 - y1,
    )

    return (
        f"0 {x:.8f} {y:.8f} "
        f"{w:.8f} {h:.8f}"
    )


def build_controlled_det_dataset(
    fixed: pd.DataFrame,
) -> tuple[
    Path,
    dict[str, Any],
]:
    output = (
        OUT
        / "controlled_broken_det_dataset"
    )

    output_yaml = (
        output
        / "data.yaml"
    )

    audit_path = (
        output
        / "dataset_audit.json"
    )

    if (
        output_yaml.is_file()
        and audit_path.is_file()
        and REUSE_EXISTING
    ):
        audit = json.loads(
            audit_path.read_text(
                encoding="utf-8"
            )
        )

        if (
            int(
                audit.get(
                    "fixed201_exact_overlap",
                    -1,
                )
            )
            == 0
        ):
            print(
                "复用controlled DET数据集，"
                "固定201 exact overlap=0"
            )
            return (
                output_yaml,
                audit,
            )

    source, root = source_dataset()

    fixed_hashes = {
        sha256_file(
            Path(p)
        )
        for p
        in fixed["image_path"].astype(str)
    }

    audit: dict[str, Any] = {
        "source_seg_yaml": (
            str(SOURCE_SEG_YAML)
        ),
        "splits": {},
        "fixed201_exact_overlap": 0,
        "overlap_paths": [],
    }

    for split in [
        "train",
        "val",
    ]:
        if split not in source:
            raise RuntimeError(
                f"{SOURCE_SEG_YAML}缺少{split}"
            )

        images = resolve_dataset_entry(
            source[split],
            root,
        )

        image_dir = (
            output
            / "images"
            / split
        )
        label_dir = (
            output
            / "labels"
            / split
        )

        image_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        label_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        positives = 0
        negatives = 0
        instances = 0
        overlap = 0

        for image in images:
            require(image)

            digest = sha256_file(
                image
            )

            if digest in fixed_hashes:
                overlap += 1
                audit[
                    "overlap_paths"
                ].append(
                    str(image)
                )

            unique_prefix = (
                hashlib.sha1(
                    str(image).encode(
                        "utf-8"
                    )
                )
                .hexdigest()[:10]
            )

            image_name = (
                f"{unique_prefix}_"
                f"{image.name}"
            )

            destination_image = (
                image_dir
                / image_name
            )

            if not destination_image.exists():
                destination_image.symlink_to(
                    image
                )

            source_label = infer_label_path(
                image
            )

            destination_label = (
                label_dir
                / (
                    Path(
                        image_name
                    ).stem
                    + ".txt"
                )
            )

            converted = []

            if source_label.is_file():
                for raw in (
                    source_label.read_text(
                        encoding="utf-8"
                    ).splitlines()
                ):
                    raw = raw.strip()

                    if raw:
                        converted.append(
                            seg_line_to_bbox(
                                raw
                            )
                        )

            destination_label.write_text(
                "\n".join(
                    converted
                )
                + (
                    "\n"
                    if converted
                    else ""
                ),
                encoding="utf-8",
            )

            if converted:
                positives += 1
                instances += len(
                    converted
                )
            else:
                negatives += 1

        audit["splits"][split] = {
            "images": len(images),
            "positive_images": positives,
            "negative_images": negatives,
            "instances": instances,
            "fixed201_exact_overlap": overlap,
        }

        audit[
            "fixed201_exact_overlap"
        ] += overlap

    write_json(
        audit_path,
        audit,
    )

    if audit[
        "fixed201_exact_overlap"
    ] > 0:
        raise RuntimeError(
            "controlled broken数据与fixed201"
            f"存在{audit['fixed201_exact_overlap']}"
            "个SHA256完全重叠，停止实验"
        )

    yaml_payload = {
        "path": str(output),
        "train": "images/train",
        "val": "images/val",
        "names": {
            0: "broken",
        },
    }

    output_yaml.write_text(
        yaml.safe_dump(
            yaml_payload,
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    return (
        output_yaml,
        audit,
    )


def branch_method_dir(
    task: str,
    seed: int,
) -> Path:
    name = (
        "controlled_yolov8s_seg"
        if task == "seg"
        else "controlled_yolov8s_det"
    )

    return (
        OUT
        / "training"
        / task
        / f"seed_{seed}"
        / name
    )


def branch_best(
    task: str,
    seed: int,
) -> Path:
    return (
        branch_method_dir(
            task,
            seed,
        )
        / "weights"
        / "best.pt"
    )


def branch_last(
    task: str,
    seed: int,
) -> Path:
    return (
        branch_method_dir(
            task,
            seed,
        )
        / "weights"
        / "last.pt"
    )


def branch_results(
    task: str,
    seed: int,
) -> Path:
    return (
        branch_method_dir(
            task,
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
        checkpoint = torch.load(
            str(path),
            map_location="cpu",
        )

        if isinstance(
            checkpoint,
            dict,
        ):
            epoch = checkpoint.get(
                "epoch"
            )
            optimizer = checkpoint.get(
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
        state[
            "load_error"
        ] = repr(exc)

    return state


def common_train_kwargs(
    task: str,
    seed: int,
    data_yaml: Path,
) -> dict[str, Any]:
    name = (
        "controlled_yolov8s_seg"
        if task == "seg"
        else "controlled_yolov8s_det"
    )

    return {
        "data": str(data_yaml),
        "epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "imgsz": BROKEN_IMGSZ,
        "batch": BROKEN_BATCH,
        "device": DEVICE,
        "workers": WORKERS,
        "seed": seed,
        "deterministic": True,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        "weight_decay": 0.0005,
        "warmup_epochs": 3.0,
        "mosaic": 1.0,
        "close_mosaic": 10,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "fliplr": 0.5,
        "flipud": 0.0,
        "amp": True,
        "cache": False,
        "project": str(
            OUT
            / "training"
            / task
            / f"seed_{seed}"
        ),
        "name": name,
        "exist_ok": True,
        "plots": True,
        "verbose": True,
    }


def train_branch(
    task: str,
    seed: int,
    det_yaml: Path,
) -> Path:
    if task not in {
        "seg",
        "det",
    }:
        raise ValueError(task)

    best = branch_best(
        task,
        seed,
    )
    last = branch_last(
        task,
        seed,
    )

    if not FORCE_RETRAIN and REUSE_EXISTING:
        state = checkpoint_state(
            last
        )

        if (
            best.is_file()
            and state.get(
                "finalized",
                False,
            )
        ):
            print(
                f"复用完整模型："
                f"{task} seed={seed}"
            )
            return best.resolve()

        if (
            last.is_file()
            and state.get(
                "optimizer_present",
                False,
            )
            and state.get(
                "epoch"
            ) is not None
            and int(
                state["epoch"]
            ) >= 0
        ):
            print(
                f"从last.pt续训："
                f"{task} seed={seed} "
                f"epoch={state['epoch']}"
            )

            clear_memory()

            model = YOLO(
                str(last)
            )
            model.train(
                resume=True
            )

            del model
            clear_memory()

            require(best)

            return best.resolve()

    set_seed(seed)
    clear_memory()

    init = (
        SEG_INIT
        if task == "seg"
        else DET_INIT
    )

    data_yaml = (
        SOURCE_SEG_YAML
        if task == "seg"
        else det_yaml
    )

    print("\n" + "=" * 118)
    print(
        f"Controlled broken {task.upper()} "
        f"| seed={seed}"
    )
    print("=" * 118)
    print(
        f"init={init} | "
        f"same images/split=True | "
        f"max_epochs={MAX_EPOCHS} | "
        f"patience={PATIENCE} | "
        f"imgsz={BROKEN_IMGSZ} | "
        f"batch={BROKEN_BATCH}"
    )

    model = YOLO(
        init
    )

    model.train(
        **common_train_kwargs(
            task,
            seed,
            data_yaml,
        )
    )

    del model
    clear_memory()

    require(best)

    return best.resolve()



def convergence_audit(
    task: str,
    seed: int,
) -> dict[str, Any]:
    path = branch_results(
        task,
        seed,
    )

    require(path)

    frame = pd.read_csv(path)
    frame.columns = [
        str(c).strip()
        for c in frame.columns
    ]

    actual_epochs = len(
        frame
    )

    if task == "seg":
        candidates = [
            "metrics/mAP50-95(M)",
            "metrics/mAP50-95(B)",
        ]
    else:
        candidates = [
            "metrics/mAP50-95(B)",
        ]

    metric = next(
        (
            c
            for c in candidates
            if c in frame.columns
        ),
        None,
    )

    if metric is None:
        raise RuntimeError(
            f"{path}缺少主mAP列"
        )

    values = pd.to_numeric(
        frame[metric],
        errors="coerce",
    )

    if not values.notna().any():
        raise RuntimeError(
            f"{path}的{metric}全为空"
        )

    idx = values.idxmax()

    epoch_values = pd.to_numeric(
        frame["epoch"],
        errors="coerce",
    )

    raw_best_epoch = int(
        epoch_values.loc[idx]
    )

    # Ultralytics不同版本results.csv可能从0或1开始。
    epoch_offset = (
        1
        if int(epoch_values.dropna().min()) == 0
        else 0
    )

    best_epoch = (
        raw_best_epoch
        + epoch_offset
    )

    cap_warning = bool(
        actual_epochs >= MAX_EPOCHS
        and best_epoch
        >= MAX_EPOCHS - 10
    )

    return {
        "task": task,
        "seed": seed,
        "max_epochs": MAX_EPOCHS,
        "actual_epochs": actual_epochs,
        "best_epoch": best_epoch,
        "best_epoch_raw_csv": raw_best_epoch,
        "epoch_index_offset": epoch_offset,
        "best_metric_name": metric,
        "best_metric": float(
            values.loc[idx]
        ),
        "early_stopped": (
            actual_epochs
            < MAX_EPOCHS
        ),
        "cap_limited_warning": (
            cap_warning
        ),
    }


def branch_validation(
    task: str,
    seed: int,
    weight: Path,
    det_yaml: Path,
) -> dict[str, Any]:
    cache = (
        OUT
        / "validation_cache"
        / f"{task}_seed{seed}.json"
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

    data_yaml = (
        SOURCE_SEG_YAML
        if task == "seg"
        else det_yaml
    )

    clear_memory()

    model = YOLO(
        str(weight)
    )

    metrics = model.val(
        data=str(data_yaml),
        imgsz=BROKEN_IMGSZ,
        batch=BROKEN_BATCH,
        device=DEVICE,
        conf=PREDICT_CONF,
        iou=PREDICT_IOU,
        plots=False,
        verbose=False,
    )

    row: dict[str, Any] = {
        "task": task,
        "seed": seed,
    }

    if hasattr(
        metrics,
        "box",
    ):
        row.update(
            {
                "box_precision": float(
                    metrics.box.mp
                ),
                "box_recall": float(
                    metrics.box.mr
                ),
                "box_map50": float(
                    metrics.box.map50
                ),
                "box_map50_95": float(
                    metrics.box.map
                ),
            }
        )

    if (
        task == "seg"
        and hasattr(
            metrics,
            "seg",
        )
        and metrics.seg is not None
    ):
        row.update(
            {
                "mask_precision": float(
                    metrics.seg.mp
                ),
                "mask_recall": float(
                    metrics.seg.mr
                ),
                "mask_map50": float(
                    metrics.seg.map50
                ),
                "mask_map50_95": float(
                    metrics.seg.map
                ),
            }
        )

    del model
    clear_memory()

    write_json(
        cache,
        row,
    )

    return row


def infer_broken_scores(
    task: str,
    seed: int,
    weight: Path,
    fixed: pd.DataFrame,
) -> pd.DataFrame:
    cache = (
        OUT
        / "fixed201_cache"
        / f"broken_{task}_seed{seed}.csv"
    )

    if (
        cache.is_file()
        and REUSE_EXISTING
    ):
        frame = pd.read_csv(
            cache
        )

        if len(frame) == 201:
            return frame

    clear_memory()

    model = YOLO(
        str(weight)
    )

    results = model.predict(
        source=(
            fixed[
                "image_path"
            ]
            .astype(str)
            .tolist()
        ),
        imgsz=BROKEN_IMGSZ,
        batch=BROKEN_BATCH,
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
        score = 0.0

        if (
            result.boxes is not None
            and len(
                result.boxes
            )
        ):
            score = float(
                result.boxes.conf
                .detach()
                .float()
                .max()
                .cpu()
            )

        rows.append(
            {
                "seed": seed,
                "image_path": (
                    fixed.iloc[
                        idx
                    ]["image_path"]
                ),
                "broken_score": score,
            }
        )

    del model
    clear_memory()

    frame = pd.DataFrame(
        rows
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

    return frame


def fb_class_ids(
    model: YOLO,
) -> dict[str, int]:
    names = model.names

    if isinstance(names, list):
        names = {
            i: name
            for i, name
            in enumerate(names)
        }

    output = {}

    for cid, raw_name in names.items():
        name = normalize_class(
            raw_name
        )

        if name in {
            "foreign",
            "bird",
        }:
            output[name] = int(
                cid
            )

    if set(output) != {
        "foreign",
        "bird",
    }:
        raise RuntimeError(
            f"F/B detector类别异常："
            f"{model.names}"
        )

    return output


def infer_fb_scores(
    seed: int,
    weight: Path,
    fixed: pd.DataFrame,
) -> pd.DataFrame:
    cache = (
        OUT
        / "fixed201_cache"
        / f"fb_seed{seed}.csv"
    )

    if (
        cache.is_file()
        and REUSE_EXISTING
    ):
        frame = pd.read_csv(
            cache
        )

        if len(frame) == 201:
            return frame

    clear_memory()

    model = YOLO(
        str(weight)
    )
    ids = fb_class_ids(
        model
    )

    results = model.predict(
        source=(
            fixed[
                "image_path"
            ]
            .astype(str)
            .tolist()
        ),
        imgsz=FB_IMGSZ,
        batch=FB_EVAL_BATCH,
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
            "foreign": 0.0,
            "bird": 0.0,
        }

        if (
            result.boxes is not None
            and len(
                result.boxes
            )
        ):
            conf = (
                result.boxes.conf
                .detach()
                .float()
                .cpu()
                .numpy()
            )
            cls = (
                result.boxes.cls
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

        rows.append(
            {
                "seed": seed,
                "image_path": (
                    fixed.iloc[
                        idx
                    ]["image_path"]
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

    cache.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame.to_csv(
        cache,
        index=False,
        encoding="utf-8-sig",
    )

    return frame


def make_predictions(
    system_name: str,
    seed: int,
    fixed: pd.DataFrame,
    broken_scores: pd.DataFrame,
    fb_scores: pd.DataFrame,
) -> pd.DataFrame:
    frame = (
        fixed[
            [
                "image",
                "image_path",
                "type",
                "gt",
                "gt_name",
            ]
        ]
        .merge(
            broken_scores[
                [
                    "image_path",
                    "broken_score",
                ]
            ],
            on="image_path",
            how="left",
            validate="one_to_one",
        )
        .merge(
            fb_scores[
                [
                    "image_path",
                    "foreign_score",
                    "bird_score",
                ]
            ],
            on="image_path",
            how="left",
            validate="one_to_one",
        )
    )

    if frame[
        [
            "broken_score",
            "foreign_score",
            "bird_score",
        ]
    ].isna().any().any():
        raise RuntimeError(
            "score merge存在缺失"
        )

    predictions = []

    for _, row in frame.iterrows():
        scores = {
            "broken": float(
                row["broken_score"]
            ),
            "foreign": float(
                row["foreign_score"]
            ),
            "bird": float(
                row["bird_score"]
            ),
        }

        thresholds = {
            "broken": TAU_B,
            "foreign": TAU_F,
            "bird": TAU_N,
        }

        eligible = [
            cls
            for cls in [
                "broken",
                "foreign",
                "bird",
            ]
            if (
                scores[cls]
                >= thresholds[cls]
            )
        ]

        prediction = (
            max(
                eligible,
                key=lambda cls:
                scores[cls],
            )
            if eligible
            else "review"
        )

        predictions.append(
            prediction
        )

    frame[
        "prediction_name"
    ] = predictions

    frame["seed"] = seed
    frame["method"] = system_name

    return frame


def system_metrics(
    frame: pd.DataFrame,
) -> dict[str, Any]:
    gt = frame[
        "gt_name"
    ].to_numpy(
        dtype=object
    )
    pred = frame[
        "prediction_name"
    ].to_numpy(
        dtype=object
    )

    normal = gt == "normal"
    anomaly = ~normal

    accepted = (
        anomaly
        & (pred != "review")
    )

    correct = (
        accepted
        & (pred == gt)
    )

    na = int(
        anomaly.sum()
    )
    nn = int(
        normal.sum()
    )
    aa = int(
        accepted.sum()
    )
    ac = int(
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

    return {
        "anomaly_images": na,
        "normal_images": nn,
        "anomaly_accepted": aa,
        "anomaly_correct": ac,
        "accepted_errors": aa - ac,
        "anomaly_coverage": aa / na,
        "selective_accuracy": (
            ac / aa
            if aa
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
            normal_fp / nn
        ),
        "combined_automatic_accuracy": (
            ac
            + (
                nn
                - normal_fp
            )
        )
        / (
            na + nn
        ),
    }


def aggregate(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    metric_columns = [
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

    rows = []

    for method, group in frame.groupby(
        "method"
    ):
        row: dict[str, Any] = {
            "method": method,
            "n_seeds": int(
                group["seed"].nunique()
            ),
        }

        for metric in metric_columns:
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


def paired_seed_deltas(
    metrics: pd.DataFrame,
) -> pd.DataFrame:
    seg = metrics[
        metrics[
            "method"
        ].eq(
            "Controlled-Seg+FBD"
        )
    ].set_index(
        "seed"
    )

    det = metrics[
        metrics[
            "method"
        ].eq(
            "Controlled-Det+FBD"
        )
    ].set_index(
        "seed"
    )

    rows = []

    for metric in [
        "anomaly_coverage",
        "selective_accuracy",
        "accepted_errors",
        "broken_recall",
        "normal_fpr",
        "combined_automatic_accuracy",
    ]:
        deltas = (
            seg[metric]
            - det[metric]
        )

        row = {
            "metric": metric,
            "direction": (
                "Seg-Det"
            ),
        }

        for seed in SEEDS:
            row[
                f"delta_seed{seed}"
            ] = float(
                deltas.loc[
                    seed
                ]
            )

        row[
            "delta_mean"
        ] = float(
            deltas.mean()
        )

        row[
            "delta_std"
        ] = float(
            deltas.std(
                ddof=1
            )
        )

        rows.append(row)

    return pd.DataFrame(
        rows
    )



def combined_success_array(
    frame: pd.DataFrame,
) -> np.ndarray:
    gt = frame["gt_name"].to_numpy(dtype=object)
    pred = frame["prediction_name"].to_numpy(dtype=object)

    normal = gt == "normal"

    success = np.zeros(
        len(frame),
        dtype=float,
    )

    success[normal] = (
        pred[normal] == "review"
    ).astype(float)

    success[~normal] = (
        pred[~normal] == gt[~normal]
    ).astype(float)

    return success


def metric_indicator(
    frame: pd.DataFrame,
    metric: str,
) -> tuple[np.ndarray, np.ndarray]:
    gt = frame["gt_name"].to_numpy(dtype=object)
    pred = frame["prediction_name"].to_numpy(dtype=object)

    if metric == "combined_accuracy":
        mask = np.ones(
            len(frame),
            dtype=bool,
        )
        value = combined_success_array(
            frame
        )
        return mask, value

    if metric == "anomaly_coverage":
        mask = gt != "normal"
        value = (
            pred != "review"
        ).astype(float)
        return mask, value

    if metric == "broken_recall":
        mask = gt == "broken"
        value = (
            pred == "broken"
        ).astype(float)
        return mask, value

    if metric == "foreign_recall":
        mask = gt == "foreign"
        value = (
            pred == "foreign"
        ).astype(float)
        return mask, value

    if metric == "bird_recall":
        mask = gt == "bird"
        value = (
            pred == "bird"
        ).astype(float)
        return mask, value

    if metric == "normal_fpr":
        mask = gt == "normal"
        value = (
            pred != "review"
        ).astype(float)
        return mask, value

    raise ValueError(metric)


def image_cluster_delta_table(
    predictions: pd.DataFrame,
    metric: str,
) -> pd.DataFrame:
    seg = predictions[
        predictions["method"].eq(
            "Controlled-Seg+FBD"
        )
    ].copy()

    det = predictions[
        predictions["method"].eq(
            "Controlled-Det+FBD"
        )
    ].copy()

    key = [
        "seed",
        "image_path",
        "gt_name",
    ]

    seg = seg.sort_values(key)
    det = det.sort_values(key)

    if not seg[key].reset_index(drop=True).equals(
        det[key].reset_index(drop=True)
    ):
        raise RuntimeError(
            f"{metric}: Seg/Det配对键不一致"
        )

    seg_mask, seg_value = metric_indicator(
        seg,
        metric,
    )
    det_mask, det_value = metric_indicator(
        det,
        metric,
    )

    if not np.array_equal(
        seg_mask,
        det_mask,
    ):
        raise RuntimeError(
            f"{metric}: metric mask不一致"
        )

    paired = seg[
        key
    ].reset_index(drop=True).copy()

    paired["use"] = seg_mask
    paired["seg_value"] = seg_value
    paired["det_value"] = det_value
    paired["delta_seg_minus_det"] = (
        paired["seg_value"]
        - paired["det_value"]
    )

    paired = paired[
        paired["use"]
    ].copy()

    # 以图像作为cluster，对3个seed取平均，避免把同一图像的3次结果
    # 当成完全独立样本。
    clustered = (
        paired.groupby(
            ["image_path", "gt_name"],
            as_index=False,
        )[
            [
                "seg_value",
                "det_value",
                "delta_seg_minus_det",
            ]
        ]
        .mean()
    )

    return clustered


def signflip_pvalue(
    deltas: np.ndarray,
    rng: np.random.Generator,
) -> float:
    deltas = np.asarray(
        deltas,
        dtype=float,
    )
    deltas = deltas[
        np.isfinite(deltas)
    ]

    if len(deltas) == 0:
        return math.nan

    observed = abs(
        float(deltas.mean())
    )

    if np.allclose(
        deltas,
        0.0,
    ):
        return 1.0

    extreme = 0

    # 大样本时用Monte Carlo sign-flip。
    for _ in range(
        SIGNFLIP_REPS
    ):
        signs = rng.choice(
            np.array([-1.0, 1.0]),
            size=len(deltas),
            replace=True,
        )
        statistic = abs(
            float(
                np.mean(
                    deltas * signs
                )
            )
        )
        if statistic >= observed - 1e-15:
            extreme += 1

    return (
        extreme + 1
    ) / (
        SIGNFLIP_REPS + 1
    )


def cluster_bootstrap_ci(
    deltas: np.ndarray,
    rng: np.random.Generator,
) -> tuple[float, float]:
    deltas = np.asarray(
        deltas,
        dtype=float,
    )
    deltas = deltas[
        np.isfinite(deltas)
    ]

    n = len(deltas)

    if n == 0:
        return (
            math.nan,
            math.nan,
        )

    samples = np.empty(
        BOOTSTRAP_REPS,
        dtype=float,
    )

    for i in range(
        BOOTSTRAP_REPS
    ):
        ids = rng.integers(
            0,
            n,
            size=n,
        )
        samples[i] = float(
            deltas[ids].mean()
        )

    lo, hi = np.quantile(
        samples,
        [0.025, 0.975],
    )

    return (
        float(lo),
        float(hi),
    )


def paired_cluster_statistics(
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    metrics = [
        "combined_accuracy",
        "anomaly_coverage",
        "broken_recall",
        "foreign_recall",
        "bird_recall",
        "normal_fpr",
    ]

    rows = []

    for i, metric in enumerate(
        metrics
    ):
        clustered = image_cluster_delta_table(
            predictions,
            metric,
        )

        deltas = clustered[
            "delta_seg_minus_det"
        ].to_numpy(
            dtype=float
        )

        rng_boot = np.random.default_rng(
            STATS_SEED + 100 * i + 1
        )
        rng_perm = np.random.default_rng(
            STATS_SEED + 100 * i + 2
        )

        ci_low, ci_high = (
            cluster_bootstrap_ci(
                deltas,
                rng_boot,
            )
        )

        p = signflip_pvalue(
            deltas,
            rng_perm,
        )

        rows.append(
            {
                "metric": metric,
                "direction": "Seg-Det",
                "n_image_clusters": int(
                    len(clustered)
                ),
                "seg_mean": float(
                    clustered[
                        "seg_value"
                    ].mean()
                ),
                "det_mean": float(
                    clustered[
                        "det_value"
                    ].mean()
                ),
                "mean_delta": float(
                    deltas.mean()
                ),
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "signflip_p": p,
            }
        )

    return pd.DataFrame(
        rows
    )


def exact_binomial_two_sided(
    k: int,
    n: int,
) -> float:
    if n <= 0:
        return 1.0

    k = min(
        k,
        n - k,
    )

    tail = sum(
        math.comb(
            n,
            i,
        )
        for i in range(
            0,
            k + 1,
        )
    ) / (
        2 ** n
    )

    return min(
        1.0,
        2.0 * tail,
    )


def mcnemar_per_seed(
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for seed in SEEDS:
        seg = predictions[
            predictions["method"].eq(
                "Controlled-Seg+FBD"
            )
            & predictions["seed"].eq(
                seed
            )
        ].sort_values(
            "image_path"
        ).copy()

        det = predictions[
            predictions["method"].eq(
                "Controlled-Det+FBD"
            )
            & predictions["seed"].eq(
                seed
            )
        ].sort_values(
            "image_path"
        ).copy()

        if not seg[
            "image_path"
        ].reset_index(
            drop=True
        ).equals(
            det[
                "image_path"
            ].reset_index(
                drop=True
            )
        ):
            raise RuntimeError(
                f"seed={seed}: image pairing失败"
            )

        for analysis_name in [
            "combined_accuracy",
            "broken_recall",
        ]:
            if analysis_name == "combined_accuracy":
                seg_correct = combined_success_array(
                    seg
                ).astype(bool)
                det_correct = combined_success_array(
                    det
                ).astype(bool)
            else:
                mask = (
                    seg["gt_name"]
                    .to_numpy(
                        dtype=object
                    )
                    == "broken"
                )

                seg_correct = (
                    seg["prediction_name"]
                    .to_numpy(
                        dtype=object
                    )[mask]
                    == "broken"
                )
                det_correct = (
                    det["prediction_name"]
                    .to_numpy(
                        dtype=object
                    )[mask]
                    == "broken"
                )

            seg_only = int(
                np.sum(
                    seg_correct
                    & ~det_correct
                )
            )
            det_only = int(
                np.sum(
                    det_correct
                    & ~seg_correct
                )
            )

            discordant = (
                seg_only
                + det_only
            )

            p = exact_binomial_two_sided(
                min(
                    seg_only,
                    det_only,
                ),
                discordant,
            )

            rows.append(
                {
                    "seed": seed,
                    "metric": analysis_name,
                    "seg_only_correct": seg_only,
                    "det_only_correct": det_only,
                    "discordant_pairs": discordant,
                    "exact_mcnemar_p": p,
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

    fixed = load_fixed()
    weights = load_weights()

    det_yaml, dataset_audit = (
        build_controlled_det_dataset(
            fixed
        )
    )

    print("=" * 118)
    print(
        "Stage 11D-2 v3："
        "Controlled Seg-vs-Det representation experiment"
    )
    print("=" * 118)
    print(f"version={VERSION}")
    print(
        "核心控制：相同train/val图像、相同split、"
        "相同max epoch/patience/batch/optimizer/LR/augmentation；"
        "唯一主要差异为 polygon segmentation supervision "
        "vs enclosing-bbox detection supervision。"
    )
    print(
        "两个系统均复用同seed的A4 baseline "
        "foreign/bird detector。"
    )
    print(
        "固定201不参与训练、early stopping或阈值调整。"
    )

    convergence_rows = []
    validation_rows = []
    system_metric_rows = []
    prediction_frames = []
    weight_rows = []

    for seed in SEEDS:
        print("\n" + "#" * 118)
        print(f"SEED {seed}")
        print("#" * 118)

        seg_weight = train_branch(
            "seg",
            seed,
            det_yaml,
        )
        det_weight = train_branch(
            "det",
            seed,
            det_yaml,
        )

        for task, weight in [
            ("seg", seg_weight),
            ("det", det_weight),
        ]:
            convergence = (
                convergence_audit(
                    task,
                    seed,
                )
            )
            convergence_rows.append(
                convergence
            )

            validation = (
                branch_validation(
                    task,
                    seed,
                    weight,
                    det_yaml,
                )
            )
            validation_rows.append(
                validation
            )

            print(
                f"{task.upper()} convergence | "
                f"actual={convergence['actual_epochs']} | "
                f"best={convergence['best_epoch']} | "
                f"cap_warning="
                f"{convergence['cap_limited_warning']}"
            )

        fb_weight = baseline_fb_weight(
            weights,
            seed,
        )

        fb_scores = infer_fb_scores(
            seed,
            fb_weight,
            fixed,
        )

        broken_seg_scores = (
            infer_broken_scores(
                "seg",
                seed,
                seg_weight,
                fixed,
            )
        )

        broken_det_scores = (
            infer_broken_scores(
                "det",
                seed,
                det_weight,
                fixed,
            )
        )

        for system_name, task in (
            CONTROLLED_SYSTEMS.items()
        ):
            broken_scores = (
                broken_seg_scores
                if task == "seg"
                else broken_det_scores
            )

            predictions = make_predictions(
                system_name,
                seed,
                fixed,
                broken_scores,
                fb_scores,
            )

            metrics = system_metrics(
                predictions
            )

            metrics.update(
                {
                    "method": system_name,
                    "seed": seed,
                }
            )

            system_metric_rows.append(
                metrics
            )
            prediction_frames.append(
                predictions
            )

            print(
                f"{system_name} | "
                f"Coverage={metrics['anomaly_coverage']:.6f} | "
                f"SelAcc={metrics['selective_accuracy']:.6f} | "
                f"Errors={metrics['accepted_errors']} | "
                f"Rb={metrics['broken_recall']:.6f} | "
                f"FPR={metrics['normal_fpr']:.6f} | "
                f"Combined={metrics['combined_automatic_accuracy']:.6f}"
            )

        weight_rows.append(
            {
                "seed": seed,
                "controlled_seg_weight": (
                    str(
                        seg_weight
                    )
                ),
                "controlled_det_weight": (
                    str(
                        det_weight
                    )
                ),
                "shared_foreign_bird_weight": (
                    str(
                        fb_weight
                    )
                ),
            }
        )

        pd.DataFrame(
            convergence_rows
        ).to_csv(
            OUT
            / "convergence_partial.csv",
            index=False,
            encoding="utf-8-sig",
        )

        pd.DataFrame(
            system_metric_rows
        ).to_csv(
            OUT
            / "system_metrics_partial.csv",
            index=False,
            encoding="utf-8-sig",
        )

    convergence_df = pd.DataFrame(
        convergence_rows
    ).sort_values(
        ["task", "seed"]
    )

    validation_df = pd.DataFrame(
        validation_rows
    ).sort_values(
        ["task", "seed"]
    )

    metrics_df = pd.DataFrame(
        system_metric_rows
    ).sort_values(
        ["method", "seed"]
    )

    predictions_df = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    summary_df = aggregate(
        metrics_df
    )

    deltas_df = paired_seed_deltas(
        metrics_df
    )

    paired_cluster_df = paired_cluster_statistics(
        predictions_df
    )

    mcnemar_df = mcnemar_per_seed(
        predictions_df
    )

    convergence_df.to_csv(
        OUT
        / "controlled_branch_convergence.csv",
        index=False,
        encoding="utf-8-sig",
    )

    validation_df.to_csv(
        OUT
        / "controlled_branch_validation.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metrics_df.to_csv(
        OUT
        / "controlled_system_metrics_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary_df.to_csv(
        OUT
        / "controlled_system_summary_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    deltas_df.to_csv(
        OUT
        / "controlled_seg_minus_det_seed_deltas.csv",
        index=False,
        encoding="utf-8-sig",
    )

    paired_cluster_df.to_csv(
        OUT
        / "controlled_seg_vs_det_image_cluster_statistics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    mcnemar_df.to_csv(
        OUT
        / "controlled_seg_vs_det_mcnemar_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    predictions_df.to_csv(
        OUT
        / "controlled_fixed201_predictions_all.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(
        weight_rows
    ).to_csv(
        OUT
        / "controlled_weight_manifest.csv",
        index=False,
        encoding="utf-8-sig",
    )

    cap_warnings = convergence_df[
        convergence_df[
            "cap_limited_warning"
        ].astype(bool)
    ]

    metadata = {
        "version": VERSION,
        "source_segmentation_data": (
            str(
                SOURCE_SEG_YAML
            )
        ),
        "derived_detection_data": (
            str(
                det_yaml
            )
        ),
        "dataset_audit": (
            dataset_audit
        ),
        "matched_training": {
            "same_images": True,
            "same_split": True,
            "same_max_epochs": (
                MAX_EPOCHS
            ),
            "same_patience": (
                PATIENCE
            ),
            "same_imgsz": (
                BROKEN_IMGSZ
            ),
            "same_batch": (
                BROKEN_BATCH
            ),
            "same_optimizer": (
                "AdamW"
            ),
            "same_lr0": (
                0.001
            ),
            "same_augmentation": True,
            "different_supervision": (
                "polygon masks vs enclosing bboxes"
            ),
        },
        "fixed201_used_for_training": False,
        "fixed_thresholds": {
            "broken": TAU_B,
            "foreign": TAU_F,
            "bird": TAU_N,
        },
        "winner_rule": (
            "raw maximum among classes "
            "passing fixed class thresholds"
        ),
        "paired_statistics": {
            "bootstrap_reps": BOOTSTRAP_REPS,
            "signflip_reps": SIGNFLIP_REPS,
            "cluster_unit": "image_path",
            "seed_repetitions_per_cluster": 3,
            "mcnemar": (
                "exact two-sided, per seed, "
                "for combined accuracy and broken recall"
            ),
        },
        "cap_limited_warnings": (
            cap_warnings[
                [
                    "task",
                    "seed",
                    "actual_epochs",
                    "best_epoch",
                ]
            ].to_dict(
                orient="records"
            )
        ),
        "interpretation": (
            "This experiment isolates broken-strand "
            "representation under a newly controlled training "
            "protocol. It is not a reconstruction of the "
            "historical A4 specialist training lineage."
        ),
    }

    write_json(
        OUT
        / "stage11d2_v3_metadata.json",
        metadata,
    )

    print("\n" + "=" * 118)
    print(
        "Controlled Seg-vs-Det system summary"
    )
    print("=" * 118)
    print(
        summary_df.to_string(
            index=False
        )
    )

    print("\n" + "=" * 118)
    print(
        "Paired seed deltas: Seg - Det"
    )
    print("=" * 118)
    print(
        deltas_df.to_string(
            index=False
        )
    )

    print("\n" + "=" * 118)
    print(
        "Image-cluster paired statistics: Seg - Det"
    )
    print("=" * 118)
    print(
        paired_cluster_df.to_string(
            index=False
        )
    )

    print("\n" + "=" * 118)
    print(
        "Exact McNemar per seed"
    )
    print("=" * 118)
    print(
        mcnemar_df.to_string(
            index=False
        )
    )

    print("\n" + "=" * 118)
    print(
        "Convergence audit"
    )
    print("=" * 118)
    print(
        convergence_df[
            [
                "task",
                "seed",
                "actual_epochs",
                "best_epoch",
                "early_stopped",
                "cap_limited_warning",
            ]
        ].to_string(
            index=False
        )
    )

    if len(cap_warnings):
        print(
            "\n⚠️ 有模型best epoch贴近硬上限，"
            "该task需延长训练上限后再下最终结论。"
        )
    else:
        print(
            "\n✅ 未发现明显cap-limited警告。"
        )

    print(
        "\n结果目录：",
        OUT,
    )


if __name__ == "__main__":
    main()
