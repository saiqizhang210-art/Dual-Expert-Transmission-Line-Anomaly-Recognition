from __future__ import annotations

import gc
import importlib.util
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from ultralytics import RTDETR, YOLO


VERSION = "stage11d5b_fully_trained_rtdetr_l_v1_20260816"

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

# Reuse the just-prepared Stage11D5 helper for:
# - unified 3-class YAML discovery
# - fixed201 loading / GT mapping
# - class naming
# - winner rule / fixed201 evaluation
# - summary utilities
HELPER_SCRIPT = ROOT / "run_stage11d5_fully_trained_yolo11m.py"

OUT = RUNS / "stage11d5b_fully_trained_rtdetr_l"
TRAIN_ROOT = OUT / "training"
EVAL_ROOT = OUT / "evaluation"

SEEDS = [42, 43, 44]

DEVICE = os.getenv("DEVICE", "0")
IMGSZ = int(os.getenv("IMGSZ", "960"))
BATCH = int(os.getenv("BATCH", "4"))
WORKERS = int(os.getenv("WORKERS", "8"))

MAX_EPOCHS = int(os.getenv("MAX_EPOCHS", "120"))
PATIENCE = int(os.getenv("PATIENCE", "25"))

LOW_CONF = float(os.getenv("LOW_CONF", "0.001"))
NMS_IOU = float(os.getenv("NMS_IOU", "0.70"))

REUSE_COMPLETED = int(os.getenv("REUSE_COMPLETED", "1"))
AMP = bool(int(os.getenv("AMP", "1")))

# Keep RT-DETR's architecture-appropriate native/auto optimization.
OPTIMIZER = os.getenv("OPTIMIZER", "auto")
LR0 = float(os.getenv("LR0", "0.01"))
LRF = float(os.getenv("LRF", "0.01"))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "0.0005"))
WARMUP_EPOCHS = float(os.getenv("WARMUP_EPOCHS", "3.0"))
CLOSE_MOSAIC = int(os.getenv("CLOSE_MOSAIC", "10"))
MOSAIC = float(os.getenv("MOSAIC", "1.0"))

RUN_NAME = "FullyTrained-RTDETR-L"


def load_helper():
    if not HELPER_SCRIPT.is_file():
        raise FileNotFoundError(
            f"Required helper script not found: {HELPER_SCRIPT}"
        )

    spec = importlib.util.spec_from_file_location(
        "stage11d5_yolo11_helper",
        HELPER_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import helper: {HELPER_SCRIPT}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve_pretrained() -> str:
    override = os.getenv("RTDETR_PRETRAINED", "").strip()

    if override:
        p = Path(override)

        if p.is_file():
            return str(p)

        if override.endswith(".pt") and "/" not in override:
            return override

        raise FileNotFoundError(override)

    candidates = [
        ROOT / "pretrained" / "rtdetr-l.pt",
        ROOT / "rtdetr-l.pt",
        Path("/root/rtdetr-l.pt"),
        Path.home() / ".cache" / "ultralytics" / "rtdetr-l.pt",
    ]

    for path in candidates:
        if path.is_file():
            print("RT-DETR-L pretrained auto-selected:", path)
            return str(path)

    print(
        "Local rtdetr-l.pt was not found in usual locations; "
        "falling back to Ultralytics model name 'rtdetr-l.pt'."
    )

    return "rtdetr-l.pt"


def seed_dir(seed: int) -> Path:
    return (
        TRAIN_ROOT
        / f"seed_{seed}"
        / RUN_NAME
    )


def best_weight(seed: int) -> Path:
    return (
        seed_dir(seed)
        / "weights"
        / "best.pt"
    )


def results_csv(seed: int) -> Path:
    return (
        seed_dir(seed)
        / "results.csv"
    )


def reusable(seed: int) -> bool:
    return (
        REUSE_COMPLETED
        and best_weight(seed).is_file()
        and results_csv(seed).is_file()
    )


def parse_training_audit(seed: int) -> dict[str, Any]:
    path = results_csv(seed)

    if not path.is_file():
        return {
            "actual_epochs": math.nan,
            "best_epoch_by_map50_95": math.nan,
            "best_val_map50_95": math.nan,
            "hit_epoch_cap": False,
        }

    frame = pd.read_csv(path)
    frame.columns = [
        str(c).strip()
        for c in frame.columns
    ]

    actual_epochs = len(frame)

    candidates = [
        c
        for c in frame.columns
        if "mAP50-95" in c
        and "(B)" in c
    ]

    if candidates:
        map_col = candidates[0]

        values = pd.to_numeric(
            frame[map_col],
            errors="coerce",
        )

        if values.notna().any():
            best_idx = int(
                values.idxmax()
            )
            best_epoch = (
                int(best_idx) + 1
            )
            best_value = float(
                values.loc[best_idx]
            )
        else:
            best_epoch = math.nan
            best_value = math.nan
    else:
        best_epoch = math.nan
        best_value = math.nan

    return {
        "actual_epochs": int(
            actual_epochs
        ),
        "best_epoch_by_map50_95": best_epoch,
        "best_val_map50_95": best_value,
        "hit_epoch_cap": bool(
            actual_epochs >= MAX_EPOCHS
        ),
    }


def train_one_seed(
    seed: int,
    data_yaml: Path,
    pretrained: str,
) -> Path:
    if reusable(seed):
        print(
            f"[seed={seed}] Reuse completed RT-DETR-L:",
            best_weight(seed),
        )
        return best_weight(seed)

    project = (
        TRAIN_ROOT
        / f"seed_{seed}"
    )
    project.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"\n[seed={seed}] Start Fully-trained RT-DETR-L"
    )
    print("  init:", pretrained)
    print("  data:", data_yaml)
    print(
        f"  max_epochs={MAX_EPOCHS}, patience={PATIENCE}, "
        f"imgsz={IMGSZ}, batch={BATCH}, optimizer={OPTIMIZER}"
    )

    model = RTDETR(
        pretrained
    )

    model.train(
        data=str(data_yaml),
        epochs=MAX_EPOCHS,
        patience=PATIENCE,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        project=str(project),
        name=RUN_NAME,
        exist_ok=True,
        seed=seed,
        deterministic=True,
        optimizer=OPTIMIZER,
        lr0=LR0,
        lrf=LRF,
        weight_decay=WEIGHT_DECAY,
        warmup_epochs=WARMUP_EPOCHS,
        close_mosaic=CLOSE_MOSAIC,
        mosaic=MOSAIC,
        amp=AMP,
        pretrained=True,
        verbose=True,
        plots=True,
        save=True,
        val=True,
    )

    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    path = best_weight(seed)

    if not path.is_file():
        raise FileNotFoundError(
            path
        )

    return path


def safe_array_attr(
    obj: Any,
    names: list[str],
) -> np.ndarray | None:
    for name in names:
        if not hasattr(obj, name):
            continue

        value = getattr(
            obj,
            name,
        )

        if value is None:
            continue

        try:
            return np.asarray(
                value,
                dtype=float,
            )
        except Exception:
            pass

    return None


def validation_metrics(
    helper,
    seed: int,
    weight: Path,
    data_yaml: Path,
) -> tuple[
    dict[str, Any],
    pd.DataFrame,
]:
    print(
        f"[seed={seed}] Official RT-DETR-L validation"
    )

    model = RTDETR(
        str(weight)
    )

    result = model.val(
        data=str(data_yaml),
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        conf=0.001,
        plots=False,
        verbose=False,
    )

    box = result.box

    global_row = {
        "seed": seed,
        "precision": float(
            box.mp
        ),
        "recall": float(
            box.mr
        ),
        "map50": float(
            box.map50
        ),
        "map50_95": float(
            box.map
        ),
    }

    ids = helper.class_id_map(
        model
    )
    names = model.names

    p = safe_array_attr(
        box,
        ["p"],
    )
    r = safe_array_attr(
        box,
        ["r"],
    )
    ap50 = safe_array_attr(
        box,
        ["ap50"],
    )
    ap = safe_array_attr(
        box,
        ["ap"],
    )
    all_ap = safe_array_attr(
        box,
        ["all_ap"],
    )

    if (
        ap50 is None
        and all_ap is not None
        and all_ap.ndim == 2
    ):
        ap50 = all_ap[:, 0]

    if (
        ap is None
        and all_ap is not None
        and all_ap.ndim == 2
    ):
        ap = all_ap.mean(
            axis=1
        )

    def take(
        arr: np.ndarray | None,
        class_id: int,
    ) -> float:
        if arr is None:
            return math.nan

        flat = np.asarray(
            arr
        ).reshape(-1)

        if class_id < len(flat):
            return float(
                flat[class_id]
            )

        return math.nan

    rows = []

    for class_name in [
        "broken",
        "foreign",
        "bird",
    ]:
        class_id = ids.get(
            class_name
        )

        if class_id is None:
            rows.append(
                {
                    "seed": seed,
                    "class_name": class_name,
                    "class_id": math.nan,
                    "precision": math.nan,
                    "recall": math.nan,
                    "map50": math.nan,
                    "map50_95": math.nan,
                }
            )
            continue

        display_name = (
            names[class_id]
            if isinstance(
                names,
                list,
            )
            else names.get(
                class_id,
                class_name,
            )
        )

        rows.append(
            {
                "seed": seed,
                "class_name": class_name,
                "display_name": display_name,
                "class_id": class_id,
                "precision": take(
                    p,
                    class_id,
                ),
                "recall": take(
                    r,
                    class_id,
                ),
                "map50": take(
                    ap50,
                    class_id,
                ),
                "map50_95": take(
                    ap,
                    class_id,
                ),
            }
        )

    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return (
        global_row,
        pd.DataFrame(rows),
    )


def fixed201_scores(
    helper,
    seed: int,
    weight: Path,
    fixed: pd.DataFrame,
) -> pd.DataFrame:
    cache = (
        EVAL_ROOT
        / f"fixed201_scores_seed{seed}.csv"
    )

    if (
        REUSE_COMPLETED
        and cache.is_file()
    ):
        print(
            f"[seed={seed}] Reuse fixed201 score cache"
        )
        return pd.read_csv(
            cache
        )

    model = RTDETR(
        str(weight)
    )

    ids = helper.class_id_map(
        model
    )

    broken_id = ids.get(
        "broken",
        0,
    )
    foreign_id = ids.get(
        "foreign",
        1,
    )
    bird_id = ids.get(
        "bird",
        2,
    )

    paths = (
        fixed[
            "image_path"
        ]
        .astype(str)
        .tolist()
    )

    print(
        f"[seed={seed}] RT-DETR-L fixed201 inference"
    )

    results = model.predict(
        source=paths,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        conf=LOW_CONF,
        max_det=300,
        half=True,
        save=False,
        verbose=False,
        stream=True,
    )

    score_b = []
    score_f = []
    score_n = []

    for result in results:
        score_b.append(
            helper.max_confidence(
                result,
                broken_id,
            )
        )
        score_f.append(
            helper.max_confidence(
                result,
                foreign_id,
            )
        )
        score_n.append(
            helper.max_confidence(
                result,
                bird_id,
            )
        )

    frame = fixed[
        [
            "image_path",
            "gt_name",
        ]
    ].copy()

    frame.insert(
        0,
        "seed",
        seed,
    )

    frame[
        "score_broken"
    ] = score_b
    frame[
        "score_foreign"
    ] = score_f
    frame[
        "score_bird"
    ] = score_n

    EVAL_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame.to_csv(
        cache,
        index=False,
        encoding="utf-8-sig",
    )

    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return frame


def mean_std(
    frame: pd.DataFrame,
    group_col: str | None = None,
) -> pd.DataFrame:
    numeric_cols = [
        col
        for col in frame.columns
        if col != "seed"
        and pd.api.types.is_numeric_dtype(
            frame[col]
        )
    ]

    if group_col is None:
        groups = [
            (
                None,
                frame,
            )
        ]
    else:
        groups = frame.groupby(
            group_col,
            sort=False,
        )

    rows = []

    for key, group in groups:
        row: dict[str, Any] = {
            "n": int(
                group[
                    "seed"
                ].nunique()
            )
        }

        if group_col is not None:
            row[group_col] = key

        for col in numeric_cols:
            values = pd.to_numeric(
                group[col],
                errors="coerce",
            )

            row[
                f"{col}_mean"
            ] = float(
                values.mean()
            )
            row[
                f"{col}_std"
            ] = float(
                values.std(
                    ddof=1
                )
            )

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


def main() -> None:
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )
    TRAIN_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )
    EVAL_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    helper = load_helper()

    # Ensure the exact same fixed formal operating policy as other unified models.
    helper.TAU_B = float(
        os.getenv(
            "TAU_B",
            "0.30",
        )
    )
    helper.TAU_F = float(
        os.getenv(
            "TAU_F",
            "0.25",
        )
    )
    helper.TAU_N = float(
        os.getenv(
            "TAU_N",
            "0.25",
        )
    )

    data_yaml = helper.resolve_data_yaml()
    pretrained = resolve_pretrained()
    fixed = helper.load_fixed201()

    config = {
        "version": VERSION,
        "architecture": "RT-DETR-L",
        "data_yaml": str(
            data_yaml
        ),
        "pretrained": pretrained,
        "seeds": SEEDS,
        "training": {
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "imgsz": IMGSZ,
            "batch": BATCH,
            "optimizer": OPTIMIZER,
            "lr0": LR0,
            "lrf": LRF,
            "weight_decay": WEIGHT_DECAY,
            "warmup_epochs": WARMUP_EPOCHS,
            "close_mosaic": CLOSE_MOSAIC,
            "mosaic": MOSAIC,
            "amp": AMP,
        },
        "fixed201_policy": {
            "broken_threshold": helper.TAU_B,
            "foreign_threshold": helper.TAU_F,
            "bird_threshold": helper.TAU_N,
            "winner_rule": (
                "raw maximum confidence among classes passing "
                "the fixed class-specific thresholds"
            ),
        },
        "fairness_note": (
            "RT-DETR-L uses architecture-appropriate native/auto "
            "optimization and batch=4 for memory safety. "
            "The experiment tests optimization sufficiency, not exact "
            "training-compute matching to A4's historical specialist lineage."
        ),
    }

    (
        OUT
        / "stage11d5b_config.json"
    ).write_text(
        json.dumps(
            config,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    convergence_rows = []
    val_global_rows = []
    val_class_frames = []
    fixed_metric_rows = []

    for seed in SEEDS:
        weight = train_one_seed(
            seed,
            data_yaml,
            pretrained,
        )

        convergence = {
            "seed": seed,
            "best_weight": str(
                weight
            ),
        }
        convergence.update(
            parse_training_audit(
                seed
            )
        )
        convergence_rows.append(
            convergence
        )

        val_global, val_class = (
            validation_metrics(
                helper,
                seed,
                weight,
                data_yaml,
            )
        )

        val_global_rows.append(
            val_global
        )
        val_class_frames.append(
            val_class
        )

        scores = fixed201_scores(
            helper,
            seed,
            weight,
            fixed,
        )

        metrics = helper.evaluate_fixed201(
            scores
        )
        metrics["seed"] = seed

        fixed_metric_rows.append(
            metrics
        )

        pd.DataFrame(
            fixed_metric_rows
        ).to_csv(
            EVAL_ROOT
            / "fixed201_metrics_partial.csv",
            index=False,
            encoding="utf-8-sig",
        )

    convergence_df = pd.DataFrame(
        convergence_rows
    )
    val_global_df = pd.DataFrame(
        val_global_rows
    )
    val_class_df = pd.concat(
        val_class_frames,
        ignore_index=True,
    )
    fixed_df = pd.DataFrame(
        fixed_metric_rows
    )

    convergence_df.to_csv(
        OUT
        / "training_convergence_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    val_global_df.to_csv(
        OUT
        / "validation_global_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )
    val_class_df.to_csv(
        OUT
        / "validation_per_class_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )
    fixed_df.to_csv(
        OUT
        / "fixed201_metrics_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    val_global_summary = mean_std(
        val_global_df
    )
    val_class_summary = mean_std(
        val_class_df,
        group_col="class_name",
    )
    fixed_summary = mean_std(
        fixed_df
    )

    val_global_summary.to_csv(
        OUT
        / "validation_global_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )
    val_class_summary.to_csv(
        OUT
        / "validation_per_class_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )
    fixed_summary.to_csv(
        OUT
        / "fixed201_metrics_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(
        "\n"
        + "=" * 118
    )
    print(
        "RT-DETR-L TRAINING CONVERGENCE AUDIT"
    )
    print(
        "=" * 118
    )
    print(
        convergence_df.to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 118
    )
    print(
        "RT-DETR-L VALIDATION GLOBAL PER SEED"
    )
    print(
        "=" * 118
    )
    print(
        val_global_df.to_string(
            index=False
        )
    )

    print(
        "\nRT-DETR-L VALIDATION GLOBAL MEAN/STD"
    )
    print(
        val_global_summary.to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 118
    )
    print(
        "RT-DETR-L VALIDATION PER-CLASS MEAN/STD"
    )
    print(
        "=" * 118
    )
    print(
        val_class_summary.to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 118
    )
    print(
        "RT-DETR-L FIXED201 SYSTEM METRICS PER SEED"
    )
    print(
        "=" * 118
    )
    print(
        fixed_df.to_string(
            index=False
        )
    )

    print(
        "\nRT-DETR-L FIXED201 SYSTEM METRICS MEAN/STD"
    )
    print(
        fixed_summary.to_string(
            index=False
        )
    )

    print(
        "\nResults:",
        OUT,
    )


if __name__ == "__main__":
    main()
