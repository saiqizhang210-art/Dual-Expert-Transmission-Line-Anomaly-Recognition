from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO


VERSION = "stage11d1_finalize_v1_20260809"

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"
D1 = RUNS / "stage11d1_external_unified_detector_comparison"
B1 = RUNS / "stage11b1_unified_3class_detector_baseline"

OUT = D1 / "finalized_external_comparison"
DATA_YAML = B1 / "dataset_unified_3class" / "data.yaml"

SEEDS = [42, 43, 44]
DEVICE = os.getenv("DEVICE", "0")
IMGSZ = int(os.getenv("IMGSZ", "960"))
VAL_BATCH = int(os.getenv("VAL_BATCH", "1"))
RUN_VAL = int(os.getenv("RUN_VAL", "1"))


def require(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)


def clear_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def external_weight(method: str, seed: int) -> Path:
    return (
        D1
        / "training"
        / method
        / f"seed_{seed}"
        / method
        / "weights"
        / "best.pt"
    )


def yolov8m_weight(seed: int) -> Path:
    return (
        B1
        / "training"
        / f"seed_{seed}"
        / "unified_yolov8m_3class"
        / "weights"
        / "best.pt"
    )


def robust_gflops(model: YOLO, imgsz: int):
    errors = []

    try:
        from ultralytics.utils.torch_utils import get_flops

        value = float(get_flops(model.model, imgsz=imgsz))
        if np.isfinite(value) and value > 0:
            return value, "get_flops", ""
        errors.append(f"get_flops={value}")
    except Exception as exc:
        errors.append(f"get_flops:{exc!r}")

    try:
        info = model.model.info(verbose=False, imgsz=imgsz)
        if isinstance(info, (tuple, list)) and len(info) >= 4:
            value = float(info[-1])
            if np.isfinite(value) and value > 0:
                return value, "model.info(imgsz)", " | ".join(errors)
            errors.append(f"model.info={value}")
    except Exception as exc:
        errors.append(f"model.info:{exc!r}")

    try:
        from ultralytics.utils.torch_utils import get_flops_with_torch_profiler

        value = float(
            get_flops_with_torch_profiler(
                model.model,
                imgsz=imgsz,
            )
        )
        if np.isfinite(value) and value > 0:
            return value, "torch_profiler", " | ".join(errors)
        errors.append(f"torch_profiler={value}")
    except Exception as exc:
        errors.append(f"torch_profiler:{exc!r}")

    return math.nan, "unavailable", " | ".join(errors)


def extract_val_metrics(model: YOLO):
    metrics = model.val(
        data=str(DATA_YAML),
        imgsz=IMGSZ,
        batch=VAL_BATCH,
        device=DEVICE,
        conf=0.001,
        iou=0.70,
        plots=False,
        save_json=False,
        verbose=False,
    )

    names = metrics.names
    if isinstance(names, list):
        names = {i: v for i, v in enumerate(names)}

    box = metrics.box
    row = {
        "val_precision": float(box.mp),
        "val_recall": float(box.mr),
        "val_map50": float(box.map50),
        "val_map50_95": float(box.map),
    }

    ap50 = getattr(box, "ap50", None)
    maps = getattr(box, "maps", None)

    if ap50 is not None:
        ap50 = np.asarray(ap50, dtype=float)
    if maps is not None:
        maps = np.asarray(maps, dtype=float)

    for cid, name in names.items():
        name = str(name)
        cid = int(cid)

        if ap50 is not None and cid < len(ap50):
            row[f"{name}_map50"] = float(ap50[cid])

        if maps is not None and cid < len(maps):
            row[f"{name}_map50_95"] = float(maps[cid])

    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    require(DATA_YAML)

    specs = []

    for seed in SEEDS:
        specs.append(
            (
                "Unified-YOLOv8m-3class",
                seed,
                yolov8m_weight(seed),
            )
        )

    for method in ["YOLO11m_3class", "RTDETR_L_3class"]:
        for seed in SEEDS:
            specs.append(
                (
                    method,
                    seed,
                    external_weight(method, seed),
                )
            )

    rows = []

    print("=" * 110)
    print("Stage 11D-1 finalized：修复GFLOPs并统一threshold-free验证指标")
    print("=" * 110)

    for method, seed, weight in specs:
        require(weight)

        print(f"\n{method} | seed={seed}")

        model = YOLO(str(weight))

        params = int(
            sum(p.numel() for p in model.model.parameters())
        )
        gflops, flops_method, flops_errors = robust_gflops(
            model,
            IMGSZ,
        )

        row = {
            "method": method,
            "seed": seed,
            "parameters": params,
            "gflops": gflops,
            "gflops_method": flops_method,
            "gflops_diagnostics": flops_errors,
            "imgsz": IMGSZ,
        }

        if RUN_VAL:
            row.update(extract_val_metrics(model))

        rows.append(row)

        print(
            f"Params={params / 1e6:.3f}M | "
            f"GFLOPs={gflops} | {flops_method}"
        )

        del model
        clear_memory()

    per_seed = pd.DataFrame(rows)

    per_seed.to_csv(
        OUT / "threshold_free_validation_and_complexity_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    numeric_cols = [
        c
        for c in per_seed.columns
        if c not in {
            "method",
            "seed",
            "gflops_method",
            "gflops_diagnostics",
        }
        and pd.api.types.is_numeric_dtype(per_seed[c])
    ]

    summary_rows = []

    for method, group in per_seed.groupby("method"):
        row = {
            "method": method,
            "n_seeds": int(group["seed"].nunique()),
        }

        for col in numeric_cols:
            values = pd.to_numeric(
                group[col],
                errors="coerce",
            )
            row[f"{col}_mean"] = float(values.mean())
            row[f"{col}_std"] = float(values.std(ddof=1))

        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        OUT / "threshold_free_validation_and_complexity_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    d1_summary = D1 / "external_unified_summary_mean_std_v3.csv"

    if not d1_summary.is_file():
        d1_summary = D1 / "external_unified_summary_mean_std_v2.csv"

    require(d1_summary)

    system = pd.read_csv(d1_summary)

    final_table = system.merge(
        summary,
        on="method",
        how="left",
        validate="one_to_one",
    )

    final_table.to_csv(
        OUT / "paper_ready_external_detector_final_table.csv",
        index=False,
        encoding="utf-8-sig",
    )

    report = {
        "version": VERSION,
        "imgsz": IMGSZ,
        "val_batch": VAL_BATCH,
        "run_val": bool(RUN_VAL),
        "rule": (
            "GFLOPs <= 0 is invalid. Fallback profiling is attempted; "
            "if all methods fail, NaN is reported instead of zero."
        ),
    }

    (
        OUT / "stage11d1_finalize_report.json"
    ).write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 110)
    print("Stage 11D-1 finalized summary")
    print("=" * 110)
    print(summary.to_string(index=False))

    print("\n结果目录：", OUT)


if __name__ == "__main__":
    main()
