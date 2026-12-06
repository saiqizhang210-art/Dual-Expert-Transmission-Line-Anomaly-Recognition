from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO, RTDETR

try:
    from ultralytics.utils.torch_utils import get_flops
except Exception:
    get_flops = None


VERSION = "stage11d6b_v3_strict_single_image_efficiency_20260819"

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"
OUT = RUNS / "stage11d6b_v3_strict_single_image_efficiency"

FIXED_MANIFEST = (
    RUNS
    / "stage9b2b_matched_seed_system_ablation_evaluation_v2"
    / "fixed_system_test_manifest.csv"
)

SEED = 44
DEVICE = 0
HALF = True
CONF = 0.001
IOU = 0.70

SHORT_WARMUP_IMAGES = 12
FULLSET_PRIMING_PASSES = 1
RECORDED_REPEATS = 5

METHOD_ORDER = [
    "Proposed-A4",
    "Fully-YOLOv8m",
    "YOLO11m-180",
    "RTDETR-L-120",
]


def require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def params_m(wrapper) -> float:
    return float(sum(p.numel() for p in wrapper.model.parameters()) / 1e6)


def corrected_gflops(wrapper, imgsz: int) -> float:
    if get_flops is None:
        return float("nan")

    attempts = [
        lambda: get_flops(wrapper.model, imgsz=imgsz),
        lambda: get_flops(wrapper.model, imgsz),
        lambda: get_flops(wrapper, imgsz=imgsz),
        lambda: get_flops(wrapper, imgsz),
    ]
    for fn in attempts:
        try:
            value = fn()
            if value is not None:
                return float(value)
        except Exception:
            pass
    return float("nan")


def predict_one(model, image_path: str, imgsz: int) -> None:
    # IMPORTANT: a single string path is supplied on every call.
    # This guarantees true batch-1 inference and avoids Ultralytics treating
    # a Python list of image paths as an in-memory image batch.
    results = model.predict(
        source=image_path,
        imgsz=imgsz,
        device=DEVICE,
        conf=CONF,
        iou=IOU,
        half=HALF,
        max_det=300,
        save=False,
        verbose=False,
        stream=False,
    )
    del results


def pass_single(model, paths: list[str], imgsz: int) -> None:
    for p in paths:
        predict_one(model, p, imgsz)


def pass_a4(seg, det, paths: list[str]) -> None:
    # Formal deployment logic: every image is processed by both experts.
    # Both models remain resident; execution is sequential per image.
    for p in paths:
        predict_one(seg, p, 640)
        predict_one(det, p, 960)


def warm_prime_single(model, paths: list[str], imgsz: int, name: str) -> None:
    short = paths[: min(SHORT_WARMUP_IMAGES, len(paths))]
    print(f"[{name}] short warm-up: {len(short)} true single-image calls")
    pass_single(model, short, imgsz)
    sync_cuda()

    for i in range(FULLSET_PRIMING_PASSES):
        print(f"[{name}] unrecorded fixed201 priming pass {i+1}/{FULLSET_PRIMING_PASSES}")
        pass_single(model, paths, imgsz)
        sync_cuda()


def warm_prime_a4(seg, det, paths: list[str]) -> None:
    short = paths[: min(SHORT_WARMUP_IMAGES, len(paths))]
    print(f"[Proposed-A4] short warm-up: {len(short)} true single-image calls")
    pass_a4(seg, det, short)
    sync_cuda()

    for i in range(FULLSET_PRIMING_PASSES):
        print(
            f"[Proposed-A4] unrecorded fixed201 priming pass "
            f"{i+1}/{FULLSET_PRIMING_PASSES}"
        )
        pass_a4(seg, det, paths)
        sync_cuda()


def record_single(model, paths: list[str], imgsz: int, name: str) -> list[dict]:
    rows = []

    for rep in range(1, RECORDED_REPEATS + 1):
        torch.cuda.reset_peak_memory_stats(DEVICE)
        sync_cuda()
        t0 = time.perf_counter()

        pass_single(model, paths, imgsz)

        sync_cuda()
        elapsed = time.perf_counter() - t0

        row = {
            "method": name,
            "repeat": rep,
            "n_images": len(paths),
            "latency_ms_per_image": elapsed / len(paths) * 1000.0,
            "throughput_img_s": len(paths) / elapsed,
            "peak_cuda_allocated_mib": (
                torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)
            ),
        }
        rows.append(row)

        print(
            f"[{name}] rep={rep}/{RECORDED_REPEATS} | "
            f"latency={row['latency_ms_per_image']:.3f} ms/img | "
            f"throughput={row['throughput_img_s']:.3f} img/s | "
            f"peak_alloc={row['peak_cuda_allocated_mib']:.1f} MiB"
        )

    return rows


def record_a4(seg, det, paths: list[str]) -> list[dict]:
    rows = []

    for rep in range(1, RECORDED_REPEATS + 1):
        torch.cuda.reset_peak_memory_stats(DEVICE)
        sync_cuda()
        t0 = time.perf_counter()

        pass_a4(seg, det, paths)

        sync_cuda()
        elapsed = time.perf_counter() - t0

        row = {
            "method": "Proposed-A4",
            "repeat": rep,
            "n_images": len(paths),
            "latency_ms_per_image": elapsed / len(paths) * 1000.0,
            "throughput_img_s": len(paths) / elapsed,
            "peak_cuda_allocated_mib": (
                torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)
            ),
        }
        rows.append(row)

        print(
            f"[Proposed-A4] rep={rep}/{RECORDED_REPEATS} | "
            f"latency={row['latency_ms_per_image']:.3f} ms/img | "
            f"throughput={row['throughput_img_s']:.3f} img/s | "
            f"peak_alloc={row['peak_cuda_allocated_mib']:.1f} MiB"
        )

    return rows


def summarize(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    return {
        "method": str(df["method"].iloc[0]),
        "seed": SEED,
        "precision": "FP16" if HALF else "FP32",
        "batch": 1,
        "n_images": int(df["n_images"].iloc[0]),
        "repeats": len(df),
        "latency_ms_mean": float(df["latency_ms_per_image"].mean()),
        "latency_ms_std": float(df["latency_ms_per_image"].std(ddof=1)),
        "throughput_mean": float(df["throughput_img_s"].mean()),
        "throughput_std": float(df["throughput_img_s"].std(ddof=1)),
        "peak_cuda_allocated_mib_mean": float(df["peak_cuda_allocated_mib"].mean()),
        "peak_cuda_allocated_mib_std": float(df["peak_cuda_allocated_mib"].std(ddof=1)),
    }


def resolve_weights() -> dict[str, Path]:
    return {
        "a4_seg": require(
            RUNS / "stage7c_3seed_leakage_free_v3"
            / f"seed_{SEED}" / "seg_training" / f"seg_seed{SEED}"
            / "weights" / "best.pt"
        ),
        "a4_det": require(
            RUNS / "stage9b2a_matched_seed_pre_hn_baseline_training_v2"
            / f"seed_{SEED}" / "det_training" / f"baseline_det_seed{SEED}"
            / "weights" / "best.pt"
        ),
        "y8": require(
            RUNS / "stage11d1e_fully_trained_unified_baselines"
            / "training" / "FullyTrained-YOLOv8m"
            / f"seed_{SEED}" / "FullyTrained-YOLOv8m"
            / "weights" / "best.pt"
        ),
        "y11": require(
            RUNS / "stage11d5c_yolo11m_180ep_clean_rerun"
            / "training" / f"seed_{SEED}" / "FullyTrained-YOLO11m"
            / "weights" / "best.pt"
        ),
        "rtd": require(
            RUNS / "stage11d5b_v2_stable_fully_trained_rtdetr_l"
            / "training" / f"seed_{SEED}" / "Stable-FullyTrained-RTDETR-L"
            / "weights" / "best.pt"
        ),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    torch.backends.cudnn.benchmark = True
    OUT.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(require(FIXED_MANIFEST))
    if len(manifest) != 201:
        raise RuntimeError(f"fixed201 rows={len(manifest)}, expected 201")

    paths = manifest["image_path"].astype(str).tolist()
    for p in paths:
        require(Path(p))

    w = resolve_weights()

    print("=" * 118)
    print("Stage11D6-B-V3 | STRICT TRUE-BATCH-1 STEADY-STATE EFFICIENCY")
    print(f"GPU: {torch.cuda.get_device_name(DEVICE)}")
    print(
        f"fixed201={len(paths)} | seed={SEED} | TRUE batch=1 | "
        f"precision={'FP16' if HALF else 'FP32'} | repeats={RECORDED_REPEATS}"
    )
    print(
        "Each prediction call receives exactly ONE image path. "
        "No Python list is passed as inference source."
    )
    print(
        f"Protocol: {SHORT_WARMUP_IMAGES} single-image warm-up calls + "
        f"{FULLSET_PRIMING_PASSES} unrecorded fixed201 priming pass + "
        f"{RECORDED_REPEATS} recorded fixed201 passes."
    )
    print("CUDA cache is not emptied between recorded repeats.")
    print("A4: Seg640 + Det960, both experts resident, sequential per image.")
    print("=" * 118)

    raw_rows = []
    summary_rows = []
    complexity_rows = []

    # Proposed A4
    release_cuda()
    print("\nLoading Proposed-A4...")
    seg = YOLO(str(w["a4_seg"]))
    det = YOLO(str(w["a4_det"]))

    complexity_rows.append(
        {
            "method": "Proposed-A4",
            "parameters_m": params_m(seg) + params_m(det),
            "gflops": corrected_gflops(seg, 640) + corrected_gflops(det, 960),
            "input_protocol": "Seg640 + Det960",
            "execution": "both resident; sequential per image",
        }
    )

    warm_prime_a4(seg, det, paths)
    rows = record_a4(seg, det, paths)
    raw_rows.extend(rows)
    summary_rows.append(summarize(rows))

    del seg, det
    release_cuda()

    # Fully YOLOv8m
    print("\nLoading Fully-YOLOv8m...")
    model = YOLO(str(w["y8"]))
    complexity_rows.append(
        {
            "method": "Fully-YOLOv8m",
            "parameters_m": params_m(model),
            "gflops": corrected_gflops(model, 960),
            "input_protocol": "960",
            "execution": "single unified detector",
        }
    )

    warm_prime_single(model, paths, 960, "Fully-YOLOv8m")
    rows = record_single(model, paths, 960, "Fully-YOLOv8m")
    raw_rows.extend(rows)
    summary_rows.append(summarize(rows))

    del model
    release_cuda()

    # YOLO11m
    print("\nLoading YOLO11m-180...")
    model = YOLO(str(w["y11"]))
    complexity_rows.append(
        {
            "method": "YOLO11m-180",
            "parameters_m": params_m(model),
            "gflops": corrected_gflops(model, 960),
            "input_protocol": "960",
            "execution": "single unified detector",
        }
    )

    warm_prime_single(model, paths, 960, "YOLO11m-180")
    rows = record_single(model, paths, 960, "YOLO11m-180")
    raw_rows.extend(rows)
    summary_rows.append(summarize(rows))

    del model
    release_cuda()

    # RT-DETR-L
    print("\nLoading RTDETR-L-120...")
    model = RTDETR(str(w["rtd"]))
    complexity_rows.append(
        {
            "method": "RTDETR-L-120",
            "parameters_m": params_m(model),
            "gflops": corrected_gflops(model, 960),
            "input_protocol": "960",
            "execution": "single unified detector",
        }
    )

    warm_prime_single(model, paths, 960, "RTDETR-L-120")
    rows = record_single(model, paths, 960, "RTDETR-L-120")
    raw_rows.extend(rows)
    summary_rows.append(summarize(rows))

    del model
    release_cuda()

    raw_df = pd.DataFrame(raw_rows)
    summary_df = pd.DataFrame(summary_rows)
    complexity_df = pd.DataFrame(complexity_rows)

    order = {name: i for i, name in enumerate(METHOD_ORDER)}

    summary_df["_order"] = summary_df["method"].map(order)
    summary_df = summary_df.sort_values("_order").drop(columns="_order")

    complexity_df["_order"] = complexity_df["method"].map(order)
    complexity_df = complexity_df.sort_values("_order").drop(columns="_order")

    paper = summary_df.merge(complexity_df, on="method", how="left")

    y8 = paper[paper["method"] == "Fully-YOLOv8m"].iloc[0]
    paper["latency_ratio_vs_y8"] = paper["latency_ms_mean"] / y8["latency_ms_mean"]
    paper["params_ratio_vs_y8"] = paper["parameters_m"] / y8["parameters_m"]
    paper["gflops_ratio_vs_y8"] = paper["gflops"] / y8["gflops"]

    raw_df.to_csv(
        OUT / "efficiency_raw_repeats.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary_df.to_csv(
        OUT / "efficiency_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    complexity_df.to_csv(
        OUT / "complexity_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    paper.to_csv(
        OUT / "paper_efficiency_table.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metadata = {
        "version": VERSION,
        "gpu": torch.cuda.get_device_name(DEVICE),
        "torch": torch.__version__,
        "seed_weight": SEED,
        "n_images": len(paths),
        "true_batch": 1,
        "precision": "FP16" if HALF else "FP32",
        "short_warmup_images": SHORT_WARMUP_IMAGES,
        "fullset_priming_passes": FULLSET_PRIMING_PASSES,
        "recorded_repeats": RECORDED_REPEATS,
        "source_protocol": "one image path string per model.predict call",
        "latency_definition": (
            "steady-state wall-clock image loading + preprocessing + inference + "
            "postprocessing; A4 sequential Seg640 then Det960 per image"
        ),
    }

    (OUT / "benchmark_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 118)
    print("FINAL STRICT BATCH-1 PAPER EFFICIENCY TABLE")
    print("=" * 118)
    print(paper.to_string(index=False))
    print("\nResults:", OUT)


if __name__ == "__main__":
    main()
