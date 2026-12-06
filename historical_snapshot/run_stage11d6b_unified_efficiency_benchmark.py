from __future__ import annotations

import gc
import json
import statistics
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


VERSION = "stage11d6b_unified_efficiency_benchmark_v1_20260819"

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"
OUT = RUNS / "stage11d6b_unified_efficiency_benchmark"

FIXED_MANIFEST = (
    RUNS
    / "stage9b2b_matched_seed_system_ablation_evaluation_v2"
    / "fixed_system_test_manifest.csv"
)

SEED = 44
DEVICE = 0
BATCH = 1
WARMUP_IMAGES = 12
REPEATS = 5
CONF = 0.001
IOU = 0.70
HALF = True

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


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def params_m(model_wrapper) -> float:
    model = model_wrapper.model
    return float(sum(p.numel() for p in model.parameters()) / 1e6)


def corrected_gflops(model_wrapper, imgsz: int) -> float:
    if get_flops is None:
        return float("nan")

    model = model_wrapper.model

    attempts = [
        lambda: get_flops(model, imgsz=imgsz),
        lambda: get_flops(model, imgsz),
        lambda: get_flops(model_wrapper, imgsz=imgsz),
        lambda: get_flops(model_wrapper, imgsz),
    ]

    for fn in attempts:
        try:
            value = fn()
            if value is not None:
                return float(value)
        except Exception:
            continue

    return float("nan")


def consume_predict(model, paths: list[str], imgsz: int) -> None:
    generator = model.predict(
        source=paths,
        imgsz=imgsz,
        batch=BATCH,
        device=DEVICE,
        conf=CONF,
        iou=IOU,
        half=HALF,
        max_det=300,
        save=False,
        verbose=False,
        stream=True,
    )
    for _ in generator:
        pass


def benchmark_single_model(
    name: str,
    model,
    paths: list[str],
    imgsz: int,
) -> tuple[list[dict], dict]:
    warm = paths[: min(WARMUP_IMAGES, len(paths))]

    print(f"\n[{name}] warm-up: {len(warm)} images")
    consume_predict(model, warm, imgsz)
    torch.cuda.synchronize()

    raw = []

    for rep in range(1, REPEATS + 1):
        clear_cuda()
        torch.cuda.reset_peak_memory_stats(DEVICE)

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        consume_predict(model, paths, imgsz)

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        peak_mib = torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)
        latency_ms = elapsed / len(paths) * 1000.0
        throughput = len(paths) / elapsed

        row = {
            "method": name,
            "repeat": rep,
            "n_images": len(paths),
            "elapsed_s": elapsed,
            "latency_ms_per_image": latency_ms,
            "throughput_img_s": throughput,
            "peak_cuda_allocated_mib": peak_mib,
        }
        raw.append(row)

        print(
            f"[{name}] rep={rep}/{REPEATS} | "
            f"latency={latency_ms:.3f} ms/img | "
            f"throughput={throughput:.3f} img/s | "
            f"peak_alloc={peak_mib:.1f} MiB"
        )

    lat = [r["latency_ms_per_image"] for r in raw]
    fps = [r["throughput_img_s"] for r in raw]
    mem = [r["peak_cuda_allocated_mib"] for r in raw]

    summary = {
        "method": name,
        "seed": SEED,
        "precision": "FP16" if HALF else "FP32",
        "batch": BATCH,
        "n_images": len(paths),
        "repeats": REPEATS,
        "latency_ms_mean": float(np.mean(lat)),
        "latency_ms_std": float(np.std(lat, ddof=1)),
        "throughput_mean": float(np.mean(fps)),
        "throughput_std": float(np.std(fps, ddof=1)),
        "peak_cuda_allocated_mib_mean": float(np.mean(mem)),
        "peak_cuda_allocated_mib_std": float(np.std(mem, ddof=1)),
    }

    return raw, summary


def benchmark_a4(
    seg,
    det,
    paths: list[str],
) -> tuple[list[dict], dict]:
    warm = paths[: min(WARMUP_IMAGES, len(paths))]

    print(f"\n[Proposed-A4] warm-up both resident experts: {len(warm)} images")
    consume_predict(seg, warm, 640)
    consume_predict(det, warm, 960)
    torch.cuda.synchronize()

    raw = []

    for rep in range(1, REPEATS + 1):
        clear_cuda()
        torch.cuda.reset_peak_memory_stats(DEVICE)

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        # Formal deployment logic: both experts always run, sequentially measured.
        consume_predict(seg, paths, 640)
        consume_predict(det, paths, 960)

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        peak_mib = torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)
        latency_ms = elapsed / len(paths) * 1000.0
        throughput = len(paths) / elapsed

        row = {
            "method": "Proposed-A4",
            "repeat": rep,
            "n_images": len(paths),
            "elapsed_s": elapsed,
            "latency_ms_per_image": latency_ms,
            "throughput_img_s": throughput,
            "peak_cuda_allocated_mib": peak_mib,
        }
        raw.append(row)

        print(
            f"[Proposed-A4] rep={rep}/{REPEATS} | "
            f"latency={latency_ms:.3f} ms/img | "
            f"throughput={throughput:.3f} img/s | "
            f"peak_alloc={peak_mib:.1f} MiB"
        )

    lat = [r["latency_ms_per_image"] for r in raw]
    fps = [r["throughput_img_s"] for r in raw]
    mem = [r["peak_cuda_allocated_mib"] for r in raw]

    summary = {
        "method": "Proposed-A4",
        "seed": SEED,
        "precision": "FP16" if HALF else "FP32",
        "batch": BATCH,
        "n_images": len(paths),
        "repeats": REPEATS,
        "latency_ms_mean": float(np.mean(lat)),
        "latency_ms_std": float(np.std(lat, ddof=1)),
        "throughput_mean": float(np.mean(fps)),
        "throughput_std": float(np.std(fps, ddof=1)),
        "peak_cuda_allocated_mib_mean": float(np.mean(mem)),
        "peak_cuda_allocated_mib_std": float(np.std(mem, ddof=1)),
    }

    return raw, summary


def resolve_weights() -> dict:
    return {
        "a4_seg": require(
            RUNS
            / "stage7c_3seed_leakage_free_v3"
            / f"seed_{SEED}"
            / "seg_training"
            / f"seg_seed{SEED}"
            / "weights"
            / "best.pt"
        ),
        "a4_det": require(
            RUNS
            / "stage9b2a_matched_seed_pre_hn_baseline_training_v2"
            / f"seed_{SEED}"
            / "det_training"
            / f"baseline_det_seed{SEED}"
            / "weights"
            / "best.pt"
        ),
        "y8": require(
            RUNS
            / "stage11d1e_fully_trained_unified_baselines"
            / "training"
            / "FullyTrained-YOLOv8m"
            / f"seed_{SEED}"
            / "FullyTrained-YOLOv8m"
            / "weights"
            / "best.pt"
        ),
        "y11": require(
            RUNS
            / "stage11d5c_yolo11m_180ep_clean_rerun"
            / "training"
            / f"seed_{SEED}"
            / "FullyTrained-YOLO11m"
            / "weights"
            / "best.pt"
        ),
        "rtd": require(
            RUNS
            / "stage11d5b_v2_stable_fully_trained_rtdetr_l"
            / "training"
            / f"seed_{SEED}"
            / "Stable-FullyTrained-RTDETR-L"
            / "weights"
            / "best.pt"
        ),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark.")

    torch.backends.cudnn.benchmark = True

    OUT.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(require(FIXED_MANIFEST))
    if len(manifest) != 201:
        raise RuntimeError(f"fixed201 rows={len(manifest)}, expected 201")

    paths = manifest["image_path"].astype(str).tolist()
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing fixed201 image: {missing[0]}")

    weights = resolve_weights()

    print("=" * 118)
    print("Stage11D6-B | Unified Efficiency Benchmark")
    print(f"GPU: {torch.cuda.get_device_name(DEVICE)}")
    print(
        f"fixed201={len(paths)} | seed={SEED} | batch={BATCH} | "
        f"precision={'FP16' if HALF else 'FP32'} | repeats={REPEATS}"
    )
    print("Latency includes preprocessing + inference + postprocessing + Python pipeline wall-clock.")
    print("A4 latency is measured sequentially with both experts resident in GPU memory.")
    print("=" * 118)

    raw_rows = []
    summary_rows = []
    complexity_rows = []

    # A4: keep both experts resident simultaneously.
    clear_cuda()
    print("\nLoading Proposed-A4 experts...")
    seg = YOLO(str(weights["a4_seg"]))
    det = YOLO(str(weights["a4_det"]))

    a4_params = params_m(seg) + params_m(det)
    a4_gflops = corrected_gflops(seg, 640) + corrected_gflops(det, 960)

    complexity_rows.append(
        {
            "method": "Proposed-A4",
            "parameters_m": a4_params,
            "gflops": a4_gflops,
            "input_protocol": "Seg 640 + Det 960",
            "execution": "sequential, both experts resident",
        }
    )

    raw, summary = benchmark_a4(seg, det, paths)
    raw_rows.extend(raw)
    summary_rows.append(summary)

    del seg, det
    clear_cuda()

    # Unified YOLOv8m.
    print("\nLoading Fully-YOLOv8m...")
    y8 = YOLO(str(weights["y8"]))
    complexity_rows.append(
        {
            "method": "Fully-YOLOv8m",
            "parameters_m": params_m(y8),
            "gflops": corrected_gflops(y8, 960),
            "input_protocol": "960",
            "execution": "single unified detector",
        }
    )
    raw, summary = benchmark_single_model("Fully-YOLOv8m", y8, paths, 960)
    raw_rows.extend(raw)
    summary_rows.append(summary)
    del y8
    clear_cuda()

    # YOLO11m-180.
    print("\nLoading YOLO11m-180...")
    y11 = YOLO(str(weights["y11"]))
    complexity_rows.append(
        {
            "method": "YOLO11m-180",
            "parameters_m": params_m(y11),
            "gflops": corrected_gflops(y11, 960),
            "input_protocol": "960",
            "execution": "single unified detector",
        }
    )
    raw, summary = benchmark_single_model("YOLO11m-180", y11, paths, 960)
    raw_rows.extend(raw)
    summary_rows.append(summary)
    del y11
    clear_cuda()

    # RT-DETR-L-120.
    print("\nLoading RTDETR-L-120...")
    rtd = RTDETR(str(weights["rtd"]))
    complexity_rows.append(
        {
            "method": "RTDETR-L-120",
            "parameters_m": params_m(rtd),
            "gflops": corrected_gflops(rtd, 960),
            "input_protocol": "960",
            "execution": "single unified detector",
        }
    )
    raw, summary = benchmark_single_model("RTDETR-L-120", rtd, paths, 960)
    raw_rows.extend(raw)
    summary_rows.append(summary)
    del rtd
    clear_cuda()

    raw_df = pd.DataFrame(raw_rows)
    summary_df = pd.DataFrame(summary_rows)
    complexity_df = pd.DataFrame(complexity_rows)

    # Preserve requested method order.
    order_map = {name: i for i, name in enumerate(METHOD_ORDER)}
    summary_df["_order"] = summary_df["method"].map(order_map)
    summary_df = summary_df.sort_values("_order").drop(columns="_order")
    complexity_df["_order"] = complexity_df["method"].map(order_map)
    complexity_df = complexity_df.sort_values("_order").drop(columns="_order")

    paper = summary_df.merge(complexity_df, on="method", how="left")
    paper = paper[
        [
            "method",
            "parameters_m",
            "gflops",
            "latency_ms_mean",
            "latency_ms_std",
            "throughput_mean",
            "throughput_std",
            "peak_cuda_allocated_mib_mean",
            "peak_cuda_allocated_mib_std",
            "precision",
            "batch",
            "input_protocol",
            "execution",
        ]
    ]

    # Relative cost vs unified YOLOv8m for discussion.
    y8_row = paper[paper["method"] == "Fully-YOLOv8m"].iloc[0]
    paper["latency_ratio_vs_y8"] = paper["latency_ms_mean"] / y8_row["latency_ms_mean"]
    paper["params_ratio_vs_y8"] = paper["parameters_m"] / y8_row["parameters_m"]
    paper["gflops_ratio_vs_y8"] = paper["gflops"] / y8_row["gflops"]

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
        "batch": BATCH,
        "half": HALF,
        "warmup_images": WARMUP_IMAGES,
        "repeats": REPEATS,
        "conf": CONF,
        "iou": IOU,
        "fixed_manifest": str(FIXED_MANIFEST),
        "weights": {k: str(v) for k, v in weights.items()},
        "latency_definition": (
            "Wall-clock preprocessing + inference + postprocessing over fixed201; "
            "A4 sequentially runs Seg640 then Det960 with both experts resident."
        ),
    }
    (OUT / "benchmark_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 118)
    print("FINAL PAPER EFFICIENCY TABLE")
    print("=" * 118)
    print(paper.to_string(index=False))
    print("\nResults:", OUT)


if __name__ == "__main__":
    main()
