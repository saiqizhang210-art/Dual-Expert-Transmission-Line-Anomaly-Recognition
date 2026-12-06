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


VERSION = "stage11d6b_v2_steady_state_efficiency_benchmark_20260819"

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"
OUT = RUNS / "stage11d6b_v2_steady_state_efficiency_benchmark"

FIXED_MANIFEST = (
    RUNS
    / "stage9b2b_matched_seed_system_ablation_evaluation_v2"
    / "fixed_system_test_manifest.csv"
)

SEED = 44
DEVICE = 0
BATCH = 1
SHORT_WARMUP_IMAGES = 12
FULLSET_PRIMING_PASSES = 1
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


def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def clear_once() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def params_m(model_wrapper) -> float:
    return float(sum(p.numel() for p in model_wrapper.model.parameters()) / 1e6)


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
            pass
    return float("nan")


def consume_predict(model, paths: list[str], imgsz: int) -> None:
    gen = model.predict(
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
    for _ in gen:
        pass


def warm_and_prime_single(model, paths: list[str], imgsz: int, name: str) -> None:
    short = paths[: min(SHORT_WARMUP_IMAGES, len(paths))]
    print(f"[{name}] short warm-up: {len(short)} images")
    consume_predict(model, short, imgsz)
    sync_cuda()

    for p in range(1, FULLSET_PRIMING_PASSES + 1):
        print(f"[{name}] unrecorded full-set priming pass {p}/{FULLSET_PRIMING_PASSES}")
        consume_predict(model, paths, imgsz)
        sync_cuda()


def warm_and_prime_a4(seg, det, paths: list[str]) -> None:
    short = paths[: min(SHORT_WARMUP_IMAGES, len(paths))]
    print(f"[Proposed-A4] short warm-up: {len(short)} images")
    consume_predict(seg, short, 640)
    consume_predict(det, short, 960)
    sync_cuda()

    for p in range(1, FULLSET_PRIMING_PASSES + 1):
        print(
            f"[Proposed-A4] unrecorded full-set priming pass "
            f"{p}/{FULLSET_PRIMING_PASSES}"
        )
        consume_predict(seg, paths, 640)
        consume_predict(det, paths, 960)
        sync_cuda()


def recorded_single(model, paths: list[str], imgsz: int, name: str) -> list[dict]:
    rows = []
    for rep in range(1, REPEATS + 1):
        # Important: do NOT empty CUDA cache between recorded repeats.
        # We measure steady-state deployment latency with the model already resident.
        torch.cuda.reset_peak_memory_stats(DEVICE)
        sync_cuda()
        t0 = time.perf_counter()

        consume_predict(model, paths, imgsz)

        sync_cuda()
        elapsed = time.perf_counter() - t0

        row = {
            "method": name,
            "repeat": rep,
            "n_images": len(paths),
            "elapsed_s": elapsed,
            "latency_ms_per_image": elapsed / len(paths) * 1000.0,
            "throughput_img_s": len(paths) / elapsed,
            "peak_cuda_allocated_mib": (
                torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)
            ),
        }
        rows.append(row)

        print(
            f"[{name}] rep={rep}/{REPEATS} | "
            f"latency={row['latency_ms_per_image']:.3f} ms/img | "
            f"throughput={row['throughput_img_s']:.3f} img/s | "
            f"peak_alloc={row['peak_cuda_allocated_mib']:.1f} MiB"
        )
    return rows


def recorded_a4(seg, det, paths: list[str]) -> list[dict]:
    rows = []
    for rep in range(1, REPEATS + 1):
        torch.cuda.reset_peak_memory_stats(DEVICE)
        sync_cuda()
        t0 = time.perf_counter()

        consume_predict(seg, paths, 640)
        consume_predict(det, paths, 960)

        sync_cuda()
        elapsed = time.perf_counter() - t0

        row = {
            "method": "Proposed-A4",
            "repeat": rep,
            "n_images": len(paths),
            "elapsed_s": elapsed,
            "latency_ms_per_image": elapsed / len(paths) * 1000.0,
            "throughput_img_s": len(paths) / elapsed,
            "peak_cuda_allocated_mib": (
                torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)
            ),
        }
        rows.append(row)

        print(
            f"[Proposed-A4] rep={rep}/{REPEATS} | "
            f"latency={row['latency_ms_per_image']:.3f} ms/img | "
            f"throughput={row['throughput_img_s']:.3f} img/s | "
            f"peak_alloc={row['peak_cuda_allocated_mib']:.1f} MiB"
        )
    return rows


def summarize(rows: list[dict], method: str) -> dict:
    g = pd.DataFrame(rows)
    return {
        "method": method,
        "seed": SEED,
        "precision": "FP16" if HALF else "FP32",
        "batch": BATCH,
        "n_images": int(g["n_images"].iloc[0]),
        "repeats": len(g),
        "latency_ms_mean": float(g["latency_ms_per_image"].mean()),
        "latency_ms_std": float(g["latency_ms_per_image"].std(ddof=1)),
        "throughput_mean": float(g["throughput_img_s"].mean()),
        "throughput_std": float(g["throughput_img_s"].std(ddof=1)),
        "peak_cuda_allocated_mib_mean": float(
            g["peak_cuda_allocated_mib"].mean()
        ),
        "peak_cuda_allocated_mib_std": float(
            g["peak_cuda_allocated_mib"].std(ddof=1)
        ),
    }


def weights() -> dict[str, Path]:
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
        raise RuntimeError("CUDA required")

    torch.backends.cudnn.benchmark = True
    OUT.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(require(FIXED_MANIFEST))
    if len(manifest) != 201:
        raise RuntimeError(f"fixed201 rows={len(manifest)}, expected 201")

    paths = manifest["image_path"].astype(str).tolist()
    for p in paths:
        require(Path(p))

    w = weights()

    print("=" * 118)
    print("Stage11D6-B-V2 | Steady-State Unified Efficiency Benchmark")
    print(f"GPU: {torch.cuda.get_device_name(DEVICE)}")
    print(
        f"fixed201={len(paths)} | seed={SEED} | batch={BATCH} | "
        f"precision={'FP16' if HALF else 'FP32'} | recorded repeats={REPEATS}"
    )
    print(
        f"Protocol: {SHORT_WARMUP_IMAGES}-image short warm-up + "
        f"{FULLSET_PRIMING_PASSES} unrecorded full fixed201 priming pass, "
        f"then {REPEATS} recorded steady-state passes."
    )
    print("CUDA cache is NOT emptied between recorded repeats.")
    print("A4 = Seg640 + Det960 sequentially, both experts resident.")
    print("=" * 118)

    raw_rows = []
    summaries = []
    complexity = []

    # A4
    clear_once()
    print("\nLoading Proposed-A4 experts...")
    seg = YOLO(str(w["a4_seg"]))
    det = YOLO(str(w["a4_det"]))

    complexity.append(
        {
            "method": "Proposed-A4",
            "parameters_m": params_m(seg) + params_m(det),
            "gflops": corrected_gflops(seg, 640) + corrected_gflops(det, 960),
            "input_protocol": "Seg 640 + Det 960",
            "execution": "sequential, both experts resident",
        }
    )
    warm_and_prime_a4(seg, det, paths)
    rows = recorded_a4(seg, det, paths)
    raw_rows.extend(rows)
    summaries.append(summarize(rows, "Proposed-A4"))
    del seg, det
    clear_once()

    # Fully-YOLOv8m
    print("\nLoading Fully-YOLOv8m...")
    model = YOLO(str(w["y8"]))
    complexity.append(
        {
            "method": "Fully-YOLOv8m",
            "parameters_m": params_m(model),
            "gflops": corrected_gflops(model, 960),
            "input_protocol": "960",
            "execution": "single unified detector",
        }
    )
    warm_and_prime_single(model, paths, 960, "Fully-YOLOv8m")
    rows = recorded_single(model, paths, 960, "Fully-YOLOv8m")
    raw_rows.extend(rows)
    summaries.append(summarize(rows, "Fully-YOLOv8m"))
    del model
    clear_once()

    # YOLO11m
    print("\nLoading YOLO11m-180...")
    model = YOLO(str(w["y11"]))
    complexity.append(
        {
            "method": "YOLO11m-180",
            "parameters_m": params_m(model),
            "gflops": corrected_gflops(model, 960),
            "input_protocol": "960",
            "execution": "single unified detector",
        }
    )
    warm_and_prime_single(model, paths, 960, "YOLO11m-180")
    rows = recorded_single(model, paths, 960, "YOLO11m-180")
    raw_rows.extend(rows)
    summaries.append(summarize(rows, "YOLO11m-180"))
    del model
    clear_once()

    # RT-DETR-L
    print("\nLoading RTDETR-L-120...")
    model = RTDETR(str(w["rtd"]))
    complexity.append(
        {
            "method": "RTDETR-L-120",
            "parameters_m": params_m(model),
            "gflops": corrected_gflops(model, 960),
            "input_protocol": "960",
            "execution": "single unified detector",
        }
    )
    warm_and_prime_single(model, paths, 960, "RTDETR-L-120")
    rows = recorded_single(model, paths, 960, "RTDETR-L-120")
    raw_rows.extend(rows)
    summaries.append(summarize(rows, "RTDETR-L-120"))
    del model
    clear_once()

    raw_df = pd.DataFrame(raw_rows)
    summary_df = pd.DataFrame(summaries)
    complexity_df = pd.DataFrame(complexity)

    order = {m: i for i, m in enumerate(METHOD_ORDER)}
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
        OUT / "efficiency_raw_recorded_repeats.csv",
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
        "precision": "FP16" if HALF else "FP32",
        "short_warmup_images": SHORT_WARMUP_IMAGES,
        "fullset_priming_passes": FULLSET_PRIMING_PASSES,
        "recorded_repeats": REPEATS,
        "cache_cleared_between_recorded_repeats": False,
        "latency_definition": (
            "steady-state wall-clock preprocessing + inference + postprocessing; "
            "A4 sequential Seg640 then Det960 with both experts resident"
        ),
    }
    (OUT / "benchmark_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 118)
    print("FINAL STEADY-STATE PAPER EFFICIENCY TABLE")
    print("=" * 118)
    print(paper.to_string(index=False))
    print("\nResults:", OUT)


if __name__ == "__main__":
    main()
