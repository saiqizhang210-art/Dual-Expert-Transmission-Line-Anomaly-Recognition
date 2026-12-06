from __future__ import annotations

import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO


VERSION = "stage11d1_v3_robust_resume_20260809"

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

STAGE9B2B = RUNS / "stage9b2b_matched_seed_system_ablation_evaluation_v2"
STAGE11B1 = RUNS / "stage11b1_unified_3class_detector_baseline"
STAGE11B2 = RUNS / "stage11b2_paired_statistics_and_efficiency"
OUT = RUNS / "stage11d1_external_unified_detector_comparison"

DATA_YAML = STAGE11B1 / "dataset_unified_3class" / "data.yaml"
FIXED_MANIFEST = STAGE9B2B / "fixed_system_test_manifest.csv"
CONFUSION_COUNTS = STAGE9B2B / "confusion_counts_all_variants.csv"
A4_UNIFIED_EXISTING = STAGE11B2 / "paper_ready_a4_vs_unified_accuracy_efficiency.csv"

SEEDS = [42, 43, 44]

DEVICE = os.getenv("DEVICE", "0")
WORKERS = int(os.getenv("WORKERS", "8"))
EPOCHS = int(os.getenv("EPOCHS", "25"))
PATIENCE = int(os.getenv("PATIENCE", "10"))
IMGSZ = int(os.getenv("IMGSZ", "960"))

YOLO11_TRAIN_BATCH = int(os.getenv("YOLO11_TRAIN_BATCH", "8"))
RTDETR_TRAIN_BATCH = int(os.getenv("RTDETR_TRAIN_BATCH", "4"))

# Accuracy evaluation can use different batch sizes because no threshold/model is changed.
YOLO11_EVAL_BATCH = int(os.getenv("YOLO11_EVAL_BATCH", "8"))
RTDETR_EVAL_BATCH = int(os.getenv("RTDETR_EVAL_BATCH", "1"))

# For cross-architecture efficiency, use the SAME batch=1 for all external unified models.
BENCH_BATCH = int(os.getenv("BENCH_BATCH", "1"))
BENCH_REPEATS = int(os.getenv("BENCH_REPEATS", "3"))
WARMUP_IMAGES = int(os.getenv("WARMUP_IMAGES", "4"))

PREDICT_CONF = float(os.getenv("PREDICT_CONF", "0.001"))
PREDICT_IOU = float(os.getenv("PREDICT_IOU", "0.70"))

TAU_B = float(os.getenv("TAU_B", "0.30"))
TAU_F = float(os.getenv("TAU_F", "0.25"))
TAU_N = float(os.getenv("TAU_N", "0.25"))

REUSE_EXISTING = int(os.getenv("REUSE_EXISTING", "1"))
DO_BENCHMARK = int(os.getenv("DO_BENCHMARK", "1"))

MODEL_SPECS = {
    "YOLO11m_3class": {
        "init": os.getenv("YOLO11_INIT", "yolo11m.pt"),
        "train_batch": YOLO11_TRAIN_BATCH,
        "eval_batch": YOLO11_EVAL_BATCH,
    },
    "RTDETR_L_3class": {
        "init": os.getenv("RTDETR_INIT", "rtdetr-l.pt"),
        "train_batch": RTDETR_TRAIN_BATCH,
        "eval_batch": RTDETR_EVAL_BATCH,
    },
}

METRIC_COLUMNS = [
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


def require(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def normalize_class(value: Any) -> str:
    s = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    mp = {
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
    return mp.get(s, s)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gt_mapping() -> dict[str, str]:
    require(CONFUSION_COUNTS)
    frame = pd.read_csv(CONFUSION_COUNTS)

    mapping: dict[str, str] = {}
    for _, row in frame[["gt", "gt_name"]].drop_duplicates().iterrows():
        key = str(row["gt"]).strip()
        val = normalize_class(row["gt_name"])
        if val not in {"broken", "foreign", "bird", "normal"}:
            raise RuntimeError(f"未知gt_name={row['gt_name']}")
        if key in mapping and mapping[key] != val:
            raise RuntimeError(f"gt={key}映射冲突")
        mapping[key] = val
    return mapping


def load_fixed() -> pd.DataFrame:
    require(FIXED_MANIFEST)
    fixed = pd.read_csv(FIXED_MANIFEST).copy()

    if len(fixed) != 201:
        raise RuntimeError(f"固定测试集应为201张，当前={len(fixed)}")

    mp = gt_mapping()
    fixed["gt_key"] = fixed["gt"].astype(str).str.strip()
    fixed["gt_name"] = fixed["gt_key"].map(mp)

    if fixed["gt_name"].isna().any():
        raise RuntimeError("固定测试集存在无法映射GT")

    missing = [p for p in fixed["image_path"].astype(str) if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"固定测试集缺失{len(missing)}张")

    counts = fixed["gt_name"].value_counts().to_dict()
    if counts.get("normal", 0) != 115:
        raise RuntimeError(f"正常图应为115张，当前={counts}")
    if sum(counts.get(k, 0) for k in ["broken", "foreign", "bird"]) != 86:
        raise RuntimeError(f"异常图应为86张，当前={counts}")

    return fixed


def training_dir(method: str, seed: int) -> Path:
    return OUT / "training" / method / f"seed_{seed}" / method


def best_weight(method: str, seed: int) -> Path:
    return training_dir(method, seed) / "weights" / "best.pt"


def last_weight(method: str, seed: int) -> Path:
    return training_dir(method, seed) / "weights" / "last.pt"


def results_csv(method: str, seed: int) -> Path:
    return training_dir(method, seed) / "results.csv"


def completed_epoch_rows(method: str, seed: int) -> int:
    path = results_csv(method, seed)
    if not path.is_file():
        return 0

    try:
        return int(len(pd.read_csv(path)))
    except Exception:
        return 0


def checkpoint_state(path: Path) -> dict[str, Any]:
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
            optimizer = ckpt.get("optimizer")

            state["epoch"] = (
                int(epoch)
                if epoch is not None
                else None
            )
            state["optimizer_present"] = optimizer is not None

            # Ultralytics strips optimizer from a normally completed run.
            # Interrupted training keeps a resumable optimizer/epoch state.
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


def train_one(method: str, seed: int) -> Path:
    spec = MODEL_SPECS[method]
    best = best_weight(method, seed)
    last = last_weight(method, seed)

    rows_before = completed_epoch_rows(
        method,
        seed,
    )
    last_state = checkpoint_state(last)

    if REUSE_EXISTING and best.is_file():
        # A normally finished Ultralytics run has a stripped final last.pt.
        if last_state.get("finalized", False):
            print(
                f"完整模型复用：{method} seed={seed} | "
                f"results_rows={rows_before} | {best}"
            )
            return best.resolve()

        # During an interrupted run, last.pt still carries optimizer state.
        if (
            last.is_file()
            and last_state.get("optimizer_present", False)
            and last_state.get("epoch") is not None
            and int(last_state["epoch"]) >= 0
        ):
            print("\n" + "=" * 118)
            print(
                f"检测到中断训练：{method} seed={seed} | "
                f"results_rows={rows_before} | "
                f"checkpoint_epoch={last_state['epoch']}"
            )
            print(f"从 last.pt 原位继续：{last}")
            print("=" * 118)

            clear_memory()

            model = YOLO(str(last))
            model.train(
                resume=True,
            )

            del model
            clear_memory()

            if not best.is_file():
                raise FileNotFoundError(best)

            final_state = checkpoint_state(last)

            if not final_state.get("finalized", False):
                raise RuntimeError(
                    f"{method} seed={seed} resume结束后"
                    "last.pt仍未进入finalized状态"
                )

            print(
                f"断点续训完成：{method} seed={seed} | "
                f"results_rows={completed_epoch_rows(method, seed)}"
            )

            return best.resolve()

        # Conservative fallback: if there is a best.pt but the checkpoint
        # state is unreadable, only reuse when the requested epochs are present.
        if rows_before >= EPOCHS:
            print(
                f"完整模型复用（results.csv确认）："
                f"{method} seed={seed} | "
                f"{rows_before}/{EPOCHS} | {best}"
            )
            return best.resolve()

        print(
            f"警告：{method} seed={seed}存在best.pt，"
            f"但无法确认训练完成；将重新训练该seed。"
        )

    set_seed(seed)
    clear_memory()

    print("\n" + "=" * 118)
    print(f"训练 {method} | seed={seed}")
    print("=" * 118)
    print(
        f"init={spec['init']} | imgsz={IMGSZ} | "
        f"batch={spec['train_batch']} | epochs={EPOCHS}"
    )

    model = YOLO(spec["init"])
    model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        patience=PATIENCE,
        imgsz=IMGSZ,
        batch=spec["train_batch"],
        device=DEVICE,
        workers=WORKERS,
        seed=seed,
        deterministic=True,
        optimizer="auto",
        amp=True,
        cache=False,
        project=str(OUT / "training" / method / f"seed_{seed}"),
        name=method,
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    del model
    clear_memory()

    if not best.is_file():
        raise FileNotFoundError(best)

    return best.resolve()


def class_ids(model: YOLO) -> dict[str, int]:
    names = model.names
    if isinstance(names, list):
        names = {i: v for i, v in enumerate(names)}

    out = {}
    for cid, name in names.items():
        n = normalize_class(name)
        if n in {"broken", "foreign", "bird"}:
            out[n] = int(cid)

    if set(out) != {"broken", "foreign", "bird"}:
        raise RuntimeError(f"类别映射异常：{model.names}")

    return out


def per_image_cache(method: str, seed: int) -> Path:
    return OUT / "fixed201_cache" / method / f"seed_{seed}.csv"


def metrics_cache(method: str, seed: int) -> Path:
    return OUT / "fixed201_cache" / method / f"seed_{seed}_metrics.json"


def system_metrics(pred: pd.DataFrame) -> dict[str, Any]:
    truth = pred["gt_name"].to_numpy(dtype=object)
    y = pred["prediction_name"].to_numpy(dtype=object)

    normal = truth == "normal"
    anomaly = ~normal

    na = int(anomaly.sum())
    nn = int(normal.sum())

    accepted = anomaly & (y != "review")
    correct = accepted & (y == truth)

    aa = int(accepted.sum())
    ac = int(correct.sum())
    reviewed = na - aa
    errors = aa - ac

    recalls = {}
    for cls in ["broken", "foreign", "bird"]:
        m = truth == cls
        recalls[cls] = float(np.mean(y[m] == cls))

    nfp_mask = normal & (y != "review")
    nfp = int(nfp_mask.sum())

    return {
        "anomaly_images": na,
        "normal_images": nn,
        "anomaly_accepted": aa,
        "anomaly_reviewed": reviewed,
        "anomaly_correct": ac,
        "accepted_errors": errors,
        "anomaly_coverage": aa / na,
        "review_rate": reviewed / na,
        "selective_accuracy": ac / aa if aa else math.nan,
        "selective_risk": errors / aa if aa else math.nan,
        "broken_recall": recalls["broken"],
        "foreign_recall": recalls["foreign"],
        "bird_recall": recalls["bird"],
        "macro_recall": float(np.mean(list(recalls.values()))),
        "normal_false_alarms": nfp,
        "normal_fpr": nfp / nn,
        "false_broken": int(np.sum(nfp_mask & (y == "broken"))),
        "false_foreign": int(np.sum(nfp_mask & (y == "foreign"))),
        "false_bird": int(np.sum(nfp_mask & (y == "bird"))),
        "combined_automatic_accuracy": (
            ac + (nn - nfp)
        ) / (na + nn),
    }


def infer_fixed(
    method: str,
    seed: int,
    weight: Path,
    fixed: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    cache = per_image_cache(method, seed)
    mcache = metrics_cache(method, seed)

    if cache.is_file() and mcache.is_file() and REUSE_EXISTING:
        pred = pd.read_csv(cache)
        if len(pred) == 201:
            metrics = json.loads(mcache.read_text(encoding="utf-8"))
            print(f"复用固定201结果：{method} seed={seed}")
            return pred, metrics

    clear_memory()
    model = YOLO(str(weight))
    ids = class_ids(model)
    eval_batch = MODEL_SPECS[method]["eval_batch"]

    image_paths = fixed["image_path"].astype(str).tolist()

    # small warmup
    _ = model.predict(
        source=image_paths[:1],
        imgsz=IMGSZ,
        batch=1,
        conf=PREDICT_CONF,
        iou=PREDICT_IOU,
        device=DEVICE,
        half=True,
        save=False,
        verbose=False,
    )

    results = model.predict(
        source=image_paths,
        imgsz=IMGSZ,
        batch=eval_batch,
        conf=PREDICT_CONF,
        iou=PREDICT_IOU,
        device=DEVICE,
        half=True,
        save=False,
        verbose=False,
        stream=True,
    )

    rows = []
    count = 0

    for idx, result in enumerate(results):
        count += 1
        scores = {"broken": 0.0, "foreign": 0.0, "bird": 0.0}

        boxes = result.boxes
        if boxes is not None and len(boxes):
            conf = boxes.conf.detach().float().cpu().numpy()
            cls = boxes.cls.detach().long().cpu().numpy()

            for name, cid in ids.items():
                m = cls == cid
                if m.any():
                    scores[name] = float(conf[m].max())

        thresholds = {"broken": TAU_B, "foreign": TAU_F, "bird": TAU_N}
        eligible = [
            name
            for name in ["broken", "foreign", "bird"]
            if scores[name] >= thresholds[name]
        ]
        prediction = max(eligible, key=lambda n: scores[n]) if eligible else "review"

        rows.append(
            {
                "method": method,
                "seed": seed,
                "image": fixed.iloc[idx]["image"],
                "image_path": fixed.iloc[idx]["image_path"],
                "type": fixed.iloc[idx]["type"],
                "gt": fixed.iloc[idx]["gt"],
                "gt_name": fixed.iloc[idx]["gt_name"],
                "prediction_name": prediction,
                "broken_score": scores["broken"],
                "foreign_score": scores["foreign"],
                "bird_score": scores["bird"],
            }
        )

    del model
    clear_memory()

    if count != 201:
        raise RuntimeError(f"{method} seed={seed}固定201推理数量异常：{count}")

    pred = pd.DataFrame(rows)
    metrics = system_metrics(pred)
    metrics.update(
        {
            "method": method,
            "seed": seed,
            "weight": str(weight),
            "eval_batch": eval_batch,
        }
    )

    cache.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(cache, index=False, encoding="utf-8-sig")
    save_json(mcache, metrics)

    return pred, metrics


def benchmark_cache(method: str, seed: int) -> Path:
    return OUT / "benchmark_cache" / method / f"seed_{seed}.csv"


def benchmark_summary_cache(method: str, seed: int) -> Path:
    return OUT / "benchmark_cache" / method / f"seed_{seed}_summary.json"


def exhaust_predict(model: YOLO, paths: list[str], batch: int) -> None:
    results = model.predict(
        source=paths,
        imgsz=IMGSZ,
        batch=batch,
        conf=PREDICT_CONF,
        iou=PREDICT_IOU,
        device=DEVICE,
        half=True,
        save=False,
        verbose=False,
        stream=True,
    )
    for _ in results:
        pass


def benchmark_model(
    method: str,
    seed: int,
    weight: Path,
    fixed: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    cache = benchmark_cache(method, seed)
    scache = benchmark_summary_cache(method, seed)

    if cache.is_file() and scache.is_file() and REUSE_EXISTING:
        repeats = pd.read_csv(cache)
        summary = json.loads(scache.read_text(encoding="utf-8"))
        if len(repeats) == BENCH_REPEATS:
            print(f"复用benchmark：{method} seed={seed}")
            return repeats, summary

    clear_memory()
    model = YOLO(str(weight))
    paths = fixed["image_path"].astype(str).tolist()
    warm = paths[: max(1, min(WARMUP_IMAGES, len(paths)))]

    # Two warm-ups at standardized batch=1.
    exhaust_predict(model, warm, batch=BENCH_BATCH)
    exhaust_predict(model, warm, batch=BENCH_BATCH)
    cuda_sync()

    params = int(sum(p.numel() for p in model.model.parameters()))

    try:
        from ultralytics.utils.torch_utils import get_flops
        gflops = float(get_flops(model.model, imgsz=IMGSZ))
    except Exception:
        gflops = math.nan

    repeat_rows = []

    for repeat in range(1, BENCH_REPEATS + 1):
        clear_memory()

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        cuda_sync()
        start = time.perf_counter()

        try:
            exhaust_predict(model, paths, batch=BENCH_BATCH)
        except torch.cuda.OutOfMemoryError:
            clear_memory()
            raise RuntimeError(
                f"{method} seed={seed} 即使BENCH_BATCH={BENCH_BATCH}仍OOM。"
                "请降低IMGSZ或单独处理。"
            )

        cuda_sync()
        elapsed = time.perf_counter() - start

        peak = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
            if torch.cuda.is_available()
            else math.nan
        )

        repeat_rows.append(
            {
                "method": method,
                "seed": seed,
                "repeat": repeat,
                "images": len(paths),
                "imgsz": IMGSZ,
                "batch": BENCH_BATCH,
                "latency_ms_per_image": elapsed / len(paths) * 1000.0,
                "throughput_images_per_s": len(paths) / elapsed,
                "peak_cuda_memory_mib": peak,
                "parameters": params,
                "gflops": gflops,
            }
        )

    repeats = pd.DataFrame(repeat_rows)
    summary = {
        "method": method,
        "seed": seed,
        "bench_batch": BENCH_BATCH,
        "parameters": params,
        "gflops": gflops,
        "latency_ms_per_image_mean": float(repeats["latency_ms_per_image"].mean()),
        "latency_ms_per_image_std": float(repeats["latency_ms_per_image"].std(ddof=1)),
        "throughput_images_per_s_mean": float(repeats["throughput_images_per_s"].mean()),
        "throughput_images_per_s_std": float(repeats["throughput_images_per_s"].std(ddof=1)),
        "peak_cuda_memory_mib_mean": float(repeats["peak_cuda_memory_mib"].mean()),
        "peak_cuda_memory_mib_max": float(repeats["peak_cuda_memory_mib"].max()),
        "weight": str(weight),
    }

    del model
    clear_memory()

    cache.parent.mkdir(parents=True, exist_ok=True)
    repeats.to_csv(cache, index=False, encoding="utf-8-sig")
    save_json(scache, summary)

    return repeats, summary


def aggregate_metrics(per_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, g in per_seed.groupby("method"):
        row = {"method": method, "n_seeds": int(g["seed"].nunique())}
        for metric in METRIC_COLUMNS:
            vals = pd.to_numeric(g[metric], errors="coerce")
            row[f"{metric}_mean"] = float(vals.mean())
            row[f"{metric}_std"] = float(vals.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_benchmark(per_seed: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "parameters",
        "gflops",
        "latency_ms_per_image_mean",
        "throughput_images_per_s_mean",
        "peak_cuda_memory_mib_max",
    ]

    rows = []
    for method, g in per_seed.groupby("method"):
        row = {
            "method": method,
            "n_seeds": int(g["seed"].nunique()),
            "bench_batch": BENCH_BATCH,
        }
        for metric in metrics:
            vals = pd.to_numeric(g[metric], errors="coerce")
            row[f"{metric}_mean"] = float(vals.mean())
            row[f"{metric}_std"] = float(vals.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def existing_reference_rows() -> pd.DataFrame:
    require(A4_UNIFIED_EXISTING)
    ref = pd.read_csv(A4_UNIFIED_EXISTING).copy()
    ref = ref[
        ref["method"].isin(["A4", "Unified-YOLOv8m-3class"])
    ].copy()

    rows = []
    for _, r in ref.iterrows():
        rows.append(
            {
                "method": r["method"],
                "anomaly_coverage_mean": r["coverage_mean"],
                "selective_accuracy_mean": r["selective_accuracy_mean"],
                "accepted_errors_mean": r["accepted_errors_mean"],
                "broken_recall_mean": r["broken_recall_mean"],
                "foreign_recall_mean": r["foreign_recall_mean"],
                "bird_recall_mean": r["bird_recall_mean"],
                "normal_fpr_mean": r["normal_fpr_mean"],
                "combined_automatic_accuracy_mean": r["combined_accuracy_mean"],
            }
        )
    return pd.DataFrame(rows)


def save_partial(
    predictions: list[pd.DataFrame],
    metric_rows: list[dict[str, Any]],
    bench_repeats: list[pd.DataFrame],
    bench_rows: list[dict[str, Any]],
    weights: list[dict[str, Any]],
) -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    if predictions:
        pd.concat(predictions, ignore_index=True).to_csv(
            OUT / "external_unified_fixed201_per_image_predictions_v2.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if metric_rows:
        pd.DataFrame(metric_rows).sort_values(["method", "seed"]).to_csv(
            OUT / "external_unified_per_seed_system_metrics_v2.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if bench_repeats:
        pd.concat(bench_repeats, ignore_index=True).to_csv(
            OUT / "external_unified_benchmark_repeat_level_v2.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if bench_rows:
        pd.DataFrame(bench_rows).sort_values(["method", "seed"]).to_csv(
            OUT / "external_unified_benchmark_per_seed_v2.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if weights:
        pd.DataFrame(weights).sort_values(["method", "seed"]).to_csv(
            OUT / "external_unified_weight_manifest_v2.csv",
            index=False,
            encoding="utf-8-sig",
        )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 118)
    print("Stage 11D-1 v3：外部统一检测器对比（强健断点续训 + OOM安全版）")
    print("=" * 118)
    print(f"版本：{VERSION}")
    print(f"数据：{DATA_YAML}")
    print(f"种子：{SEEDS}")
    print(
        f"固定系统阈值：B={TAU_B}, F={TAU_F}, N={TAU_N}; "
        "raw max; none-pass -> review"
    )
    print(
        f"评估batch：YOLO11={YOLO11_EVAL_BATCH}, RT-DETR={RTDETR_EVAL_BATCH}; "
        f"统一效率benchmark batch={BENCH_BATCH}"
    )
    print("不会删除既有训练结果；中断run从last.pt续训；每完成一个seed立即落盘。")

    require(DATA_YAML)
    fixed = load_fixed()

    all_predictions: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    bench_repeat_frames: list[pd.DataFrame] = []
    bench_seed_rows: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []

    for method in MODEL_SPECS:
        for seed in SEEDS:
            weight = train_one(method, seed)

            weight_rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "weight": str(weight),
                    "model_init": MODEL_SPECS[method]["init"],
                    "train_batch": MODEL_SPECS[method]["train_batch"],
                    "eval_batch": MODEL_SPECS[method]["eval_batch"],
                    "epochs": EPOCHS,
                    "imgsz": IMGSZ,
                }
            )

            pred, metrics = infer_fixed(method, seed, weight, fixed)
            all_predictions.append(pred)
            metric_rows.append(metrics)

            print(
                f"{method} seed={seed} | "
                f"Coverage={metrics['anomaly_coverage']:.6f} | "
                f"SelAcc={metrics['selective_accuracy']:.6f} | "
                f"Errors={metrics['accepted_errors']} | "
                f"Rb={metrics['broken_recall']:.6f} | "
                f"Rf={metrics['foreign_recall']:.6f} | "
                f"Rn={metrics['bird_recall']:.6f} | "
                f"FPR={metrics['normal_fpr']:.6f} | "
                f"Combined={metrics['combined_automatic_accuracy']:.6f}"
            )

            # Persist accuracy before benchmark so an efficiency OOM can never erase results.
            save_partial(
                all_predictions,
                metric_rows,
                bench_repeat_frames,
                bench_seed_rows,
                weight_rows,
            )

            if DO_BENCHMARK:
                repeats, bench = benchmark_model(method, seed, weight, fixed)
                bench_repeat_frames.append(repeats)
                bench_seed_rows.append(bench)

                save_partial(
                    all_predictions,
                    metric_rows,
                    bench_repeat_frames,
                    bench_seed_rows,
                    weight_rows,
                )

    per_seed = pd.DataFrame(metric_rows).sort_values(["method", "seed"])
    summary = aggregate_metrics(per_seed)
    summary.to_csv(
        OUT / "external_unified_summary_mean_std_v2.csv",
        index=False,
        encoding="utf-8-sig",
    )

    reference = existing_reference_rows()
    comparison = pd.concat(
        [
            reference,
            summary[
                [
                    "method",
                    "anomaly_coverage_mean",
                    "selective_accuracy_mean",
                    "accepted_errors_mean",
                    "broken_recall_mean",
                    "foreign_recall_mean",
                    "bird_recall_mean",
                    "normal_fpr_mean",
                    "combined_automatic_accuracy_mean",
                ]
            ],
        ],
        ignore_index=True,
    )
    comparison.to_csv(
        OUT / "paper_ready_a4_vs_unified_detectors_v2.csv",
        index=False,
        encoding="utf-8-sig",
    )

    bench_summary = pd.DataFrame()
    if bench_seed_rows:
        bench_per_seed = pd.DataFrame(bench_seed_rows).sort_values(["method", "seed"])
        bench_summary = aggregate_benchmark(bench_per_seed)
        bench_summary.to_csv(
            OUT / "external_unified_benchmark_summary_mean_std_v2.csv",
            index=False,
            encoding="utf-8-sig",
        )

    report = {
        "version": VERSION,
        "resume_safe": True,
        "seeds": SEEDS,
        "models": MODEL_SPECS,
        "imgsz": IMGSZ,
        "thresholds": {
            "broken": TAU_B,
            "foreign": TAU_F,
            "bird": TAU_N,
        },
        "fixed_test_used_for_training_or_tuning": False,
        "benchmark_batch_standardized": BENCH_BATCH,
        "accuracy_summary": summary.to_dict(orient="records"),
        "comparison": comparison.to_dict(orient="records"),
        "benchmark_summary": (
            bench_summary.to_dict(orient="records")
            if not bench_summary.empty
            else []
        ),
    }
    save_json(OUT / "stage11d1_report_v2.json", report)

    print("\n" + "=" * 118)
    print("Stage 11D-1 v3 三种子汇总")
    print("=" * 118)
    print(summary.to_string(index=False))

    print("\n" + "=" * 118)
    print("A4 vs 统一检测器对比")
    print("=" * 118)
    print(comparison.to_string(index=False))

    if not bench_summary.empty:
        print("\n" + "=" * 118)
        print(f"外部统一检测器效率（统一batch={BENCH_BATCH}）")
        print("=" * 118)
        print(bench_summary.to_string(index=False))

    print("\n结果目录：", OUT)


if __name__ == "__main__":
    main()
