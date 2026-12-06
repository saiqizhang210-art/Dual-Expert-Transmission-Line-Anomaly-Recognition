from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import RTDETR


VERSION = "stage11d5b_v2_stable_fully_trained_rtdetr_l_20260817"

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"
STAGE11B1 = RUNS / "stage11b1_unified_3class_detector_baseline"
STAGE11D1E = RUNS / "stage11d1e_fully_trained_unified_baselines"
STAGE9B2B = RUNS / "stage9b2b_matched_seed_system_ablation_evaluation_v2"

FIXED_MANIFEST = STAGE9B2B / "fixed_system_test_manifest.csv"
CONFUSION_COUNTS = STAGE9B2B / "confusion_counts_all_variants.csv"

OUT = RUNS / "stage11d5b_v2_stable_fully_trained_rtdetr_l"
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

TAU_B = float(os.getenv("TAU_B", "0.30"))
TAU_F = float(os.getenv("TAU_F", "0.25"))
TAU_N = float(os.getenv("TAU_N", "0.25"))

REUSE_COMPLETED = int(os.getenv("REUSE_COMPLETED", "1"))
AMP = bool(int(os.getenv("AMP", "0")))

OPTIMIZER = os.getenv("OPTIMIZER", "AdamW")
LR0 = float(os.getenv("LR0", "0.001"))
LRF = float(os.getenv("LRF", "0.01"))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "0.0005"))
WARMUP_EPOCHS = float(os.getenv("WARMUP_EPOCHS", "3.0"))
CLOSE_MOSAIC = int(os.getenv("CLOSE_MOSAIC", "10"))
MOSAIC = float(os.getenv("MOSAIC", "1.0"))
CACHE = os.getenv("CACHE", "ram")

RUN_NAME = "Stable-FullyTrained-RTDETR-L"


def require(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)


def norm_name(value: Any) -> str:
    s = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "broken": "broken",
        "broken_strand": "broken",
        "brokenstrand": "broken",
        "断股": "broken",
        "foreign": "foreign",
        "foreign_object": "foreign",
        "foreignobject": "foreign",
        "bird": "bird",
        "bird_nest": "bird",
        "birdnest": "bird",
        "normal": "normal",
        "negative": "normal",
        "background": "normal",
        "none": "normal",
        "review": "review",
    }
    return mapping.get(s, s)


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        obj = yaml.safe_load(f)
    return obj if isinstance(obj, dict) else {}


def is_unified_yaml(path: Path) -> bool:
    try:
        data = read_yaml(path)
    except Exception:
        return False

    names = data.get("names")
    if isinstance(names, dict):
        values = names.values()
    elif isinstance(names, list):
        values = names
    else:
        return False

    found = {norm_name(v) for v in values}
    return {"broken", "foreign", "bird"}.issubset(found)


def resolve_data_yaml() -> Path:
    override = os.getenv("UNIFIED_DATA_YAML", "").strip()
    if override:
        path = Path(override)
        require(path)
        if not is_unified_yaml(path):
            raise RuntimeError(f"Not a 3-class unified YAML: {path}")
        return path

    candidates = []
    for root in [STAGE11B1, STAGE11D1E]:
        if not root.exists():
            continue
        for p in root.rglob("*.yaml"):
            if is_unified_yaml(p):
                candidates.append(p)

    unique = []
    seen = set()
    for p in candidates:
        key = str(p.resolve())
        if key not in seen:
            unique.append(p)
            seen.add(key)

    if not unique:
        raise FileNotFoundError(
            "Could not auto-discover unified 3-class data YAML. "
            "Set UNIFIED_DATA_YAML=/exact/path/to/data.yaml."
        )

    def score(p: Path):
        s = str(p).lower()
        pts = 0
        if "stage11b1" in s:
            pts += 100
        if "unified" in s:
            pts += 40
        if "3class" in s or "3_class" in s:
            pts += 30
        if p.name == "data.yaml":
            pts += 10
        return pts, -len(str(p))

    unique.sort(key=score, reverse=True)
    selected = unique[0]

    print("Unified data YAML auto-selected:")
    print(" ", selected)
    if len(unique) > 1:
        print("Other candidates:")
        for p in unique[1:6]:
            print(" ", p)

    return selected


def resolve_pretrained() -> str:
    override = os.getenv("RTDETR_L_PRETRAINED", "").strip()
    if override:
        if "/" in override:
            require(Path(override))
        return override

    for p in [
        ROOT / "pretrained" / "rtdetr-l.pt",
        ROOT / "rtdetr-l.pt",
        Path("/root/rtdetr-l.pt"),
        Path.home() / ".cache" / "ultralytics" / "rtdetr-l.pt",
    ]:
        if p.is_file():
            print("RT-DETR-L pretrained auto-selected:", p)
            return str(p)

    print("Using Ultralytics model name: rtdetr-l.pt")
    return "rtdetr-l.pt"


def gt_map() -> dict[str, str]:
    require(CONFUSION_COUNTS)
    df = pd.read_csv(CONFUSION_COUNTS)

    mapping = {}
    for _, row in df[["gt", "gt_name"]].drop_duplicates().iterrows():
        mapping[str(row["gt"]).strip()] = norm_name(row["gt_name"])
    return mapping


def load_fixed201() -> pd.DataFrame:
    require(FIXED_MANIFEST)
    df = pd.read_csv(FIXED_MANIFEST).copy()
    mapping = gt_map()

    df["gt_name"] = (
        df["gt"].astype(str).str.strip().map(mapping)
    )

    if df["gt_name"].isna().any():
        bad = df.loc[df["gt_name"].isna(), "gt"].unique()
        raise RuntimeError(f"Unmapped GT values: {bad}")

    print(
        "fixed201:",
        len(df),
        "images |",
        df["gt_name"].value_counts().to_dict(),
    )
    return df


def class_ids(model: Any) -> dict[str, int]:
    names = model.names
    items = enumerate(names) if isinstance(names, list) else names.items()

    out = {}
    for k, v in items:
        n = norm_name(v)
        if n in {"broken", "foreign", "bird"}:
            out[n] = int(k)

    if set(out) != {"broken", "foreign", "bird"}:
        raise RuntimeError(f"Unexpected class names: {model.names}")
    return out


def max_conf(result: Any, class_id: int) -> float:
    if result.boxes is None or len(result.boxes) == 0:
        return 0.0

    cls = result.boxes.cls.detach().long().cpu().numpy()
    conf = result.boxes.conf.detach().float().cpu().numpy()
    values = conf[cls == class_id]
    return float(values.max()) if len(values) else 0.0


def winner(sb: float, sf: float, sn: float) -> str:
    c = []
    if sb >= TAU_B:
        c.append(("broken", sb))
    if sf >= TAU_F:
        c.append(("foreign", sf))
    if sn >= TAU_N:
        c.append(("bird", sn))
    return max(c, key=lambda x: x[1])[0] if c else "review"


def evaluate_system(df: pd.DataFrame) -> dict[str, float]:
    gt = df["gt_name"].to_numpy(dtype=object)
    pred = np.asarray(
        [
            winner(r.score_broken, r.score_foreign, r.score_bird)
            for r in df.itertuples()
        ],
        dtype=object,
    )

    anomaly = gt != "normal"
    normal = gt == "normal"
    accepted = pred[anomaly] != "review"

    coverage = float(accepted.mean())
    if accepted.sum():
        ok = pred[anomaly][accepted] == gt[anomaly][accepted]
        selacc = float(ok.mean())
        errors = int((~ok).sum())
    else:
        selacc = math.nan
        errors = 0

    recalls = {}
    for cls in ["broken", "foreign", "bird"]:
        m = gt == cls
        recalls[cls] = float((pred[m] == cls).mean())

    fpr = float((pred[normal] != "review").mean())

    correct = np.zeros(len(df), dtype=bool)
    correct[normal] = pred[normal] == "review"
    correct[anomaly] = pred[anomaly] == gt[anomaly]

    return {
        "anomaly_coverage": coverage,
        "selective_accuracy": selacc,
        "accepted_errors": errors,
        "broken_recall": recalls["broken"],
        "foreign_recall": recalls["foreign"],
        "bird_recall": recalls["bird"],
        "macro_recall": float(np.mean(list(recalls.values()))),
        "normal_fpr": fpr,
        "combined_automatic_accuracy": float(correct.mean()),
    }


def run_dir(seed: int) -> Path:
    return TRAIN_ROOT / f"seed_{seed}" / RUN_NAME


def best_weight(seed: int) -> Path:
    return run_dir(seed) / "weights" / "best.pt"


def results_csv(seed: int) -> Path:
    return run_dir(seed) / "results.csv"


def completed(seed: int) -> bool:
    return (
        bool(REUSE_COMPLETED)
        and best_weight(seed).is_file()
        and results_csv(seed).is_file()
    )


def train_seed(seed: int, data_yaml: Path, pretrained: str) -> Path:
    if completed(seed):
        print(f"[seed={seed}] reuse:", best_weight(seed))
        return best_weight(seed)

    project = TRAIN_ROOT / f"seed_{seed}"
    project.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 100)
    print(f"TRAIN stable fully-trained RT-DETR-L | seed={seed}")
    print("init:", pretrained)
    print("data:", data_yaml)
    print(
        f"epochs={MAX_EPOCHS}, patience={PATIENCE}, "
        f"imgsz={IMGSZ}, batch={BATCH}, optimizer={OPTIMIZER}"
    )
    print("=" * 100)

    model = RTDETR(pretrained)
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
        deterministic=False,
        optimizer=OPTIMIZER,
        lr0=LR0,
        lrf=LRF,
        weight_decay=WEIGHT_DECAY,
        warmup_epochs=WARMUP_EPOCHS,
        close_mosaic=CLOSE_MOSAIC,
        mosaic=MOSAIC,
        cache=CACHE,
        amp=AMP,
        pretrained=True,
        verbose=True,
        plots=False,
        save=True,
        val=True,
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    require(best_weight(seed))
    return best_weight(seed)


def train_audit(seed: int) -> dict[str, Any]:
    path = results_csv(seed)
    require(path)

    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    map_cols = [
        c for c in df.columns
        if "mAP50-95" in c and "(B)" in c
    ]

    best_epoch = math.nan
    best_map = math.nan

    if map_cols:
        values = pd.to_numeric(df[map_cols[0]], errors="coerce")
        if values.notna().any():
            idx = int(values.idxmax())
            best_epoch = idx + 1
            best_map = float(values.loc[idx])

    loss_cols = [
        c for c in df.columns
        if any(k in c.lower() for k in ["giou_loss", "cls_loss", "l1_loss"])
    ]
    nan_loss_epochs = 0
    if loss_cols:
        loss_frame = df[loss_cols].apply(pd.to_numeric, errors="coerce")
        nan_loss_epochs = int(loss_frame.isna().any(axis=1).sum())

    return {
        "seed": seed,
        "actual_epochs": int(len(df)),
        "best_epoch_by_map50_95": best_epoch,
        "best_val_map50_95": best_map,
        "hit_epoch_cap": bool(len(df) >= MAX_EPOCHS),
        "nan_loss_epochs": nan_loss_epochs,
        "best_weight": str(best_weight(seed)),
    }


def safe_arr(obj: Any, name: str) -> np.ndarray | None:
    if not hasattr(obj, name):
        return None
    value = getattr(obj, name)
    if value is None:
        return None
    try:
        return np.asarray(value, dtype=float)
    except Exception:
        return None


def val_seed(
    seed: int,
    weight: Path,
    data_yaml: Path,
) -> tuple[dict[str, float], pd.DataFrame]:
    print(f"[seed={seed}] official validation")

    model = RTDETR(str(weight))
    result = model.val(
        data=str(data_yaml),
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        conf=0.001,
        iou=0.70,
        plots=False,
        verbose=False,
    )

    box = result.box
    global_row = {
        "seed": seed,
        "precision": float(box.mp),
        "recall": float(box.mr),
        "map50": float(box.map50),
        "map50_95": float(box.map),
    }

    ids = class_ids(model)
    p = safe_arr(box, "p")
    r = safe_arr(box, "r")
    ap50 = safe_arr(box, "ap50")
    ap = safe_arr(box, "ap")
    all_ap = safe_arr(box, "all_ap")

    if ap50 is None and all_ap is not None and all_ap.ndim == 2:
        ap50 = all_ap[:, 0]
    if ap is None and all_ap is not None and all_ap.ndim == 2:
        ap = all_ap.mean(axis=1)

    def take(arr, idx):
        if arr is None:
            return math.nan
        flat = np.asarray(arr).reshape(-1)
        return float(flat[idx]) if idx < len(flat) else math.nan

    rows = []
    for cls in ["broken", "foreign", "bird"]:
        cid = ids.get(cls)
        if cid is None:
            rows.append(
                {
                    "seed": seed,
                    "class_name": cls,
                    "class_id": math.nan,
                    "precision": math.nan,
                    "recall": math.nan,
                    "map50": math.nan,
                    "map50_95": math.nan,
                }
            )
        else:
            rows.append(
                {
                    "seed": seed,
                    "class_name": cls,
                    "class_id": cid,
                    "precision": take(p, cid),
                    "recall": take(r, cid),
                    "map50": take(ap50, cid),
                    "map50_95": take(ap, cid),
                }
            )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return global_row, pd.DataFrame(rows)


def fixed_scores(
    seed: int,
    weight: Path,
    fixed: pd.DataFrame,
) -> pd.DataFrame:
    cache = EVAL_ROOT / f"fixed201_scores_seed{seed}.csv"

    if REUSE_COMPLETED and cache.is_file():
        print(f"[seed={seed}] reuse fixed201 cache")
        return pd.read_csv(cache)

    model = RTDETR(str(weight))
    ids = class_ids(model)

    bid = ids.get("broken", 0)
    fid = ids.get("foreign", 1)
    nid = ids.get("bird", 2)

    paths = fixed["image_path"].astype(str).tolist()

    print(f"[seed={seed}] fixed201 inference")

    results = model.predict(
        source=paths,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        conf=LOW_CONF,
        iou=NMS_IOU,
        half=True,
        max_det=300,
        save=False,
        verbose=False,
        stream=True,
    )

    sb, sf, sn = [], [], []

    for result in results:
        sb.append(max_conf(result, bid))
        sf.append(max_conf(result, fid))
        sn.append(max_conf(result, nid))

    out = fixed[["image_path", "gt_name"]].copy()
    out.insert(0, "seed", seed)
    out["score_broken"] = sb
    out["score_foreign"] = sf
    out["score_bird"] = sn

    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache, index=False, encoding="utf-8-sig")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return out


def mean_std(df: pd.DataFrame, group_col: str | None = None) -> pd.DataFrame:
    ignore = {"seed"}
    if group_col:
        ignore.add(group_col)

    numeric = [
        c for c in df.columns
        if c not in ignore
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    groups = (
        df.groupby(group_col, sort=False)
        if group_col
        else [(None, df)]
    )

    rows = []

    for key, group in groups:
        row = {}
        if group_col:
            row[group_col] = key

        row["n"] = int(group["seed"].nunique())

        for col in numeric:
            values = pd.to_numeric(group[col], errors="coerce")
            row[f"{col}_mean"] = float(values.mean())
            row[f"{col}_std"] = float(values.std(ddof=1))

        rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    print("=" * 110)
    print("Stage11D5B-V2 | Stable Fully-trained RT-DETR-L")
    print(
        f"seeds={SEEDS} | imgsz={IMGSZ} | batch={BATCH} | "
        f"max_epochs={MAX_EPOCHS} | patience={PATIENCE}"
    )
    print(
        f"optimizer={OPTIMIZER} | lr0={LR0} | lrf={LRF} | "
        f"AMP={AMP} | deterministic=False | cache={CACHE}"
    )
    print("Output:", OUT)
    print("=" * 110)

    OUT.mkdir(parents=True, exist_ok=True)
    TRAIN_ROOT.mkdir(parents=True, exist_ok=True)
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)

    data_yaml = resolve_data_yaml()
    pretrained = resolve_pretrained()
    fixed = load_fixed201()

    config = {
        "version": VERSION,
        "data_yaml": str(data_yaml),
        "pretrained": pretrained,
        "seeds": SEEDS,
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
        "cache": CACHE,
        "amp": AMP,
        "deterministic": False,
        "fixed_thresholds": {
            "broken": TAU_B,
            "foreign": TAU_F,
            "bird": TAU_N,
        },
        "winner_rule": (
            "raw maximum confidence among classes passing "
            "the fixed class-specific thresholds"
        ),
        "scientific_scope": (
            "Stable extended-training unified RT-DETR-L baseline addressing "
            "optimization sufficiency / premature cutoff. "
            "Not claimed to be exactly training-compute matched to "
            "A4's historical specialist training lineage."
        ),
    }

    (OUT / "stage11d5_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    train_rows = []
    val_global_rows = []
    val_class_frames = []
    fixed_metric_rows = []

    for seed in SEEDS:
        weight = train_seed(seed, data_yaml, pretrained)

        train_rows.append(train_audit(seed))

        vg, vc = val_seed(seed, weight, data_yaml)
        val_global_rows.append(vg)
        val_class_frames.append(vc)

        scores = fixed_scores(seed, weight, fixed)
        metrics = evaluate_system(scores)
        metrics["seed"] = seed
        fixed_metric_rows.append(metrics)

        pd.DataFrame(fixed_metric_rows).to_csv(
            EVAL_ROOT / "fixed201_metrics_partial.csv",
            index=False,
            encoding="utf-8-sig",
        )

    train_df = pd.DataFrame(train_rows)
    val_global = pd.DataFrame(val_global_rows)
    val_class = pd.concat(val_class_frames, ignore_index=True)
    fixed_df = pd.DataFrame(fixed_metric_rows)

    train_df.to_csv(
        OUT / "training_convergence_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    val_global.to_csv(
        OUT / "validation_global_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )
    val_class.to_csv(
        OUT / "validation_per_class_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )
    fixed_df.to_csv(
        OUT / "fixed201_metrics_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    val_global_summary = mean_std(val_global)
    val_class_summary = mean_std(val_class, "class_name")
    fixed_summary = mean_std(fixed_df)

    val_global_summary.to_csv(
        OUT / "validation_global_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )
    val_class_summary.to_csv(
        OUT / "validation_per_class_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )
    fixed_summary.to_csv(
        OUT / "fixed201_metrics_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 110)
    print("TRAINING CONVERGENCE AUDIT")
    print("=" * 110)
    print(train_df.to_string(index=False))

    print("\n" + "=" * 110)
    print("VALIDATION GLOBAL PER SEED")
    print("=" * 110)
    print(val_global.to_string(index=False))

    print("\nVALIDATION GLOBAL MEAN/STD")
    print(val_global_summary.to_string(index=False))

    print("\n" + "=" * 110)
    print("VALIDATION PER-CLASS MEAN/STD")
    print("=" * 110)
    print(val_class_summary.to_string(index=False))

    print("\n" + "=" * 110)
    print("FIXED201 SYSTEM METRICS PER SEED")
    print("=" * 110)
    print(fixed_df.to_string(index=False))

    print("\nFIXED201 SYSTEM METRICS MEAN/STD")
    print(fixed_summary.to_string(index=False))

    print("\nResults:", OUT)


if __name__ == "__main__":
    main()
