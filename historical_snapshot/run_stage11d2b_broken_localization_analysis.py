from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO

VERSION = "stage11d2b_broken_localization_analysis_v1_20260810"
ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"
D2_ROOT = RUNS / "stage11d2_v5_controlled_seg_vs_det_150ep"
STAGE7C = RUNS / "stage7c_3seed_leakage_free_v3"
STAGE9B2B = RUNS / "stage9b2b_matched_seed_system_ablation_evaluation_v2"
SOURCE_SEG_YAML = STAGE7C / "clean_datasets" / "segmentation" / "data.yaml"
FIXED_MANIFEST = STAGE9B2B / "fixed_system_test_manifest.csv"
CONFUSION_COUNTS = STAGE9B2B / "confusion_counts_all_variants.csv"
OUT = RUNS / "stage11d2b_broken_localization_analysis"
SEEDS = [42, 43, 44]
DEVICE = os.getenv("DEVICE", "0")
IMGSZ = int(os.getenv("IMGSZ", "640"))
BATCH = int(os.getenv("BATCH", "8"))
WORKERS = int(os.getenv("WORKERS", "8"))
PRED_CONF = float(os.getenv("PRED_CONF", "0.001"))
PRED_IOU = float(os.getenv("PRED_IOU", "0.70"))
BOOTSTRAP_REPS = int(os.getenv("BOOTSTRAP_REPS", "10000"))
SIGNFLIP_REPS = int(os.getenv("SIGNFLIP_REPS", "10000"))
STATS_SEED = int(os.getenv("STATS_SEED", "20260810"))
VIS_SEED = int(os.getenv("VIS_SEED", "44"))
N_CASES = int(os.getenv("N_CASES", "6"))
REUSE_CACHE = int(os.getenv("REUSE_CACHE", "1"))

SEG_WEIGHTS = {
    s: D2_ROOT / "training" / "seg" / f"seed_{s}" / "controlled_yolov8s_seg" / "weights" / "best.pt"
    for s in SEEDS
}
DET_WEIGHTS = {
    s: D2_ROOT / "training" / "det" / f"seed_{s}" / "controlled_yolov8s_det" / "weights" / "best.pt"
    for s in SEEDS
}


def require(p: Path):
    if not p.is_file():
        raise FileNotFoundError(p)


def save_json(p: Path, obj: Any):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize_class(x: Any) -> str:
    s = str(x).strip().lower().replace("-", "_").replace(" ", "_")
    mp = {
        "broken": "broken", "broken_strand": "broken", "brokenstrand": "broken", "strand": "broken",
        "foreign": "foreign", "foreign_object": "foreign", "bird": "bird", "bird_nest": "bird",
        "normal": "normal", "negative": "normal", "background": "normal", "none": "normal",
    }
    return mp.get(s, s)


def infer_label_path(image: Path) -> Path:
    parts = list(image.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        return Path(*parts).with_suffix(".txt")
    return image.parent.parent / "labels" / f"{image.stem}.txt"


def label_has_polygon(label: Path) -> bool:
    if not label.is_file():
        return False
    lines = [x.strip() for x in label.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not lines:
        return False
    return all(len(x.split()) >= 7 and (len(x.split()) - 1) % 2 == 0 for x in lines)


def dataset_root(data: dict[str, Any], yaml_path: Path) -> Path:
    raw = data.get("path")
    if raw is None:
        return yaml_path.parent.resolve()
    p = Path(str(raw))
    return p if p.is_absolute() else (yaml_path.parent / p).resolve()


def resolve_entry(entry: Any, root: Path) -> list[Path]:
    if isinstance(entry, list):
        out = []
        for item in entry:
            out.extend(resolve_entry(item, root))
        return out
    p = Path(str(entry))
    if not p.is_absolute():
        p = (root / p).resolve()
    if p.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
        return sorted(x for x in p.rglob("*") if x.is_file() and x.suffix.lower() in exts)
    if p.is_file() and p.suffix.lower() == ".txt":
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            q = Path(line)
            if not q.is_absolute():
                q = (p.parent / q).resolve()
            out.append(q)
        return out
    raise FileNotFoundError(p)


def gt_mapping() -> dict[str, str]:
    require(CONFUSION_COUNTS)
    df = pd.read_csv(CONFUSION_COUNTS)
    return {str(r.gt).strip(): normalize_class(r.gt_name) for _, r in df[["gt", "gt_name"]].drop_duplicates().iterrows()}


def choose_localization_set() -> tuple[pd.DataFrame, str]:
    # Prefer fixed201 broken images only if every one still has polygon GT.
    require(FIXED_MANIFEST)
    fixed = pd.read_csv(FIXED_MANIFEST).copy()
    fixed["gt_name"] = fixed["gt"].astype(str).str.strip().map(gt_mapping())
    fixed = fixed[fixed["gt_name"].eq("broken")].copy()
    rows = []
    for p in fixed["image_path"].astype(str):
        image = Path(p)
        label = infer_label_path(image)
        rows.append({"image_path": str(image), "label_path": str(label), "has_polygon": label_has_polygon(label)})
    audit = pd.DataFrame(rows)
    if len(audit) and audit["has_polygon"].all():
        print(f"Localization source: fixed201 broken ({len(audit)} images)")
        return audit[["image_path", "label_path"]].copy(), "fixed201_broken"

    # Otherwise use controlled validation set and label it explicitly as validation analysis.
    require(SOURCE_SEG_YAML)
    data = yaml.safe_load(SOURCE_SEG_YAML.read_text(encoding="utf-8")) or {}
    root = dataset_root(data, SOURCE_SEG_YAML)
    images = resolve_entry(data["val"], root)
    rows = []
    for image in images:
        label = infer_label_path(image)
        if label_has_polygon(label):
            rows.append({"image_path": str(image), "label_path": str(label)})
    if not rows:
        raise RuntimeError("No polygon-positive validation images found")
    print(f"Fixed201 polygon labels incomplete; using Stage7C validation polygon-positive set: {len(rows)} images")
    return pd.DataFrame(rows), "stage7c_validation"


def read_gt(image: Path, label: Path):
    bgr = cv2.imread(str(image))
    if bgr is None:
        raise RuntimeError(f"Cannot read {image}")
    h, w = bgr.shape[:2]
    polys = []
    for raw in label.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        tok = raw.split()
        if int(float(tok[0])) != 0:
            continue
        vals = np.asarray([float(x) for x in tok[1:]], dtype=float)
        if len(vals) < 6 or len(vals) % 2:
            continue
        pts = vals.reshape(-1, 2)
        pts[:, 0] = np.clip(pts[:, 0] * w, 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1] * h, 0, h - 1)
        polys.append(pts.astype(np.float32))
    return polys, (h, w), bgr


def poly_mask(poly: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
    return mask.astype(bool)


def poly_bbox(poly: np.ndarray) -> np.ndarray:
    return np.asarray([poly[:, 0].min(), poly[:, 1].min(), poly[:, 0].max(), poly[:, 1].max()], dtype=float)


def bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = aa + ab - inter
    return inter / union if union > 0 else 0.0


def box_mask(box: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    x1, y1, x2, y2 = box
    x1 = int(np.clip(math.floor(x1), 0, w - 1)); y1 = int(np.clip(math.floor(y1), 0, h - 1))
    x2 = int(np.clip(math.ceil(x2), 0, w)); y2 = int(np.clip(math.ceil(y2), 0, h))
    m = np.zeros(shape, dtype=bool)
    if x2 > x1 and y2 > y1:
        m[y1:y2, x1:x2] = True
    return m


def spatial_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    pred = pred.astype(bool); gt = gt.astype(bool)
    inter = int(np.logical_and(pred, gt).sum())
    pa, ga = int(pred.sum()), int(gt.sum())
    union = pa + ga - inter
    return {
        "pixel_iou": inter / union if union else 0.0,
        "dice": 2 * inter / (pa + ga) if pa + ga else 0.0,
        "gt_coverage": inter / ga if ga else 0.0,
        "spill_fraction": (pa - inter) / pa if pa else 0.0,
        "pred_gt_area_ratio": pa / ga if ga else math.nan,
    }


def greedy_match(gt_boxes: list[np.ndarray], pred_boxes: list[np.ndarray]) -> dict[int, int]:
    cand = []
    for gi, g in enumerate(gt_boxes):
        for pi, p in enumerate(pred_boxes):
            iou = bbox_iou(g, p)
            if iou > 0:
                cand.append((iou, gi, pi))
    cand.sort(reverse=True)
    used_g, used_p, out = set(), set(), {}
    for _, gi, pi in cand:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi); used_p.add(pi); out[gi] = pi
    return out


def extract_predictions(result: Any, task: str, shape: tuple[int, int]):
    if result.boxes is None or len(result.boxes) == 0:
        return [], [], []
    xyxy = result.boxes.xyxy.detach().float().cpu().numpy()
    conf = result.boxes.conf.detach().float().cpu().numpy()
    cls = result.boxes.cls.detach().long().cpu().numpy()
    seg_polys = result.masks.xy if task == "seg" and result.masks is not None else None
    boxes, masks, scores = [], [], []
    for idx in np.where(cls == 0)[0]:
        box = xyxy[idx].astype(float)
        boxes.append(box); scores.append(float(conf[idx]))
        if task == "det":
            masks.append(box_mask(box, shape))
        else:
            if seg_polys is None or idx >= len(seg_polys):
                masks.append(np.zeros(shape, dtype=bool))
            else:
                masks.append(poly_mask(np.asarray(seg_polys[idx], dtype=float), shape))
    return boxes, masks, scores


def official_val(seed: int, task: str, weight: Path) -> dict[str, Any]:
    model = YOLO(str(weight))
    m = model.val(data=str(SOURCE_SEG_YAML), imgsz=IMGSZ, batch=BATCH, device=DEVICE, workers=WORKERS,
                  conf=PRED_CONF, iou=PRED_IOU, plots=False, verbose=False)
    row = {
        "seed": seed, "task": task,
        "box_precision": float(m.box.mp), "box_recall": float(m.box.mr),
        "box_map50": float(m.box.map50), "box_map50_95": float(m.box.map),
    }
    if task == "seg" and getattr(m, "seg", None) is not None:
        row.update({
            "mask_precision": float(m.seg.mp), "mask_recall": float(m.seg.mr),
            "mask_map50": float(m.seg.map50), "mask_map50_95": float(m.seg.map),
        })
    del model
    return row


def geometry_eval(seed: int, task: str, weight: Path, data: pd.DataFrame) -> pd.DataFrame:
    cache = OUT / "geometry_cache" / f"{task}_seed{seed}.csv"
    if REUSE_CACHE and cache.is_file():
        return pd.read_csv(cache)
    model = YOLO(str(weight))
    results = model.predict(source=data["image_path"].astype(str).tolist(), imgsz=IMGSZ, batch=BATCH,
                            device=DEVICE, conf=PRED_CONF, iou=PRED_IOU, half=True,
                            save=False, verbose=False, stream=True)
    rows = []
    for idx, result in enumerate(results):
        image = Path(data.iloc[idx]["image_path"]); label = Path(data.iloc[idx]["label_path"])
        gt_polys, shape, _ = read_gt(image, label)
        gt_boxes = [poly_bbox(p) for p in gt_polys]
        pred_boxes, pred_masks, scores = extract_predictions(result, task, shape)
        match = greedy_match(gt_boxes, pred_boxes)
        for gi, gpoly in enumerate(gt_polys):
            gtmask = poly_mask(gpoly, shape)
            pi = match.get(gi)
            if pi is None:
                met = spatial_metrics(np.zeros(shape, dtype=bool), gtmask)
                score = 0.0; miou = 0.0; matched = 0
            else:
                met = spatial_metrics(pred_masks[pi], gtmask)
                score = scores[pi]; miou = bbox_iou(gt_boxes[gi], pred_boxes[pi]); matched = 1
            rows.append({"seed": seed, "task": task, "image_path": str(image), "gt_instance_index": gi,
                         "matched": matched, "confidence": score, "match_bbox_iou": miou, **met})
    del model
    df = pd.DataFrame(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False, encoding="utf-8-sig")
    return df


def summarize(df: pd.DataFrame, group_col: str, metrics: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(group_col):
        r = {group_col: key, "n": len(g)}
        for m in metrics:
            if m not in g.columns:
                continue
            x = pd.to_numeric(g[m], errors="coerce")
            if x.notna().any():
                r[f"{m}_mean"] = float(x.mean()); r[f"{m}_std"] = float(x.std(ddof=1))
        rows.append(r)
    return pd.DataFrame(rows)


def paired_effects(df: pd.DataFrame) -> pd.DataFrame:
    key = ["image_path", "gt_instance_index"]
    seg = df[df.task.eq("seg")].groupby(key, as_index=False).mean(numeric_only=True)
    det = df[df.task.eq("det")].groupby(key, as_index=False).mean(numeric_only=True)
    p = seg.merge(det, on=key, suffixes=("_seg", "_det"), validate="one_to_one")
    metrics = ["pixel_iou", "dice", "gt_coverage", "spill_fraction", "match_bbox_iou"]
    rows = []
    for j, m in enumerate(metrics):
        d = (p[f"{m}_seg"] - p[f"{m}_det"]).to_numpy(float)
        d = d[np.isfinite(d)]; n = len(d)
        rng = np.random.default_rng(STATS_SEED + j * 10)
        boot = np.empty(BOOTSTRAP_REPS)
        for i in range(BOOTSTRAP_REPS):
            boot[i] = d[rng.integers(0, n, size=n)].mean()
        lo, hi = np.quantile(boot, [0.025, 0.975])
        obs = abs(d.mean()); extreme = 0
        rng2 = np.random.default_rng(STATS_SEED + j * 10 + 1)
        for _ in range(SIGNFLIP_REPS):
            signs = rng2.choice([-1.0, 1.0], size=n)
            if abs(np.mean(d * signs)) >= obs - 1e-15:
                extreme += 1
        rows.append({"metric": m, "direction": "Seg-Det", "n_instance_clusters": n,
                     "seg_mean": float(p[f"{m}_seg"].mean()), "det_mean": float(p[f"{m}_det"].mean()),
                     "mean_delta": float(d.mean()), "ci95_low": float(lo), "ci95_high": float(hi),
                     "signflip_p": (extreme + 1) / (SIGNFLIP_REPS + 1)})
    return pd.DataFrame(rows)


def plot_bar(summary: pd.DataFrame, metric: str, ylabel: str, filename: str):
    order = ["det", "seg"]
    vals = [float(summary[summary.task.eq(t)][f"{metric}_mean"].iloc[0]) for t in order]
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    bars = ax.bar(["Detection\nBBox proxy", "Segmentation\nMask"], vals, width=0.62)
    ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=0.25)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, b.get_height(), f"{v:.3f}", ha="center", va="bottom")
    fig.tight_layout(); fig.savefig(OUT / filename, dpi=300, bbox_inches="tight"); plt.close(fig)


def representative_cases(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df.seed.eq(VIS_SEED)].copy()
    seg = sub[sub.task.eq("seg")][["image_path", "gt_instance_index", "pixel_iou"]].rename(columns={"pixel_iou":"seg_iou"})
    det = sub[sub.task.eq("det")][["image_path", "gt_instance_index", "pixel_iou"]].rename(columns={"pixel_iou":"det_iou"})
    p = seg.merge(det, on=["image_path", "gt_instance_index"], validate="one_to_one")
    p["delta"] = p.seg_iou - p.det_iou
    q = p.groupby("image_path", as_index=False).agg(seg_iou=("seg_iou","mean"), det_iou=("det_iou","mean"), delta=("delta","mean"))
    n_hi = max(1, N_CASES // 2); n_lo = N_CASES - n_hi
    hi = q.sort_values("delta", ascending=False).head(n_hi).copy(); hi["case_type"] = "seg_spatial_advantage"
    lo = q.sort_values("delta", ascending=True).head(n_lo).copy(); lo["case_type"] = "det_advantage_or_seg_failure"
    return pd.concat([hi, lo], ignore_index=True)


def overlay_mask(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = rgb.copy().astype(float)
    overlay = np.zeros_like(out); overlay[..., 0] = 255
    alpha = 0.35
    idx = mask.astype(bool)
    out[idx] = out[idx] * (1 - alpha) + overlay[idx] * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_boxes(rgb: np.ndarray, boxes: list[np.ndarray]) -> np.ndarray:
    out = rgb.copy()
    for box in boxes:
        x1, y1, x2, y2 = np.round(box).astype(int).tolist()
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 0, 0), 3)
    return out


def render_cases(cases: pd.DataFrame, manifest: pd.DataFrame):
    seg_model = YOLO(str(SEG_WEIGHTS[VIS_SEED])); det_model = YOLO(str(DET_WEIGHTS[VIS_SEED]))
    label_map = dict(zip(manifest.image_path.astype(str), manifest.label_path.astype(str)))
    outdir = OUT / "representative_cases"; outdir.mkdir(parents=True, exist_ok=True)
    for idx, r in cases.iterrows():
        image = Path(r.image_path); label = Path(label_map[str(image)])
        gt_polys, shape, bgr = read_gt(image, label); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt_union = np.zeros(shape, bool)
        for p in gt_polys: gt_union |= poly_mask(p, shape)
        sr = seg_model.predict(str(image), imgsz=IMGSZ, conf=PRED_CONF, iou=PRED_IOU, device=DEVICE, half=True, verbose=False)[0]
        dr = det_model.predict(str(image), imgsz=IMGSZ, conf=PRED_CONF, iou=PRED_IOU, device=DEVICE, half=True, verbose=False)[0]
        sboxes, smasks, _ = extract_predictions(sr, "seg", shape); dboxes, _, _ = extract_predictions(dr, "det", shape)
        seg_union = np.zeros(shape, bool)
        for m in smasks: seg_union |= m
        panels = [(rgb, "Original"), (overlay_mask(rgb, gt_union), "GT polygon"), (draw_boxes(rgb, dboxes), "Detection bbox"), (overlay_mask(rgb, seg_union), "Segmentation mask")]
        fig, axes = plt.subplots(1, 4, figsize=(15, 4))
        for ax, (img, title) in zip(axes, panels): ax.imshow(img); ax.set_title(title); ax.axis("off")
        fig.suptitle(f"Case {idx+1:02d} | ΔPixelIoU={r.delta:+.3f}")
        fig.tight_layout(); fig.savefig(outdir / f"case_{idx+1:02d}_{r.case_type}.png", dpi=250, bbox_inches="tight"); plt.close(fig)
    del seg_model, det_model


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    require(SOURCE_SEG_YAML)
    for s in SEEDS:
        require(SEG_WEIGHTS[s]); require(DET_WEIGHTS[s])

    manifest, source = choose_localization_set()
    manifest.to_csv(OUT / "localization_dataset_manifest.csv", index=False, encoding="utf-8-sig")

    official_rows, geom_frames = [], []
    for s in SEEDS:
        for task, weight in [("seg", SEG_WEIGHTS[s]), ("det", DET_WEIGHTS[s])]:
            print(f"\n[{task.upper()}] seed={s} official validation")
            official_rows.append(official_val(s, task, weight))
            print(f"[{task.upper()}] seed={s} pixel geometry")
            geom_frames.append(geometry_eval(s, task, weight, manifest))

    official = pd.DataFrame(official_rows)
    geometry = pd.concat(geom_frames, ignore_index=True)
    official_summary = summarize(official, "task", ["box_precision","box_recall","box_map50","box_map50_95","mask_precision","mask_recall","mask_map50","mask_map50_95"])
    geometry_summary = summarize(geometry, "task", ["matched","confidence","match_bbox_iou","pixel_iou","dice","gt_coverage","spill_fraction","pred_gt_area_ratio"])
    effects = paired_effects(geometry)
    cases = representative_cases(geometry)

    official.to_csv(OUT / "official_validation_metrics_per_seed.csv", index=False, encoding="utf-8-sig")
    official_summary.to_csv(OUT / "official_validation_metrics_summary.csv", index=False, encoding="utf-8-sig")
    geometry.to_csv(OUT / "pixel_localization_per_instance.csv", index=False, encoding="utf-8-sig")
    geometry_summary.to_csv(OUT / "pixel_localization_summary.csv", index=False, encoding="utf-8-sig")
    effects.to_csv(OUT / "paired_localization_effects.csv", index=False, encoding="utf-8-sig")
    cases.to_csv(OUT / "representative_case_selection.csv", index=False, encoding="utf-8-sig")

    plot_bar(geometry_summary, "pixel_iou", "Pixel IoU", "fig_pixel_iou_bbox_vs_mask.png")
    plot_bar(geometry_summary, "dice", "Dice coefficient", "fig_dice_bbox_vs_mask.png")
    plot_bar(geometry_summary, "spill_fraction", "Background spill fraction", "fig_spill_bbox_vs_mask.png")
    render_cases(cases, manifest)

    save_json(OUT / "stage11d2b_summary.json", {
        "version": VERSION,
        "source": source,
        "seeds": SEEDS,
        "vis_seed": VIS_SEED,
        "interpretation": [
            "Official box/mask AP is measured on Stage7C validation.",
            "Custom pixel geometry compares Seg mask with GT polygon; Detector bbox is rasterized as a rectangular mask against the same GT polygon.",
            "Pixel IoU/Dice/spill therefore measure spatial representation quality, not image-level classification.",
            "No retraining and no threshold retuning are performed."
        ]
    })

    print("\n" + "="*100 + "\nOFFICIAL VALIDATION SUMMARY\n" + "="*100)
    print(official_summary.to_string(index=False))
    print("\n" + "="*100 + "\nPIXEL LOCALIZATION SUMMARY\n" + "="*100)
    print(geometry_summary.to_string(index=False))
    print("\n" + "="*100 + "\nPAIRED LOCALIZATION EFFECTS\n" + "="*100)
    print(effects.to_string(index=False))
    print("\n" + "="*100 + "\nREPRESENTATIVE CASES\n" + "="*100)
    print(cases.to_string(index=False))
    print("\nResults:", OUT)


if __name__ == "__main__":
    main()
