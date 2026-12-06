#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build Fig. 4-4: Comparison of different spatial representation modes for broken-strand anomaly.

Outputs:
  1) One full composite figure with 5 panels:
     (a) dataset-level bar chart: Pixel IoU / Dice / Background Spill
     (b) Original image
     (c) GT mask
     (d) Detection box
     (e) Segmentation mask
  2) Five independent subfigures saved separately.

This script is designed to work directly from existing experiment results.
It only re-infers ONE representative broken-strand image, so CPU mode is acceptable.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

try:
    import cv2
except Exception:
    cv2 = None

from ultralytics import YOLO


# =========================
# Config
# =========================
DEFAULT_CASE_IMAGE = "/root/autodl-tmp/runs/stage7c_3seed_leakage_free_v3/clean_datasets/segmentation/images/val/positive_7a871e4e00e53918.jpg"
DEFAULT_MANIFEST = "/root/autodl-tmp/runs/stage11d2b_broken_localization_analysis/localization_dataset_manifest.csv"
DEFAULT_SUMMARY_CSV = "/root/autodl-tmp/runs/stage11d2b_broken_localization_analysis/pixel_localization_summary.csv"
DEFAULT_DET_GEOM = "/root/autodl-tmp/runs/stage11d2b_broken_localization_analysis/geometry_cache/det_seed44.csv"
DEFAULT_SEG_GEOM = "/root/autodl-tmp/runs/stage11d2b_broken_localization_analysis/geometry_cache/seg_seed44.csv"

DET_WEIGHT_CANDIDATES = [
    "/root/autodl-tmp/runs/stage11d2_v5_controlled_seg_vs_det_150ep/training/det/seed_44/controlled_yolov8s_det/weights/best.pt",
    "/root/autodl-tmp/runs/stage11d2_v3_controlled_seg_vs_det/training/det/seed_44/controlled_yolov8s_det/weights/best.pt",
]
SEG_WEIGHT_CANDIDATES = [
    "/root/autodl-tmp/runs/stage11d2_v5_controlled_seg_vs_det_150ep/training/seg/seed_44/controlled_yolov8s_seg/weights/best.pt",
    "/root/autodl-tmp/runs/stage11d2_v3_controlled_seg_vs_det/training/seg/seed_44/controlled_yolov8s_seg/weights/best.pt",
]

OUTDIR = Path(os.getenv("OUTDIR", "/root/autodl-tmp/runs/paper_fig44_broken_representation"))
DEVICE = os.getenv("DEVICE", "cpu")
CASE_IMAGE = Path(os.getenv("CASE_IMAGE", DEFAULT_CASE_IMAGE))
MANIFEST_CSV = Path(os.getenv("MANIFEST_CSV", DEFAULT_MANIFEST))
SUMMARY_CSV = Path(os.getenv("SUMMARY_CSV", DEFAULT_SUMMARY_CSV))
DET_GEOM_CSV = Path(os.getenv("DET_GEOM_CSV", DEFAULT_DET_GEOM))
SEG_GEOM_CSV = Path(os.getenv("SEG_GEOM_CSV", DEFAULT_SEG_GEOM))
DETECT_IMGSZ = int(os.getenv("DETECT_IMGSZ", "640"))
SEGMENT_IMGSZ = int(os.getenv("SEGMENT_IMGSZ", "640"))

# Colors (RGB)
GT_COLOR = (52, 199, 89)       # green
DET_COLOR = (255, 149, 0)      # orange
SEG_COLOR = (10, 132, 255)     # blue
TEXT_BOX_FACE = (255/255, 255/255, 255/255, 0.82)


# =========================
# Utilities
# =========================
def pick_first_existing(paths: List[str]) -> Path:
    for p in paths:
        pp = Path(p)
        if pp.exists():
            return pp
    raise FileNotFoundError(f"None of the candidate paths exist: {paths}")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def set_matplotlib_font() -> None:
    # Try common CJK-capable fonts first; fall back to DejaVu Sans.
    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC",
        "SimHei",
        "Microsoft YaHei",
        "WenQuanYi Zen Hei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def load_image_rgb(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def save_rgb(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(arr.astype(np.uint8)).save(path)


def resize_mask(mask: np.ndarray, size_hw: Tuple[int, int]) -> np.ndarray:
    h, w = size_hw
    mask = mask.astype(np.float32)
    if mask.shape == (h, w):
        return (mask > 0.5).astype(np.uint8)
    if cv2 is not None:
        resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        pil = Image.fromarray((mask * 255).astype(np.uint8))
        pil = pil.resize((w, h), Image.NEAREST)
        resized = np.array(pil).astype(np.float32) / 255.0
    return (resized > 0.5).astype(np.uint8)


def overlay_mask(image: np.ndarray, mask: np.ndarray, color: Tuple[int, int, int], alpha: float = 0.45) -> np.ndarray:
    mask = (mask > 0).astype(np.uint8)
    out = image.copy().astype(np.float32)
    color_arr = np.array(color, dtype=np.float32)
    out[mask == 1] = (1 - alpha) * out[mask == 1] + alpha * color_arr
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_mask_boundary(image: np.ndarray, mask: np.ndarray, color: Tuple[int, int, int], width: int = 3) -> np.ndarray:
    pil = Image.fromarray(image)
    draw = ImageDraw.Draw(pil)
    m = (mask > 0).astype(np.uint8)
    if cv2 is not None:
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            cnt = cnt[:, 0, :]
            if len(cnt) >= 2:
                pts = [tuple(map(int, p)) for p in cnt]
                draw.line(pts + [pts[0]], fill=color, width=width)
    return np.array(pil)


def draw_box(image: np.ndarray, xyxy: Tuple[float, float, float, float], color: Tuple[int, int, int], width: int = 4) -> np.ndarray:
    pil = Image.fromarray(image)
    draw = ImageDraw.Draw(pil)
    x1, y1, x2, y2 = map(float, xyxy)
    for k in range(width):
        draw.rectangle([x1-k, y1-k, x2+k, y2+k], outline=color)
    return np.array(pil)


def add_corner_tag(image: np.ndarray, text: str) -> np.ndarray:
    # Lightweight tag directly on saved single images if needed.
    pil = Image.fromarray(image)
    draw = ImageDraw.Draw(pil)
    draw.rectangle([10, 10, 180, 46], fill=(255, 255, 255))
    draw.text((18, 18), text, fill=(0, 0, 0))
    return np.array(pil)


# =========================
# Data loading
# =========================
def resolve_label_path(case_image: Path, manifest_csv: Path) -> Path:
    df = pd.read_csv(manifest_csv)
    row = df[df["image_path"] == str(case_image)]
    if len(row) != 1:
        raise RuntimeError(f"Could not uniquely resolve label_path for {case_image}")
    return Path(row.iloc[0]["label_path"])


def parse_yolo_seg_polygons(label_path: Path, image_size: Tuple[int, int]) -> List[np.ndarray]:
    w, h = image_size
    polys: List[np.ndarray] = []
    lines = label_path.read_text(encoding="utf-8").strip().splitlines()
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        vals = list(map(float, parts[1:]))
        if len(vals) % 2 != 0:
            continue
        pts = np.array(vals, dtype=np.float32).reshape(-1, 2)
        pts[:, 0] *= w
        pts[:, 1] *= h
        polys.append(pts)
    if not polys:
        raise RuntimeError(f"No polygon points parsed from {label_path}")
    return polys


def polygons_to_mask(polygons: List[np.ndarray], image_hw: Tuple[int, int]) -> np.ndarray:
    h, w = image_hw
    mask_img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask_img)
    for poly in polygons:
        pts = [tuple(map(float, p)) for p in poly]
        draw.polygon(pts, outline=1, fill=1)
    return np.array(mask_img).astype(np.uint8)


def load_summary_metrics(summary_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(summary_csv)
    needed = ["task", "pixel_iou_mean", "dice_mean", "spill_fraction_mean"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing columns in {summary_csv}: {missing}")
    return df[needed].copy()


def load_case_geometry(csv_path: Path, case_image: Path) -> pd.Series:
    df = pd.read_csv(csv_path)
    row = df[df["image_path"] == str(case_image)]
    if len(row) < 1:
        raise RuntimeError(f"Case not found in {csv_path}: {case_image}")
    return row.iloc[0]


# =========================
# Inference
# =========================
def infer_best_box(weight: Path, image_path: Path, device: str, imgsz: int) -> Tuple[Tuple[float, float, float, float], float]:
    model = YOLO(str(weight))
    result = model.predict(
        source=str(image_path),
        imgsz=imgsz,
        conf=0.001,
        iou=0.70,
        device=device,
        verbose=False,
        save=False,
    )[0]
    if result.boxes is None or len(result.boxes) == 0:
        raise RuntimeError("No detection box predicted.")
    confs = result.boxes.conf.cpu().numpy()
    best_idx = int(np.argmax(confs))
    xyxy = result.boxes.xyxy.cpu().numpy()[best_idx].tolist()
    return tuple(xyxy), float(confs[best_idx])


def infer_best_mask(weight: Path, image_path: Path, device: str, imgsz: int, image_hw: Tuple[int, int]) -> Tuple[np.ndarray, float]:
    model = YOLO(str(weight))
    result = model.predict(
        source=str(image_path),
        imgsz=imgsz,
        conf=0.001,
        iou=0.70,
        device=device,
        verbose=False,
        save=False,
    )[0]
    if result.boxes is None or len(result.boxes) == 0 or result.masks is None:
        raise RuntimeError("No segmentation mask predicted.")
    confs = result.boxes.conf.cpu().numpy()
    best_idx = int(np.argmax(confs))
    m = result.masks.data[best_idx].cpu().numpy()
    m = resize_mask(m, image_hw)
    return m, float(confs[best_idx])


# =========================
# Figure drawing
# =========================
def make_bar_panel(ax, summary_df: pd.DataFrame) -> None:
    det = summary_df[summary_df["task"] == "det"].iloc[0]
    seg = summary_df[summary_df["task"] == "seg"].iloc[0]

    metrics = ["Pixel IoU ↑", "Dice ↑", "Background Spill ↓"]
    det_vals = [det["pixel_iou_mean"], det["dice_mean"], det["spill_fraction_mean"]]
    seg_vals = [seg["pixel_iou_mean"], seg["dice_mean"], seg["spill_fraction_mean"]]

    x = np.arange(len(metrics))
    width = 0.34

    bars1 = ax.bar(x - width / 2, det_vals, width, label="Detection Box", color="#F5A623")
    bars2 = ax.bar(x + width / 2, seg_vals, width, label="Segmentation Mask", color="#2D8CFF")

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Value", fontsize=12)
    ax.set_title("(a) Quantitative Comparison", fontsize=14, pad=10, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=10, frameon=True, loc="upper center")

    for bars in [bars1, bars2]:
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width()/2, h + 0.018, f"{h:.3f}", ha="center", va="bottom", fontsize=9)

    ax.text(
        0.02,
        0.03,
        "Higher is better for Pixel IoU and Dice;\nLower is better for Background Spill.",
        transform=ax.transAxes,
        fontsize=9.5,
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.8", alpha=0.9),
    )


def format_metric_text(prefix: str, row: pd.Series) -> str:
    return (
        f"{prefix}\n"
        f"Pixel IoU={row['pixel_iou']:.3f}\n"
        f"Dice={row['dice']:.3f}\n"
        f"Spill={row['spill_fraction']:.3f}"
    )


def add_metric_box(ax, text: str) -> None:
    ax.text(
        0.02,
        0.02,
        text,
        transform=ax.transAxes,
        fontsize=9.5,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="0.75", alpha=0.90),
    )


def save_single_image_panel(path: Path, image: np.ndarray, title: str) -> None:
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111)
    ax.imshow(image)
    ax.axis("off")
    ax.set_title(title, fontsize=16, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_single_bar_panel(path: Path, summary_df: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(7.2, 5.2))
    ax = fig.add_subplot(111)
    make_bar_panel(ax, summary_df)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =========================
# Main
# =========================
def main() -> None:
    set_matplotlib_font()
    ensure_dir(OUTDIR)

    det_weight = Path(os.getenv("DET_WEIGHT", str(pick_first_existing(DET_WEIGHT_CANDIDATES))))
    seg_weight = Path(os.getenv("SEG_WEIGHT", str(pick_first_existing(SEG_WEIGHT_CANDIDATES))))

    print("=" * 110)
    print("Build Fig. 4-4 | Broken-Strand Spatial Representation Comparison")
    print("=" * 110)
    print(f"case image : {CASE_IMAGE}")
    print(f"manifest   : {MANIFEST_CSV}")
    print(f"summary    : {SUMMARY_CSV}")
    print(f"det geom   : {DET_GEOM_CSV}")
    print(f"seg geom   : {SEG_GEOM_CSV}")
    print(f"det weight : {det_weight}")
    print(f"seg weight : {seg_weight}")
    print(f"device     : {DEVICE}")
    print(f"outdir     : {OUTDIR}")

    if not CASE_IMAGE.exists():
        raise FileNotFoundError(CASE_IMAGE)

    label_path = resolve_label_path(CASE_IMAGE, MANIFEST_CSV)
    summary_df = load_summary_metrics(SUMMARY_CSV)
    det_case = load_case_geometry(DET_GEOM_CSV, CASE_IMAGE)
    seg_case = load_case_geometry(SEG_GEOM_CSV, CASE_IMAGE)

    image = load_image_rgb(CASE_IMAGE)
    h, w = image.shape[:2]

    polygons = parse_yolo_seg_polygons(label_path, (w, h))
    gt_mask = polygons_to_mask(polygons, (h, w))
    gt_overlay = draw_mask_boundary(overlay_mask(image, gt_mask, GT_COLOR, alpha=0.38), gt_mask, GT_COLOR, width=3)

    print("Running single-image inference for detection and segmentation...")
    det_box, det_conf = infer_best_box(det_weight, CASE_IMAGE, DEVICE, DETECT_IMGSZ)
    seg_mask, seg_conf = infer_best_mask(seg_weight, CASE_IMAGE, DEVICE, SEGMENT_IMGSZ, (h, w))

    det_overlay = draw_box(image, det_box, DET_COLOR, width=4)
    seg_overlay = draw_mask_boundary(overlay_mask(image, seg_mask, SEG_COLOR, alpha=0.42), seg_mask, SEG_COLOR, width=3)

    # Save raw panel images
    panel_a = OUTDIR / "fig44a_metrics_bar.png"
    panel_b = OUTDIR / "fig44b_original.png"
    panel_c = OUTDIR / "fig44c_gt_mask.png"
    panel_d = OUTDIR / "fig44d_detection_box.png"
    panel_e = OUTDIR / "fig44e_segmentation_mask.png"

    save_single_bar_panel(panel_a, summary_df)
    save_single_image_panel(panel_b, image, "(b) Original Image")
    save_single_image_panel(panel_c, gt_overlay, "(c) GT Mask")
    save_single_image_panel(panel_d, det_overlay, "(d) Detection Box")
    save_single_image_panel(panel_e, seg_overlay, "(e) Segmentation Mask")

    # Full composite figure
    fig = plt.figure(figsize=(24, 5.6), facecolor="white")
    gs = fig.add_gridspec(1, 5, width_ratios=[1.45, 1, 1, 1, 1], wspace=0.18)
    axes = [fig.add_subplot(gs[0, i]) for i in range(5)]

    # (a)
    make_bar_panel(axes[0], summary_df)

    # (b)
    axes[1].imshow(image)
    axes[1].axis("off")
    axes[1].set_title("(b) Original Image", fontsize=14, pad=10, fontweight="bold")

    # (c)
    axes[2].imshow(gt_overlay)
    axes[2].axis("off")
    axes[2].set_title("(c) GT Mask", fontsize=14, pad=10, fontweight="bold")

    # (d)
    axes[3].imshow(det_overlay)
    axes[3].axis("off")
    axes[3].set_title("(d) Detection Box", fontsize=14, pad=10, fontweight="bold")
    add_metric_box(axes[3], format_metric_text(f"Conf={det_case['confidence']:.3f}", det_case))

    # (e)
    axes[4].imshow(seg_overlay)
    axes[4].axis("off")
    axes[4].set_title("(e) Segmentation Mask", fontsize=14, pad=10, fontweight="bold")
    add_metric_box(axes[4], format_metric_text(f"Conf={seg_case['confidence']:.3f}", seg_case))

    fig.suptitle(
        "Fig. 4-4  Comparison of Different Spatial Representation Modes for Broken-Strand Anomaly",
        fontsize=17,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()

    composite_png = OUTDIR / "fig44_broken_spatial_representation_composite.png"
    composite_pdf = OUTDIR / "fig44_broken_spatial_representation_composite.pdf"
    fig.savefig(composite_png, dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(composite_pdf, dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Save a small case meta table
    meta = pd.DataFrame([
        {
            "case_image": str(CASE_IMAGE),
            "label_path": str(label_path),
            "det_weight": str(det_weight),
            "seg_weight": str(seg_weight),
            "det_conf_runtime": det_conf,
            "seg_conf_runtime": seg_conf,
            "det_pixel_iou_csv": float(det_case["pixel_iou"]),
            "seg_pixel_iou_csv": float(seg_case["pixel_iou"]),
            "det_dice_csv": float(det_case["dice"]),
            "seg_dice_csv": float(seg_case["dice"]),
            "det_spill_csv": float(det_case["spill_fraction"]),
            "seg_spill_csv": float(seg_case["spill_fraction"]),
        }
    ])
    meta_csv = OUTDIR / "fig44_case_metadata.csv"
    meta.to_csv(meta_csv, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 110)
    print("DONE")
    print("=" * 110)
    print(f"Composite PNG : {composite_png}")
    print(f"Composite PDF : {composite_pdf}")
    print(f"Panel (a)     : {panel_a}")
    print(f"Panel (b)     : {panel_b}")
    print(f"Panel (c)     : {panel_c}")
    print(f"Panel (d)     : {panel_d}")
    print(f"Panel (e)     : {panel_e}")
    print(f"Case meta CSV : {meta_csv}")


if __name__ == "__main__":
    main()
