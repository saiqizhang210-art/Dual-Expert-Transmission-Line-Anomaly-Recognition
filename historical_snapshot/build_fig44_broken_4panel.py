#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build Fig. 4-4 as a clean 1x4 panel:
(a) Original image
(b) Ground-truth mask
(c) Detection box
(d) Segmentation mask

No bar chart. No overall title.
Designed for the broken-strand representation comparison figure.

Typical usage:
    python build_fig44_broken_4panel.py
or:
    IMAGE_PATH=/path/to/your/image.jpg python build_fig44_broken_4panel.py
or:
    CASE_TYPE=seg_spatial_advantage CASE_INDEX=0 python build_fig44_broken_4panel.py

Outputs:
    /root/autodl-tmp/runs/fig44_broken_4panel/
        fig44_broken_4panel.png
        fig44_broken_4panel.pdf
        original.png
        gt.png
        det.png
        seg.png
        selected_case_info.txt
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO
import torch

ROOT = Path("/root/autodl-tmp")
OUTDIR = Path(os.environ.get("OUTDIR", str(ROOT / "runs/fig44_broken_4panel")))
OUTDIR.mkdir(parents=True, exist_ok=True)

# ---------- configurable defaults ----------
REPRESENTATIVE_CSV = Path(os.environ.get(
    "REPRESENTATIVE_CSV",
    str(ROOT / "runs/stage11d2b_broken_localization_analysis/representative_case_selection.csv")
))
MANIFEST_CSV = Path(os.environ.get(
    "MANIFEST_CSV",
    str(ROOT / "runs/stage11d2b_broken_localization_analysis/localization_dataset_manifest.csv")
))
CASE_TYPE = os.environ.get("CASE_TYPE", "seg_spatial_advantage")
CASE_INDEX = int(os.environ.get("CASE_INDEX", "0"))
IMAGE_PATH_ENV = os.environ.get("IMAGE_PATH", "").strip()

# Controlled det vs seg comparison figure defaults
DET_WEIGHT = Path(os.environ.get(
    "DET_WEIGHT",
    str(ROOT / "runs/stage11d2_v5_controlled_seg_vs_det_150ep/training/det/seed_44/controlled_yolov8s_det/weights/best.pt")
))
SEG_WEIGHT = Path(os.environ.get(
    "SEG_WEIGHT",
    str(ROOT / "runs/stage7c_3seed_leakage_free_v3/seed_44/seg_training/seg_seed44/weights/best.pt")
))

REQUESTED_DEVICE = os.environ.get("DEVICE", "auto").strip().lower()

def resolve_device() -> str:
    if REQUESTED_DEVICE in {"auto", ""}:
        return "0" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"
    if REQUESTED_DEVICE != "cpu" and (not torch.cuda.is_available() or torch.cuda.device_count() == 0):
        print(f"[WARN] CUDA device {REQUESTED_DEVICE!r} requested, but CUDA is unavailable. Falling back to CPU.")
        return "cpu"
    return REQUESTED_DEVICE

DEVICE = resolve_device()
IMGSZ_DET = int(os.environ.get("IMGSZ_DET", "640"))
IMGSZ_SEG = int(os.environ.get("IMGSZ_SEG", "640"))
CONF = float(os.environ.get("CONF", "0.001"))
IOU = float(os.environ.get("IOU", "0.70"))

DPI = int(os.environ.get("DPI", "300"))
FONT_SIZE = int(os.environ.get("FONT_SIZE", "18"))
LABEL_SIZE = int(os.environ.get("LABEL_SIZE", "20"))
LINE_W = int(os.environ.get("LINE_W", "3"))
MASK_ALPHA = float(os.environ.get("MASK_ALPHA", "0.40"))


# ---------- utilities ----------
def ensure_exists(p: Path, name: str) -> None:
    if not p.exists():
        raise FileNotFoundError(f"{name} not found: {p}")


def choose_image_path() -> Path:
    if IMAGE_PATH_ENV:
        p = Path(IMAGE_PATH_ENV)
        ensure_exists(p, "IMAGE_PATH")
        return p

    ensure_exists(REPRESENTATIVE_CSV, "REPRESENTATIVE_CSV")
    df = pd.read_csv(REPRESENTATIVE_CSV)
    if "case_type" not in df.columns or "image_path" not in df.columns:
        raise RuntimeError(f"Unexpected representative CSV format: {REPRESENTATIVE_CSV}")

    sub = df[df["case_type"].astype(str) == CASE_TYPE].reset_index(drop=True)
    if len(sub) == 0:
        raise RuntimeError(f"No rows found for CASE_TYPE={CASE_TYPE} in {REPRESENTATIVE_CSV}")
    if CASE_INDEX < 0 or CASE_INDEX >= len(sub):
        raise IndexError(f"CASE_INDEX={CASE_INDEX} out of range for CASE_TYPE={CASE_TYPE}, count={len(sub)}")

    return Path(sub.loc[CASE_INDEX, "image_path"])


def resolve_label_path(image_path: Path) -> Path:
    if MANIFEST_CSV.exists():
        df = pd.read_csv(MANIFEST_CSV)
        if {"image_path", "label_path"}.issubset(df.columns):
            hit = df[df["image_path"].astype(str) == str(image_path)]
            if len(hit):
                p = Path(hit.iloc[0]["label_path"])
                if p.exists():
                    return p

    # fallback by path convention
    p = Path(str(image_path).replace("/images/", "/labels/"))
    p = p.with_suffix(".txt")
    ensure_exists(p, "label path")
    return p


def load_rgb_image(image_path: Path) -> np.ndarray:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read image: {image_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def parse_yolo_seg_txt(label_path: Path, h: int, w: int) -> List[np.ndarray]:
    polys: List[np.ndarray] = []
    txt = label_path.read_text(encoding="utf-8").strip()
    if not txt:
        return polys
    for line in txt.splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        vals = [float(x) for x in parts[1:]]  # ignore cls id
        if len(vals) % 2 != 0:
            continue
        pts = np.array(vals, dtype=np.float32).reshape(-1, 2)
        pts[:, 0] *= w
        pts[:, 1] *= h
        polys.append(pts)
    return polys


def draw_gt_panel(img: np.ndarray, polys: List[np.ndarray]) -> np.ndarray:
    out = img.copy()
    if not polys:
        return out
    overlay = out.copy()
    for poly in polys:
        poly_i = np.round(poly).astype(np.int32)
        cv2.fillPoly(overlay, [poly_i], color=(255, 0, 0))
        cv2.polylines(out, [poly_i], isClosed=True, color=(255, 255, 0), thickness=LINE_W)
    out = cv2.addWeighted(overlay, MASK_ALPHA, out, 1 - MASK_ALPHA, 0)
    return out


def pick_top_det(result) -> Optional[Tuple[np.ndarray, float]]:
    if result.boxes is None or len(result.boxes) == 0:
        return None
    confs = result.boxes.conf.detach().cpu().numpy()
    boxes = result.boxes.xyxy.detach().cpu().numpy()
    idx = int(np.argmax(confs))
    return boxes[idx], float(confs[idx])


def draw_det_panel(img: np.ndarray, result) -> np.ndarray:
    out = img.copy()
    top = pick_top_det(result)
    if top is None:
        return out
    box, conf = top
    x1, y1, x2, y2 = np.round(box).astype(int)
    cv2.rectangle(out, (x1, y1), (x2, y2), color=(0, 255, 255), thickness=LINE_W)
    label = f"broken {conf:.3f}"
    cv2.putText(out, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return out


def pick_top_seg(result) -> Optional[Tuple[np.ndarray, float]]:
    if result.boxes is None or len(result.boxes) == 0:
        return None
    if result.masks is None or result.masks.data is None or len(result.masks.data) == 0:
        return None
    confs = result.boxes.conf.detach().cpu().numpy()
    masks = result.masks.data.detach().cpu().numpy()
    idx = int(np.argmax(confs))
    return masks[idx], float(confs[idx])


def draw_seg_panel(img: np.ndarray, result) -> np.ndarray:
    out = img.copy()
    top = pick_top_seg(result)
    if top is None:
        return out
    mask, conf = top
    # Resize to image size if needed
    if mask.shape[:2] != img.shape[:2]:
        mask = cv2.resize(mask.astype(np.float32), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    mask_bin = (mask > 0.5).astype(np.uint8)

    overlay = out.copy()
    overlay[mask_bin > 0] = (0, 255, 0)
    out = cv2.addWeighted(overlay, MASK_ALPHA, out, 1 - MASK_ALPHA, 0)

    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 255, 0), LINE_W)

    ys, xs = np.where(mask_bin > 0)
    if len(xs):
        x1, y1 = int(xs.min()), int(ys.min())
        label = f"broken {conf:.3f}"
        cv2.putText(out, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
    return out


def run_models(image_path: Path):
    ensure_exists(DET_WEIGHT, "DET_WEIGHT")
    ensure_exists(SEG_WEIGHT, "SEG_WEIGHT")

    print(f"Loading detection model: {DET_WEIGHT}")
    det_model = YOLO(str(DET_WEIGHT))
    print(f"Loading segmentation model: {SEG_WEIGHT}")
    seg_model = YOLO(str(SEG_WEIGHT))

    det_res = det_model.predict(
        source=str(image_path), imgsz=IMGSZ_DET, conf=CONF, iou=IOU,
        device=DEVICE, verbose=False
    )[0]
    seg_res = seg_model.predict(
        source=str(image_path), imgsz=IMGSZ_SEG, conf=CONF, iou=IOU,
        device=DEVICE, verbose=False
    )[0]
    return det_res, seg_res


def save_image(path: Path, arr: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))


def plot_four_panel(original: np.ndarray, gt: np.ndarray, det: np.ndarray, seg: np.ndarray, out_png: Path, out_pdf: Path):
    panels = [original, gt, det, seg]
    titles = ["(a) Original", "(b) Ground Truth", "(c) Detection Box", "(d) Segmentation Mask"]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    for ax, panel, title in zip(axes, panels, titles):
        ax.imshow(panel)
        ax.set_title(title, fontsize=FONT_SIZE, pad=10)
        ax.axis("off")

    plt.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.02, wspace=0.03)
    fig.savefig(out_png, dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_pdf, dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    print("=" * 110)
    print("Build Fig4-4 Broken Representation | 4-panel version")
    print("No bar chart. No overall title. 1x4 comparison only.")
    print("=" * 110)

    image_path = choose_image_path()
    ensure_exists(image_path, "selected image")
    label_path = resolve_label_path(image_path)

    print(f"Selected image : {image_path}")
    print(f"Label path     : {label_path}")
    print(f"DET weight     : {DET_WEIGHT}")
    print(f"SEG weight     : {SEG_WEIGHT}")
    print(f"Output dir     : {OUTDIR}")

    img = load_rgb_image(image_path)
    h, w = img.shape[:2]
    gt_polys = parse_yolo_seg_txt(label_path, h, w)

    det_res, seg_res = run_models(image_path)

    panel_original = img.copy()
    panel_gt = draw_gt_panel(img, gt_polys)
    panel_det = draw_det_panel(img, det_res)
    panel_seg = draw_seg_panel(img, seg_res)

    save_image(OUTDIR / "original.png", panel_original)
    save_image(OUTDIR / "gt.png", panel_gt)
    save_image(OUTDIR / "det.png", panel_det)
    save_image(OUTDIR / "seg.png", panel_seg)

    out_png = OUTDIR / "fig44_broken_4panel.png"
    out_pdf = OUTDIR / "fig44_broken_4panel.pdf"
    plot_four_panel(panel_original, panel_gt, panel_det, panel_seg, out_png, out_pdf)

    info = {
        "image_path": str(image_path),
        "label_path": str(label_path),
        "case_type": CASE_TYPE if not IMAGE_PATH_ENV else "manual_IMAGE_PATH",
        "case_index": CASE_INDEX,
        "det_weight": str(DET_WEIGHT),
        "seg_weight": str(SEG_WEIGHT),
        "out_png": str(out_png),
        "out_pdf": str(out_pdf),
    }
    with open(OUTDIR / "selected_case_info.txt", "w", encoding="utf-8") as f:
        for k, v in info.items():
            f.write(f"{k}: {v}\n")

    print("\nDONE")
    print(f"PNG : {out_png}")
    print(f"PDF : {out_pdf}")
    print(f"Info: {OUTDIR / 'selected_case_info.txt'}")


if __name__ == "__main__":
    main()
