#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
rebuild_final_occlusion_reselected.py

重新挑选代表样本并生成：
1) 一张论文总图：3 × 5（原图 + 4 方法）
2) 12 张独立热力图：3 类 × 4 方法
3) 3 张对应原始图，方便后续排版/检查

本版重新选择：
- Broken Strand -> Set 04
- Foreign Object -> Set 01
- Bird Nest      -> Set 07

说明：
- 不再硬编码候选图片文件名；
- 直接读取之前 V3/V3.2 已生成的 run_config_and_summary.json，
  因而使用的是你服务器上真实候选集中的原图；
- 遮挡敏感性计算逻辑与之前保持一致。
"""

from __future__ import annotations

import os
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO, RTDETR


# ============================================================
# 1. 基本设置
# ============================================================
ROOT = Path("/root/autodl-tmp")
DEVICE = os.environ.get("DEVICE", "0")
SEED = int(os.environ.get("SEED", "44"))

GRID = int(os.environ.get("GRID", "12"))
PATCH_FRAC = float(os.environ.get("PATCH_FRAC", "0.18"))
BLUR_SIGMA = float(os.environ.get("BLUR_SIGMA", "13"))
ALPHA = float(os.environ.get("ALPHA", "0.55"))
CONF = float(os.environ.get("CONF", "0.001"))
IOU = float(os.environ.get("IOU", "0.70"))
USE_FP16 = os.environ.get("USE_FP16", "1") == "1"
DPI = int(os.environ.get("DPI", "600"))

SOURCE_DIR = Path(
    os.environ.get(
        "SOURCE_DIR",
        str(ROOT / f"runs/paper_real_occlusion_candidates_seed{SEED}")
    )
)

SUMMARY_JSON = SOURCE_DIR / "run_config_and_summary.json"

OUTDIR = Path(
    os.environ.get(
        "OUTDIR",
        str(ROOT / f"runs/paper_final_occlusion_reselected_seed{SEED}")
    )
)

# 重新选择
FINAL_PICK = {
    "broken": 4,
    "foreign": 1,
    "bird": 7,
}

ROW_ORDER = ["broken", "foreign", "bird"]
ROW_LABELS = {
    "broken": "Broken Strand",
    "foreign": "Foreign Object",
    "bird": "Bird Nest",
}
MODEL_ORDER = ["Proposed", "YOLOv8m", "YOLO11m", "RT-DETR-L"]
TOTAL_COL_TITLES = ["Original", "Proposed", "YOLOv8m", "YOLO11m", "RT-DETR-L"]


# ============================================================
# 2. 权重
# ============================================================
A4_SEG_WEIGHT = ROOT / (
    "runs/stage7c_3seed_leakage_free_v3/seed_44/"
    "seg_training/seg_seed44/weights/best.pt"
)

A4_DET_WEIGHT = ROOT / (
    "runs/stage9b2a_matched_seed_pre_hn_baseline_training_v2/seed_44/"
    "det_training/baseline_det_seed44/weights/best.pt"
)

YOLOV8M_WEIGHT = ROOT / (
    "runs/stage11d1e_fully_trained_unified_baselines/training/"
    "FullyTrained-YOLOv8m/seed_44/FullyTrained-YOLOv8m/weights/best.pt"
)

YOLO11M_WEIGHT = ROOT / (
    "runs/stage11d5c_yolo11m_180ep_clean_rerun/training/seed_44/"
    "FullyTrained-YOLO11m/weights/best.pt"
)

RTDETR_WEIGHT = ROOT / (
    "runs/stage11d5b_v2_stable_fully_trained_rtdetr_l/training/seed_44/"
    "Stable-FullyTrained-RTDETR-L/weights/best.pt"
)


# ============================================================
# 3. 工具函数
# ============================================================
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def check_file(p: Path, what: str):
    if not p.exists():
        raise FileNotFoundError(f"{what} not found:\n{p}")


def read_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_selected_paths() -> Dict[str, Path]:
    """
    直接从 V3/V3.2 已生成的 summary 中读取每个 set 的真实图片路径。
    """
    check_file(SUMMARY_JSON, "run_config_and_summary.json")

    with open(SUMMARY_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    sets = data.get("sets", {})
    selected = {}

    for cls_name, set_id in FINAL_PICK.items():
        key = f"set_{set_id:02d}"
        if key not in sets:
            raise KeyError(
                f"{key} not found in {SUMMARY_JSON}. "
                f"Available keys: {list(sets.keys())}"
            )
        if cls_name not in sets[key]:
            raise KeyError(f"{cls_name} not found in {key}")

        image_path = Path(sets[key][cls_name]["image_path"])
        check_file(image_path, f"{cls_name} source image")
        selected[cls_name] = image_path

    return selected


def square_windows(h: int, w: int, patch_frac: float, grid: int):
    side = max(12, int(round(min(h, w) * patch_frac)))

    if h <= side:
        ys = np.array([h // 2] * grid, dtype=int)
    else:
        ys = np.linspace(side // 2, h - side // 2, grid).astype(int)

    if w <= side:
        xs = np.array([w // 2] * grid, dtype=int)
    else:
        xs = np.linspace(side // 2, w - side // 2, grid).astype(int)

    wins = []
    for cy in ys:
        for cx in xs:
            y1 = max(0, int(cy - side // 2))
            x1 = max(0, int(cx - side // 2))
            y2 = min(h, y1 + side)
            x2 = min(w, x1 + side)
            wins.append((x1, y1, x2, y2))
    return wins


def blur_occlude(image_rgb: np.ndarray, win, sigma: float):
    x1, y1, x2, y2 = win
    out = image_rgb.copy()

    blur = cv2.GaussianBlur(
        image_rgb,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma
    )
    out[y1:y2, x1:x2] = blur[y1:y2, x1:x2]
    return out


def run_predict(model, image_rgb: np.ndarray, imgsz: int):
    return model.predict(
        source=image_rgb,
        device=DEVICE,
        imgsz=imgsz,
        conf=CONF,
        iou=IOU,
        half=USE_FP16,
        verbose=False,
        stream=False,
    )[0]


def max_class_score(result, class_id: int) -> float:
    boxes = getattr(result, "boxes", None)
    if boxes is None or boxes.conf is None or len(boxes.conf) == 0:
        return 0.0

    conf = boxes.conf.detach().float().cpu().numpy()
    cls = boxes.cls.detach().float().cpu().numpy().astype(int)

    mask = (cls == int(class_id))
    if not np.any(mask):
        return 0.0

    return float(conf[mask].max())


def normalize_heatmap(hm: np.ndarray) -> np.ndarray:
    hm = hm.astype(np.float32)
    if hm.size == 0:
        return hm

    p99 = float(np.percentile(hm, 99.0))
    if p99 <= 1e-12:
        return np.zeros_like(hm)

    hm = hm / (p99 + 1e-12)
    return np.clip(hm, 0.0, 1.0)


def overlay_heatmap(image_rgb: np.ndarray, hm: np.ndarray) -> np.ndarray:
    hm = normalize_heatmap(hm)
    hm_u8 = np.uint8(hm * 255)

    hm_color = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    hm_color = cv2.cvtColor(hm_color, cv2.COLOR_BGR2RGB)

    out = (
        (1.0 - ALPHA) * image_rgb.astype(np.float32)
        + ALPHA * hm_color.astype(np.float32)
    )
    return np.clip(out, 0, 255).astype(np.uint8)


# ============================================================
# 4. 模型封装
# ============================================================
class ProposedModel:
    """
    Broken -> segmentation expert
    Foreign/Bird -> detection expert
    """
    def __init__(self):
        print(f"Loading Proposed Seg: {A4_SEG_WEIGHT}")
        self.seg = YOLO(str(A4_SEG_WEIGHT))

        print(f"Loading Proposed Det: {A4_DET_WEIGHT}")
        self.det = YOLO(str(A4_DET_WEIGHT))

    def score(self, image_rgb: np.ndarray, cls_name: str) -> float:
        if cls_name == "broken":
            res = run_predict(self.seg, image_rgb, 640)
            return max_class_score(res, 0)

        if cls_name == "foreign":
            res = run_predict(self.det, image_rgb, 960)
            return max_class_score(res, 0)

        if cls_name == "bird":
            res = run_predict(self.det, image_rgb, 960)
            return max_class_score(res, 1)

        raise ValueError(cls_name)


class UnifiedModel:
    def __init__(self, weight: Path, kind: str):
        if kind == "rtdetr":
            self.model = RTDETR(str(weight))
        else:
            self.model = YOLO(str(weight))

    def score(self, image_rgb: np.ndarray, cls_name: str) -> float:
        cls_id = {
            "broken": 0,
            "foreign": 1,
            "bird": 2,
        }[cls_name]

        res = run_predict(self.model, image_rgb, 960)
        return max_class_score(res, cls_id)


# ============================================================
# 5. 遮挡敏感性
# ============================================================
def occlusion_map(
    score_fn,
    image_rgb: np.ndarray,
    cls_name: str,
) -> Tuple[np.ndarray, float]:

    h, w = image_rgb.shape[:2]
    base_score = score_fn(image_rgb, cls_name)

    windows = square_windows(
        h=h,
        w=w,
        patch_frac=PATCH_FRAC,
        grid=GRID,
    )

    accum = np.zeros((h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)

    total = len(windows)

    for idx, win in enumerate(windows, start=1):
        occ = blur_occlude(image_rgb, win, BLUR_SIGMA)
        occ_score = score_fn(occ, cls_name)

        delta = max(base_score - occ_score, 0.0)

        x1, y1, x2, y2 = win
        accum[y1:y2, x1:x2] += delta
        count[y1:y2, x1:x2] += 1.0

        if idx % 36 == 0 or idx == total:
            print(f"      occlusion {idx:3d}/{total}")

    hm = accum / np.maximum(count, 1.0)
    hm = cv2.GaussianBlur(
        hm,
        (0, 0),
        sigmaX=max(1.5, BLUR_SIGMA / 2),
        sigmaY=max(1.5, BLUR_SIGMA / 2),
    )

    return hm, base_score


# ============================================================
# 6. 保存 12 张独立图
# ============================================================
def save_individual_panel(
    overlay: np.ndarray,
    cls_name: str,
    model_name: str,
    row_idx: int,
    col_idx: int,
    set_id: int,
) -> Path:

    safe_model = (
        model_name
        .replace(" ", "_")
        .replace("/", "_")
        .replace("-", "_")
    )

    out = (
        OUTDIR
        / "individual_12"
        / f"r{row_idx}_c{col_idx}_{cls_name}_{safe_model}_set{set_id:02d}.png"
    )

    cv2.imwrite(
        str(out),
        cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
    )
    return out


# ============================================================
# 7. 主程序
# ============================================================
def main():
    print("=" * 110)
    print("FINAL OCCLUSION FIGURE - RESELECTED CASES | 3x5 WITH ORIGINALS")
    print("=" * 110)
    print(f"Broken Strand : Set {FINAL_PICK['broken']:02d}")
    print(f"Foreign Object: Set {FINAL_PICK['foreign']:02d}")
    print(f"Bird Nest     : Set {FINAL_PICK['bird']:02d}")
    print(f"Grid          : {GRID} x {GRID}")
    print(f"Output        : {OUTDIR}")

    ensure_dir(OUTDIR)
    ensure_dir(OUTDIR / "individual_12")
    ensure_dir(OUTDIR / "selected_originals")

    for p, name in [
        (A4_SEG_WEIGHT, "Proposed Seg weight"),
        (A4_DET_WEIGHT, "Proposed Det weight"),
        (YOLOV8M_WEIGHT, "YOLOv8m weight"),
        (YOLO11M_WEIGHT, "YOLO11m weight"),
        (RTDETR_WEIGHT, "RT-DETR-L weight"),
    ]:
        check_file(p, name)

    selected_paths = load_selected_paths()

    print("\nSelected real source images:")
    for cls_name in ROW_ORDER:
        print(
            f"  {ROW_LABELS[cls_name]:<15} "
            f"| Set {FINAL_PICK[cls_name]:02d} "
            f"| {selected_paths[cls_name]}"
        )

    # 导出3张原始图
    for cls_name in ROW_ORDER:
        img = read_rgb(selected_paths[cls_name])
        out = (
            OUTDIR
            / "selected_originals"
            / f"{cls_name}_set{FINAL_PICK[cls_name]:02d}_original.png"
        )
        cv2.imwrite(str(out), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    # 加载模型
    print("\nLoading models...")
    models = {
        "Proposed": ProposedModel(),
        "YOLOv8m": UnifiedModel(YOLOV8M_WEIGHT, "yolo"),
        "YOLO11m": UnifiedModel(YOLO11M_WEIGHT, "yolo"),
        "RT-DETR-L": UnifiedModel(RTDETR_WEIGHT, "rtdetr"),
    }

    all_overlays = {}
    rows_log = []

    total_jobs = len(ROW_ORDER) * len(MODEL_ORDER)
    job_id = 0

    for r_idx, cls_name in enumerate(ROW_ORDER, start=1):
        image_path = selected_paths[cls_name]
        image_rgb = read_rgb(image_path)
        all_overlays[cls_name] = {}

        for c_idx, model_name in enumerate(MODEL_ORDER, start=1):
            job_id += 1
            t0 = time.time()

            print("\n" + "-" * 110)
            print(
                f"[{job_id:02d}/{total_jobs:02d}] "
                f"{ROW_LABELS[cls_name]} | {model_name}"
            )
            print(f"source: {image_path}")

            hm, base_score = occlusion_map(
                models[model_name].score,
                image_rgb,
                cls_name,
            )

            overlay = overlay_heatmap(image_rgb, hm)
            all_overlays[cls_name][model_name] = overlay

            panel_path = save_individual_panel(
                overlay=overlay,
                cls_name=cls_name,
                model_name=model_name,
                row_idx=r_idx,
                col_idx=c_idx,
                set_id=FINAL_PICK[cls_name],
            )

            np.save(
                OUTDIR
                / "individual_12"
                / f"r{r_idx}_c{c_idx}_{cls_name}_{model_name.replace('-', '_')}_heatmap.npy",
                hm.astype(np.float32),
            )

            elapsed = time.time() - t0
            print(
                f"finished | base_score={base_score:.4f} "
                f"| {elapsed/60:.2f} min"
            )

            rows_log.append({
                "row": r_idx,
                "col": c_idx,
                "class_name": cls_name,
                "class_label": ROW_LABELS[cls_name],
                "selected_set": FINAL_PICK[cls_name],
                "model": model_name,
                "image_path": str(image_path),
                "individual_panel": str(panel_path),
                "base_score": base_score,
                "elapsed_seconds": elapsed,
            })

    # --------------------------------------------------------
    # 3 x 5 总图：Original + 4 methods
    # --------------------------------------------------------
    fig, axes = plt.subplots(
        3,
        5,
        figsize=(16.5, 9.4),
        dpi=220,
    )

    # Larger fonts for paper readability
    TITLE_FS = 18
    ROW_FS = 17

    for r_idx, cls_name in enumerate(ROW_ORDER):
        # Column 1: original image
        ax = axes[r_idx, 0]
        original_rgb = read_rgb(selected_paths[cls_name])
        ax.imshow(original_rgb)
        ax.set_xticks([])
        ax.set_yticks([])

        if r_idx == 0:
            ax.set_title(
                "Original",
                fontsize=TITLE_FS,
                fontweight="bold",
                pad=10,
            )

        ax.set_ylabel(
            ROW_LABELS[cls_name],
            fontsize=ROW_FS,
            fontweight="bold",
            labelpad=16,
        )

        for spine in ax.spines.values():
            spine.set_linewidth(0.9)

        # Columns 2-5: four methods
        for c_idx, model_name in enumerate(MODEL_ORDER, start=1):
            ax = axes[r_idx, c_idx]
            ax.imshow(all_overlays[cls_name][model_name])
            ax.set_xticks([])
            ax.set_yticks([])

            if r_idx == 0:
                ax.set_title(
                    model_name,
                    fontsize=TITLE_FS,
                    fontweight="bold",
                    pad=10,
                )

            for spine in ax.spines.values():
                spine.set_linewidth(0.9)

    plt.subplots_adjust(
        left=0.072,
        right=0.995,
        bottom=0.035,
        top=0.945,
        wspace=0.025,
        hspace=0.055,
    )

    total_png = OUTDIR / "paper_final_occlusion_3x5_reselected.png"
    total_pdf = OUTDIR / "paper_final_occlusion_3x5_reselected.pdf"

    fig.savefig(
        total_png,
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.04,
    )
    fig.savefig(
        total_pdf,
        bbox_inches="tight",
        pad_inches=0.04,
    )
    plt.close(fig)

    # 记录
    pd.DataFrame(rows_log).to_csv(
        OUTDIR / "generation_log.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame([
        {
            "class_name": cls_name,
            "display_name": ROW_LABELS[cls_name],
            "selected_set": FINAL_PICK[cls_name],
            "image_path": str(selected_paths[cls_name]),
        }
        for cls_name in ROW_ORDER
    ]).to_csv(
        OUTDIR / "selected_cases.csv",
        index=False,
        encoding="utf-8-sig",
    )

    with open(
        OUTDIR / "figure_config.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            {
                "final_pick": FINAL_PICK,
                "grid": GRID,
                "patch_frac": PATCH_FRAC,
                "blur_sigma": BLUR_SIGMA,
                "alpha": ALPHA,
                "seed": SEED,
                "model_order": MODEL_ORDER,
                "total_figure_columns": TOTAL_COL_TITLES,
                "total_figure_layout": "3x5",
                "title_fontsize": 18,
                "row_label_fontsize": 17,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + "=" * 110)
    print("DONE")
    print("=" * 110)
    print(f"3x5 PNG : {total_png}")
    print(f"3x5 PDF : {total_pdf}")
    print(f"12 independent panels:")
    print(f"  {OUTDIR / 'individual_12'}")
    print(f"3 originals:")
    print(f"  {OUTDIR / 'selected_originals'}")
    print(f"CSV:")
    print(f"  {OUTDIR / 'selected_cases.csv'}")
    print(f"  {OUTDIR / 'generation_log.csv'}")


if __name__ == "__main__":
    main()
