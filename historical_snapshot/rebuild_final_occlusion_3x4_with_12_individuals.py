#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
根据固定候选集，重新生成论文用遮挡敏感性图：
1) 一张总图：3×4（3类样本 × 4个模型/分支）
2) 12张独立子图：每个“类别-模型”一张
3) 同时单独导出3张原图与1×3原图拼接图

本版默认按你的要求把“异物”换成 set03。
如需改 broken / bird，只改 FINAL_SET_PICK 即可。

运行示例：
OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
DEVICE=0 SEED=44 N_GRID=12 PATCH_FRAC=0.18 BLUR_SIGMA=13 ALPHA=0.55 \
python -u /root/autodl-tmp/rebuild_final_occlusion_3x4_with_12_individuals.py \
2>&1 | tee /root/autodl-tmp/rebuild_final_occlusion_3x4_with_12_individuals.log
"""

from __future__ import annotations

import os
import math
import time
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from ultralytics import YOLO, RTDETR

# =========================
# 可改配置
# =========================
ROOT = Path("/root/autodl-tmp")
DEVICE = os.environ.get("DEVICE", "0")
SEED = int(os.environ.get("SEED", "44"))
N_GRID = int(os.environ.get("N_GRID", "12"))
PATCH_FRAC = float(os.environ.get("PATCH_FRAC", "0.18"))
BLUR_SIGMA = int(os.environ.get("BLUR_SIGMA", "13"))
ALPHA = float(os.environ.get("ALPHA", "0.55"))
PRED_CONF = float(os.environ.get("PRED_CONF", "0.001"))
PRED_IOU = float(os.environ.get("PRED_IOU", "0.70"))
OUTDIR = Path(os.environ.get(
    "OUTDIR",
    str(ROOT / "runs/paper_final_occlusion_3x4_seed44_v2_foreign_set03")
))

# 这里是最终选哪一组原图。
# foreign 已按你的要求改成 set03。
# broken / bird 默认沿用常用较清晰的一版；若你想换，只改这里。
FINAL_SET_PICK = {
    "broken": 5,
    "foreign": 3,
    "bird": 7,
}

# =========================
# 8组候选图（来自你之前日志里的真实路径）
# =========================
CANDIDATE_SETS: Dict[int, Dict[str, str]] = {
    1: {
        "broken": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/broken335_jpg.rf.c37f0755753d190fa86b0c59e7f75cca.jpg",
        "foreign": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/object398_jpg.rf.956b5c14db8670c5fdda92ea2f4dd905.jpg",
        "bird": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/1519799551535-ganta.jpg",
    },
    2: {
        "broken": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/broken498_jpg.rf.ab46d7714810eddf2f766d69460f7eb4.jpg",
        "foreign": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/object309_jpg.rf.5cfdae0aa8200897e04cf0711216c928.jpg",
        "bird": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/1519873464046-ganta.jpg",
    },
    3: {
        "broken": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/broken263_jpg.rf.a4ccbe89856d3d89e4d9dd735c44fb49.jpg",
        "foreign": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/object668_jpg.rf.41efde2faaddca3d34d10ac7046d9fcf.jpg",
        "bird": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/1519800086083-ganta.jpg",
    },
    4: {
        "broken": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/broken462_jpg.rf.e6e55528d2747a51faf428b5eef25488.jpg",
        "foreign": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/object39_jpg.rf.38a486843afcef2114bae2af12018481.jpg",
        "bird": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/1519891815451-ganta.jpg",
    },
    5: {
        "broken": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/broken195_jpg.rf.90577d7155812fd916f31bc3f22b4195.jpg",
        "foreign": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/object538_jpg.rf.f3d5f52a4c3b7c71a3be0dbef9b7cb2d.jpg",
        "bird": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/1519785134350-ganta.jpg",
    },
    6: {
        "broken": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/broken19_jpg.rf.756cbbe2e3757b3228ae414ea9deac45.jpg",
        "foreign": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/object650_jpg.rf.839c3417df28b8becb176dc0c7cdf55b.jpg",
        "bird": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/1519787317733-ganta.jpg",
    },
    7: {
        "broken": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/broken555_jpg.rf.6eb156952c0038b11f792bb23c1998b3.jpg",
        "foreign": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/object116_jpg.rf.75e9d21df4318286bcd4f38fb0f2b643.jpg",
        "bird": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/1519890585559-ganta.jpg",
    },
    8: {
        "broken": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/broken342_jpg.rf.b44f69c14beca41c1fffe7c53b4ad614.jpg",
        "foreign": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/object754_jpg.rf.78431565e56c5382f6800b687a1da029.jpg",
        "bird": "/root/autodl-tmp/final_yolo_dataset_3class_rebalanced/images/test/1519787471793-ganta.jpg",
    },
}

# =========================
# 模型定义
# =========================
# 注意：第1列是“本文方法对应分支”
# broken 用分割分支；foreign/bird 用检测分支。
MODELS = [
    {
        "name": "Proposed-Branch",
        "kind": "proposed",
        "imgsz": {"broken": 640, "foreign": 960, "bird": 960},
    },
    {
        "name": "Fully-YOLOv8m",
        "kind": "yolo",
        "weight": "/root/autodl-tmp/runs/stage11d1e_fully_trained_unified_baselines/training/FullyTrained-YOLOv8m/seed_44/FullyTrained-YOLOv8m/weights/best.pt",
        "imgsz": 960,
        "class_ids": {"broken": 0, "foreign": 1, "bird": 2},
    },
    {
        "name": "YOLO11m-180",
        "kind": "yolo",
        "weight": "/root/autodl-tmp/runs/stage11d5c_yolo11m_180ep_clean_rerun/training/seed_44/FullyTrained-YOLO11m/weights/best.pt",
        "imgsz": 960,
        "class_ids": {"broken": 0, "foreign": 1, "bird": 2},
    },
    {
        "name": "RT-DETR-L",
        "kind": "rtdetr",
        "weight": "/root/autodl-tmp/runs/stage11d5b_v2_stable_fully_trained_rtdetr_l/training/seed_44/Stable-FullyTrained-RTDETR-L/weights/best.pt",
        "imgsz": 960,
        "class_ids": {"broken": 0, "foreign": 1, "bird": 2},
    },
]

PROPOSED_SEG = {
    "name": "Proposed-Seg",
    "kind": "yolo",
    "weight": "/root/autodl-tmp/runs/stage7c_3seed_leakage_free_v3/seed_44/seg_training/seg_seed44/weights/best.pt",
    "imgsz": 640,
    "class_ids": {"broken": 0},
}

PROPOSED_DET = {
    "name": "Proposed-Det",
    "kind": "yolo",
    "weight": "/root/autodl-tmp/runs/stage9b2a_matched_seed_pre_hn_baseline_training_v2/seed_44/det_training/baseline_det_seed44/weights/best.pt",
    "imgsz": 960,
    "class_ids": {"foreign": 0, "bird": 1},
}

ROW_TITLES = {
    "broken": "Broken Strand",
    "foreign": "Foreign Object",
    "bird": "Bird Nest",
}

# =========================
# 工具函数
# =========================
def ensure_exists(path_str: str) -> Path:
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def mkdirs() -> None:
    (OUTDIR / "individual_panels").mkdir(parents=True, exist_ok=True)
    (OUTDIR / "selected_originals").mkdir(parents=True, exist_ok=True)


def load_model(spec: Dict):
    weight = spec["weight"]
    if spec["kind"] == "rtdetr":
        return RTDETR(weight)
    return YOLO(weight)


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def gaussian_blur_patch(patch: np.ndarray, sigma: int) -> np.ndarray:
    k = max(3, sigma * 2 + 1)
    if k % 2 == 0:
        k += 1
    return cv2.GaussianBlur(patch, (k, k), sigmaX=sigma, sigmaY=sigma)


def occlude_region(img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    out = img.copy()
    patch = out[y1:y2, x1:x2].copy()
    patch = gaussian_blur_patch(patch, BLUR_SIGMA)
    gray = np.full_like(patch, 127)
    patch = ((0.6 * patch) + (0.4 * gray)).astype(np.uint8)
    out[y1:y2, x1:x2] = patch
    return out


def infer_target_score(model, img_rgb: np.ndarray, imgsz: int, target_class: int) -> float:
    results = model.predict(
        source=img_rgb,
        imgsz=imgsz,
        conf=PRED_CONF,
        iou=PRED_IOU,
        device=DEVICE,
        verbose=False,
        stream=False,
    )
    if not results:
        return 0.0
    r = results[0]
    if getattr(r, "boxes", None) is None or r.boxes is None or len(r.boxes) == 0:
        return 0.0
    cls = r.boxes.cls.detach().cpu().numpy().astype(int)
    conf = r.boxes.conf.detach().cpu().numpy().astype(float)
    mask = (cls == int(target_class))
    if mask.sum() == 0:
        return 0.0
    return float(conf[mask].max())


def build_score_map(model, img_rgb: np.ndarray, imgsz: int, target_class: int) -> Tuple[np.ndarray, float]:
    h, w = img_rgb.shape[:2]
    ph = max(12, int(round(h * PATCH_FRAC)))
    pw = max(12, int(round(w * PATCH_FRAC)))
    base_score = infer_target_score(model, img_rgb, imgsz, target_class)

    heat = np.zeros((N_GRID, N_GRID), dtype=np.float32)
    xs = np.linspace(0, max(0, w - pw), N_GRID).astype(int)
    ys = np.linspace(0, max(0, h - ph), N_GRID).astype(int)

    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            occ = occlude_region(img_rgb, x, y, x + pw, y + ph)
            s = infer_target_score(model, occ, imgsz, target_class)
            drop = max(0.0, base_score - s)
            heat[iy, ix] = drop

    heat = cv2.resize(heat, (w, h), interpolation=cv2.INTER_CUBIC)
    heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=max(1.2, w / 80), sigmaY=max(1.2, h / 80))
    return heat, base_score


def normalize_heatmap(heat: np.ndarray) -> np.ndarray:
    heat = heat.astype(np.float32)
    vmax = float(np.max(heat))
    vmin = float(np.min(heat))
    if vmax <= vmin + 1e-12:
        return np.zeros_like(heat, dtype=np.float32)
    heat = (heat - vmin) / (vmax - vmin + 1e-12)
    heat = np.clip(heat, 0, 1)
    heat = np.power(heat, 0.75)
    return heat


def overlay_heatmap(img_rgb: np.ndarray, heat: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    heat_n = normalize_heatmap(heat)
    heat_u8 = np.uint8(255 * heat_n)
    colored = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    out = (img_rgb.astype(np.float32) * (1 - alpha) + colored.astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)
    return out


def save_originals_strip(items: List[Tuple[str, Path]]):
    imgs = []
    for cname, path in items:
        rgb = read_rgb(path)
        imgs.append((cname, rgb))
        Image.fromarray(rgb).save(OUTDIR / "selected_originals" / f"{cname}_original.jpg", quality=95)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), dpi=200)
    for ax, (cname, rgb) in zip(axes, imgs):
        ax.imshow(rgb)
        ax.set_title(ROW_TITLES[cname], fontsize=12)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUTDIR / "selected_originals_1x3.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def select_source_images() -> Dict[str, Path]:
    picked = {}
    for cname, sid in FINAL_SET_PICK.items():
        if sid not in CANDIDATE_SETS:
            raise KeyError(f"Unknown set id for {cname}: {sid}")
        path = ensure_exists(CANDIDATE_SETS[sid][cname])
        picked[cname] = path
    return picked


def get_proposed_model_for_class(cname: str):
    if cname == "broken":
        return PROPOSED_SEG, load_model(PROPOSED_SEG), PROPOSED_SEG["imgsz"], PROPOSED_SEG["class_ids"]["broken"]
    else:
        return PROPOSED_DET, load_model(PROPOSED_DET), PROPOSED_DET["imgsz"], PROPOSED_DET["class_ids"][cname]


def main():
    print("=" * 110)
    print("REBUILD FINAL PAPER OCCLUSION FIGURE + 12 INDIVIDUAL PANELS")
    print("=" * 110)
    print(f"device      : cuda:{DEVICE}")
    print(f"seed        : {SEED}")
    print(f"output      : {OUTDIR}")
    print(f"set choice  : {FINAL_SET_PICK}")
    print(f"grid        : {N_GRID} x {N_GRID}")
    print(f"patch_frac  : {PATCH_FRAC}")

    mkdirs()
    selected = select_source_images()

    selection_rows = []
    for cname, path in selected.items():
        selection_rows.append({
            "class_name": cname,
            "display_name": ROW_TITLES[cname],
            "selected_set": FINAL_SET_PICK[cname],
            "image_path": str(path),
        })
    pd.DataFrame(selection_rows).to_csv(OUTDIR / "selected_cases.csv", index=False, encoding="utf-8-sig")
    save_originals_strip(list(selected.items()))

    # 预加载统一模型
    loaded_models = {}
    print("\nLoading shared models...")
    for spec in MODELS[1:]:
        print(f"  {spec['name']}: {spec['weight']}")
        loaded_models[spec["name"]] = load_model(spec)

    # प्रस्तावित分支分开按需加载（避免混淆）
    panel_records = []
    panel_paths = [[None for _ in range(4)] for _ in range(3)]
    row_order = ["broken", "foreign", "bird"]

    col_titles = ["Proposed Branch", "Fully-YOLOv8m", "YOLO11m-180", "RT-DETR-L"]

    for r, cname in enumerate(row_order):
        img_path = selected[cname]
        img_rgb = read_rgb(img_path)

        print("\n" + "=" * 110)
        print(f"Class: {ROW_TITLES[cname]} | image: {img_path}")
        print("=" * 110)

        # 第1列：本文方法分支
        p_spec, p_model, p_imgsz, p_cls_id = get_proposed_model_for_class(cname)
        start = time.time()
        heat, base_score = build_score_map(p_model, img_rgb, p_imgsz, p_cls_id)
        overlay = overlay_heatmap(img_rgb, heat)
        out_name = f"r{r+1}_c1_{cname}_ProposedBranch_set{FINAL_SET_PICK[cname]:02d}.png"
        out_path = OUTDIR / "individual_panels" / out_name
        Image.fromarray(overlay).save(out_path)
        elapsed = (time.time() - start) / 60.0
        panel_paths[r][0] = out_path
        panel_records.append({
            "row": r + 1,
            "col": 1,
            "class_name": cname,
            "display_name": ROW_TITLES[cname],
            "model_name": "Proposed-Branch",
            "actual_branch": p_spec["name"],
            "selected_set": FINAL_SET_PICK[cname],
            "image_path": str(img_path),
            "panel_path": str(out_path),
            "base_score": round(base_score, 6),
            "minutes": round(elapsed, 3),
        })
        print(f"[1/4] {ROW_TITLES[cname]} | Proposed-Branch | base_score={base_score:.4f} | time={elapsed:.2f} min")

        # 第2-4列：统一模型
        for c, spec in enumerate(MODELS[1:], start=2):
            model = loaded_models[spec["name"]]
            imgsz = spec["imgsz"]
            target_class = spec["class_ids"][cname]
            start = time.time()
            heat, base_score = build_score_map(model, img_rgb, imgsz, target_class)
            overlay = overlay_heatmap(img_rgb, heat)
            out_name = f"r{r+1}_c{c}_{cname}_{spec['name'].replace('/', '_').replace(' ', '_')}_set{FINAL_SET_PICK[cname]:02d}.png"
            out_path = OUTDIR / "individual_panels" / out_name
            Image.fromarray(overlay).save(out_path)
            elapsed = (time.time() - start) / 60.0
            panel_paths[r][c - 1] = out_path
            panel_records.append({
                "row": r + 1,
                "col": c,
                "class_name": cname,
                "display_name": ROW_TITLES[cname],
                "model_name": spec["name"],
                "actual_branch": spec["name"],
                "selected_set": FINAL_SET_PICK[cname],
                "image_path": str(img_path),
                "panel_path": str(out_path),
                "base_score": round(base_score, 6),
                "minutes": round(elapsed, 3),
            })
            print(f"[{c}/4] {ROW_TITLES[cname]} | {spec['name']} | base_score={base_score:.4f} | time={elapsed:.2f} min")

    pd.DataFrame(panel_records).to_csv(OUTDIR / "generation_log.csv", index=False, encoding="utf-8-sig")

    # 生成总图 3×4
    fig, axes = plt.subplots(3, 4, figsize=(14.5, 10.5), dpi=220)
    for j, title in enumerate(col_titles):
        axes[0, j].set_title(title, fontsize=13, pad=10)

    for i, cname in enumerate(row_order):
        for j in range(4):
            ax = axes[i, j]
            rgb = np.array(Image.open(panel_paths[i][j]).convert("RGB"))
            ax.imshow(rgb)
            ax.axis("off")
            if j == 0:
                ax.set_ylabel(ROW_TITLES[cname], fontsize=13, rotation=90, labelpad=12)

    plt.tight_layout()
    fig_path_png = OUTDIR / "paper_final_occlusion_3x4.png"
    fig_path_pdf = OUTDIR / "paper_final_occlusion_3x4.pdf"
    plt.savefig(fig_path_png, dpi=260, bbox_inches="tight")
    plt.savefig(fig_path_pdf, dpi=260, bbox_inches="tight")
    plt.close(fig)

    meta = {
        "seed": SEED,
        "device": DEVICE,
        "n_grid": N_GRID,
        "patch_frac": PATCH_FRAC,
        "blur_sigma": BLUR_SIGMA,
        "alpha": ALPHA,
        "pred_conf": PRED_CONF,
        "pred_iou": PRED_IOU,
        "final_set_pick": FINAL_SET_PICK,
        "output_dir": str(OUTDIR),
    }
    with open(OUTDIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 110)
    print("DONE")
    print("=" * 110)
    print(f"PNG total figure : {fig_path_png}")
    print(f"PDF total figure : {fig_path_pdf}")
    print(f"12 panels folder : {OUTDIR / 'individual_panels'}")
    print(f"3 originals dir  : {OUTDIR / 'selected_originals'}")
    print(f"Originals strip   : {OUTDIR / 'selected_originals_1x3.png'}")
    print(f"CSV selected      : {OUTDIR / 'selected_cases.csv'}")
    print(f"CSV generation log: {OUTDIR / 'generation_log.csv'}")
    print("\n说明：本版已将 foreign 改为 set03；12张独立图保存在 individual_panels/ 中。")


if __name__ == "__main__":
    main()
