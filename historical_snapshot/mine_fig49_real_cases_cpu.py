#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
mine_fig49_real_cases.py

用途：
先从 fixed201 真实测试集里“找案例”，不直接强行生成最终图4-9。
脚本会用正式 A4(seed44) 推理并自动筛选以下 8 类候选：

1. 正确断股
2. 正确异物
3. 正确鸟巢
4. 正常样本（正确拒识）
5. 小断股漏检
6. 正常结构误报
7. 候选冲突
8. 复杂背景案例

输出：
- all_case_scores.csv                  全部201张图的系统级结果
- shortlist.csv                        各类别候选清单
- candidates/<category>/*.png          候选可视化
- contact_sheets/<category>.png        每一类候选联系表
- ALL_CATEGORIES_CONTACT_SHEET.png     总联系表

正式判决规则：
- Broken threshold = 0.30
- Foreign threshold = 0.25
- Bird threshold = 0.25
- 无类别过阈值 -> reject / no accepted anomaly
- 多类别过阈值 -> 在过阈值类别中用 raw confidence 最大者作为最终类别
"""

from __future__ import annotations

import os
import math
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO


# ============================================================
# 1. Config
# ============================================================
ROOT = Path("/root/autodl-tmp")
DEVICE = "cpu"
HALF = False
CPU_THREADS = int(os.environ.get("CPU_THREADS", "16"))
SEED = int(os.environ.get("SEED", "44"))
TOPK = int(os.environ.get("TOPK", "6"))
RESUME = os.environ.get("RESUME", "1") == "1"

torch.set_num_threads(max(1, CPU_THREADS))
try:
    torch.set_num_interop_threads(max(1, min(4, CPU_THREADS // 4)))
except RuntimeError:
    pass

OUTDIR = Path(
    os.environ.get(
        "OUTDIR",
        str(ROOT / f"runs/paper_fig49_case_mining_seed{SEED}")
    )
)

PARTIAL_CSV = OUTDIR / "all_case_scores_partial_cpu.csv"

# Formal A4 weights
SEG_WEIGHT = ROOT / (
    "runs/stage7c_3seed_leakage_free_v3/seed_44/"
    "seg_training/seg_seed44/weights/best.pt"
)

DET_WEIGHT = ROOT / (
    "runs/stage9b2a_matched_seed_pre_hn_baseline_training_v2/seed_44/"
    "det_training/baseline_det_seed44/weights/best.pt"
)

# Formal thresholds
THR = {
    "broken": 0.30,
    "foreign": 0.25,
    "bird": 0.25,
}

# Candidate mining manifest locations
MANIFEST_CANDIDATES = [
    ROOT / "runs/stage9b2b_matched_seed_system_ablation_evaluation_v2/fixed_system_test_manifest.csv",
    ROOT / "runs/stage11d6_v3_final_reinference_paired_comparison/fixed201_manifest_cache.csv",
    ROOT / "runs/stage11d2_v5_controlled_seg_vs_det_150ep/fixed_system_test_manifest.csv",
]

ROW_LABEL = {
    "broken": "Broken Strand",
    "foreign": "Foreign Object",
    "bird": "Bird Nest",
    "normal": "Normal",
}

CATEGORY_NAMES = {
    "correct_broken": "01_Correct_Broken",
    "correct_foreign": "02_Correct_Foreign",
    "correct_bird": "03_Correct_Bird",
    "correct_normal": "04_Correct_Normal",
    "small_broken_miss": "05_Small_Broken_Miss",
    "normal_false_positive": "06_Normal_False_Positive",
    "candidate_conflict": "07_Candidate_Conflict",
    "complex_background": "08_Complex_Background",
}


# ============================================================
# 2. Small utilities
# ============================================================
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def get_font(size: int):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def normalize_gt(x) -> Optional[str]:
    if pd.isna(x):
        return None
    s = str(x).strip().lower()
    numeric = {
        "0": "broken", "0.0": "broken",
        "1": "foreign", "1.0": "foreign",
        "2": "bird", "2.0": "bird",
        "3": "normal", "3.0": "normal",
    }
    alias = {
        "broken": "broken",
        "broken_strand": "broken",
        "broken strand": "broken",
        "foreign": "foreign",
        "foreign_object": "foreign",
        "foreign object": "foreign",
        "bird": "bird",
        "bird_nest": "bird",
        "bird nest": "bird",
        "normal": "normal",
    }
    return numeric.get(s, alias.get(s, s))


# ============================================================
# 3. Manifest
# ============================================================
def load_fixed201_manifest() -> pd.DataFrame:
    for p in MANIFEST_CANDIDATES:
        if not p.exists():
            continue

        print(f"[manifest] using: {p}")
        df = pd.read_csv(p)
        df.columns = [str(c).strip() for c in df.columns]

        gt_col = None
        for c in ["gt_name", "gt", "type", "label"]:
            if c in df.columns:
                gt_col = c
                break

        path_col = None
        for c in ["image_path", "image", "img_path", "path"]:
            if c in df.columns:
                path_col = c
                break

        if gt_col is None or path_col is None:
            raise RuntimeError(
                f"Cannot resolve GT/path columns from: {list(df.columns)}"
            )

        out = pd.DataFrame({
            "image_path": df[path_col].astype(str).str.strip(),
            "gt_name": df[gt_col].map(normalize_gt),
        })

        # Resolve stale/relative paths if needed
        common_roots = [
            ROOT / "final_yolo_dataset_3class_rebalanced/images/test",
            ROOT / "final_yolo_dataset_3class_rebalanced/images/val",
            ROOT / "final_yolo_dataset_3class_rebalanced/images/train",
        ]

        resolved = []
        for x in out["image_path"]:
            xp = Path(x)
            if xp.exists():
                resolved.append(str(xp.resolve()))
                continue

            found = None
            for rr in common_roots:
                pp = rr / xp.name
                if pp.exists():
                    found = pp.resolve()
                    break
            resolved.append(str(found) if found else str(xp))

        out["image_path"] = resolved
        out = out[out["gt_name"].isin(["broken", "foreign", "bird", "normal"])].copy()
        out = out[out["image_path"].map(lambda x: Path(x).is_file())].reset_index(drop=True)

        print("[manifest] counts:", out["gt_name"].value_counts().to_dict())
        return out

    raise FileNotFoundError("No fixed201 manifest found.")


# ============================================================
# 4. GT annotation size / bbox helpers
# ============================================================
def guess_label_path(image_path: Path) -> Optional[Path]:
    s = str(image_path)
    candidates = []

    if "/images/" in s:
        candidates.append(Path(s.replace("/images/", "/labels/")).with_suffix(".txt"))

    # common sibling labels folder
    parts = image_path.parts
    try:
        idx = parts.index("images")
        pp = Path(*parts[:idx], "labels", *parts[idx + 1:]).with_suffix(".txt")
        candidates.append(pp)
    except Exception:
        pass

    for p in candidates:
        if p.exists():
            return p
    return None


def polygon_area_norm(coords: List[float]) -> float:
    pts = np.array(coords, dtype=np.float32).reshape(-1, 2)
    x = pts[:, 0]
    y = pts[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
    return max(0.0, min(1.0, area))


def parse_yolo_gt(image_path: Path, gt_name: str):
    """
    Returns:
      gt_area_ratio: smallest matching object area ratio, if available
      gt_boxes_norm: list of [x1,y1,x2,y2] normalized
    Unified detection mapping: broken0, foreign1, bird2.
    """
    class_map = {"broken": 0, "foreign": 1, "bird": 2}
    if gt_name not in class_map:
        return np.nan, []

    label_path = guess_label_path(image_path)
    if label_path is None:
        return np.nan, []

    target = class_map[gt_name]
    areas = []
    boxes = []

    try:
        lines = label_path.read_text(encoding="utf-8").strip().splitlines()
    except Exception:
        return np.nan, []

    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue

        try:
            cls_id = int(float(parts[0]))
            vals = [float(v) for v in parts[1:]]
        except Exception:
            continue

        if cls_id != target:
            continue

        # Detection bbox format
        if len(vals) == 4:
            xc, yc, bw, bh = vals
            x1 = max(0.0, xc - bw / 2)
            y1 = max(0.0, yc - bh / 2)
            x2 = min(1.0, xc + bw / 2)
            y2 = min(1.0, yc + bh / 2)
            boxes.append([x1, y1, x2, y2])
            areas.append(max(0.0, bw * bh))

        # Polygon segmentation format
        elif len(vals) >= 6 and len(vals) % 2 == 0:
            pts = np.array(vals, dtype=np.float32).reshape(-1, 2)
            x1, y1 = np.min(pts, axis=0)
            x2, y2 = np.max(pts, axis=0)
            boxes.append([
                float(max(0.0, x1)),
                float(max(0.0, y1)),
                float(min(1.0, x2)),
                float(min(1.0, y2)),
            ])
            areas.append(polygon_area_norm(vals))

    if not areas:
        return np.nan, []

    return float(min(areas)), boxes


# ============================================================
# 5. Image complexity heuristic
# ============================================================
def image_complexity(image_rgb: np.ndarray) -> Tuple[float, float, float]:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    p = hist / max(hist.sum(), 1.0)
    p = p[p > 0]
    entropy = float(-(p * np.log2(p)).sum() / 8.0)  # roughly 0..1

    edges = cv2.Canny(gray, 80, 160)
    edge_density = float((edges > 0).mean())

    # Simple normalized ranking score
    complexity = float(entropy + 1.8 * edge_density)
    return complexity, entropy, edge_density


# ============================================================
# 6. Prediction / decision
# ============================================================
def result_max_conf(result, cls_id: int) -> float:
    boxes = getattr(result, "boxes", None)
    if boxes is None or boxes.conf is None or len(boxes.conf) == 0:
        return 0.0

    cls = boxes.cls.detach().float().cpu().numpy().astype(int)
    conf = boxes.conf.detach().float().cpu().numpy()

    mask = cls == int(cls_id)
    if not np.any(mask):
        return 0.0
    return float(conf[mask].max())


def formal_decision(b: float, f: float, n: float):
    scores = {"broken": b, "foreign": f, "bird": n}
    passed = {
        k: scores[k] >= THR[k]
        for k in ["broken", "foreign", "bird"]
    }
    candidates = [k for k, v in passed.items() if v]

    if not candidates:
        return "reject", 0, passed

    pred = max(candidates, key=lambda k: scores[k])
    return pred, len(candidates), passed


# ============================================================
# 7. Candidate overlay
# ============================================================
def draw_prediction_overlay(
    image_rgb: np.ndarray,
    seg_pred: Dict[str, np.ndarray],
    det_pred: Dict[str, np.ndarray],
    gt_name: str,
    pred_name: str,
    gt_boxes_norm: List[List[float]],
):
    """CPU version using lightweight numpy predictions."""
    out = image_rgb.copy()
    h, w = out.shape[:2]

    for bx in gt_boxes_norm:
        x1, y1, x2, y2 = bx
        p1 = (int(x1 * w), int(y1 * h))
        p2 = (int(x2 * w), int(y2 * h))
        cv2.rectangle(out, p1, p2, (255, 255, 255), 2)
        cv2.putText(
            out, "GT", (p1[0], max(16, p1[1] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA
        )

    xyxy = seg_pred.get("xyxy", np.empty((0, 4), dtype=np.float32))
    conf = seg_pred.get("conf", np.empty((0,), dtype=np.float32))
    cls = seg_pred.get("cls", np.empty((0,), dtype=np.int32))
    for box, cf, cc in zip(xyxy, conf, cls):
        if int(cc) != 0 or float(cf) < THR["broken"]:
            continue
        x1, y1, x2, y2 = map(int, box.tolist())
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 220, 0), 2)
        cv2.putText(
            out, f"Broken {float(cf):.2f}",
            (x1, max(18, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 0), 2, cv2.LINE_AA
        )

    xyxy = det_pred.get("xyxy", np.empty((0, 4), dtype=np.float32))
    conf = det_pred.get("conf", np.empty((0,), dtype=np.float32))
    cls = det_pred.get("cls", np.empty((0,), dtype=np.int32))
    for box, cf, cc in zip(xyxy, conf, cls):
        cc = int(cc)
        cf = float(cf)
        if cc == 0:
            name = "Foreign"
            thr = THR["foreign"]
            color = (0, 255, 0)
        elif cc == 1:
            name = "Bird"
            thr = THR["bird"]
            color = (255, 0, 255)
        else:
            continue
        if cf < thr:
            continue
        x1, y1, x2, y2 = map(int, box.tolist())
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            out, f"{name} {cf:.2f}",
            (x1, max(18, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA
        )

    return out


def pack_predictions(result) -> Dict[str, np.ndarray]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return {
            "xyxy": np.empty((0, 4), dtype=np.float32),
            "conf": np.empty((0,), dtype=np.float32),
            "cls": np.empty((0,), dtype=np.int32),
        }
    return {
        "xyxy": boxes.xyxy.detach().float().cpu().numpy().astype(np.float32),
        "conf": boxes.conf.detach().float().cpu().numpy().astype(np.float32),
        "cls": boxes.cls.detach().float().cpu().numpy().astype(np.int32),
    }


def add_info_banner(
    image_rgb: np.ndarray,
    gt: str,
    pred: str,
    b: float,
    f: float,
    n: float,
    conflict_count: int,
    area_ratio,
    complexity: float,
) -> np.ndarray:

    h, w = image_rgb.shape[:2]
    banner_h = max(76, int(0.17 * h))
    canvas = np.full((h + banner_h, w, 3), 245, dtype=np.uint8)
    canvas[banner_h:, :] = image_rgb

    line1 = f"GT={gt} | Pred={pred} | candidates={conflict_count}"
    line2 = f"B={b:.3f}  F={f:.3f}  Bird={n:.3f}"
    if np.isfinite(area_ratio):
        line3 = f"GT area={area_ratio*100:.3f}% | complexity={complexity:.3f}"
    else:
        line3 = f"GT area=N/A | complexity={complexity:.3f}"

    fs = max(0.42, min(0.72, w / 950.0))
    thick = 1 if w < 800 else 2

    cv2.putText(canvas, line1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), thick, cv2.LINE_AA)
    cv2.putText(canvas, line2, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), thick, cv2.LINE_AA)
    cv2.putText(canvas, line3, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), thick, cv2.LINE_AA)

    return canvas


# ============================================================
# 8. Ranking candidate categories
# ============================================================
def build_shortlists(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    out = {}

    # Correct anomaly cases: high target confidence, no need to be conflict-free,
    # but prefer simple single-candidate examples.
    for gt, key in [
        ("broken", "correct_broken"),
        ("foreign", "correct_foreign"),
        ("bird", "correct_bird"),
    ]:
        score_col = {
            "broken": "score_broken",
            "foreign": "score_foreign",
            "bird": "score_bird",
        }[gt]

        sub = df[
            (df.gt_name == gt)
            & (df.final_pred == gt)
        ].copy()

        sub["rank_metric"] = (
            sub[score_col]
            - 0.04 * (sub["candidate_count"] - 1).clip(lower=0)
        )
        sub = sub.sort_values(
            ["candidate_count", "rank_metric"],
            ascending=[True, False]
        )
        out[key] = sub.head(TOPK).copy()

    # Correct normal: prefer challenging-but-correct normals near thresholds.
    sub = df[
        (df.gt_name == "normal")
        & (df.final_pred == "reject")
    ].copy()
    sub["near_threshold"] = sub[
        ["norm_margin_b", "norm_margin_f", "norm_margin_n"]
    ].max(axis=1)
    out["correct_normal"] = sub.sort_values(
        "near_threshold", ascending=False
    ).head(TOPK).copy()

    # Small broken miss: missed broken + smallest GT area first.
    sub = df[
        (df.gt_name == "broken")
        & (df.final_pred != "broken")
    ].copy()

    with_area = sub[np.isfinite(sub.gt_area_ratio)].copy()
    without_area = sub[~np.isfinite(sub.gt_area_ratio)].copy()

    if len(with_area):
        with_area = with_area.sort_values(
            ["gt_area_ratio", "score_broken"],
            ascending=[True, True]
        )

    # fallback: low broken score among misses
    without_area = without_area.sort_values(
        "score_broken", ascending=True
    )

    out["small_broken_miss"] = pd.concat(
        [with_area, without_area],
        ignore_index=True
    ).head(TOPK).copy()

    # Normal false positives: strongest accepted FP first.
    sub = df[
        (df.gt_name == "normal")
        & (df.final_pred != "reject")
    ].copy()
    out["normal_false_positive"] = sub.sort_values(
        "winner_score", ascending=False
    ).head(TOPK).copy()

    # Conflicts: prioritize close competition + strong second candidate.
    sub = df[df.candidate_count >= 2].copy()
    sub["conflict_strength"] = (
        sub["second_score"]
        - 0.20 * sub["winner_gap"]
    )
    out["candidate_conflict"] = sub.sort_values(
        ["conflict_strength", "second_score"],
        ascending=[False, False]
    ).head(TOPK).copy()

    # Complex background: high complexity, preferably a correct case.
    sub = df.copy()
    sub["is_correct"] = (
        ((sub.gt_name == "normal") & (sub.final_pred == "reject"))
        | ((sub.gt_name != "normal") & (sub.final_pred == sub.gt_name))
    )
    sub = sub.sort_values(
        ["is_correct", "complexity"],
        ascending=[False, False]
    )
    out["complex_background"] = sub.head(TOPK).copy()

    return out


# ============================================================
# 9. Contact sheet
# ============================================================
def make_contact_sheet(
    image_paths: List[Path],
    labels: List[str],
    out_path: Path,
    title: str,
    cols: int = 3,
):
    if not image_paths:
        return

    ims = []
    max_w = 0
    max_h = 0

    for p in image_paths:
        im = Image.open(p).convert("RGB")
        im.thumbnail((520, 420))
        ims.append(im)
        max_w = max(max_w, im.width)
        max_h = max(max_h, im.height)

    pad = 18
    label_h = 58
    title_h = 58
    rows = math.ceil(len(ims) / cols)

    canvas_w = pad + cols * (max_w + pad)
    canvas_h = title_h + pad + rows * (max_h + label_h + pad)

    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = get_font(28)
    label_font = get_font(18)

    draw.text((pad, 12), title, fill="black", font=title_font)

    for i, (im, lab) in enumerate(zip(ims, labels)):
        r = i // cols
        c = i % cols

        x = pad + c * (max_w + pad)
        y = title_h + pad + r * (max_h + label_h + pad)

        # center image in cell
        px = x + (max_w - im.width) // 2
        py = y + (max_h - im.height) // 2
        canvas.paste(im, (px, py))

        draw.text(
            (x, y + max_h + 5),
            lab[:78],
            fill="black",
            font=label_font,
        )

    canvas.save(out_path)


def make_master_sheet(category_sheet_paths: List[Path], out_path: Path):
    existing = [p for p in category_sheet_paths if p.exists()]
    if not existing:
        return

    ims = [Image.open(p).convert("RGB") for p in existing]
    target_w = min(im.width for im in ims)

    resized = []
    for im in ims:
        ratio = target_w / im.width
        nh = int(im.height * ratio)
        resized.append(im.resize((target_w, nh)))

    pad = 20
    total_h = sum(im.height for im in resized) + pad * (len(resized) + 1)
    canvas = Image.new("RGB", (target_w + pad * 2, total_h), "white")

    y = pad
    for im in resized:
        canvas.paste(im, (pad, y))
        y += im.height + pad

    canvas.save(out_path)


# ============================================================
# 10. Main
# ============================================================
def main():
    print("=" * 110)
    print("FIGURE 4-9 REAL CASE MINING | CPU-ONLY")
    print("=" * 110)
    print(f"device : {DEVICE}")
    print(f"threads: {CPU_THREADS}")
    print(f"resume : {RESUME}")
    print(f"topk   : {TOPK}")
    print(f"output : {OUTDIR}")

    ensure_dir(OUTDIR)
    ensure_dir(OUTDIR / "candidates")
    ensure_dir(OUTDIR / "contact_sheets")

    if not SEG_WEIGHT.exists():
        raise FileNotFoundError(SEG_WEIGHT)
    if not DET_WEIGHT.exists():
        raise FileNotFoundError(DET_WEIGHT)

    manifest = load_fixed201_manifest()
    print(f"fixed201 usable images: {len(manifest)}")

    print("\nLoading formal A4 models...")
    print(f"SEG: {SEG_WEIGHT}")
    print(f"DET: {DET_WEIGHT}")
    seg_model = YOLO(str(SEG_WEIGHT))
    det_model = YOLO(str(DET_WEIGHT))

    rows = []
    inference_cache = {}

    done_paths = set()
    if RESUME and PARTIAL_CSV.exists():
        try:
            partial_df = pd.read_csv(PARTIAL_CSV)
            rows = partial_df.to_dict("records")
            done_paths = set(partial_df["image_path"].astype(str).tolist())
            print(f"\n[resume] loaded {len(rows)} completed rows from:")
            print(f"         {PARTIAL_CSV}")
        except Exception as e:
            print(f"[resume] failed to read partial CSV, starting fresh: {e}")
            rows = []
            done_paths = set()

    total = len(manifest)

    for idx, row in manifest.iterrows():
        image_path = Path(row.image_path)
        gt = row.gt_name

        if str(image_path) in done_paths:
            if (idx + 1) % 20 == 0 or (idx + 1) == total:
                print(f"[{idx+1:3d}/{total}] already completed -> skip")
            continue

        image_rgb = read_rgb(image_path)

        seg_res = seg_model.predict(
            source=image_rgb,
            imgsz=640,
            conf=0.001,
            iou=0.70,
            device=DEVICE,
            half=HALF,
            verbose=False,
        )[0]

        det_res = det_model.predict(
            source=image_rgb,
            imgsz=960,
            conf=0.001,
            iou=0.70,
            device=DEVICE,
            half=HALF,
            verbose=False,
        )[0]

        b = result_max_conf(seg_res, 0)
        f = result_max_conf(det_res, 0)
        n = result_max_conf(det_res, 1)

        pred, candidate_count, passed = formal_decision(b, f, n)

        scores_sorted = sorted([b, f, n], reverse=True)
        winner_score = scores_sorted[0]
        second_score = scores_sorted[1]
        winner_gap = scores_sorted[0] - scores_sorted[1]

        norm_margin_b = b / THR["broken"]
        norm_margin_f = f / THR["foreign"]
        norm_margin_n = n / THR["bird"]

        gt_area_ratio, gt_boxes_norm = parse_yolo_gt(image_path, gt)
        complexity, entropy, edge_density = image_complexity(image_rgb)

        record = {
            "index": idx,
            "image_path": str(image_path),
            "image_name": image_path.name,
            "gt_name": gt,
            "final_pred": pred,
            "candidate_count": candidate_count,
            "pass_broken": passed["broken"],
            "pass_foreign": passed["foreign"],
            "pass_bird": passed["bird"],
            "score_broken": b,
            "score_foreign": f,
            "score_bird": n,
            "winner_score": winner_score,
            "second_score": second_score,
            "winner_gap": winner_gap,
            "norm_margin_b": norm_margin_b,
            "norm_margin_f": norm_margin_f,
            "norm_margin_n": norm_margin_n,
            "gt_area_ratio": gt_area_ratio,
            "complexity": complexity,
            "entropy": entropy,
            "edge_density": edge_density,
        }
        rows.append(record)

        inference_cache[idx] = {
            "seg_pred": pack_predictions(seg_res),
            "det_pred": pack_predictions(det_res),
            "gt_boxes_norm": gt_boxes_norm,
        }

        pd.DataFrame(rows).to_csv(
            PARTIAL_CSV,
            index=False,
            encoding="utf-8-sig"
        )

        print(
            f"[{idx+1:3d}/{total}] "
            f"GT={gt:<7} pred={pred:<7} "
            f"B/F/N={b:.3f}/{f:.3f}/{n:.3f}"
        )

    all_df = pd.DataFrame(rows).sort_values("index").reset_index(drop=True)
    all_csv = OUTDIR / "all_case_scores.csv"
    all_df.to_csv(all_csv, index=False, encoding="utf-8-sig")

    print("\nFormal seed44 system summary:")
    print("GT counts:", all_df.gt_name.value_counts().to_dict())
    print("Pred counts:", all_df.final_pred.value_counts().to_dict())
    print("Conflicts:", int((all_df.candidate_count >= 2).sum()))
    print(
        "Normal FP:",
        int(((all_df.gt_name == "normal") & (all_df.final_pred != "reject")).sum())
    )
    print(
        "Broken misses:",
        int(((all_df.gt_name == "broken") & (all_df.final_pred != "broken")).sum())
    )

    shortlists = build_shortlists(all_df)

    shortlist_rows = []
    category_sheets = []

    for category, sub in shortlists.items():
        cat_name = CATEGORY_NAMES[category]
        cat_dir = OUTDIR / "candidates" / cat_name
        ensure_dir(cat_dir)

        print("\n" + "-" * 110)
        print(f"{cat_name}: {len(sub)} candidates")
        print("-" * 110)

        vis_paths = []
        labels = []

        for rank, (_, r) in enumerate(sub.iterrows(), start=1):
            idx = int(r["index"])
            image_path = Path(r["image_path"])
            image_rgb = read_rgb(image_path)

            cache = inference_cache.get(idx)

            if cache is None:
                seg_res_vis = seg_model.predict(
                    source=image_rgb,
                    imgsz=640,
                    conf=0.001,
                    iou=0.70,
                    device=DEVICE,
                    half=HALF,
                    verbose=False,
                )[0]
                det_res_vis = det_model.predict(
                    source=image_rgb,
                    imgsz=960,
                    conf=0.001,
                    iou=0.70,
                    device=DEVICE,
                    half=HALF,
                    verbose=False,
                )[0]
                _, gt_boxes_norm_vis = parse_yolo_gt(image_path, r["gt_name"])
                cache = {
                    "seg_pred": pack_predictions(seg_res_vis),
                    "det_pred": pack_predictions(det_res_vis),
                    "gt_boxes_norm": gt_boxes_norm_vis,
                }

            overlay = draw_prediction_overlay(
                image_rgb=image_rgb,
                seg_pred=cache["seg_pred"],
                det_pred=cache["det_pred"],
                gt_name=r["gt_name"],
                pred_name=r["final_pred"],
                gt_boxes_norm=cache["gt_boxes_norm"],
            )

            vis = add_info_banner(
                overlay,
                gt=r["gt_name"],
                pred=r["final_pred"],
                b=float(r["score_broken"]),
                f=float(r["score_foreign"]),
                n=float(r["score_bird"]),
                conflict_count=int(r["candidate_count"]),
                area_ratio=float(r["gt_area_ratio"]) if np.isfinite(r["gt_area_ratio"]) else np.nan,
                complexity=float(r["complexity"]),
            )

            out_path = cat_dir / f"rank{rank:02d}_{image_path.stem}.png"
            cv2.imwrite(
                str(out_path),
                cv2.cvtColor(vis, cv2.COLOR_RGB2BGR),
            )

            vis_paths.append(out_path)

            extra = (
                f"#{rank} {image_path.name} | "
                f"GT={r['gt_name']} Pred={r['final_pred']}"
            )
            labels.append(extra)

            rr = r.to_dict()
            rr.update({
                "category": category,
                "category_folder": cat_name,
                "rank_in_category": rank,
                "candidate_visualization": str(out_path),
            })
            shortlist_rows.append(rr)

            print(
                f"#{rank}: {image_path.name} | "
                f"GT={r['gt_name']} Pred={r['final_pred']} | "
                f"B/F/N={r['score_broken']:.3f}/"
                f"{r['score_foreign']:.3f}/"
                f"{r['score_bird']:.3f}"
            )

        sheet = OUTDIR / "contact_sheets" / f"{cat_name}.png"
        make_contact_sheet(
            image_paths=vis_paths,
            labels=labels,
            out_path=sheet,
            title=cat_name.replace("_", " "),
            cols=3,
        )
        category_sheets.append(sheet)

    shortlist_df = pd.DataFrame(shortlist_rows)
    shortlist_csv = OUTDIR / "shortlist.csv"
    shortlist_df.to_csv(shortlist_csv, index=False, encoding="utf-8-sig")

    master_sheet = OUTDIR / "ALL_CATEGORIES_CONTACT_SHEET.png"
    make_master_sheet(category_sheets, master_sheet)

    # Save compact summary
    summary = {}
    for category, sub in shortlists.items():
        summary[category] = [
            {
                "rank": i + 1,
                "image_path": str(Path(r["image_path"])),
                "gt": r["gt_name"],
                "pred": r["final_pred"],
                "scores": {
                    "broken": float(r["score_broken"]),
                    "foreign": float(r["score_foreign"]),
                    "bird": float(r["score_bird"]),
                },
                "candidate_count": int(r["candidate_count"]),
                "gt_area_ratio": (
                    None if not np.isfinite(r["gt_area_ratio"])
                    else float(r["gt_area_ratio"])
                ),
                "complexity": float(r["complexity"]),
            }
            for i, (_, r) in enumerate(sub.iterrows())
        ]

    with open(
        OUTDIR / "case_mining_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 110)
    print("DONE")
    print("=" * 110)
    print(f"All scores      : {all_csv}")
    print(f"Shortlist       : {shortlist_csv}")
    print(f"Master contact  : {master_sheet}")
    print(f"Category sheets : {OUTDIR / 'contact_sheets'}")
    print(f"Candidate images: {OUTDIR / 'candidates'}")
    print("\nCPU模式支持断点续跑。先看 ALL_CATEGORIES_CONTACT_SHEET.png，再挑最终图4-9案例。")


if __name__ == "__main__":
    main()
