from __future__ import annotations

import os
import math
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ultralytics import YOLO, RTDETR


# =========================
# Config helpers
# =========================
ROOT = Path(os.environ.get("ROOT", "/root/autodl-tmp"))
DEVICE = os.environ.get("DEVICE", "0")
SEED = int(os.environ.get("SEED", "44"))
N_SETS = int(os.environ.get("N_SETS", "8"))
PER_CLASS_POOL = int(os.environ.get("PER_CLASS_POOL", "16"))
OUTDIR = Path(os.environ.get("OUTDIR", str(ROOT / "runs/paper_real_occlusion_candidates_seed44")))
PATCH_FRAC = float(os.environ.get("PATCH_FRAC", "0.18"))
GRID = int(os.environ.get("GRID", "12"))
BLUR_SIGMA = float(os.environ.get("BLUR_SIGMA", "13"))
ALPHA = float(os.environ.get("ALPHA", "0.55"))
USE_FP16 = int(os.environ.get("USE_FP16", "1")) == 1
CONF = float(os.environ.get("CONF", "0.001"))
IOU = float(os.environ.get("IOU", "0.70"))
IMGSZ_DET = int(os.environ.get("IMGSZ_DET", "960"))
IMGSZ_SEG = int(os.environ.get("IMGSZ_SEG", "640"))
TOPK_PER_CLASS = int(os.environ.get("TOPK_PER_CLASS", "1"))
SAVE_RAW = int(os.environ.get("SAVE_RAW", "0")) == 1
RESUME = int(os.environ.get("RESUME", "1")) == 1

np.random.seed(SEED)


A4_SEG_WEIGHT = Path(os.environ.get(
    "A4_SEG_WEIGHT",
    str(ROOT / "runs/stage7c_3seed_leakage_free_v3/seed_44/seg_training/seg_seed44/weights/best.pt")
))
A4_DET_WEIGHT = Path(os.environ.get(
    "A4_DET_WEIGHT",
    str(ROOT / "runs/stage9b2a_matched_seed_pre_hn_baseline_training_v2/seed_44/det_training/baseline_det_seed44/weights/best.pt")
))
YOLOV8M_WEIGHT = Path(os.environ.get(
    "YOLOV8M_WEIGHT",
    str(ROOT / "runs/stage11d1e_fully_trained_unified_baselines/training/FullyTrained-YOLOv8m/seed_44/FullyTrained-YOLOv8m/weights/best.pt")
))
YOLO11M_WEIGHT = Path(os.environ.get(
    "YOLO11M_WEIGHT",
    str(ROOT / "runs/stage11d5c_yolo11m_180ep_clean_rerun/training/seed_44/FullyTrained-YOLO11m/weights/best.pt")
))
RTDETR_WEIGHT = Path(os.environ.get(
    "RTDETR_WEIGHT",
    str(ROOT / "runs/stage11d5b_v2_stable_fully_trained_rtdetr_l/training/seed_44/Stable-FullyTrained-RTDETR-L/weights/best.pt")
))

FIXED201_MANIFEST_CANDIDATES = [
    ROOT / "runs/stage9b2b_matched_seed_system_ablation_evaluation_v2/fixed_system_test_manifest.csv",
    ROOT / "runs/stage11d2_v5_controlled_seg_vs_det_150ep/fixed_system_test_manifest.csv",
    ROOT / "runs/stage11d6_v3_final_reinference_paired_comparison/fixed201_manifest_cache.csv",
]


@dataclass
class Candidate:
    image_path: str
    gt_name: str
    quality: float
    per_model_scores: Dict[str, float]


# =========================
# Utility functions
# =========================
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def _normalize_gt_value(x):
    """
    fixed201 formal raw GT mapping:
      0 -> broken
      1 -> foreign
      2 -> bird
      3 -> normal

    Also supports textual labels.
    """
    if pd.isna(x):
        return None

    s = str(x).strip().lower()

    numeric_map = {
        "0": "broken",
        "0.0": "broken",
        "1": "foreign",
        "1.0": "foreign",
        "2": "bird",
        "2.0": "bird",
        "3": "normal",
        "3.0": "normal",
    }
    if s in numeric_map:
        return numeric_map[s]

    aliases = {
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
    return aliases.get(s, s)


def load_fixed201_manifest() -> pd.DataFrame:
    for path in FIXED201_MANIFEST_CANDIDATES:
        if not path.exists():
            continue

        print(f"[manifest] using: {path}")
        df = pd.read_csv(path)
        df.columns = [str(c).strip() for c in df.columns]
        cols = list(df.columns)

        # Resolve GT source column robustly.
        if "gt_name" in df.columns:
            gt_source = "gt_name"
        elif "gt" in df.columns:
            gt_source = "gt"
        elif "type" in df.columns:
            gt_source = "type"
        elif "label" in df.columns:
            gt_source = "label"
        else:
            raise RuntimeError(
                f"Cannot resolve GT column from manifest columns={cols}"
            )

        # Resolve image-path source column robustly.
        if "image_path" in df.columns:
            path_source = "image_path"
        elif "image" in df.columns:
            path_source = "image"
        elif "img_path" in df.columns:
            path_source = "img_path"
        elif "path" in df.columns:
            path_source = "path"
        else:
            raise RuntimeError(
                f"Cannot resolve image-path column from manifest columns={cols}"
            )

        # IMPORTANT: fixed201 gt is commonly numeric 0/1/2/3.
        df["gt_name"] = df[gt_source].map(_normalize_gt_value)
        df["image_path"] = df[path_source].astype(str).str.strip()

        print(
            "[manifest] normalized GT counts:",
            df["gt_name"].value_counts(dropna=False).to_dict()
        )

        # Resolve relative / stale image paths if needed.
        common_roots = [
            ROOT / "final_yolo_dataset_3class_rebalanced/images/test",
            ROOT / "final_yolo_dataset_3class_dinov2_hn_v1/images/train",
            ROOT / "runs/stage7c_3seed_leakage_free_v3/clean_datasets/segmentation/images/val",
        ]

        resolved = []
        for x in df["image_path"]:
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

            resolved.append(str(found) if found is not None else str(xp))

        df["image_path"] = resolved

        # Keep only the three anomaly classes used for heatmap candidates.
        mask_cls = df["gt_name"].isin(["broken", "foreign", "bird"])
        df = df.loc[mask_cls, ["image_path", "gt_name"]].copy()

        if df.empty:
            raise RuntimeError(
                "After GT normalization there are zero anomaly rows. "
                "Please inspect the printed GT counts."
            )

        mask_exists = df["image_path"].map(lambda x: Path(str(x)).is_file())
        df = df.loc[mask_exists].reset_index(drop=True)

        if df.empty:
            raise RuntimeError(
                "Anomaly rows were found, but none of their image paths exist."
            )

        print(
            "[manifest] usable anomaly counts:",
            df["gt_name"].value_counts().to_dict()
        )

        return df

    raise FileNotFoundError(
        "Could not find fixed201 manifest in common locations."
    )


def read_image(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def overlay_heatmap(image_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    hm = heatmap.copy().astype(np.float32)
    if hm.max() > 0:
        hm = hm / (np.percentile(hm, 99.0) + 1e-8)
    hm = np.clip(hm, 0.0, 1.0)
    hm_uint8 = np.uint8(hm * 255)
    hm_color = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    hm_color = cv2.cvtColor(hm_color, cv2.COLOR_BGR2RGB)
    out = np.clip((1 - alpha) * image_rgb.astype(np.float32) + alpha * hm_color.astype(np.float32), 0, 255)
    return out.astype(np.uint8)


def square_windows(h: int, w: int, patch_frac: float, grid: int) -> List[Tuple[int, int, int, int]]:
    side = max(12, int(round(min(h, w) * patch_frac)))
    ys = np.linspace(side // 2, h - side // 2, grid).astype(int)
    xs = np.linspace(side // 2, w - side // 2, grid).astype(int)
    wins = []
    for cy in ys:
        for cx in xs:
            y1 = max(0, cy - side // 2)
            y2 = min(h, y1 + side)
            x1 = max(0, cx - side // 2)
            x2 = min(w, x1 + side)
            wins.append((x1, y1, x2, y2))
    return wins


def blur_occlude(image_rgb: np.ndarray, win: Tuple[int, int, int, int], sigma: float = 13) -> np.ndarray:
    x1, y1, x2, y2 = win
    out = image_rgb.copy()
    blur = cv2.GaussianBlur(image_rgb, (0, 0), sigmaX=sigma, sigmaY=sigma)
    out[y1:y2, x1:x2] = blur[y1:y2, x1:x2]
    return out


def run_model(model, image_input, imgsz: int):
    return model.predict(
        source=image_input,
        device=DEVICE,
        imgsz=imgsz,
        conf=CONF,
        iou=IOU,
        half=USE_FP16,
        verbose=False,
        stream=False,
    )[0]


def max_class_score(result, class_ids: List[int]) -> float:
    boxes = getattr(result, "boxes", None)
    if boxes is None or boxes.conf is None or len(boxes.conf) == 0:
        return 0.0
    conf = boxes.conf.detach().float().cpu().numpy()
    cls = boxes.cls.detach().float().cpu().numpy().astype(int)
    mask = np.isin(cls, class_ids)
    if not np.any(mask):
        return 0.0
    return float(conf[mask].max())


class ProposedA4:
    def __init__(self, seg_weight: Path, det_weight: Path):
        self.seg = YOLO(str(seg_weight))
        self.det = YOLO(str(det_weight))

    def score(self, image_input, class_name: str) -> float:
        if class_name == "broken":
            res = run_model(self.seg, image_input, IMGSZ_SEG)
            return max_class_score(res, [0])
        elif class_name == "foreign":
            res = run_model(self.det, image_input, IMGSZ_DET)
            return max_class_score(res, [0])
        elif class_name == "bird":
            res = run_model(self.det, image_input, IMGSZ_DET)
            return max_class_score(res, [1])
        else:
            raise ValueError(class_name)


class UnifiedModel:
    def __init__(self, weight: Path, name: str, kind: str = "yolo"):
        self.name = name
        self.model = RTDETR(str(weight)) if kind == "rtdetr" else YOLO(str(weight))

    def score(self, image_input, class_name: str) -> float:
        class_to_id = {"broken": 0, "foreign": 1, "bird": 2}
        res = run_model(self.model, image_input, IMGSZ_DET)
        return max_class_score(res, [class_to_id[class_name]])


def occlusion_map(score_fn, image_rgb: np.ndarray, class_name: str, patch_frac: float, grid: int, blur_sigma: float):
    h, w = image_rgb.shape[:2]
    base_score = score_fn(image_rgb, class_name)
    wins = square_windows(h, w, patch_frac, grid)
    accum = np.zeros((h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)
    sample_rows = []
    for idx, win in enumerate(wins):
        occ = blur_occlude(image_rgb, win, sigma=blur_sigma)
        s_occ = score_fn(occ, class_name)
        delta = max(base_score - s_occ, 0.0)
        x1, y1, x2, y2 = win
        accum[y1:y2, x1:x2] += delta
        count[y1:y2, x1:x2] += 1.0
        sample_rows.append({
            "window_id": idx,
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "base_score": base_score,
            "occluded_score": s_occ,
            "delta": delta,
        })
    hm = accum / np.maximum(count, 1.0)
    hm = cv2.GaussianBlur(hm, (0, 0), sigmaX=max(1.5, blur_sigma / 2), sigmaY=max(1.5, blur_sigma / 2))
    return hm, base_score, pd.DataFrame(sample_rows)


def build_candidates(models: Dict[str, object], manifest: pd.DataFrame) -> Dict[str, List[Candidate]]:
    rows = []
    for i, row in manifest.iterrows():
        path = str(row["image_path"])
        gt = str(row["gt_name"])
        img = read_image(path)
        item = {"image_path": path, "gt_name": gt}
        joint_scores = []
        for name, mdl in models.items():
            try:
                s = mdl.score(img, gt)
            except Exception:
                s = 0.0
            item[name] = float(s)
            joint_scores.append(float(s))
        # Quality: average target score, with bonus for all models responding.
        positives = sum(x >= 0.15 for x in joint_scores)
        quality = float(np.mean(joint_scores) + 0.08 * positives)
        item["quality"] = quality
        rows.append(item)
        print(f"[candidate {i+1}/{len(manifest)}] {gt:7s} quality={quality:.4f} path={Path(path).name}")
    df = pd.DataFrame(rows)
    out = {}
    for gt in ["broken", "foreign", "bird"]:
        sub = df[df["gt_name"] == gt].sort_values(["quality"], ascending=False).head(PER_CLASS_POOL).reset_index(drop=True)
        out[gt] = [
            Candidate(
                image_path=r["image_path"],
                gt_name=gt,
                quality=float(r["quality"]),
                per_model_scores={m: float(r[m]) for m in models.keys()},
            )
            for _, r in sub.iterrows()
        ]
    return out


def select_sets(pool: Dict[str, List[Candidate]], n_sets: int) -> List[Dict[str, Candidate]]:
    sets = []
    for i in range(n_sets):
        one = {}
        for cls_name in ["broken", "foreign", "bird"]:
            arr = pool[cls_name]
            if not arr:
                raise RuntimeError(f"No candidates for class {cls_name}")
            idx = min(i, len(arr) - 1)
            one[cls_name] = arr[idx]
        sets.append(one)
    return sets


def render_panel(set_idx: int, case_dict: Dict[str, Candidate], models: Dict[str, object], outdir: Path):
    ensure_dir(outdir)
    fig, axes = plt.subplots(3, 4, figsize=(14, 10), dpi=180)
    model_names = list(models.keys())
    manifest_rows = []
    for r, cls_name in enumerate(["broken", "foreign", "bird"]):
        cand = case_dict[cls_name]
        img = read_image(cand.image_path)
        for c, model_name in enumerate(model_names):
            mdl = models[model_name]
            hm, base_score, raw_df = occlusion_map(mdl.score, img, cls_name, PATCH_FRAC, GRID, BLUR_SIGMA)
            overlay = overlay_heatmap(img, hm, alpha=ALPHA)
            ax = axes[r, c]
            ax.imshow(overlay)
            ax.axis("off")
            if r == 0:
                ax.set_title(model_name, fontsize=11, fontweight="bold")
            label = f"Case {r+1}\n{cls_name.title()}"
            ax.text(-0.02, 0.5, label, transform=ax.transAxes, ha="right", va="center", fontsize=9, fontweight="bold")
            ax.text(0.02, 0.98, f"score={base_score:.3f}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=8,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, boxstyle="round,pad=0.2"))
            if SAVE_RAW:
                raw_name = f"set_{set_idx:02d}_{cls_name}_{model_name}_raw.csv".replace("/", "_")
                raw_df.to_csv(outdir / raw_name, index=False, encoding="utf-8-sig")
            manifest_rows.append({
                "set_id": set_idx,
                "class_name": cls_name,
                "model_name": model_name,
                "image_path": cand.image_path,
                "image_name": Path(cand.image_path).name,
                "quality": cand.quality,
                "base_score": base_score,
            })
    fig.suptitle(f"Class-related Occlusion Sensitivity Comparison (Set {set_idx:02d})", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0.02, 0.02, 1.00, 0.97])
    panel_path = outdir / f"occlusion_panel_set_{set_idx:02d}.png"
    fig.savefig(panel_path, bbox_inches="tight")
    plt.close(fig)
    return panel_path, pd.DataFrame(manifest_rows)


def make_contact_sheet(panel_paths: List[Path], outpath: Path):
    imgs = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in panel_paths if p.exists()]
    if not imgs:
        return
    widths = [im.shape[1] for im in imgs]
    heights = [im.shape[0] for im in imgs]
    target_w = min(widths)
    resized = []
    for im in imgs:
        h, w = im.shape[:2]
        nh = int(round(h * target_w / w))
        resized.append(cv2.resize(im, (target_w, nh)))
    n = len(resized)
    cols = 2
    rows = math.ceil(n / cols)
    row_heights = []
    for rr in range(rows):
        row_imgs = resized[rr*cols:(rr+1)*cols]
        row_heights.append(max(im.shape[0] for im in row_imgs))
    canvas = np.full((sum(row_heights) + 20 * (rows - 1), target_w * cols + 20 * (cols - 1), 3), 255, np.uint8)
    y = 0
    idx = 0
    for rr in range(rows):
        x = 0
        row_h = row_heights[rr]
        for cc in range(cols):
            if idx >= n:
                break
            im = resized[idx]
            h, w = im.shape[:2]
            canvas[y:y+h, x:x+w] = im
            x += target_w + 20
            idx += 1
        y += row_h + 20
    cv2.imwrite(str(outpath), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def main():
    print("=" * 110)
    print("REAL OCCLUSION-SENSITIVITY CANDIDATE GENERATOR | V3.2 RESUME")
    print("=" * 110)
    print(f"No fake heatmaps. Real image + real weights + real prediction-score drops.")
    print(f"device      : cuda:{DEVICE}")
    print(f"candidate sets: {N_SETS}")
    print(f"output      : {OUTDIR}")
    print(f"patch_frac  : {PATCH_FRAC}")
    print(f"grid        : {GRID} x {GRID}")
    print(f"resume      : {RESUME}")
    ensure_dir(OUTDIR)

    manifest = load_fixed201_manifest()
    print("\nFixed201 candidate counts:")
    for cls_name in ["broken", "foreign", "bird"]:
        print(f"  {cls_name:<8}: {(manifest['gt_name'] == cls_name).sum()}")

    print("\nLoading models...")
    print(f"  Proposed-Seg: {A4_SEG_WEIGHT}")
    print(f"  Proposed-Det: {A4_DET_WEIGHT}")
    print(f"  YOLOv8m     : {YOLOV8M_WEIGHT}")
    print(f"  YOLO11m     : {YOLO11M_WEIGHT}")
    print(f"  RT-DETR-L   : {RTDETR_WEIGHT}")

    models = {
        "Proposed": ProposedA4(A4_SEG_WEIGHT, A4_DET_WEIGHT),
        "YOLOv8m": UnifiedModel(YOLOV8M_WEIGHT, "YOLOv8m", kind="yolo"),
        "YOLO11m": UnifiedModel(YOLO11M_WEIGHT, "YOLO11m", kind="yolo"),
        "RT-DETR-L": UnifiedModel(RTDETR_WEIGHT, "RTDETR-L", kind="rtdetr"),
    }

    pool = build_candidates(models, manifest)
    sets = select_sets(pool, N_SETS)

    manifest_rows = []
    panel_paths = []
    summary = {}
    skipped_sets = []
    generated_sets = []

    # First audit what is already finished.
    existing_before = []
    for i in range(1, len(sets) + 1):
        p = OUTDIR / f"set_{i:02d}" / f"occlusion_panel_set_{i:02d}.png"
        if p.is_file():
            existing_before.append(i)

    print("\n" + "=" * 110)
    print("RESUME AUDIT")
    print("=" * 110)
    print(f"Existing complete panels: {existing_before}")
    print(f"Will skip existing      : {RESUME}")

    for i, st in enumerate(sets, start=1):
        set_dir = OUTDIR / f"set_{i:02d}"
        ensure_dir(set_dir)
        expected_panel = set_dir / f"occlusion_panel_set_{i:02d}.png"

        summary[f"set_{i:02d}"] = {
            cls_name: {
                "image_path": st[cls_name].image_path,
                "quality": st[cls_name].quality,
                "per_model_scores": st[cls_name].per_model_scores,
            }
            for cls_name in ["broken", "foreign", "bird"]
        }

        if RESUME and expected_panel.is_file():
            print("\n" + "-" * 110)
            print(f"[SKIP] set {i:02d}/{len(sets):02d} already complete")
            print(f"       {expected_panel}")
            panel_paths.append(expected_panel)
            skipped_sets.append(i)
            continue

        print("\n" + "=" * 110)
        print(f"Generating set {i:02d}/{len(sets):02d}")
        print("=" * 110)
        for cls_name in ["broken", "foreign", "bird"]:
            print(f"{cls_name:<8}: {st[cls_name].image_path}")

        panel_path, mdf = render_panel(i, st, models, set_dir)
        panel_paths.append(panel_path)
        manifest_rows.append(mdf)
        generated_sets.append(i)
        print(f"Saved: {panel_path}")

    # Save detailed rows produced during this resume run.
    manifest_csv = OUTDIR / "selected_occlusion_image_manifest_resume.csv"
    if manifest_rows:
        full_manifest = pd.concat(manifest_rows, ignore_index=True)
        full_manifest.to_csv(manifest_csv, index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame(columns=[
            "set_id", "class_name", "model_name", "image_path",
            "image_name", "quality", "base_score"
        ]).to_csv(manifest_csv, index=False, encoding="utf-8-sig")

    # Also save a lightweight full set-to-image manifest for all 8 sets.
    full_set_rows = []
    for i, st in enumerate(sets, start=1):
        for cls_name in ["broken", "foreign", "bird"]:
            full_set_rows.append({
                "set_id": i,
                "class_name": cls_name,
                "image_path": st[cls_name].image_path,
                "quality": st[cls_name].quality,
            })
    pd.DataFrame(full_set_rows).to_csv(
        OUTDIR / "selected_occlusion_sets_all.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pool_rows = []
    for k, arr in pool.items():
        for cand in arr:
            rr = {"gt_name": k, "image_path": cand.image_path, "quality": cand.quality}
            rr.update(cand.per_model_scores)
            pool_rows.append(rr)
    pd.DataFrame(pool_rows).to_csv(OUTDIR / "candidate_pool_rankings.csv", index=False, encoding="utf-8-sig")

    with open(OUTDIR / "run_config_and_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "seed": SEED,
            "n_sets": N_SETS,
            "patch_frac": PATCH_FRAC,
            "grid": GRID,
            "blur_sigma": BLUR_SIGMA,
            "alpha": ALPHA,
            "resume": RESUME,
            "skipped_sets": skipped_sets,
            "generated_sets": generated_sets,
            "weights": {
                "A4_SEG_WEIGHT": str(A4_SEG_WEIGHT),
                "A4_DET_WEIGHT": str(A4_DET_WEIGHT),
                "YOLOV8M_WEIGHT": str(YOLOV8M_WEIGHT),
                "YOLO11M_WEIGHT": str(YOLO11M_WEIGHT),
                "RTDETR_WEIGHT": str(RTDETR_WEIGHT),
            },
            "sets": summary,
        }, f, ensure_ascii=False, indent=2)

    contact_sheet = OUTDIR / "ALL_OCCLUSION_CANDIDATE_SETS_CONTACT_SHEET.png"
    make_contact_sheet(panel_paths, contact_sheet)

    print("\n" + "=" * 110)
    print("DONE")
    print("=" * 110)
    print("Candidate panels:")
    for p in panel_paths:
        print(f"  {p}")
    print("\nContact sheet:")
    print(f"  {contact_sheet}")
    print("\nResume summary:")
    print(f"  skipped existing: {skipped_sets}")
    print(f"  generated now   : {generated_sets}")
    print("\nSource manifest for this resume run:")
    print(f"  {manifest_csv}")
    print("\nCandidate ranking table:")
    print(f"  {OUTDIR / 'candidate_pool_rankings.csv'}")


if __name__ == "__main__":
    main()
