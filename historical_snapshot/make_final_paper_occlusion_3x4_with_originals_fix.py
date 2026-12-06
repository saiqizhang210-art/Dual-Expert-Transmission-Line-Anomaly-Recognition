# -*- coding: utf-8 -*-
"""
make_final_paper_occlusion_3x4.py

Final paper-ready 3x4 occlusion-sensitivity comparison.

Selected cases:
  Broken Strand -> Set 04
  Foreign Object -> Set 05
  Bird Nest      -> Set 07

Columns:
  Proposed | YOLOv8m | YOLO11m | RT-DETR-L

The script reuses the exact V3.2 occlusion-sensitivity method and model weights,
but removes score labels/titles inside panels and exports a clean paper figure.

Expected prerequisite:
  /root/autodl-tmp/generate_real_occlusion_maps_v3_2_resume.py
  /root/autodl-tmp/runs/paper_real_occlusion_candidates_seed44/run_config_and_summary.json

Outputs:
  /root/autodl-tmp/runs/paper_final_occlusion_3x4_seed44/
      paper_final_occlusion_3x4.png
      paper_final_occlusion_3x4.pdf
      selected_originals/
          broken_set04_original.jpg
          foreign_set05_original.jpg
          bird_set07_original.jpg
      selected_originals_1x3.png
      selected_cases.csv
      generation_log.csv
"""

from __future__ import annotations

import os
import sys
import json
import time
import shutil
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(os.environ.get("ROOT", "/root/autodl-tmp"))
DEVICE = os.environ.get("DEVICE", "0")
SEED = int(os.environ.get("SEED", "44"))

SOURCE_DIR = Path(
    os.environ.get(
        "SOURCE_DIR",
        str(ROOT / f"runs/paper_real_occlusion_candidates_seed{SEED}")
    )
)

V32_SCRIPT = Path(
    os.environ.get(
        "V32_SCRIPT",
        str(ROOT / "generate_real_occlusion_maps_v3_2_resume.py")
    )
)

OUTDIR = Path(
    os.environ.get(
        "OUTDIR",
        str(ROOT / f"runs/paper_final_occlusion_3x4_seed{SEED}")
    )
)

PATCH_FRAC = float(os.environ.get("PATCH_FRAC", "0.18"))
GRID = int(os.environ.get("GRID", "12"))
BLUR_SIGMA = float(os.environ.get("BLUR_SIGMA", "13"))
ALPHA = float(os.environ.get("ALPHA", "0.55"))
DPI = int(os.environ.get("DPI", "600"))

# Final selection agreed from the 8-set contact sheet.
SELECTED = {
    "broken": 4,
    "foreign": 5,
    "bird": 7,
}

ROW_LABELS = {
    "broken": "Broken Strand",
    "foreign": "Foreign Object",
    "bird": "Bird Nest",
}

MODEL_ORDER = ["Proposed", "YOLOv8m", "YOLO11m", "RT-DETR-L"]


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def load_v32_module():
    if not V32_SCRIPT.exists():
        raise FileNotFoundError(
            f"Cannot find V3.2 script:\n{V32_SCRIPT}\n"
            "Please upload generate_real_occlusion_maps_v3_2_resume.py to /root/autodl-tmp."
        )

    spec = importlib.util.spec_from_file_location("occ_v32", str(V32_SCRIPT))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import V3.2 script: {V32_SCRIPT}")

    mod = importlib.util.module_from_spec(spec)

    # Important: dataclasses inside the dynamically imported V3.2 module
    # expect the module to already exist in sys.modules during execution.
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_selected_image_paths() -> dict:
    """
    First choice: run_config_and_summary.json.
    Fallback: selected_occlusion_sets_all.csv.
    """
    json_path = SOURCE_DIR / "run_config_and_summary.json"

    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        sets = data.get("sets", {})
        out = {}
        for cls_name, set_id in SELECTED.items():
            key = f"set_{set_id:02d}"
            if key not in sets:
                raise KeyError(f"{key} missing from {json_path}")
            entry = sets[key][cls_name]
            p = Path(entry["image_path"])
            if not p.exists():
                raise FileNotFoundError(f"Selected image does not exist: {p}")
            out[cls_name] = p
        return out

    csv_path = SOURCE_DIR / "selected_occlusion_sets_all.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        out = {}
        for cls_name, set_id in SELECTED.items():
            sub = df[
                (df["set_id"].astype(int) == int(set_id))
                & (df["class_name"].astype(str).str.lower() == cls_name)
            ]
            if len(sub) != 1:
                raise RuntimeError(
                    f"Expected exactly one row for set={set_id}, class={cls_name}; got {len(sub)}"
                )
            p = Path(str(sub.iloc[0]["image_path"]))
            if not p.exists():
                raise FileNotFoundError(f"Selected image does not exist: {p}")
            out[cls_name] = p
        return out

    raise FileNotFoundError(
        "Cannot find selection metadata. Expected either:\n"
        f"  {json_path}\n"
        f"or\n  {csv_path}"
    )



def export_selected_originals(selected_paths: dict):
    """
    Copy the three selected source images into a dedicated folder and
    create a clean 1x3 original-image strip for manual inspection.
    """
    originals_dir = OUTDIR / "selected_originals"
    ensure_dir(originals_dir)

    copied = {}
    for cls_name in ["broken", "foreign", "bird"]:
        src = Path(selected_paths[cls_name])
        ext = src.suffix.lower() if src.suffix else ".jpg"
        dst = originals_dir / f"{cls_name}_set{SELECTED[cls_name]:02d}_original{ext}"
        shutil.copy2(src, dst)
        copied[cls_name] = dst
        print(f"[copy original] {cls_name:<8}: {dst}")

    # Also create a 1x3 strip of the three original images.
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), dpi=200)
    for ax, cls_name in zip(axes, ["broken", "foreign", "bird"]):
        img_bgr = cv2.imread(str(copied[cls_name]))
        if img_bgr is None:
            raise FileNotFoundError(f"Cannot read copied original: {copied[cls_name]}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)
        ax.set_title(
            f"{ROW_LABELS[cls_name]} (Set {SELECTED[cls_name]:02d})",
            fontsize=11,
            fontweight="bold",
            pad=6,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.65)

    plt.subplots_adjust(left=0.01, right=0.995, bottom=0.02, top=0.90, wspace=0.035)
    strip_path = OUTDIR / "selected_originals_1x3.png"
    fig.savefig(strip_path, dpi=DPI, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    return copied, strip_path


def save_clean_overlay(occ, image_path: Path, class_name: str, model_name: str):
    """
    Uses the exact V3.2 scoring + occlusion logic.
    Returns RGB overlay, base score, heatmap.
    """
    image = occ.read_image(str(image_path))

    if model_name == "Proposed":
        score_fn = MODELS["Proposed"].score
    else:
        score_fn = MODELS[model_name].score

    heatmap, base_score, _ = occ.occlusion_map(
        score_fn,
        image,
        class_name,
        PATCH_FRAC,
        GRID,
        BLUR_SIGMA,
    )
    overlay = occ.overlay_heatmap(image, heatmap, alpha=ALPHA)
    return overlay, float(base_score), heatmap


def main():
    global MODELS

    print("=" * 110)
    print("FINAL PAPER 3x4 OCCLUSION-SENSITIVITY FIGURE | IMPORT FIX")
    print("=" * 110)
    print(f"device      : cuda:{DEVICE}")
    print(f"source      : {SOURCE_DIR}")
    print(f"output      : {OUTDIR}")
    print(f"grid        : {GRID} x {GRID}")
    print(f"patch_frac  : {PATCH_FRAC}")
    print(f"selection   : Broken=Set04, Foreign=Set05, Bird=Set07")

    ensure_dir(OUTDIR)

    # Make sure imported V3.2 uses the same runtime settings.
    os.environ["DEVICE"] = DEVICE
    os.environ["SEED"] = str(SEED)
    os.environ["PATCH_FRAC"] = str(PATCH_FRAC)
    os.environ["GRID"] = str(GRID)
    os.environ["BLUR_SIGMA"] = str(BLUR_SIGMA)
    os.environ["ALPHA"] = str(ALPHA)

    occ = load_v32_module()
    selected_paths = load_selected_image_paths()

    print("\nSelected real images:")
    for cls_name in ["broken", "foreign", "bird"]:
        print(
            f"  {ROW_LABELS[cls_name]:<15} "
            f"(Set {SELECTED[cls_name]:02d}) : {selected_paths[cls_name]}"
        )

    print("\nExporting the three selected original images...")
    copied_originals, originals_strip = export_selected_originals(selected_paths)

    print("\nLoading models...")
    MODELS = {
        "Proposed": occ.ProposedA4(occ.A4_SEG_WEIGHT, occ.A4_DET_WEIGHT),
        "YOLOv8m": occ.UnifiedModel(occ.YOLOV8M_WEIGHT, "YOLOv8m", kind="yolo"),
        "YOLO11m": occ.UnifiedModel(occ.YOLO11M_WEIGHT, "YOLO11m", kind="yolo"),
        "RT-DETR-L": occ.UnifiedModel(occ.RTDETR_WEIGHT, "RTDETR-L", kind="rtdetr"),
    }

    overlays = {}
    log_rows = []
    total = 3 * 4
    counter = 0

    for class_name in ["broken", "foreign", "bird"]:
        overlays[class_name] = {}
        for model_name in MODEL_ORDER:
            counter += 1
            t0 = time.time()

            print("\n" + "-" * 110)
            print(
                f"[{counter:02d}/{total:02d}] "
                f"{ROW_LABELS[class_name]} | {model_name}"
            )
            print(f"image: {selected_paths[class_name]}")
            print("Computing 12x12 occlusion sensitivity; this step is slow but normal...")

            overlay, base_score, heatmap = save_clean_overlay(
                occ,
                selected_paths[class_name],
                class_name,
                model_name,
            )
            overlays[class_name][model_name] = overlay

            # Keep raw heatmaps for audit/reproducibility.
            np.save(
                OUTDIR / f"heatmap_{class_name}_{model_name.replace('-', '_')}.npy",
                heatmap.astype(np.float32),
            )

            elapsed = time.time() - t0
            print(
                f"finished | base_score={base_score:.4f} | "
                f"time={elapsed/60:.2f} min"
            )

            log_rows.append({
                "row_class": class_name,
                "row_label": ROW_LABELS[class_name],
                "source_set": SELECTED[class_name],
                "image_path": str(selected_paths[class_name]),
                "model": model_name,
                "base_score": base_score,
                "elapsed_seconds": elapsed,
                "grid": GRID,
                "patch_frac": PATCH_FRAC,
                "blur_sigma": BLUR_SIGMA,
                "alpha": ALPHA,
            })

    # -------------------------
    # Paper-ready 3x4 figure
    # -------------------------
    fig, axes = plt.subplots(
        3, 4,
        figsize=(11.6, 8.0),
        dpi=200,
    )

    for r, class_name in enumerate(["broken", "foreign", "bird"]):
        for c, model_name in enumerate(MODEL_ORDER):
            ax = axes[r, c]
            ax.imshow(overlays[class_name][model_name])
            ax.set_xticks([])
            ax.set_yticks([])

            # Light thin border keeps panels aligned in print.
            for spine in ax.spines.values():
                spine.set_linewidth(0.65)

            if r == 0:
                ax.set_title(
                    model_name,
                    fontsize=12,
                    fontweight="bold",
                    pad=7,
                )

            if c == 0:
                ax.set_ylabel(
                    ROW_LABELS[class_name],
                    fontsize=11,
                    fontweight="bold",
                    rotation=90,
                    labelpad=11,
                )

    # No global title: cleaner for journal layout; caption belongs in manuscript.
    plt.subplots_adjust(
        left=0.075,
        right=0.995,
        bottom=0.035,
        top=0.955,
        wspace=0.035,
        hspace=0.065,
    )

    png_path = OUTDIR / "paper_final_occlusion_3x4.png"
    pdf_path = OUTDIR / "paper_final_occlusion_3x4.pdf"

    fig.savefig(
        png_path,
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.03,
    )
    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.03,
    )
    plt.close(fig)

    # Selection + generation audit.
    pd.DataFrame(log_rows).to_csv(
        OUTDIR / "generation_log.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame([
        {
            "class": cls_name,
            "display_name": ROW_LABELS[cls_name],
            "source_set": SELECTED[cls_name],
            "image_path": str(selected_paths[cls_name]),
            "exported_original_path": str(copied_originals[cls_name]),
        }
        for cls_name in ["broken", "foreign", "bird"]
    ]).to_csv(
        OUTDIR / "selected_cases.csv",
        index=False,
        encoding="utf-8-sig",
    )

    with open(OUTDIR / "figure_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": SEED,
                "selection": SELECTED,
                "model_order": MODEL_ORDER,
                "patch_frac": PATCH_FRAC,
                "grid": GRID,
                "blur_sigma": BLUR_SIGMA,
                "alpha": ALPHA,
                "dpi": DPI,
                "normalization_note": (
                    "Each spatial sensitivity heatmap is normalized independently "
                    "for qualitative localization visualization; color intensity "
                    "should not be interpreted as cross-model absolute confidence."
                ),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + "=" * 110)
    print("DONE")
    print("=" * 110)
    print(f"PNG : {png_path}")
    print(f"PDF : {pdf_path}")
    print(f"Originals folder : {OUTDIR / 'selected_originals'}")
    print(f"Originals strip  : {originals_strip}")
    print(f"CSV : {OUTDIR / 'selected_cases.csv'}")
    print(f"LOG : {OUTDIR / 'generation_log.csv'}")
    print("\nRecommended manuscript caption:")
    print(
        "Class-related occlusion-sensitivity visualization for representative "
        "broken-strand, foreign-object, and bird-nest samples. Warmer regions "
        "indicate image areas whose occlusion causes a larger decrease in the "
        "target-class confidence."
    )


if __name__ == "__main__":
    main()
