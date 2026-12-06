#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Batch-generate REAL model-response heatmap candidates for paper visualization.

What this script does
---------------------
1. Reads the real fixed201 test manifest.
2. Randomly selects multiple sets of REAL images:
   - broken strand
   - foreign object
   - bird nest
3. Runs REAL forward inference through:
   - Proposed-A4:
       broken -> YOLOv8s-Seg expert
       foreign/bird -> YOLOv8m detector expert
   - Fully-trained unified YOLOv8m
   - YOLO11m-180
   - RT-DETR-L-120
4. Captures a real internal 4-D feature tensor by forward hook.
5. Converts the feature response into a heatmap.
6. Saves:
   - every single heatmap overlay
   - every original image
   - one 3x4 comparison panel per candidate set
   - a contact sheet of all candidate sets
   - a manifest CSV recording which original images were used

Important
---------
This is NOT a manually drawn illustration.
It uses real images + real trained weights + real network activations.

The heatmap is a class-agnostic deep-feature response map,
so in the paper it is safer to call it:
    "model response heatmap"
or
    "deep feature-response visualization"
rather than strict Grad-CAM unless you later replace it with a class-gradient CAM implementation.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO, RTDETR


# ============================================================
# Formal seed44 weights
# ============================================================

DEFAULT_A4_SEG = (
    "/root/autodl-tmp/runs/"
    "stage7c_3seed_leakage_free_v3/"
    "seed_44/seg_training/seg_seed44/weights/best.pt"
)

DEFAULT_A4_DET = (
    "/root/autodl-tmp/runs/"
    "stage9b2a_matched_seed_pre_hn_baseline_training_v2/"
    "seed_44/det_training/baseline_det_seed44/weights/best.pt"
)

DEFAULT_Y8 = (
    "/root/autodl-tmp/runs/"
    "stage11d1e_fully_trained_unified_baselines/"
    "training/FullyTrained-YOLOv8m/seed_44/"
    "FullyTrained-YOLOv8m/weights/best.pt"
)

DEFAULT_Y11 = (
    "/root/autodl-tmp/runs/"
    "stage11d5c_yolo11m_180ep_clean_rerun/"
    "training/seed_44/FullyTrained-YOLO11m/weights/best.pt"
)

DEFAULT_RTD = (
    "/root/autodl-tmp/runs/"
    "stage11d5b_v2_stable_fully_trained_rtdetr_l/"
    "training/seed_44/Stable-FullyTrained-RTDETR-L/weights/best.pt"
)

DEFAULT_FIXED201 = (
    "/root/autodl-tmp/runs/"
    "stage9b2b_matched_seed_system_ablation_evaluation_v2/"
    "fixed_system_test_manifest.csv"
)

DEFAULT_OUT = (
    "/root/autodl-tmp/runs/"
    "paper_real_heatmap_candidates_seed44"
)


# ============================================================
# Constants
# ============================================================

CLASS_ORDER = ["broken", "foreign", "bird"]

NUMERIC_GT_MAP = {
    0: "broken",
    1: "foreign",
    2: "bird",
    3: "normal",
}


# ============================================================
# Basic utilities
# ============================================================

def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def normalize_label(value) -> Optional[str]:
    if value is None:
        return None

    # numeric GT
    try:
        if isinstance(value, (int, np.integer)):
            return NUMERIC_GT_MAP.get(int(value))
        if isinstance(value, float) and float(value).is_integer():
            return NUMERIC_GT_MAP.get(int(value))
    except Exception:
        pass

    s = str(value).strip().lower()
    s = s.replace("-", "_").replace(" ", "_")

    if s in {"0", "0.0"}:
        return "broken"
    if s in {"1", "1.0"}:
        return "foreign"
    if s in {"2", "2.0"}:
        return "bird"
    if s in {"3", "3.0"}:
        return "normal"

    if "broken" in s or "strand" in s:
        return "broken"
    if "foreign" in s:
        return "foreign"
    if "bird" in s or "nest" in s:
        return "bird"
    if "normal" in s or "negative" in s or "background" in s:
        return "normal"

    return None


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def write_rgb(path: Path, image_rgb: np.ndarray) -> None:
    ensure_dir(path.parent)
    cv2.imwrite(
        str(path),
        cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
    )


# ============================================================
# Load real fixed201 images
# ============================================================

def load_fixed201(
    manifest_path: Path,
) -> Dict[str, List[Path]]:

    df = pd.read_csv(require_file(manifest_path))

    path_col = None
    for col in [
        "image_path",
        "img_path",
        "image",
        "path",
    ]:
        if col in df.columns:
            path_col = col
            break

    if path_col is None:
        raise RuntimeError(
            f"Cannot identify image-path column. "
            f"Columns={list(df.columns)}"
        )

    label_col = None
    for col in [
        "gt_name",
        "gt",
        "type",
        "label",
        "class_name",
        "target",
    ]:
        if col in df.columns:
            label_col = col
            break

    if label_col is None:
        raise RuntimeError(
            f"Cannot identify GT column. "
            f"Columns={list(df.columns)}"
        )

    df = df.copy()
    df["_label"] = df[label_col].map(normalize_label)

    buckets: Dict[str, List[Path]] = {
        "broken": [],
        "foreign": [],
        "bird": [],
    }

    for _, row in df.iterrows():
        label = row["_label"]

        if label not in buckets:
            continue

        image_path = Path(str(row[path_col]))

        if image_path.is_file():
            buckets[label].append(image_path.resolve())

    print("\nFixed201 candidate counts:")
    for cls in CLASS_ORDER:
        print(f"  {cls:8s}: {len(buckets[cls])}")

    for cls in CLASS_ORDER:
        if len(buckets[cls]) == 0:
            raise RuntimeError(
                f"No valid {cls} images found in fixed201 manifest."
            )

    return buckets


def make_candidate_sets(
    buckets: Dict[str, List[Path]],
    n_sets: int,
    seed: int,
) -> List[Dict[str, Path]]:

    rng = random.Random(seed)

    shuffled = {}
    for cls in CLASS_ORDER:
        arr = list(buckets[cls])
        rng.shuffle(arr)
        shuffled[cls] = arr

    result = []

    for i in range(n_sets):
        result.append(
            {
                cls: shuffled[cls][
                    i % len(shuffled[cls])
                ]
                for cls in CLASS_ORDER
            }
        )

    return result


# ============================================================
# Model / feature hook
# ============================================================

@dataclass
class ModelSpec:
    name: str
    weight: Path
    backend: str
    imgsz: int


def first_4d_tensor(output):
    """
    Recursively find a 4-D feature tensor in module output.
    """
    if isinstance(output, torch.Tensor):
        if output.ndim == 4:
            return output
        return None

    if isinstance(output, (list, tuple)):
        for item in output:
            t = first_4d_tensor(item)
            if t is not None:
                return t

    if isinstance(output, dict):
        for item in output.values():
            t = first_4d_tensor(item)
            if t is not None:
                return t

    return None


def preprocess_image(
    image_rgb: np.ndarray,
    imgsz: int,
    device: str,
) -> torch.Tensor:
    """
    Simple square resize for feature-response visualization.
    """
    resized = cv2.resize(
        image_rgb,
        (imgsz, imgsz),
        interpolation=cv2.INTER_LINEAR,
    )

    x = resized.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))
    x = np.ascontiguousarray(x)

    tensor = torch.from_numpy(x).unsqueeze(0)
    tensor = tensor.to(device)

    return tensor


class FeatureResponseModel:

    def __init__(
        self,
        spec: ModelSpec,
        device: str,
    ):
        self.spec = spec
        self.device = device

        print(
            f"\nLoading {spec.name}\n"
            f"  weight: {spec.weight}"
        )

        require_file(spec.weight)

        if spec.backend == "rtdetr":
            self.wrapper = RTDETR(
                str(spec.weight)
            )
        else:
            self.wrapper = YOLO(
                str(spec.weight)
            )

        self.net = self.wrapper.model
        self.net.to(device)
        self.net.eval()

        self.target_layer = None
        self.target_layer_name = None
        self.target_shape = None

    def find_target_layer(
        self,
        sample_image: Path,
    ) -> None:

        image_rgb = read_rgb(sample_image)

        x = preprocess_image(
            image_rgb,
            self.spec.imgsz,
            self.device,
        )

        candidates = []
        hooks = []

        # leaf modules only
        leaf_modules = [
            (name, module)
            for name, module in self.net.named_modules()
            if len(list(module.children())) == 0
        ]

        def build_hook(
            name,
            module,
        ):
            def _hook(
                _module,
                _inputs,
                output,
            ):
                tensor = first_4d_tensor(
                    output
                )

                if tensor is None:
                    return

                h, w = (
                    int(tensor.shape[-2]),
                    int(tensor.shape[-1]),
                )

                # Avoid tiny / unusable tensors.
                if h < 4 or w < 4:
                    return

                candidates.append(
                    (
                        name,
                        module,
                        tuple(
                            int(v)
                            for v in tensor.shape
                        ),
                    )
                )

            return _hook

        for name, module in leaf_modules:
            hooks.append(
                module.register_forward_hook(
                    build_hook(
                        name,
                        module,
                    )
                )
            )

        with torch.no_grad():
            _ = self.net(x)

        for handle in hooks:
            handle.remove()

        if not candidates:
            raise RuntimeError(
                f"{self.spec.name}: "
                "No valid 4-D feature layer found."
            )

        # Prefer a late deep layer, but avoid the very last possible
        # low-level prediction conv when possible.
        # Search backward for spatial size >= 8x8.
        chosen = None

        for item in reversed(candidates):
            shape = item[2]

            if (
                shape[-2] >= 8
                and shape[-1] >= 8
            ):
                chosen = item
                break

        if chosen is None:
            chosen = candidates[-1]

        (
            self.target_layer_name,
            self.target_layer,
            self.target_shape,
        ) = chosen

        print(
            f"  target layer: "
            f"{self.target_layer_name}"
        )
        print(
            f"  feature shape: "
            f"{self.target_shape}"
        )

        clear_cuda()

    def get_activation(
        self,
        image_path: Path,
    ) -> torch.Tensor:

        if self.target_layer is None:
            self.find_target_layer(
                image_path
            )

        image_rgb = read_rgb(
            image_path
        )

        x = preprocess_image(
            image_rgb,
            self.spec.imgsz,
            self.device,
        )

        store = {}

        def hook(
            _module,
            _inputs,
            output,
        ):
            tensor = first_4d_tensor(
                output
            )

            if tensor is None:
                raise RuntimeError(
                    f"{self.spec.name}: "
                    "Target-layer output is "
                    "not a 4-D tensor."
                )

            store["activation"] = (
                tensor.detach()
            )

        handle = (
            self.target_layer
            .register_forward_hook(
                hook
            )
        )

        with torch.no_grad():
            _ = self.net(x)

        handle.remove()

        if "activation" not in store:
            raise RuntimeError(
                f"{self.spec.name}: "
                "Failed to capture activation."
            )

        return store["activation"]

    def make_heatmap(
        self,
        image_path: Path,
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
    ]:

        image_rgb = read_rgb(
            image_path
        )

        activation = self.get_activation(
            image_path
        )

        # [1,C,H,W] -> [C,H,W]
        fmap = (
            activation[0]
            .float()
            .cpu()
        )

        # Positive feature energy.
        fmap = torch.relu(
            fmap
        )

        # Channel-average deep response.
        heat = (
            fmap.mean(dim=0)
            .numpy()
            .astype(np.float32)
        )

        if heat.max() > heat.min():
            heat = (
                heat - heat.min()
            ) / (
                heat.max()
                - heat.min()
                + 1e-12
            )
        else:
            heat = np.zeros_like(
                heat,
                dtype=np.float32,
            )

        h, w = image_rgb.shape[:2]

        heat = cv2.resize(
            heat,
            (w, h),
            interpolation=cv2.INTER_CUBIC,
        )

        # Mild smoothing for readable visualization.
        heat = cv2.GaussianBlur(
            heat,
            (0, 0),
            sigmaX=5,
            sigmaY=5,
        )

        if heat.max() > heat.min():
            heat = (
                heat - heat.min()
            ) / (
                heat.max()
                - heat.min()
                + 1e-12
            )

        heat = np.clip(
            heat,
            0.0,
            1.0,
        )

        return (
            image_rgb,
            heat,
        )


# ============================================================
# Heatmap overlay
# ============================================================

def overlay_heatmap(
    image_rgb: np.ndarray,
    heat: np.ndarray,
    alpha: float,
) -> np.ndarray:

    heat_u8 = np.uint8(
        heat * 255.0
    )

    color_bgr = cv2.applyColorMap(
        heat_u8,
        cv2.COLORMAP_JET,
    )

    color_rgb = cv2.cvtColor(
        color_bgr,
        cv2.COLOR_BGR2RGB,
    )

    output = (
        image_rgb.astype(np.float32)
        * (1.0 - alpha)
        + color_rgb.astype(np.float32)
        * alpha
    )

    return np.clip(
        output,
        0,
        255,
    ).astype(np.uint8)


# ============================================================
# Render one candidate set
# ============================================================

def render_comparison_set(
    set_id: int,
    images: Dict[str, Path],
    models: Dict[str, FeatureResponseModel],
    output_root: Path,
    alpha: float,
) -> Path:

    set_dir = (
        output_root
        / f"set_{set_id:02d}"
    )

    ensure_dir(set_dir)

    row_info = [
        (
            "broken",
            "Case 1\nBroken Strand",
        ),
        (
            "foreign",
            "Case 2\nForeign Object",
        ),
        (
            "bird",
            "Case 3\nBird Nest",
        ),
    ]

    col_names = [
        "Proposed",
        "YOLOv8m",
        "YOLO11m",
        "RT-DETR-L",
    ]

    overlays = {}

    for cls, _ in row_info:

        image_path = images[cls]

        original = read_rgb(
            image_path
        )

        original_name = (
            set_dir
            / f"{cls}_original.png"
        )

        write_rgb(
            original_name,
            original,
        )

        overlays[cls] = {}

        for model_name in col_names:

            # Proposed uses heterogeneous experts.
            if model_name == "Proposed":
                if cls == "broken":
                    model = models[
                        "Proposed-Seg"
                    ]
                else:
                    model = models[
                        "Proposed-Det"
                    ]
            else:
                model = models[
                    model_name
                ]

            (
                image_rgb,
                heat,
            ) = model.make_heatmap(
                image_path
            )

            overlay = overlay_heatmap(
                image_rgb,
                heat,
                alpha=alpha,
            )

            overlays[cls][
                model_name
            ] = overlay

            safe_name = (
                model_name
                .replace("/", "_")
                .replace(" ", "_")
            )

            overlay_path = (
                set_dir
                / (
                    f"{cls}_"
                    f"{safe_name}_heatmap.png"
                )
            )

            write_rgb(
                overlay_path,
                overlay,
            )

            # Save raw normalized heatmap too.
            raw_heat_path = (
                set_dir
                / (
                    f"{cls}_"
                    f"{safe_name}_heat_raw.png"
                )
            )

            cv2.imwrite(
                str(raw_heat_path),
                np.uint8(
                    heat * 255.0
                ),
            )

    # 3 x 4 paper-style panel.
    fig, axes = plt.subplots(
        3,
        4,
        figsize=(14, 9.5),
        dpi=220,
    )

    plt.subplots_adjust(
        left=0.12,
        right=0.99,
        top=0.91,
        bottom=0.07,
        wspace=0.025,
        hspace=0.08,
    )

    for r, (
        cls,
        row_title,
    ) in enumerate(row_info):

        for c, model_name in enumerate(
            col_names
        ):

            ax = axes[r, c]

            ax.imshow(
                overlays[cls][
                    model_name
                ]
            )

            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_visible(
                    False
                )

            if r == 0:
                ax.set_title(
                    model_name,
                    fontsize=14,
                    fontweight="bold",
                    pad=8,
                )

            if c == 0:
                ax.set_ylabel(
                    row_title,
                    fontsize=13,
                    fontweight="bold",
                    rotation=0,
                    labelpad=58,
                    va="center",
                )

    fig.suptitle(
        (
            "Qualitative Comparison of "
            "Real Model Response Heatmaps "
            f"(Set {set_id:02d})"
        ),
        fontsize=16,
        fontweight="bold",
    )

    panel_path = (
        set_dir
        / f"heatmap_panel_set_{set_id:02d}.png"
    )

    fig.savefig(
        panel_path,
        bbox_inches="tight",
    )

    plt.close(fig)

    return panel_path


# ============================================================
# Contact sheet
# ============================================================

def make_contact_sheet(
    panel_paths: List[Path],
    output_path: Path,
) -> None:

    if not panel_paths:
        return

    images = [
        read_rgb(p)
        for p in panel_paths
    ]

    thumb_height = 300

    thumbs = []

    for image in images:

        h, w = image.shape[:2]

        new_w = max(
            1,
            int(
                round(
                    w
                    * thumb_height
                    / h
                )
            ),
        )

        thumb = cv2.resize(
            image,
            (
                new_w,
                thumb_height,
            ),
            interpolation=cv2.INTER_AREA,
        )

        thumbs.append(
            thumb
        )

    cols = 2
    rows = math.ceil(
        len(thumbs)
        / cols
    )

    gap = 24

    cell_w = max(
        x.shape[1]
        for x in thumbs
    )

    cell_h = thumb_height

    canvas_h = (
        gap
        + rows
        * (
            cell_h
            + gap
        )
    )

    canvas_w = (
        gap
        + cols
        * (
            cell_w
            + gap
        )
    )

    canvas = np.full(
        (
            canvas_h,
            canvas_w,
            3,
        ),
        255,
        dtype=np.uint8,
    )

    for i, image in enumerate(
        thumbs
    ):

        row = i // cols
        col = i % cols

        y = (
            gap
            + row
            * (
                cell_h
                + gap
            )
        )

        x = (
            gap
            + col
            * (
                cell_w
                + gap
            )
        )

        h, w = image.shape[:2]

        canvas[
            y : y + h,
            x : x + w,
        ] = image

    write_rgb(
        output_path,
        canvas,
    )


# ============================================================
# CLI
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fixed201",
        type=str,
        default=DEFAULT_FIXED201,
    )

    parser.add_argument(
        "--outdir",
        type=str,
        default=DEFAULT_OUT,
    )

    parser.add_argument(
        "--n_sets",
        type=int,
        default=8,
        help=(
            "Number of candidate image sets. "
            "Recommended: 6-10."
        ),
    )

    parser.add_argument(
        "--sample_seed",
        type=int,
        default=20260831,
    )

    parser.add_argument(
        "--device",
        type=str,
        default=(
            "cuda:0"
            if torch.cuda.is_available()
            else "cpu"
        ),
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.45,
    )

    parser.add_argument(
        "--a4_seg",
        type=str,
        default=DEFAULT_A4_SEG,
    )

    parser.add_argument(
        "--a4_det",
        type=str,
        default=DEFAULT_A4_DET,
    )

    parser.add_argument(
        "--y8",
        type=str,
        default=DEFAULT_Y8,
    )

    parser.add_argument(
        "--y11",
        type=str,
        default=DEFAULT_Y11,
    )

    parser.add_argument(
        "--rtdetr",
        type=str,
        default=DEFAULT_RTD,
    )

    return parser.parse_args()


# ============================================================
# Main
# ============================================================

def main():

    args = parse_args()

    outdir = Path(
        args.outdir
    )

    ensure_dir(
        outdir
    )

    print(
        "=" * 110
    )
    print(
        "REAL MODEL RESPONSE HEATMAP "
        "CANDIDATE GENERATOR"
    )
    print(
        "=" * 110
    )
    print(
        "No fake heatmaps. "
        "Real image + real weights "
        "+ real internal activations."
    )
    print(
        f"device      : {args.device}"
    )
    print(
        f"candidate sets: {args.n_sets}"
    )
    print(
        f"output      : {outdir}"
    )

    buckets = load_fixed201(
        Path(
            args.fixed201
        )
    )

    candidate_sets = make_candidate_sets(
        buckets,
        n_sets=args.n_sets,
        seed=args.sample_seed,
    )

    # Save selected source images.
    manifest_rows = []

    for i, case_set in enumerate(
        candidate_sets,
        start=1,
    ):
        for cls in CLASS_ORDER:
            manifest_rows.append(
                {
                    "set_id": i,
                    "class_name": cls,
                    "image_path": str(
                        case_set[cls]
                    ),
                }
            )

    pd.DataFrame(
        manifest_rows
    ).to_csv(
        outdir
        / "selected_real_image_manifest.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Load all real models.
    models = {
        "Proposed-Seg":
            FeatureResponseModel(
                ModelSpec(
                    name="Proposed-Seg",
                    weight=Path(
                        args.a4_seg
                    ),
                    backend="yolo",
                    imgsz=640,
                ),
                device=args.device,
            ),

        "Proposed-Det":
            FeatureResponseModel(
                ModelSpec(
                    name="Proposed-Det",
                    weight=Path(
                        args.a4_det
                    ),
                    backend="yolo",
                    imgsz=960,
                ),
                device=args.device,
            ),

        "YOLOv8m":
            FeatureResponseModel(
                ModelSpec(
                    name="YOLOv8m",
                    weight=Path(
                        args.y8
                    ),
                    backend="yolo",
                    imgsz=960,
                ),
                device=args.device,
            ),

        "YOLO11m":
            FeatureResponseModel(
                ModelSpec(
                    name="YOLO11m",
                    weight=Path(
                        args.y11
                    ),
                    backend="yolo",
                    imgsz=960,
                ),
                device=args.device,
            ),

        "RT-DETR-L":
            FeatureResponseModel(
                ModelSpec(
                    name="RT-DETR-L",
                    weight=Path(
                        args.rtdetr
                    ),
                    backend="rtdetr",
                    imgsz=960,
                ),
                device=args.device,
            ),
    }

    # Use first chosen samples to lock target layers.
    first_set = candidate_sets[0]

    models[
        "Proposed-Seg"
    ].find_target_layer(
        first_set["broken"]
    )

    models[
        "Proposed-Det"
    ].find_target_layer(
        first_set["foreign"]
    )

    models[
        "YOLOv8m"
    ].find_target_layer(
        first_set["broken"]
    )

    models[
        "YOLO11m"
    ].find_target_layer(
        first_set["broken"]
    )

    models[
        "RT-DETR-L"
    ].find_target_layer(
        first_set["broken"]
    )

    panel_paths = []

    for set_id, images in enumerate(
        candidate_sets,
        start=1,
    ):

        print(
            "\n"
            + "=" * 110
        )
        print(
            f"Generating set "
            f"{set_id:02d}/"
            f"{len(candidate_sets):02d}"
        )
        print(
            "=" * 110
        )

        for cls in CLASS_ORDER:
            print(
                f"{cls:8s}: "
                f"{images[cls]}"
            )

        panel_path = render_comparison_set(
            set_id=set_id,
            images=images,
            models=models,
            output_root=outdir,
            alpha=args.alpha,
        )

        panel_paths.append(
            panel_path
        )

        print(
            f"Saved: {panel_path}"
        )

        clear_cuda()

    contact_path = (
        outdir
        / "ALL_CANDIDATE_SETS_CONTACT_SHEET.png"
    )

    make_contact_sheet(
        panel_paths,
        contact_path,
    )

    layer_info = {
        name: {
            "layer_name":
                model.target_layer_name,
            "feature_shape":
                model.target_shape,
        }
        for name, model in models.items()
    }

    (
        outdir
        / "selected_feature_layers.json"
    ).write_text(
        json.dumps(
            layer_info,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n"
        + "=" * 110
    )
    print(
        "DONE"
    )
    print(
        "=" * 110
    )
    print(
        "Candidate panels:"
    )
    for path in panel_paths:
        print(
            " ",
            path,
        )

    print(
        "\nContact sheet:"
    )
    print(
        " ",
        contact_path,
    )

    print(
        "\nSource manifest:"
    )
    print(
        " ",
        outdir
        / "selected_real_image_manifest.csv"
    )

    print(
        "\nFeature-layer audit:"
    )
    print(
        " ",
        outdir
        / "selected_feature_layers.json"
    )


if __name__ == "__main__":
    main()
