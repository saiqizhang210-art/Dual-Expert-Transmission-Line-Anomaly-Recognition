#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
V2 - Class-related multiscale Grad-CAM for real transmission-line anomaly models.

Key changes vs V1
-----------------
1. NO arbitrary "last valid 4D layer".
2. Hooks the INPUT FEATURES of each model's final prediction head.
   These are the high-level multiscale features immediately before the head.
3. Uses target-class gradients to form Grad-CAM:
       Broken -> broken class
       Foreign -> foreign class
       Bird -> bird/nest class
4. Aggregates multiscale CAMs after resizing.
5. Uses letterbox preprocessing and removes padding before overlay.
6. Default test: only Set 04 and Set 08 from the previous candidate manifest.
7. Saves source images, individual heatmaps, panels, score/CAM audit CSV.

This produces REAL, class-related response maps from real trained models.
For paper wording, recommend:
    "class-related deep feature-response heatmap"
or
    "multiscale Grad-CAM visualization"

Default formal seed44 models:
- Proposed:
    Broken -> YOLOv8s-Seg expert
    Foreign/Bird -> YOLOv8m detection expert
- unified YOLOv8m
- YOLO11m-180
- RT-DETR-L-120
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO, RTDETR


# ============================================================
# Default paths
# ============================================================

DEFAULT_PREVIOUS_ROOT = Path(
    "/root/autodl-tmp/runs/paper_real_heatmap_candidates_seed44"
)

DEFAULT_SOURCE_MANIFEST = (
    DEFAULT_PREVIOUS_ROOT / "selected_real_image_manifest.csv"
)

DEFAULT_OUT = Path(
    "/root/autodl-tmp/runs/paper_real_heatmap_gradcam_v2_seed44"
)

DEFAULT_A4_SEG = Path(
    "/root/autodl-tmp/runs/"
    "stage7c_3seed_leakage_free_v3/"
    "seed_44/seg_training/seg_seed44/weights/best.pt"
)

DEFAULT_A4_DET = Path(
    "/root/autodl-tmp/runs/"
    "stage9b2a_matched_seed_pre_hn_baseline_training_v2/"
    "seed_44/det_training/baseline_det_seed44/weights/best.pt"
)

DEFAULT_Y8 = Path(
    "/root/autodl-tmp/runs/"
    "stage11d1e_fully_trained_unified_baselines/"
    "training/FullyTrained-YOLOv8m/seed_44/"
    "FullyTrained-YOLOv8m/weights/best.pt"
)

DEFAULT_Y11 = Path(
    "/root/autodl-tmp/runs/"
    "stage11d5c_yolo11m_180ep_clean_rerun/"
    "training/seed_44/FullyTrained-YOLO11m/weights/best.pt"
)

DEFAULT_RTD = Path(
    "/root/autodl-tmp/runs/"
    "stage11d5b_v2_stable_fully_trained_rtdetr_l/"
    "training/seed_44/Stable-FullyTrained-RTDETR-L/weights/best.pt"
)

CLASS_ORDER = ["broken", "foreign", "bird"]


# ============================================================
# Utilities
# ============================================================

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path}")
    return path


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def read_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_rgb(path: Path, img_rgb: np.ndarray) -> None:
    ensure_dir(path.parent)
    cv2.imwrite(str(path), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def normalize_name(x: Any) -> str:
    s = str(x).lower().strip()
    s = s.replace("-", " ").replace("_", " ")
    return " ".join(s.split())


# ============================================================
# Load chosen real image sets from V1 manifest
# ============================================================

def parse_set_ids(text: str, available: Sequence[int]) -> List[int]:
    text = text.strip().lower()

    if text == "all":
        return sorted(set(int(x) for x in available))

    out = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))

    unknown = sorted(set(out) - set(available))
    if unknown:
        raise ValueError(f"Requested set IDs not in manifest: {unknown}")

    return out


def load_selected_sets(
    manifest_path: Path,
    sets_text: str,
) -> Dict[int, Dict[str, Path]]:

    df = pd.read_csv(require_file(manifest_path))

    required = {"set_id", "class_name", "image_path"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(
            f"Manifest missing columns {sorted(missing)}; "
            f"columns={list(df.columns)}"
        )

    available = sorted(df["set_id"].astype(int).unique().tolist())
    chosen_ids = parse_set_ids(sets_text, available)

    result: Dict[int, Dict[str, Path]] = {}

    for sid in chosen_ids:
        sdf = df[df["set_id"].astype(int) == sid]

        items: Dict[str, Path] = {}

        for _, row in sdf.iterrows():
            cls = str(row["class_name"]).strip().lower()
            p = Path(str(row["image_path"]))

            if cls in CLASS_ORDER and p.is_file():
                items[cls] = p.resolve()

        missing_cls = [c for c in CLASS_ORDER if c not in items]
        if missing_cls:
            raise RuntimeError(
                f"Set {sid} missing classes: {missing_cls}"
            )

        result[sid] = items

    return result


# ============================================================
# Letterbox preprocessing
# ============================================================

@dataclass
class LetterboxMeta:
    orig_h: int
    orig_w: int
    input_h: int
    input_w: int
    resized_h: int
    resized_w: int
    pad_left: int
    pad_top: int


def letterbox_rgb(
    image_rgb: np.ndarray,
    imgsz: int,
    device: str,
) -> Tuple[torch.Tensor, LetterboxMeta]:

    orig_h, orig_w = image_rgb.shape[:2]

    scale = min(imgsz / orig_w, imgsz / orig_h)

    resized_w = int(round(orig_w * scale))
    resized_h = int(round(orig_h * scale))

    resized = cv2.resize(
        image_rgb,
        (resized_w, resized_h),
        interpolation=cv2.INTER_LINEAR,
    )

    canvas = np.full(
        (imgsz, imgsz, 3),
        114,
        dtype=np.uint8,
    )

    pad_left = (imgsz - resized_w) // 2
    pad_top = (imgsz - resized_h) // 2

    canvas[
        pad_top:pad_top + resized_h,
        pad_left:pad_left + resized_w,
    ] = resized

    x = canvas.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))
    x = np.ascontiguousarray(x)

    tensor = torch.from_numpy(x).unsqueeze(0).to(device)

    meta = LetterboxMeta(
        orig_h=orig_h,
        orig_w=orig_w,
        input_h=imgsz,
        input_w=imgsz,
        resized_h=resized_h,
        resized_w=resized_w,
        pad_left=pad_left,
        pad_top=pad_top,
    )

    return tensor, meta


def unletterbox_cam(
    cam_square: np.ndarray,
    meta: LetterboxMeta,
) -> np.ndarray:

    x0 = meta.pad_left
    y0 = meta.pad_top
    x1 = x0 + meta.resized_w
    y1 = y0 + meta.resized_h

    crop = cam_square[y0:y1, x0:x1]

    crop = cv2.resize(
        crop,
        (meta.orig_w, meta.orig_h),
        interpolation=cv2.INTER_CUBIC,
    )

    return crop


# ============================================================
# Recursive tensor helpers
# ============================================================

def collect_4d_tensors(obj: Any) -> List[torch.Tensor]:
    out: List[torch.Tensor] = []

    if isinstance(obj, torch.Tensor):
        if obj.ndim == 4:
            out.append(obj)

    elif isinstance(obj, (list, tuple)):
        for item in obj:
            out.extend(collect_4d_tensors(item))

    elif isinstance(obj, dict):
        for item in obj.values():
            out.extend(collect_4d_tensors(item))

    return out


def collect_3d_tensors(obj: Any) -> List[torch.Tensor]:
    out: List[torch.Tensor] = []

    if isinstance(obj, torch.Tensor):
        if obj.ndim == 3:
            out.append(obj)

    elif isinstance(obj, (list, tuple)):
        for item in obj:
            out.extend(collect_3d_tensors(item))

    elif isinstance(obj, dict):
        for item in obj.values():
            out.extend(collect_3d_tensors(item))

    return out


# ============================================================
# Model specification
# ============================================================

@dataclass
class ModelSpec:
    key: str
    display_name: str
    weight: Path
    backend: str
    imgsz: int
    fallback_class_index: Dict[str, int]


# ============================================================
# Class-related multiscale Grad-CAM
# ============================================================

class MultiscaleHeadInputGradCAM:

    def __init__(
        self,
        spec: ModelSpec,
        device: str,
        percentile: float = 99.0,
        gamma: float = 0.85,
    ):
        self.spec = spec
        self.device = device
        self.percentile = percentile
        self.gamma = gamma

        require_file(spec.weight)

        print("\n" + "-" * 100)
        print(f"Loading: {spec.display_name}")
        print(f"Weight : {spec.weight}")

        if spec.backend == "rtdetr":
            self.wrapper = RTDETR(str(spec.weight))
        else:
            self.wrapper = YOLO(str(spec.weight))

        self.net = self.wrapper.model
        self.net.to(device)
        self.net.float()
        self.net.eval()

        # Keep gradients enabled for CAM.
        for p in self.net.parameters():
            p.requires_grad_(True)

        self.names = self._normalize_names(self.wrapper.names)

        print(f"Names  : {self.names}")

        self.head = self._get_final_head()
        print(f"Head   : {self.head.__class__.__name__}")

    @staticmethod
    def _normalize_names(names) -> Dict[int, str]:
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        if isinstance(names, (list, tuple)):
            return {i: str(v) for i, v in enumerate(names)}
        return {}

    def _get_final_head(self):
        """
        Ultralytics detection/segmentation/RT-DETR architectures store
        top-level blocks in model.model. The final element is the prediction head.
        """
        core = getattr(self.net, "model", None)

        if core is None:
            raise RuntimeError(
                f"{self.spec.display_name}: cannot locate top-level model blocks."
            )

        try:
            return core[-1]
        except Exception as e:
            raise RuntimeError(
                f"{self.spec.display_name}: cannot access final prediction head."
            ) from e

    def class_index(self, target_class: str) -> int:
        aliases = {
            "broken": ["broken", "strand", "defect"],
            "foreign": ["foreign", "object", "debris"],
            "bird": ["bird", "nest"],
        }

        terms = aliases[target_class]

        # Exact semantic match from model.names.
        for idx, name in self.names.items():
            n = normalize_name(name)
            if any(term in n for term in terms):
                return int(idx)

        # Formal known fallback.
        if target_class in self.spec.fallback_class_index:
            idx = int(self.spec.fallback_class_index[target_class])

            print(
                f"[WARN] {self.spec.display_name}: "
                f"could not map '{target_class}' from names={self.names}; "
                f"fallback class index={idx}"
            )
            return idx

        raise RuntimeError(
            f"{self.spec.display_name}: cannot resolve target class "
            f"'{target_class}' from names={self.names}"
        )

    def _prediction_tensor_and_orientation(
        self,
        output: Any,
        nc: int,
    ) -> Tuple[torch.Tensor, str]:

        candidates = collect_3d_tensors(output)

        if not candidates:
            raise RuntimeError(
                f"{self.spec.display_name}: no 3-D prediction tensor found."
            )

        ranked = []

        for t in candidates:
            if int(t.shape[0]) != 1:
                continue

            s1 = int(t.shape[1])
            s2 = int(t.shape[2])

            # channels-first: [B, C, N]
            if s1 >= 4 + nc and s2 >= 5:
                # prefer plausible channel count and many candidates
                penalty = abs(s1 - (4 + nc))
                ranked.append(
                    (penalty, -s2, t, "BCN")
                )

            # candidates-first: [B, N, C]
            if s2 >= 4 + nc and s1 >= 5:
                penalty = abs(s2 - (4 + nc))
                ranked.append(
                    (penalty, -s1, t, "BNC")
                )

        if not ranked:
            shapes = [tuple(int(v) for v in t.shape) for t in candidates]
            raise RuntimeError(
                f"{self.spec.display_name}: no plausible prediction tensor. "
                f"3-D shapes={shapes}, nc={nc}"
            )

        ranked.sort(key=lambda x: (x[0], x[1]))

        _, _, tensor, orientation = ranked[0]
        return tensor, orientation

    def _target_objective(
        self,
        output: Any,
        target_class: str,
    ) -> Tuple[torch.Tensor, float, Tuple[int, ...], str]:

        class_idx = self.class_index(target_class)
        nc = max(len(self.names), max(self.spec.fallback_class_index.values(), default=-1) + 1)

        pred, orientation = self._prediction_tensor_and_orientation(
            output,
            nc=nc,
        )

        if orientation == "BCN":
            # [B, C, N]
            channel_count = int(pred.shape[1])

            if 4 + class_idx >= channel_count:
                raise RuntimeError(
                    f"{self.spec.display_name}: class channel out of range. "
                    f"pred={tuple(pred.shape)}, class_idx={class_idx}"
                )

            scores = pred[0, 4 + class_idx, :]

        else:
            # [B, N, C]
            channel_count = int(pred.shape[2])

            if 4 + class_idx >= channel_count:
                raise RuntimeError(
                    f"{self.spec.display_name}: class channel out of range. "
                    f"pred={tuple(pred.shape)}, class_idx={class_idx}"
                )

            scores = pred[0, :, 4 + class_idx]

        scores = scores.reshape(-1)

        # Use top-k mean rather than a single max location.
        # This tends to make Grad-CAM smoother and more stable.
        k = min(5, int(scores.numel()))
        topk = torch.topk(scores, k=k).values

        objective = topk.mean()

        score_for_log = float(topk.max().detach().cpu())

        return (
            objective,
            score_for_log,
            tuple(int(v) for v in pred.shape),
            orientation,
        )

    @staticmethod
    def _cam_from_feature(feature: torch.Tensor) -> Optional[np.ndarray]:
        if feature.grad is None:
            return None

        act = feature
        grad = feature.grad

        # [1,C,H,W]
        weights = grad.mean(dim=(2, 3), keepdim=True)

        cam = torch.relu(
            (weights * act).sum(dim=1)
        )[0]

        cam = cam.detach().float().cpu().numpy()

        if not np.isfinite(cam).all():
            return None

        if float(cam.max()) <= 0:
            return None

        return cam.astype(np.float32)

    def _normalize_cam(
        self,
        cam: np.ndarray,
    ) -> np.ndarray:

        cam = np.maximum(cam, 0.0)

        positive = cam[cam > 0]

        if positive.size == 0:
            return np.zeros_like(cam, dtype=np.float32)

        hi = np.percentile(
            positive,
            self.percentile,
        )

        if hi <= 1e-12:
            hi = float(positive.max())

        cam = np.clip(
            cam / (hi + 1e-12),
            0.0,
            1.0,
        )

        cam = np.power(
            cam,
            self.gamma,
        )

        return cam.astype(np.float32)

    def generate(
        self,
        image_path: Path,
        target_class: str,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:

        image_rgb = read_rgb(image_path)

        x, meta = letterbox_rgb(
            image_rgb,
            imgsz=self.spec.imgsz,
            device=self.device,
        )

        captured: Dict[str, List[torch.Tensor]] = {
            "features": []
        }

        def pre_hook(_module, inputs):
            features = collect_4d_tensors(inputs)

            kept = []

            for f in features:
                if not f.requires_grad:
                    continue

                # Keep meaningful deep feature maps.
                h, w = int(f.shape[-2]), int(f.shape[-1])

                if h < 4 or w < 4:
                    continue

                f.retain_grad()
                kept.append(f)

            captured["features"] = kept

        handle = self.head.register_forward_pre_hook(pre_hook)

        self.net.zero_grad(set_to_none=True)

        with torch.enable_grad():
            output = self.net(x)

            objective, target_score, pred_shape, orientation = (
                self._target_objective(
                    output,
                    target_class=target_class,
                )
            )

            objective.backward()

        handle.remove()

        features = captured["features"]

        if not features:
            raise RuntimeError(
                f"{self.spec.display_name}: no valid multiscale "
                "head-input features captured."
            )

        cams = []
        feature_shapes = []

        for f in features:
            feature_shapes.append(
                tuple(int(v) for v in f.shape)
            )

            cam = self._cam_from_feature(f)

            if cam is None:
                continue

            cam = self._normalize_cam(cam)

            cam_square = cv2.resize(
                cam,
                (meta.input_w, meta.input_h),
                interpolation=cv2.INTER_CUBIC,
            )

            cam_orig = unletterbox_cam(
                cam_square,
                meta,
            )

            cam_orig = self._normalize_cam(
                cam_orig
            )

            cams.append(cam_orig)

        if not cams:
            raise RuntimeError(
                f"{self.spec.display_name}: all captured feature maps "
                "produced empty Grad-CAM."
            )

        # Equal-weight multiscale fusion.
        fused = np.mean(
            np.stack(cams, axis=0),
            axis=0,
        )

        # Smooth only after multiscale fusion.
        sigma = max(
            1.0,
            min(image_rgb.shape[:2]) / 180.0,
        )

        fused = cv2.GaussianBlur(
            fused,
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma,
        )

        fused = self._normalize_cam(
            fused
        )

        high50 = float(
            np.mean(fused >= 0.50)
        )

        high75 = float(
            np.mean(fused >= 0.75)
        )

        audit = {
            "model": self.spec.display_name,
            "target_class": target_class,
            "target_class_index": self.class_index(target_class),
            "target_score": target_score,
            "prediction_shape": str(pred_shape),
            "prediction_orientation": orientation,
            "head_type": self.head.__class__.__name__,
            "n_head_input_features": len(features),
            "used_cam_scales": len(cams),
            "feature_shapes": json.dumps(feature_shapes),
            "cam_area_ge_050": high50,
            "cam_area_ge_075": high75,
        }

        self.net.zero_grad(set_to_none=True)

        return image_rgb, fused, audit


# ============================================================
# Visualization
# ============================================================

def overlay_heatmap(
    image_rgb: np.ndarray,
    cam: np.ndarray,
    alpha: float,
) -> np.ndarray:

    heat_u8 = np.uint8(
        np.clip(cam, 0, 1) * 255.0
    )

    color_bgr = cv2.applyColorMap(
        heat_u8,
        cv2.COLORMAP_JET,
    )

    color_rgb = cv2.cvtColor(
        color_bgr,
        cv2.COLOR_BGR2RGB,
    )

    # Adaptive alpha:
    # weak regions receive less color so the original image remains readable.
    local_alpha = (
        alpha
        * np.clip(
            cam[..., None] * 1.25,
            0.0,
            1.0,
        )
    )

    out = (
        image_rgb.astype(np.float32)
        * (1.0 - local_alpha)
        + color_rgb.astype(np.float32)
        * local_alpha
    )

    return np.clip(
        out,
        0,
        255,
    ).astype(np.uint8)


def save_raw_cam(
    path: Path,
    cam: np.ndarray,
) -> None:

    ensure_dir(path.parent)

    cv2.imwrite(
        str(path),
        np.uint8(
            np.clip(cam, 0, 1) * 255
        ),
    )


def render_one_set(
    set_id: int,
    source_images: Dict[str, Path],
    engines: Dict[str, MultiscaleHeadInputGradCAM],
    outdir: Path,
    alpha: float,
) -> Tuple[Path, List[Dict[str, Any]]]:

    set_dir = outdir / f"set_{set_id:02d}"
    ensure_dir(set_dir)

    rows = [
        ("broken", "Case 1\nBroken Strand"),
        ("foreign", "Case 2\nForeign Object"),
        ("bird", "Case 3\nBird Nest"),
    ]

    columns = [
        "Proposed",
        "YOLOv8m",
        "YOLO11m",
        "RT-DETR-L",
    ]

    outputs: Dict[str, Dict[str, np.ndarray]] = {}
    audit_rows: List[Dict[str, Any]] = []

    for cls, _ in rows:

        image_path = source_images[cls]
        original = read_rgb(image_path)

        write_rgb(
            set_dir / f"{cls}_original.png",
            original,
        )

        outputs[cls] = {}

        for column in columns:

            if column == "Proposed":
                engine_key = (
                    "Proposed-Seg"
                    if cls == "broken"
                    else "Proposed-Det"
                )
            else:
                engine_key = column

            engine = engines[engine_key]

            print(
                f"  [{set_id:02d}] {cls:8s} | {column:10s} "
                f"-> {engine_key}"
            )

            image_rgb, cam, audit = engine.generate(
                image_path=image_path,
                target_class=cls,
            )

            overlay = overlay_heatmap(
                image_rgb,
                cam,
                alpha=alpha,
            )

            outputs[cls][column] = overlay

            base = f"{cls}_{safe_name(column)}"

            write_rgb(
                set_dir / f"{base}_gradcam.png",
                overlay,
            )

            save_raw_cam(
                set_dir / f"{base}_cam_raw.png",
                cam,
            )

            audit.update(
                {
                    "set_id": set_id,
                    "display_column": column,
                    "source_image": str(image_path),
                }
            )

            audit_rows.append(audit)

            clear_cuda()

    fig, axes = plt.subplots(
        3,
        4,
        figsize=(14, 9.4),
        dpi=240,
    )

    plt.subplots_adjust(
        left=0.115,
        right=0.99,
        top=0.90,
        bottom=0.035,
        wspace=0.025,
        hspace=0.08,
    )

    for r, (cls, row_label) in enumerate(rows):
        for c, column in enumerate(columns):

            ax = axes[r, c]

            ax.imshow(outputs[cls][column])

            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_visible(False)

            if r == 0:
                ax.set_title(
                    column,
                    fontsize=14,
                    fontweight="bold",
                    pad=8,
                )

            if c == 0:
                ax.set_ylabel(
                    row_label,
                    rotation=0,
                    fontsize=13,
                    fontweight="bold",
                    labelpad=58,
                    va="center",
                )

    fig.suptitle(
        f"Class-related Multiscale Grad-CAM Comparison (Set {set_id:02d})",
        fontsize=16,
        fontweight="bold",
    )

    panel_path = (
        set_dir
        / f"gradcam_panel_set_{set_id:02d}.png"
    )

    fig.savefig(
        panel_path,
        bbox_inches="tight",
    )

    plt.close(fig)

    return panel_path, audit_rows


def make_contact_sheet(
    panel_paths: List[Path],
    out_path: Path,
) -> None:

    if not panel_paths:
        return

    images = [read_rgb(p) for p in panel_paths]

    thumb_h = 420
    gap = 28

    thumbs = []

    for img in images:
        h, w = img.shape[:2]
        new_w = int(round(w * thumb_h / h))

        thumbs.append(
            cv2.resize(
                img,
                (new_w, thumb_h),
                interpolation=cv2.INTER_AREA,
            )
        )

    cols = 2
    rows = math.ceil(len(thumbs) / cols)
    cell_w = max(x.shape[1] for x in thumbs)

    canvas = np.full(
        (
            gap + rows * (thumb_h + gap),
            gap + cols * (cell_w + gap),
            3,
        ),
        255,
        dtype=np.uint8,
    )

    for i, img in enumerate(thumbs):
        rr = i // cols
        cc = i % cols

        y0 = gap + rr * (thumb_h + gap)
        x0 = gap + cc * (cell_w + gap)

        h, w = img.shape[:2]

        canvas[y0:y0+h, x0:x0+w] = img

    write_rgb(out_path, canvas)


# ============================================================
# Main
# ============================================================

def parse_args():

    p = argparse.ArgumentParser(
        description="V2 class-related multiscale Grad-CAM comparison"
    )

    p.add_argument(
        "--source_manifest",
        type=str,
        default=str(DEFAULT_SOURCE_MANIFEST),
    )

    p.add_argument(
        "--sets",
        type=str,
        default="4,8",
        help="Default test is Set 04 and Set 08. Use 'all' after validation.",
    )

    p.add_argument(
        "--outdir",
        type=str,
        default=str(DEFAULT_OUT),
    )

    p.add_argument(
        "--device",
        type=str,
        default=("cuda:0" if torch.cuda.is_available() else "cpu"),
    )

    p.add_argument(
        "--alpha",
        type=float,
        default=0.52,
    )

    p.add_argument(
        "--percentile",
        type=float,
        default=99.0,
        help="CAM percentile normalization. Try 98.5-99.5.",
    )

    p.add_argument(
        "--gamma",
        type=float,
        default=0.85,
        help="CAM gamma. <1 slightly expands readable hot regions.",
    )

    p.add_argument(
        "--a4_seg",
        type=str,
        default=str(DEFAULT_A4_SEG),
    )

    p.add_argument(
        "--a4_det",
        type=str,
        default=str(DEFAULT_A4_DET),
    )

    p.add_argument(
        "--y8",
        type=str,
        default=str(DEFAULT_Y8),
    )

    p.add_argument(
        "--y11",
        type=str,
        default=str(DEFAULT_Y11),
    )

    p.add_argument(
        "--rtdetr",
        type=str,
        default=str(DEFAULT_RTD),
    )

    return p.parse_args()


def main():

    args = parse_args()

    outdir = Path(args.outdir)
    ensure_dir(outdir)

    selected_sets = load_selected_sets(
        Path(args.source_manifest),
        args.sets,
    )

    print("=" * 108)
    print("V2 | CLASS-RELATED MULTISCALE HEAD-INPUT GRAD-CAM")
    print("=" * 108)
    print(f"device          : {args.device}")
    print(f"sets            : {sorted(selected_sets.keys())}")
    print(f"source manifest : {args.source_manifest}")
    print(f"output          : {outdir}")
    print(f"percentile      : {args.percentile}")
    print(f"gamma           : {args.gamma}")
    print(f"alpha           : {args.alpha}")
    print("=" * 108)

    specs = [
        ModelSpec(
            key="Proposed-Seg",
            display_name="Proposed-Seg",
            weight=Path(args.a4_seg),
            backend="yolo",
            imgsz=640,
            fallback_class_index={
                "broken": 0,
            },
        ),

        ModelSpec(
            key="Proposed-Det",
            display_name="Proposed-Det",
            weight=Path(args.a4_det),
            backend="yolo",
            imgsz=960,
            fallback_class_index={
                "foreign": 0,
                "bird": 1,
            },
        ),

        ModelSpec(
            key="YOLOv8m",
            display_name="YOLOv8m",
            weight=Path(args.y8),
            backend="yolo",
            imgsz=960,
            fallback_class_index={
                "broken": 0,
                "foreign": 1,
                "bird": 2,
            },
        ),

        ModelSpec(
            key="YOLO11m",
            display_name="YOLO11m",
            weight=Path(args.y11),
            backend="yolo",
            imgsz=960,
            fallback_class_index={
                "broken": 0,
                "foreign": 1,
                "bird": 2,
            },
        ),

        ModelSpec(
            key="RT-DETR-L",
            display_name="RT-DETR-L",
            weight=Path(args.rtdetr),
            backend="rtdetr",
            imgsz=960,
            fallback_class_index={
                "broken": 0,
                "foreign": 1,
                "bird": 2,
            },
        ),
    ]

    engines: Dict[str, MultiscaleHeadInputGradCAM] = {}

    for spec in specs:
        engines[spec.key] = MultiscaleHeadInputGradCAM(
            spec=spec,
            device=args.device,
            percentile=args.percentile,
            gamma=args.gamma,
        )

    panels = []
    audit_rows = []

    for set_id in sorted(selected_sets.keys()):

        print("\n" + "=" * 108)
        print(f"Generating Set {set_id:02d}")
        print("=" * 108)

        panel, rows = render_one_set(
            set_id=set_id,
            source_images=selected_sets[set_id],
            engines=engines,
            outdir=outdir,
            alpha=args.alpha,
        )

        panels.append(panel)
        audit_rows.extend(rows)

        print(f"Saved panel: {panel}")

    audit_csv = outdir / "gradcam_v2_audit.csv"

    pd.DataFrame(audit_rows).to_csv(
        audit_csv,
        index=False,
        encoding="utf-8-sig",
    )

    contact = outdir / "V2_CONTACT_SHEET.png"

    make_contact_sheet(
        panels,
        contact,
    )

    selected_manifest_rows = []

    for set_id, item in selected_sets.items():
        for cls, pth in item.items():
            selected_manifest_rows.append(
                {
                    "set_id": set_id,
                    "class_name": cls,
                    "image_path": str(pth),
                }
            )

    pd.DataFrame(
        selected_manifest_rows
    ).to_csv(
        outdir / "v2_selected_images.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 108)
    print("DONE")
    print("=" * 108)
    print(f"Contact sheet : {contact}")
    print(f"Audit CSV     : {audit_csv}")
    print(f"Output dir    : {outdir}")
    print()
    print("If Set 04 + Set 08 look good, rerun all eight sets with:")
    print(
        f"python -u {Path(__file__).resolve()} "
        f"--sets all --device {args.device}"
    )


if __name__ == "__main__":
    main()
