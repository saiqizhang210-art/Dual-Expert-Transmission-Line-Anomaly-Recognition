"""Portable entry point for the archived Stage11D6-V3 comparison.
Default mode checks paths and manifest consistency without importing ML libraries.
Explicit --infer runs the historical inference procedure on CUDA, without training.
"""
import argparse
import csv
import importlib.util
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HIST = ROOT / "historical_snapshot"
STAGE = "stage11d6_v3_final_reinference_paired_comparison"
ORIGINAL = HIST / "run_stage11d6_v3_final_reinference_paired_comparison.py"
REFERENCE = HIST / "runs" / STAGE / "all_methods_fixed201_reinference.csv"
FAMILIES = ("Proposed_Seg", "Proposed_Det", "YOLOv8m", "YOLO11m", "RTDETR_L")
SEEDS = (42, 43, 44)
GT = {"0": "broken", "1": "foreign", "2": "bird", "3": "normal"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(path, nonempty=True):
    if not path.is_file() or (nonempty and path.stat().st_size == 0):
        raise ValueError(f"Missing or empty file: {path}")
    return path


def weight(assets, family, seed):
    return require(assets / "weights" / family / f"seed_{seed}" / "best.pt")


def prepare(assets):
    require(ORIGINAL)
    expected = {}
    for row in read_csv(REFERENCE):
        key = row["image_path"]
        value = (row["image_key"], row["gt_name"])
        if key in expected and expected[key] != value:
            raise ValueError(f"Inconsistent archived ground truth: {key}")
        expected[key] = value
    rows = read_csv(assets / "evaluation/manifest.csv")
    if len(rows) != 201 or len(expected) != 201:
        raise ValueError("Expected 201 evaluation images")
    fixed = []
    seen = set()
    for row in rows:
        old = row["image_path"]
        key, label = expected[old]
        if key in seen or GT[row["gt"]] != label:
            raise ValueError(f"Manifest mismatch: {old}")
        seen.add(key)
        image = (assets / row["release_image_path"]).resolve()
        if not image.is_relative_to(assets / "evaluation/images"):
            raise ValueError(f"Invalid evaluation image path: {image}")
        require(image)
        require(assets / "evaluation/labels" / image.with_suffix(".txt").name, False)
        fixed.append(dict(image_key=key, image_path=str(image), gt_name=label))
    counts = Counter(r["gt_name"] for r in fixed)
    if counts != {"broken": 59, "foreign": 15, "bird": 12, "normal": 115}:
        raise ValueError(f"Unexpected class counts: {counts}")
    for family in FAMILIES:
        for seed in SEEDS:
            weight(assets, family, seed)
    print("Evaluation images: 201/201")
    print("Evaluation labels: 201/201 (existence only)")
    print("Manifest identities and ground-truth classes: match archived records")
    print("Core checkpoint paths: 15/15")
    return fixed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--infer", action="store_true", help="Explicitly run GPU inference")
    p.add_argument("--output", type=Path, help="New directory for inference results")
    p.add_argument("--device", type=int, default=0, help="CUDA device index")
    args = p.parse_args()
    assets = args.assets.resolve()
    fixed = prepare(assets)
    print("Historical evaluation; not independent generalization validation.")
    if not args.infer:
        print("PASS: portable input paths. No model inference or training performed.")
        return
    if args.output is None:
        p.error("--infer requires --output (a new directory)")
    out = args.output.resolve()
    if out.is_relative_to(assets) or out.is_relative_to(HIST):
        p.error("Output must be outside the assets and historical snapshot directories")
    if out.exists():
        p.error("Output already exists; choose a new directory to avoid cache reuse")
    import torch
    import pandas as pd
    if not torch.cuda.is_available():
        raise RuntimeError("The historical FP16 inference procedure requires CUDA")
    spec = importlib.util.spec_from_file_location("historical_stage11d6", ORIGINAL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.DEVICE = args.device
    mod.OUT = out
    mod.CACHE = out / "fixed201_reinference_cache"
    mod.load_fixed201 = lambda: pd.DataFrame(fixed)
    mod.a4_seg_weight = lambda s: weight(assets, "Proposed_Seg", s)
    mod.a4_det_weight = lambda s: weight(assets, "Proposed_Det", s)
    mod.y8_weight = lambda s: weight(assets, "YOLOv8m", s)
    mod.y11_weight = lambda s: weight(assets, "YOLO11m", s)
    mod.rtd_weight = lambda s: weight(assets, "RTDETR_L", s)
    out.mkdir(parents=True, exist_ok=False)
    mod.main()


if __name__ == "__main__":
    main()
