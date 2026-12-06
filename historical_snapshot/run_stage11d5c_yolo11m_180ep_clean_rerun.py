from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path("/root/autodl-tmp")
BASE_SCRIPT = ROOT / "run_stage11d5_fully_trained_yolo11m.py"


def load_base():
    if not BASE_SCRIPT.is_file():
        raise FileNotFoundError(
            f"Required Stage11D5 script not found: {BASE_SCRIPT}"
        )

    spec = importlib.util.spec_from_file_location(
        "stage11d5_base",
        BASE_SCRIPT,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {BASE_SCRIPT}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    base = load_base()

    # The completed 120-epoch Ultralytics run stripped optimizer state
    # from last.pt/best.pt. Therefore this is a clean 180-epoch rerun
    # from the same generic YOLO11m initialization, not a fake resume.
    base.VERSION = "stage11d5c_yolo11m_180ep_clean_rerun_v1_20260816"

    base.OUT = (
        ROOT
        / "runs"
        / "stage11d5c_yolo11m_180ep_clean_rerun"
    )
    base.TRAIN_ROOT = base.OUT / "training"
    base.EVAL_ROOT = base.OUT / "evaluation"

    base.MAX_EPOCHS = 180
    base.PATIENCE = 25
    base.REUSE_COMPLETED = 1

    print("=" * 100)
    print("Stage11D5-C: Clean YOLO11m 180-epoch rerun")
    print("Original 120-epoch runs hit the cap, and optimizer state was stripped.")
    print("Exact optimizer-resume is therefore unavailable.")
    print("This rerun keeps dataset, seeds, imgsz, batch, optimizer recipe, and")
    print("fixed201 policy unchanged; only max_epochs changes from 120 to 180.")
    print("Validation early stopping remains patience=25.")
    print("Output:", base.OUT)
    print("=" * 100)

    base.main()


if __name__ == "__main__":
    main()
