from pathlib import Path
import pandas as pd

files = [
    ("segmentation_expert", 42, "/root/autodl-tmp/runs/stage7c_3seed_leakage_free_v3/seed_42/seg_training/seg_seed42/results.csv"),
    ("segmentation_expert", 43, "/root/autodl-tmp/runs/stage7c_3seed_leakage_free_v3/seed_43/seg_training/seg_seed43/results.csv"),
    ("segmentation_expert", 44, "/root/autodl-tmp/runs/stage7c_3seed_leakage_free_v3/seed_44/seg_training/seg_seed44/results.csv"),
    ("detection_expert", 42, "/root/autodl-tmp/runs/stage9b2a_matched_seed_pre_hn_baseline_training_v2/seed_42/det_training/baseline_det_seed42/results.csv"),
    ("detection_expert", 43, "/root/autodl-tmp/runs/stage9b2a_matched_seed_pre_hn_baseline_training_v2/seed_43/det_training/baseline_det_seed43/results.csv"),
    ("detection_expert", 44, "/root/autodl-tmp/runs/stage9b2a_matched_seed_pre_hn_baseline_training_v2/seed_44/det_training/baseline_det_seed44/results.csv"),
]

out = Path("/root/autodl-tmp/runs/combined_6expert_training_results.csv")
frames = []

for expert_type, seed, file_path in files:
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"文件不存在: {path}")
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    df.insert(0, "source_file", str(path))
    df.insert(0, "seed", seed)
    df.insert(0, "expert_type", expert_type)
    frames.append(df)

combined = pd.concat(frames, ignore_index=True, sort=False)
combined.to_csv(out, index=False, encoding="utf-8-sig")

print("合并完成:", out)
print("总行数:", len(combined))
print(combined.groupby(["expert_type", "seed"]).size())
print("列名:")
print(list(combined.columns))
