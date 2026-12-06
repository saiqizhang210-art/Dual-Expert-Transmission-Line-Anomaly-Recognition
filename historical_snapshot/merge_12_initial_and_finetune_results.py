from pathlib import Path
import pandas as pd

ROOT = Path("/root/autodl-tmp/runs")
OUT = ROOT / "combined_12_expert_training_results.csv"
MANIFEST_OUT = ROOT / "combined_12_expert_training_results_manifest.csv"

# ============================================================
# 12 个 results.csv：
# 1) Initial Training：最初三随机种子训练
# 2) Fine-tuning：后续正式三随机种子微调
#
# 每个阶段：
#   - segmentation_expert: seed 42/43/44
#   - detection_expert:    seed 42/43/44
# ============================================================

FILES = [
    # ---------- Initial Training: Segmentation ----------
    {
        "training_stage": "initial_training",
        "stage_order": 1,
        "expert_type": "segmentation_expert",
        "seed": 42,
        "expected": ROOT / "broken_strand_seg517_3runs" / "yolov8s_seg_img640_seg517_seed42" / "results.csv",
    },
    {
        "training_stage": "initial_training",
        "stage_order": 1,
        "expert_type": "segmentation_expert",
        "seed": 43,
        "expected": ROOT / "broken_strand_seg517_3runs" / "yolov8s_seg_img640_seg517_seed43" / "results.csv",
    },
    {
        "training_stage": "initial_training",
        "stage_order": 1,
        "expert_type": "segmentation_expert",
        "seed": 44,
        "expected": ROOT / "broken_strand_seg517_3runs" / "yolov8s_seg_img640_seg517_seed44" / "results.csv",
    },

    # ---------- Initial Training: Detection ----------
    {
        "training_stage": "initial_training",
        "stage_order": 1,
        "expert_type": "detection_expert",
        "seed": 42,
        "expected": ROOT / "foreign_bird_large_2class_3runs" / "yolov8m_img960_large_seed42" / "results.csv",
    },
    {
        "training_stage": "initial_training",
        "stage_order": 1,
        "expert_type": "detection_expert",
        "seed": 43,
        "expected": ROOT / "foreign_bird_large_2class_3runs" / "yolov8m_img960_large_seed43" / "results.csv",
    },
    {
        "training_stage": "initial_training",
        "stage_order": 1,
        "expert_type": "detection_expert",
        "seed": 44,
        "expected": ROOT / "foreign_bird_large_2class_3runs" / "yolov8m_img960_large_seed44" / "results.csv",
    },

    # ---------- Fine-tuning: Segmentation ----------
    {
        "training_stage": "fine_tuning",
        "stage_order": 2,
        "expert_type": "segmentation_expert",
        "seed": 42,
        "expected": ROOT / "stage7c_3seed_leakage_free_v3" / "seed_42" / "seg_training" / "seg_seed42" / "results.csv",
    },
    {
        "training_stage": "fine_tuning",
        "stage_order": 2,
        "expert_type": "segmentation_expert",
        "seed": 43,
        "expected": ROOT / "stage7c_3seed_leakage_free_v3" / "seed_43" / "seg_training" / "seg_seed43" / "results.csv",
    },
    {
        "training_stage": "fine_tuning",
        "stage_order": 2,
        "expert_type": "segmentation_expert",
        "seed": 44,
        "expected": ROOT / "stage7c_3seed_leakage_free_v3" / "seed_44" / "seg_training" / "seg_seed44" / "results.csv",
    },

    # ---------- Fine-tuning: Detection ----------
    {
        "training_stage": "fine_tuning",
        "stage_order": 2,
        "expert_type": "detection_expert",
        "seed": 42,
        "expected": ROOT / "stage9b2a_matched_seed_pre_hn_baseline_training_v2" / "seed_42" / "det_training" / "baseline_det_seed42" / "results.csv",
    },
    {
        "training_stage": "fine_tuning",
        "stage_order": 2,
        "expert_type": "detection_expert",
        "seed": 43,
        "expected": ROOT / "stage9b2a_matched_seed_pre_hn_baseline_training_v2" / "seed_43" / "det_training" / "baseline_det_seed43" / "results.csv",
    },
    {
        "training_stage": "fine_tuning",
        "stage_order": 2,
        "expert_type": "detection_expert",
        "seed": 44,
        "expected": ROOT / "stage9b2a_matched_seed_pre_hn_baseline_training_v2" / "seed_44" / "det_training" / "baseline_det_seed44" / "results.csv",
    },
]


def fallback_find(item):
    """Exact path absent时，按阶段/专家/seed做保守搜索。"""
    seed = item["seed"]
    stage = item["training_stage"]
    expert = item["expert_type"]

    if stage == "initial_training" and expert == "segmentation_expert":
        patterns = [
            f"broken_strand_seg517_3runs/**/yolov8s_seg_img640_seg517_seed{seed}/results.csv",
            f"broken_strand_seg517_3runs/**/*seed{seed}*/results.csv",
        ]

    elif stage == "initial_training" and expert == "detection_expert":
        patterns = [
            f"foreign_bird_large_2class_3runs/**/yolov8m_img960_large_seed{seed}/results.csv",
            f"foreign_bird_large_2class_3runs/**/*seed{seed}*/results.csv",
        ]

    elif stage == "fine_tuning" and expert == "segmentation_expert":
        patterns = [
            f"stage7c_3seed_leakage_free_v3/seed_{seed}/seg_training/**/results.csv",
        ]

    else:
        patterns = [
            f"stage9b2a_matched_seed_pre_hn_baseline_training_v2/seed_{seed}/det_training/**/results.csv",
        ]

    matches = []
    for pattern in patterns:
        matches.extend(ROOT.glob(pattern))

    # 去重
    unique = []
    seen = set()
    for p in matches:
        rp = str(p.resolve())
        if rp not in seen:
            seen.add(rp)
            unique.append(p.resolve())

    if len(unique) == 1:
        return unique[0]

    if len(unique) > 1:
        print(f"\n[WARNING] 找到多个候选：{stage} | {expert} | seed={seed}")
        for p in unique:
            print("   ", p)
        print("默认使用第一个候选。")
        return unique[0]

    return None


resolved = []
frames = []

print("=" * 120)
print("开始检查并合并 12 个 results.csv")
print("=" * 120)

for item in FILES:
    expected = item["expected"]

    if expected.is_file():
        path = expected.resolve()
        resolve_status = "exact"
    else:
        path = fallback_find(item)
        resolve_status = "searched"

    if path is None or not path.is_file():
        raise FileNotFoundError(
            "\n没有找到目标 results.csv：\n"
            f"stage={item['training_stage']}\n"
            f"expert={item['expert_type']}\n"
            f"seed={item['seed']}\n"
            f"expected={expected}\n"
        )

    df = pd.read_csv(path)

    # Ultralytics results.csv 某些版本列名前后有空格
    df.columns = [str(c).strip() for c in df.columns]

    # 保留原始 epoch，同时新增全局标识字段
    run_name = path.parent.name

    df.insert(0, "source_file", str(path))
    df.insert(0, "run_name", run_name)
    df.insert(0, "seed", item["seed"])
    df.insert(0, "expert_type", item["expert_type"])
    df.insert(0, "stage_order", item["stage_order"])
    df.insert(0, "training_stage", item["training_stage"])

    # 便于后续画两阶段连续横轴，但不改变原始 epoch
    df["epoch_in_stage"] = pd.to_numeric(
        df["epoch"], errors="coerce"
    ) if "epoch" in df.columns else pd.NA

    frames.append(df)

    resolved.append(
        {
            "training_stage": item["training_stage"],
            "stage_order": item["stage_order"],
            "expert_type": item["expert_type"],
            "seed": item["seed"],
            "run_name": run_name,
            "rows": len(df),
            "resolve_status": resolve_status,
            "source_file": str(path),
        }
    )

    print(
        f"[OK] {item['training_stage']:16s} | "
        f"{item['expert_type']:20s} | seed={item['seed']} | "
        f"rows={len(df):3d} | {path}"
    )


combined = pd.concat(
    frames,
    ignore_index=True,
    sort=False,
)

# 排序，确保同一专家 -> 阶段 -> seed -> epoch 顺序清晰
sort_cols = [
    "expert_type",
    "stage_order",
    "seed",
]

if "epoch" in combined.columns:
    sort_cols.append("epoch")

combined = combined.sort_values(
    sort_cols,
    kind="stable",
).reset_index(drop=True)

combined.to_csv(
    OUT,
    index=False,
    encoding="utf-8-sig",
)

manifest = pd.DataFrame(resolved).sort_values(
    ["expert_type", "stage_order", "seed"]
)

manifest.to_csv(
    MANIFEST_OUT,
    index=False,
    encoding="utf-8-sig",
)

print("\n" + "=" * 120)
print("合并完成")
print("=" * 120)
print("总表：", OUT)
print("来源清单：", MANIFEST_OUT)
print("总行数：", len(combined))

print("\n12 个来源文件：")
print(
    manifest[
        [
            "training_stage",
            "expert_type",
            "seed",
            "rows",
            "resolve_status",
            "source_file",
        ]
    ].to_string(index=False)
)

print("\n按阶段/专家/seed统计：")
print(
    combined.groupby(
        ["training_stage", "expert_type", "seed"]
    ).size().to_string()
)

print("\n总表前置区分字段：")
print(
    [
        "training_stage",
        "stage_order",
        "expert_type",
        "seed",
        "run_name",
        "source_file",
        "epoch_in_stage",
    ]
)
