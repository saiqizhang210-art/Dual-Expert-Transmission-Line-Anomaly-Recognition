#!/bin/bash
set -e
set -o pipefail

echo "=================================================="
echo "异物/鸟巢二分类检测分支实验"
echo "从原三类数据集中移除 broken_strand，保留 foreign_object + bird_nest"
echo "=================================================="

ORIG="/root/autodl-tmp/final_yolo_dataset_3class_rebalanced"
OUT="/root/autodl-tmp/foreign_bird_det_2class"
PROJECT="/root/autodl-tmp/runs/foreign_bird_det_2class_3runs"

MODEL="/root/autodl-tmp/pretrained/yolov8m.pt"

IMGSZ=960
EPOCHS=120
BATCH=8
WORKERS=4
DEVICE=0

SEEDS=(42 43 44)

if [ ! -d "$ORIG" ]; then
  echo "错误：找不到原始三类数据集：$ORIG"
  exit 1
fi

mkdir -p "$OUT"
mkdir -p "$PROJECT"

echo "=================================================="
echo "Step 1: 构建 foreign_bird_det_2class 数据集"
echo "=================================================="

python - <<'PY'
from pathlib import Path
import shutil
import pandas as pd
import os

orig = Path("/root/autodl-tmp/final_yolo_dataset_3class_rebalanced")
out = Path("/root/autodl-tmp/foreign_bird_det_2class")

if out.exists():
    shutil.rmtree(out)

splits = ["train", "valid", "test"]
img_exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"]

rows = []

for split in splits:
    src_split = split
    if split == "valid" and not (orig / "images" / "valid").exists() and (orig / "images" / "val").exists():
        src_split = "val"

    img_dir = orig / "images" / src_split
    lab_dir = orig / "labels" / src_split

    out_img_dir = out / "images" / split
    out_lab_dir = out / "labels" / split
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lab_dir.mkdir(parents=True, exist_ok=True)

    images = []
    for ext in img_exts:
        images.extend(img_dir.glob(f"*{ext}"))

    images = sorted(set(images))

    for img in images:
        out_img = out_img_dir / img.name

        # 使用软链接，节省空间
        if out_img.exists() or out_img.is_symlink():
            out_img.unlink()
        os.symlink(str(img.resolve()), str(out_img))

        src_lab = lab_dir / f"{img.stem}.txt"
        out_lab = out_lab_dir / f"{img.stem}.txt"

        new_lines = []
        old_classes = []

        if src_lab.exists():
            content = src_lab.read_text(encoding="utf-8", errors="ignore").strip()

            if content:
                for line in content.splitlines():
                    ps = line.strip().split()
                    if len(ps) < 5:
                        continue

                    try:
                        cls = int(float(ps[0]))
                    except Exception:
                        continue

                    old_classes.append(cls)

                    # 原始类别：
                    # 0 broken_strand -> 删除
                    # 1 foreign_object -> 新类别 0
                    # 2 bird_nest -> 新类别 1
                    if cls == 1:
                        new_lines.append("0 " + " ".join(ps[1:5]))
                    elif cls == 2:
                        new_lines.append("1 " + " ".join(ps[1:5]))

        out_lab.write_text("\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")

        if len(new_lines) == 0:
            label_type = "empty_negative"
        else:
            label_type = "foreign_bird_positive"

        rows.append({
            "split": split,
            "source_image": str(img),
            "output_image": str(out_img),
            "source_label": str(src_lab) if src_lab.exists() else "",
            "old_classes": ",".join(map(str, sorted(set(old_classes)))) if old_classes else "",
            "new_label_count": len(new_lines),
            "label_type": label_type,
        })

data_yaml = f"""path: {out}
train: images/train
val: images/valid
test: images/test

names:
  0: foreign_object
  1: bird_nest
"""

(out / "data.yaml").write_text(data_yaml, encoding="utf-8")
(out / "classes.txt").write_text("foreign_object\nbird_nest\n", encoding="utf-8")

df = pd.DataFrame(rows)
df.to_csv(out / "foreign_bird_dataset_build_summary.csv", index=False, encoding="utf-8-sig")

print("数据集构建完成：", out)
print(df.groupby(["split", "label_type"]).size())
print("data.yaml:", out / "data.yaml")
print("summary:", out / "foreign_bird_dataset_build_summary.csv")
PY

echo "=================================================="
echo "Step 2: 检查 GPU"
echo "=================================================="

python - <<'PY'
import torch
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    raise SystemExit("当前没有检测到 GPU。请切换到 GPU 实例后再训练。数据集已构建完成。")
PY

echo "=================================================="
echo "Step 3: 选择模型"
echo "=================================================="

if [ -f "$MODEL" ]; then
  MODEL_ARG="$MODEL"
  echo "使用本地预训练模型：$MODEL_ARG"
else
  MODEL_ARG="yolov8m.pt"
  echo "未找到本地 yolov8m.pt，尝试使用 yolov8m.pt"
fi

run_one_seed () {
  SEED="$1"
  NAME="yolov8m_img${IMGSZ}_foreign_bird_seed${SEED}"
  RUN_DIR="$PROJECT/$NAME"

  echo "=================================================="
  echo "开始训练 seed=$SEED"
  echo "=================================================="

  yolo detect train \
    model="$MODEL_ARG" \
    data="$OUT/data.yaml" \
    imgsz="$IMGSZ" \
    epochs="$EPOCHS" \
    batch="$BATCH" \
    workers="$WORKERS" \
    device="$DEVICE" \
    seed="$SEED" \
    patience=30 \
    optimizer=AdamW \
    lr0=0.001 \
    lrf=0.01 \
    cos_lr=True \
    warmup_epochs=3 \
    close_mosaic=10 \
    mosaic=0.5 \
    mixup=0.0 \
    copy_paste=0.0 \
    cache=False \
    project="$PROJECT" \
    name="$NAME" \
    exist_ok=True \
    save=True \
    plots=True 2>&1 | tee "$RUN_DIR/terminal_train.log"

  echo "--------------------------------------------------"
  echo "Test 评估 seed=$SEED"
  echo "--------------------------------------------------"

  yolo detect val \
    model="$RUN_DIR/weights/best.pt" \
    data="$OUT/data.yaml" \
    split=test \
    imgsz="$IMGSZ" \
    batch="$BATCH" \
    device="$DEVICE" \
    project="$PROJECT" \
    name="${NAME}_test_eval" \
    exist_ok=True \
    plots=True \
    save_json=True 2>&1 | tee "$RUN_DIR/terminal_test.log"

  echo "--------------------------------------------------"
  echo "生成 test 预测图 seed=$SEED"
  echo "--------------------------------------------------"

  yolo detect predict \
    model="$RUN_DIR/weights/best.pt" \
    source="$OUT/images/test" \
    imgsz="$IMGSZ" \
    conf=0.25 \
    iou=0.60 \
    device="$DEVICE" \
    save=True \
    save_txt=True \
    save_conf=True \
    line_width=2 \
    project="$PROJECT" \
    name="${NAME}_test_predictions_conf025" \
    exist_ok=True 2>&1 | tee "$RUN_DIR/terminal_predict.log"

  # 清理 last.pt，保留 best.pt
  rm -f "$RUN_DIR/weights/last.pt" 2>/dev/null || true
  find "$RUN_DIR/weights" -type f -name "epoch*.pt" -delete 2>/dev/null || true

  echo "seed=$SEED 完成"
}

for SEED in "${SEEDS[@]}"; do
  run_one_seed "$SEED"
done

echo "=================================================="
echo "Step 4: 汇总三轮检测结果"
echo "=================================================="

python - <<'PY'
from pathlib import Path
import pandas as pd

project = Path("/root/autodl-tmp/runs/foreign_bird_det_2class_3runs")
seeds = [42, 43, 44]
imgsz = 960

def parse_detect_log(log_path):
    if not log_path.exists():
        return {}

    text = log_path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()

    result = {}

    target_names = ["all", "foreign_object", "bird_nest"]

    for name in target_names:
        candidates = []
        for line in lines:
            s = line.strip()
            if s.startswith(name + " "):
                candidates.append(s)

        if not candidates:
            continue

        last = candidates[-1]
        parts = last.split()

        nums = []
        for p in parts[1:]:
            try:
                nums.append(float(p))
            except Exception:
                pass

        # YOLO detect: images, instances, P, R, mAP50, mAP50-95
        if len(nums) >= 6:
            prefix = "overall" if name == "all" else name
            result[f"{prefix}_images"] = nums[0]
            result[f"{prefix}_instances"] = nums[1]
            result[f"{prefix}_p"] = nums[2]
            result[f"{prefix}_r"] = nums[3]
            result[f"{prefix}_map50"] = nums[4]
            result[f"{prefix}_map50_95"] = nums[5]
            result[f"{prefix}_raw_line"] = last

    return result

rows = []

for seed in seeds:
    name = f"yolov8m_img{imgsz}_foreign_bird_seed{seed}"
    run_dir = project / name

    row = {
        "seed": seed,
        "run_name": name,
        "run_dir": str(run_dir),
        "best_pt": str(run_dir / "weights" / "best.pt"),
        "prediction_dir": str(project / f"{name}_test_predictions_conf025"),
    }

    row.update(parse_detect_log(run_dir / "terminal_test.log"))
    rows.append(row)

df = pd.DataFrame(rows)
summary_csv = project / "foreign_bird_det_three_run_summary.csv"
df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

metrics = [
    "overall_p", "overall_r", "overall_map50", "overall_map50_95",
    "foreign_object_p", "foreign_object_r", "foreign_object_map50", "foreign_object_map50_95",
    "bird_nest_p", "bird_nest_r", "bird_nest_map50", "bird_nest_map50_95",
]

stat_rows = []
for m in metrics:
    if m not in df.columns:
        continue
    vals = pd.to_numeric(df[m], errors="coerce").dropna()
    if len(vals) > 0:
        stat_rows.append({
            "metric": m,
            "mean": vals.mean(),
            "std": vals.std(ddof=1) if len(vals) > 1 else 0.0,
            "min": vals.min(),
            "max": vals.max(),
        })

stat = pd.DataFrame(stat_rows)
mean_std_csv = project / "foreign_bird_det_three_run_mean_std.csv"
stat.to_csv(mean_std_csv, index=False, encoding="utf-8-sig")

if "overall_map50" in df.columns:
    best = df.sort_values("overall_map50", ascending=False).iloc[0]
else:
    best = df.iloc[0]

best_txt = project / "best_foreign_bird_det_model.txt"
best_txt.write_text(
    f"best_seed={int(best['seed'])}\n"
    f"best_run_name={best['run_name']}\n"
    f"best_pt={best['best_pt']}\n"
    f"prediction_dir={best['prediction_dir']}\n"
    f"overall_map50={best.get('overall_map50', '')}\n"
    f"overall_map50_95={best.get('overall_map50_95', '')}\n",
    encoding="utf-8"
)

print("三轮详细结果：")
print(df.to_string(index=False))
print("\n均值方差：")
print(stat.to_string(index=False))
print("\n最佳模型：")
print(best_txt.read_text(encoding="utf-8"))

print("summary:", summary_csv)
print("mean_std:", mean_std_csv)
print("best:", best_txt)
PY

echo "=================================================="
echo "全部完成"
echo "二分类检测数据集：$OUT"
echo "实验目录：$PROJECT"
echo "结果表：$PROJECT/foreign_bird_det_three_run_summary.csv"
echo "均值方差：$PROJECT/foreign_bird_det_three_run_mean_std.csv"
echo "最佳模型：$PROJECT/best_foreign_bird_det_model.txt"
echo "=================================================="
