#!/bin/bash
set -e
set -o pipefail

echo "=================================================="
echo "broken_strand 最佳分割模型：正常/非断股样本误检测试"
echo "目的：检查是否把正常导线、异物、鸟巢、背景误分为断股"
echo "=================================================="

BEST_MODEL="/root/autodl-tmp/runs/broken_strand_seg517_3runs/yolov8s_seg_img640_seg517_seed43/weights/best.pt"

# 原始三类检测数据集，要求里面有 images/train valid test 和 labels/train valid test
ORIG_DATASET="/root/autodl-tmp/final_yolo_dataset_3class_rebalanced"

NEG_DATASET="/root/autodl-tmp/broken_strand_negative_test"
PROJECT_DIR="/root/autodl-tmp/runs/broken_strand_negative_test"

IMGSZ=640
DEVICE=0

if [ ! -f "$BEST_MODEL" ]; then
  echo "错误：找不到最佳模型：$BEST_MODEL"
  exit 1
fi

if [ ! -d "$ORIG_DATASET" ]; then
  echo "错误：找不到原始三类数据集：$ORIG_DATASET"
  echo "请先上传 final_yolo_dataset_3class_rebalanced 到：$ORIG_DATASET"
  exit 1
fi

rm -rf "$NEG_DATASET"
mkdir -p "$NEG_DATASET/images/all"
mkdir -p "$NEG_DATASET/source_labels"

mkdir -p "$PROJECT_DIR"

echo "=================================================="
echo "Step 1: 从原始三类数据集中提取不含断股 class0 的图片"
echo "=================================================="

python - <<'PY'
from pathlib import Path
import shutil
import pandas as pd

root = Path("/root/autodl-tmp/final_yolo_dataset_3class_rebalanced")
out = Path("/root/autodl-tmp/broken_strand_negative_test")

img_exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"]
splits = ["train", "valid", "val", "test"]

rows = []
used_names = set()

def unique_name(name):
    p = Path(name)
    if name not in used_names:
        used_names.add(name)
        return name
    i = 1
    while True:
        new_name = f"{p.stem}_dup{i}{p.suffix}"
        if new_name not in used_names:
            used_names.add(new_name)
            return new_name
        i += 1

for split in splits:
    img_dir = root / "images" / split
    lab_dir = root / "labels" / split

    if not img_dir.exists():
        continue

    images = []
    for ext in img_exts:
        images.extend(img_dir.glob(f"*{ext}"))

    for img in sorted(set(images)):
        lab = lab_dir / f"{img.stem}.txt"

        has_broken = False
        label_type = "empty_or_missing_label"

        if lab.exists():
            content = lab.read_text(encoding="utf-8", errors="ignore").strip()

            if content:
                label_type = "non_empty_label"

                for line in content.splitlines():
                    ps = line.strip().split()
                    if len(ps) > 0:
                        try:
                            cls = int(float(ps[0]))
                            if cls == 0:
                                has_broken = True
                                break
                        except Exception:
                            pass

        # 只保留不含断股 class0 的图片
        if not has_broken:
            out_name = unique_name(img.name)
            out_img = out / "images" / "all" / out_name
            shutil.copy2(img, out_img)

            if lab.exists():
                shutil.copy2(lab, out / "source_labels" / f"{Path(out_name).stem}.txt")

            rows.append({
                "source_split": split,
                "source_image": str(img),
                "source_label": str(lab) if lab.exists() else "",
                "output_image": str(out_img),
                "label_type": label_type,
                "contains_broken_class0": has_broken,
            })

df = pd.DataFrame(rows)
summary_path = out / "negative_source_images_summary.csv"
df.to_csv(summary_path, index=False, encoding="utf-8-sig")

print("负样本图片总数:", len(df))
print(df["source_split"].value_counts().to_string() if len(df) else "无数据")
print("负样本清单:", summary_path)

if len(df) == 0:
    raise SystemExit("没有找到不含断股 class0 的负样本。")
PY

echo "=================================================="
echo "Step 2: 对负样本进行三档置信度预测"
echo "=================================================="

run_pred () {
  CONF="$1"
  NAME="$2"

  echo "--------------------------------------------------"
  echo "预测：$NAME, conf=$CONF"
  echo "--------------------------------------------------"

  yolo segment predict \
    model="$BEST_MODEL" \
    source="$NEG_DATASET/images/all" \
    imgsz="$IMGSZ" \
    conf="$CONF" \
    iou=0.60 \
    device="$DEVICE" \
    save=True \
    save_txt=True \
    save_conf=True \
    retina_masks=True \
    line_width=2 \
    project="$PROJECT_DIR" \
    name="$NAME" \
    exist_ok=True 2>&1 | tee "$PROJECT_DIR/${NAME}_terminal.log"
}

run_pred 0.10 "negative_conf010_high_recall"
run_pred 0.20 "negative_conf020_recommended"
run_pred 0.35 "negative_conf035_high_precision"

echo "=================================================="
echo "Step 3: 统计负样本误检率"
echo "=================================================="

python - <<'PY'
from pathlib import Path
import pandas as pd

neg = Path("/root/autodl-tmp/broken_strand_negative_test")
project = Path("/root/autodl-tmp/runs/broken_strand_negative_test")

img_dir = neg / "images" / "all"
img_exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"]

images = []
for ext in img_exts:
    images.extend(img_dir.glob(f"*{ext}"))
images = sorted(set(images))
total_images = len(images)

runs = [
    ("negative_conf010_high_recall", 0.10),
    ("negative_conf020_recommended", 0.20),
    ("negative_conf035_high_precision", 0.35),
]

summary_rows = []
detail_rows = []

for run, conf_thr in runs:
    label_dir = project / run / "labels"

    images_with_fp = 0
    total_fp_instances = 0
    confs = []

    for img in images:
        txt = label_dir / f"{img.stem}.txt"

        fp_count = 0
        fp_conf_list = []

        if txt.exists():
            content = txt.read_text(encoding="utf-8", errors="ignore").strip()

            if content:
                for line in content.splitlines():
                    ps = line.strip().split()
                    if len(ps) >= 8:
                        try:
                            conf = float(ps[-1])
                            fp_conf_list.append(conf)
                            confs.append(conf)
                            fp_count += 1
                        except Exception:
                            pass

        if fp_count > 0:
            images_with_fp += 1

        total_fp_instances += fp_count

        detail_rows.append({
            "run": run,
            "conf_threshold": conf_thr,
            "image": img.name,
            "fp_count": fp_count,
            "max_conf": max(fp_conf_list) if fp_conf_list else 0,
            "mean_conf": sum(fp_conf_list) / len(fp_conf_list) if fp_conf_list else 0,
        })

    summary_rows.append({
        "run": run,
        "conf_threshold": conf_thr,
        "total_negative_images": total_images,
        "images_with_false_positive": images_with_fp,
        "false_positive_image_rate": images_with_fp / total_images if total_images else 0,
        "total_false_positive_instances": total_fp_instances,
        "fp_instances_per_image": total_fp_instances / total_images if total_images else 0,
        "mean_fp_confidence": sum(confs) / len(confs) if confs else 0,
        "min_fp_confidence": min(confs) if confs else 0,
        "max_fp_confidence": max(confs) if confs else 0,
        "output_dir": str(project / run),
    })

summary = pd.DataFrame(summary_rows)
detail = pd.DataFrame(detail_rows)

summary_csv = project / "negative_false_positive_summary.csv"
detail_csv = project / "negative_false_positive_detail.csv"
top_csv = project / "negative_top_false_positive_images.csv"

summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")
detail.to_csv(detail_csv, index=False, encoding="utf-8-sig")

top = detail.sort_values(["fp_count", "max_conf"], ascending=[False, False]).head(100)
top.to_csv(top_csv, index=False, encoding="utf-8-sig")

print("负样本误检汇总:")
print(summary.to_string(index=False))
print("汇总表:", summary_csv)
print("明细表:", detail_csv)
print("Top误检图:", top_csv)
PY

echo "=================================================="
echo "Step 4: 打包结果"
echo "=================================================="

cd "$PROJECT_DIR"

zip -r broken_strand_negative_test_results.zip \
  negative_false_positive_summary.csv \
  negative_false_positive_detail.csv \
  negative_top_false_positive_images.csv \
  negative_conf010_high_recall \
  negative_conf020_recommended \
  negative_conf035_high_precision

echo "=================================================="
echo "完成"
echo "重点看汇总表：$PROJECT_DIR/negative_false_positive_summary.csv"
echo "重点看推荐阈值误检图：$PROJECT_DIR/negative_conf020_recommended"
echo "打包文件：$PROJECT_DIR/broken_strand_negative_test_results.zip"
echo "=================================================="
