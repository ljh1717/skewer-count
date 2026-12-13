# -*- coding: utf-8 -*-
# evaluate.py —— 计数成绩单
# 用法: py evaluate.py [模型路径] [conf] [imgsz] [图片目录]
# 例:   py evaluate.py runs/detect/train_v2/weights/best.pt 0.25 1280
#       py evaluate.py runs/detect/train_v2/weights/best.pt 0.25 1280 training/images/valid
import sys
import cv2
from pathlib import Path
from ultralytics import YOLO

BASE = Path(r"D:\yolo_test")
MODEL_PATH = sys.argv[1] if len(sys.argv) > 1 else str(BASE / "runs/detect/train/weights/best.pt")
CONF = float(sys.argv[2]) if len(sys.argv) > 2 else 0.4
IMGSZ = int(sys.argv[3]) if len(sys.argv) > 3 else 640
IMG_DIR = Path(sys.argv[4]) if len(sys.argv) > 4 else BASE / "eval_set/clean"
GT_FILE = BASE / "eval_set/gt.txt"

# 读标准答案
gt = {}
for line in GT_FILE.read_text(encoding="utf-8").splitlines():
    parts = line.split()
    if len(parts) >= 2:
        gt[parts[0]] = int(parts[1])

# 只保留目录里真实存在的图
gt = {k: v for k, v in gt.items() if (IMG_DIR / k).exists()}

print(f"模型: {MODEL_PATH}")
print(f"评测集: {len(gt)} 张 | conf={CONF} | imgsz={IMGSZ}")
print(f"图片目录: {IMG_DIR}")
print("-" * 50)
print(f"{'编号':<8}{'真实':>6}{'模型':>6}{'误差':>6}  判定")
print("-" * 50)

model = YOLO(MODEL_PATH)
rows = []
for name in sorted(gt):
    img = cv2.imread(str(IMG_DIR / name))
    results = model.predict(img, conf=CONF, imgsz=IMGSZ, verbose=False)
    pred = len(results[0].boxes)
    diff = pred - gt[name]
    verdict = "对" if diff == 0 else ("漏" if diff < 0 else "多")
    rows.append((name, gt[name], pred, diff))
    print(f"{name:<10}{gt[name]:>6}{pred:>6}{diff:>+6}  {verdict}")

exact = sum(1 for r in rows if r[3] == 0)
mae = sum(abs(r[3]) for r in rows) / len(rows)
miss = sum(1 for r in rows if r[3] < 0)
false = sum(1 for r in rows if r[3] > 0)
print("-" * 50)
print(f"全对率: {exact}/{len(rows)} = {exact/len(rows)*100:.1f}%")
print(f"平均绝对误差 MAE: {mae:.2f} 根/张")
print(f"漏检照片: {miss} 张 | 多检照片: {false} 张")
