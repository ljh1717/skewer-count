"""A 实验：只变模型容量，其他全固定。

对照条件（两个模型完全一致）：
  数据   dataset/data.yaml → train 147 张公开图 + valid 42 张公开图
  轮数   50
  分辨率 1280（训练和推理同分辨率）
  batch  4
  起点   官方预训练权重

不碰用户的 32 张自有图，也不碰 17 张封存考卷。
用法: py scripts/train_ab.py n   或   py scripts/train_ab.py s
"""
import sys
from ultralytics import YOLO

DATA = r"D:\yolo_test\dataset\data.yaml"
PROJECT = r"D:\yolo_test\runs\detect"


def run(weights, name):
    model = YOLO(weights)
    model.train(
        data=DATA,
        epochs=50,
        imgsz=1280,
        batch=4,
        patience=50,
        workers=4,
        project=PROJECT,
        name=name,
        exist_ok=True,
    )


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "n"
    if which == "n":
        run(r"D:\yolo_test\yolov8n.pt", "ab_n_1280")
    elif which == "s":
        run(r"D:\yolo_test\yolov8s.pt", "ab_s_1280")
    else:
        raise SystemExit("参数只能是 n 或 s")
