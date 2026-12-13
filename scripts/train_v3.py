"""v3：把闲置的 test 21 张 + 用户 32 张一起加进训练，共 200 张，从头训。

和 v1 的区别只有两点：
  1. 训练数据 147 → 200（多了 21 张公开 test + 32 张用户实拍）
  2. 训练分辨率 640 → 1280
起点仍是官方 yolov8n.pt，不是从 v1 微调（v2 微调已经证明会过拟合）。
"""
import sys
from ultralytics import YOLO

DATA = r"D:\yolo_test\data_v3.yaml"
PROJECT = r"D:\yolo_test\runs\detect"


def main():
    model = YOLO(r"D:\yolo_test\yolov8n.pt")
    model.train(
        data=DATA,
        epochs=50,
        imgsz=1280,
        batch=4,
        patience=50,
        workers=4,
        project=PROJECT,
        name="v3_full200",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
