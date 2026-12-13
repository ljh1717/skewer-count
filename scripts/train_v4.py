"""v4：验证「数据量」这一个变量。全部对齐 v1 的训练配置，只把训练数据从 147 张加到 200 张。

v1 实际配置（从 runs/detect/train/args.yaml 读出）：
  imgsz 640 / batch 16 / epochs 50 / optimizer auto / 起点 yolov8n.pt
本脚本除 data 外全部相同，这样 v1→v4 的差异只能来自数据量。
"""
from ultralytics import YOLO

DATA = r"D:\yolo_test\data_v3.yaml"
PROJECT = r"D:\yolo_test\runs\detect"


def main():
    model = YOLO(r"D:\yolo_test\yolov8n.pt")
    model.train(
        data=DATA,
        epochs=50,
        imgsz=640,
        batch=16,
        patience=50,
        workers=4,
        project=PROJECT,
        name="v4_200_640",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
