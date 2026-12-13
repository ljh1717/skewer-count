"""第二轮训练：公开数据集 147 张 + 用户实拍 32 张，分辨率 1280。

Windows 下 DataLoader 用 spawn 启动子进程，必须把训练代码放进
if __name__ == '__main__' 里面，否则子进程会重新执行整个文件导致崩溃。
"""
from ultralytics import YOLO
import torch


def main():
    print("CUDA 可用:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("显卡:", torch.cuda.get_device_name(0))

    model = YOLO(r"D:\yolo_test\runs\detect\train\weights\best.pt")

    model.train(
        data=r"D:\yolo_test\data_v2.yaml",
        epochs=80,
        imgsz=1280,
        batch=8,
        optimizer="AdamW",
        lr0=0.002,
        lrf=0.01,
        patience=30,
        workers=4,
        project=r"D:\yolo_test\runs\detect",
        name="train_v2",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
