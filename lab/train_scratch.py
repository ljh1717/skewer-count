"""从零训练 1920，验证「之前是从 1280 微调的，底子不好」这个假设。

和前一次的差别只有三处，但都是冲着「最后那一根」去的：

  1. 不再从 v3（1280 微调版）继续微调，改从 COCO 的 yolov8n.pt 重学。
     上一次 1920 只训了 40 轮、且继承了 1280 的尺度先验，可能是它
     「切块放大就崩」的原因。
  2. 轮次 40 → 80，lr0 用标准值 0.01（微调时用的是 0.005）。
  3. scale 保持 0.9（等于 0.1x~1.9x 随机缩放），mosaic 晚关（close_mosaic=15），
     让它多见一些拼接后的尺度组合 —— 这是后面切片推理能用起来的前提。

评估仍然不信 val（泄漏），只看 dataset_cap 的 9 张独立真值。
"""
import os
from ultralytics import YOLO

ROOT = r"D:\yolo_test"
BASE = os.path.join(ROOT, "yolov8n.pt")
NAME = "v6_1920_scratch"


def main():
    assert os.path.exists(BASE), BASE
    m = YOLO(BASE)
    m.train(
        data=os.path.join(ROOT, "data_v3.yaml"),
        imgsz=1920,
        epochs=80,
        batch=4,
        scale=0.9,
        mosaic=1.0,
        close_mosaic=15,
        lr0=0.01,
        lrf=0.01,
        warmup_epochs=3,
        patience=25,
        workers=4,
        device=0,
        amp=True,
        project=os.path.join(ROOT, "runs", "detect"),
        name=NAME,
        exist_ok=True,
        plots=False,
    )
    print("BEST:", os.path.join(ROOT, "runs", "detect", NAME, "weights", "best.pt"))


if __name__ == "__main__":
    main()
