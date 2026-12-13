# -*- coding: utf-8 -*-
# draw.py —— 读取预测坐标，在每根签子中心画红点，输出圆点效果图
import cv2
from pathlib import Path

# 输入：预测结果坐标 + 原图
labels_dir = Path(r"D:\yolo_test\runs\detect\predict-7\labels")
img_dir = Path(r"D:\yolo_test\my_photos")

for txt in labels_dir.glob("*.txt"):
    stem = txt.stem

    # 5 张图里有 .png 也有 .jpg，依次试
    img_path = None
    for ext in (".png", ".jpg"):
        p = img_dir / f"{stem}{ext}"
        if p.exists():
            img_path = p
            break
    if img_path is None:
        print(f"跳过 {stem}：找不到图片")
        continue

    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]

    # 每行坐标 = 一根签子，中心画红点
    count = 0
    for line in txt.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy = float(parts[1]), float(parts[2])
        x, y = int(cx * w), int(cy * h)
        cv2.circle(img, (x, y), 4, (0, 0, 255), -1)
        count += 1

    out = f"D:/yolo_test/results/dots_{stem}.jpg"
    cv2.imwrite(out, img)
    print(f"{stem}: {count} 根 -> {out}")

print("全部完成")
