# -*- coding: utf-8 -*-
# app.py —— 竹签计数器 v0.2 网页版（Gradio）
# 上传照片 -> YOLO 检测 -> 每根签子画红点 -> 返回效果图 + 数量
import gradio as gr
from ultralytics import YOLO
import cv2

# ========== 配置区（换模型只改这一行） ==========
MODEL_PATH = r"D:\yolo_test\runs\detect\train\weights\best.pt"
CONF = 0.31         # 置信度阈值：低于它的检测丢弃（实测最优）
IOU = 0.70          # 去重阈值。诊断阶段必须保持默认 0.70，别动！
                    # 一旦调低，就分不清重复框是模型原生输出还是被我们压掉的。
IMGSZ = 1280        # 推理分辨率长边：640 会让密集签子糊成一团，1280 实测少漏 40+ 根
DOT_RATIO = 150     # 红点半径 = 图片短边 / 这个数（自适应，大图上才不会小得看不见）
# ===============================================

print("正在加载模型...")
model = YOLO(MODEL_PATH)
print("模型加载完成")


def count_skewers(img, show_diagnostics):
    """返回计数图；诊断模式会额外画出每个 YOLO 原始检测框和置信度。"""
    # Gradio 给的是 RGB，OpenCV/ultralytics 按 BGR 处理，先转
    img = img[:, :, ::-1].copy()

    results = model.predict(img, conf=CONF, iou=IOU, imgsz=IMGSZ, verbose=False)

    # 点的大小跟着图走：小图上不至于糊成一片，大图上又看得见
    dot_r = max(8, min(img.shape[0], img.shape[1]) // DOT_RATIO)

    n = 0
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])   # 框的左上、右下角
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2  # 框中心
            n += 1
            # 白色描边让红点不会淹没在浅色竹签端面中。
            cv2.circle(img, (cx, cy), dot_r + 3, (255, 255, 255), -1)
            cv2.circle(img, (cx, cy), dot_r, (0, 0, 255), -1)
            if show_diagnostics:
                confidence = float(box.conf[0])
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    img, f"#{n} {confidence:.2f}", (x1, max(20, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
                    cv2.LINE_AA,
                )

    # 转回 RGB 给 Gradio 显示
    return img[:, :, ::-1], f"检测到 {n} 根签子"


demo = gr.Interface(
    fn=count_skewers,
    inputs=[
        gr.Image(type="numpy", label="上传签子照片"),
        gr.Checkbox(label="显示诊断框、序号与置信度", value=False),
    ],
    outputs=[gr.Image(label="识别结果", height=760), gr.Textbox(label="计数结果")],
    title="竹签计数器 v0.2",
    description="上传照片，AI 自动数签子。模型：YOLOv8n 微调（Roboflow skewer 数据集）",
)

if __name__ == "__main__":
    # 局域网访问：手机连同一 WiFi，浏览器开 http://本机IP:7860
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate", neutral_hue="slate"),
    )
