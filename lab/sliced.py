"""切片推理：把大图切开，每片单独放大检测，再合并。

为什么需要它
    4000x3000 的图里端面只有约 25px，整图缩到 1920 后剩 12px —— 正是 YOLO
    最弱的小目标区间。切成 2x2 后每片 2000x1500，缩到 1920 几乎 1:1，
    端面保持 25px，召回率应该能上去。

    之前直接切块测试失败过（MAE 89），原因是模型只认识一个尺度，
    放大 2 倍就不认识了。这次训练用了 scale=0.9（即 0.1x~1.9x），
    前提才算具备。

合并去重
    相邻切片有重叠，同一个端面会被检到两次。用全局 NMS 合并，IoU 阈值 0.55
    （比整图推理的 0.60 略严，避免切片边界上的重复框被算成两根）。
"""
import numpy as np


def iou_xyxy(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1); ih = max(0.0, y2 - y1)
    inter = iw * ih
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + bb - inter + 1e-9)


def nms(boxes, thr=0.55):
    if not boxes:
        return []
    order = sorted(range(len(boxes)), key=lambda i: -boxes[i][4])
    keep = []
    while order:
        i = order[0]
        keep.append(boxes[i])
        rest = []
        for j in order[1:]:
            if iou_xyxy(boxes[i], boxes[j]) <= thr:
                rest.append(j)
        order = rest
    return keep


def merge_by_center(boxes, ratio=0.70):
    """
    按中心距合并重复框。

    为什么不用 NMS：切片推理时同一个端面在相邻两片里被检到两次，两次的框
    大小相近但位置有十几像素的偏移，IoU 往往只有 0.3~0.5，NMS 合不掉。
    而端面是密排的，相邻两根的中心距约等于一个直径 —— 所以只要把判定阈值
    卡在「中心距 < 0.7 个直径」，就能合并重复又不会误吃邻居。
    """
    if not boxes:
        return []
    R = float(np.median([(b[2] - b[0] + b[3] - b[1]) / 4 for b in boxes]))
    thr = ratio * 2 * R
    order = sorted(range(len(boxes)), key=lambda i: -boxes[i][4])
    keep = []
    for i in order:
        xi = (boxes[i][0] + boxes[i][2]) / 2
        yi = (boxes[i][1] + boxes[i][3]) / 2
        dup = False
        for j in keep:
            xj = (boxes[j][0] + boxes[j][2]) / 2
            yj = (boxes[j][1] + boxes[j][3]) / 2
            if ((xi - xj) ** 2 + (yi - yj) ** 2) ** 0.5 < thr:
                dup = True
                break
        if not dup:
            keep.append(i)
    return [boxes[i] for i in keep]


def tiles_xy(W, H, n, overlap):
    """把 W×H 切成 n×n 块，相邻块重叠 overlap 比例。返回 [(x1,y1,x2,y2), ...]"""
    tw = W / n
    th = H / n
    pad_x = tw * overlap
    pad_y = th * overlap
    out = []
    for i in range(n):
        for j in range(n):
            x1 = max(0, int(tw * j - pad_x))
            y1 = max(0, int(th * i - pad_y))
            x2 = min(W, int(tw * (j + 1) + pad_x))
            y2 = min(H, int(th * (i + 1) + pad_y))
            if x2 - x1 > 8 and y2 - y1 > 8:
                out.append((x1, y1, x2, y2))
    return out


def sliced_boxes(det, im, n=2, overlap=0.12, ratio=0.70):
    """n×n 切片推理，返回原图坐标系的框列表 [(x1,y1,x2,y2,score), ...]"""
    H, W = im.shape[:2]
    allb = []
    for (x1, y1, x2, y2) in tiles_xy(W, H, n, overlap):
        crop = im[y1:y2, x1:x2]
        for b in det.boxes(crop):
            allb.append((b[0] + x1, b[1] + y1, b[2] + x1, b[3] + y1, b[4]))
    return merge_by_center(allb, ratio)
