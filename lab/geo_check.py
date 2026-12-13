"""几何一致性检查器 v2 —— 能不能自动揪出「模型标错的位置」。

v1 结果与教训
    区分力 AUC 0.703（弱），每张图 score>1 的框有 15~55 个（噪声太大）。
    但目视标注图发现：top-2 恰好命中了落在桌面背景上的假阳性 —— 信号是有的，
    被两个缺陷污染了：
      (1) 特征是纯「亮盘检测器」，桌面的亮斑也符合亮盘 → 必须加「端面必然成簇」的约束
      (2) 分数用全局绝对阈值，尺度漂移 → 改成 per-image 排序，只报 top-k

硬性约束
    绝不使用模型置信度。用置信度排序 = 让模型给自己判卷，分数低的它本来就过滤了，
    命中率是自我循环的假象。以下特征全部只读像素。

特征
    0 dog     中心圆中位亮度 − 环形背景中位亮度
    1 fill    中心圆内亮于盘环中值的像素占比
    2 rimcv   外圈亮度变异系数（端面外围是均一暗缝，侧壁窗口会穿过亮带）
    3 circ    框内二值化后最大连通域圆度 4πA/P²
    4 size    |log(R/median_R)|
    5 aspect  |log(w/h)|
    6 knn4    第 4 近邻中心距 / median_R  —— 真密排≈2.2，孤立点远大于此 【v2 新增，核心】
    7 out     到全体框质心的距离 / 全体 90 分位半径 —— 束外误检 【v2 新增】
    8 ovl     与已接受的更高分框的最大 IoU（重复框）
"""
import os
import sys
import csv
import math
import numpy as np
import cv2
import onnxruntime as ort

ROOT = r"D:\yolo_test"
D9 = os.path.join(ROOT, "dataset_cap")
OUT = os.path.join(ROOT, "lab_out")
IOU = 0.60

NAMES = ["dog", "fill", "rimcv", "circ", "size", "aspect", "sparse", "out", "ovl"]
DIR = np.array([-1, -1, +1, -1, +1, +1, +1, +1, +1], np.float32)
WGT = np.array([0.22, 0.16, 0.08, 0.06, 0.10, 0.04, 0.20, 0.14, 0.00], np.float32)


def load(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def nms(boxes, thr=IOU):
    if not boxes:
        return []
    a = np.array(boxes, np.float32)
    x1, y1, x2, y2, s = a.T
    ar = (x2 - x1) * (y2 - y1)
    o = s.argsort()[::-1]
    keep = []
    while o.size:
        i = o[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[o[1:]]); yy1 = np.maximum(y1[i], y1[o[1:]])
        xx2 = np.minimum(x2[i], x2[o[1:]]); yy2 = np.minimum(y2[i], y2[o[1:]])
        w = np.maximum(0, xx2 - xx1); h = np.maximum(0, yy2 - yy1)
        inter = w * h
        iou = inter / (ar[i] + ar[o[1:]] - inter + 1e-9)
        o = o[1:][iou <= thr]
    return [boxes[i] for i in keep]


def iou_xyxy(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + bb - inter + 1e-9)


class Det:
    def __init__(self, path, size, conf):
        self.s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.iname = self.s.get_inputs()[0].name
        self.size = size
        self.conf = conf

    def _lb(self, im, flip):
        h, w = im.shape[:2]
        s = min(self.size / w, self.size / h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        r = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
        if flip:
            r = r[:, ::-1]
        out = np.full((self.size, self.size, 3), 114, np.uint8)
        dx, dy = (self.size - nw) // 2, (self.size - nh) // 2
        out[dy:dy + nh, dx:dx + nw] = r
        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.transpose(rgb, (2, 0, 1))[None], s, dx, dy

    def _raw(self, out, s, dx, dy, fw=0):
        d = out[0].T
        cx, cy, w, h, sc = d[:, 0], d[:, 1], d[:, 2], d[:, 3], d[:, 4]
        m = sc >= self.conf
        cx, cy, w, h, sc = cx[m], cy[m], w[m], h[m], sc[m]
        x1 = (cx - w / 2 - dx) / s; y1 = (cy - h / 2 - dy) / s
        x2 = (cx + w / 2 - dx) / s; y2 = (cy + h / 2 - dy) / s
        if fw:
            x1, x2 = fw - x2, fw - x1
        return [(float(a), float(b), float(c), float(e), float(f))
                for a, b, c, e, f in zip(x1, y1, x2, y2, sc)]

    def boxes(self, im):
        b = []
        for k, flip in enumerate([False, True]):
            x, s, dx, dy = self._lb(im, flip)
            b += self._raw(self.s.run(None, {self.iname: x})[0], s, dx, dy,
                           0 if k == 0 else im.shape[1])
        return nms(b)


def make_feats(im, boxes):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = g.shape
    n = len(boxes)
    F = np.zeros((n, len(NAMES)), np.float32)
    if n == 0:
        return F

    a = np.array(boxes, np.float32)
    cx = (a[:, 0] + a[:, 2]) / 2
    cy = (a[:, 1] + a[:, 3]) / 2
    bw = a[:, 2] - a[:, 0]
    bh = a[:, 3] - a[:, 1]
    R = np.maximum((bw + bh) / 4, 2.0)
    medR = float(np.median(R))

    for i in range(n):
        r = float(R[i])
        L = int(round(2.2 * r)) + 1
        m = 2 * L + 1
        patch = cv2.getRectSubPix(g, (m, m), (float(cx[i]), float(cy[i])))
        if patch is None or patch.shape != (m, m):
            continue
        py, px = np.mgrid[0:m, 0:m]
        d = np.sqrt((px - L) ** 2 + (py - L) ** 2)
        core = patch[d <= 0.55 * r]
        ring = patch[(d >= 0.95 * r) & (d <= 1.40 * r)]
        if core.size < 4 or ring.size < 4:
            continue
        dc = float(np.median(core)); dr = float(np.median(ring))
        thr = (dc + dr) / 2.0

        F[i, 0] = dc - dr
        F[i, 1] = float((core > thr).mean())
        F[i, 2] = float(ring.std() / (abs(dr) + 1.0))

        bx1 = int(max(0, cx[i] - r)); by1 = int(max(0, cy[i] - r))
        bx2 = int(min(W, cx[i] + r)); by2 = int(min(H, cy[i] + r))
        roi = g[by1:by2, bx1:bx2]
        if roi.size >= 25:
            binimg = (roi > thr).astype(np.uint8)
            cnts, _ = cv2.findContours(binimg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                c = max(cnts, key=cv2.contourArea)
                ar = cv2.contourArea(c); pe = cv2.arcLength(c, True)
                if pe > 1.0 and ar > 4.0:
                    F[i, 3] = min(1.0, 4 * math.pi * ar / (pe * pe))

        F[i, 4] = abs(math.log((r + 1e-6) / (medR + 1e-6)))
        F[i, 5] = abs(math.log((bw[i] + 1e-6) / (bh[i] + 1e-6)))

    # sparse：半径 2×中位邻距内的邻居数，取倒数。
    # 原来用的是「第 4 近邻距离 / 中位半径」，在密排（桶装）场景好用，
    # 但手持扇形展开时外侧竹签本来就开，邻居天然稀疏，背景上孤悬的点
    # 只是"第 8 名"，被 7 个正常的外侧端面淹掉。
    # 换成绝对计数之后：外侧真端面周围仍有 3~5 个同伴，背景点则一个都没有。
    D = np.sqrt((cx[:, None] - cx[None, :]) ** 2 + (cy[:, None] - cy[None, :]) ** 2)
    np.fill_diagonal(D, 1e9)
    mednn = max(1.0, float(np.median(D.min(1))))
    F[:, 6] = 1.0 / np.maximum((D < 2.0 * mednn).sum(1), 0.5)

    # out：离全体质心多远（按 90 分位半径归一）
    ox, oy = float(np.median(cx)), float(np.median(cy))
    rad = np.sqrt((cx - ox) ** 2 + (cy - oy) ** 2)
    r90 = max(1.0, float(np.percentile(rad, 90)))
    F[:, 7] = rad / r90

    order = np.argsort([-b[4] for b in boxes])
    kept = []
    for i in order:
        best = 0.0
        for j in kept:
            v = iou_xyxy(boxes[i], boxes[j])
            if v > best:
                best = v
        F[i, 8] = best
        if best < 0.5:
            kept.append(int(i))

    return F


def robust_score(F):
    """用全体框的中位分布拟合（假设 >90% 是真端面），返回越大越可疑的分数。"""
    if len(F) < 5:
        return np.zeros(len(F), np.float32), np.zeros_like(F)
    med = np.median(F, axis=0)
    mad = np.median(np.abs(F - med), axis=0) * 1.4826
    mad = np.maximum(mad, 1e-2)
    Z = (F - med) / mad * DIR
    Z = np.clip(Z, 0, None)
    return (Z * WGT).sum(1), Z


def crop_sheet(im, boxes, score, flags, names, path, topk=8, cell=200):
    """把 top-k 可疑框裁出来拼成一张对照表 —— 人眼判断真假比看全图可靠。"""
    order = np.argsort(-score)[:topk]
    if len(order) == 0:
        return
    cols = min(4, len(order))
    rows = (len(order) + cols - 1) // cols
    sheet = np.full((rows * (cell + 22), cols * cell, 3), 255, np.uint8)
    for idx, i in enumerate(order):
        b = boxes[i]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        L = int(round(3.2 * max(b[2] - b[0], b[3] - b[1]))) + 4
        patch = cv2.getRectSubPix(im, (L, L), (float(cx), float(cy)))
        patch = cv2.resize(patch, (cell, cell), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.rectangle(patch, (cell // 2 - cell // 8, cell // 2 - cell // 8),
                            (cell // 2 + cell // 8, cell // 2 + cell // 8), (0, 0, 255), 1)
        r, c = divmod(idx, cols)
        y0 = r * (cell + 22)
        sheet[y0 + 22:y0 + 22 + cell, c * cell:(c + 1) * cell] = rgb
        tag = f"#{idx+1} s={score[i]:.1f}" + (" D" if flags[i] else "")
        cv2.putText(sheet, tag, (c * cell + 4, y0 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        if idx < len(names):
            cv2.putText(sheet, str(idx), (c * cell + 4, y0 + 22 + cell - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 0, 0), 1, cv2.LINE_AA)
    cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(path)


def draw(im, boxes, score, flags, topk, path):
    vis = cv2.resize(im, (1600, int(im.shape[0] * 1600 / im.shape[1])),
                     interpolation=cv2.INTER_AREA)
    sx = 1600.0 / im.shape[1]
    order = np.argsort(-score)
    hot = set(order[:topk].tolist())
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = [int(v * sx) for v in b[:4]]
        col, th = ((0, 0, 255), 3) if i in hot else ((0, 190, 0), 1)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, th)
    for rank, i in enumerate(order[:topk]):
        b = boxes[i]
        cv2.putText(vis, f"#{rank+1}", (int(b[0] * sx) - 10, max(14, int(b[1] * sx) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(path)


def main():
    want = sys.argv[1:]
    A = Det(os.path.join(ROOT, "models", "best_1280.onnx"), 1280, 0.40)
    B = Det(os.path.join(ROOT, "models", "best_1920.onnx"), 1920, 0.60)

    rows = list(csv.DictReader(open(os.path.join(D9, "counts.csv"), encoding="utf-8-sig")))
    if want:
        rows = [r for r in rows if any(w in r["file"] for w in want)]

    print(f"{'文件':<12}{'真值':>5}{'1280':>6}{'1920':>6}{'共识':>6}{'分歧':>6}"
          f"{'top3分歧':>9}{'top5分歧':>9}   top5 分数")
    print("-" * 96)

    for r in rows:
        im = load(os.path.join(D9, "images", r["file"]))
        gt = int(r["count"])
        bA = A.boxes(im)
        bB = B.boxes(im)
        if not bB:
            continue
        F = make_feats(im, bB)
        cons = np.array([any(iou_xyxy(b, c) > 0.5 for c in bA) for b in bB])
        score, Z = robust_score(F)

        order = np.argsort(-score)
        h3 = int((~cons)[order[:3]].sum())
        h5 = int((~cons)[order[:5]].sum())
        k = len(bB) - gt
        tag = r["file"].replace(".jpg", "")
        s5 = " ".join(f"{score[i]:.1f}" for i in order[:5])
        print(f"{r['file']:<12}{gt:>5}{len(bA):>6}{len(bB):>6}{int(cons.sum()):>6}"
              f"{int((~cons).sum()):>6}{h3:>5}/3{h5:>5}/5   {s5}")

        draw(im, bB, score, ~cons, 5, os.path.join(OUT, f"geo_{tag}.jpg"))
        crop_sheet(im, bB, score, ~cons, [b[4] for b in bB],
                   os.path.join(OUT, f"crop_{tag}.jpg"))

    print(f"\n输出目录 {OUT}")


if __name__ == "__main__":
    main()
