"""旋转 TTA：把图转 0/90/180/270 各推一遍，框转回来合并。

为什么可能有用的
    现在的 TTA 只有水平镜像一遍。端面是圆形的，旋转不变性很强，
    所以 4 个方向应该比 2 个方向看到更多不同的端面。
    而且模型的错误在不同朝向上不完全相关 —— 这正是集成能提升全对率的原因。

坐标变换（np.rot90 逆时针）
    k=0:  (x, y) -> (x, y)
    k=1:  (x, y) -> (y, W-1-x)
    k=2:  (x, y) -> (W-1-x, H-1-y)
    k=3:  (x, y) -> (H-1-y, x)
反向同理，只是把 W/H 换成对应新图的宽高。
"""
import numpy as np
import importlib.util

spec = importlib.util.spec_from_file_location("sl", r"D:\yolo_test\lab\sliced.py")
sl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sl)


def _rot_box(b, k, W, H):
    """把 k=0..3 旋转图上的框，转回原图坐标。b=(x1,y1,x2,y2,s)"""
    x1, y1, x2, y2, s = b
    if k == 0:
        return b
    if k == 1:      # 新图尺寸 (H, W)：x'=y, y'=W-1-x
        return (W - 1 - y2, x1, W - 1 - y1, x2, s)
    if k == 2:
        return (W - 1 - x2, H - 1 - y2, W - 1 - x1, H - 1 - y1, s)
    # k == 3    新图尺寸 (H, W)：x'=H-1-y, y'=x
    return (y1, H - 1 - x2, y2, H - 1 - x1, s)


def boxes_rot(det, im, ks=(0, 1, 2, 3), ratio=0.70):
    H, W = im.shape[:2]
    allb = []
    for k in ks:
        r = im if k == 0 else np.ascontiguousarray(np.rot90(im, k))
        for b in det.boxes(r):
            allb.append(_rot_box(b, k, W, H))
    return sl.merge_by_center(allb, ratio)
