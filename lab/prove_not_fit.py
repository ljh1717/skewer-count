"""证明模型不是「凑数字」：把图切半，看计数是否跟着掉一半。"""
import os, numpy as np, importlib.util
spec = importlib.util.spec_from_file_location("gc", r"D:/yolo_test/lab/geo_check.py")
gc = importlib.util.module_from_spec(spec); spec.loader.exec_module(gc)
B = gc.Det(os.path.join(gc.ROOT,"models","best_1920.onnx"),1920,0.60)
OUT = os.path.join(gc.ROOT,"lab_out")

def centers(bs): return np.array([[(b[0]+b[2])/2,(b[1]+b[3])/2] for b in bs])

for fn, gt in [("06_150.jpg",150), ("03_100.jpg",100)]:
    im = gc.load(os.path.join(gc.D9,"images",fn))
    bs = B.boxes(im)
    c = centers(bs)
    mx, my = float(np.median(c[:,0])), float(np.median(c[:,1]))
    print(f"\n=== {fn}  真值 {gt}  整图输出 {len(bs)} ===")
    print(f"  中位中心 x={mx:.0f} y={my:.0f}   图尺寸 {im.shape[1]}x{im.shape[0]}")
    # 期望值：按检测框中心落在该半区的个数（仅作方向参考）
    exp_l = int((c[:,0] < mx).sum()); exp_r = len(bs)-exp_l
    exp_t = int((c[:,1] < my).sum()); exp_b = len(bs)-exp_t
    print(f"  参考：左半应有约 {exp_l} 根，右半约 {exp_r} 根，上半约 {exp_t}，下半约 {exp_b}")
    for tag, x1,y1,x2,y2 in [("裁左半",0,0,int(mx),im.shape[0]),
                             ("裁右半",int(mx),0,im.shape[1],im.shape[0]),
                             ("裁上半",0,0,im.shape[1],int(my)),
                             ("裁下半",0,int(my),im.shape[1],im.shape[0])]:
        sub = im[y1:y2, x1:x2]
        n = len(B.boxes(sub))
        cv2im = __import__("cv2")
        cv2im.imencode(".jpg", sub, [int(cv2im.IMWRITE_JPEG_QUALITY),90])[1].tofile(
            os.path.join(OUT, f"cut_{fn.replace('.jpg','')}_{tag}.jpg"))
        print(f"  {tag}: 输出 {n:>4}")
