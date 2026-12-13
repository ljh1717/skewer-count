"""6 特征版（去掉 circ / aspect），与浏览器实现保持一致，用来标定 JS 阈值。"""
import os, csv, numpy as np, importlib.util
spec = importlib.util.spec_from_file_location("gc", r"D:/yolo_test/lab/geo_check.py")
gc = importlib.util.module_from_spec(spec); spec.loader.exec_module(gc)

IDX=[0,1,2,4,6,7]                      # dog fill rimcv size knn4 out
DIR6=np.array([-1,-1,+1,+1,+1,+1],np.float32)
W6 =np.array([0.24,0.18,0.09,0.11,0.22,0.16],np.float32)

def score6(F):
    F6=F[:,IDX]
    med=np.median(F6,axis=0)
    mad=np.maximum(np.median(np.abs(F6-med),axis=0)*1.4826,1e-2)
    Z=np.clip((F6-med)/mad*DIR6,0,None)
    return (Z*W6).sum(1)

A=gc.Det(os.path.join(gc.ROOT,"models","best_1280.onnx"),1280,0.40)
rows=list(csv.DictReader(open(os.path.join(gc.D9,"counts.csv"),encoding="utf-8-sig")))
print(f"{'文件':<12}{'真值':>5}{'预测':>5}{'误差':>5}{'top1':>7}{'gap':>7}{'报出':>5} | 前8")
tot=0
for r in rows:
    im=gc.load(os.path.join(gc.D9,"images",r["file"])); gt=int(r["count"])
    bs=A.boxes(im); F=gc.make_feats(im,bs); sc=score6(F)
    s=np.sort(sc)[::-1]
    g=s[:-1]-s[1:] if len(s)>=3 else np.array([0.0])
    i=int(np.argmax(g)); gm=float(g[i]); k=i+1
    on = (gm>1.5 and s[0]>3.0)
    if on: tot+=k
    head=" ".join(f"{v:4.1f}" for v in s[:8])
    print(f"{r['file']:<12}{gt:>5}{len(bs):>5}{len(bs)-gt:>+5}{s[0]:>7.1f}{gm:>7.1f}{(k if on else 0):>5} | {head}")
print(f"合计提示 {tot} 个")
