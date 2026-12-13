import os, csv, numpy as np, importlib.util
spec = importlib.util.spec_from_file_location("gc", r"D:/yolo_test/lab/geo_check.py")
gc = importlib.util.module_from_spec(spec); spec.loader.exec_module(gc)
A = gc.Det(os.path.join(gc.ROOT,"models","best_1280.onnx"),1280,0.40)
rows = list(csv.DictReader(open(os.path.join(gc.D9,"counts.csv"),encoding="utf-8-sig")))
print(f"{'文件':<12}{'真值':>5}{'预测':>5}{'误差':>5}{'top1':>7}{'gap':>7}{'报出':>5} | 前8")
for r in rows:
    im=gc.load(os.path.join(gc.D9,"images",r["file"])); gt=int(r["count"])
    bs=A.boxes(im); F=gc.make_feats(im,bs); sc,_=gc.robust_score(F)
    s=np.sort(sc)[::-1]
    if len(s)>=3:
        g=s[:-1]-s[1:]; i=int(np.argmax(g)); gm=float(g[i]); k=i+1
    else: gm=0.0; k=0
    on = "是" if (gm>1.5 and s[0]>3.0) else ""
    head=" ".join(f"{v:4.1f}" for v in s[:8])
    print(f"{r['file']:<12}{gt:>5}{len(bs):>5}{len(bs)-gt:>+5}{s[0]:>7.1f}{gm:>7.1f}{k if on else 0:>5} | {head}")
