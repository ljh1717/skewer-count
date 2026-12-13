import os, csv, numpy as np
import importlib.util
spec = importlib.util.spec_from_file_location("gc", r"D:/yolo_test/lab/geo_check.py")
gc = importlib.util.module_from_spec(spec); spec.loader.exec_module(gc)

A = gc.Det(os.path.join(gc.ROOT,"models","best_1280.onnx"),1280,0.40)
B = gc.Det(os.path.join(gc.ROOT,"models","best_1920.onnx"),1920,0.60)
rows = list(csv.DictReader(open(os.path.join(gc.D9,"counts.csv"),encoding="utf-8-sig")))
print(f"{'文件':<12}{'真值':>5}{'预测':>5}{'误差':>5} | 前12高分")
print("-"*104)
for r in rows:
    im = gc.load(os.path.join(gc.D9,"images",r["file"]))
    gt=int(r["count"]); bB=B.boxes(im)
    F=gc.make_feats(im,bB); sc,_=gc.robust_score(F)
    s=np.sort(sc)[::-1]
    head=" ".join(f"{v:5.1f}" for v in s[:12])
    print(f"{r['file']:<12}{gt:>5}{len(bB):>5}{len(bB)-gt:>+5} | {head}")
