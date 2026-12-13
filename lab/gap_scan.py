import os, numpy as np, importlib.util
spec = importlib.util.spec_from_file_location("gc", r"D:/yolo_test/lab/geo_check.py")
gc = importlib.util.module_from_spec(spec); spec.loader.exec_module(gc)

gt=[l.split() for l in open(r"D:/yolo_test/eval_set/gt.txt",encoding="utf-8") if l.strip()]
B = gc.Det(os.path.join(gc.ROOT,"models","best_1920.onnx"),1920,0.60)
A = gc.Det(os.path.join(gc.ROOT,"models","best_1280.onnx"),1280,0.40)

def gapcut(s):
    if len(s)<3: return 0,0.0
    g=s[:-1]-s[1:]; i=int(np.argmax(g))
    return i+1, float(g[i])

for name,D in (("1920(候选)",B),("1280(现役)",A)):
    trig=[]; errs=[]
    for fn,c in gt:
        p=os.path.join(r"D:/yolo_test/eval_set/clean",fn)
        if not os.path.exists(p): continue
        im=gc.load(p); n=len(D.boxes(im))
        F=gc.make_feats(im,D.boxes(im)); sc,_=gc.robust_score(F)
        s=np.sort(sc)[::-1]
        k,gm=gapcut(s)
        on = (gm>1.5 and s[0]>3.0)
        trig.append((fn,int(c),n- int(c),float(s[0]),gm,k,on))
        errs.append(n-int(c))
    on=[t for t in trig if t[6]]
    print(f"\n=== {name} 旧49张（有效 {len(trig)}）===")
    print(f"  触发提示: {len(on)}/{len(trig)} 张  ({len(on)/max(1,len(trig))*100:.0f}%)")
    print(f"  平均报出框数(触发图): {np.mean([t[5] for t in on]) if on else 0:.1f}")
    print("  触发清单(文件名 真值 误差 top1 gap 报出):")
    for t in on: print(f"    {t[0]:<22}{t[1]:>5}{t[2]:>+5}{t[3]:>8.1f}{t[4]:>7.1f}{t[5]:>5}")
