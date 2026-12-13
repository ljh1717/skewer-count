"""随机抽样审计：模型标出的框里，到底有多大比例不是端面。
注意：之前看的是检查器挑出的 top-8（有偏样本），这里是无偏随机抽样。"""
import os, csv, numpy as np, cv2, importlib.util
spec = importlib.util.spec_from_file_location("gc", r"D:/yolo_test/lab/geo_check.py")
gc = importlib.util.module_from_spec(spec); spec.loader.exec_module(gc)
B = gc.Det(os.path.join(gc.ROOT,"models","best_1920.onnx"),1920,0.60)
rows = list(csv.DictReader(open(os.path.join(gc.D9,"counts.csv"),encoding="utf-8-sig")))
rng = np.random.default_rng(20261112)

CELL=190; COLS=6
picks=[]
for r in rows:
    im = gc.load(os.path.join(gc.D9,"images",r["file"]))
    bs = B.boxes(im)
    idx = rng.choice(len(bs), size=4, replace=False)
    for j in idx: picks.append((r["file"], im, bs[j]))

rows_n=(len(picks)+COLS-1)//COLS
sheet=np.full((rows_n*(CELL+24), COLS*CELL, 3), 255, np.uint8)
for n,(fn,im,b) in enumerate(picks):
    cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
    L=int(round(4.0*max(b[2]-b[0],b[3]-b[1])))+6
    p=cv2.getRectSubPix(im,(L,L),(float(cx),float(cy)))
    p=cv2.resize(p,(CELL,CELL),interpolation=cv2.INTER_CUBIC)
    h=CELL//8
    p=cv2.rectangle(p,(CELL//2-h,CELL//2-h),(CELL//2+h,CELL//2+h),(0,0,255),1)
    rr,cc=divmod(n,COLS); y0=rr*(CELL+24)
    sheet[y0+24:y0+24+CELL, cc*CELL:(cc+1)*CELL]=p
    cv2.putText(sheet,f"{n+1} {fn[:2]}",(cc*CELL+4,y0+17),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),1,cv2.LINE_AA)
cv2.imencode(".jpg",sheet,[int(cv2.IMWRITE_JPEG_QUALITY),93])[1].tofile(os.path.join(gc.ROOT,"lab_out","audit_random.jpg"))
print(f"共 {len(picks)} 个随机框 -> lab_out/audit_random.jpg")
for n,(fn,im,b) in enumerate(picks):
    print(f"  #{n+1:<3}{fn}")
