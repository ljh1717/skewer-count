"""比较三种离群判据在「扇形展开」场景下的区分力。"""
import numpy as np, cv2, sys
p = sys.argv[1] if len(sys.argv) > 1 else r"C:/Users/luojiahong/.workbuddy/clipboard-images/clipboard-2026-11-12T07-15-40-311Z-9212f76d.jpg"
img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
H, W = img.shape[:2]
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
m = cv2.inRange(hsv, (0,130,130), (10,255,255)) | cv2.inRange(hsv, (170,130,130), (180,255,255))
m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
pts = np.array([(cen[i][0], cen[i][1]) for i in range(1, n) if 12 <= st[i, cv2.CC_STAT_AREA] <= 400])

D = np.linalg.norm(pts[:,None,:]-pts[None,:,:], axis=2); np.fill_diagonal(D, 1e9)
nn = D.min(1); med = float(np.median(nn))
k4 = min(4, len(pts)-1); order = np.argsort(D, axis=1)
knn4 = np.take_along_axis(D, order[:,:k4], axis=1)[:,-1] / (med/2)

# 局部点数：半径 2.5×中位邻距内的点数
for mult in (2.0, 2.5, 3.0):
    r = mult * med
    cnt = (D < r).sum(axis=1).astype(float)
    inv = 1.0 / np.maximum(cnt, 0.5)
    cand = np.where(pts[:,0] < W*0.35)[0]
    bad = cand[np.argmax(pts[cand][:,1])]
    print(f"r={mult}×中位邻距: 该点邻居数={int(cnt[bad])}  排名={int((inv > inv[bad]).sum())+1}/{len(pts)}  "
          f"中位邻居数={np.median(cnt):.0f}  倒数top3={np.sort(inv)[::-1][:3].round(3)}")

# 综合：knn4 z + 密度 z
cand = np.where(pts[:,0] < W*0.35)[0]; bad = cand[np.argmax(pts[cand][:,1])]
r = 2.5*med; cnt = (D < r).sum(axis=1).astype(float)
inv = 1.0/np.maximum(cnt, 0.5)
def z(v):
    md = np.median(v); mad = max(np.median(np.abs(v-md))*1.4826, 1e-6); return (v-md)/mad
comb = 0.4*z(knn4) + 0.6*z(inv)
print(f"\n组合特征: 该点={comb[bad]:.2f} 中位={np.median(comb):.2f} 排名={int((comb>comb[bad]).sum())+1}/{len(pts)}")
print("组合 top10 分数:", " ".join(f"{v:.1f}" for v in np.sort(comb)[::-1][:10]))
print("top10 坐标:", [f"({pts[i][0]:.0f},{pts[i][1]:.0f})" for i in np.argsort(comb)[::-1][:10]])
print(f"误检点坐标: ({pts[bad][0]:.0f},{pts[bad][1]:.0f})")
