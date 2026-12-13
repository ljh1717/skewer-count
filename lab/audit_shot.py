"""从用户截图里提取红点坐标，分析那个落在衣服上的点为什么没被标为可疑。
   只用位置特征（不受红点像素污染影响）。"""
import numpy as np, cv2, sys

p = sys.argv[1] if len(sys.argv) > 1 else r"C:/Users/luojiahong/.workbuddy/clipboard-images/clipboard-2026-11-12T07-15-40-311Z-9212f76d.jpg"
img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
H, W = img.shape[:2]
print("截图尺寸", W, "x", H)

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
m = cv2.inRange(hsv, (0, 130, 130), (10, 255, 255)) | cv2.inRange(hsv, (170, 130, 130), (180, 255, 255))
m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)

pts = []
for i in range(1, n):
    a = st[i, cv2.CC_STAT_AREA]
    if 12 <= a <= 400:
        pts.append((float(cen[i][0]), float(cen[i][1])))
pts = np.array(pts)
print("检出红点", len(pts))

D = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
np.fill_diagonal(D, 1e9)
nn = D.min(1)
med_nn = float(np.median(nn))
print(f"最近邻中位距 {med_nn:.1f}px  -> 估算端面半径 R≈{med_nn/2:.1f}px")

k = min(6, len(pts) - 1)
order = np.argsort(D, axis=1)
knn = np.take_along_axis(D, order[:, :k], axis=1)[:, -1]
nbr = order[:, :k]
lof = knn / (np.median(knn[nbr], axis=1) + 1e-6)

# 旧特征：第4近邻 / 中位半径
k4 = min(4, len(pts) - 1)
knn4 = np.take_along_axis(D, order[:, :k4], axis=1)[:, -1] / (med_nn / 2)

# 左下角那个点：找 y 最大（最靠下）且 x 偏小的
cand = np.where((pts[:, 0] < W * 0.35))[0]
idx_bad = cand[np.argmax(pts[cand][:, 1])]
print(f"\n疑似误检点 #{idx_bad}: ({pts[idx_bad][0]:.0f}, {pts[idx_bad][1]:.0f})")
print(f"  最近邻距 {nn[idx_bad]:.1f}px = {nn[idx_bad]/med_nn:.2f} × 中位")
print(f"  旧特征 knn4/medR = {knn4[idx_bad]:.2f}   （全图中位 {np.median(knn4):.2f}）")
print(f"  新特征 LOF      = {lof[idx_bad]:.2f}   （全图中位 {np.median(lof):.2f}）")

r_old = (knn4 > knn4[idx_bad]).sum() + 1
r_new = (lof > lof[idx_bad]).sum() + 1
print(f"  在旧特征里的排名 {r_old}/{len(pts)}     在新特征里的排名 {r_new}/{len(pts)}")

print("\n旧特征 top8:", " ".join(f"{v:.1f}" for v in np.sort(knn4)[::-1][:8]))
print("新特征 top8:", " ".join(f"{v:.1f}" for v in np.sort(lof)[::-1][:8]))
