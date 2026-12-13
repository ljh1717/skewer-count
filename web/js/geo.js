/* 几何可疑度：在模型标出的点里，找出「看起来不像竹签端面」的那几个。
 *
 * 为什么不用置信度
 *   用置信度排序等于让模型给自己判卷 —— 它分数低的地方本来就被阈值滤掉了，
 *   再拿剩下的人来挑，挑出来的全是"模型自己也不太确定"的，等于循环论证。
 *   所以这里只看像素：亮盘响应、中心填充率、外圈均匀度、尺寸一致性、密排间距、离群距离。
 *
 * 六个特征（越大越可疑的方向已统一）
 *   dog    中心圆中位亮度 − 环形背景中位亮度。真端面是亮盘，值大；值小=没有亮盘
 *   fill   中心圆内亮于盘环中值的像素占比。端面实心接近 1，侧壁亮带只占一条
 *   rimcv  外圈亮度变异系数。端面外围是均一暗缝，侧壁窗口的外圈会穿过亮带
 *   size   |ln(R / 全图中位半径)|。同一束竹签粗细接近，差太多可疑
 *   knn4   第 4 近邻中心距 / 中位半径。密排结构里很稳定，落单的会很大
 *   out    到点群质心的距离 / 90 分位半径。束外的误检
 *
 * 判据不用固定阈值，用「断层」：正常图上分数从高到低平滑下滑，
 * 混进假阳性时序列会出现一个明显跳变。跳变处切一刀，前面的就是待确认项。
 */

const MIN_GAP = 1.5;      // 断层至少这么大才算数
const MIN_TOP = 3.0;      // 最高分太低就别报了（整张图都"平"，说明没异常）
const MAX_FLAG = 6;       // 一张图最多提示几个，再多用户就不看了

/** 灰度化。用 Uint8 而不是 Float32 —— 4000×3000 的照片能省下 36 MB */
function toGray(img) {
  const W = img.naturalWidth;
  const H = img.naturalHeight;
  const c = document.createElement('canvas');
  c.width = W;
  c.height = H;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0);
  const d = ctx.getImageData(0, 0, W, H).data;
  const g = new Uint8Array(W * H);
  // 整数近似（77/150/29 >> 8），比浮点乘法快，误差 <1 灰阶，够用
  for (let i = 0, j = 0; j < g.length; i += 4, j++) {
    g[j] = (d[i] * 77 + d[i + 1] * 150 + d[i + 2] * 29) >> 8;
  }
  return { g, W, H };
}

/** 用 256 桶直方图求中位数，O(256)，比排序快一个量级 */
function histMedian(hist, n) {
  const half = n / 2;
  let acc = 0;
  for (let v = 0; v < 256; v++) {
    acc += hist[v];
    if (acc >= half) return v;
  }
  return 255;
}

/** 单个点的前四个特征（后两个是全图相关的，在外面算） */
function pointFeat(g, W, H, p, medR, coreH, ringH, o, fv) {
  const R = Math.max((p.w + p.h) / 4, 2);
  const L = Math.round(2.2 * R) + 1;
  const cx = Math.round(p.x);
  const cy = Math.round(p.y);
  const rc2 = (0.55 * R) ** 2;
  const ri2 = (0.95 * R) ** 2;
  const ro2 = (1.4 * R) ** 2;

  coreH.fill(0);
  ringH.fill(0);
  let nc = 0;
  let nr = 0;
  let rSum = 0;
  let rSq = 0;

  for (let dy = -L; dy <= L; dy++) {
    const y = cy + dy;
    if (y < 0 || y >= H) continue;
    const row = y * W;
    for (let dx = -L; dx <= L; dx++) {
      const x = cx + dx;
      if (x < 0 || x >= W) continue;
      const d2 = dx * dx + dy * dy;
      const v = g[row + x];
      if (d2 <= rc2) {
        coreH[v]++;
        nc++;
      } else if (d2 >= ri2 && d2 <= ro2) {
        ringH[v]++;
        nr++;
        rSum += v;
        rSq += v * v;
      }
    }
  }

  if (nc < 8 || nr < 8) {
    fv[o] = NaN;
    return;
  }

  const cMed = histMedian(coreH, nc);
  const rMed = histMedian(ringH, nr);
  const thr = (cMed + rMed) / 2;

  let over = 0;
  for (let v = Math.ceil(thr); v < 256; v++) over += coreH[v];

  const rMean = rSum / nr;
  const rVar = Math.max(0, rSq / nr - rMean * rMean);

  fv[o] = cMed - rMed;                                            // dog
  fv[o + 1] = over / nc;                                          // fill
  fv[o + 2] = Math.sqrt(rVar) / (Math.abs(rMed) + 1);             // rimcv
  fv[o + 3] = Math.abs(Math.log(R / medR));                       // size
}

const median = (a) => {
  if (!a.length) return 0;
  const s = Float64Array.from(a).sort();
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

/**
 * @param {HTMLImageElement} img
 * @param {Array<{x:number,y:number,w?:number,h?:number}>} points
 * @param {(p:object)=>boolean} [accept]
 *   只判断哪些点。框外的点不计数、也不画出来，报了只会让用户点进一个空画面。
 * @returns {{scores:Float32Array, flagged:number[], gap:number, reason:string[]}}
 *   flagged 是「建议确认」的下标，按可疑度从高到低
 */
export function analyzeSuspicion(img, points, accept) {
  const n = points.length;
  const empty = { scores: new Float32Array(n), flagged: [], gap: 0, reason: [] };
  // 少于 8 个点时统计量不稳，MAD 会爆掉，直接不判断
  if (n < 8) return empty;

  // 只有带框尺寸、且在计数范围内的点才参与
  const idx = [];
  for (let i = 0; i < n; i++) {
    const p = points[i];
    if (!(p.w > 0 && p.h > 0)) continue;
    if (accept && !accept(p)) continue;
    idx.push(i);
  }
  if (idx.length < 8) return empty;

  const { g, W, H } = toGray(img);

  const Rs = idx.map((i) => Math.max((points[i].w + points[i].h) / 4, 2));
  const medR = median(Rs);

  const m = idx.length;
  const F = new Float32Array(m * 6);
  const coreH = new Uint32Array(256);
  const ringH = new Uint32Array(256);

  for (let k = 0; k < m; k++) {
    pointFeat(g, W, H, points[idx[k]], medR, coreH, ringH, k * 6, F);
  }

  const X = idx.map((i) => points[i].x);
  const Y = idx.map((i) => points[i].y);

  // sparse：半径 2×中位邻距内的邻居数，取倒数。
  // 早先用的是「第 4 近邻距离 / 中位半径」，那在桶装密排下很好用，
  // 但手持扇形展开时外侧竹签本来就开、邻居天然稀疏，背景上真正孤悬的点
  // 只能排到第 8 名，被 7 个正常的边缘端面淹掉。
  // 换成绝对计数：边缘真端面周围好歹还有 3~5 个同伴，背景点则一个都没有。
  const nnAll = [];
  for (let a = 0; a < m; a++) {
    let best = Infinity;
    for (let b = 0; b < m; b++) {
      if (a === b) continue;
      const dx = X[a] - X[b];
      const dy = Y[a] - Y[b];
      const d2 = dx * dx + dy * dy;
      if (d2 < best) best = d2;
    }
    nnAll.push(Math.sqrt(best));
  }
  const medNN = Math.max(1, median(nnAll));
  const r2 = (2 * medNN) ** 2;
  for (let a = 0; a < m; a++) {
    let cnt = 0;
    for (let b = 0; b < m; b++) {
      if (a === b) continue;
      const dx = X[a] - X[b];
      const dy = Y[a] - Y[b];
      if (dx * dx + dy * dy < r2) cnt++;
    }
    F[a * 6 + 4] = 1 / Math.max(cnt, 0.5);
  }

  // out：到质心的距离 / 90 分位半径
  const ox = median(X);
  const oy = median(Y);
  const rad = X.map((x, i) => Math.hypot(x - ox, Y[i] - oy)).sort((u, v) => u - v);
  const r90 = Math.max(rad[Math.floor(rad.length * 0.9)] || 1, 1);
  for (let a = 0; a < m; a++) {
    F[a * 6 + 5] = Math.hypot(X[a] - ox, Y[a] - oy) / r90;
  }

  // 稳健标准化：中位数 + MAD，再用方向系数统一成「越大越可疑」
  const DIR = [-1, -1, 1, 1, 1, 1];
  const WGT = [0.24, 0.18, 0.09, 0.11, 0.22, 0.16];
  const med = [];
  const mad = [];
  for (let c = 0; c < 6; c++) {
    const col = [];
    for (let a = 0; a < m; a++) col.push(F[a * 6 + c]);
    const mc = median(col);
    med.push(mc);
    mad.push(Math.max(median(col.map((v) => Math.abs(v - mc))) * 1.4826, 1e-2));
  }

  const scores = new Float32Array(n);
  const raw = new Float32Array(m);
  for (let a = 0; a < m; a++) {
    let s = 0;
    for (let c = 0; c < 6; c++) {
      const z = ((F[a * 6 + c] - med[c]) / mad[c]) * DIR[c];
      if (z > 0) s += z * WGT[c];
    }
    raw[a] = Number.isFinite(s) ? s : 0;
    scores[idx[a]] = raw[a];
  }

  // 断层切分
  const sorted = Float32Array.from(raw).sort().reverse();
  let cut = 0;
  let gap = 0;
  for (let i = 0; i < sorted.length - 1; i++) {
    const d = sorted[i] - sorted[i + 1];
    if (d > gap) {
      gap = d;
      cut = i + 1;
    }
  }

  if (!(gap >= MIN_GAP && sorted[0] >= MIN_TOP)) {
    return { scores, flagged: [], gap, reason: [] };
  }
  cut = Math.min(cut, MAX_FLAG);

  // 按分数定位回原始下标
  const order = Array.from({ length: m }, (_, i) => i).sort((a, b) => raw[b] - raw[a]);
  const flagged = order.slice(0, cut).map((a) => idx[a]);

  return { scores, flagged, gap, reason: describe(flagged.map((_, j) => order[j]), F, med, mad, cut) };
}

/** 给每个待确认项一句人话 —— 用户需要知道「该看什么」，不是看统计量 */
function describe(orderIdx, F, med, mad, cut) {
  const NAMES = ['dog', 'fill', 'rimcv', 'size', 'sparse', 'out'];
  const TEXT = {
    dog: '这里没有亮盘，可能不是端面',
    fill: '框里不是实心的',
    rimcv: '边缘不整齐，像侧壁',
    size: '大小和别的不一样',
    sparse: '周围一根签子都没有，落在外面了',
    out: '跑到签子堆外面了',
  };
  const DIR = [-1, -1, 1, 1, 1, 1];
  const out = [];
  for (let j = 0; j < cut; j++) {
    const a = orderIdx[j];
    let bestC = 0;
    let bestZ = 0;
    for (let c = 0; c < 6; c++) {
      const z = ((F[a * 6 + c] - med[c]) / mad[c]) * DIR[c];
      if (z > bestZ) {
        bestZ = z;
        bestC = c;
      }
    }
    out.push(TEXT[NAMES[bestC]]);
  }
  return out;
}
