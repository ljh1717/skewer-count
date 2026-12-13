/* 后处理 —— 与安卓 SkewerDetector.java 的 postProcess() 一一对应
 * CONF / IOU 两个常量必须和安卓端一致，否则同一张图两边数字会不一样。 */

/** 置信度阈值，低于此值的框丢弃。
 *  0.40 是在 58 张带真值图上扫出来的最优点（0.31 会让每张图多出 1~2 个低分误检）。 */
export const CONF = 0.40;

/**
 * 每个输入尺寸各自的最优阈值。
 * 2560 因为端面更大、特征更清晰，噪声框也更多，阈值要收到 0.60 才干净。
 * 这两个数字和 Python 侧的评估脚本必须保持一致，否则同一张图两边数出来的不一样。
 */
export const CONF_BY_SIZE = { 1280: 0.40, 2560: 0.60 };

/** NMS 交并比阈值 */
export const IOU = 0.70;
/**
 * 两遍识别（原图 + 左右镜像）合并时的 NMS 阈值。
 *
 * 比单遍的 0.70 更严，因为同一根签子在两遍里各出一个框，
 * 位置会差一点，IoU 通常落在 0.6~0.7 —— 用 0.70 合不掉，会变成两个点。
 * 0.60 是 49 张带真值图上扫出来的最优点。
 */
export const MERGE_IOU = 0.60;
/** NMS 之前最多保留的候选数，防止极端图片把 O(n²) 拖死 */
const MAX_CAND = 6000;

/**
 * IoU 计算
 * @param {number[]} a [x1,y1,x2,y2,conf]
 * @param {number[]} b
 */
function iou(a, b) {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const iw = x2 - x1;
  const ih = y2 - y1;
  if (iw <= 0 || ih <= 0) return 0;
  const inter = iw * ih;
  const ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return ua <= 0 ? 0 : inter / ua;
}

/**
 * 把模型原始输出转成原图坐标系下的框列表
 *
 * 模型输出形状 [1, 5, N]：
 *   第 0 行 cx，第 1 行 cy，第 2 行 w，第 3 行 h（都是 1280 画布坐标）
 *   第 4 行 置信度
 * 展平后按行优先存：[cx×N][cy×N][w×N][h×N][conf×N]
 *
 * @param {Float32Array} data  模型输出的扁平数组
 * @param {{scale:number, dx:number, dy:number}} lb  letterbox 参数
 * @returns {Array<number[]>}  每个元素 [x1,y1,x2,y2,conf]，已映射回原图坐标
 */
export function postprocess(data, lb) {
  const n = data.length / 5;

  // 1. 按阈值粗筛，同时把 cxcywh 转成 x1y1x2y2
  const cand = [];
  for (let i = 0; i < n; i++) {
    const sc = data[4 * n + i];
    if (sc < CONF) continue;
    const cx = data[i];
    const cy = data[n + i];
    const w = data[2 * n + i];
    const h = data[3 * n + i];
    cand.push([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, sc]);
  }

  // 2. 按置信度从高到低排（NMS 必须按分数降序）
  cand.sort((a, b) => b[4] - a[4]);

  const use = cand.length > MAX_CAND ? cand.slice(0, MAX_CAND) : cand;

  // 3. 贪心 NMS，边保留边把重叠的标记掉
  const dead = new Uint8Array(use.length);
  const boxes = [];
  for (let i = 0; i < use.length; i++) {
    if (dead[i]) continue;
    const a = use[i];
    // 坐标从 1280 画布映射回原图：(x - dx) / scale
    boxes.push([
      (a[0] - lb.dx) / lb.scale,
      (a[1] - lb.dy) / lb.scale,
      (a[2] - lb.dx) / lb.scale,
      (a[3] - lb.dy) / lb.scale,
      a[4],
    ]);
    for (let j = i + 1; j < use.length; j++) {
      if (!dead[j] && iou(a, use[j]) > IOU) dead[j] = 1;
    }
  }

  return boxes;
}

/**
 * 只做「阈值筛选 + 坐标映射」，不做 NMS。
 * 测试时增强要先把两遍的候选合到一起再统一 NMS，所以得能把这两步拆开。
 *
 * @param {Float32Array} data 模型原始输出 [5, N]
 * @param {{scale:number, dx:number, dy:number}} lb letterbox 参数
 * @param {number} flipW 原图宽度；非 0 表示这一遍是镜像过的，要把 x 翻回来
 * @returns {Array<number[]>} [x1,y1,x2,y2,conf]，原图坐标
 */
export function rawBoxes(data, lb, flipW = 0, conf = CONF) {
  const n = data.length / 5;
  const out = [];

  for (let i = 0; i < n; i++) {
    const sc = data[4 * n + i];
    if (sc < conf) continue;

    const cx = data[i];
    const cy = data[n + i];
    const w = data[2 * n + i];
    const h = data[3 * n + i];

    let x1 = (cx - w / 2 - lb.dx) / lb.scale;
    let x2 = (cx + w / 2 - lb.dx) / lb.scale;
    const y1 = (cy - h / 2 - lb.dy) / lb.scale;
    const y2 = (cy + h / 2 - lb.dy) / lb.scale;

    // 镜像那一遍：整幅图左右翻过，x 要翻回来，同时 x1/x2 互换
    if (flipW) {
      const t = flipW - x2;
      x2 = flipW - x1;
      x1 = t;
    }

    out.push([x1, y1, x2, y2, sc]);
  }
  return out;
}

/**
 * 把多遍识别的候选合到一起做一次 NMS。
 * 这是「测试时增强」的合并步：同一根签子被两遍各报一次时，只留分数高的那个。
 *
 * @param {Array<number[]>} boxes
 * @param {number} thr
 */
export function nmsMerge(boxes, thr = MERGE_IOU) {
  // NMS 必须按分数降序
  const sorted = boxes.slice().sort((a, b) => b[4] - a[4]);
  const use = sorted.length > MAX_CAND * 2 ? sorted.slice(0, MAX_CAND * 2) : sorted;

  const dead = new Uint8Array(use.length);
  const keep = [];
  for (let i = 0; i < use.length; i++) {
    if (dead[i]) continue;
    const a = use[i];
    keep.push(a);
    for (let j = i + 1; j < use.length; j++) {
      if (!dead[j] && iou(a, use[j]) > thr) dead[j] = 1;
    }
  }
  return keep;
}

/**
 * 汇总统计，用于判断"这张图到底看清楚没有"
 * @param {Array<number[]>} boxes
 */
export function summarize(boxes) {
  const count = boxes.length;
  if (count === 0) return { count: 0, avgConf: 0, highConfRatio: 0 };

  let sum = 0;
  let high = 0;
  for (const b of boxes) {
    sum += b[4];
    if (b[4] > 0.5) high++;
  }
  return {
    count,
    avgConf: sum / count,
    highConfRatio: high / count,
  };
}

/**
 * 与安卓 ResultActivity.buildHint() 同款的提示逻辑
 * @returns {string|null} null 表示这张图没问题
 */
export function buildHint(sum) {
  if (sum.count < 10) return '没找到签子，确认是对准桶口拍的吗？';
  if (sum.avgConf < 0.45) return '这张不太清楚，建议重拍一张';
  if (sum.highConfRatio < 0.30) return '这张不太清楚，建议重拍一张';
  return null;
}
