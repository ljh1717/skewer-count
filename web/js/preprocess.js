/* 预处理 —— 与安卓 SkewerDetector.java 的 letterbox() / toTensor() 一一对应
 * 任何一处改动都会导致网页端与安卓端结果不一致，改之前先想清楚。 */

/** 推理分辨率。与安卓端 SkewerDetector.SIZE 必须相同 */
export const SIZE = 1280;

/** letterbox 填充色，训练时用的 114 灰 */
const PAD = 114;

/**
 * 等比缩放 + 居中 + 114 灰边，输出正方形 canvas
 * 对应 Java: letterbox(Bitmap src, int size)
 *
 * flip 为 true 时左右镜像绘制（测试时增强用）。
 * 注意：镜像**不改变尺度**，所以不会像框选放大那样把签子撑到训练分布之外。
 *
 * @param {HTMLImageElement|ImageBitmap|HTMLCanvasElement} src 原图
 * @param {number} size 目标边长
 * @param {boolean} flip 是否左右镜像
 * @returns {{canvas: HTMLCanvasElement, scale: number, dx: number, dy: number}}
 */
export function letterbox(src, size = SIZE, flip = false) {
  const sw = src.width || src.naturalWidth;
  const sh = src.height || src.naturalHeight;

  // 等比缩放系数：取长边贴合
  const scale = Math.min(size / sw, size / sh);
  const nw = Math.max(1, Math.round(sw * scale));
  const nh = Math.max(1, Math.round(sh * scale));

  // 居中偏移（浮点，与 Java 的 (size - nw) / 2f 一致）
  const dx = (size - nw) / 2;
  const dy = (size - nh) / 2;

  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });

  // 先铺灰底，再把图贴上去 —— 上下或左右会留灰边
  ctx.fillStyle = `rgb(${PAD},${PAD},${PAD})`;
  ctx.fillRect(0, 0, size, size);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';

  if (flip) {
    ctx.save();
    ctx.translate(size, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(src, dx, dy, nw, nh);
    ctx.restore();
  } else {
    ctx.drawImage(src, dx, dy, nw, nh);
  }

  return { canvas, scale, dx, dy };
}

/**
 * canvas 像素 -> CHW 排列的 Float32Array，除以 255
 * 对应 Java: toTensor(Bitmap bmp, int size)
 *
 * 内存布局：[R 通道全图][G 通道全图][B 通道全图]
 * 不是 [r,g,b, r,g,b, ...]，这一点错了模型会输出垃圾
 *
 * @param {HTMLCanvasElement} canvas 尺寸必须是 size × size
 * @param {number} size
 * @returns {Float32Array} 长度 3 * size * size
 */
export function toTensor(canvas, size = SIZE) {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const { data } = ctx.getImageData(0, 0, size, size);

  const plane = size * size;
  const out = new Float32Array(3 * plane);

  // data 是 RGBA 交错排列，长度 4 * plane
  for (let i = 0; i < plane; i++) {
    const p = i * 4;
    out[i] = data[p] / 255;              // R
    out[plane + i] = data[p + 1] / 255;  // G
    out[2 * plane + i] = data[p + 2] / 255; // B
  }

  return out;
}

/**
 * 一次性完成 letterbox + tensor，省得调用方记两步
 */
export function preprocess(src, size = SIZE) {
  const t0 = performance.now();
  const lb = letterbox(src, size);
  const tensor = toTensor(lb.canvas, size);
  return { tensor, lb, ms: performance.now() - t0 };
}

/**
 * letterbox 后直接取原始 RGBA 像素，交给 Worker 去转张量。
 * 主线程只做「缩放 + 取像素」这一步（几十毫秒），
 * 耗时的 CHW 转换和推理都放在 Worker 里，避免页面假死。
 *
 * mask 不为空时，把框外的部分涂成 114 灰 —— 相当于只把这块区域喂给模型。
 * 注意是「涂灰」而不是「裁剪放大」：
 *   放大等于把签子端面撑到训练时没见过的尺寸，实测 2 倍以上就开始大面积漏检。
 *   涂灰则保持原尺度不变，模型看到的像素大小和整图推理完全一致，
 *   只是框外没有内容可检 —— 这才是真正重扫了一遍，而不是拿旧结果过滤。
 *
 * @param {HTMLImageElement} src
 * @param {number} size
 * @param {{mask?: {x:number,y:number,w:number,h:number}|null, flip?: boolean}} [opts]
 *   mask 原图坐标下的扫描区域；flip 左右镜像（测试时增强的第二遍）
 * @returns {{ rgba: Uint8ClampedArray, lb: {scale:number, dx:number, dy:number}, ms: number }}
 */
export function letterboxToRGBA(src, size = SIZE, opts = {}) {
  const { mask = null, flip = false } = opts;
  const t0 = performance.now();
  const { canvas, scale, dx, dy } = letterbox(src, size, flip);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });

  if (mask) {
    // 框在 1280 画布上的位置：和整图推理用的是同一套 scale/dx/dy，
    // 所以框内的像素尺度、位置都没变，只有框外被涂掉。
    let cx1 = mask.x * scale + dx;
    let cx2 = (mask.x + mask.w) * scale + dx;
    // 画面镜像了，遮罩也得跟着镜像，否则会涂在反方向
    if (flip) {
      const t = size - cx2;
      cx2 = size - cx1;
      cx1 = t;
    }

    const x1 = Math.max(0, Math.floor(cx1));
    const y1 = Math.max(0, Math.floor(mask.y * scale + dy));
    const x2 = Math.min(size, Math.ceil(cx2));
    const y2 = Math.min(size, Math.ceil((mask.y + mask.h) * scale + dy));

    ctx.fillStyle = `rgb(${PAD},${PAD},${PAD})`;
    if (y1 > 0) ctx.fillRect(0, 0, size, y1);            // 上
    if (y2 < size) ctx.fillRect(0, y2, size, size - y2); // 下
    if (x1 > 0) ctx.fillRect(0, y1, x1, y2 - y1);        // 左
    if (x2 < size) ctx.fillRect(x2, y1, size - x2, y2 - y1); // 右
  }

  const { data } = ctx.getImageData(0, 0, size, size);
  return { rgba: data, lb: { scale, dx, dy }, ms: performance.now() - t0 };
}
