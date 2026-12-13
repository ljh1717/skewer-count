/* 绘制层：负责把原图、红点、识别框、按当前缩放/平移状态画到 canvas 上。
 * 只管画和坐标换算，不处理手势 —— 手势在 editor.js。 */

/** 红点半径（CSS px）。对齐安卓 DOT_RADIUS_DP = 4f，除以 zoom 保持屏幕视觉大小恒定 */
const DOT_R = 4;
const DOT_STROKE = 1.2;
/** 对齐安卓 fillPaint.setColor(0xFFE24B4A) */
const DOT_COLOR = '#E24B4A';
/** 待确认点的颜色：橙色，和「已认可」的红色拉开距离 */
const SUSP_COLOR = '#F2830B';
/** 允许的最大放大倍数 */
export const MAX_ZOOM = 6;

/** 框角臂长（屏幕 px），参照 iOS 裁剪框的观感 */
const FRAME_ARM = 24;

export class Overlay {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');

    /** @type {HTMLImageElement|null} */
    this.image = null;
    /** @type {Array<{x:number,y:number,conf:number}>} 图片坐标系下的点 */
    this.points = [];
    /** 识别框（图片坐标）。只有框内的点才计数、才画出来 */
    this.frame = null;

    // 未缩放时的显示尺寸（CSS 像素）
    this.baseW = 0;
    this.baseH = 0;
    /** 图片坐标 -> 未缩放显示坐标 的比例 */
    this.baseScale = 1;

    // 视图变换
    this.zoom = 1;
    this.tx = 0;
    this.ty = 0;

    this._onResize = () => this.redraw();
    window.addEventListener('resize', this._onResize);
    window.addEventListener('orientationchange', this._onResize);
  }

  /** @param {HTMLImageElement} img */
  setImage(img) {
    this.image = img;
    this.points = [];
    this.frame = null;
    this.resetView();
    this._wrapW = null;   // 换图强制重测尺寸
    this._measure();
    this.redraw();
  }

  /** 清空画布。拍下一张时先调用，避免闪一下上一张的图 */
  clear() {
    this.image = null;
    this.points = [];
    this.frame = null;
    this.resetView();
    const ctx = this.ctx;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  /** 重新计算基准显示尺寸。图片等比塞进容器，对应安卓的 layout_weight="1" */
  _measure() {
    const img = this.image;
    if (!img) return;
    const wrap = this.canvas.parentElement;
    const maxW = Math.max(120, wrap.clientWidth);
    const maxH = Math.max(120, wrap.clientHeight);

    // 等比 fit：宽高都不超出容器
    const s = Math.min(maxW / img.naturalWidth, maxH / img.naturalHeight);
    const w = Math.max(1, Math.round(img.naturalWidth * s));
    const h = Math.max(1, Math.round(img.naturalHeight * s));

    this.baseW = w;
    this.baseH = h;
    this.baseScale = w / img.naturalWidth;
    this._wrapW = maxW;
    this._wrapH = maxH;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    this.canvas.style.width = `${w}px`;
    this.canvas.style.height = `${h}px`;
    this._dpr = dpr;
  }

  /** @param {Array<{x:number,y:number,conf:number}>} points */
  setPoints(points) {
    this.points = points;
    this.redraw();
  }

  /** 从检测框生成点。宽高要留着 —— 几何检查器靠它估端面半径 */
  static boxesToPoints(boxes) {
    return boxes.map((b) => ({
      x: (b[0] + b[2]) / 2,
      y: (b[1] + b[3]) / 2,
      w: b[2] - b[0],
      h: b[3] - b[1],
      conf: b[4],
    }));
  }

  /** 把某个点居中放大。待确认项要立刻怼到用户眼前，不能让人自己找 */
  focusOn(p, zoom = 3.2) {
    if (!p || !this.baseW) return;
    const z = Math.min(MAX_ZOOM, Math.max(1, zoom));
    const s = this.baseScale * z;
    // 目标：让这个点落在画布正中
    const tx = this.baseW / 2 - p.x * this.baseScale * z;
    const ty = this.baseH / 2 - p.y * this.baseScale * z;
    this.applyView(z, tx, ty);
    this.redraw();
  }

  // ---------- 识别框 ----------

  /** @param {{x:number,y:number,w:number,h:number}|null} r 图片坐标 */
  setFrame(r) {
    this.frame = r;
    this.redraw();
  }

  /** 这个点算不算数 —— 框外的一律不计数 */
  isInside(p) {
    const f = this.frame;
    if (!f) return true;
    return p.x >= f.x && p.x <= f.x + f.w && p.y >= f.y && p.y <= f.y + f.h;
  }

  /** 当前计数：只数框内的点 */
  countInside() {
    if (!this.frame) return this.points.length;
    let n = 0;
    for (const p of this.points) if (this.isInside(p)) n++;
    return n;
  }

  resetView() {
    this.zoom = 1;
    this.tx = 0;
    this.ty = 0;
  }

  /** 缩放并夹紧平移量，保证图片不会飘出画布 */
  applyView(zoom, tx, ty) {
    const z = Math.min(MAX_ZOOM, Math.max(1, zoom));
    const w = this.baseW;
    const h = this.baseH;
    // 缩放后图片边界：不允许出现空白
    const minTx = w - w * z;
    const minTy = h - h * z;
    this.zoom = z;
    this.tx = z === 1 ? 0 : Math.min(0, Math.max(minTx, tx));
    this.ty = z === 1 ? 0 : Math.min(0, Math.max(minTy, ty));
  }

  redraw() {
    const img = this.image;
    if (!img) return;

    // 只有「容器宽度」真的变了才重新计算显示尺寸。
    // 不能用 baseW 跟容器宽度比 —— baseW 受 maxH 限制后本来就比容器窄，
    // 那样每次 resize 都会重测，手机会因为地址栏收起而让图片忽大忽小。
    const wrapW = this.canvas.parentElement.clientWidth;
    if (this._wrapW == null) this._wrapW = wrapW;
    if (!this.baseW || Math.abs(wrapW - this._wrapW) > 8) {
      this._wrapW = wrapW;
      this._measure();
    }

    const ctx = this.ctx;
    const dpr = this._dpr || 1;
    const cssW = this.baseW;
    const cssH = this.baseH;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    ctx.save();
    ctx.translate(this.tx, this.ty);
    ctx.scale(this.zoom, this.zoom);
    ctx.drawImage(img, 0, 0, cssW, cssH);

    // 红点：坐标乘 baseScale 换成基准显示坐标；半径除以 zoom 保持视觉大小不变。
    // 框外的点不画 —— 它们不计入数量，画出来只会让人以为数错了。
    const r = DOT_R / this.zoom;
    ctx.lineWidth = DOT_STROKE / this.zoom;
    ctx.strokeStyle = '#FFFFFF';
    ctx.fillStyle = DOT_COLOR;
    for (const p of this.points) {
      if (!this.isInside(p)) continue;
      const x = p.x * this.baseScale;
      const y = p.y * this.baseScale;

      if (!p.susp) {
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        continue;
      }

      // 待确认：套一个橙圈 + 序号。149 个红点里混着几个圈，
      // 用户的注意力会立刻被拉住，不用自己逐个摸排。
      const rr = (p.focus ? 14 : 10.5) / this.zoom;
      ctx.beginPath();
      ctx.arc(x, y, rr, 0, Math.PI * 2);
      ctx.strokeStyle = p.focus ? '#FFFFFF' : SUSP_COLOR;
      ctx.lineWidth = (p.focus ? 4 : 2.2) / this.zoom;
      ctx.stroke();
      if (p.focus) {
        ctx.beginPath();
        ctx.arc(x, y, rr + 2 / this.zoom, 0, Math.PI * 2);
        ctx.strokeStyle = SUSP_COLOR;
        ctx.lineWidth = 2 / this.zoom;
        ctx.stroke();
      }

      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = SUSP_COLOR;
      ctx.fill();
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = DOT_STROKE / this.zoom;
      ctx.stroke();

      if (p.ord) {
        const fs = 12 / this.zoom;
        ctx.font = `600 ${fs}px -apple-system, "PingFang SC", sans-serif`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        const ty = y - rr - fs * 0.9;
        ctx.lineWidth = 3.5 / this.zoom;
        ctx.strokeStyle = '#FFFFFF';
        ctx.strokeText(String(p.ord), x, ty);
        ctx.fillStyle = SUSP_COLOR;
        ctx.fillText(String(p.ord), x, ty);
      }
    }
    ctx.restore();

    this._drawFrame(ctx);
  }

  /** 识别框：细边 + 四角 L 形臂 + 四边中点的小短杠，白色带阴影，深浅底都看得见 */
  _drawFrame(ctx) {
    const f = this.frame;
    if (!f) return;

    const a = this.toScreen(f.x, f.y);
    const b = this.toScreen(f.x + f.w, f.y + f.h);
    const x = a.x;
    const y = a.y;
    const w = b.x - a.x;
    const h = b.y - a.y;
    if (w < 4 || h < 4) return;

    const arm = Math.min(FRAME_ARM, Math.min(w, h) * 0.3);

    ctx.save();
    ctx.shadowColor = 'rgba(0, 0, 0, 0.5)';
    ctx.shadowBlur = 4;
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineCap = 'butt';

    // 边框
    ctx.lineWidth = 1;
    // 画淡一点：能拖的只有 4 个角和 4 条边的中点，
    // 边框画得太实在会让人以为整条边都能拽。
    ctx.globalAlpha = 0.55;
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

    // 四角 L 臂
    ctx.globalAlpha = 1;
    ctx.lineWidth = 3;
    ctx.beginPath();
    // 左上
    ctx.moveTo(x, y + arm); ctx.lineTo(x, y); ctx.lineTo(x + arm, y);
    // 右上
    ctx.moveTo(x + w - arm, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + arm);
    // 右下
    ctx.moveTo(x + w, y + h - arm); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w - arm, y + h);
    // 左下
    ctx.moveTo(x + arm, y + h); ctx.lineTo(x, y + h); ctx.lineTo(x, y + h - arm);
    ctx.stroke();

    // 四边中点短杠（提示这里也能拖）
    const tick = Math.min(16, Math.min(w, h) * 0.22);
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(x + w / 2 - tick / 2, y); ctx.lineTo(x + w / 2 + tick / 2, y);
    ctx.moveTo(x + w, y + h / 2 - tick / 2); ctx.lineTo(x + w, y + h / 2 + tick / 2);
    ctx.moveTo(x + w / 2 - tick / 2, y + h); ctx.lineTo(x + w / 2 + tick / 2, y + h);
    ctx.moveTo(x, y + h / 2 - tick / 2); ctx.lineTo(x, y + h / 2 + tick / 2);
    ctx.stroke();
    ctx.restore();
  }

  /** 屏幕坐标（相对 canvas 左上角，CSS 像素）-> 图片坐标 */
  toImage(sx, sy) {
    const s = this.zoom * this.baseScale;
    return { x: (sx - this.tx) / s, y: (sy - this.ty) / s };
  }

  /** 图片坐标 -> 屏幕坐标 */
  toScreen(ix, iy) {
    const s = this.zoom * this.baseScale;
    return { x: ix * s + this.tx, y: iy * s + this.ty };
  }

  destroy() {
    window.removeEventListener('resize', this._onResize);
    window.removeEventListener('orientationchange', this._onResize);
  }
}
