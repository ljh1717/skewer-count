/* 交互层：缩放、拖动、点选增删、撤销、拖识别框。
 * 只改 overlay 的状态并通知外部，不自己画。 */

/** 单指移动超过这个距离就不算点击 */
const TAP_MOVE_PX = 10;
/** 命中判定半径（屏幕 CSS 像素）。放大后对应的图片范围会自动变小，正好更容易点准 */
const HIT_RADIUS_PX = 16;
/** 识别框把手的命中半径（屏幕 px） */
const FRAME_HIT_PX = 22;
/** 识别框最小边长（屏幕 px），防止拖成一条线 */
const FRAME_MIN_PX = 40;

const clone = (arr) => arr.map((p) => ({ ...p }));
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

export class Editor {
  /**
   * @param {object} opts
   * @param {HTMLCanvasElement} opts.canvas
   * @param {import('./overlay.js').Overlay} opts.overlay
   * @param {(state:{count:number, canUndo:boolean}) => void} opts.onChange
   * @param {() => void} [opts.onFrameChange] 框被改完（手指抬起）时通知外部：该重新扫一遍了
   */
  constructor({ canvas, overlay, onChange, onFrameChange }) {
    this.canvas = canvas;
    this.overlay = overlay;
    this.onChange = onChange;
    this.onFrameChange = onFrameChange || null;

    this.editing = false;
    this.split = false;      // 加/删是否分开
    this.mode = 'add';       // split 为 true 时生效

    this.points = [];
    this.history = [];

    // 手势临时状态
    this._touches = new Map();
    this._mode = null;       // 'pan' | 'pinch' | 'frame' | null
    this._start = null;
    this._moved = false;
    this._pinch = null;

    // 拖框的临时状态
    this._frameHandle = null;   // 'tl'|'tr'|'bl'|'br'|'l'|'r'|'t'|'b'
    this._frameStart = null;
    this._frameImgStart = null;
    this._frameDirty = false;   // 这次手势真的改动过框没有

    this._bind();
  }

  // ---------- 外部接口 ----------

  /** 识别完成后调用，重置一切并记住"原始状态"作为撤销的地板 */
  reset(points) {
    this.points = clone(points);
    this.history = [this._snap()];
    this.overlay.resetView();
    this.overlay.setPoints(this.points);
    this._emit();
  }

  /**
   * 重扫后换掉点集。
   * 和 reset 的区别：不动缩放和位置（用户正放大着调框，缩回 1 倍会很难受），
   * 并且把旧状态留在历史里 —— 撤销能退回上一次扫描（连框一起退回去，
   * 否则点恢复了、框还是新的，数字看着一点没变，像是撤销失效）。
   */
  replacePoints(points) {
    this.points = clone(points);
    this.history.push(this._snap());
    if (this.history.length > 40) this.history.shift();
    this.overlay.setPoints(this.points);
    this._emit();
  }

  /** 快照：点集 + 框。只存点的话，撤销后框还是新的，框外的点回不来 */
  _snap() {
    const f = this.overlay.frame;
    return { points: clone(this.points), frame: f ? { ...f } : null };
  }

  _restore(s) {
    this.points = clone(s.points);
    this.overlay.setFrame(s.frame ? { ...s.frame } : null);
    this.overlay.setPoints(this.points);
  }

  setEditing(on) {
    this.editing = on;
    if (!on) this.overlay.resetView();
    this.overlay.redraw();
  }

  setSplit(on) {
    this.split = on;
  }

  setMode(mode) {
    this.mode = mode;
  }

  undo() {
    if (this.history.length <= 1) return;
    this.history.pop();
    this._restore(this.history[this.history.length - 1]);
    this._emit();
  }

  /**
   * 按引用删掉一个点，给「逐个确认」流程用。
   * 不走 _handleTap —— 那个要算屏幕坐标，而这里已经知道是哪个点了。
   */
  removeByRef(p) {
    const i = this.points.indexOf(p);
    if (i < 0) return false;
    this.points.splice(i, 1);
    this.history.push(this._snap());
    if (this.history.length > 40) this.history.shift();
    this.overlay.setPoints(this.points);
    this._emit();
    return true;
  }

  /** 总点数（框内 + 框外），调试用 */
  get count() {
    return this.points.length;
  }

  _emit() {
    this.onChange?.({ count: this.overlay.countInside(), canUndo: this.history.length > 1 });
  }

  // ---------- 手势 ----------

  _bind() {
    const c = this.canvas;

    c.addEventListener('touchstart', (e) => this._onTouchStart(e), { passive: false });
    c.addEventListener('touchmove', (e) => this._onTouchMove(e), { passive: false });
    c.addEventListener('touchend', (e) => this._onTouchEnd(e), { passive: false });
    c.addEventListener('touchcancel', (e) => this._onTouchEnd(e), { passive: false });

    // 桌面调试用
    c.addEventListener('mousedown', (e) => this._onMouseDown(e));
    c.addEventListener('mousemove', (e) => this._onMouseMove(e));
    c.addEventListener('mouseup', (e) => this._onMouseUp(e));
  }

  _rel(e, clientX, clientY) {
    const r = this.canvas.getBoundingClientRect();
    return { x: clientX - r.left, y: clientY - r.top };
  }

  _onTouchStart(e) {
    e.preventDefault();
    for (const t of e.changedTouches) {
      this._touches.set(t.identifier, this._rel(e, t.clientX, t.clientY));
    }

    if (this._touches.size === 1) {
      const p = [...this._touches.values()][0];
      this._start = { ...p };
      this._startView = { zoom: this.overlay.zoom, tx: this.overlay.tx, ty: this.overlay.ty };
      this._moved = false;

      // 先看是不是按在识别框的把手/边上，是的话拖框，不是才平移。
      // 框内部和边框的其余部分一律不算 —— 那是留给图片平移的，
      // 否则放大后满屏都在框里，想拖照片结果拖的是框。
      const h = this._nearDot(p.x, p.y) ? null : this._hitFrame(p.x, p.y);
      if (h) {
        this._mode = 'frame';
        this._frameHandle = h;
        this._frameStart = { ...this.overlay.frame };
        this._frameImgStart = this.overlay.toImage(p.x, p.y);
        this._frameDirty = false;
      } else {
        this._mode = 'pan';
      }
    } else if (this._touches.size === 2) {
      const [a, b] = [...this._touches.values()];
      this._mode = 'pinch';
      this._pinch = {
        dist: Math.hypot(a.x - b.x, a.y - b.y),
        mid: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 },
        startZoom: this.overlay.zoom,
        startImagePoint: null,
      };
      // 记下中点此刻对应的图片位置，缩放时让它钉在原地
      this._pinch.startImagePoint = this.overlay.toImage(this._pinch.mid.x, this._pinch.mid.y);
      this._moved = true;
    }
  }

  _onTouchMove(e) {
    e.preventDefault();
    for (const t of e.changedTouches) {
      if (this._touches.has(t.identifier)) {
        this._touches.set(t.identifier, this._rel(e, t.clientX, t.clientY));
      }
    }

    if (this._mode === 'frame' && this._touches.size === 1) {
      const p = [...this._touches.values()][0];
      if (Math.hypot(p.x - this._start.x, p.y - this._start.y) > 3) this._moved = true;
      this._dragFrame(p);
    } else if (this._mode === 'pan' && this._touches.size === 1) {
      const p = [...this._touches.values()][0];
      const dx = p.x - this._start.x;
      const dy = p.y - this._start.y;
      if (Math.hypot(dx, dy) > TAP_MOVE_PX) this._moved = true;

      // 只有放大状态才允许拖动，1 倍时图片正好铺满，拖不动
      if (this.overlay.zoom > 1) {
        this.overlay.applyView(
          this.overlay.zoom,
          this._startView.tx + dx,
          this._startView.ty + dy,
        );
        this.overlay.redraw();
      }
    } else if (this._mode === 'pinch' && this._touches.size >= 2) {
      const [a, b] = [...this._touches.values()];
      const dist = Math.hypot(a.x - b.x, a.y - b.y);
      const mid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
      const zoom = this._pinch.startZoom * (dist / Math.max(1, this._pinch.dist));

      this.overlay.applyView(zoom, this.overlay.tx, this.overlay.ty);
      // 让中点在图片上的对应位置保持不动
      const ip = this._pinch.startImagePoint;
      const s = this.overlay.zoom * this.overlay.baseScale;
      this.overlay.applyView(this.overlay.zoom, mid.x - ip.x * s, mid.y - ip.y * s);
      this.overlay.redraw();
    }
  }

  _onTouchEnd(e) {
    e.preventDefault();
    for (const t of e.changedTouches) this._touches.delete(t.identifier);

    // 手指全抬起了才算一次动作结束
    if (this._touches.size === 0) {
      if (this._mode === 'pan' && !this._moved) {
        const p = this._start;
        this._handleTap(p.x, p.y);
      } else if (this._mode === 'frame' && this._frameDirty) {
        // 框真的改了 —— 交给外部重新扫一遍，而不是拿旧结果过滤
        this._frameDirty = false;
        this.onFrameChange?.();
      }
      this._mode = null;
      this._start = null;
      this._pinch = null;
      this._frameHandle = null;
    } else if (this._touches.size === 1) {
      // 从双指变单指，重置基准，避免画面跳
      const p = [...this._touches.values()][0];
      this._mode = 'pan';
      this._start = { ...p };
      this._startView = { zoom: this.overlay.zoom, tx: this.overlay.tx, ty: this.overlay.ty };
      this._moved = true;
    }
  }

  _onMouseDown(e) {
    e.preventDefault();
    const p = this._rel(e, e.clientX, e.clientY);
    this._start = p;
    this._startView = { zoom: this.overlay.zoom, tx: this.overlay.tx, ty: this.overlay.ty };
    this._moved = false;
    this._mouseDown = true;

    const h = this._nearDot(p.x, p.y) ? null : this._hitFrame(p.x, p.y);
    if (h) {
      this._mode = 'frame';
      this._frameHandle = h;
      this._frameStart = { ...this.overlay.frame };
      this._frameImgStart = this.overlay.toImage(p.x, p.y);
      this._frameDirty = false;
    } else {
      this._mode = 'pan';
    }
  }

  _onMouseMove(e) {
    if (!this._mouseDown) return;
    const p = this._rel(e, e.clientX, e.clientY);

    if (this._mode === 'frame') {
      this._moved = true;
      this._dragFrame(p);
      return;
    }

    const dx = p.x - this._start.x;
    const dy = p.y - this._start.y;
    if (Math.hypot(dx, dy) > TAP_MOVE_PX) this._moved = true;

    if (this.overlay.zoom > 1) {
      this.overlay.applyView(
        this.overlay.zoom,
        this._startView.tx + dx,
        this._startView.ty + dy,
      );
      this.overlay.redraw();
    }
  }

  _onMouseUp(e) {
    if (!this._mouseDown) return;
    this._mouseDown = false;

    if (this._mode !== 'frame' && !this._moved) {
      const p = this._rel(e, e.clientX, e.clientY);
      this._handleTap(p.x, p.y);
    } else if (this._mode === 'frame' && this._frameDirty) {
      this._frameDirty = false;
      this.onFrameChange?.();
    }
    this._mode = null;
    this._start = null;
    this._frameHandle = null;
  }

  // ---------- 识别框 ----------

  /**
   * 判命中框上的哪个把手。
   *
   * 只有 8 个点能操作框：
   *   4 个角   —— 同时改相邻两条边
   *   4 个边中点 —— 只改那一条边
   * 框内部、边框的其余位置一律返回 null，把事件让给图片的平移/缩放。
   * （以前整块框内部都能拖动框，放大之后满屏都在框里，想平移照片结果拖的是框。）
   */
  _hitFrame(sx, sy) {
    const f = this.overlay.frame;
    if (!f) return null;

    const a = this.overlay.toScreen(f.x, f.y);
    const b = this.overlay.toScreen(f.x + f.w, f.y + f.h);
    const w = b.x - a.x;
    const h = b.y - a.y;
    if (w < 8 || h < 8) return null;

    const cx = (a.x + b.x) / 2;
    const cy = (a.y + b.y) / 2;

    // 框在屏幕上很小时，角和中点会挨到一起。命中半径跟着收，
    // 否则点「上边中点」会误命中「左上角」，一拖两条边一起动。
    const reach = Math.min(FRAME_HIT_PX, Math.max(9, Math.min(w, h) * 0.26));

    const handles = [
      ['tl', a.x, a.y], ['tr', b.x, a.y], ['br', b.x, b.y], ['bl', a.x, b.y],
      ['t', cx, a.y], ['r', b.x, cy], ['b', cx, b.y], ['l', a.x, cy],
    ];

    // 取最近的那个把手，而不是第一个命中的 —— 两个把手挨近时不会选错
    let hit = null;
    let best = reach;
    for (const [k, hx, hy] of handles) {
      const d = Math.hypot(sx - hx, sy - hy);
      if (d < best) { best = d; hit = k; }
    }
    return hit;
  }

  /** 编辑状态下，按的位置如果压着红点，就优先当点选处理，别被框把手截走 */
  _nearDot(sx, sy) {
    if (!this.editing) return false;
    const ip = this.overlay.toImage(sx, sy);
    const s = this.overlay.zoom * this.overlay.baseScale;
    const th = HIT_RADIUS_PX / Math.max(s, 1e-6);
    for (const p of this.points) {
      if (!this.overlay.isInside(p)) continue;
      if (Math.hypot(p.x - ip.x, p.y - ip.y) <= th) return true;
    }
    return false;
  }

  /** 拖动中只改框的几何，不跑模型 —— 松手后才由外部重新扫描 */
  _dragFrame(p) {
    const f0 = this._frameStart;
    const img = this.overlay.image;
    if (!f0 || !img) return;

    const W = img.naturalWidth;
    const H = img.naturalHeight;
    const ip = this.overlay.toImage(p.x, p.y);
    const dx = ip.x - this._frameImgStart.x;
    const dy = ip.y - this._frameImgStart.y;

    // 最小边长按屏幕 px 定，换算回图片坐标
    const s = this.overlay.zoom * this.overlay.baseScale;
    const minLen = FRAME_MIN_PX / Math.max(s, 1e-6);

    let x1 = f0.x;
    let y1 = f0.y;
    let x2 = f0.x + f0.w;
    let y2 = f0.y + f0.h;
    const k = this._frameHandle;

    if (k.includes('l')) x1 = Math.min(f0.x + dx, x2 - minLen);
    if (k.includes('r')) x2 = Math.max(f0.x + f0.w + dx, x1 + minLen);
    if (k.includes('t')) y1 = Math.min(f0.y + dy, y2 - minLen);
    if (k.includes('b')) y2 = Math.max(f0.y + f0.h + dy, y1 + minLen);

    x1 = clamp(x1, 0, W);
    y1 = clamp(y1, 0, H);
    x2 = clamp(x2, 0, W);
    y2 = clamp(y2, 0, H);

    this._frameDirty = true;
    this.overlay.setFrame({ x: x1, y: y1, w: x2 - x1, h: y2 - y1 });
    this._emit();
  }

  /** 手动加的点点在框外时，把框撑大以包含它 —— 不然用户加了却看不见数字变 */
  _expandFrameTo(p) {
    const f = this.overlay.frame;
    if (!f || this.overlay.isInside(p)) return;
    const img = this.overlay.image;
    if (!img) return;

    const m = Math.max(4, Math.min(f.w, f.h) * 0.05);
    const x1 = clamp(Math.min(f.x, p.x - m), 0, img.naturalWidth);
    const y1 = clamp(Math.min(f.y, p.y - m), 0, img.naturalHeight);
    const x2 = clamp(Math.max(f.x + f.w, p.x + m), 0, img.naturalWidth);
    const y2 = clamp(Math.max(f.y + f.h, p.y + m), 0, img.naturalHeight);
    this.overlay.setFrame({ x: x1, y: y1, w: x2 - x1, h: y2 - y1 });
  }

  // ---------- 点击处理 ----------

  _handleTap(sx, sy) {
    // 只读态点了什么也不做
    if (!this.editing) return;

    const ip = this.overlay.toImage(sx, sy);
    const s = this.overlay.zoom * this.overlay.baseScale;
    const threshold = HIT_RADIUS_PX / s;

    // 找最近的已有点。框外的点不可见也不计数，不参与命中
    let nearest = -1;
    let best = Infinity;
    for (let i = 0; i < this.points.length; i++) {
      const pt = this.points[i];
      if (!this.overlay.isInside(pt)) continue;
      const d = Math.hypot(pt.x - ip.x, pt.y - ip.y);
      if (d < best) { best = d; nearest = i; }
    }
    const hit = nearest >= 0 && best <= threshold;

    let changed = false;

    if (this.split) {
      // 分开模式：严格互斥
      if (this.mode === 'add') {
        if (!hit) {
          const np = { x: ip.x, y: ip.y, conf: null };
          this._expandFrameTo(np);
          this.points.push(np);
          changed = true;
        }
      } else {
        if (hit) { this.points.splice(nearest, 1); changed = true; }
      }
    } else {
      // 合并模式：点到就删，点空就加
      if (hit) {
        this.points.splice(nearest, 1);
      } else {
        const np = { x: ip.x, y: ip.y, conf: null };
        this._expandFrameTo(np);
        this.points.push(np);
      }
      changed = true;
    }

    if (!changed) return;

    this.history.push(this._snap());
    this.overlay.setPoints(this.points);
    this._emit();
  }
}
