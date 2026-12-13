/* 数签子 · 网页版主逻辑
 *
 * 界面文案、元素命名、状态切换全部对齐安卓 ResultActivity / MainActivity。
 * 推理跑在 Worker 里，主线程不阻塞，2 秒推理期间页面照样能滚动能点。 */

import { SIZE, letterboxToRGBA } from './preprocess.js';
import { buildHint } from './postprocess.js';
import { Overlay } from './overlay.js';
import { Editor } from './editor.js';
import { analyzeSuspicion } from './geo.js';

const $ = (id) => document.getElementById(id);

/** 推理只在 Worker 里跑，主线程不碰 onnxruntime */
let worker = null;
let workerReady = false;
let ready = null;        // initWorker() 返回的 Promise，模型没好时用来「等它」
let pending = null;      // { resolve, reject, preMs }
let pendingLoad = null;  // 惰性加载 2560 模型时的 { resolve, reject, size }

/** 精准模式用的第二个模型尺寸。1280 与 2560 的误差方向相反，取平均后全对率最高 */
const PRECISE_SIZE = 2560;
/** 当前显示的数字是否被「融合值」覆盖（用户一动点就失效） */
let overrideCount = null;

let overlay = null;
let editor = null;
let currentImage = null;
let busy = false;
let editing = false;

// ---------- Worker ----------

function initWorker() {
  const canThread = typeof SharedArrayBuffer !== 'undefined' && self.crossOriginIsolated;

  return new Promise((resolve, reject) => {
    try {
      // 老浏览器（不支持 module worker）会在这里抛，转成 reject 交给上层显示
      worker = new Worker(new URL('./detect-worker.js', import.meta.url), { type: 'module' });
    } catch (err) {
      reject(err);
      return;
    }

    worker.onerror = (e) => {
      reject(new Error(e.message || '推理线程启动失败'));
    };

    worker.onmessage = (e) => {
      const m = e.data;

      switch (m.type) {
        case 'ready':
          workerReady = true;
          resolve();
          break;

        case 'progress': {
          const pct = Math.round(m.ratio * 100);
          $('homeHint').textContent = `准备模型 ${pct}%`;
          // 用户已经拍完照、正在结果页等模型时，进度显示在那里
          if (busy && !$('resultView').hidden && !workerReady) {
            $('tvStatus').textContent = `正在准备模型 ${pct}%`;
          }
          break;
        }

        case 'result':
          if (pending) {
            pending.resolve({ ...m, preMs: pending.preMs });
            pending = null;
          }
          break;

        case 'loaded':
          if (pendingLoad && pendingLoad.size === m.size) {
            pendingLoad.resolve();
            pendingLoad = null;
          }
          break;

        case 'error':
          if (pending) {
            pending.reject(new Error(m.message));
            pending = null;
          } else {
            reject(new Error(m.message));
          }
          break;
      }
    };

    worker.postMessage({
      type: 'init',
      modelUrl: new URL('../models/best_1280.onnx', import.meta.url).href,
      size: SIZE,
      wasmPaths: new URL('../lib/ort/', import.meta.url).href,
      threads: canThread ? 4 : 1,
    });
  });
}

/**
 * 交给 Worker 推理。预处理留在主线程（只有几十毫秒），张量转换和推理在 Worker 里。
 * mask 不为空时只把框内那块喂给模型（框外涂灰），用于改框后的重新扫描。
 *
 * 每次送两遍：原图 + 左右镜像。镜像那遍能把单遍漏掉的签子补回来，
 * 两遍的候选在 Worker 里合并去重。代价是推理时间翻倍，换来平均偏差从 −3.6 根降到 −0.6 根。
 */
function detect(img, mask = null, sizes = [SIZE]) {
  return new Promise((resolve, reject) => {
    if (!workerReady) {
      reject(new Error('模型还没准备好'));
      return;
    }

    // 每个尺寸送两遍：原图 + 左右镜像。镜像能把单遍漏掉的签子补回来。
    const buffers = [];
    const lbs = [];
    const szs = [];
    let preMs = 0;

    for (const s of sizes) {
      const a = letterboxToRGBA(img, s, { mask });
      const b = letterboxToRGBA(img, s, { mask, flip: true });
      buffers.push(a.rgba.buffer, b.rgba.buffer);
      lbs.push(a.lb, b.lb);
      szs.push(s, s);          // 与 buffers 一一对应，worker 靠它分组建模
      preMs += a.ms + b.ms;
    }

    pending = { resolve, reject, preMs };

    // transfer 掉所有 buffer，避免结构化克隆再复制一份（2560 一遍就是 26 MB）
    worker.postMessage(
      {
        type: 'detect',
        buffers,
        lbs,
        sizes: szs,
        flipW: img.naturalWidth || img.width,
      },
      buffers,
    );
  });
}

/** 按需把另一个尺寸的模型下下来（2560 有 15 MB，不点精准就不下） */
function loadModel(size) {
  return new Promise((resolve, reject) => {
    const name = size === PRECISE_SIZE ? 'best_v5_2560.onnx' : 'best_1280.onnx';
    pendingLoad = { resolve, reject, size };
    worker.postMessage({
      type: 'load',
      modelUrl: new URL(`../models/${name}`, import.meta.url).href,
      size,
    });
  });
}

/**
 * Worker 同一时刻只能跑一次推理（pending 只有一个槽）。
 * 首屏识别和改框重扫可能撞上，所以统一从这里排队，串行执行。
 */
let detectChain = Promise.resolve();

function detectQueued(img, mask = null, sizes = [SIZE]) {
  const job = () => detect(img, mask, sizes);
  const p = detectChain.then(job, job);
  detectChain = p.then(() => {}, () => {});
  return p;
}

// ---------- 自动定框 ----------

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function median(sorted) {
  const n = sorted.length;
  if (!n) return 0;
  const mid = n >> 1;
  return n % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * 自动定框：不让用户手动拖，拍完就给出一个套住签子的框。
 *
 * 直接用最小包围盒会被背景误检拖偏（比如木纹上冒出来的一根），
 * 所以先用「中位数 ± 4 倍 MAD」把零星离群点剔掉，再取包围盒，最后外扩一圈余量。
 * 签子铺得散的时候 MAD 很大，几乎不会误剔。
 */
function autoFrame(points, img) {
  const W = img.naturalWidth;
  const H = img.naturalHeight;

  // 点太少就别猜了，给中间一块
  if (points.length < 4) {
    const s = Math.min(W, H) * 0.72;
    return { x: (W - s) / 2, y: (H - s) / 2, w: s, h: s };
  }

  const xs = points.map((p) => p.x).sort((a, b) => a - b);
  const ys = points.map((p) => p.y).sort((a, b) => a - b);

  const mx = median(xs);
  const my = median(ys);
  // 1.4826 是把 MAD 换算成标准差的经验系数
  const madX = median(xs.map((v) => Math.abs(v - mx)).sort((a, b) => a - b)) * 1.4826;
  const madY = median(ys.map((v) => Math.abs(v - my)).sort((a, b) => a - b)) * 1.4826;

  const limX = 4 * Math.max(madX, W * 0.01);
  const limY = 4 * Math.max(madY, H * 0.01);

  const keep = points.filter(
    (p) => Math.abs(p.x - mx) <= limX && Math.abs(p.y - my) <= limY,
  );
  const src = keep.length >= 4 ? keep : points;

  let x1 = Infinity;
  let x2 = -Infinity;
  let y1 = Infinity;
  let y2 = -Infinity;
  for (const p of src) {
    if (p.x < x1) x1 = p.x;
    if (p.x > x2) x2 = p.x;
    if (p.y < y1) y1 = p.y;
    if (p.y > y2) y2 = p.y;
  }

  // 外扩：签子自身有半径，别把边上的点卡在框线上
  const padX = (x2 - x1) * 0.10 + W * 0.012;
  const padY = (y2 - y1) * 0.10 + H * 0.012;

  x1 = clamp(x1 - padX, 0, W);
  x2 = clamp(x2 + padX, 0, W);
  y1 = clamp(y1 - padY, 0, H);
  y2 = clamp(y2 + padY, 0, H);

  return { x: x1, y: y1, w: x2 - x1, h: y2 - y1 };
}

// ---------- 改框后重新扫描 ----------

let rescanTimer = null;
let rescanSeq = 0;

/**
 * 框被改完（手指抬起）时进来。
 *
 * 拖框是连续动作，手还没停就扫是白扫，所以先等 240ms 没新动作再动手。
 */
function scheduleRescan() {
  if (!currentImage || !overlay.frame) return;
  clearTimeout(rescanTimer);
  rescanTimer = setTimeout(runRescan, 240);
}

/**
 * 按新框重新跑一遍模型。
 *
 * 不是「去掉框外的红点」——那种做法模型根本没看过新区域，
 * 框切在两根签子中间时，边界上的目标该不该算全凭旧结果。
 * 这里是真扫：框外涂成 114 灰再送进模型，模型只能看到框内的内容。
 */
async function runRescan() {
  const img = currentImage;
  const frame = overlay.frame;
  if (!img || !frame || !workerReady || busy) return;

  const seq = ++rescanSeq;

  $('tvStatus').textContent = '正在重扫框内…';
  $('tvStatus').style.color = '';

  try {
    const { groups, preMs, inferMs, postMs } = await detectQueued(img, frame);

    // 扫的过程中用户又拖了框 / 换了照片，这次结果已经过期，丢掉
    if (seq !== rescanSeq || img !== currentImage) return;

    // 框外是灰板，模型在那儿报出来的框都是幻觉，一律不认
    const boxes = groups[SIZE] || [];
    const points = Overlay.boxesToPoints(boxes).filter((p) => overlay.isInside(p));
    editor.replacePoints(points);

    $('tvStatus').textContent = `已按框重新扫描 · ${points.length} 根`;
    $('tvStatus').style.color = '#888780';
    $('tvMeta').textContent =
      `${img.naturalWidth} × ${img.naturalHeight}  ·  `
      + `重扫 预处理 ${Math.round(preMs)} / 推理 ${Math.round(inferMs)} / 后处理 ${Math.round(postMs)} ms`;

  } catch (err) {
    if (seq !== rescanSeq) return;
    console.error(err);
    $('tvStatus').textContent = `重扫失败：${err?.message || err}`;
    $('tvStatus').style.color = '#BA7517';
  }
}

// ---------- 待确认核对 ----------

/**
 * 几何检查器找出来的「待确认点」。
 *
 * 这里存的是点对象的引用（不是下标）—— 用户删了一个点之后，
 * 数组下标会整体前移，按引用才不会错位。
 */
let reviewQueue = [];
let reviewIdx = -1;

function clearReview() {
  reviewQueue = [];
  reviewIdx = -1;
  const bar = $('reviewBar');
  if (bar) bar.hidden = true;
}

/** 用户不想看：把橙圈全部撤掉，回到普通红点 */
function dismissReview() {
  for (const p of reviewQueue) {
    p.susp = false;
    p.focus = false;
    p.ord = 0;
  }
  overlay.redraw();
  clearReview();
}

/**
 * 识别完成后异步算可疑度。
 * 故意延后一拍：先让数字和红点画出来，用户不用等这 300ms。
 * 算完再回来把橙圈套上去，视觉上是「随后标记出来」，不是「卡住了」。
 */
function runSuspicion(img) {
  clearReview();

  setTimeout(() => {
    if (img !== currentImage) return;

    let res;
    try {
      // 只关心框内的点：框外的不计数也不画，报出来用户点进去只会看到一片空白
      res = analyzeSuspicion(img, editor.points, (p) => overlay.isInside(p));
    } catch (err) {
      // 检查器只是辅助，算不出来绝不能让主流程报错
      console.warn('可疑度计算失败', err);
      return;
    }
    if (img !== currentImage) return;

    const { flagged, reason } = res;
    if (!flagged.length) return;

    const pts = editor.points;
    const queue = [];
    flagged.forEach((i, k) => {
      const p = pts[i];
      if (!p) return;
      p.susp = true;
      p.ord = k + 1;
      p.why = reason[k] || '这里不太像端面';
      queue.push(p);
    });
    if (!queue.length) return;

    reviewQueue = queue;
    reviewIdx = -1;
    overlay.redraw();

    $('rvText').textContent = `有 ${queue.length} 处拿不准，要我带你逐个看吗`;
    $('rvRow').hidden = false;
    $('rvActs').hidden = true;
    $('reviewBar').hidden = false;
  }, 40);
}

function startReview() {
  if (!reviewQueue.length) return;
  reviewIdx = -1;
  $('rvRow').hidden = true;
  $('rvActs').hidden = false;
  nextReview();
}

function nextReview() {
  for (const p of reviewQueue) p.focus = false;
  reviewIdx++;

  // 跳过已经被删掉/被撤销掉的点
  while (reviewIdx < reviewQueue.length && !editor.points.includes(reviewQueue[reviewIdx])) {
    reviewIdx++;
  }

  if (reviewIdx >= reviewQueue.length) {
    finishReview();
    return;
  }

  const p = reviewQueue[reviewIdx];
  p.focus = true;
  overlay.focusOn(p, 3.4);

  $('rvText').textContent =
    `${reviewIdx + 1}/${reviewQueue.length} · ${p.why || '这里不太像端面'}`;
}

function finishReview() {
  for (const p of reviewQueue) {
    p.susp = false;
    p.focus = false;
  }
  overlay.resetView();
  overlay.redraw();

  $('rvRow').hidden = true;
  $('rvActs').hidden = true;
  $('rvText').textContent = `核对完了 · 现在 ${overlay.countInside()} 根`;
  $('reviewBar').hidden = false;

  const q = reviewQueue;
  reviewQueue = [];
  setTimeout(() => {
    // 期间用户可能又换了照片，别把新提示条关掉
    if (reviewQueue.length === 0 && $('rvText').textContent.startsWith('核对完了')) {
      $('reviewBar').hidden = true;
    }
  }, 2600);
  void q;
}

// ---------- 页面切换 ----------

/** 记一笔「现在在结果页」。手机上按返回键才不会直接退出网页 */
let inResult = false;

function showResult() {
  $('homeView').hidden = true;
  $('resultView').hidden = false;
  if (!inResult) {
    inResult = true;
    // 压一条历史记录。没有它，手机侧滑/返回键会直接离开网页，
    // 连地址都要重新输。
    try { history.pushState({ page: 'result' }, ''); } catch { /* 某些内置浏览器禁用了，忽略 */ }
  }
}

function showHome() {
  $('resultView').hidden = true;
  $('homeView').hidden = false;
  inResult = false;
}

function exitEditMode() {
  editing = false;
  editor.setEditing(false);
  $('btnEdit').textContent = '手动调整';
  $('toolbar').hidden = true;
  $('modeGroup').hidden = true;
  $('tvTip').textContent = '拖白框的角或边中点改范围 · 松手自动重扫';
}

function enterEditMode() {
  editing = true;
  editor.setEditing(true);
  $('btnEdit').textContent = '完成';
  $('toolbar').hidden = false;
  $('modeGroup').hidden = !editor.split;
  $('tvTip').textContent = '双指放大后，点红点可删、点空白可加';
}

async function handleFile(file) {
  if (!file || busy) return;
  busy = true;

  // 换图了：把还挂着的重扫任务作废，免得旧结果盖到新照片上
  clearTimeout(rescanTimer);
  rescanSeq++;   // 让在途的重扫结果全部过期

  // 立刻切到结果页。解码 3~4 MB 的照片要几百毫秒，
  // 等 decode 完再切的话，用户会看到画面停在首页再跳过去。
  overlay.clear();
  showResult();
  exitEditMode();
  clearReview();
  overrideCount = null;
  $('btnPrecise').hidden = true;
  $('btnPrecise').disabled = false;
  $('btnPrecise').textContent = '再算准一点';

  $('busy').hidden = false;
  $('tvCount').textContent = '--';
  $('tvStatus').textContent = '正在读取照片';
  $('tvStatus').style.color = '';
  $('tvMeta').textContent = '';
  $('btnAgain').disabled = true;
  $('btnEdit').disabled = true;

  const url = URL.createObjectURL(file);

  try {
    const img = new Image();
    img.src = url;
    await img.decode();

    currentImage = img;

    // 先把图画出来，用户能立刻看到照片，不用干等推理
    overlay.setImage(img);

    // 模型还没下完就在这里等。照片已经画出来了、状态栏写着进度，
    // 用户看得见「在动」，不觉得自己被卡住。
    if (!workerReady) {
      $('tvStatus').textContent = '正在准备模型…';
      await ready;
    }

    $('tvStatus').textContent = '正在识别...';

    const { groups, sum, preMs, inferMs, postMs } = await detectQueued(img);
    const boxes = groups[SIZE] || [];
    const points = Overlay.boxesToPoints(boxes);

    // 先定框再灌点：框一出现就是套住签子的样子，用户不用动
    overlay.setFrame(autoFrame(points, img));
    editor.reset(points);   // reset 里会 emit，计数只算框内

    // 数字和红点已经上屏了，这时候再慢慢算「哪几个拿不准」
    runSuspicion(img);

    const hint = buildHint(sum);
    if (hint) {
      $('tvStatus').textContent = hint;
      $('tvStatus').style.color = '#BA7517';
    } else {
      $('tvStatus').textContent = '识别完成';
      $('tvStatus').style.color = '#888780';
    }

    $('tvMeta').textContent =
      `${img.naturalWidth} × ${img.naturalHeight}  ·  `
      + `预处理 ${Math.round(preMs)} / 推理 ${Math.round(inferMs)} / 后处理 ${Math.round(postMs)} ms`;

    // 精准模式只在「整齐一把、端面朝上」这种拍法下有效（桶装乱堆会变差），
    // 所以不做成默认，等用户自己判断要不要点
    $('btnPrecise').hidden = false;
  } catch (err) {
    console.error(err);
    $('tvCount').textContent = '--';
    $('tvStatus').textContent = `出错了：${err?.message || err}`;
    $('tvStatus').style.color = '#BA7517';
  } finally {
    URL.revokeObjectURL(url);
    busy = false;
    $('busy').hidden = true;
    $('btnAgain').disabled = false;
    $('btnEdit').disabled = false;
  }
}

// ---------- 精准模式 ----------

let preciseLoaded = false;

/**
 * 银行家舍入（逢 .5 取偶），和 numpy 的 round 保持一致。
 *
 * 为什么不能用 Math.round：Math.round(50.5) = 51，而 numpy 的 round(50.5) = 50。
 * 融合结果经常正好落在 .5 上（两个模型差 1 时就是），差这一下就会让
 * 「刚好对」变成「差一根」。Python 侧所有评估都用的是 numpy 的规则。
 */
function bankerRound(x) {
  const f = Math.floor(x);
  const d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

/**
 * 用 1280 + 2560 两个模型各跑一遍，计数取平均。
 *
 * 为什么是这两个尺寸：它们处在尺度的两端，误差方向相反（一个偏少、一个偏多），
 * 平均之后互相抵消。9 张真值上全对从 2/9 提到 7/9，MAE 仍是 1.56。
 * 代价是多约 1.4 秒推理 + 15 MB 模型，所以做成按需触发。
 */
async function runPrecise() {
  const img = currentImage;
  if (!img || busy) return;

  busy = true;
  const btn = $('btnPrecise');
  btn.disabled = true;

  try {
    if (!preciseLoaded) {
      $('tvStatus').textContent = '正在下载精准模型（15 MB）…';
      $('tvStatus').style.color = '';
      await loadModel(PRECISE_SIZE);
      preciseLoaded = true;
    }

    $('tvStatus').textContent = '精准模式计算中…';
    const { groups, preMs, inferMs, postMs } = await detectQueued(img, null, [SIZE, PRECISE_SIZE]);

    // 两个模型各自的结果都要按同一个自动框过滤，否则和默认模式的计数口径不一致
    // （默认模式只数框内的点，框外的是被 autoFrame 判为离群的）
    const ptsA = Overlay.boxesToPoints(groups[SIZE] || []);
    const ptsB = Overlay.boxesToPoints(groups[PRECISE_SIZE] || []);
    const frame = autoFrame(ptsB, img);
    const inF = (p) => p.x >= frame.x && p.x <= frame.x + frame.w
      && p.y >= frame.y && p.y <= frame.y + frame.h;

    const a = ptsA.filter(inF).length;
    const b = ptsB.filter(inF).length;
    const fused = bankerRound((a + b) / 2);

    // 框用 2560 那组（更密、更接近融合值）；数字用融合值
    const pts = ptsB.filter(inF);
    overlay.setFrame(frame);
    editor.reset(pts);

    overrideCount = fused;
    $('tvCount').textContent = String(fused);
    $('tvStatus').textContent = `精准：1280 给 ${a} · 2560 给 ${b} → 融合 ${fused}`;
    $('tvStatus').style.color = '#888780';
    $('tvMeta').textContent =
      `${img.naturalWidth} × ${img.naturalHeight}  ·  `
      + `预处理 ${Math.round(preMs)} / 推理 ${Math.round(inferMs)} / 后处理 ${Math.round(postMs)} ms`;
    btn.textContent = '已用精准模式';
  } catch (err) {
    console.error(err);
    $('tvStatus').textContent = `精准模式失败：${err?.message || err}`;
    $('tvStatus').style.color = '#BA7517';
    btn.disabled = false;
  } finally {
    busy = false;
  }
}

// ---------- 事件绑定 ----------

function bind() {
  overlay = new Overlay($('canvas'));

  editor = new Editor({
    canvas: $('canvas'),
    overlay,
    onChange: ({ count, canUndo }) => {
      // 用户一动点，融合值就不再成立（框和数字必须对得上），回到实际点数
      overrideCount = null;
      $('tvCount').textContent = String(count);
      $('btnUndo').disabled = !canUndo;
    },
    // 拖完框松开手 → 重新扫一遍框内
    onFrameChange: () => scheduleRescan(),
  });

  window.__overlay = overlay;
  window.__editor = editor;

  $('inputCamera').addEventListener('change', (e) => {
    const f = e.target.files?.[0];
    e.target.value = '';
    handleFile(f);
  });

  $('inputGallery').addEventListener('change', (e) => {
    const f = e.target.files?.[0];
    e.target.value = '';
    handleFile(f);
  });

  // 「再来一张」直接开相机，不退回首页
  $('inputCamera2').addEventListener('change', (e) => {
    const f = e.target.files?.[0];
    e.target.value = '';
    handleFile(f);
  });

  $('btnAgain').addEventListener('click', () => $('inputCamera2').click());

  // 回首页：用 history.back()，这样和手机返回键走同一条路径，状态不会分叉
  $('btnBack').addEventListener('click', () => {
    if (inResult) history.back();
    else showHome();
  });

  // 手机侧滑/返回键 —— 回到首页，而不是退出整个网页
  window.addEventListener('popstate', () => {
    if (inResult) showHome();
  });

  $('btnEdit').addEventListener('click', () => {
    if (!currentImage) return;
    if (!editing) dismissReview();
    editing ? exitEditMode() : enterEditMode();
  });

  $('btnPrecise').addEventListener('click', runPrecise);

  $('splitToggle').addEventListener('change', (e) => {
    editor.setSplit(e.target.checked);
    $('modeGroup').hidden = !(editing && e.target.checked);
  });

  $('btnAdd').addEventListener('click', () => setMode('add'));
  $('btnDel').addEventListener('click', () => setMode('del'));

  $('btnUndo').addEventListener('click', () => {
    // 撤销会把点集整体换掉，橙圈标记跟着失效，直接收掉提示条
    dismissReview();
    editor.undo();
  });

  // ---------- 待确认核对 ----------
  $('btnReview').addEventListener('click', startReview);
  $('btnSkip').addEventListener('click', dismissReview);
  $('btnQuit').addEventListener('click', dismissReview);

  $('btnKeep').addEventListener('click', () => {
    const p = reviewQueue[reviewIdx];
    if (p) {
      p.susp = false;
      p.focus = false;
      p.ord = 0;
    }
    overlay.redraw();
    nextReview();
  });

  $('btnDrop').addEventListener('click', () => {
    const p = reviewQueue[reviewIdx];
    if (p) {
      p.susp = false;
      p.focus = false;
      overlay.redraw();
      editor.removeByRef(p);
    }
    nextReview();
  });
}

function setMode(mode) {
  editor.setMode(mode);
  const isAdd = mode === 'add';
  $('btnAdd').classList.toggle('on', isAdd);
  $('btnDel').classList.toggle('on', !isAdd);
}

// ---------- 启动 ----------

(async function main() {
  bind();

  // 故意不 await：按钮从第一帧就可以点。
  // 模型在后台下，用户点了拍照就先开相机、先拍，拍完回来再等模型。
  ready = initWorker();

  ready.then(() => {
    $('homeHint').textContent = '签子端面朝上 · 从正上方拍';
  }).catch((err) => {
    console.error(err);
    $('homeHint').textContent = `模型加载失败：${err?.message || err}`;
    $('homeHint').style.color = '#BA7517';
  });

  // 调试用：地址栏带 ?img=test/01.jpg 时自动跑一张
  const autoImg = new URLSearchParams(location.search).get('img');
  if (autoImg) {
    const blob = await (await fetch(autoImg)).blob();
    await handleFile(blob);
  }
})();
