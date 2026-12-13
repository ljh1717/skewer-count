/* 阶段 0 · 测速
 * 目标只有一个：在真手机上量出「推理一次要多久」。
 * 界面故意做得很土，因为这东西用完就扔，不值得打磨。 */

// 用纯 WASM 版入口（53 KB）。通用版 ort.min.mjs 会去找 29 MB 的 WebGPU wasm，
// 我们暂时没放那个文件，用了会 404。
import * as ort from '../lib/ort/ort.wasm.min.mjs';
import { preprocess, SIZE } from './preprocess.js';
import { postprocess, summarize, buildHint } from './postprocess.js';

const $ = (id) => document.getElementById(id);
const logEl = $('log');

function log(msg, cls = '') {
  const t = new Date().toLocaleTimeString('zh-CN', { hour12: false });
  const span = cls ? `<span class="${cls}">${msg}</span>` : msg;
  logEl.innerHTML += `[${t}] ${span}\n`;
  logEl.scrollTop = logEl.scrollHeight;
}

// ---------- 运行环境探测 ----------

const canThread = typeof SharedArrayBuffer !== 'undefined' && self.crossOriginIsolated === true;

// 允许用 ?threads=1 强制单线程，排查问题时用
const THREADS = (() => {
  const p = new URLSearchParams(location.search).get('threads');
  return p ? Number(p) : (canThread ? 4 : 1);
})();

function describeEnv() {
  const ua = navigator.userAgent;
  const isIOS = /iPhone|iPad|iPod/.test(ua);
  const isAndroid = /Android/.test(ua);
  const browser = /Edg\//.test(ua) ? 'Edge'
    : /Chrome\//.test(ua) && !/Edg|OPR/.test(ua) ? 'Chrome'
    : /Safari\//.test(ua) ? 'Safari'
    : /Firefox\//.test(ua) ? 'Firefox' : '未知';
  const platform = isIOS ? 'iOS' : isAndroid ? 'Android' : '桌面';

  $('envInfo').innerHTML =
    `${platform} · ${browser}　|　SIMD: ${ort.env.wasm.simd ? '开' : '关'}` +
    `　|　多线程: <b class="${canThread ? 'ok' : 'warn'}">${canThread ? '可用' : '不可用'}</b>`;

  log(`平台 ${platform} / ${browser}`);
  log(`SharedArrayBuffer: ${typeof SharedArrayBuffer !== 'undefined'}，crossOriginIsolated: ${self.crossOriginIsolated}`);
  log(canThread
    ? '多线程可用 → 用 4 线程推理'
    : '多线程不可用 → 只能单线程（页面缺少 COOP/COEP 头，或者设备不支持）',
    canThread ? 'ok' : 'warn');
}

// ---------- 模型加载 ----------

let session = null;

async function loadModel() {
  // 必须给绝对 URL。写 './lib/ort/' 会被按「当前模块所在目录」解析，
  // 而本文件在 /js/ 下，结果拼成 /js/lib/ort/，404。
  ort.env.wasm.wasmPaths = new URL('../lib/ort/', import.meta.url).href;
  ort.env.wasm.numThreads = THREADS;
  ort.env.wasm.proxy = false; // 主线程直跑，测的就是真实耗时

  const t0 = performance.now();
  log('开始下载模型 best_1280.onnx（13 MB）…');

  const resp = await fetch('./models/best_1280.onnx');
  if (!resp.ok) throw new Error(`模型下载失败 HTTP ${resp.status}`);

  // 带进度地读 body
  const total = Number(resp.headers.get('content-length')) || 0;
  const reader = resp.body.getReader();
  const chunks = [];
  let got = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    if (total) {
      $('mLoad').textContent = `下载中 ${(got / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB`;
    }
  }
  const buf = new Uint8Array(got);
  let off = 0;
  for (const c of chunks) { buf.set(c, off); off += c.length; }
  const downloadMs = performance.now() - t0;
  log(`模型下载完成 ${(got / 1048576).toFixed(1)} MB，用时 ${Math.round(downloadMs)} ms`);

  const t1 = performance.now();
  session = await ort.InferenceSession.create(buf.buffer, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  const initMs = performance.now() - t1;

  log(`会话创建完成，用时 ${Math.round(initMs)} ms`, 'ok');
  log(`输入名: ${session.inputNames.join(',')}　输出名: ${session.outputNames.join(',')}`);

  $('mLoad').textContent = `${Math.round(downloadMs + initMs)} ms`;
  return downloadMs + initMs;
}

// ---------- 图片选择 ----------

let currentImage = null;

async function loadImageFrom(url, label) {
  log(`载入图片：${label}`);

  // iOS Safari 对 createImageBitmap 支持不稳，统一用 Image 解码
  const img = new Image();
  img.src = url;
  await img.decode();

  currentImage = img;
  $('imgInfo').textContent = `原图 ${img.naturalWidth} × ${img.naturalHeight}`;
  $('previewCard').style.display = 'block';

  // 预览画布：等比缩到 560 宽以内，只为看清楚，不参与推理
  const maxW = 560;
  const ratio = Math.min(1, maxW / img.naturalWidth);
  const cv = $('preview');
  cv.width = Math.round(img.naturalWidth * ratio);
  cv.height = Math.round(img.naturalHeight * ratio);
  cv.getContext('2d').drawImage(img, 0, 0, cv.width, cv.height);

  $('btnRun').disabled = !session;
  $('btnRun').textContent = session ? '开始推理' : '模型未就绪';
}

function bindUI() {
  $('fileInput').addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    await loadImageFrom(url, `${file.name || '(相机)'} ${(file.size / 1024).toFixed(0)} KB`);
  });

  $('btnRun').addEventListener('click', runBench);
}

// ---------- 推理 + 计时 ----------

async function runOnce() {
  const t0 = performance.now();
  const { tensor, lb, ms: preMs } = preprocess(currentImage, SIZE);
  const preprocessMs = performance.now() - t0;

  const t1 = performance.now();
  const feeds = {};
  feeds[session.inputNames[0]] = new ort.Tensor('float32', tensor, [1, 3, SIZE, SIZE]);
  const results = await session.run(feeds);
  const inferMs = performance.now() - t1;

  const t2 = performance.now();
  const out = results[session.outputNames[0]];
  const boxes = postprocess(out.data, lb);
  const sum = summarize(boxes);
  const postMs = performance.now() - t2;

  // 释放输出张量，不然多跑几次内存会涨
  out.dispose?.();

  return { boxes, sum, preMs: preprocessMs, inferMs, postMs, totalMs: performance.now() - t0 };
}

async function runBench() {
  if (!session || !currentImage) return;

  $('btnRun').disabled = true;
  $('btnRun').textContent = '推理中…';
  $('bigNum').textContent = '…';

  try {
    // 第 1 次含 wasm 内存分配、JIT 预热，单独标记
    log('—— 第 1 次（含预热）——');
    const first = await runOnce();
    log(`预处理 ${first.preMs.toFixed(0)}ms　推理 ${first.inferMs.toFixed(0)}ms　后处理 ${first.postMs.toFixed(0)}ms`);

    // 再跑 2 次，取平均，这才是稳定后的真实速度
    const runs = [first];
    for (let i = 2; i <= 3; i++) {
      await new Promise((r) => setTimeout(r, 60));
      log(`—— 第 ${i} 次 ——`);
      const r = await runOnce();
      log(`预处理 ${r.preMs.toFixed(0)}ms　推理 ${r.inferMs.toFixed(0)}ms　后处理 ${r.postMs.toFixed(0)}ms`);
      runs.push(r);
    }

    // 稳态取第 2、3 次的平均
    const steady = runs.slice(1);
    const avg = (k) => steady.reduce((s, r) => s + r[k], 0) / steady.length;
    const last = runs[runs.length - 1];

    $('bigNum').textContent = last.sum.count;

    const hint = buildHint(last.sum);
    if (hint) {
      $('countLabel').innerHTML = `<span class="warn">${hint}</span>`;
    } else {
      $('countLabel').textContent = `平均置信度 ${(last.sum.avgConf * 100).toFixed(0)}%`;
    }

    $('mPre').textContent = `${avg('preMs').toFixed(0)} ms`;
    $('mInfer').textContent = `${avg('inferMs').toFixed(0)} ms`;
    $('mPost').textContent = `${avg('postMs').toFixed(0)} ms`;
    $('mTotal').textContent = `${avg('totalMs').toFixed(0)} ms`;

    $('detail').textContent =
      `稳态取第 2、3 次平均　|　首次推理 ${first.inferMs.toFixed(0)} ms　|　` +
      `后端 ${canThread ? 'wasm/4线程' : 'wasm/单线程'}`;

    const speed = avg('inferMs');
    log(`稳态推理 ${speed.toFixed(0)} ms　共 ${last.sum.count} 根`, speed < 2000 ? 'ok' : 'warn');
    if (speed > 6000) {
      log('⚠ 超过 6 秒，这个速度用户大概率不能接受，需要重新考虑方案', 'warn');
    }

    // 自动测试模式下把结果回传给服务器，方便无头环境读取（日志里会出现 /report 请求）
    if (new URLSearchParams(location.search).has('img')) {
      const q = new URLSearchParams({
        count: last.sum.count,
        pre: avg('preMs').toFixed(0),
        infer: avg('inferMs').toFixed(0),
        post: avg('postMs').toFixed(0),
        total: avg('totalMs').toFixed(0),
        first: first.inferMs.toFixed(0),
        avgConf: last.sum.avgConf.toFixed(3),
        threads: canThread ? 4 : 1,
      });
      fetch(`/report?${q}`).catch(() => {});
    }
  } catch (err) {
    log(`出错：${err?.message || err}`, 'warn');
    console.error(err);
    $('bigNum').textContent = '—';
    $('countLabel').innerHTML = `<span class="warn">${err?.message || '推理失败'}</span>`;
  } finally {
    $('btnRun').disabled = false;
    $('btnRun').textContent = '再跑一次';
  }
}

// ---------- 启动 ----------

(async function main() {
  try {
    log('页面已加载，开始初始化 onnxruntime-web…');
    describeEnv();
    await loadModel();
    bindUI();
    $('btnRun').textContent = session ? '请先选图' : '模型未就绪';
    log('准备就绪，选一张图然后点「开始推理」', 'ok');

    // 自动测试模式：地址栏带 ?img=test/02.jpg 时，自动载图并跑完
    const autoImg = new URLSearchParams(location.search).get('img');
    if (autoImg) {
      log(`自动测试模式：${autoImg}`, 'ok');
      await loadImageFrom(autoImg, autoImg);
      await runBench();
    }
  } catch (err) {
    log(`初始化失败：${err?.message || err}`, 'warn');
    console.error(err);
    $('envInfo').innerHTML = `<span class="warn">初始化失败：${err?.message || err}</span>`;
  }
})();
