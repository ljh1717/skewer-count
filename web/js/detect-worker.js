/* 推理 Worker。
 *
 * 主线程把 letterbox 后的 RGBA 像素传过来（transfer，零拷贝），
 * 本线程负责：RGBA → CHW float32 → 推理 → NMS，然后把框列表传回去。
 *
 * 支持多个输入尺寸同时挂载（1280 快 / 2560 准）。
 * 2560 是惰性加载的 —— 首屏只下 13 MB，用户点了「精准模式」才去下另外 15 MB。
 * 这样不点精准的用户不会为它买单。
 */

import * as ort from '../lib/ort/ort.wasm.min.mjs';
import { rawBoxes, nmsMerge, summarize, MERGE_IOU, CONF, CONF_BY_SIZE } from './postprocess.js';

/** size -> InferenceSession */
const sessions = new Map();
/** 正在下载 / 正在建的 size，避免重复请求 */
const pending = new Map();

let threads = 1;
let wasmPaths = '';

self.onmessage = async (e) => {
  const { type, id } = e.data;
  try {
    if (type === 'init') {
      wasmPaths = e.data.wasmPaths;
      threads = e.data.threads;
      ort.env.wasm.wasmPaths = wasmPaths;
      ort.env.wasm.numThreads = threads;
      await ensure(e.data.modelUrl, e.data.size);
      self.postMessage({ type: 'ready' });
      return;
    }

    if (type === 'load') {
      await ensure(e.data.modelUrl, e.data.size);
      self.postMessage({ type: 'loaded', size: e.data.size, id });
      return;
    }

    if (type === 'detect') {
      const out = await run(e.data);
      self.postMessage({ type: 'result', id, ...out });
      return;
    }
  } catch (err) {
    self.postMessage({ type: 'error', id, message: err?.message || String(err) });
  }
};

async function ensure(modelUrl, size) {
  if (sessions.has(size)) return sessions.get(size);
  if (pending.has(size)) return pending.get(size);

  const job = (async () => {
    const resp = await fetch(modelUrl);
    if (!resp.ok) throw new Error(`模型下载失败 HTTP ${resp.status}`);

    const total = Number(resp.headers.get('content-length')) || 0;
    const reader = resp.body.getReader();
    const chunks = [];
    let got = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.length;
      if (total) self.postMessage({ type: 'progress', size, ratio: got / total });
    }

    const buf = new Uint8Array(got);
    let off = 0;
    for (const c of chunks) { buf.set(c, off); off += c.length; }

    const s = await ort.InferenceSession.create(buf.buffer, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    sessions.set(size, s);
    pending.delete(size);
    return s;
  })();

  pending.set(size, job);
  return job;
}

/** RGBA（HWC）转 CHW float32 并除以 255 */
function rgbaToTensor(rgba, size) {
  const plane = size * size;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    const p = i * 4;
    out[i] = rgba[p] / 255;
    out[plane + i] = rgba[p + 1] / 255;
    out[2 * plane + i] = rgba[p + 2] / 255;
  }
  return out;
}

async function infer(rgba, size) {
  const s = sessions.get(size);
  if (!s) throw new Error(`模型 ${size} 还没准备好`);

  const t0 = performance.now();
  const tensor = rgbaToTensor(rgba, size);
  const t1 = performance.now();

  const feeds = {};
  feeds[s.inputNames[0]] = new ort.Tensor('float32', tensor, [1, 3, size, size]);
  const results = await s.run(feeds);
  const t2 = performance.now();

  const out = results[s.outputNames[0]];
  const data = out.data;
  out.dispose?.();

  return { data, preMs: t1 - t0, inferMs: t2 - t1 };
}

/**
 * 跑一遍或多遍识别，按尺寸分组，分别合并。
 *
 * @param {{buffers: ArrayBuffer[], lbs: Array<object>, sizes: number[], flipW: number}} p
 *   buffers/lbs/sizes 一一对应；同一个 size 的两遍（原图、镜像）会被合并成一组
 * @returns {{groups: Object<number, Array>, sum: object, preMs: number, inferMs: number, postMs: number}}
 */
async function run({ buffers, lbs, sizes, flipW }) {
  const acc = new Map();
  let preMs = 0;
  let inferMs = 0;

  for (let i = 0; i < buffers.length; i++) {
    const size = sizes[i];
    const rgba = new Uint8ClampedArray(buffers[i]);
    const r = await infer(rgba, size);
    preMs += r.preMs;
    inferMs += r.inferMs;
    if (!acc.has(size)) acc.set(size, []);
    // 主线程按「原图、镜像、原图、镜像」成对发送，所以偶数索引是原图
    const conf = CONF_BY_SIZE[size] ?? CONF;
    acc.get(size).push(...rawBoxes(r.data, lbs[i], i % 2 === 0 ? 0 : flipW, conf));
  }

  const t3 = performance.now();
  const groups = {};
  let first = null;
  for (const [size, boxes] of acc) {
    const merged = nmsMerge(boxes, MERGE_IOU);
    groups[size] = merged;
    if (first === null || size === 1280) first = merged;
  }
  const postMs = performance.now() - t3;

  return { groups, sum: summarize(first || []), preMs, inferMs, postMs };
}
