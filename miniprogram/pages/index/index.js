/* 诊断页：确认「小程序能不能加载并跑通这个 YOLO 模型」。
 *
 * 模型不走代码包 —— 小程序单个包上限 2 MB，而这个 ONNX 有 12.7 MB，
 * 拆成多少个分包都塞不进。所以改成首次使用时从 CDN 下载到本地文件系统，
 * 之后一直用本地那份（离线可用）。这也是所有大资源小程序的通行做法。
 *
 * 还有一件事这里要验证：微信的推理引擎对算子有取舍，
 * YOLOv8 输出层的 Transpose / Reshape / Concat 不一定都被支持。
 */

/** 模型地址。仓库是 public，走 jsDelivr（国内可直连，比 raw.githubusercontent 稳） */
const MODEL_URL =
  'https://cdn.jsdelivr.net/gh/ljh1717/skewer-count@main/web/models/best_1280.onnx';

/** 本地缓存路径 */
const LOCAL_MODEL = wx.env.USER_DATA_PATH + '/best_1280.onnx';

Page({
  data: {
    log: [],
    sdk: '',
    hasApi: false,
    loaded: false,
    inferOk: false,
    downloading: false,
  },

  onLoad() {
    let info = {};
    try {
      info = wx.getAppBaseInfo ? wx.getAppBaseInfo() : wx.getSystemInfoSync();
    } catch (e) {
      info = { SDKVersion: '未知' };
    }
    const hasApi = typeof wx.createInferenceSession === 'function';

    this.setData({ sdk: info.SDKVersion || '未知', hasApi });
    this.push('基础库版本 ' + (info.SDKVersion || '未知'));
    this.push('createInferenceSession：' + (hasApi ? '支持 ✓' : '不支持 ✗'));
    this.push('模型地址 ' + MODEL_URL);
    this.checkLocal();
  },

  push(line) {
    // 新的一行放上面，省得用户往下翻
    this.setData({ log: [line].concat(this.data.log).slice(0, 80) });
    console.log('[diag]', line);
  },

  clearLog() {
    this.setData({ log: [] });
  },

  /** 看看本地是不是已经有下载好的模型 */
  checkLocal() {
    try {
      const st = wx.getFileSystemManager().statSync(LOCAL_MODEL);
      this.push('本地已有模型 ' + (st.size / 1048576).toFixed(1) + ' MB');
    } catch (e) {
      this.push('本地暂无模型，需要下载');
    }
  },

  /** 主流程：下载（或复用本地）→ 加载 → 试跑一次 */
  async testDownload() {
    if (this.data.downloading) return;
    this.setData({ downloading: true });

    try {
      const path = await this.ensureModel();
      this.push('模型就绪：' + path);
      this.tryLoad(path, '本地文件');
    } catch (err) {
      this.push('✗ 下载失败：' + (err && err.message ? err.message : JSON.stringify(err)));
      this.push('→ 若是下载域名被拦，请在开发者工具「详情 → 本地设置」勾选「不校验合法域名」');
      this.setData({ downloading: false });
    }
  },

  /** 有就复用，没有就下载并落盘 */
  ensureModel() {
    return new Promise((resolve, reject) => {
      const fs = wx.getFileSystemManager();

      try {
        const st = fs.statSync(LOCAL_MODEL);
        if (st.size > 1024 * 1024) {
          this.push('复用本地模型，跳过下载');
          resolve(LOCAL_MODEL);
          return;
        }
      } catch (e) {
        /* 没有就继续下载 */
      }

      this.push('开始下载（约 12.7 MB）…');
      let lastPct = -10;

      const task = wx.downloadFile({
        url: MODEL_URL,
        success: (res) => {
          if (res.statusCode !== 200) {
            reject(new Error('HTTP ' + res.statusCode));
            return;
          }
          try {
            fs.copyFileSync(res.tempFilePath, LOCAL_MODEL);
            this.push('下载完成，已存到本地');
            resolve(LOCAL_MODEL);
          } catch (e) {
            reject(e);
          }
        },
        fail: (err) => reject(new Error(JSON.stringify(err))),
      });

      // 每 20% 才打一行，不然日志刷屏
      task.onProgressUpdate((p) => {
        if (p.progress - lastPct >= 20) {
          lastPct = p.progress;
          this.push('下载 ' + p.progress + '%');
        }
      });
    });
  },

  tryLoad(modelPath, label) {
    if (typeof wx.createInferenceSession !== 'function') {
      this.push('✗ 当前基础库没有 createInferenceSession，无法端侧推理');
      return;
    }

    this.push('--- [' + label + '] 加载 ' + modelPath);

    let session;
    try {
      session = wx.createInferenceSession({
        model: modelPath,
        precisionLevel: 4,
        typicalShape: { images: [1, 3, 1280, 1280] },
        allowQuantize: false,
        allowNPU: false,
      });
    } catch (err) {
      this.push('✗ 创建 session 抛异常：' + (err && err.message ? err.message : JSON.stringify(err)));
      return;
    }

    let settled = false;

    session.onError((err) => {
      if (settled) return;
      settled = true;
      this.push('✗ 加载失败：' + JSON.stringify(err));
      this.push('→ 若提示算子不支持，说明 YOLOv8 这条导出路径走不通');
    });

    session.onLoad(() => {
      if (settled) return;
      settled = true;
      this.setData({ loaded: true });
      this.push('✓ 模型加载成功，试跑一次推理');
      this.runOnce(session);
    });

    // 兜底：20 秒还没回调
    setTimeout(() => {
      if (!settled) this.push('… 20 秒无回调，可能仍在编译模型');
    }, 20000);
  },

  /** 用全 0 输入跑一遍，只关心「能不能跑通」和「输出形状」，不关心结果 */
  runOnce(session) {
    const size = 1280;
    const buf = new Float32Array(3 * size * size).buffer;

    const t0 = Date.now();
    session
      .run({
        images: {
          type: 'float32',
          data: buf,
          shape: [1, 3, size, size],
        },
      })
      .then((res) => {
        const ms = Date.now() - t0;
        const keys = Object.keys(res || {});
        if (!keys.length) {
          this.push('✗ 推理返回空');
          return;
        }
        const out = res[keys[0]];
        const shape = out && (out.shape || out.dimensions);
        this.setData({ inferOk: true });
        this.push('✓ 推理成功，耗时 ' + ms + ' ms');
        this.push('  输出名 ' + keys[0] + '，形状 ' + JSON.stringify(shape));
        this.push('  数据长度 ' + (out && out.data ? out.data.length : '?'));
        this.push('→ 算子全通过，可以做完整页面了');
      })
      .catch((err) => {
        this.push('✗ 推理失败：' + JSON.stringify(err));
        this.push('→ 大概率是某个算子不被支持，需要量化或改输出层');
      });
  },
});
