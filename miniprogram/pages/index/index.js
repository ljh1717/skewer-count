/* 诊断页：先确认「小程序能不能加载并跑通这个 YOLO 模型」。
 *
 * 不急着做完整 UI，因为有一个前置风险没排除：
 * 微信的 wx.createInferenceSession 虽然支持 ONNX，但底层引擎对算子有取舍，
 * YOLOv8 的输出层（Transpose / Reshape / Concat）不一定都被支持。
 * 这个页面就是用来一次性把问题暴露出来的。 */

Page({
  data: {
    log: [],
    sdk: '',
    hasApi: false,
    loaded: false,
    inferOk: false,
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
    this.push('运行平台 ' + (info.platform || '未知'));
    this.push('createInferenceSession：' + (hasApi ? '支持 ✓' : '不支持 ✗'));
    this.push('USER_DATA_PATH ' + wx.env.USER_DATA_PATH);
  },

  push(line) {
    // 新的一行放上面，省得用户往下翻
    this.setData({ log: [line].concat(this.data.log).slice(0, 60) });
    console.log('[diag]', line);
  },

  clearLog() {
    this.setData({ log: [] });
  },

  /** 用代码包内的路径加载（13 MB 的模型放代码包，开发者工具里需要关掉包大小校验） */
  testPackPath() {
    this.tryLoad('models/best_1280.onnx', '代码包路径');
  },

  /** 用用户目录加载（需要先把模型写进 USER_DATA_PATH） */
  testUserPath() {
    this.tryLoad(wx.env.USER_DATA_PATH + '/best_1280.onnx', '用户目录');
  },

  tryLoad(modelPath, label) {
    if (typeof wx.createInferenceSession !== 'function') {
      this.push('✗ 当前基础库没有 createInferenceSession，无法端侧推理');
      return;
    }

    this.push('--- [' + label + '] 尝试加载 ' + modelPath);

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
    });

    session.onLoad(() => {
      if (settled) return;
      settled = true;
      this.setData({ loaded: true });
      this.push('✓ 模型加载成功，开始试跑一次推理');
      this.runOnce(session);
    });

    // 兜底：15 秒还没回调，说明卡住了
    setTimeout(() => {
      if (!settled) this.push('… 15 秒无回调，可能仍在编译模型（13 MB 首次编译较慢）');
    }, 15000);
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
