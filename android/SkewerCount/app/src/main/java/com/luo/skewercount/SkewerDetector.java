package com.luo.skewercount;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

/**
 * 数签子的检测器。把 letterbox / 推理 / NMS 三件事封装起来，
 * 上层只需要 detect(bitmap) 拿结果。
 */
public class SkewerDetector {

    /** 推理分辨率。1280 是实测峰值，再高反而变差（训练尺度 640 卡住了上限） */
    public static final int SIZE = 1280;
    public static final float CONF = 0.31f;
    public static final float IOU = 0.70f;

    public static class Result {
        public int count;
        /** 原图坐标系下的框：x1, y1, x2, y2, conf */
        public List<float[]> boxes = new ArrayList<>();
        public float avgConf;
        /** 置信度 > 0.5 的框占比，用来判断这张图到底看清楚没有 */
        public float highConfRatio;
        public long preMs, inferMs, postMs;
        public int srcWidth, srcHeight;
    }

    private final Context appCtx;
    private OrtEnvironment env;
    private OrtSession session;
    private volatile boolean ready = false;

    public SkewerDetector(Context ctx) {
        this.appCtx = ctx.getApplicationContext();
    }

    public void load() throws Exception {
        env = OrtEnvironment.getEnvironment();
        byte[] model = readAsset("best_" + SIZE + ".onnx");
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(4);
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        session = env.createSession(model, opts);
        ready = true;
    }

    public boolean isReady() {
        return ready;
    }

    public Result detect(Bitmap src) throws Exception {
        if (!ready) throw new IllegalStateException("模型还没加载完");

        Result r = new Result();
        r.srcWidth = src.getWidth();
        r.srcHeight = src.getHeight();

        long t0 = System.currentTimeMillis();
        Letterbox lb = letterbox(src, SIZE);
        float[] input = toTensor(lb.bitmap, SIZE);
        r.preMs = System.currentTimeMillis() - t0;

        long t1 = System.currentTimeMillis();
        float[][] pred = infer(input);
        r.inferMs = System.currentTimeMillis() - t1;

        long t2 = System.currentTimeMillis();
        r.boxes = postProcess(pred, lb);
        r.postMs = System.currentTimeMillis() - t2;

        r.count = r.boxes.size();
        float sum = 0f;
        int high = 0;
        for (float[] b : r.boxes) {
            sum += b[4];
            if (b[4] > 0.5f) high++;
        }
        r.avgConf = r.count > 0 ? sum / r.count : 0f;
        r.highConfRatio = r.count > 0 ? (float) high / r.count : 0f;
        return r;
    }

    public void close() {
        ready = false;
        try {
            if (session != null) session.close();
        } catch (Exception ignored) {
        }
        session = null;
    }

    // ---------- 内部实现 ----------

    private float[][] infer(float[] input) throws Exception {
        long[] shape = new long[]{1, 3, SIZE, SIZE};
        String inputName = session.getInputNames().iterator().next();
        try (OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(input), shape)) {
            Map<String, OnnxTensor> feeds = Collections.singletonMap(inputName, tensor);
            try (OrtSession.Result res = session.run(feeds)) {
                float[][][] v = (float[][][]) res.get(0).getValue();
                return v[0];
            }
        }
    }

    /** 输出是 [5, N]：前 4 行 cx,cy,w,h，第 5 行是置信度 */
    private List<float[]> postProcess(float[][] pred, Letterbox lb) {
        int n = pred[0].length;
        List<float[]> cand = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            float sc = pred[4][i];
            if (sc < CONF) continue;
            float cx = pred[0][i], cy = pred[1][i], w = pred[2][i], h = pred[3][i];
            cand.add(new float[]{cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, sc});
        }
        cand.sort((a, b) -> Float.compare(b[4], a[4]));
        if (cand.size() > 6000) cand = new ArrayList<>(cand.subList(0, 6000));

        boolean[] dead = new boolean[cand.size()];
        List<float[]> out = new ArrayList<>();
        for (int i = 0; i < cand.size(); i++) {
            if (dead[i]) continue;
            float[] a = cand.get(i);
            out.add(new float[]{
                    (a[0] - lb.dx) / lb.scale,
                    (a[1] - lb.dy) / lb.scale,
                    (a[2] - lb.dx) / lb.scale,
                    (a[3] - lb.dy) / lb.scale,
                    a[4]});
            for (int j = i + 1; j < cand.size(); j++) {
                if (!dead[j] && iou(a, cand.get(j)) > IOU) dead[j] = true;
            }
        }
        return out;
    }

    private static float iou(float[] a, float[] b) {
        float x1 = Math.max(a[0], b[0]);
        float y1 = Math.max(a[1], b[1]);
        float x2 = Math.min(a[2], b[2]);
        float y2 = Math.min(a[3], b[3]);
        float iw = x2 - x1, ih = y2 - y1;
        if (iw <= 0 || ih <= 0) return 0f;
        float inter = iw * ih;
        float ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
        return ua <= 0 ? 0f : inter / ua;
    }

    private byte[] readAsset(String name) throws Exception {
        try (InputStream is = appCtx.getAssets().open(name)) {
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[65536];
            int n;
            while ((n = is.read(buf)) > 0) bos.write(buf, 0, n);
            return bos.toByteArray();
        }
    }

    static class Letterbox {
        Bitmap bitmap;
        float scale;
        float dx, dy;
    }

    /** 与训练时一致：等比缩放 + 居中 + 114 灰边 */
    static Letterbox letterbox(Bitmap src, int size) {
        int sw = src.getWidth(), sh = src.getHeight();
        float scale = Math.min((float) size / sw, (float) size / sh);
        int nw = Math.max(1, Math.round(sw * scale));
        int nh = Math.max(1, Math.round(sh * scale));

        Bitmap resized = Bitmap.createScaledBitmap(src, nw, nh, true);
        Bitmap canvas = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888);
        Canvas c = new Canvas(canvas);
        c.drawColor(Color.rgb(114, 114, 114));
        float dx = (size - nw) / 2f;
        float dy = (size - nh) / 2f;
        c.drawBitmap(resized, dx, dy, null);

        Letterbox lb = new Letterbox();
        lb.bitmap = canvas;
        lb.scale = scale;
        lb.dx = dx;
        lb.dy = dy;
        return lb;
    }

    /** HWC -> CHW，归一化到 0~1 */
    static float[] toTensor(Bitmap bmp, int size) {
        int[] px = new int[size * size];
        bmp.getPixels(px, 0, size, 0, 0, size, size);
        int plane = size * size;
        float[] out = new float[3 * plane];
        for (int i = 0; i < plane; i++) {
            int p = px[i];
            out[i] = ((p >> 16) & 0xFF) / 255f;
            out[plane + i] = ((p >> 8) & 0xFF) / 255f;
            out[2 * plane + i] = (p & 0xFF) / 255f;
        }
        return out;
    }
}
