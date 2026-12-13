package com.luo.skewercount;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.util.AttributeSet;
import android.view.GestureDetector;
import android.view.MotionEvent;
import android.view.ScaleGestureDetector;
import android.view.View;

import java.util.ArrayList;
import java.util.List;

/**
 * 可缩放的结果视图。
 *
 * 只读态：只能放大/拖动查看，点击不改变任何红点。
 * 编辑态：点红点删除、点空白处新增；支持「同时」和「分开」两种模式。
 * 撤销栈从模型原始结果开始记录，一路撤销可回到刚识别完的状态。
 */
public class ZoomableResultView extends View {

    public static final int MODE_BOTH = 0;    // 点红点删、点空白加
    public static final int MODE_ADD = 1;     // 只能加
    public static final int MODE_DELETE = 2;  // 只能删

    public interface OnChangeListener {
        void onChanged(int count, boolean canUndo);
    }

    private static final int MAX_DISP_WIDTH = 1600;
    private static final float MAX_ZOOM = 5f;
    private static final float TAP_SLOP_DP = 22f;
    private static final float DOT_RADIUS_DP = 4f;

    private Bitmap image;
    private final List<float[]> points = new ArrayList<>();

    /** 每次真正发生增删后保存一份完整快照，第 0 个是模型原始结果 */
    private final List<List<float[]>> history = new ArrayList<>();

    private final Matrix matrix = new Matrix();
    private final Matrix invMatrix = new Matrix();

    private ScaleGestureDetector scaleDetector;
    private GestureDetector gestureDetector;

    private float minScale = 1f;
    private float maxScale = 5f;

    private boolean editing = false;
    private int editMode = MODE_BOTH;

    private final Paint fillPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint ringPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

    private OnChangeListener listener;

    public ZoomableResultView(Context ctx) {
        super(ctx);
        init();
    }

    public ZoomableResultView(Context ctx, AttributeSet attrs) {
        super(ctx, attrs);
        init();
    }

    private void init() {
        fillPaint.setColor(0xFFE24B4A);
        fillPaint.setStyle(Paint.Style.FILL);
        ringPaint.setColor(Color.WHITE);
        ringPaint.setStyle(Paint.Style.STROKE);

        scaleDetector = new ScaleGestureDetector(getContext(),
                new ScaleGestureDetector.SimpleOnScaleGestureListener() {
                    @Override
                    public boolean onScale(ScaleGestureDetector d) {
                        float factor = d.getScaleFactor();
                        float[] v = new float[9];
                        matrix.getValues(v);
                        float cur = v[Matrix.MSCALE_X];
                        float target = cur * factor;
                        if (target < minScale) factor = minScale / cur;
                        if (target > maxScale) factor = maxScale / cur;
                        matrix.postScale(factor, factor, d.getFocusX(), d.getFocusY());
                        constrain();
                        invalidate();
                        return true;
                    }
                });

        gestureDetector = new GestureDetector(getContext(),
                new GestureDetector.SimpleOnGestureListener() {
                    @Override
                    public boolean onDown(MotionEvent e) {
                        return true;
                    }

                    @Override
                    public boolean onScroll(MotionEvent e1, MotionEvent e2, float dx, float dy) {
                        if (e2.getPointerCount() > 1) return false;
                        matrix.postTranslate(-dx, -dy);
                        constrain();
                        invalidate();
                        return true;
                    }

                    @Override
                    public boolean onSingleTapConfirmed(MotionEvent e) {
                        handleTap(e.getX(), e.getY());
                        return true;
                    }

                    @Override
                    public boolean onDoubleTap(MotionEvent e) {
                        resetMatrix();
                        invalidate();
                        return true;
                    }
                });
    }

    public void setOnChangeListener(OnChangeListener l) {
        this.listener = l;
    }

    public void setEditing(boolean e) {
        this.editing = e;
    }

    public boolean isEditing() {
        return editing;
    }

    public void setEditMode(int mode) {
        this.editMode = mode;
    }

    /** 传入原图和原图坐标系下的框，内部转成显示副本坐标系 */
    public void setResult(Bitmap src, List<float[]> boxes) {
        int dispW = Math.min(MAX_DISP_WIDTH, src.getWidth());
        float ratio = dispW / (float) src.getWidth();
        int dispH = Math.max(1, Math.round(src.getHeight() * ratio));

        image = Bitmap.createScaledBitmap(src, dispW, dispH, true);

        points.clear();
        for (float[] b : boxes) {
            points.add(new float[]{(b[0] + b[2]) / 2f * ratio, (b[1] + b[3]) / 2f * ratio});
        }

        // 栈底 = 模型原始结果
        history.clear();
        history.add(snapshot(points));

        post(() -> {
            resetMatrix();
            invalidate();
        });
        notifyChanged();
    }

    public boolean canUndo() {
        return history.size() > 1;
    }

    /** 退回到上一步；一直退就到模型原始结果 */
    public void undo() {
        if (history.size() <= 1) return;
        history.remove(history.size() - 1);
        points.clear();
        points.addAll(snapshot(history.get(history.size() - 1)));
        notifyChanged();
        invalidate();
    }

    private void resetMatrix() {
        if (image == null || getWidth() == 0 || getHeight() == 0) return;
        float s = Math.min(getWidth() / (float) image.getWidth(),
                getHeight() / (float) image.getHeight());
        matrix.reset();
        matrix.postScale(s, s);
        matrix.postTranslate((getWidth() - image.getWidth() * s) / 2f,
                (getHeight() - image.getHeight() * s) / 2f);
        minScale = s;
        maxScale = s * MAX_ZOOM;
    }

    private void constrain() {
        if (image == null) return;
        float[] v = new float[9];
        matrix.getValues(v);
        float scale = v[Matrix.MSCALE_X];
        float tx = v[Matrix.MTRANS_X];
        float ty = v[Matrix.MTRANS_Y];
        float iw = image.getWidth() * scale;
        float ih = image.getHeight() * scale;

        float dx = 0f;
        if (iw <= getWidth()) {
            dx = (getWidth() - iw) / 2f - tx;
        } else if (tx > 0) {
            dx = -tx;
        } else if (tx + iw < getWidth()) {
            dx = getWidth() - (tx + iw);
        }

        float dy = 0f;
        if (ih <= getHeight()) {
            dy = (getHeight() - ih) / 2f - ty;
        } else if (ty > 0) {
            dy = -ty;
        } else if (ty + ih < getHeight()) {
            dy = getHeight() - (ty + ih);
        }

        if (dx != 0f || dy != 0f) matrix.postTranslate(dx, dy);
    }

    private void handleTap(float sx, float sy) {
        // 只读态：点了什么也不做
        if (!editing || image == null) return;

        float[] pt = {sx, sy};
        invMatrix.set(matrix);
        if (!invMatrix.invert(invMatrix)) return;
        invMatrix.mapPoints(pt);

        if (pt[0] < 0 || pt[1] < 0 || pt[0] > image.getWidth() || pt[1] > image.getHeight()) {
            return;
        }

        float[] v = new float[9];
        matrix.getValues(v);
        float scale = v[Matrix.MSCALE_X];
        float threshold = dp2px(TAP_SLOP_DP) / scale;

        int nearest = -1;
        float best = Float.MAX_VALUE;
        for (int i = 0; i < points.size(); i++) {
            float dx = points.get(i)[0] - pt[0];
            float dy = points.get(i)[1] - pt[1];
            float d = (float) Math.hypot(dx, dy);
            if (d < best) {
                best = d;
                nearest = i;
            }
        }
        boolean hit = nearest >= 0 && best <= threshold;

        boolean changed = false;
        if (editMode == MODE_ADD) {
            // 只加：点在红点上不动，避免误删
            if (!hit) {
                points.add(new float[]{pt[0], pt[1]});
                changed = true;
            }
        } else if (editMode == MODE_DELETE) {
            // 只删：点在空白处不动，避免误加
            if (hit) {
                points.remove(nearest);
                changed = true;
            }
        } else {
            if (hit) {
                points.remove(nearest);
            } else {
                points.add(new float[]{pt[0], pt[1]});
            }
            changed = true;
        }

        if (!changed) return;

        history.add(snapshot(points));
        notifyChanged();
        invalidate();
    }

    private void notifyChanged() {
        if (listener != null) listener.onChanged(points.size(), canUndo());
    }

    private static List<float[]> snapshot(List<float[]> src) {
        List<float[]> out = new ArrayList<>(src.size());
        for (float[] p : src) out.add(new float[]{p[0], p[1]});
        return out;
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        if (image == null) return;

        float[] v = new float[9];
        matrix.getValues(v);
        float scale = v[Matrix.MSCALE_X];
        if (scale <= 0) scale = 1f;

        canvas.save();
        canvas.concat(matrix);
        canvas.drawBitmap(image, 0, 0, null);

        float r = dp2px(DOT_RADIUS_DP) / scale;
        ringPaint.setStrokeWidth(dp2px(1.2f) / scale);
        for (float[] p : points) {
            canvas.drawCircle(p[0], p[1], r, fillPaint);
            canvas.drawCircle(p[0], p[1], r, ringPaint);
        }
        canvas.restore();
    }

    @Override
    public boolean onTouchEvent(MotionEvent e) {
        scaleDetector.onTouchEvent(e);
        gestureDetector.onTouchEvent(e);
        return true;
    }

    @Override
    protected void onSizeChanged(int w, int h, int ow, int oh) {
        super.onSizeChanged(w, h, ow, oh);
        resetMatrix();
    }

    private float dp2px(float dp) {
        return dp * getResources().getDisplayMetrics().density;
    }
}
