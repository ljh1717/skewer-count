package com.luo.skewercount;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.ImageDecoder;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.View;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;
import androidx.appcompat.widget.SwitchCompat;
import androidx.core.content.FileProvider;

import java.io.File;
import java.io.InputStream;

/**
 * 结果页。
 *
 * 默认是只读态：只能放大查看，点击不改变任何红点——因为不是所有人都需要调整。
 * 点「手动调整」才进入编辑态，此时才出现工具条（加删分开 / 撤销 / 加 / 删）。
 * 点「再来一张」直接调起相机，拍完在本页刷新，不再退回首页。
 */
public class ResultActivity extends AppCompatActivity {

    private TextView tvCount, tvStatus, tvMeta, tvTip, btnEdit, btnUndo, btnAdd, btnDel;
    private View toolbar, modeGroup;
    private SwitchCompat swSeparate;
    private ZoomableResultView ivImage;

    private final Handler ui = new Handler(Looper.getMainLooper());
    private SkewerDetector detector;
    private boolean editing = false;
    private Uri pendingPhotoUri;

    private final ActivityResultLauncher<Uri> cameraLauncher =
            registerForActivityResult(new ActivityResultContracts.TakePicture(), ok -> {
                if (ok && pendingPhotoUri != null) {
                    resetForNewPhoto();
                    Uri next = pendingPhotoUri;
                    new Thread(() -> runDetect(next)).start();
                }
            });

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_result);

        tvCount = findViewById(R.id.tvCount);
        tvStatus = findViewById(R.id.tvStatus);
        tvMeta = findViewById(R.id.tvMeta);
        tvTip = findViewById(R.id.tvTip);
        btnEdit = findViewById(R.id.btnEdit);
        btnUndo = findViewById(R.id.btnUndo);
        btnAdd = findViewById(R.id.btnAdd);
        btnDel = findViewById(R.id.btnDel);
        toolbar = findViewById(R.id.toolbar);
        modeGroup = findViewById(R.id.modeGroup);
        swSeparate = findViewById(R.id.swSeparate);
        ivImage = findViewById(R.id.ivImage);

        findViewById(R.id.btnShoot).setOnClickListener(v -> takePhoto());
        btnEdit.setOnClickListener(v -> toggleEditing());
        btnUndo.setOnClickListener(v -> ivImage.undo());
        btnAdd.setOnClickListener(v -> setMode(ZoomableResultView.MODE_ADD));
        btnDel.setOnClickListener(v -> setMode(ZoomableResultView.MODE_DELETE));

        swSeparate.setOnCheckedChangeListener((b, checked) -> {
            modeGroup.setVisibility(checked && editing ? View.VISIBLE : View.GONE);
            if (checked) {
                setMode(ZoomableResultView.MODE_ADD);
            } else {
                ivImage.setEditMode(ZoomableResultView.MODE_BOTH);
            }
        });

        ivImage.setOnChangeListener((count, canUndo) -> {
            tvCount.setText(String.valueOf(count));
            setUndoState(canUndo);
        });

        setUndoState(false);

        Uri uri = getIntent().getData();
        if (uri == null) {
            finish();
            return;
        }
        new Thread(() -> runDetect(uri)).start();
    }

    /** 「再来一张」：直接调系统相机，拍完回到本页刷新结果 */
    private void takePhoto() {
        try {
            File f = new File(getCacheDir(), "shot_" + System.currentTimeMillis() + ".jpg");
            pendingPhotoUri = FileProvider.getUriForFile(
                    this, getPackageName() + ".fileprovider", f);
            cameraLauncher.launch(pendingPhotoUri);
        } catch (Exception e) {
            Toast.makeText(this, "打不开相机：" + e.getMessage(), Toast.LENGTH_LONG).show();
        }
    }

    /** 新照片进来前，把旧结果和编辑态全部清干净 */
    private void resetForNewPhoto() {
        editing = false;
        ivImage.setEditing(false);
        ivImage.setEditMode(ZoomableResultView.MODE_BOTH);
        toolbar.setVisibility(View.GONE);
        modeGroup.setVisibility(View.GONE);
        swSeparate.setChecked(false);
        btnEdit.setText("手动调整");
        tvTip.setText("双指放大可查看细节");
        tvCount.setText("--");
        tvStatus.setText("正在识别...");
        tvStatus.setTextColor(0xFF888780);
        tvMeta.setText("");
        setUndoState(false);
    }

    private void toggleEditing() {
        editing = !editing;
        ivImage.setEditing(editing);
        toolbar.setVisibility(editing ? View.VISIBLE : View.GONE);
        btnEdit.setText(editing ? "完成" : "手动调整");

        if (editing) {
            tvTip.setText("双指放大后，点红点可删、点空白可加");
        } else {
            swSeparate.setChecked(false);
            modeGroup.setVisibility(View.GONE);
            ivImage.setEditMode(ZoomableResultView.MODE_BOTH);
            tvTip.setText("双指放大可查看细节");
        }
    }

    private void setMode(int mode) {
        ivImage.setEditMode(mode);
        boolean add = mode == ZoomableResultView.MODE_ADD;
        btnAdd.setBackgroundResource(add ? R.drawable.bg_mode_on : R.drawable.bg_mode_off);
        btnAdd.setTextColor(add ? 0xFFFFFFFF : 0xFF2C2C2A);
        btnDel.setBackgroundResource(add ? R.drawable.bg_mode_off : R.drawable.bg_mode_on);
        btnDel.setTextColor(add ? 0xFF2C2C2A : 0xFFFFFFFF);
    }

    private void setUndoState(boolean canUndo) {
        btnUndo.setEnabled(canUndo);
        btnUndo.setAlpha(canUndo ? 1f : 0.35f);
    }

    private void runDetect(Uri uri) {
        try {
            Bitmap src = decodeFull(uri);

            // 模型只加载一次，第二张开始就不用再等建会话
            if (detector == null) {
                detector = new SkewerDetector(this);
                detector.load();
            }
            SkewerDetector.Result r = detector.detect(src);

            final int w = src.getWidth(), h = src.getHeight();
            final String hint = buildHint(r);

            ui.post(() -> {
                tvCount.setText(String.valueOf(r.count));
                if (hint != null) {
                    tvStatus.setText(hint);
                    tvStatus.setTextColor(0xFFBA7517);
                } else {
                    tvStatus.setText("识别完成");
                    tvStatus.setTextColor(0xFF888780);
                }
                tvMeta.setText(w + " × " + h
                        + "  ·  预处理 " + r.preMs + " / 推理 " + r.inferMs + " / 后处理 " + r.postMs + " ms");
                ivImage.setResult(src, r.boxes);
            });
        } catch (Throwable t) {
            ui.post(() -> {
                tvStatus.setText("出错了：" + t.getClass().getSimpleName() + " " + t.getMessage());
                tvCount.setText("--");
            });
        }
    }

    /**
     * 三种情况给提示，命中任一即提示。
     * 注意：这三个阈值是初始值，需要用真实照片实测校准，可能会有误报。
     */
    private String buildHint(SkewerDetector.Result r) {
        if (r.count < 10) {
            return "没找到签子，确认是对准桶口拍的吗？";
        }
        if (r.avgConf < 0.45f) {
            return "这张不太清楚，建议重拍一张";
        }
        if (r.highConfRatio < 0.30f) {
            return "这张不太清楚，建议重拍一张";
        }
        return null;
    }

    /** 解码原图。API 28+ 用 ImageDecoder，它会自动按 EXIF 摆正方向 */
    private Bitmap decodeFull(Uri uri) throws Exception {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            ImageDecoder.Source s = ImageDecoder.createSource(getContentResolver(), uri);
            return ImageDecoder.decodeBitmap(s, (decoder, info, source) -> {
                decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
            });
        }
        try (InputStream is = getContentResolver().openInputStream(uri)) {
            return BitmapFactory.decodeStream(is);
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (detector != null) detector.close();
    }
}
