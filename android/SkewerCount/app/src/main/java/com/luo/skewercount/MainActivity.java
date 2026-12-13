package com.luo.skewercount;

import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.PickVisualMediaRequest;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.content.FileProvider;

import java.io.File;

/**
 * 首页。只有两个入口：拍照 / 相册。
 * 全程零权限——相机交给系统相机 App，相册交给系统图片选择器。
 */
public class MainActivity extends AppCompatActivity {

    private Uri pendingPhotoUri;

    /** 拍照：系统相机拍完写进我们给的文件，拿回来的是全尺寸原图 */
    private final ActivityResultLauncher<Uri> cameraLauncher =
            registerForActivityResult(new ActivityResultContracts.TakePicture(), ok -> {
                if (ok && pendingPhotoUri != null) {
                    openResult(pendingPhotoUri);
                }
            });

    /** 相册：系统图片选择器，用户挑哪张才给哪张，不需要读存储权限 */
    private final ActivityResultLauncher<PickVisualMediaRequest> galleryLauncher =
            registerForActivityResult(new ActivityResultContracts.PickVisualMedia(), uri -> {
                if (uri != null) openResult(uri);
            });

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        TextView btnCamera = findViewById(R.id.btnCamera);
        TextView btnGallery = findViewById(R.id.btnGallery);

        btnCamera.setOnClickListener(v -> takePhoto());
        btnGallery.setOnClickListener(v -> galleryLauncher.launch(
                new PickVisualMediaRequest.Builder()
                        .setMediaType(ActivityResultContracts.PickVisualMedia.ImageOnly.INSTANCE)
                        .build()));
    }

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

    private void openResult(Uri uri) {
        Intent i = new Intent(this, ResultActivity.class);
        i.setData(uri);
        i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        startActivity(i);
    }
}
