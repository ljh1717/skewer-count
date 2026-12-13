import java.io.FileInputStream
import java.util.Properties

plugins {
    alias(libs.plugins.android.application)
}

// 签名信息放在项目外的 keystore.properties，不写进代码
val keystoreProps = Properties()
val keystorePropsFile = rootProject.file("../keystore.properties")
if (keystorePropsFile.exists()) {
    FileInputStream(keystorePropsFile).use { keystoreProps.load(it) }
}

android {
    namespace = "com.luo.skewercount"
    compileSdk {
        version = release(37)
    }

    defaultConfig {
        applicationId = "com.luo.skewercount"
        minSdk = 26
        targetSdk = 37
        versionCode = 1
        versionName = "1.0"

        // 只打 arm64（骁龙 8 Gen 2 就是 arm64-v8a），其余三种架构会让包大 100MB+
        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    signingConfigs {
        create("release") {
            if (keystoreProps.isNotEmpty()) {
                storeFile = file(keystoreProps.getProperty("storeFile"))
                storePassword = keystoreProps.getProperty("storePassword")
                keyAlias = keystoreProps.getProperty("keyAlias")
                keyPassword = keystoreProps.getProperty("keyPassword")
            }
        }
    }

    buildTypes {
        release {
            signingConfig = signingConfigs.getByName("release")
            optimization {
                enable = true
                packageScope = setOf("androidx.**", "kotlin.**", "kotlinx.**")
            }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    // 模型是 assets 里的大文件，不能压，否则运行时解压慢
    androidResources {
        noCompress += listOf("onnx")
    }
}

dependencies {
    implementation(libs.appcompat)
    implementation(libs.activity.ktx)
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.31.1")
}
