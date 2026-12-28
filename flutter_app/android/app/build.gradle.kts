import java.io.FileInputStream
import java.util.Properties

plugins {
    id("com.android.application")
    id("kotlin-android")
    id("dev.flutter.flutter-gradle-plugin")
}

val keystoreProperties = Properties()
val keystorePropertiesFile = rootProject.file("key.properties")
if (keystorePropertiesFile.exists()) {
    FileInputStream(keystorePropertiesFile).use { keystoreProperties.load(it) }
}

val envKeystorePath = System.getenv("ANDROID_KEYSTORE_PATH")
val releaseStoreFilePath = keystoreProperties.getProperty("storeFile") ?: envKeystorePath
val releaseStorePassword = keystoreProperties.getProperty("storePassword") ?: System.getenv("ANDROID_KEYSTORE_PASSWORD")
val releaseKeyAlias = keystoreProperties.getProperty("keyAlias") ?: System.getenv("ANDROID_KEY_ALIAS")
val releaseKeyPassword = keystoreProperties.getProperty("keyPassword") ?: System.getenv("ANDROID_KEY_PASSWORD")
val hasReleaseSigning = !releaseStoreFilePath.isNullOrBlank() &&
    !releaseStorePassword.isNullOrBlank() &&
    !releaseKeyAlias.isNullOrBlank() &&
    !releaseKeyPassword.isNullOrBlank() &&
    file(releaseStoreFilePath).exists()

android {
    namespace = "com.facenest.app"
    compileSdk = 36
    ndkVersion = flutter.ndkVersion

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = JavaVersion.VERSION_17.toString()
    }

    defaultConfig {
        applicationId = "com.facenest.app"
        minSdk = 26
        targetSdk = 36
        versionCode = flutter.versionCode
        versionName = flutter.versionName
        ndk {
            abiFilters += listOf("arm64-v8a", "armeabi-v7a")
        }
    }

    signingConfigs {
        if (hasReleaseSigning) {
            create("release") {
                storeFile = file(releaseStoreFilePath!!)
                storePassword = releaseStorePassword
                keyAlias = releaseKeyAlias
                keyPassword = releaseKeyPassword
            }
        }
    }

    packaging {
        jniLibs {
            useLegacyPackaging = false
            pickFirsts += listOf("lib/arm64-v8a/libonnxruntime.so", "lib/armeabi-v7a/libonnxruntime.so")
        }
    }

    buildTypes {
        release {
            // Uses release keystore from key.properties or ANDROID_KEYSTORE_* env vars when present.
            // Production CI sets REQUIRE_RELEASE_SIGNING=true (or -PrequireReleaseSigning=true) to forbid debug signing.
            val requireReleaseSigning =
                (System.getenv("REQUIRE_RELEASE_SIGNING")?.equals("true", ignoreCase = true) == true) ||
                    (project.findProperty("requireReleaseSigning")?.toString()?.equals("true", ignoreCase = true) == true)
            if (hasReleaseSigning) {
                signingConfig = signingConfigs.getByName("release")
            } else if (requireReleaseSigning) {
                throw GradleException(
                    "FaceNest release keystore is required for production release builds. " +
                        "Configure key.properties or ANDROID_KEYSTORE_PATH/PASSWORD/ALIAS/KEY_PASSWORD."
                )
            } else {
                logger.warn("FaceNest release keystore not configured; falling back to debug signing (DEV SMOKE ONLY — NOT for Play Store upload).")
                signingConfig = signingConfigs.getByName("debug")
            }
            isMinifyEnabled = false
            isShrinkResources = false
        }
    }
}

flutter {
    source = "../.."
}
