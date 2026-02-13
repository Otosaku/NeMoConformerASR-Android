plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
    id("maven-publish")
}

android {
    namespace = "com.otosaku.nemoconformerasr"
    compileSdk = 34

    defaultConfig {
        minSdk = 26
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        consumerProguardFiles("consumer-rules.pro")
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_1_8
        targetCompatibility = JavaVersion.VERSION_1_8
    }

    kotlinOptions {
        jvmTarget = "1.8"
    }

    publishing {
        singleVariant("release") {
            withSourcesJar()
        }
    }
}

dependencies {
    // ONNX Runtime for Android with NNAPI support (better device compatibility than ExecuTorch)
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.17.0")

    // NeMo Feature Extractor
    implementation("com.github.Otosaku:NeMoFeatureExtractor-Android:1.0.0")

    // Gson for JSON parsing
    implementation("com.google.code.gson:gson:2.13.2")

    // Testing
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.7.0")
}

publishing {
    publications {
        register<MavenPublication>("release") {
            groupId = "com.github.Otosaku"
            artifactId = "NeMoConformerASR-Android"
            version = "1.0.0"

            afterEvaluate {
                from(components["release"])
            }
        }
    }
}
