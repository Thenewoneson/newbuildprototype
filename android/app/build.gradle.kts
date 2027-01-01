plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("com.chaquo.python")
}

android {
    namespace = "com.thenewoneson.newway"
    compileSdk = 35
    ndkVersion = "27.3.13750724"

    defaultConfig {
        applicationId = "com.thenewoneson.newway"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"

        ndk {
            abiFilters += setOf("arm64-v8a", "x86_64")
        }

        externalNativeBuild {
            cmake {
                cppFlags += listOf("-std=c++17", "-fexceptions", "-frtti")
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.31.5"
        }
    }

    sourceSets {
        getByName("main") {
            python {
                srcDirs(layout.buildDirectory.dir("generated/chaquopy/python"))
            }
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    chaquopy {
        defaultConfig {
            version = "3.12"
            pip {
                install("numpy==2.2.4")
            }
        }

        val horizonKvRepositoryRoot = rootProject.layout.projectDirectory.dir("..")
        val horizonKvPythonSources = layout.buildDirectory.dir("generated/chaquopy/python")

        tasks.register<Sync>("syncHorizonKvPythonSources") {
            from(horizonKvRepositoryRoot) {
                include("horizonkv/**/*.py")
                exclude("**/__pycache__/**")
            }
            into(horizonKvPythonSources)
        }

        tasks.named("preBuild") {
            dependsOn("syncHorizonKvPythonSources")
        }
    }

    packaging {
        jniLibs {
            useLegacyPackaging = true
        }
    }
}
