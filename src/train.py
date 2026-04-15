"""
train.py — SLZ AI 모델 학습 스크립트

Docker (Linux) 및 로컬 (Windows/macOS) 환경 모두 지원.
Windows에서 실행 시 CUDA 경로는 환경변수 또는 아래 섹션에서 설정하세요.
"""
import os
import sys

# ====================================================
# 🚀 1. GPU 환경 설정 (반드시 tensorflow 임포트 전)
# ====================================================
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

# Windows 전용: CUDA DLL 경로 등록 (Docker/Linux 환경에서는 무시됨)
if sys.platform == "win32":
    _cuda_base = os.environ.get(
        "CUDA_PATH",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8",
    )
    for sub in ("bin", "libnvvp"):
        _p = os.path.join(_cuda_base, sub)
        if os.path.exists(_p):
            os.environ["PATH"] = _p + os.pathsep + os.environ["PATH"]
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(_p)

# ====================================================
# 2. 나머지 임포트
# ====================================================
import tensorflow as tf
from pathlib import Path
from glob import glob
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping

from config import (
    BATCH_SIZE, EPOCHS, IMG_SIZE, LEARNING_RATE, RANDOM_SEED,
    MODEL_PATH, PROCESSED_BASE_DIR,
    MAX_TRAIN_PER_EPOCH, MAX_VAL_PER_EPOCH, VAL_SPLIT,
)
from dataset import DroneDataGenerator
from model import create_model, hybrid_loss, dice_loss, ssim_loss
from utils import export_tflite


# ====================================================
# 3. GPU 메모리 설정
# ====================================================
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ GPU 활성화 완료: {[g.name for g in gpus]}")
    except RuntimeError as e:
        print(f"❌ GPU 설정 에러: {e}")
else:
    print("⚠️  GPU를 찾을 수 없습니다. (CPU 모드)")


# ====================================================
# 4. 메인 학습 블록
# ====================================================
def main():
    # ── 데이터 경로 수집 ────────────────────────────────────────
    search_pattern = str(
        Path(PROCESSED_BASE_DIR) / "**" / str(IMG_SIZE) / "images" / "*.jpg"
    )
    all_img_paths = sorted(glob(search_pattern, recursive=True))

    if not all_img_paths:
        print(f"❌ '{IMG_SIZE}' 해상도의 데이터를 찾을 수 없습니다. 경로를 확인하세요: {PROCESSED_BASE_DIR}")
        sys.exit(1)

    # 이미지 경로 → 마스크 경로 변환 (pathlib으로 OS 독립적 처리)
    all_mask_paths = [
        str(Path(p).parent.parent / "masks" / Path(p).stem) + ".png"
        for p in all_img_paths
    ]

    print(f"🔄 데이터 로딩 완료 (총 {len(all_img_paths):,}장)")

    # ── Train / Val 분할 ────────────────────────────────────────
    train_imgs, val_imgs, train_masks, val_masks = train_test_split(
        all_img_paths, all_mask_paths,
        test_size=VAL_SPLIT,
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    train_steps = min(len(train_imgs) // BATCH_SIZE, MAX_TRAIN_PER_EPOCH // BATCH_SIZE)
    val_steps   = min(len(val_imgs)   // BATCH_SIZE, MAX_VAL_PER_EPOCH   // BATCH_SIZE)

    train_gen = DroneDataGenerator(train_imgs, train_masks, BATCH_SIZE, is_train=True,  shuffle=True)
    val_gen   = DroneDataGenerator(val_imgs,   val_masks,   BATCH_SIZE, is_train=False, shuffle=False)

    # ── 모델 로드 또는 생성 ────────────────────────────────────
    if Path(MODEL_PATH).exists():
        print(f"♻️  기존 모델 불러오기: {MODEL_PATH}")
        model = tf.keras.models.load_model(
            MODEL_PATH,
            custom_objects={"hybrid_loss": hybrid_loss, "dice_loss": dice_loss, "ssim_loss": ssim_loss},
        )
    else:
        print("🆕 새로운 모델 생성 중...")
        model = create_model()

    # ── 컴파일 ────────────────────────────────────────────────
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=hybrid_loss,
        metrics=["mae"],
    )
    model.summary(line_length=100)

    # ── 콜백 ──────────────────────────────────────────────────
    callbacks = [
        ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor="val_loss", verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=1),
        EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True, verbose=1),
    ]

    # ── 학습 ──────────────────────────────────────────────────
    print(f"\n🚀 학습 시작! (에포크당 약 {train_steps * BATCH_SIZE:,}장 / 총 {EPOCHS} 에포크)\n")
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
        steps_per_epoch=train_steps,
        validation_steps=val_steps,
    )

    # ── TFLite 변환 ───────────────────────────────────────────
    tflite_path = MODEL_PATH.replace(".keras", "_fp16.tflite")
    export_tflite(MODEL_PATH, tflite_path, quantization="fp16")
    print("\n🏁 모든 작업 완료!")


if __name__ == "__main__":
    main()