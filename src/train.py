import os
import sys

# ====================================================
# 🚀 1. GPU 환경 설정 (반드시 다른 tf 임포트보다 최상단)
# ====================================================
cuda_path = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin'
cudnn_path = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\libnvvp'

if os.path.exists(cuda_path):
    os.environ['PATH'] = cuda_path + os.pathsep + os.environ['PATH']
    if hasattr(os, 'add_dll_directory'): os.add_dll_directory(cuda_path)
if os.path.exists(cudnn_path):
    if hasattr(os, 'add_dll_directory'): os.add_dll_directory(cudnn_path)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import tensorflow as tf
from glob import glob
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping

# 분할된 모듈 임포트
from config import *
from dataset import DroneDataGenerator
from model import create_model, hybrid_loss, dice_loss, ssim_loss
from utils import export_tflite

# GPU 메모리 누수 방지
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus: tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ GPU 활성화 완료: {gpus[0]}")
    except RuntimeError as e:
        print(f"❌ GPU 설정 에러: {e}")
else:
    print("⚠️ GPU를 찾을 수 없습니다. (CPU 모드)")

# ====================================================
# 🏃 2. 메인 실행 블록
# ====================================================
if __name__ == '__main__':
    search_pattern = os.path.join(PROCESSED_BASE_DIR, '**', str(IMG_SIZE), 'images', '*.jpg')
    all_img_paths = sorted(glob(search_pattern, recursive=True))

    sep = os.path.sep
    all_mask_paths = [p.replace(f"{sep}images{sep}", f"{sep}masks{sep}").replace('.jpg', '.png') for p in all_img_paths]

    print(f"🔄 데이터 로딩 완료 (총 {len(all_img_paths)}장)")
    if not all_img_paths:
        print(f"❌ '{IMG_SIZE}' 해상도의 데이터를 찾을 수 없습니다. 경로를 확인해주세요.")
        sys.exit()

    train_imgs, val_imgs, train_masks, val_masks = train_test_split(all_img_paths, all_mask_paths, test_size=0.2,
                                                                    random_state=42)

    MAX_TRAIN_PER_EPOCH = 10000
    MAX_VAL_PER_EPOCH = 2000
    train_steps = min(len(train_imgs) // BATCH_SIZE, MAX_TRAIN_PER_EPOCH // BATCH_SIZE)
    val_steps = min(len(val_imgs) // BATCH_SIZE, MAX_VAL_PER_EPOCH // BATCH_SIZE)

    train_gen = DroneDataGenerator(train_imgs, train_masks, BATCH_SIZE, is_train=True)
    val_gen = DroneDataGenerator(val_imgs, val_masks, BATCH_SIZE, is_train=False)

    if os.path.exists(MODEL_PATH):
        print(f"♻️ 기존 모델 불러오기: {MODEL_NAME}")
        final_model = tf.keras.models.load_model(
            MODEL_PATH, custom_objects={'hybrid_loss': hybrid_loss, 'dice_loss': dice_loss, 'ssim_loss': ssim_loss}
        )
    else:
        print("🆕 새로운 모델 생성 중...")
        final_model = create_model()

    final_model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss=hybrid_loss, metrics=['mae'])

    callbacks = [
        ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor='val_loss', verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6),
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    ]

    print(f"🚀 학습 시작! (에포크당 {train_steps * BATCH_SIZE}장)")
    with tf.device('/GPU:0'):
        final_model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS, callbacks=callbacks,
                        steps_per_epoch=train_steps, validation_steps=val_steps)

    tflite_path = MODEL_PATH.replace('.keras', '_fp16.tflite')
    export_tflite(MODEL_PATH, tflite_path)
    print("\n🏁 모든 작업 완료!")