import os
import cv2
import numpy as np
import albumentations as A
from tensorflow.keras.utils import Sequence
from config import IMG_SIZE

# ====================================================
# 🌟 증강 기법 (Transform)
# ====================================================
nadir_train_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Perspective(scale=(0.1, 0.2), keep_size=True, p=0.4),
    A.Rotate(limit=45, p=0.4),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
    A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.4),
    A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=0.4),
    A.GaussNoise(p=0.2),
    A.MotionBlur(blur_limit=3, p=0.2),
])

oblique_train_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Rotate(limit=10, p=0.4),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
    A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.4),
    A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=0.4),
    A.GaussNoise(p=0.2),
    A.MotionBlur(blur_limit=3, p=0.2),
])

val_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
])


def mask_to_heatmap(mask_binary: np.ndarray, sigma: int = 15) -> np.ndarray:
    """이진 마스크(0 or 255) → 가우시안 소프트 heatmap(0.0 ~ 1.0) 변환"""
    mask_f = mask_binary.astype(np.float32) / 255.0
    soft = cv2.GaussianBlur(mask_f, (0, 0), sigmaX=sigma)
    if soft.max() > 0:
        soft /= soft.max()
    return soft


class DroneDataGenerator(Sequence):
    def __init__(self, img_paths, mask_paths, batch_size, is_train=True):
        self.img_paths = img_paths
        self.mask_paths = mask_paths
        self.batch_size = batch_size
        self.is_train = is_train

    def __len__(self):
        return len(self.img_paths) // self.batch_size

    def __getitem__(self, index):
        idx = index * self.batch_size
        batch_img_paths = self.img_paths[idx: idx + self.batch_size]
        batch_mask_paths = self.mask_paths[idx: idx + self.batch_size]
        images, masks = [], []

        for i in range(len(batch_img_paths)):
            try:
                if not os.path.exists(batch_img_paths[i]) or os.path.getsize(batch_img_paths[i]) == 0: continue
                if not os.path.exists(batch_mask_paths[i]) or os.path.getsize(batch_mask_paths[i]) == 0: continue

                img_array = np.fromfile(batch_img_paths[i], np.uint8)
                if img_array.size == 0: continue

                img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                if img is None: continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                mask_array = np.fromfile(batch_mask_paths[i], np.uint8)
                if mask_array.size == 0: continue

                mask_raw = cv2.imdecode(mask_array, cv2.IMREAD_GRAYSCALE)
                if mask_raw is None: continue

                # 1. 증강 먼저 적용 (원본 이진 마스크 상태에서)
                if self.is_train:
                    aug = oblique_train_transform(image=img, mask=mask_raw) if 'aeroscapes' in batch_img_paths[
                        i].lower() else nadir_train_transform(image=img, mask=mask_raw)
                else:
                    aug = val_transform(image=img, mask=mask_raw)

                # 2. 증강된 마스크를 Soft Heatmap으로 변환 (버그 수정됨)
                final_soft_mask = mask_to_heatmap(aug['mask'], sigma=15)

                images.append(aug['image'] / 255.0)
                masks.append(np.expand_dims(final_soft_mask, axis=-1))

            except Exception as e:
                print(f"\n⚠️ 데이터 로딩 실패 (건너뜀): {batch_img_paths[i]} | 에러: {e}")
                continue

        if len(images) == 0:
            return self.__getitem__((index + 1) % len(self))

        return np.array(images), np.array(masks)