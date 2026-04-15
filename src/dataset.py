import os
import cv2
import numpy as np
import albumentations as A
from tensorflow.keras.utils import Sequence
from config import IMG_SIZE, HEATMAP_SIGMA, RANDOM_SEED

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


def mask_to_heatmap(mask_binary: np.ndarray, sigma: int = HEATMAP_SIGMA) -> np.ndarray:
    """이진 마스크(0 or 255) → 가우시안 소프트 heatmap(0.0 ~ 1.0) 변환"""
    mask_f = mask_binary.astype(np.float32) / 255.0
    soft = cv2.GaussianBlur(mask_f, (0, 0), sigmaX=sigma)
    if soft.max() > 0:
        soft /= soft.max()
    return soft


def _is_oblique(img_path: str) -> bool:
    """경로명 기반으로 사시(oblique) 이미지 여부 판단. 기준 키워드를 리스트로 관리."""
    oblique_keywords = ["aeroscapes", "oblique", "side"]
    path_lower = img_path.lower()
    return any(kw in path_lower for kw in oblique_keywords)


class DroneDataGenerator(Sequence):
    def __init__(self, img_paths, mask_paths, batch_size, is_train=True, shuffle=True):
        assert len(img_paths) == len(mask_paths), "이미지와 마스크 개수가 일치해야 합니다."
        self.img_paths   = list(img_paths)
        self.mask_paths  = list(mask_paths)
        self.batch_size  = batch_size
        self.is_train    = is_train
        self.shuffle     = shuffle
        self._rng        = np.random.default_rng(seed=RANDOM_SEED)
        if self.shuffle and self.is_train:
            self._shuffle_data()

    # ------------------------------------------------------------------
    # Keras Sequence 인터페이스
    # ------------------------------------------------------------------
    def __len__(self):
        """완전한 배치 수만 반환 (마지막 불완전 배치 제외)"""
        return len(self.img_paths) // self.batch_size

    def on_epoch_end(self):
        """에포크 종료 시 데이터 셔플 → 학습 순서 다양화"""
        if self.shuffle and self.is_train:
            self._shuffle_data()

    def __getitem__(self, index):
        start = index * self.batch_size
        batch_img_paths  = self.img_paths [start: start + self.batch_size]
        batch_mask_paths = self.mask_paths[start: start + self.batch_size]

        images, masks = [], []
        for img_path, mask_path in zip(batch_img_paths, batch_mask_paths):
            result = self._load_sample(img_path, mask_path)
            if result is not None:
                images.append(result[0])
                masks.append(result[1])

        # 빈 배치 방지: 재귀 대신 이전 배치로 폴백
        if len(images) == 0:
            fallback = (index - 1) % len(self)
            return self.__getitem__(fallback)

        return np.array(images, dtype=np.float32), np.array(masks, dtype=np.float32)

    # ------------------------------------------------------------------
    # 내부 헬퍼
    # ------------------------------------------------------------------
    def _shuffle_data(self):
        indices = self._rng.permutation(len(self.img_paths))
        self.img_paths  = [self.img_paths[i]  for i in indices]
        self.mask_paths = [self.mask_paths[i] for i in indices]

    def _load_sample(self, img_path: str, mask_path: str):
        """단일 샘플 로드 및 전처리. 실패 시 None 반환."""
        try:
            # 파일 유효성 검사
            for p in (img_path, mask_path):
                if not os.path.exists(p) or os.path.getsize(p) == 0:
                    return None

            img_buf  = np.fromfile(img_path,  np.uint8)
            mask_buf = np.fromfile(mask_path, np.uint8)
            if img_buf.size == 0 or mask_buf.size == 0:
                return None

            img = cv2.imdecode(img_buf, cv2.IMREAD_COLOR)
            if img is None:
                return None
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            mask_raw = cv2.imdecode(mask_buf, cv2.IMREAD_GRAYSCALE)
            if mask_raw is None:
                return None

            # 증강 적용 (이진 마스크 상태에서)
            if self.is_train:
                transform = oblique_train_transform if _is_oblique(img_path) else nadir_train_transform
            else:
                transform = val_transform

            aug  = transform(image=img, mask=mask_raw)
            soft = mask_to_heatmap(aug["mask"])

            image_out = (aug["image"] / 255.0).astype(np.float32)
            mask_out  = np.expand_dims(soft, axis=-1).astype(np.float32)
            return image_out, mask_out

        except Exception as e:
            print(f"\n⚠️  데이터 로딩 실패 (건너뜀): {img_path} | 에러: {e}")
            return None