import cv2
import numpy as np
import tensorflow as tf
from model import hybrid_loss, dice_loss, ssim_loss

def extract_landing_zone(heatmap: np.ndarray, min_radius_m: float = 1.5,
                         altitude_m: float = 10.0, fov_deg: float = 90.0,
                         score_threshold: float = 0.7) -> dict:
    """물리적 제약을 고려한 안전 착륙 좌표 추출"""
    meter_per_pixel = (2.0 * altitude_m * np.tan(np.radians(fov_deg / 2.0))) / heatmap.shape[1]
    min_radius_px = max(1, int(min_radius_m / meter_per_pixel))

    binary = (heatmap > score_threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (min_radius_px * 2 + 1, min_radius_px * 2 + 1))
    safe_map = cv2.erode(binary, kernel)

    if safe_map.max() == 0:
        return {"status": "NO_SAFE_ZONE", "point": None, "score": 0.0, "min_radius_px": min_radius_px}

    masked_heatmap = heatmap * safe_map
    best_idx = np.unravel_index(np.argmax(masked_heatmap), masked_heatmap.shape)

    return {
        "status": "OK",
        "point": (int(best_idx[1]), int(best_idx[0])),
        "score": float(masked_heatmap[best_idx]),
        "min_radius_px": min_radius_px
    }

def export_tflite(model_path: str, output_path: str) -> None:
    """온보드 배포용 FP16 양자화 모델 변환"""
    print(f"\n📦 TFLite 변환 시작: {model_path}")
    loaded_model = tf.keras.models.load_model(
        model_path,
        custom_objects={'hybrid_loss': hybrid_loss, 'dice_loss': dice_loss, 'ssim_loss': ssim_loss}
    )
    converter = tf.lite.TFLiteConverter.from_keras_model(loaded_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]

    tflite_model = converter.convert()
    with open(output_path, 'wb') as f:
        f.write(tflite_model)

    size_kb = len(tflite_model) / 1024
    print(f"✅ TFLite 모델 저장 완료: {output_path} ({size_kb / 1024:.2f} MB)")