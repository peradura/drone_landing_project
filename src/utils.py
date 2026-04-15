import cv2
import numpy as np
import tensorflow as tf
from config import DEFAULT_ALTITUDE_M, DEFAULT_FOV_DEG, DEFAULT_MIN_RADIUS_M, SCORE_THRESHOLD


def extract_landing_zone(
    heatmap: np.ndarray,
    min_radius_m: float = DEFAULT_MIN_RADIUS_M,
    altitude_m: float   = DEFAULT_ALTITUDE_M,
    fov_deg: float      = DEFAULT_FOV_DEG,
    score_threshold: float = SCORE_THRESHOLD,
) -> dict:
    """
    물리적 제약을 고려한 안전 착륙 좌표 추출.

    Args:
        heatmap: 모델 출력 heatmap. shape [H, W] 또는 [H, W, 1] 모두 허용.
        min_radius_m: 착륙에 필요한 최소 안전 반경 (미터).
        altitude_m: 현재 드론 고도 (미터). FOV 기반 픽셀 스케일 계산에 사용.
        fov_deg: 카메라 수평 시야각 (도).
        score_threshold: 안전 구역으로 판단할 최소 heatmap 점수.

    Returns:
        dict:
            status         - "OK" | "NO_SAFE_ZONE"
            point          - (x, y) 픽셀 좌표 또는 None
            score          - 최대 heatmap 점수
            min_radius_px  - 픽셀 단위 최소 반경
    """
    # ── [H, W, 1] → [H, W] 정규화 (버그 수정) ──────────────────────
    hm = np.squeeze(heatmap)
    if hm.ndim != 2:
        raise ValueError(f"heatmap은 2D 또는 [H,W,1] shape이어야 합니다. 입력 shape: {heatmap.shape}")

    # 픽셀당 미터 계산 (핀홀 카메라 근사)
    meter_per_pixel = (2.0 * altitude_m * np.tan(np.radians(fov_deg / 2.0))) / hm.shape[1]
    min_radius_px   = max(1, int(min_radius_m / meter_per_pixel))

    # 임계값 이진화 후 모폴로지 침식으로 안전 반경 확보
    binary = (hm > score_threshold).astype(np.uint8)
    ksize  = min_radius_px * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    safe_map = cv2.erode(binary, kernel)

    if safe_map.max() == 0:
        return {"status": "NO_SAFE_ZONE", "point": None, "score": 0.0, "min_radius_px": min_radius_px}

    masked = hm * safe_map
    best_idx = np.unravel_index(np.argmax(masked), masked.shape)

    return {
        "status":         "OK",
        "point":          (int(best_idx[1]), int(best_idx[0])),   # (x, y)
        "score":          float(masked[best_idx]),
        "min_radius_px":  min_radius_px,
    }


def export_tflite(model_path: str, output_path: str, quantization: str = "fp16") -> None:
    """
    온보드 배포용 경량화 모델 변환.

    Args:
        model_path:   원본 .keras 모델 경로.
        output_path:  저장할 .tflite 경로.
        quantization: "fp16" (기본) 또는 "int8". INT8은 대표 데이터셋이 필요합니다.
    """
    # 순환 임포트 방지를 위해 함수 내부에서 임포트
    from model import hybrid_loss, dice_loss, ssim_loss

    print(f"\n📦 TFLite 변환 시작: {model_path}  [mode={quantization}]")
    loaded_model = tf.keras.models.load_model(
        model_path,
        custom_objects={"hybrid_loss": hybrid_loss, "dice_loss": dice_loss, "ssim_loss": ssim_loss},
    )

    converter = tf.lite.TFLiteConverter.from_keras_model(loaded_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    if quantization == "fp16":
        converter.target_spec.supported_types = [tf.float16]
    elif quantization == "int8":
        # INT8: 대표 데이터 제공이 없으면 FP16으로 폴백
        try:
            converter.target_spec.supported_ops = [
                tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
                tf.lite.OpsSet.TFLITE_BUILTINS,
            ]
            converter.inference_input_type  = tf.uint8
            converter.inference_output_type = tf.uint8
        except Exception as e:
            print(f"⚠️  INT8 설정 실패, FP16으로 폴백: {e}")
            converter.target_spec.supported_types = [tf.float16]
    else:
        raise ValueError(f"지원하지 않는 quantization 방식: {quantization}. 'fp16' 또는 'int8' 사용.")

    tflite_model = converter.convert()
    with open(output_path, "wb") as f:
        f.write(tflite_model)

    size_mb = len(tflite_model) / (1024 ** 2)
    print(f"✅ TFLite 모델 저장 완료: {output_path} ({size_mb:.2f} MB)")