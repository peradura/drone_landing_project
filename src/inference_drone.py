"""
inference_drone.py — 드론 온보드 실시간 추론 엔진

TFLite 모델로 카메라 프레임을 처리하고 안전 착륙 좌표를 계산합니다.
"""
import time
import numpy as np
import cv2
import tflite_runtime.interpreter as tflite

from utils import extract_landing_zone
from config import DEFAULT_ALTITUDE_M, DEFAULT_FOV_DEG, DEFAULT_MIN_RADIUS_M, SCORE_THRESHOLD


class DroneInferenceEngine:
    """TFLite 기반 드론 착륙 구역 추론 엔진."""

    def __init__(self, model_path: str, num_threads: int = 4):
        self.interpreter = tflite.Interpreter(
            model_path=model_path,
            num_threads=num_threads,   # 멀티코어 활용
        )
        self.interpreter.allocate_tensors()

        self.input_details  = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        # 입력 크기: [1, H, W, C]
        _, self.input_h, self.input_w, _ = self.input_details[0]["shape"]

    def predict(self, frame: np.ndarray) -> np.ndarray:
        """
        BGR 프레임 → [H, W] heatmap (0.0~1.0).

        Args:
            frame: OpenCV BGR 이미지 (임의 해상도).

        Returns:
            2D heatmap (float32, shape=[H, W]).
        """
        # 전처리
        resized = cv2.resize(frame, (self.input_w, self.input_h))
        rgb     = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        batch   = np.expand_dims(rgb, 0).astype(np.float32) / 255.0

        # 추론
        self.interpreter.set_tensor(self.input_details[0]["index"], batch)
        self.interpreter.invoke()
        raw = self.interpreter.get_tensor(self.output_details[0]["index"])

        # [1, H, W, 1] → [H, W]  (버그 수정: squeeze 명시)
        return np.squeeze(raw)


def _draw_overlay(frame: np.ndarray, result: dict, fps: float) -> np.ndarray:
    """추론 결과를 프레임에 시각화."""
    vis = frame.copy()
    h, w = frame.shape[:2]

    if result["status"] == "OK":
        px, py = result["point"]
        r = result["min_radius_px"]

        # 원본 프레임 해상도에 맞춰 좌표 스케일 조정
        engine_h = engine_w = 224  # 모델 입력 크기
        sx = w / engine_w
        sy = h / engine_h
        px_scaled = int(px * sx)
        py_scaled = int(py * sy)
        r_scaled  = int(r  * ((sx + sy) / 2))

        cv2.circle(vis, (px_scaled, py_scaled), r_scaled, (0, 255, 0), 2)
        cv2.circle(vis, (px_scaled, py_scaled), 4, (0, 255, 0), -1)
        label = f"SAFE ({result['score']:.2f})"
        cv2.putText(vis, label, (px_scaled + 8, py_scaled - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    else:
        cv2.putText(vis, "NO SAFE ZONE", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.putText(vis, f"FPS: {fps:.1f}", (20, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return vis


# ====================================================
# 실제 드론 카메라 연결 및 실행 루프
# ====================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="드론 착륙 구역 실시간 탐지")
    parser.add_argument("--model",    default="models/SLZ_AI_224x224_DeepLabV3_fp16.tflite")
    parser.add_argument("--camera",   default=0, type=int, help="카메라 장치 번호 (기본: 0)")
    parser.add_argument("--altitude", default=DEFAULT_ALTITUDE_M, type=float, help="현재 고도 (m)")
    parser.add_argument("--fov",      default=DEFAULT_FOV_DEG,    type=float, help="카메라 수평 FOV (도)")
    parser.add_argument("--display",  action="store_true", help="시각화 창 표시 (헤드리스 환경에서는 사용 안 함)")
    parser.add_argument("--threads",  default=4, type=int, help="TFLite 추론 스레드 수")
    args = parser.parse_args()

    engine = DroneInferenceEngine(args.model, num_threads=args.threads)
    cap    = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        print(f"❌ 카메라를 열 수 없습니다. (장치 번호: {args.camera})")
        exit(1)

    print(f"✅ 추론 시작 | 고도: {args.altitude}m | FOV: {args.fov}°")
    print("   종료: Ctrl+C 또는 'q' 키")

    prev_time = time.time()
    fps = 0.0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("⚠️  프레임 읽기 실패. 재시도...")
                time.sleep(0.05)
                continue

            # AI 추론
            heatmap = engine.predict(frame)

            # 물리 제약 기반 착륙 좌표 산출
            result = extract_landing_zone(
                heatmap,
                altitude_m=args.altitude,
                fov_deg=args.fov,
            )

            # FPS 계산
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))
            prev_time = now

            if result["status"] == "OK":
                x, y = result["point"]
                print(f"✅ 착륙 좌표: X={x}, Y={y} | 신뢰도: {result['score']:.3f} | FPS: {fps:.1f}")
                # TODO: MAVLink로 FC에 좌표 전송
                # mavlink_send_landing_target(x, y)
            else:
                print(f"⚠️  안전 구역 없음. 탐색 중... | FPS: {fps:.1f}")

            if args.display:
                vis = _draw_overlay(frame, result, fps)
                cv2.imshow("SLZ AI", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        print("\n🛑 사용자 종료")
    finally:
        cap.release()
        if args.display:
            cv2.destroyAllWindows()