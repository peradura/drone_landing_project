import numpy as np
import cv2
import tflite_runtime.interpreter as tflite
from utils import extract_landing_zone  # 이전에 만든 좌표 추출 함수 활용

class DroneInferenceEngine:
    def __init__(self, model_path):
        # 1. 모델 로드 및 메모리 할당
        self.interpreter = tflite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()

        # 입출력 텐서 정보 파악
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.input_shape = self.input_details[0]['shape'] # [1, 224, 224, 3]

    def predict(self, frame):
        # 2. 전처리: 카메라 프레임을 모델 입력 크기에 맞게 조절
        input_data = cv2.resize(frame, (self.input_shape[2], self.input_shape[1]))
        input_data = cv2.cvtColor(input_data, cv2.COLOR_BGR2RGB)
        input_data = np.expand_dims(input_data, axis=0).astype(np.float32) / 255.0

        # 3. 추론 실행
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()

        # 4. 결과값(Heatmap) 추출
        heatmap = self.interpreter.get_tensor(self.output_details[0]['index'])[0]
        return heatmap

# ==========================================
# 실제 드론 카메라 연결 및 실행 루프 예시
# ==========================================
if __name__ == "__main__":
    engine = DroneInferenceEngine("models/SLZ_AI_224x224_DeepLabV3_fp16.tflite")
    cap = cv2.VideoCapture(0) # 드론 카메라 연결

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # AI 추론
        heatmap = engine.predict(frame)

        # 물리적 제약을 고려한 좌표 계산 (고도 10m 가정)
        result = extract_landing_zone(heatmap, altitude_m=10.0)

        if result["status"] == "OK":
            x, y = result["point"]
            print(f"✅ 안전 착륙 좌표 발견! X: {x}, Y: {y} (신뢰도: {result['score']:.2f})")
            # 여기서 드론 FC(Flight Controller)에 MAVLink 등으로 좌표 전송
        else:
            print("⚠️ 안전한 곳이 없습니다. 계속 탐색 중...")