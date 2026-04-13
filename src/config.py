import os

# ====================================================
# 🎮 하이퍼파라미터 및 설정
# ====================================================
BATCH_SIZE = 8
EPOCHS = 100
IMG_SIZE = 224
MODEL_NAME = f"SLZ_AI_{IMG_SIZE}x{IMG_SIZE}_DeepLabV3.keras"

# 도커 환경 경로 설정
BASE_DIR = "/app"
DATA_DIR = "/app/data" 
PROCESSED_BASE_DIR = os.path.join(DATA_DIR, 'processed_score')

# 모델 저장 경로
MODEL_DIR = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_NAME)

os.makedirs(MODEL_DIR, exist_ok=True)