import os

# ====================================================
# 🎮 하이퍼파라미터 및 설정
# ====================================================
BATCH_SIZE = 8
EPOCHS = 100
IMG_SIZE = 224
LEARNING_RATE = 1e-4
RANDOM_SEED = 42

MODEL_NAME = f"SLZ_AI_{IMG_SIZE}x{IMG_SIZE}_DeepLabV3.keras"

# ====================================================
# 📁 경로 설정 (환경변수로 오버라이드 가능)
# ====================================================
BASE_DIR  = os.environ.get("BASE_DIR",  "/app")
DATA_DIR  = os.environ.get("DATA_DIR",  "/app/data")
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(BASE_DIR, "models"))

PROCESSED_BASE_DIR = os.path.join(DATA_DIR, "processed_score")
MODEL_PATH         = os.path.join(MODEL_DIR, MODEL_NAME)

os.makedirs(MODEL_DIR, exist_ok=True)

# ====================================================
# 📦 데이터 로더 설정
# ====================================================
MAX_TRAIN_PER_EPOCH = 10_000
MAX_VAL_PER_EPOCH   = 2_000
VAL_SPLIT           = 0.2

# ====================================================
# 🔬 ASPP / 모델 설정
# ====================================================
ASPP_FILTERS       = 256
LOW_LEVEL_FILTERS  = 48
HEATMAP_SIGMA      = 15
SCORE_THRESHOLD    = 0.7

# ====================================================
# 🚁 추론 물리 파라미터 기본값
# ====================================================
DEFAULT_ALTITUDE_M  = 10.0
DEFAULT_FOV_DEG     = 90.0
DEFAULT_MIN_RADIUS_M = 1.5