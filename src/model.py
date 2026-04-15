import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras.layers import (Input, Conv2D, Concatenate, Resizing,
                                     BatchNormalization, Activation,
                                     GlobalAveragePooling2D, Reshape, Dropout)
from tensorflow.keras.applications import MobileNetV3Large
from tensorflow.keras.models import Model
from config import IMG_SIZE, ASPP_FILTERS, LOW_LEVEL_FILTERS

# ====================================================
# 🔧 손실 함수
# ====================================================
def dice_loss(y_true, y_pred, smooth: float = 1e-6):
    intersection = K.sum(y_true * y_pred, axis=[1, 2, 3])
    union = K.sum(y_true, axis=[1, 2, 3]) + K.sum(y_pred, axis=[1, 2, 3])
    return 1.0 - (2.0 * intersection + smooth) / (union + smooth)


def ssim_loss(y_true, y_pred):
    return 1.0 - tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))


def hybrid_loss(y_true, y_pred):
    mse  = tf.keras.losses.MeanSquaredError()(y_true, y_pred)
    dice = tf.reduce_mean(dice_loss(y_true, y_pred))
    ssim = ssim_loss(y_true, y_pred)
    return 0.5 * mse + 0.3 * dice + 0.2 * ssim


# ====================================================
# 🧠 모델 구조
# ====================================================
def _find_low_level_features(base_model, target_stride: int = 4):
    """
    MobileNetV3Large에서 target_stride(=4)배 다운샘플된 피처맵 레이어를 탐색.
    찾지 못하면 명시적 에러를 발생시켜 조용한 None 전파를 방지.
    """
    target_size = IMG_SIZE // target_stride
    candidates = [
        layer for layer in base_model.layers
        if (len(layer.output_shape) == 4
            and layer.output_shape[1] == target_size
            and layer.output_shape[2] == target_size)
    ]
    if not candidates:
        raise ValueError(
            f"IMG_SIZE={IMG_SIZE}에서 stride={target_stride} 피처맵(크기 {target_size}x{target_size})을 "
            f"MobileNetV3Large에서 찾지 못했습니다. IMG_SIZE가 32의 배수인지 확인하세요."
        )
    # 채널이 가장 많은(정보량 풍부한) 레이어 선택
    return max(candidates, key=lambda l: l.output_shape[-1])


def ASPP(x, filter_count: int = ASPP_FILTERS):
    """Atrous Spatial Pyramid Pooling 모듈"""
    # 1×1 conv
    b0 = Conv2D(filter_count, (1, 1), padding="same", use_bias=False)(x)
    b0 = BatchNormalization()(b0)
    b0 = Activation("relu")(b0)

    # Dilated convolutions
    for rate, b_var in zip([6, 12, 18], ["b1", "b2", "b3"]):
        b = Conv2D(filter_count, (3, 3), dilation_rate=(rate, rate), padding="same", use_bias=False)(x)
        b = BatchNormalization()(b)
        b = Activation("relu")(b)
        if b_var == "b1":
            b1 = b
        elif b_var == "b2":
            b2 = b
        else:
            b3 = b

    # Global context (image-level feature)
    b4 = GlobalAveragePooling2D()(x)
    b4 = tf.expand_dims(tf.expand_dims(b4, 1), 1)   # [N,1,1,C] — 동적 shape에 안전
    b4 = Conv2D(filter_count, (1, 1), padding="same", use_bias=False)(b4)
    b4 = BatchNormalization()(b4)
    b4 = Activation("relu")(b4)
    target_h_w = IMG_SIZE // 32
    b4 = Resizing(target_h_w, target_h_w, interpolation="bilinear")(b4)

    out = Concatenate()([b0, b1, b2, b3, b4])
    out = Conv2D(filter_count, (1, 1), padding="same", use_bias=False)(out)
    out = BatchNormalization()(out)
    out = Activation("relu")(out)
    return out


def create_model(freeze_backbone_epochs: int = 0) -> Model:
    """
    DeepLabV3+ 모델 생성.

    Args:
        freeze_backbone_epochs: 초기 N 에포크 동안 backbone 가중치 동결.
                                0이면 전체 end-to-end 학습.
    """
    assert IMG_SIZE % 32 == 0, f"IMG_SIZE는 32의 배수여야 합니다. 현재: {IMG_SIZE}"

    inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    base_model = MobileNetV3Large(
        input_tensor=inputs,
        weights="imagenet",
        include_top=False,
    )

    # 초기 backbone 동결 옵션
    if freeze_backbone_epochs > 0:
        base_model.trainable = False

    high_level_features = base_model.output
    low_level_layer     = _find_low_level_features(base_model, target_stride=4)
    low_level_features  = low_level_layer.output

    # ── Decoder ──────────────────────────────────────────────
    x = ASPP(high_level_features, filter_count=ASPP_FILTERS)
    x = Resizing(IMG_SIZE // 4, IMG_SIZE // 4, interpolation="bilinear")(x)
    x = Dropout(0.1)(x)

    y = Conv2D(LOW_LEVEL_FILTERS, (1, 1), padding="same", use_bias=False)(low_level_features)
    y = BatchNormalization()(y)
    y = Activation("relu")(y)

    x = Concatenate()([x, y])

    x = Conv2D(ASPP_FILTERS, (3, 3), padding="same", use_bias=False)(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = Dropout(0.1)(x)

    x = Conv2D(ASPP_FILTERS, (3, 3), padding="same", use_bias=False)(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    x = Resizing(IMG_SIZE, IMG_SIZE, interpolation="bilinear")(x)

    final_heatmap = Conv2D(
        1, (1, 1), padding="same", activation="sigmoid", name="final_heatmap"
    )(x)

    return Model(inputs, final_heatmap)