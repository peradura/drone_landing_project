import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras.layers import (Input, Conv2D, Concatenate, Resizing,
                                     BatchNormalization, Activation,
                                     GlobalAveragePooling2D, Reshape)
from tensorflow.keras.applications import MobileNetV3Large
from tensorflow.keras.models import Model
from config import IMG_SIZE

# ====================================================
# 🔧 손실 함수
# ====================================================
def dice_loss(y_true, y_pred, smooth=1e-6):
    intersection = K.sum(y_true * y_pred, axis=[1, 2, 3])
    union = K.sum(y_true, axis=[1, 2, 3]) + K.sum(y_pred, axis=[1, 2, 3])
    return 1.0 - (2.0 * intersection + smooth) / (union + smooth)

def ssim_loss(y_true, y_pred):
    return 1.0 - tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))

def hybrid_loss(y_true, y_pred):
    mse   = tf.keras.losses.MeanSquaredError()(y_true, y_pred)
    dice  = tf.reduce_mean(dice_loss(y_true, y_pred))
    ssim  = ssim_loss(y_true, y_pred)
    return 0.5 * mse + 0.3 * dice + 0.2 * ssim

# ====================================================
# 🧠 모델 구조 (단일 채널 출력으로 최적화됨)
# ====================================================
def ASPP(x, filter_count=256):
    target_h_w = IMG_SIZE // 32
    b0 = Conv2D(filter_count, (1, 1), padding='same', use_bias=False)(x)
    b0 = BatchNormalization()(b0); b0 = Activation('relu')(b0)

    b1 = Conv2D(filter_count, (3, 3), dilation_rate=(6, 6), padding='same', use_bias=False)(x)
    b1 = BatchNormalization()(b1); b1 = Activation('relu')(b1)

    b2 = Conv2D(filter_count, (3, 3), dilation_rate=(12, 12), padding='same', use_bias=False)(x)
    b2 = BatchNormalization()(b2); b2 = Activation('relu')(b2)

    b3 = Conv2D(filter_count, (3, 3), dilation_rate=(18, 18), padding='same', use_bias=False)(x)
    b3 = BatchNormalization()(b3); b3 = Activation('relu')(b3)

    b4 = GlobalAveragePooling2D()(x)
    b4 = Reshape((1, 1, x.shape[-1]))(b4)
    b4 = Conv2D(filter_count, (1, 1), padding='same', use_bias=False)(b4)
    b4 = BatchNormalization()(b4); b4 = Activation('relu')(b4)
    b4 = Resizing(target_h_w, target_h_w, interpolation='bilinear')(b4)

    out = Concatenate()([b0, b1, b2, b3, b4])
    out = Conv2D(filter_count, (1, 1), padding='same', use_bias=False)(out)
    out = BatchNormalization()(out); out = Activation('relu')(out)
    return out

def create_model():
    inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    base_model = MobileNetV3Large(input_tensor=inputs, weights='imagenet', include_top=False)
    high_level_features = base_model.output
    low_level_features = None

    for layer in base_model.layers:
        if len(layer.output_shape) == 4 and layer.output_shape[1] == IMG_SIZE // 4:
            low_level_features = layer.output
            break

    x = ASPP(high_level_features, filter_count=256)
    x = Resizing(IMG_SIZE // 4, IMG_SIZE // 4, interpolation='bilinear')(x)

    y = Conv2D(48, (1, 1), padding='same', use_bias=False)(low_level_features)
    y = BatchNormalization()(y); y = Activation('relu')(y)

    x = Concatenate()([x, y])
    x = Conv2D(256, (3, 3), padding='same', use_bias=False)(x)
    x = BatchNormalization()(x); x = Activation('relu')(x)
    x = Conv2D(256, (3, 3), padding='same', use_bias=False)(x)
    x = BatchNormalization()(x); x = Activation('relu')(x)
    x = Resizing(IMG_SIZE, IMG_SIZE, interpolation='bilinear')(x)

    # 1채널 최종 Heatmap 직접 출력 (구조 단순화 및 속도 향상)
    final_heatmap = Conv2D(1, (1, 1), padding='same', activation='sigmoid', name='final_heatmap')(x)

    return Model(inputs, final_heatmap)