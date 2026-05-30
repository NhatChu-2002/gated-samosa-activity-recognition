import tensorflow as tf
from tensorflow import keras
from keras import layers
from constants import (
    USE_9_AXES,
    FS_IMU,
    FS_AUDIO,
    WIN_SECS,
    WIN_IMU,
    WIN_AUDIO,
    NUM_CLASSES,
)
LAMBDA_ENERGY = 0.02
COST_IMU = 0.2
COST_AUDIO = 1.0

def build_imu_backbone(T=WIN_IMU, C=(9 if USE_9_AXES else 6)):
    xi = keras.Input(shape=(T, C))
    h = layers.Conv1D(128, 10, padding="same", use_bias=False)(xi)
    h = layers.BatchNormalization()(h); h = layers.ReLU()(h); h = layers.MaxPool1D(2)(h)
    h = layers.Conv1D(128, 10, padding="same", use_bias=False)(h)
    h = layers.BatchNormalization()(h); h = layers.ReLU()(h); h = layers.MaxPool1D(2)(h)
    h = layers.Conv1D(256, 10, padding="same", use_bias=False)(h)
    h = layers.BatchNormalization()(h); h = layers.ReLU()(h); h = layers.MaxPool1D(2)(h)
    h = layers.Conv1D(256, 10, padding="same", use_bias=False)(h)
    h = layers.BatchNormalization()(h); h = layers.ReLU()(h); h = layers.Dropout(0.5)(h)
    h = layers.GlobalAveragePooling1D()(h)  # (B,256)
    return keras.Model(xi, h, name="imu_backbone")

def build_audio_backbone():
    xa = keras.Input(shape=(96, 64, 1))
    f = layers.Conv2D(64, 3, strides=2, padding="same", activation="relu")(xa)
    f = layers.MaxPool2D(2)(f)
    f = layers.Conv2D(128, 3, strides=2, padding="same", activation="relu")(f)
    f = layers.MaxPool2D(2)(f)
    f = layers.Conv2D(256, 3, strides=2, padding="same", activation="relu")(f)
    f = layers.MaxPool2D(2)(f)
    f = layers.Conv2D(512, 3, strides=2, padding="same", activation="relu")(f)
    f = layers.GlobalAveragePooling2D()(f)  # (B,512)
    return keras.Model(xa, f, name="audio_backbone")

class GatedSAMoSA(keras.Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.imu_backbone   = build_imu_backbone()
        self.audio_backbone = build_audio_backbone()
        self.gate_mlp = keras.Sequential([
            layers.Dense(128, activation="relu"),
            layers.Dense(64, activation="relu"),
            layers.Dense(2, activation="sigmoid",
                         bias_initializer=tf.keras.initializers.Constant([-1.5, -1.5]))
        ])
        self.fuse = keras.Sequential([
            layers.Dense(1000, activation="relu"),
            layers.Dense(500,  activation="relu"),
            layers.Dense(250,  activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(NUM_CLASSES)     # logits
        ])
        self.avg_gate_m = keras.metrics.Mean(name="gate_m")
        self.avg_gate_a = keras.metrics.Mean(name="gate_a")

    def call(self, inputs, training=False):
        imu, mel = inputs
        fm = self.imu_backbone(imu, training=training)     # (B,256)
        fa = self.audio_backbone(mel, training=training)   # (B,512)

        mel_rms = tf.stop_gradient(
            tf.sqrt(tf.reduce_mean(tf.square(mel), axis=[1,2,3]))
        )
        ctx   = tf.concat([fm, tf.expand_dims(mel_rms, -1)], axis=-1)  # (B,257)
        gates = self.gate_mlp(ctx)                                     # (B,2)
        g_m, g_a = gates[:, :1], gates[:, 1:]

        fm = tf.linalg.l2_normalize(fm, axis=-1)
        fa = tf.linalg.l2_normalize(fa, axis=-1)

        fused  = tf.concat([fm * g_m, fa * g_a], axis=-1)              # (B,768)
        logits = self.fuse(fused)

        if training:
            energy = COST_IMU * tf.reduce_mean(g_m) + COST_AUDIO * tf.reduce_mean(g_a)
            self.add_loss(LAMBDA_ENERGY * energy)
            self.avg_gate_m.update_state(tf.reduce_mean(g_m))
            self.avg_gate_a.update_state(tf.reduce_mean(g_a))
        return logits

    @property
    def metrics(self):
        return super().metrics + [self.avg_gate_m, self.avg_gate_a]