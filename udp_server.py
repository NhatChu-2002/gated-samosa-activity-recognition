import socket
import base64
from collections import deque

import numpy as np
import tensorflow as tf
from tensorflow import keras
import librosa

from constants import (
    USE_9_AXES,
    FS_IMU,
    FS_AUDIO,
    WIN_SECS,
    WIN_IMU,
    WIN_AUDIO,
    NUM_CLASSES,
    CLASSES, CLS2IX, IX2CLS,
)
from model_definitions import GatedSAMoSA

# ----------------- model & stats -----------------

model = keras.models.load_model(
    "final_allPIDs_gated_6_axes.keras",      
    custom_objects={"GatedSAMoSA": GatedSAMoSA},
)

# number of IMU channels
C_IMU = 9 if USE_9_AXES else 6

IMU_MU = np.load("imu_mu.npy").astype(np.float32)  
IMU_SD = np.load("imu_sd.npy").astype(np.float32)

MEL_MU = float(np.load("mel_mu.npy"))
MEL_SD = float(np.load("mel_sd.npy"))

# ---- streaming buffers ----
imu_buf = deque(maxlen=WIN_IMU)      
audio_buf = deque(maxlen=WIN_AUDIO) 


def logmel_96x64(wav, sr):
    n_fft = max(256, int(round(0.600 * sr)))
    hop   = max(32,  int(round(0.030 * sr)))
    S = librosa.feature.melspectrogram(
        y=wav, sr=sr, n_fft=n_fft, hop_length=hop,
        n_mels=64, power=2.0, center=True
    )
    S = np.log(S + 1e-6).astype(np.float32)
    T = S.shape[1]
    if T < 96:
        S = np.pad(S, ((0, 0), (0, 96 - T)), mode="edge")
    if T > 96:
        S = S[:, :96]
    return S.T


def preprocess_and_predict():
    # need full window of IMU and audio
    if len(imu_buf) < WIN_IMU or len(audio_buf) < WIN_AUDIO:
        return None

    imu = np.stack(list(imu_buf), axis=0).astype(np.float32)          # (T, C_IMU)
    audio = np.array(audio_buf, dtype=np.int16).astype(np.float32)    # (N,)
    audio = audio / 32768.0                                           # [-1, 1]

    # debug
    print("IMU shape:", imu.shape)     # should be (WIN_IMU, C_IMU)
    print("IMU[0:5]:", imu[:5])
    print("AUDIO mean/std:", audio.mean(), audio.std())

    imu = (imu - IMU_MU) / (IMU_SD + 1e-8)

    mel = logmel_96x64(audio, FS_AUDIO).astype(np.float32)            # (96, 64)
    mel = (mel - MEL_MU) / (MEL_SD + 1e-8)
    mel = mel[..., np.newaxis]                                        # (96, 64, 1)

    imu = imu[np.newaxis, ...]                                        # (1, T, C_IMU)
    mel = mel[np.newaxis, ...]                                        # (1, 96, 64, 1)

    logits = model((imu, mel), training=False)
    probs = tf.nn.softmax(logits, axis=-1).numpy()[0]

    cls_idx = int(np.argmax(probs))
    return IX2CLS[cls_idx], float(probs[cls_idx])


def run_udp_server(host="0.0.0.0", port=5005):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((host, port))
    print(f"Listening on {host}:{port} ...")

    last_gyro = np.zeros(3, dtype=np.float32)
    last_mag  = np.zeros(3, dtype=np.float32)   

    last_label = None  

    while True:
        data, addr = sock.recvfrom(65535)
        msg = data.decode("utf-8").strip()

        if ",audio," in msg:
            try:
                _, _, b64 = msg.split(",", 2)
                raw = base64.b64decode(b64)
                audio_samples = np.frombuffer(raw, dtype=np.int16)
                audio_buf.extend(audio_samples.tolist())
            except Exception as e:
                print("Audio parse error:", e)
                continue

        elif ",acce," in msg:
            try:
                parts = msg.split(",")
                ax, ay, az = map(float, parts[4:7])

                acc = np.array([ax, ay, az], dtype=np.float32)

                if USE_9_AXES:
                    # acc (3) + gyro (3) + mag (3)
                    sample = np.concatenate([acc, last_gyro, last_mag], axis=0)
                else:
                    # 6-axis model: acc (3) + gyro (3)
                    sample = np.concatenate([acc, last_gyro], axis=0)

                imu_buf.append(sample)
            except Exception as e:
                print("ACC parse error:", e)
                continue

        elif ",gyro," in msg:
            try:
                parts = msg.split(",")
                gx, gy, gz = map(float, parts[4:7])
                last_gyro = np.array([gx, gy, gz], dtype=np.float32)
            except Exception as e:
                print("GYRO parse error:", e)
                continue

        elif ",mag," in msg:
            try:
                parts = msg.split(",")
                mx, my, mz = map(float, parts[4:7])
                last_mag = np.array([mx, my, mz], dtype=np.float32)
            except Exception as e:
                print("MAG parse error:", e)
                continue
        if len(imu_buf) >= WIN_IMU and len(audio_buf) >= WIN_AUDIO:
            res = preprocess_and_predict()

            if res is not None:
                label, conf = res
                if label != last_label or conf > 0.95:
                    print(f"Prediction: {label} ({conf:.2f})")
                    last_label = label

            imu_buf.clear()
            audio_buf.clear()
            last_gyro[:] = 0.0
            last_mag[:]  = 0.0


if __name__ == "__main__":
    run_udp_server()
