import socket
import base64
from collections import deque
import threading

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


SAMOSA_MODEL_PATH = "final_allPIDs_gated_6_axes.keras"
MY_MODEL_PATH     = "final_allPIDs_gated_6_axes.keras"   

samosa_model = keras.models.load_model(
    SAMOSA_MODEL_PATH,
    custom_objects={"GatedSAMoSA": GatedSAMoSA},
)

my_model = keras.models.load_model(
    MY_MODEL_PATH,
    custom_objects={"GatedSAMoSA": GatedSAMoSA},   
)

C_IMU = 9 if USE_9_AXES else 6

IMU_MU = np.load("imu_mu.npy").astype(np.float32)
IMU_SD = np.load("imu_sd.npy").astype(np.float32)

MEL_MU = float(np.load("mel_mu.npy"))
MEL_SD = float(np.load("mel_sd.npy"))

imu_buf = deque(maxlen=WIN_IMU)
audio_buf = deque(maxlen=WIN_AUDIO)

last_pred_samosa = ("", 0.0)
last_pred_mine   = ("", 0.0)

_running = False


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


def _predict_with_model(model, imu, mel):
    logits = model((imu, mel), training=False)
    probs = tf.nn.softmax(logits, axis=-1).numpy()[0]
    cls_idx = int(np.argmax(probs))
    return IX2CLS[cls_idx], float(probs[cls_idx]), probs


def snapshot_and_predict():
    """
    Take a snapshot of current buffers and run both models.

    Returns:
        dict with:
            'imu': (WIN_IMU, C_IMU) or None
            'audio': (WIN_AUDIO,) or None
            'mel': (96, 64) or None
            'pred_samosa': (label, conf)
            'pred_mine': (label, conf)
    """
    global last_pred_samosa, last_pred_mine

    if len(imu_buf) < WIN_IMU or len(audio_buf) < WIN_AUDIO:
        return {
            "imu": None,
            "audio": None,
            "mel": None,
            "pred_samosa": last_pred_samosa,
            "pred_mine": last_pred_mine,
        }

    imu_arr = np.stack(list(imu_buf)[-WIN_IMU:], axis=0).astype(np.float32)
    audio_arr = np.array(list(audio_buf)[-WIN_AUDIO:], dtype=np.int16).astype(np.float32)
    audio_arr = audio_arr / 32768.0

    imu_norm = (imu_arr - IMU_MU) / (IMU_SD + 1e-8)
    mel = logmel_96x64(audio_arr, FS_AUDIO).astype(np.float32)
    mel_norm = (mel - MEL_MU) / (MEL_SD + 1e-8)

    imu_in = imu_norm[np.newaxis, ...]            # (1, T, C_IMU)
    mel_in = mel_norm[np.newaxis, ..., np.newaxis]  # (1, 96, 64, 1)

    label_s, conf_s, _ = _predict_with_model(samosa_model, imu_in, mel_in)
    label_m, conf_m, _ = _predict_with_model(my_model,    imu_in, mel_in)

    last_pred_samosa = (label_s, conf_s)
    last_pred_mine   = (label_m, conf_m)

    return {
        "imu": imu_arr,
        "audio": audio_arr,
        "mel": mel_norm,
        "pred_samosa": last_pred_samosa,
        "pred_mine": last_pred_mine,
    }


def run_udp_listener(host="0.0.0.0", port=5005):
    """
    UDP listener; 
    It just keeps filling imu_buf and audio_buf.
    """
    global _running
    _running = True

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((host, port))
    print(f"[UDP] Listening on {host}:{port} ...")

    last_gyro = np.zeros(3, dtype=np.float32)
    last_mag  = np.zeros(3, dtype=np.float32)

    while _running:
        data, addr = sock.recvfrom(65535)
        msg = data.decode("utf-8").strip()

        try:
            if ",audio," in msg:
                _, _, b64 = msg.split(",", 2)
                raw = base64.b64decode(b64)
                audio_samples = np.frombuffer(raw, dtype=np.int16)
                audio_buf.extend(audio_samples.tolist())

            elif ",acce," in msg:
                parts = msg.split(",")
                ax, ay, az = map(float, parts[4:7])
                acc = np.array([ax, ay, az], dtype=np.float32)

                if USE_9_AXES:
                    sample = np.concatenate([acc, last_gyro, last_mag], axis=0)
                else:
                    sample = np.concatenate([acc, last_gyro], axis=0)

                imu_buf.append(sample)

            elif ",gyro," in msg:
                parts = msg.split(",")
                gx, gy, gz = map(float, parts[4:7])
                last_gyro = np.array([gx, gy, gz], dtype=np.float32)

            elif ",mag," in msg:
                parts = msg.split(",")
                mx, my, mz = map(float, parts[4:7])
                last_mag = np.array([mx, my, mz], dtype=np.float32)

        except Exception as e:
            print("Parse error:", e)
            continue


def start_listener_in_background(host="0.0.0.0", port=5005):
    t = threading.Thread(target=run_udp_listener, args=(host, port), daemon=True)
    t.start()
    return t
