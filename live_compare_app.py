import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from constants import WIN_IMU, FS_IMU, WIN_AUDIO, FS_AUDIO, USE_9_AXES
import stream_core as core


def make_figure():
    fig = plt.figure(figsize=(10, 7))

    gs = fig.add_gridspec(4, 1, height_ratios=[2, 1, 1, 1])

    ax_spec  = fig.add_subplot(gs[0, 0])
    ax_accel = fig.add_subplot(gs[1, 0])
    ax_gyro  = fig.add_subplot(gs[2, 0])
    ax_wave  = fig.add_subplot(gs[3, 0])

    ax_spec.set_title("Sound Spectrogram (1 kHz)")
    ax_spec.set_ylabel("Mel bins")
    ax_spec.set_xticklabels([])

    ax_accel.set_ylabel("Acceleration")
    ax_gyro.set_ylabel("Rotation")

    ax_wave.set_ylabel("Sound")
    ax_wave.set_xlabel("Time (s)")

    fig.tight_layout()
    return fig, ax_spec, ax_accel, ax_gyro, ax_wave


def init_plot(ax_spec, ax_accel, ax_gyro, ax_wave):
    img = ax_spec.imshow(np.zeros((96, 64)), aspect="auto", origin="lower")

    lines_accel = [ax_accel.plot([], [])[0] for _ in range(3)]
    lines_gyro  = [ax_gyro.plot([], [])[0] for _ in range(3)]
    line_wave, = ax_wave.plot([], [])

    text_pred = ax_spec.text(
        0.01, 0.98, "", transform=ax_spec.transAxes,
        va="top", ha="left", fontsize=24,
        bbox=dict(boxstyle="round", alpha=0.6, fc="white")
    )
    return img, lines_accel, lines_gyro, line_wave, text_pred


def update(frame, img, lines_accel, lines_gyro, line_wave, text_pred):
    snap = core.snapshot_and_predict()
    imu = snap["imu"]
    audio = snap["audio"]
    mel  = snap["mel"]
    pred_samosa = snap["pred_samosa"]
    pred_mine   = snap["pred_mine"]

    if imu is None or audio is None or mel is None:
        text_pred.set_text("Waiting for data...")
        return img, *lines_accel, *lines_gyro, line_wave, text_pred

    img.set_data(mel)  # (96, 64)
    img.set_clim(
        vmin=np.percentile(mel, 5),
        vmax=np.percentile(mel, 95)
    )

    T = imu.shape[0]
    t_imu = np.arange(T) / FS_IMU

    for i in range(3):
        lines_accel[i].set_data(t_imu, imu[:, i])
    ax_accel = lines_accel[0].axes
    ax_accel.set_xlim(t_imu[0], t_imu[-1])
    all_acc = imu[:, :3].flatten()
    if all_acc.max() != 0 or all_acc.min() != 0:
        ax_accel.set_ylim(all_acc.min() * 1.1, all_acc.max() * 1.1)
    else:
        ax_accel.set_ylim(-1, 1)

    # gyro: channels 3-5
    gyro_start = 3
    for i in range(3):
        ch = gyro_start + i
        lines_gyro[i].set_data(t_imu, imu[:, ch])
    ax_gyro = lines_gyro[0].axes
    ax_gyro.set_xlim(t_imu[0], t_imu[-1])
    all_gyro = imu[:, gyro_start:gyro_start+3].flatten()
    if all_gyro.max() != 0 or all_gyro.min() != 0:
        ax_gyro.set_ylim(all_gyro.min() * 1.1, all_gyro.max() * 1.1)
    else:
        ax_gyro.set_ylim(-1, 1)

    N = audio.shape[0]
    t_audio = np.arange(N) / FS_AUDIO
    line_wave.set_data(t_audio, audio)
    ax_wave = line_wave.axes
    ax_wave.set_xlim(t_audio[0], t_audio[-1])
    if audio.std() > 0:
        ax_wave.set_ylim(audio.min() * 1.1, audio.max() * 1.1)
    else:
        ax_wave.set_ylim(-1, 1)

    label_s, conf_s = pred_samosa
    label_m, conf_m = pred_mine
    text_pred.set_text(
        # f"SAMoSA: {label_s} ({conf_s:.2f})\n"
        f"Prediction : {label_m} ({conf_m:.2f})"
    )

    return img, *lines_accel, *lines_gyro, line_wave, text_pred


if __name__ == "__main__":
    core.start_listener_in_background(host="0.0.0.0", port=5005)
    time.sleep(0.5)  

    fig, ax_spec, ax_accel, ax_gyro, ax_wave = make_figure()
    img, lines_accel, lines_gyro, line_wave, text_pred = init_plot(
        ax_spec, ax_accel, ax_gyro, ax_wave
    )

    ani = FuncAnimation(
        fig,
        update,
        fargs=(img, lines_accel, lines_gyro, line_wave, text_pred),
        interval=50,            
        blit=False,
        cache_frame_data=False  
    )

    plt.show()
