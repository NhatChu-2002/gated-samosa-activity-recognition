# Gated SAMoSA Activity Recognition

This project trains and runs a gated multimodal activity recognition model for
household, bathroom, kitchen, workshop, and miscellaneous activities. The model
combines wearable IMU data with audio log-mel spectrograms, then uses learned
gates to control how much each modality contributes to the final prediction.

This work is based on the SAMoSA project from CMU's SMASH Lab:
https://github.com/cmusmashlab/SAMoSA. SAMoSA stands for "Sensing Activities
with Motion and Subsampled Audio" and provides the original dataset format,
activity recognition task framing, and multimodal motion/audio foundation used
by this project.

The current inference setup is configured for a 6-axis IMU model using
accelerometer and gyroscope channels at 50 Hz plus audio at 16 kHz. It predicts
one of 27 activity classes over 3-second windows.

## What Is Included

- `constants.py` - sampling rates, window sizes, and activity class labels.
- `model_definitions.py` - TensorFlow/Keras model definition for `GatedSAMoSA`.
- `stream_core.py` - shared streaming buffers, preprocessing, UDP listener, and
  inference helpers.
- `udp_server.py` - console UDP inference server.
- `live_compare_app.py` - Matplotlib live visualization for spectrograms, IMU
  signals, audio waveform, and predictions.
- `Gated_model.ipynb` - Colab training and evaluation notebook.
- `final_allPIDs_gated_6_axes.keras` - trained 6-axis model used by runtime code.
- `final_allPIDs_gated.keras` - trained model checkpoint from the notebook.
- `imu_mu.npy`, `imu_sd.npy`, `mel_mu.npy`, `mel_sd.npy` - normalization values
  used during inference.

The local `data/TrainingDataset` folder contains 1,633 pickle files and is about
3.1 GB. It is intentionally excluded from Git by `.gitignore`; use Git LFS,
cloud storage, or a dataset release artifact if it needs to be shared.

## Model Summary

`GatedSAMoSA` has separate backbones for each sensor stream:

- IMU backbone: 1D convolutional network over 3-second IMU windows.
- Audio backbone: 2D convolutional network over 96 x 64 log-mel spectrograms.
- Gate MLP: predicts one gate for IMU and one gate for audio using IMU features
  and audio RMS context.
- Fusion head: combines gated, normalized modality embeddings and outputs logits
  for 27 activity classes.

The training notebook reports validation accuracy around 98.25% on its
validation split, with mean validation gates near 0.19 for IMU and 0.18 for
audio.

## Current Status

The model is trained from SAMoSA-style motion and audio data, but live Pixel
Watch sensor streams can be noisier and may not match the training distribution.
Real-time predictions currently need more calibration, filtering, and/or
fine-tuning on Pixel Watch data before they should be treated as robust.

## Activity Classes

The model predicts these classes:

`Alarm_clock`, `Blender_in_use`, `Brushing_hair`, `Chopping`, `Clapping`,
`Coughing`, `Drill in use`, `Drinking`, `Grating`, `Hair_dryer_in_use`,
`Hammering`, `Knocking`, `Laughing`, `Microwave`, `Other`, `Pouring_pitcher`,
`Sanding`, `Scratching`, `Screwing`, `Shaver_in_use`, `Toilet_flushing`,
`Toothbrushing`, `Twisting_jar`, `Vacuum in use`, `Washing_Utensils`,
`Washing_hands`, and `Wiping_with_rag`.

## Requirements

Python 3.10 or newer is recommended.

Install the runtime dependencies:

```bash
pip install -r requirements.txt
```

The training notebook also uses Google Colab, Google Drive, pandas, scikit-learn,
and soundfile.

## Run Live Inference

Start the console UDP server:

```bash
python udp_server.py
```

Or start the live visualization:

```bash
python live_compare_app.py
```

Both runtime entry points listen on UDP port `5005` by default. Incoming packets
are expected to contain sensor labels such as `audio`, `acce`, `gyro`, and
`mag`. Audio packets carry base64-encoded `int16` PCM samples, while IMU packets
provide accelerometer, gyroscope, and optional magnetometer values in CSV form.

The default runtime path loads `final_allPIDs_gated_6_axes.keras`, so
`USE_9_AXES` is set to `False` in `constants.py`.

## Training

Open `Gated_model.ipynb` in Colab to reproduce training. The notebook:

1. Loads SAMoSA-style pickle files from Google Drive.
2. Parses participant, context, activity, and trial metadata from filenames.
3. Builds 3-second IMU and audio windows.
4. Computes IMU and mel normalization statistics.
5. Trains `GatedSAMoSA` with categorical cross-entropy and an energy penalty on
   modality gates.
6. Saves model checkpoints and evaluates per-class precision, recall, F1, and a
   confusion matrix.

## Repository Notes

- The dataset is excluded from Git because of size.
- Python bytecode caches are excluded.
- The trained `.keras` models are included because the runtime scripts load them
  directly.
