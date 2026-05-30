
USE_9_AXES = False      # True = 9-axis IMU, False = 6-axis
FS_IMU = 50            # IMU frequency (Hz)
WIN_SECS = 3.0         # Window length in seconds
INST_RATE_HZ = 5       # Inference rate (Hz)
FS_AUDIO = 16000   

WIN_IMU = int(round(FS_IMU * WIN_SECS))               
WIN_AUDIO = int(round(FS_AUDIO * WIN_SECS))
HOP_IMU = max(1, int(round(FS_IMU / INST_RATE_HZ)))   

NUM_CLASSES = 27
    
MEL_SHAPE = (96, 64, 1)
CLASSES = ['Alarm_clock', 'Blender_in_use', 'Brushing_hair', 'Chopping', 'Clapping', 'Coughing', 'Drill in use', 'Drinking', 'Grating', 'Hair_dryer_in_use', 'Hammering', 'Knocking', 'Laughing', 'Microwave', 'Other', 'Pouring_pitcher', 'Sanding', 'Scratching', 'Screwing', 'Shaver_in_use', 'Toilet_flushing', 'Toothbrushing', 'Twisting_jar', 'Vacuum in use', 'Washing_Utensils', 'Washing_hands', 'Wiping_with_rag']
CLS2IX = {c: i for i, c in enumerate(CLASSES)}
IX2CLS = {i: c for c, i in CLS2IX.items()}
NUM_CLASSES = len(CLASSES)
