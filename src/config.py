# src/config.py

# GLOBAL SETTINGS
CAMERA_INDEX = 0             # Set the desired webcam index (0 is usually the default camera)
APP_NAME = "Intelligent Web Cam Filter"
VERSION = "1.0.0"

# VIDEO/STREAMING SETTINGS
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
TARGET_FPS = 30
VIRTUAL_CAM_NAME = "OBS Virtual Camera" # The standard name for the OBS virtual camera sink

# CV PIPELINE SETTINGS
# Threshold for attention based on eye gaze or head pose
CV_ATTENTION_THRESHOLD = 0.5 
CV_HEAD_YAW_MAX = 35         # Maximum degrees of yaw before considering distracted
CV_HEAD_PITCH_MAX = 25       # Maximum degrees of pitch before considering distracted
CV_EYE_GAZE_SENSITIVITY = 1.0

# LLM PIPELINE SETTINGS
OLLAMA_MODEL = "llava-phi3"
LLM_SAMPLING_RATE = 1.0      # Seconds between vision-reasoning calls
LLM_TIMEOUT_SECONDS = 3.0
LLM_CONFIDENCE_THRESHOLD = 0.5

# DEBUGGING
SHOW_DEBUG_WINDOW = False    # Set to True to see the CV tracking overlay in a popup window

# FILTER MODES
MODE_FULL = "Full"                   # Full high-res output
MODE_REDUCED = "Reduced"             # Dropped FPS/resolution
MODE_FREEZE = "Freeze"               # Frozen on last attentive frame
MODE_PLACEHOLDER = "Placeholder"     # Blank or "Listening..." screen

# DEFAULT USER PREFERENCES
DEFAULT_MODE_ON_DISTRACTION = MODE_FREEZE  # What happens when not paying attention
SMOOTHING_FRAMES = 15                      # Number of frames to smooth CV scores over

# MODEL PATHS
import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "assets")
LANDMARKER_MODEL_PATH = os.path.join(MODELS_DIR, "face_landmarker.task")
LANDMARKER_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
