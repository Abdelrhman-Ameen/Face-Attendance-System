# Configuration
import os
import sys

# When running as frozen exe, use the exe's directory, not the temp extraction folder
if getattr(sys, 'frozen', False):
    # Running as compiled exe
    BASE_DIR = os.path.dirname(sys.executable)
else:
    # Running as script
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
ATTENDANCE_DIR = os.path.join(BASE_DIR, "attendance")

PCA_MODEL_PATH = os.path.join(MODELS_DIR, "pca_model.pkl")
MEAN_FACE_PATH = os.path.join(MODELS_DIR, "mean_face.npy")
EMBEDDINGS_PATH = os.path.join(MODELS_DIR, "embeddings.npy")
LABELS_PATH = os.path.join(MODELS_DIR, "labels.pkl")
ATTENDANCE_FILE = os.path.join(ATTENDANCE_DIR, "attendance.xlsx")

FACE_SIZE = (100, 100)
FACE_MARGIN = 0.15
N_COMPONENTS = 50

RECOGNITION_THRESHOLD = None  # Dynamic if None
THRESHOLD_STD_FACTOR = 1.0
DEFAULT_THRESHOLD = 1500

LECTURE_START_DATE = "2025-09-06"
MAX_LECTURES = 13
LECTURE_INTERVAL_DAYS = 7
