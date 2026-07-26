# Utility Functions
import os
import cv2
import numpy as np
import pickle
import logging
from datetime import datetime
from typing import Optional, Tuple, List
import config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler('attendance_system.log'), logging.StreamHandler()])
logger = logging.getLogger(__name__)

# Face Detection
def load_haar_cascade():
    import sys
    
    # Try multiple paths for the cascade file
    cascade_paths = [
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml',
    ]
    
    # Add PyInstaller bundle path
    if getattr(sys, 'frozen', False):
        bundle_dir = sys._MEIPASS
        cascade_paths.insert(0, os.path.join(bundle_dir, 'haarcascade_frontalface_default.xml'))
        cascade_paths.insert(0, os.path.join(bundle_dir, 'cv2', 'data', 'haarcascade_frontalface_default.xml'))
    
    # Also try local directory / project root
    cascade_paths.append(os.path.join(config.BASE_DIR, 'haarcascade_frontalface_default.xml'))
    
    for path in cascade_paths:
        if os.path.exists(path):
            cascade = cv2.CascadeClassifier(path)
            if not cascade.empty():
                logger.info(f"Loaded cascade from: {path}")
                return cascade
    
    # Last resort - try the default OpenCV path anyway
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if cascade.empty():
        raise RuntimeError("Could not load face detection model")
    return cascade

def detect_face(frame, cascade) -> Optional[Tuple[int, int, int, int]]:
    """Detect largest face in frame. Returns (x,y,w,h) or None."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
    if len(faces) == 0:
        return None
    if len(faces) > 1:
        logger.info(f"Multiple faces ({len(faces)}), selecting largest")
    return tuple(max(faces, key=lambda f: f[2] * f[3]))

def crop_face_with_margin(frame, bbox, margin=config.FACE_MARGIN):
    """Crop face with margin around bounding box."""
    x, y, w, h = bbox
    fh, fw = frame.shape[:2]
    mx, my = int(w * margin), int(h * margin)
    x1, y1 = max(0, x - mx), max(0, y - my)
    x2, y2 = min(fw, x + w + mx), min(fh, y + h + my)
    return frame[y1:y2, x1:x2]

# Face Preprocessing
def preprocess_face(face_img):
    """Convert to grayscale and resize to 100x100."""
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY) if len(face_img.shape) == 3 else face_img
    return cv2.resize(gray, config.FACE_SIZE, interpolation=cv2.INTER_AREA)

def flatten_face(face_img):
    """Flatten to 1D vector (10000,)."""
    return face_img.flatten().astype(np.float64)

# Student Database
def get_student_folders():
    if not os.path.exists(config.DATA_DIR):
        os.makedirs(config.DATA_DIR)
        return []
    return [n for n in os.listdir(config.DATA_DIR) if os.path.isdir(os.path.join(config.DATA_DIR, n))]

def parse_folder_name(folder_name):
    """Parse 'Name_ID' to (name, id)."""
    parts = folder_name.rsplit('_', 1)
    return (parts[0], parts[1]) if len(parts) == 2 else (folder_name, "UNKNOWN")

def create_student_folder(name, student_id):
    folder_path = os.path.join(config.DATA_DIR, f"{name}_{student_id}")
    os.makedirs(folder_path, exist_ok=True)
    logger.info(f"Created folder: {folder_path}")
    return folder_path

def get_student_images(folder_name):
    folder_path = os.path.join(config.DATA_DIR, folder_name)
    if not os.path.exists(folder_path):
        return []
    return [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

# Lecture Calculation
def calculate_lecture_number():
    """Calculate lecture number (1-13) based on weekly intervals."""
    start = datetime.strptime(config.LECTURE_START_DATE, "%Y-%m-%d")
    days = (datetime.now() - start).days
    if days < 0:
        return 1
    return min(max((days // config.LECTURE_INTERVAL_DAYS) + 1, 1), config.MAX_LECTURES)

def get_current_time_str():
    return datetime.now().strftime("%H:%M:%S")

# Model I/O
def save_pca_model(pca, mean_face, embeddings, labels):
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    with open(config.PCA_MODEL_PATH, 'wb') as f:
        pickle.dump(pca, f)
    np.save(config.MEAN_FACE_PATH, mean_face)
    np.save(config.EMBEDDINGS_PATH, embeddings)
    with open(config.LABELS_PATH, 'wb') as f:
        pickle.dump(labels, f)
    logger.info(f"Saved PCA model with {len(labels)} embeddings")

def load_pca_model():
    try:
        paths = [config.PCA_MODEL_PATH, config.MEAN_FACE_PATH, config.EMBEDDINGS_PATH, config.LABELS_PATH]
        if not all(os.path.exists(p) for p in paths):
            return None
        with open(config.PCA_MODEL_PATH, 'rb') as f:
            pca = pickle.load(f)
        mean_face = np.load(config.MEAN_FACE_PATH)
        embeddings = np.load(config.EMBEDDINGS_PATH)
        with open(config.LABELS_PATH, 'rb') as f:
            labels = pickle.load(f)
        logger.info(f"Loaded PCA model with {len(labels)} embeddings")
        return pca, mean_face, embeddings, labels
    except Exception as e:
        logger.error(f"Error loading PCA model: {e}")
        return None

def models_exist():
    return all(os.path.exists(p) for p in [config.PCA_MODEL_PATH, config.MEAN_FACE_PATH, config.EMBEDDINGS_PATH, config.LABELS_PATH])

# Threshold
def compute_dynamic_threshold(embeddings, labels=None):
    if len(embeddings) < 2:
        return config.DEFAULT_THRESHOLD
    
    # If we have labels, compute within-class distances (same person)
    if labels is not None:
        from collections import defaultdict
        label_embeddings = defaultdict(list)
        for emb, label in zip(embeddings, labels):
            label_embeddings[label].append(emb)
        
        within_distances = []
        for label, embs in label_embeddings.items():
            if len(embs) >= 2:
                for i in range(len(embs)):
                    for j in range(i+1, len(embs)):
                        within_distances.append(np.linalg.norm(embs[i] - embs[j]))
        
        if within_distances:
            # Threshold = max within-class distance * factor (should be low for strict matching)
            threshold = np.max(within_distances) * 1.2
            logger.info(f"Dynamic threshold (within-class): {threshold:.2f}")
            return threshold
    
    # Fallback: use consecutive distances
    distances = [np.linalg.norm(embeddings[i] - embeddings[i+1]) for i in range(len(embeddings)-1)]
    if not distances:
        return config.DEFAULT_THRESHOLD
    threshold = np.mean(distances) + config.THRESHOLD_STD_FACTOR * np.std(distances)
    logger.info(f"Dynamic threshold: {threshold:.2f}")
    return threshold

def get_recognition_threshold(embeddings=None, labels=None):
    if config.RECOGNITION_THRESHOLD is not None:
        return config.RECOGNITION_THRESHOLD
    if embeddings is not None and len(embeddings) >= 2:
        return compute_dynamic_threshold(embeddings, labels)
    return config.DEFAULT_THRESHOLD
