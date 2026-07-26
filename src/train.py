# PCA Training Module
import os
import cv2
import numpy as np
from sklearn.decomposition import PCA
import config
try:
    from src import utils
except ImportError:
    import utils

def load_all_faces():
    """Load all face images from data folder. Returns (faces, labels)."""
    faces = []
    labels = []
    
    folders = utils.get_student_folders()
    if not folders:
        utils.logger.warning("No student folders found")
        return np.array([]), []
    
    for folder in folders:
        images = utils.get_student_images(folder)
        for img_path in images:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                utils.logger.warning(f"Could not read: {img_path}")
                continue
            img = cv2.resize(img, config.FACE_SIZE)
            faces.append(utils.flatten_face(img))
            labels.append(folder)  # Each image maps to its folder (Name_ID)
    
    utils.logger.info(f"Loaded {len(faces)} images from {len(folders)} students")
    return np.array(faces), labels

def train_pca(faces, n_components=config.N_COMPONENTS):
    """Train PCA on face data. Returns (pca, mean_face)."""
    if len(faces) == 0:
        raise ValueError("No faces provided for training")
    
    # Compute mean face
    mean_face = np.mean(faces, axis=0)
    
    # Center the data
    centered = faces - mean_face
    
    # Limit components to available samples
    n_comp = min(n_components, len(faces) - 1, faces.shape[1])
    if n_comp < 1:
        n_comp = 1
    
    # Train PCA
    pca = PCA(n_components=n_comp)
    pca.fit(centered)
    
    utils.logger.info(f"Trained PCA with {n_comp} components, explained variance: {sum(pca.explained_variance_ratio_)*100:.1f}%")
    return pca, mean_face

def compute_embeddings(pca, mean_face, faces):
    """Project faces onto PCA subspace."""
    centered = faces - mean_face
    return pca.transform(centered)

def train_and_save():
    """Full training pipeline."""
    utils.logger.info("Starting PCA training...")
    
    # Load all faces
    faces, labels = load_all_faces()
    if len(faces) == 0:
        utils.logger.error("No faces to train on")
        return False
    
    # Train PCA
    pca, mean_face = train_pca(faces)
    
    # Compute embeddings for all images
    embeddings = compute_embeddings(pca, mean_face, faces)
    
    # Save everything
    utils.save_pca_model(pca, mean_face, embeddings, labels)
    
    utils.logger.info("Training complete!")
    return True

if __name__ == "__main__":
    train_and_save()
