# Face Capture Module
import cv2
import os
import config
try:
    from src import utils
except ImportError:
    import utils

def open_camera(camera_id=0):
    """Open webcam."""
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        utils.logger.error("Cannot open camera")
        return None
    return cap

def capture_face(frame, cascade):
    """Detect and preprocess face from frame."""
    bbox = utils.detect_face(frame, cascade)
    if bbox is None:
        return None, None
    
    # Crop with margin
    face = utils.crop_face_with_margin(frame, bbox)
    
    # Preprocess
    processed = utils.preprocess_face(face)
    
    return processed, bbox

def save_face_image(face, folder_path, index):
    """Save face image to folder."""
    filename = f"img{index}.jpg"
    path = os.path.join(folder_path, filename)
    cv2.imwrite(path, face)
    utils.logger.info(f"Saved: {path}")
    return path

def register_new_student(cap, cascade):
    """Interactive registration: capture 3 images for new student."""
    print("\n=== NEW STUDENT REGISTRATION ===")
    student_id = input("Enter Student ID: ").strip()
    name = input("Enter Student Name: ").strip()
    section = input("Enter Section: ").strip()
    
    if not student_id or not name:
        print("ID and Name are required!")
        return None
    
    # Create folder
    folder_path = utils.create_student_folder(name, student_id)
    
    print(f"\nCapturing 3 images for {name}...")
    print("Press ENTER or SPACE to capture each image. Press 'q' to cancel.")
    
    images_captured = 0
    while images_captured < 3:
        ret, frame = cap.read()
        if not ret:
            continue
        
        # Draw instructions
        display = frame.copy()
        cv2.putText(display, f"Image {images_captured + 1}/3 - Press ENTER/SPACE", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Detect and draw face box
        bbox = utils.detect_face(frame, cascade)
        if bbox:
            x, y, w, h = bbox
            cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        cv2.imshow("Registration", display)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Registration cancelled")
            return None
        elif key in [13, 32]:  # ENTER or SPACE
            if bbox is None:
                print("No face detected! Try again.")
                continue
            
            face, _ = capture_face(frame, cascade)
            if face is not None:
                images_captured += 1
                save_face_image(face, folder_path, images_captured)
                print(f"Captured image {images_captured}/3")
    
    cv2.destroyWindow("Registration")
    print(f"\nRegistration complete for {name} (ID: {student_id})")
    
    return {"id": student_id, "name": name, "section": section, "folder": f"{name}_{student_id}"}

def main():
    """Standalone capture mode."""
    print("=== Face Capture Module ===")
    print("Press ENTER/SPACE to capture, 'r' to register, 'q' to quit")
    
    cap = open_camera()
    if cap is None:
        return
    
    cascade = utils.load_haar_cascade()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        display = frame.copy()
        bbox = utils.detect_face(frame, cascade)
        if bbox:
            x, y, w, h = bbox
            cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        cv2.imshow("Capture", display)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            register_new_student(cap, cascade)
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
