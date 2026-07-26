# Main Recognition System
import cv2
import numpy as np
import os
from openpyxl import Workbook, load_workbook
from openpyxl.utils import get_column_letter
import config
try:
    from src import utils, train, capture
except ImportError:
    import utils, train, capture

# Excel Functions
def create_attendance_file():
    """Create attendance.xlsx if not exists."""
    os.makedirs(config.ATTENDANCE_DIR, exist_ok=True)
    
    if os.path.exists(config.ATTENDANCE_FILE):
        return
    
    wb = Workbook()
    ws = wb.active
    ws.title = "Attendance"
    
    # Headers: ID, Name, Section, Lec1-Lec13, Entry Time
    headers = ["ID", "Name", "Section"] + [f"Lec{i}" for i in range(1, config.MAX_LECTURES + 1)] + ["Entry Time"]
    for col, header in enumerate(headers, 1):
        ws.cell(row=1, column=col, value=header)
    
    wb.save(config.ATTENDANCE_FILE)
    utils.logger.info(f"Created: {config.ATTENDANCE_FILE}")

def find_student_row(ws, student_id):
    """Find row for student ID, return None if not found."""
    for row in range(2, ws.max_row + 1):
        if str(ws.cell(row=row, column=1).value) == str(student_id):
            return row
    return None

def add_student_to_excel(student_id, name, section):
    """Add new student to attendance file."""
    create_attendance_file()
    
    wb = load_workbook(config.ATTENDANCE_FILE)
    ws = wb.active
    
    # Check if already exists
    if find_student_row(ws, student_id):
        utils.logger.info(f"Student {student_id} already in Excel")
        wb.close()
        return
    
    # Add new row
    new_row = ws.max_row + 1
    ws.cell(row=new_row, column=1, value=student_id)
    ws.cell(row=new_row, column=2, value=name)
    ws.cell(row=new_row, column=3, value=section)
    
    wb.save(config.ATTENDANCE_FILE)
    wb.close()
    utils.logger.info(f"Added student {name} (ID: {student_id}) to Excel")

def mark_attendance(student_id, name, section):
    """Mark student as present in correct lecture column."""
    create_attendance_file()
    
    lecture_num = utils.calculate_lecture_number()
    lecture_col = 3 + lecture_num  # Columns: ID(1), Name(2), Section(3), Lec1(4)...
    time_col = 3 + config.MAX_LECTURES + 1  # Entry Time column
    
    wb = load_workbook(config.ATTENDANCE_FILE)
    ws = wb.active
    
    row = find_student_row(ws, student_id)
    if row is None:
        # Add student first
        row = ws.max_row + 1
        ws.cell(row=row, column=1, value=student_id)
        ws.cell(row=row, column=2, value=name)
        ws.cell(row=row, column=3, value=section)
    
    # Mark present
    ws.cell(row=row, column=lecture_col, value="Present")
    ws.cell(row=row, column=time_col, value=utils.get_current_time_str())
    
    wb.save(config.ATTENDANCE_FILE)
    wb.close()
    utils.logger.info(f"Marked {name} present for Lecture {lecture_num}")
    print(f"\n✓ Attendance marked: {name} - Lecture {lecture_num}")

# Recognition Functions
def recognize_face(embedding, stored_embeddings, labels, threshold):
    """Match face using Euclidean distance. Returns (folder_name, distance) or (None, min_dist)."""
    if len(stored_embeddings) == 0:
        return None, float('inf')
    
    # Compute distances to all stored embeddings
    distances = np.linalg.norm(stored_embeddings - embedding, axis=1)
    min_idx = np.argmin(distances)
    min_dist = distances[min_idx]
    
    if min_dist < threshold:
        return labels[min_idx], min_dist
    return None, min_dist

def get_embedding(face, pca, mean_face):
    """Get PCA embedding for a face image."""
    flat = utils.flatten_face(face)
    centered = flat - mean_face
    return pca.transform([centered])[0]

# Main Loop
def main():
    print("=" * 50)
    print("   FACE RECOGNITION ATTENDANCE SYSTEM")
    print("=" * 50)
    print("\nControls:")
    print("  ENTER/SPACE - Capture and recognize face")
    print("  Q - Quit")
    print("-" * 50)
    
    # Initialize
    create_attendance_file()
    cap = capture.open_camera()
    if cap is None:
        return
    
    cascade = utils.load_haar_cascade()
    
    # Load or train model
    model_data = utils.load_pca_model()
    if model_data is None:
        print("\nNo trained model found.")
        if utils.get_student_folders():
            print("Training PCA model...")
            train.train_and_save()
            model_data = utils.load_pca_model()
        else:
            print("No students registered. First face will trigger registration.")
    
    if model_data:
        pca, mean_face, embeddings, labels = model_data
        threshold = utils.get_recognition_threshold(embeddings, labels)
        print(f"\nModel loaded: {len(labels)} embeddings, threshold: {threshold:.1f}")
    else:
        pca, mean_face, embeddings, labels = None, None, np.array([]), []
        threshold = config.DEFAULT_THRESHOLD
    
    print(f"Current lecture: {utils.calculate_lecture_number()}")
    print("\nReady! Position face in frame and press ENTER/SPACE.\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        display = frame.copy()
        
        # Detect face and draw box
        bbox = utils.detect_face(frame, cascade)
        if bbox:
            x, y, w, h = bbox
            cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(display, "Face detected", (x, y-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.putText(display, "Press ENTER/SPACE to recognize | Q to quit", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow("Attendance System", display)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        
        elif key in [13, 32]:  # ENTER or SPACE
            if bbox is None:
                print("No face detected! Please try again.")
                continue
            
            # Capture and preprocess face
            face, _ = capture.capture_face(frame, cascade)
            if face is None:
                print("Failed to capture face!")
                continue
            
            # Check if model exists
            if pca is None:
                print("\nNo trained model - registering new student...")
                student = capture.register_new_student(cap, cascade)
                if student:
                    add_student_to_excel(student["id"], student["name"], student["section"])
                    print("Training PCA model...")
                    train.train_and_save()
                    model_data = utils.load_pca_model()
                    if model_data:
                        pca, mean_face, embeddings, labels = model_data
                        threshold = utils.get_recognition_threshold(embeddings, labels)
                continue
            
            # Get embedding and recognize
            embedding = get_embedding(face, pca, mean_face)
            folder_name, distance = recognize_face(embedding, embeddings, labels, threshold)
            
            if folder_name:
                # Recognized!
                name, student_id = utils.parse_folder_name(folder_name)
                print(f"\n★ Recognized: {name} (ID: {student_id}) | Distance: {distance:.1f}")
                
                # Get section from Excel or default
                section = ""
                mark_attendance(student_id, name, section)
            else:
                # Unknown - register new student
                print(f"\n✗ Unknown face (min distance: {distance:.1f})")
                print("Starting registration...")
                
                student = capture.register_new_student(cap, cascade)
                if student:
                    add_student_to_excel(student["id"], student["name"], student["section"])
                    print("Retraining PCA model...")
                    train.train_and_save()
                    model_data = utils.load_pca_model()
                    if model_data:
                        pca, mean_face, embeddings, labels = model_data
                        threshold = utils.get_recognition_threshold(embeddings, labels)
                        print(f"Model updated: {len(labels)} embeddings, threshold: {threshold:.1f}")
    
    cap.release()
    cv2.destroyAllWindows()
    print("\nSystem closed.")

if __name__ == "__main__":
    main()
