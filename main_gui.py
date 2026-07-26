# GUI Entry Point - Debug Version
import tkinter as tk
from tkinter import messagebox
import cv2
from PIL import Image, ImageTk
import numpy as np
import os
import sys
import threading

print("Starting Face Attendance GUI...")

# Fix for PyInstaller
if getattr(sys, 'frozen', False):
    os.chdir(os.path.dirname(sys.executable))
    print(f"Running from exe, cwd: {os.getcwd()}")

import config
from src import utils, train, capture


print("Imports complete")

class FaceAttendanceApp:
    def __init__(self, root):
        print("Initializing app...")
        self.root = root
        self.root.title("Face Recognition Attendance System")
        self.root.geometry("700x720")
        self.root.configure(bg="#1a1a2e")
        
        # State
        self.cap = None
        self.cascade = None
        self.pca = None
        self.mean_face = None
        self.embeddings = None
        self.labels = []
        self.threshold = config.DEFAULT_THRESHOLD
        self.running = False
        self.mode = None
        self.register_data = {}
        self.register_images = []
        self.current_frame = None
        self.photo = None
        
        self.setup_ui()
        self.load_pca_data()
        print("App initialized!")
    
    def setup_ui(self):
        main_frame = tk.Frame(self.root, bg="#1a1a2e")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        title = tk.Label(main_frame, text="Face Attendance System", 
                        font=("Segoe UI", 22, "bold"), fg="#e94560", bg="#1a1a2e")
        title.pack(pady=(10, 15))
        
        video_container = tk.Frame(main_frame, bg="#e94560", padx=3, pady=3)
        video_container.pack()
        
        self.video_label = tk.Label(video_container, bg="#16213e")
        self.video_label.pack()
        self.show_placeholder()
        
        self.status_var = tk.StringVar(value="Ready - Select an option below")
        self.status_label = tk.Label(main_frame, textvariable=self.status_var,
                                     font=("Segoe UI", 11), fg="#00fff5", bg="#1a1a2e")
        self.status_label.pack(pady=(15, 5))
        
        self.info_var = tk.StringVar(value=f"Lecture: {utils.calculate_lecture_number()}")
        self.info_label = tk.Label(main_frame, textvariable=self.info_var,
                                   font=("Segoe UI", 10), fg="#888", bg="#1a1a2e")
        self.info_label.pack(pady=(0, 15))
        
        btn_frame = tk.Frame(main_frame, bg="#1a1a2e")
        btn_frame.pack(pady=10)
        
        btn_style = {"font": ("Segoe UI", 11, "bold"), "width": 16, "height": 2, "bd": 0}
        
        self.btn_recognize = tk.Button(btn_frame, text="Take Attendance", 
                                       bg="#e94560", fg="white", **btn_style,
                                       command=self.start_recognition)
        self.btn_recognize.grid(row=0, column=0, padx=8, pady=5)
        
        self.btn_register = tk.Button(btn_frame, text="Register Student",
                                      bg="#0f3460", fg="white", **btn_style,
                                      command=self.start_registration)
        self.btn_register.grid(row=0, column=1, padx=8, pady=5)
        
        self.btn_train = tk.Button(btn_frame, text="Build PCA",
                                   bg="#533483", fg="white", **btn_style,
                                   command=self.build_pca)
        self.btn_train.grid(row=0, column=2, padx=8, pady=5)
        
        self.action_frame = tk.Frame(main_frame, bg="#1a1a2e")
        self.action_frame.pack(pady=10)
        
        self.btn_capture = tk.Button(self.action_frame, text="CAPTURE (Space)",
                                     font=("Segoe UI", 12, "bold"), bg="#00ff88", fg="#1a1a2e",
                                     width=20, height=2, bd=0, command=self.capture_action)
        
        self.btn_stop = tk.Button(self.action_frame, text="Stop",
                                  font=("Segoe UI", 10), bg="#ff4444", fg="white",
                                  width=10, bd=0, command=self.stop_camera)
        
        self.root.bind('<space>', lambda e: self.capture_action())
        self.root.bind('<Return>', lambda e: self.capture_action())
        self.root.bind('<Escape>', lambda e: self.stop_camera())
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
    
    def show_placeholder(self):
        print("Showing placeholder...")
        placeholder = Image.new('RGB', (540, 400), color='#16213e')
        self.photo = ImageTk.PhotoImage(placeholder)
        self.video_label.configure(image=self.photo)
        print("Placeholder shown")
    
    def load_pca_data(self):
        pca_data = utils.load_pca_model()
        if pca_data:
            self.pca, self.mean_face, self.embeddings, self.labels = pca_data
            self.threshold = utils.get_recognition_threshold(self.embeddings, self.labels)
            self.info_var.set(f"Lecture: {utils.calculate_lecture_number()} | PCA: {len(set(self.labels))} students")
        else:
            self.info_var.set(f"Lecture: {utils.calculate_lecture_number()} | No PCA data")
    
    def start_camera(self):
        print("Starting camera...")
        
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
        # Try DirectShow
        print("Trying DirectShow...")
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        
        if not self.cap.isOpened():
            print("DirectShow failed, trying default...")
            self.cap = cv2.VideoCapture(0)
        
        if not self.cap.isOpened():
            print("Camera index 0 failed, trying 1...")
            self.cap = cv2.VideoCapture(1)
        
        if not self.cap.isOpened():
            print("ERROR: Cannot open any camera!")
            messagebox.showerror("Camera Error", "Cannot open camera!")
            self.cap = None
            return False
        
        print(f"Camera opened! isOpened={self.cap.isOpened()}")
        
        # Read a test frame
        ret, test_frame = self.cap.read()
        print(f"Test frame: ret={ret}, frame_shape={test_frame.shape if ret else None}")
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        if self.cascade is None:
            print("Loading Haar cascade...")
            self.cascade = utils.load_haar_cascade()
            print("Cascade loaded")
        
        self.running = True
        
        self.btn_capture.pack(side=tk.LEFT, padx=10)
        self.btn_stop.pack(side=tk.LEFT, padx=10)
        
        print("Starting video loop...")
        self.video_loop()
        return True
    
    def video_loop(self):
        if not self.running:
            print("Video loop: not running, exiting")
            return
        
        if self.cap is None or not self.cap.isOpened():
            print("Video loop: camera not available")
            self.status_var.set("Camera disconnected!")
            return
        
        ret, frame = self.cap.read()
        
        if ret and frame is not None:
            self.current_frame = frame.copy()
            
            display = frame.copy()
            bbox = utils.detect_face(frame, self.cascade)
            if bbox:
                x, y, w, h = bbox
                cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 100), 3)
            
            display_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            display_rgb = cv2.resize(display_rgb, (540, 400))
            
            img = Image.fromarray(display_rgb)
            self.photo = ImageTk.PhotoImage(image=img)
            self.video_label.configure(image=self.photo)
        else:
            print(f"Frame read failed: ret={ret}")
        
        if self.running:
            self.root.after(30, self.video_loop)
    
    def stop_camera(self):
        print("Stopping camera...")
        self.running = False
        self.mode = None
        
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
        self.btn_capture.pack_forget()
        self.btn_stop.pack_forget()
        self.show_placeholder()
        self.status_var.set("Ready - Select an option below")
        self.register_data = {}
        self.register_images = []
        print("Camera stopped")
    
    def start_recognition(self):
        print("Start recognition clicked")
        self.mode = 'recognize'
        if self.start_camera():
            self.status_var.set("Position face - Press CAPTURE or Space")
    
    def start_registration(self):
        dialog = RegistrationDialog(self.root)
        self.root.wait_window(dialog.top)
        
        if dialog.result:
            self.register_data = dialog.result
            self.register_images = []
            self.mode = 'register'
            if self.start_camera():
                self.status_var.set(f"Capturing for {dialog.result['name']} - Image 1/3")
    
    def capture_action(self):
        if not self.running or self.current_frame is None:
            return
        
        frame = self.current_frame
        bbox = utils.detect_face(frame, self.cascade)
        if bbox is None:
            self.status_var.set("No face detected! Try again.")
            return
        
        face, _ = capture.capture_face(frame, self.cascade)
        if face is None:
            self.status_var.set("Failed to capture face!")
            return
        
        if self.mode == 'recognize':
            self.do_recognition(face)
        elif self.mode == 'register':
            self.do_register_capture(face)
    
    def do_recognition(self, face):
        if self.pca is None:
            self.status_var.set("No PCA data! Register students first.")
            messagebox.showinfo("Info", "No PCA data. Register students first.")
            return
        
        flat = utils.flatten_face(face)
        centered = flat - self.mean_face
        embedding = self.pca.transform([centered])[0]
        
        distances = np.linalg.norm(self.embeddings - embedding, axis=1)
        min_idx = np.argmin(distances)
        min_dist = distances[min_idx]
        
        if min_dist < self.threshold:
            folder_name = self.labels[min_idx]
            name, student_id = utils.parse_folder_name(folder_name)
            self.status_var.set(f"Recognized: {name} (ID: {student_id})")
            
            import recognize
            recognize.mark_attendance(student_id, name, "")
            messagebox.showinfo("Attendance Marked", 
                               f"Student: {name}\nID: {student_id}\nLecture: {utils.calculate_lecture_number()}")
        else:
            self.status_var.set(f"Unknown face (distance: {min_dist:.0f})")
            if messagebox.askyesno("Unknown Face", "Face not recognized. Register as new student?"):
                self.stop_camera()
                self.start_registration()
    
    def do_register_capture(self, face):
        self.register_images.append(face)
        count = len(self.register_images)
        
        if count < 3:
            self.status_var.set(f"Capturing for {self.register_data['name']} - Image {count+1}/3")
        else:
            folder_path = utils.create_student_folder(self.register_data['name'], 
                                                      self.register_data['id'])
            for i, img in enumerate(self.register_images, 1):
                capture.save_face_image(img, folder_path, i)
            
            import recognize
            recognize.add_student_to_excel(self.register_data['id'],
                                          self.register_data['name'],
                                          self.register_data['section'])
            
            self.stop_camera()
            self.status_var.set(f"Registered: {self.register_data['name']}")
            messagebox.showinfo("Registration Complete", 
                               f"Student: {self.register_data['name']}\n"
                               f"ID: {self.register_data['id']}\n\nBuilding PCA now...")
            self.build_pca()
    
    def build_pca(self):
        self.status_var.set("Building PCA...")
        self.root.update()
        
        def do_build():
            success = train.train_and_save()
            self.root.after(0, lambda: self.on_pca_complete(success))
        
        threading.Thread(target=do_build, daemon=True).start()
    
    def on_pca_complete(self, success):
        if success:
            self.load_pca_data()
            self.status_var.set("PCA built successfully!")
            messagebox.showinfo("PCA Complete", "PCA computed! You can now take attendance.")
        else:
            self.status_var.set("PCA failed - no faces found")
            messagebox.showerror("PCA Failed", "No face data. Register students first.")
    
    def on_close(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.root.destroy()


class RegistrationDialog:
    def __init__(self, parent):
        self.result = None
        self.top = tk.Toplevel(parent)
        self.top.title("Register New Student")
        self.top.geometry("350x250")
        self.top.configure(bg="#1a1a2e")
        self.top.transient(parent)
        self.top.grab_set()
        
        x = parent.winfo_x() + (parent.winfo_width() // 2) - 175
        y = parent.winfo_y() + (parent.winfo_height() // 2) - 125
        self.top.geometry(f"+{x}+{y}")
        
        tk.Label(self.top, text="New Student Registration", 
                font=("Segoe UI", 14, "bold"),
                fg="#e94560", bg="#1a1a2e").pack(pady=15)
        
        frame = tk.Frame(self.top, bg="#1a1a2e")
        frame.pack(pady=10)
        
        tk.Label(frame, text="Student ID:", fg="white", bg="#1a1a2e").grid(row=0, column=0, pady=5, sticky="e")
        self.id_entry = tk.Entry(frame, width=25)
        self.id_entry.grid(row=0, column=1, pady=5, padx=10)
        
        tk.Label(frame, text="Name:", fg="white", bg="#1a1a2e").grid(row=1, column=0, pady=5, sticky="e")
        self.name_entry = tk.Entry(frame, width=25)
        self.name_entry.grid(row=1, column=1, pady=5, padx=10)
        
        tk.Label(frame, text="Section:", fg="white", bg="#1a1a2e").grid(row=2, column=0, pady=5, sticky="e")
        self.section_entry = tk.Entry(frame, width=25)
        self.section_entry.grid(row=2, column=1, pady=5, padx=10)
        
        btn_frame = tk.Frame(self.top, bg="#1a1a2e")
        btn_frame.pack(pady=20)
        
        tk.Button(btn_frame, text="Start Capture", bg="#00ff88", fg="black", width=12,
                 command=self.submit).grid(row=0, column=0, padx=10)
        tk.Button(btn_frame, text="Cancel", bg="#ff4444", fg="white", width=10,
                 command=self.top.destroy).grid(row=0, column=1, padx=10)
        
        self.id_entry.focus_set()
        self.top.bind('<Return>', lambda e: self.submit())
    
    def submit(self):
        student_id = self.id_entry.get().strip()
        name = self.name_entry.get().strip()
        section = self.section_entry.get().strip()
        
        if not student_id or not name:
            messagebox.showwarning("Required", "Student ID and Name are required!")
            return
        
        self.result = {"id": student_id, "name": name, "section": section}
        self.top.destroy()


def main():
    print("Creating root window...")
    root = tk.Tk()
    app = FaceAttendanceApp(root)
    print("Starting mainloop...")
    root.mainloop()
    print("Mainloop ended")


if __name__ == "__main__":
    main()
