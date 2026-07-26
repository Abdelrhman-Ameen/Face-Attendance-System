# Camera Test Script - to diagnose the issue
import tkinter as tk
from PIL import Image, ImageTk
import cv2

class CameraTest:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Camera Test")
        self.root.geometry("600x500")
        
        self.label = tk.Label(self.root, text="Starting camera...", font=("Arial", 14))
        self.label.pack(pady=20)
        
        self.video_label = tk.Label(self.root, bg="black")
        self.video_label.pack(expand=True, fill=tk.BOTH, padx=20, pady=10)
        
        self.status = tk.Label(self.root, text="Initializing...", fg="blue")
        self.status.pack(pady=10)
        
        self.cap = None
        self.photo = None
        self.running = True
        
        # Try to open camera
        self.root.after(100, self.init_camera)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.mainloop()
    
    def init_camera(self):
        self.status.config(text="Opening camera...")
        
        # Try DirectShow first (Windows)
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        
        if not self.cap.isOpened():
            self.status.config(text="DirectShow failed, trying default...")
            self.cap = cv2.VideoCapture(0)
        
        if not self.cap.isOpened():
            self.status.config(text="ERROR: Cannot open camera!", fg="red")
            return
        
        self.status.config(text="Camera opened! Starting video...", fg="green")
        self.update_frame()
    
    def update_frame(self):
        if not self.running or self.cap is None:
            return
        
        ret, frame = self.cap.read()
        
        if ret:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Resize
            frame_rgb = cv2.resize(frame_rgb, (540, 380))
            # Convert to PIL Image
            img = Image.fromarray(frame_rgb)
            # Convert to PhotoImage
            self.photo = ImageTk.PhotoImage(image=img)
            # Update label
            self.video_label.config(image=self.photo)
            self.label.config(text="Camera working!")
        else:
            self.label.config(text="Failed to read frame")
        
        # Schedule next update
        if self.running:
            self.root.after(30, self.update_frame)
    
    def on_close(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.root.destroy()

if __name__ == "__main__":
    CameraTest()
