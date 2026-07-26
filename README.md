# Face Recognition Attendance System 📸📊

An automated, real-time **Face Recognition Attendance Management System** built with Python, OpenCV, Scikit-Learn (PCA / Eigenfaces), Tkinter, and OpenPyXL.

---

## 🌟 Key Features

- **Dual User Interface**:
  - **Tkinter Desktop GUI**: Modern, dark-themed graphical interface (`main_gui.py`) with real-time camera preview, visual bounding box overlays, status logs, and instant student registration modal.
  - **Interactive CLI**: Fast terminal-based control (`main.py`) for system management, registration, and training.
- **Biometric Face Recognition**:
  - Uses OpenCV Haar Cascades for real-time face detection.
  - Feature extraction and dimensionality reduction using **PCA (Eigenfaces)**.
  - Adaptive dynamic distance thresholding for exact matching and robust rejection of unknown faces.
- **Automated Attendance Logging**:
  - Automatically exports attendance directly to Excel spreadsheets (`attendance/attendance.xlsx`) powered by `openpyxl`.
  - Calculates current lecture schedule dynamically based on configurable start date and weekly intervals.
- **Standalone Executable Generator**:
  - PyInstaller integration (`build_exe.py` / `.spec` configurations) to compile standalone `.exe` distributions for deployment without Python environment setup.

---

## 📁 Project Structure

```
.
├── src/                                # Modularized core source code
│   ├── __init__.py                     # Package initializer
│   ├── capture.py                      # Face capture & interactive student registration
│   ├── train.py                        # PCA model training & embedding generation
│   ├── recognize.py                    # Face recognition engine & Excel logger
│   └── utils.py                        # Preprocessing, Haar cascade loader, & helpers
├── data/                               # Student face dataset storage (organized per student)
├── models/                             # Trained PCA model, mean face, & face embeddings
├── attendance/                         # Excel attendance logs output directory
├── config.py                           # System parameters, threshold, & path configurations
├── main.py                             # Command-Line Interface (CLI) entry point
├── main_gui.py                         # Graphical User Interface (GUI) entry point
├── camera_test.py                      # Webcam diagnostic test utility
├── build_exe.py                        # Automated PyInstaller executable build script
├── FaceAttendance.spec                 # PyInstaller spec for CLI app
├── FaceAttendanceGUI.spec              # PyInstaller spec for GUI app
├── haarcascade_frontalface_default.xml # OpenCV Haar Cascade classifier model
├── requirements.txt                    # Project Python dependencies
├── .gitignore                          # Git tracking exclusion rules
└── README.md                           # Documentation
```

---

## 🚀 Getting Started

### 1. Prerequisites

Ensure you have Python **3.9+** installed on your system.

### 2. Installation

Clone the repository and install the required dependencies:

```bash
# Clone repository
git clone https://github.com/Abdelrhman-Ameen/Face-Attendance-System.git
cd Face-Attendance-System

# Create virtual environment (optional but recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 💻 Running the Application

### Option A: Graphical Interface (GUI)

Launch the modern dark-themed application:

```bash
python main_gui.py
```

### Option B: Command-Line Interface (CLI)

Run the interactive terminal menu:

```bash
python main.py
```

### Hardware Diagnostic Tool

Verify that OpenCV can access your local camera feed:

```bash
python camera_test.py
```

---

## ⚙️ Configuration

System parameters can be adjusted in [`config.py`](file:///d:/Linear%20Project/config.py):

- **Image Resolution**: `FACE_SIZE = (100, 100)`
- **PCA Components**: `N_COMPONENTS = 50`
- **Recognition Threshold**: `DEFAULT_THRESHOLD = 1500` (or dynamic threshold based on dataset spread)
- **Schedule Settings**: `LECTURE_START_DATE`, `MAX_LECTURES`, `LECTURE_INTERVAL_DAYS`

---

## 📦 Building Standalone Executable (.exe)

To build portable single-file executables for Windows deployment:

```bash
python build_exe.py
```

The compiled binaries will be output to the `dist/` directory.

---

## 🛡️ License

Distributed under the MIT License. See `LICENSE` for more information.
