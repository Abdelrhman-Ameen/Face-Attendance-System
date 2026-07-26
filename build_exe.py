# Build Script - Creates standalone .exe
import subprocess
import sys
import os

def install_dependencies():
    """Install required packages."""
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt", "-q"])

def build_exe():
    """Build the executable using PyInstaller."""
    # Get OpenCV data path for Haar cascades
    import cv2
    cv2_path = os.path.dirname(cv2.__file__)
    haar_cascade = os.path.join(cv2_path, "data")
    
    cmd = [
        "pyinstaller",
        "--onefile",
        "--console",  # Console mode for input prompts
        "--name", "FaceAttendance",
        
        # Include all Python modules
        "--add-data", f"config.py;.",
        "--add-data", f"src;src",

        
        # Include OpenCV Haar cascade data
        "--add-data", f"{haar_cascade};cv2/data",
        
        # Hidden imports for sklearn
        "--hidden-import", "sklearn.utils._cython_blas",
        "--hidden-import", "sklearn.neighbors.typedefs",
        "--hidden-import", "sklearn.neighbors._partition_nodes",
        "--hidden-import", "sklearn.utils._typedefs",
        "--hidden-import", "sklearn.neighbors._quad_tree",
        "--collect-all", "sklearn",
        
        # Hidden imports for numpy
        "--hidden-import", "numpy",
        "--hidden-import", "numpy.core._methods",
        "--hidden-import", "numpy.lib.format",
        
        # Hidden imports for openpyxl
        "--hidden-import", "openpyxl",
        "--hidden-import", "openpyxl.cell._writer",
        
        # Clean build
        "--clean",
        "--noconfirm",
        
        # Entry point
        "main.py"
    ]
    
    print("\nRunning PyInstaller...")
    result = subprocess.run(cmd)
    
    if result.returncode == 0:
        print("\n" + "=" * 50)
        print("✓ BUILD SUCCESSFUL!")
        print("=" * 50)
        print("\nExecutable location: dist\\FaceAttendance.exe")
        print("\nTo run: double-click FaceAttendance.exe")
        print("\nNote: On first run, create these folders next to the exe:")
        print("  - data/     (for student face images)")
        print("  - models/   (for trained PCA model)")
        print("  - attendance/ (for Excel files)")
    else:
        print("\n✗ Build failed!")
        return False
    
    return True

if __name__ == "__main__":
    print("=" * 50)
    print("   FACE ATTENDANCE SYSTEM - BUILD SCRIPT")
    print("=" * 50)
    
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    print("\n[1/2] Installing dependencies...")
    try:
        install_dependencies()
        print("✓ Dependencies installed")
    except Exception as e:
        print(f"✗ Failed to install dependencies: {e}")
        sys.exit(1)
    
    print("\n[2/2] Building executable...")
    build_exe()
