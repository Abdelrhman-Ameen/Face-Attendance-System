# Main Entry Point
import sys
import os

# Ensure src directory is in path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src import recognize, capture, train

def main():
    print("=" * 50)
    print("   FACE RECOGNITION ATTENDANCE SYSTEM")
    print("=" * 50)
    print("\nSelect an option:")
    print("  1. Run Attendance System")
    print("  2. Register New Student")
    print("  3. Train/Retrain Model")
    print("  4. Exit")
    print("-" * 50)
    
    while True:
        try:
            choice = input("\nEnter choice (1-4): ").strip()
            
            if choice == "1":
                recognize.main()
                break
            elif choice == "2":
                capture.main()
                break
            elif choice == "3":
                if train.train_and_save():
                    print("\n✓ Training complete!")
                else:
                    print("\n✗ Training failed - no faces found")
                input("\nPress Enter to continue...")
            elif choice == "4":
                print("\nGoodbye!")
                break
            else:
                print("Invalid choice. Enter 1-4.")
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            input("Press Enter to continue...")

if __name__ == "__main__":
    main()
