"""
Application execution entry point.
"""

import os
import sys
import tkinter as tk

# Suppress TensorFlow logging details before imports
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Local imports
import model
import gui
import utils


def main() -> None:
    """Setup environment and run application event loop."""
    print("=========================================")
    print("   Handwritten Digit Recognizer Setup")
    print("=========================================")
    
    # 1. Resolve model file path (stored in local 'models' package folder)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, "models", "mnist_cnn.h5")
    
    # 2. Get or create the CNN model
    try:
        cnn_model = model.get_or_create_model(model_path)
    except Exception as e:
        print(f"\nCritical Error during model loading/training: {e}")
        print("Closing setup.")
        sys.exit(1)
        
    # 3. Setup Tkinter UI
    print("Initializing GUI Application...")
    root = tk.Tk()
    
    # Enable DPI awareness on Windows high-res monitors
    utils.set_dpi_awareness()
    
    app = gui.DigitRecognizerApp(root, cnn_model)
    
    # 4. Run main application event loop
    try:
        root.mainloop()
    except KeyboardInterrupt:
        print("Application closed via console interrupt.")


if __name__ == "__main__":
    main()
