# ✏️ Modular Handwritten Digit Recognizer

This directory contains the modularized Python application for handwritten digit recognition using Tkinter and a CNN pre-trained on the MNIST dataset.

## 📂 Project Directory Structure

```text
digit-recognizer/
├── main.py                 # Main entry point and lifecycle coordinator
├── model.py                # Model training, structure compile, and local loading
├── gui.py                  # Tkinter UI canvas & analytics layout elements
├── predictor.py            # Image preprocessing pipeline & model inference wrapper
├── utils.py                # Helper utilities (geometry placement, Windows High-DPI support)
├── requirements.txt        # Package dependencies
├── models/
│   └── mnist_cnn.h5        # Saved TensorFlow CNN model (.h5 format)
├── screenshots/            # App screenshots & drawings
├── tests/                  # Automated unit test packages
│   └── test_pipeline.py    # Unit tests for prediction and processing pipeline
└── README.md               # This documentation file
```

## 🚀 Running the Application

Ensure dependencies from `requirements.txt` are installed, then execute:
```bash
python main.py
```

## 🧪 Running Unit Tests

To run the pipeline verification unit tests:
```bash
python -m unittest discover -s tests -p "test_*.py"
```
