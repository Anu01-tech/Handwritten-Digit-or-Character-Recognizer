# ✏️ Handwritten Digit Recognizer

A modern, single-file Python application that combines a Tkinter drawing canvas, a real-time CNN prediction system trained on the MNIST dataset, and visual analytics displaying digit predictions with confidence scores.

## 🌟 Key Features

*   **Interactive Canvas**: Draw digits with your mouse using smooth, interpolated line drawing.
*   **Real-time Inference**: Automatically runs predictions 500ms after you stop drawing.
*   **Visual Analytics**: Displays the top predicted digit with dynamic color-coding based on confidence (green for high confidence, yellow/red for lower), alongside alternative top 3 candidates using styled progress bars.
*   **Pre-trained CNN Model**: Checks for a saved model locally (`digit_model.keras`) to load immediately, falling back to download MNIST and train a new CNN if not found.
*   **Keyboard Shortcuts**: 
    *   `C` to clear the canvas.
    *   `P` to manually trigger prediction.
*   **Cross-platform Support**: Features DPI-awareness configuration for crisp rendering on high-resolution Windows screens.

## 🛠️ CNN Model Architecture

The neural network is trained for 5 epochs on the MNIST dataset using the following CNN architecture:
1.  **Conv2D**: 32 filters, $3 \times 3$ kernel size, ReLU activation
2.  **MaxPooling2D**: $2 \times 2$ pool size
3.  **Conv2D**: 64 filters, $3 \times 3$ kernel size, ReLU activation
4.  **MaxPooling2D**: $2 \times 2$ pool size
5.  **Flatten**: Reshape to 1D vector
6.  **Dense**: 128 units, ReLU activation
7.  **Dropout**: 50% training dropout rate for regularized learning
8.  **Dense**: 10 units, Softmax activation (digit class probabilities)

## 🚀 Getting Started

### Prerequisites

*   Python 3.10 - 3.13
*   TensorFlow 2.18+
*   Pillow (PIL)

### Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/Anu01-tech/Handwritten-Digit-or-Character-Recognizer.git
    cd Handwritten-Digit-or-Character-Recognizer
    ```

2.  Install dependencies:
    ```bash
    pip install tensorflow pillow numpy
    ```

### Running the Application

Launch the main script using python:
```bash
python digit_recognizer.py
```

*Note: On first run, it will automatically download the MNIST dataset and train the CNN model (takes about 1-2 minutes on CPU). Subsequent launches will load the saved `digit_model.keras` instantly.*
