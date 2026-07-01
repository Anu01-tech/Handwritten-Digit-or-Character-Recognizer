"""
Preprocessing and prediction pipeline.
"""

from typing import Tuple, List
import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras


def preprocess_image(pil_img: Image.Image) -> np.ndarray:
    """
    Converts a drawing canvas PIL image into MNIST-compatible array formats.
    
    Steps:
    1. Grayscale conversion ('L')
    2. Resize to 28x28 pixels with anti-aliased Lanczos interpolation
    3. Invert color space (white canvas -> black background, black ink -> white digit)
    4. Normalize pixel value space to [0.0, 1.0]
    5. Expand shape to match Conv2D expectation: (1, 28, 28, 1)
    
    Args:
        pil_img: The drawing canvas image drawn by the user (280x280 RGB).
        
    Returns:
        np.ndarray: Prepared shape matching (1, 28, 28, 1) for the CNN model.
    """
    # Convert to grayscale
    gray_img = pil_img.convert('L')
    
    # Downsample canvas image to MNIST input size (28x28)
    resized_img = gray_img.resize((28, 28), Image.Resampling.LANCZOS)
    
    # Invert drawing: MNIST features white strokes on a black background
    inverted_img = ImageOps.invert(resized_img)
    
    # Convert to numpy array and normalize float levels
    img_array = np.array(inverted_img, dtype=np.float32) / 255.0
    
    # Shape matching (batch, height, width, channels)
    return np.reshape(img_array, (1, 28, 28, 1))


def predict_digit(model: keras.Model, pil_img: Image.Image) -> Tuple[int, float, List[Tuple[int, float]]]:
    """
    Runs model prediction on a drawn PIL image and parses outputs.
    
    Args:
        model: Loaded Keras model instance.
        pil_img: Raw canvas Image.
        
    Returns:
        Tuple containing:
        - predicted_digit (int): The class label with the highest probability.
        - confidence (float): Probability score of the top prediction.
        - top_3 (List[Tuple[int, float]]): The top 3 predictions as (class, probability) tuples.
    """
    # Preprocess drawing
    processed_input = preprocess_image(pil_img)
    
    # Perform prediction (verbose=0 suppresses logging output)
    predictions = model.predict(processed_input, verbose=0)[0]
    
    # Primary prediction details
    predicted_digit = int(np.argmax(predictions))
    confidence = float(predictions[predicted_digit])
    
    # Sort and slice top 3 categories
    top_indices = np.argsort(predictions)[::-1][:3]
    top_3 = [(int(idx), float(predictions[idx])) for idx in top_indices]
    
    return predicted_digit, confidence, top_3
