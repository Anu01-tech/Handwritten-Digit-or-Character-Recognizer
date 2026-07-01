"""
Model architecture definition, training, and loading logic.
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras


def build_model() -> keras.Model:
    """
    Builds and compiles the CNN model for digit recognition.
    
    Architecture:
    - Conv2D (32 filters, 3x3, Relu)
    - MaxPooling2D (2x2)
    - Conv2D (64 filters, 3x3, Relu)
    - MaxPooling2D (2x2)
    - Flatten
    - Dense (128 units, Relu)
    - Dropout (0.5)
    - Dense (10 units, Softmax)
    """
    model = keras.Sequential([
        keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(64, (3, 3), activation='relu'),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(10, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def train_model(model: keras.Model, model_path: str) -> None:
    """
    Downloads MNIST dataset, trains the model, and saves the result.
    
    Args:
        model: The compiled Keras model.
        model_path: Path where the trained model should be saved.
    """
    print("\n" + "=" * 50)
    print("Training a new CNN model on the MNIST dataset...")
    print("=" * 50)
    
    # Load and partition dataset
    print("Loading MNIST dataset...")
    mnist = keras.datasets.mnist
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    
    # Normalize input and shape to (samples, 28, 28, 1)
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)
    
    # Train the model
    print("Training model for 5 epochs. This will take a moment...")
    model.fit(
        x_train, y_train,
        epochs=5,
        batch_size=64,
        validation_data=(x_test, y_test)
    )
    
    # Ensure directory exists before saving
    model_dir = os.path.dirname(model_path)
    if model_dir and not os.path.exists(model_dir):
        os.makedirs(model_dir)
        
    # Save the model
    print(f"Saving trained model to '{model_path}'...")
    model.save(model_path)
    print("Model saved successfully.\n")


def get_or_create_model(model_path: str) -> keras.Model:
    """
    Loads the saved model if it exists; otherwise builds and trains a new one.
    
    Args:
        model_path: Path to the saved model file.
    """
    if os.path.exists(model_path):
        try:
            print(f"Loading pre-trained model from '{model_path}'...")
            model = keras.models.load_model(model_path)
            print("Model loaded successfully.")
            return model
        except Exception as e:
            print(f"Failed to load model from path: {e}. Re-building model...")
            
    # Build, train and save new model
    model = build_model()
    train_model(model, model_path)
    return model
