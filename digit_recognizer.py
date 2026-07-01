"""
Handwritten Digit Recognizer

A single-file Python application that combines:
1. A GUI canvas (Tkinter) where users can draw digits (0-9)
2. A real-time prediction system using a convolutional neural network (CNN) model
3. Visual feedback showing the predicted digit and confidence scores (top 3)

Requirements:
- tensorflow >= 2.18
- pillow >= 10.0
"""

import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox
from typing import Tuple, List, Optional
import numpy as np
from PIL import Image, ImageDraw, ImageOps

# Suppress TensorFlow logging details for a cleaner console
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

try:
    import tensorflow as tf
    from tensorflow import keras
except ImportError:
    print("Error: TensorFlow is not installed. Please run:")
    print("pip install tensorflow")
    sys.exit(1)

# App-wide constants
MODEL_PATH = "digit_model.keras"
CANVAS_SIZE = 280
BRUSH_WIDTH = 18
PREDICT_DELAY_MS = 500  # 500ms auto-predict delay


def get_or_create_model() -> keras.Model:
    """
    Loads the saved model if it exists; otherwise, trains a new CNN on MNIST.
    
    The CNN architecture follows:
    - Conv2D(32, (3,3), activation='relu')
    - MaxPooling2D((2,2))
    - Conv2D(64, (3,3), activation='relu')
    - MaxPooling2D((2,2))
    - Flatten()
    - Dense(128, activation='relu')
    - Dropout(0.5)
    - Dense(10, activation='softmax')
    """
    if os.path.exists(MODEL_PATH):
        try:
            print(f"Loading pre-trained model from '{MODEL_PATH}'...")
            model = keras.models.load_model(MODEL_PATH)
            print("Model loaded successfully.")
            return model
        except Exception as e:
            print(f"Failed to load model: {e}. Re-training model...")
    
    print("\n" + "=" * 50)
    print("Model file not found. Training a new CNN on the MNIST dataset...")
    print("=" * 50)
    
    # 1. Load and partition the MNIST dataset
    print("Loading MNIST dataset...")
    mnist = keras.datasets.mnist
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    
    # Scale images to [0, 1] range and expand shape to (samples, 28, 28, 1)
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)
    
    # 2. Build the ConvNet
    print("Building CNN architecture...")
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
    
    # 3. Train the model
    print("Training model for 5 epochs. This will take a moment...")
    model.fit(
        x_train, y_train,
        epochs=5,
        batch_size=64,
        validation_data=(x_test, y_test)
    )
    
    # 4. Save and return
    print(f"Saving trained model to '{MODEL_PATH}'...")
    model.save(MODEL_PATH)
    print("Setup complete. Launching GUI application...\n")
    return model


def preprocess_image(pil_img: Image.Image) -> np.ndarray:
    """
    Converts a drawing canvas PIL image into MNIST-compatible array formats.
    
    Steps:
    1. Grayscale conversion ('L')
    2. Resize to 28x28 pixels with anti-aliased Lanczos interpolation
    3. Invert color space (white canvas -> black background, black ink -> white digit)
    4. Normalize pixel value space to [0.0, 1.0]
    5. Expand dims to (1, 28, 28, 1)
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


class DigitRecognizerApp:
    """
    GUI application representing the Digit Recognizer interface.
    """
    def __init__(self, root: tk.Tk, model: keras.Model) -> None:
        self.root = root
        self.model = model
        
        # Configure app window
        self.root.title("✏️ Digit Recognizer")
        self.root.configure(bg="#1e1e2e")  # Dark slate background
        self.window_width = 660
        self.window_height = 460
        self.center_window()
        
        # In-memory canvas representation for preprocessing
        self.image_pil = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), "white")
        self.draw_pil = ImageDraw.Draw(self.image_pil)
        
        # Canvas state variables
        self.last_x: Optional[int] = None
        self.last_y: Optional[int] = None
        self.is_dirty = False
        self.predict_timer_id: Optional[str] = None
        self.brush_width = BRUSH_WIDTH
        
        # Setup modern dark styling
        self.setup_styles()
        
        # Build UI layout
        self.create_widgets()
        
        # Bind events
        self.bind_events()
        
    def center_window(self) -> None:
        """Centers the app window on the desktop screen."""
        self.root.update_idletasks()
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        x = (screen_width - self.window_width) // 2
        y = (screen_height - self.window_height) // 2
        self.root.geometry(f"{self.window_width}x{self.window_height}+{x}+{y}")
        self.root.resizable(False, False)

    def setup_styles(self) -> None:
        """Sets up styles and themes for the application widgets."""
        style = ttk.Style(self.root)
        style.theme_use("clam")
        
        # Configure overall style colors
        style.configure("TFrame", background="#1e1e2e")
        style.configure("Card.TFrame", background="#252538", relief="flat")
        style.configure("TLabel", background="#252538", foreground="#cdd6f4", font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI", 14, "bold"), foreground="#b4befe")
        
        # Statusbar styling
        style.configure("Status.TLabel", background="#11111b", foreground="#a6adc8", font=("Segoe UI", 9))

    def create_widgets(self) -> None:
        """Generates the UI grid layout and internal widgets."""
        # Top-level margin frame
        main_container = ttk.Frame(self.root, padding=20)
        main_container.pack(fill="both", expand=True)
        
        # Left Panel (Drawing Canvas Container)
        left_panel = ttk.Frame(main_container, style="Card.TFrame", padding=15)
        left_panel.pack(side="left", fill="both", expand=True, padx=(0, 10))
        
        canvas_title = ttk.Label(left_panel, text="✏️ Drawing Canvas", style="Title.TLabel")
        canvas_title.pack(anchor="w", pady=(0, 10))
        
        # Canvas frame for outline border
        canvas_border_frame = tk.Frame(left_panel, bg="#7287fd", bd=2)
        canvas_border_frame.pack()
        
        self.canvas = tk.Canvas(
            canvas_border_frame,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="white",
            cursor="crosshair",
            highlightthickness=0
        )
        self.canvas.pack()
        
        # Control Buttons Container
        btn_frame = tk.Frame(left_panel, bg="#252538")
        btn_frame.pack(fill="x", pady=(15, 0))
        
        # Styled Tkinter buttons with hover effect
        self.btn_clear = tk.Button(
            btn_frame,
            text="Clear (C)",
            font=("Segoe UI", 10, "bold"),
            bg="#f38ba8",  # Red-pink tint
            fg="#11111b",
            relief="flat",
            bd=0,
            padx=15,
            pady=8,
            activebackground="#eba0b2",
            activeforeground="#11111b",
            command=self.clear_canvas
        )
        self.btn_clear.pack(side="left", expand=True, fill="x", padx=(0, 5))
        
        self.btn_predict = tk.Button(
            btn_frame,
            text="Predict (P)",
            font=("Segoe UI", 10, "bold"),
            bg="#89b4fa",  # Sky Blue accent
            fg="#11111b",
            relief="flat",
            bd=0,
            padx=15,
            pady=8,
            activebackground="#b4befe",
            activeforeground="#11111b",
            command=self.manual_predict
        )
        self.btn_predict.pack(side="left", expand=True, fill="x", padx=(5, 0))
        
        # Set up hover micro-animations
        self.bind_button_hovers()

        # Right Panel (Prediction & Stats Output Panel)
        right_panel = ttk.Frame(main_container, style="Card.TFrame", padding=15, width=280)
        right_panel.pack(side="right", fill="both", padx=(10, 0))
        right_panel.pack_propagate(False)  # Retain width
        
        stats_title = ttk.Label(right_panel, text="🔍 Prediction", style="Title.TLabel")
        stats_title.pack(anchor="w", pady=(0, 10))
        
        # Large primary digit display section
        primary_display_frame = tk.Frame(right_panel, bg="#1e1e2e", bd=1, relief="solid")
        primary_display_frame.pack(fill="x", pady=(5, 15), ipady=10)
        
        self.prediction_val_label = tk.Label(
            primary_display_frame,
            text="-",
            font=("Segoe UI", 56, "bold"),
            fg="#a6adc8",
            bg="#1e1e2e"
        )
        self.prediction_val_label.pack()
        
        self.confidence_val_label = tk.Label(
            primary_display_frame,
            text="Confidence: --%",
            font=("Segoe UI", 10, "bold"),
            fg="#a6adc8",
            bg="#1e1e2e"
        )
        self.confidence_val_label.pack(pady=(0, 5))
        
        # Top 3 Alternative Candidates Frame
        top3_title = ttk.Label(right_panel, text="Top 3 Predictions", font=("Segoe UI", 10, "bold"))
        top3_title.pack(anchor="w", pady=(0, 8))
        
        top3_container = tk.Frame(right_panel, bg="#252538")
        top3_container.pack(fill="x")
        
        self.top_labels: List[tk.Label] = []
        self.top_bars: List[Tuple[tk.Canvas, int]] = []
        self.top_pct_labels: List[tk.Label] = []
        
        for i in range(3):
            row_frame = tk.Frame(top3_container, bg="#252538")
            row_frame.pack(fill="x", pady=5)
            
            digit_lbl = tk.Label(
                row_frame,
                text="-",
                font=("Segoe UI", 12, "bold"),
                fg="#cdd6f4",
                bg="#252538",
                width=2
            )
            digit_lbl.pack(side="left")
            
            # Custom drawn progress bar canvas for robust and beautiful styling
            bar_canvas = tk.Canvas(
                row_frame,
                width=150,
                height=14,
                bg="#313244",
                highlightthickness=0
            )
            bar_canvas.pack(side="left", padx=8)
            # Create progress rectangle inside the custom bar canvas
            rect_id = bar_canvas.create_rectangle(0, 0, 0, 14, fill="#b4befe", width=0)
            
            pct_lbl = tk.Label(
                row_frame,
                text="0.0%",
                font=("Segoe UI", 9),
                fg="#a6adc8",
                bg="#252538",
                width=6,
                anchor="e"
            )
            pct_lbl.pack(side="right")
            
            self.top_labels.append(digit_lbl)
            self.top_bars.append((bar_canvas, rect_id))
            self.top_pct_labels.append(pct_lbl)
            
        # Status Bar
        self.status_var = tk.StringVar(value="Draw a digit on the canvas to begin...")
        self.status_bar = ttk.Label(
            self.root,
            textvariable=self.status_var,
            style="Status.TLabel",
            padding=(10, 5),
            anchor="w"
        )
        self.status_bar.pack(side="bottom", fill="x")

    def bind_button_hovers(self) -> None:
        """Binds hover transitions to buttons."""
        def on_enter(btn, color):
            return lambda e: btn.config(bg=color)

        def on_leave(btn, color):
            return lambda e: btn.config(bg=color)

        self.btn_clear.bind("<Enter>", on_enter(self.btn_clear, "#eba0b2"))
        self.btn_clear.bind("<Leave>", on_leave(self.btn_clear, "#f38ba8"))
        
        self.btn_predict.bind("<Enter>", on_enter(self.btn_predict, "#b4befe"))
        self.btn_predict.bind("<Leave>", on_leave(self.btn_predict, "#89b4fa"))

    def bind_events(self) -> None:
        """Establishes mouse controls and keyboard shortcuts."""
        # Mouse Drawing Bindings
        self.canvas.bind("<Button-1>", self.on_draw_start)
        self.canvas.bind("<B1-Motion>", self.on_draw_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_draw_end)
        
        # Keyboard Shortcuts
        self.root.bind("<Key-c>", lambda e: self.clear_canvas())
        self.root.bind("<Key-C>", lambda e: self.clear_canvas())
        self.root.bind("<Key-p>", lambda e: self.manual_predict())
        self.root.bind("<Key-P>", lambda e: self.manual_predict())

    def on_draw_start(self, event: tk.Event) -> None:
        """Fired when drawing starts (initial click)."""
        self.last_x, self.last_y = event.x, event.y
        
        # Draw a round dot at the click location
        r = self.brush_width // 2
        self.canvas.create_oval(
            event.x - r, event.y - r, event.x + r, event.y + r,
            fill="black", outline="black"
        )
        
        # Keep internal PIL drawing in sync
        self.draw_pil.ellipse(
            [event.x - r, event.y - r, event.x + r, event.y + r],
            fill="black"
        )
        
        self.is_dirty = True
        self.reset_prediction_timer()

    def on_draw_drag(self, event: tk.Event) -> None:
        """Fired during drawing drag movements."""
        if self.last_x is not None and self.last_y is not None:
            # Interpolated drawing on canvas (mitigates spacing gaps when dragging fast)
            self.canvas.create_line(
                self.last_x, self.last_y, event.x, event.y,
                width=self.brush_width, fill="black",
                capstyle=tk.ROUND, joinstyle=tk.ROUND
            )
            
            # Interpolated drawing on PIL representation
            self.draw_pil.line(
                [self.last_x, self.last_y, event.x, event.y],
                fill="black", width=self.brush_width
            )
            # Add rounded end caps on PIL
            r = self.brush_width // 2
            self.draw_pil.ellipse(
                [event.x - r, event.y - r, event.x + r, event.y + r],
                fill="black"
            )
            
        self.last_x, self.last_y = event.x, event.y
        self.is_dirty = True
        self.reset_prediction_timer()

    def on_draw_end(self, event: tk.Event) -> None:
        """Fired when the mouse button is released."""
        self.last_x, self.last_y = None, None

    def reset_prediction_timer(self) -> None:
        """Schedules auto-predict execution after 500ms of drawing inactivity."""
        if self.predict_timer_id is not None:
            self.root.after_cancel(self.predict_timer_id)
        self.predict_timer_id = self.root.after(PREDICT_DELAY_MS, self.predict_digit)

    def clear_canvas(self) -> None:
        """Resets the UI canvas elements and local PIL buffer."""
        # Cancel any pending auto-predictions
        if self.predict_timer_id is not None:
            self.root.after_cancel(self.predict_timer_id)
            self.predict_timer_id = None
            
        self.canvas.delete("all")
        
        # Reset the PIL image
        self.image_pil = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), "white")
        self.draw_pil = ImageDraw.Draw(self.image_pil)
        self.is_dirty = False
        
        # Clear stats widgets
        self.prediction_val_label.config(text="-", fg="#a6adc8")
        self.confidence_val_label.config(text="Confidence: --%", fg="#a6adc8")
        
        for i in range(3):
            self.top_labels[i].config(text="-")
            self.top_pct_labels[i].config(text="0.0%")
            canvas, rect_id = self.top_bars[i]
            canvas.coords(rect_id, 0, 0, 0, 14)
            
        self.status_var.set("Canvas cleared. Draw a digit (0-9).")

    def manual_predict(self) -> None:
        """Explicit prediction triggered by key shortcut or manual click."""
        if self.predict_timer_id is not None:
            self.root.after_cancel(self.predict_timer_id)
            self.predict_timer_id = None
        self.predict_digit()

    def predict_digit(self) -> None:
        """Preprocesses drawing canvas state and infers results via the model."""
        if not self.is_dirty:
            self.status_var.set("Canvas is empty. Draw a digit before predicting.")
            return

        try:
            self.status_var.set("Running prediction pipeline...")
            self.root.update_idletasks()
            
            # Step 1-5: Capture and preprocess image
            processed_input = preprocess_image(self.image_pil)
            
            # Step 6: Inference
            predictions = self.model.predict(processed_input, verbose=0)[0]
            
            # Step 7: Update Display
            predicted_digit = int(np.argmax(predictions))
            confidence = predictions[predicted_digit]
            confidence_percentage = confidence * 100
            
            # Color indicator depending on confidence (Mocha Green, Yellow, Red)
            if confidence_percentage >= 80.0:
                text_color = "#a6e3a1"  # Vibrant Green
            elif confidence_percentage >= 50.0:
                text_color = "#f9e2af"  # Soft Yellow
            else:
                text_color = "#f38ba8"  # Warning Red
                
            self.prediction_val_label.config(text=str(predicted_digit), fg=text_color)
            self.confidence_val_label.config(
                text=f"Confidence: {confidence_percentage:.1f}%",
                fg=text_color
            )
            
            # Extract top 3 categories
            top3_indices = np.argsort(predictions)[::-1][:3]
            for i, idx in enumerate(top3_indices):
                prob = predictions[idx]
                percentage = f"{prob * 100:.1f}%"
                
                self.top_labels[i].config(text=str(idx))
                self.top_pct_labels[i].config(text=percentage)
                
                # Animate progress bar widths dynamically
                canvas, rect_id = self.top_bars[i]
                bar_width = int(prob * 150)
                canvas.coords(rect_id, 0, 0, bar_width, 14)
                
                # Match visual highlight color levels
                color = "#a6e3a1" if i == 0 else ("#89b4fa" if i == 1 else "#b4befe")
                canvas.itemconfig(rect_id, fill=color)
                
            self.status_var.set(f"Predicted digit: {predicted_digit} ({confidence_percentage:.1f}% confidence).")
            
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred during prediction:\n{e}")
            self.status_var.set("Prediction failed. See log output.")


def main() -> None:
    """Setup environment and run application event loop."""
    print("=========================================")
    print("   Handwritten Digit Recognizer Setup")
    print("=========================================")
    
    # 1. Setup TensorFlow/CNN Model
    try:
        model = get_or_create_model()
    except Exception as e:
        print(f"\nCritical Error during model loading/training: {e}")
        print("Closing setup.")
        sys.exit(1)
        
    # 2. Setup Tkinter UI
    print("Initializing GUI Application...")
    root = tk.Tk()
    
    # Enable proper rendering on High-DPI Windows settings
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
        
    app = DigitRecognizerApp(root, model)
    
    # 3. Main Loop
    try:
        root.mainloop()
    except KeyboardInterrupt:
        print("Application closed via console interrupt.")


if __name__ == "__main__":
    main()
