"""
GUI components and user interface event loop binding.
"""

import tkinter as tk
from tkinter import ttk, messagebox
from typing import Tuple, List, Optional
from PIL import Image, ImageDraw
from tensorflow import keras

# Local imports
import utils
import predictor

# Constants
CANVAS_SIZE = 280
BRUSH_WIDTH = 18
PREDICT_DELAY_MS = 500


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
        
        # Center the window using utility function
        utils.center_window(self.root, self.window_width, self.window_height)
        self.root.resizable(False, False)
        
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
            
            # Run modular prediction pipeline wrapper
            pred_digit, confidence, top_3 = predictor.predict_digit(self.model, self.image_pil)
            confidence_percentage = confidence * 100
            
            # Color indicator depending on confidence (Mocha Green, Yellow, Red)
            if confidence_percentage >= 80.0:
                text_color = "#a6e3a1"  # Vibrant Green
            elif confidence_percentage >= 50.0:
                text_color = "#f9e2af"  # Soft Yellow
            else:
                text_color = "#f38ba8"  # Warning Red
                
            self.prediction_val_label.config(text=str(pred_digit), fg=text_color)
            self.confidence_val_label.config(
                text=f"Confidence: {confidence_percentage:.1f}%",
                fg=text_color
            )
            
            # Update top 3 stats panels
            for i, (idx, prob) in enumerate(top_3):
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
                
            self.status_var.set(f"Predicted digit: {pred_digit} ({confidence_percentage:.1f}% confidence).")
            
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred during prediction:\n{e}")
            self.status_var.set("Prediction failed. See log output.")
