"""
Utility functions for the digit recognizer application.
"""

import tkinter as tk
from typing import Any


def center_window(window: Any, width: int, height: int) -> None:
    """
    Centers the given tkinter window on the user's screen.
    
    Args:
        window: The Tkinter root window or Toplevel widget.
        width: Desired window width.
        height: Desired window height.
    """
    window.update_idletasks()
    screen_width = window.winfo_screenwidth()
    screen_height = window.winfo_screenheight()
    x = (screen_width - width) // 2
    y = (screen_height - height) // 2
    window.geometry(f"{width}x{height}+{x}+{y}")


def set_dpi_awareness() -> None:
    """
    Enables proper DPI scaling awareness on Windows to prevent blurry text/widgets.
    """
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        # Fails silently on non-Windows platforms or if DLL not available
        pass
