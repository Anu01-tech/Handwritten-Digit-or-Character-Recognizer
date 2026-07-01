"""
Unit tests for the digit recognizer preprocessing and predictor modules.
"""

import os
import sys
import unittest
import numpy as np
from PIL import Image

# Add parent directory to path so test framework can resolve the packages correctly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import predictor


class TestPipeline(unittest.TestCase):
    """
    Test suite for checking that the image processing pipelines function correctly.
    """
    def setUp(self) -> None:
        # Create a dummy RGB image of canvas size (280x280)
        self.dummy_image = Image.new("RGB", (280, 280), "white")

    def test_preprocessing_dimensions(self) -> None:
        """
        Verify that the preprocess_image function resizes the canvas to 28x28 and shapes it correctly.
        """
        processed = predictor.preprocess_image(self.dummy_image)
        # Expected shape: (1, 28, 28, 1)
        self.assertEqual(processed.shape, (1, 28, 28, 1))

    def test_preprocessing_normalization(self) -> None:
        """
        Verify that the output of preprocessing is normalized between 0.0 and 1.0.
        """
        processed = predictor.preprocess_image(self.dummy_image)
        self.assertTrue(np.all(processed >= 0.0))
        self.assertTrue(np.all(processed <= 1.0))


if __name__ == "__main__":
    unittest.main()
