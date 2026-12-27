# Copyright 2026 Isaac ROS test contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for image comparison tolerances."""

import unittest

from isaac_ros_test.isaac_ros_base_test import IsaacROSBaseTest
import numpy as np


class TestImageComparison(unittest.TestCase):
    """Check the image assertion independently of node setup."""

    def test_default_tolerance_rejects_white_against_black(self):
        """The default threshold should not accept opposite images at high resolution."""
        black = np.zeros((240, 320, 3), dtype=np.uint8)
        white = np.full_like(black, 255)
        with self.assertRaises(AssertionError):
            IsaacROSBaseTest().assertImagesEqual(white, black)
        IsaacROSBaseTest().assertImagesEqual(black, white, 1.0)

    def test_tiling_preserves_tolerance(self):
        """Repeating the same error pattern should not change the outcome."""
        for factor in (1, 8, 128):
            image = np.tile(np.array([[0, 0], [0, 255]], dtype=np.uint8), (factor, factor))
            black = np.zeros_like(image)
            IsaacROSBaseTest().assertImagesEqual(image, black, 0.5)
            with self.assertRaises(AssertionError):
                IsaacROSBaseTest().assertImagesEqual(image, black, 0.49)

    def test_zero_tolerance_retains_fractional_errors(self):
        """Do not truncate sub-unit intensity differences."""
        with self.assertRaises(AssertionError):
            IsaacROSBaseTest().assertImagesEqual(np.array([[0.5]]), np.array([[0.0]]), 0.0)
