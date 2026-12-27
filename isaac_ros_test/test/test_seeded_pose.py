# Copyright 2026 Isaac ROS test contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for seeded pose fixtures."""

import unittest
from unittest.mock import patch

from isaac_ros_test.pose_utilities import PoseUtilities
import numpy as np


class TestSeededPose(unittest.TestCase):
    """Keep pose fixture generation reproducible and independent of other tests."""

    def test_global_random_state_is_unchanged(self):
        """Preserve both historical offsets and the caller's next draws."""
        state = np.random.get_state()
        self.addCleanup(np.random.set_state, state)
        np.random.seed(9)
        pose = PoseUtilities.generate_random_pose_offset_by_list(
            [0, 0, 0, 0, 0, 0, 1], 2, 4, 42)
        np.testing.assert_array_equal(
            [pose.position.x, pose.position.y, pose.position.z],
            np.random.RandomState(42).random_sample(3) / 2)
        np.testing.assert_array_equal(
            np.random.random_sample(6), np.random.RandomState(9).random_sample(6))

    def test_printed_pose_includes_the_scalar_component(self):
        """The list printed for a seeded fixture should contain all four components."""
        pose = PoseUtilities.generate_random_pose_offset_by_list(
            [0, 0, 0, 0, 0, 0, 1], 2, 4, 42)
        with patch('builtins.print') as output:
            PoseUtilities.print_pose(pose)
        output.assert_called_once_with([
            pose.position.x, pose.position.y, pose.position.z, pose.orientation.x,
            pose.orientation.y, pose.orientation.z, pose.orientation.w])
