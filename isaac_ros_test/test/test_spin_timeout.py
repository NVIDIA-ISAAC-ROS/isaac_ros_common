# Copyright 2026 Isaac ROS test contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the subscriber wait deadline."""

import unittest
from unittest.mock import patch

from isaac_ros_test import isaac_ros_base_test as base


class TestSpinTimeout(unittest.TestCase):
    """Exercise the polling loop without a running ROS graph."""

    def test_last_spin_uses_remaining_time(self):
        """Do not ask the executor to wait beyond the requested budget."""
        case = base.IsaacROSBaseTest()
        case.node = object()
        elapsed = 0.0

        def advance(node, timeout_sec):
            nonlocal elapsed
            elapsed += timeout_sec

        with patch.object(base, 'time') as clock, patch.object(
                base.rclpy, 'spin_once', side_effect=advance) as spin:
            clock.time.side_effect = clock.monotonic.side_effect = lambda: elapsed
            case.spin_node_until_messages_received({'camera': []}, 0.125)
            self.assertEqual(spin.call_count, 2)
            self.assertAlmostEqual(elapsed, 0.125)

    def test_ready_topics_do_not_spin_again(self):
        """Avoid consuming another callback if every topic has a message."""
        case = base.IsaacROSBaseTest()
        case.node = object()
        with patch.object(base.rclpy, 'spin_once') as spin:
            case.spin_node_until_messages_received({'camera': [object()]}, 1.0)
            spin.assert_not_called()
