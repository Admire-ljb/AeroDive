"""Check the TravelUAV downstream geometry and stop rule without online calls."""
import os
from pathlib import Path
import unittest

import numpy as np

from aerodive.travel_models import TravelModels, _body_displacement, _close_detection, _world_points


class TravelModelTests(unittest.TestCase):
    def test_fixed_target_axes_to_current_body_and_world(self):
        start = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        current = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        bearing = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
        episode = [{"sensors": {"imu": {"rotation": start}}},
                   {"sensors": {"imu": {"rotation": current}, "state": {"position": [10, 4, -8]}}}]
        body = _body_displacement(episode, [1, 2, -3], bearing)
        np.testing.assert_allclose(body, [3, 2, 1])
        points = np.arange(1, 8)[:, None] * body
        world = _world_points(episode[-1], points)
        self.assertEqual(world.shape, (7, 3))
        np.testing.assert_allclose(world[[0, 6]], [[11, 6, -11], [17, 18, -29]])
        with self.assertRaises(ValueError):
            _world_points(episode[-1], points[:5])
        with self.assertRaises(ValueError):
            _body_displacement(episode, [float("nan"), 0, 0], bearing)

    def test_dino_depth_and_box_boundaries(self):
        depth = np.full((100, 200), 255, dtype=np.uint8)
        box = [45.9, 15.5, 165.9, 65.5]
        depth[40, 105] = 45  # int(45 / 2.55) = 17 m
        self.assertTrue(_close_detection([box], depth))
        self.assertFalse(_close_detection([[44, 15, 166, 65], [45, 14, 165, 66]], depth))
        self.assertFalse(_close_detection([], depth))
        depth[40, 105] = 46  # int(46 / 2.55) = 18 m
        self.assertFalse(_close_detection([box], depth))

    def test_missing_checkpoint_fails_before_inference(self):
        with self.assertRaisesRegex(FileNotFoundError, "model_5.pth"):
            TravelModels(Path(__file__).parent / "absent-weights")

    @unittest.skipUnless(os.getenv("AERODIVE_TRAVEL_WEIGHTS"), "set AERODIVE_TRAVEL_WEIGHTS for frozen models")
    def test_offline_frozen_inference(self):
        models = TravelModels(Path(os.environ["AERODIVE_TRAVEL_WEIGHTS"]))
        episode = [dict(sensors=dict(imu=dict(rotation=np.eye(3)), state=dict(position=[0, 0, 0])),
                        rgb=[np.zeros((256, 256, 3), np.uint8)] * 5,
                        rgb_record=[np.zeros((1024, 1024, 3), np.uint8)] * 2,
                        depth_record=[np.full((1024, 1024), 255, np.uint8)] * 2)]
        points = models.trajectory(episode, [4, 0, -1], np.eye(3))
        self.assertEqual(points.shape, (7, 3))
        self.assertTrue(np.isfinite(points).all())
        self.assertFalse(models.done(episode, "green tent"))
