"""Parity with the pinned TravelUAV closed loop, without a simulator or GPU."""

from __future__ import annotations

import ast
from collections import deque
import json
import math
from types import SimpleNamespace
import unittest
import warnings

import numpy as np

from aerodive.travel import REPO
from aerodive.travel_assist import TravelJudge, object_description


def official_code():
    # Isolate upstream decision logic from CLI initialization and model loading.
    ns = dict(np=np, math=math, json=json, deque=deque, print=lambda *a: None,
              RGB_FOLDER=["front", "left", "right", "rear", "down"], DEPTH_FOLDER=range(5),
              args=SimpleNamespace(maxWaypoints=200,
                                   object_name_json_path=REPO / "data/meta/object_description.json"))
    for filename, names in [
            ("assist.py", {"Assist"}),
            ("closeloop_util.py", {"EvalBatchState", "target_distance_increasing_for_10frames"}),
            ("env_uav.py", {"AirVLNENV"})]:
        path = REPO / "src/vlnce_src" / filename
        tree = ast.parse(path.read_text(encoding="utf8"))
        tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
        if filename == "env_uav.py":
            tree.body = [node for node in tree.body[0].body if getattr(node, "name", None) == "makeActions"]
        if filename == "assist.py":
            # Never enter the upstream interactive debugger if a test fails.
            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler):
                    node.body = [ast.copy_location(ast.Raise(), node)]
        exec(compile(tree, str(path), "exec"), ns)
    return SimpleNamespace(**ns)


def observation(x, depth=65):
    return {"sensors": {"state": {"position": [x, 0., 0.]}},
            "depth": np.full((5, 256, 256), depth, dtype=np.uint8)}


def task(*points):
    return SimpleNamespace(asset="AASM_Tent_01", position=[0., 0., 0.],
                           reference=[{"position": point} for point in points])


class TravelAssistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.official = official_code()

    def setUp(self):
        self.assist = self.official.Assist(always_help=True, use_gt=True)
        self.first = observation(40)
        self.task = task([40., 0., 0.], [0., 0., 0.])
        self.judge = TravelJudge(self.task, self.first)
        batch = dict(object_position=self.task.position, trajectory=self.task.reference,
                     object={"asset_name": self.task.asset}, trajectory_dir="mock")
        self.sim = SimpleNamespace(oracle_success=False, SUCCESS_DISTANCE=20, step=0,
                                   trajectory=[], is_end=False)
        self.env = SimpleNamespace(batch=[batch], reset=lambda: [([self.first], False, False, False)],
                                   sim_states=[self.sim], machines_info=[{"open_scenes": [0]}],
                                   _get_current_state=lambda: None, update_measurements=lambda: None)
        self.state = self.official.EvalBatchState(1, [batch], self.env, self.assist)

    def step(self, current, planned=30, collision=False, detected=False):
        observations = [{} for _ in range(4)] + [current]
        world = np.array([[30., 0., 0.]] * 6 + [[planned, 0., 0.]])
        previous = self.state.episodes[0][-1]
        reason = self.judge.update(previous, observations, world, collision, detected)
        self.env.simulator_tool = SimpleNamespace(move_path_by_waypoints=lambda **kw: [
            [{"states": observations, "collision": collision}]])
        self.official.makeActions(self.env, [world])
        self.state.update_from_env_output([(observations, False, collision, self.sim.oracle_success)])
        self.state.predict_dones = [detected]
        self.state.update_metric()
        self.assertIs(self.judge.success, self.state.success[0])
        self.assertIs(self.judge.oracle, self.state.oracle_success[0])
        self.assertIs(self.judge.early_end, self.state.early_end[0])
        self.assertEqual(reason is not None, self.state.dones[0])
        return reason

    def test_caption(self):
        self.assertEqual(object_description(self.task), "green tent")
        self.assertEqual(object_description(self.task), self.state.object_infos[0])

    def test_assist_stages(self):
        self.assertEqual(self.judge.stage([self.first]), "take off")
        for leg, end_x, depth, expected in [
                ([7, 0, -4], 40, 55, "take off"), ([7, 0, -2], 40, 17, "take off"),
                ([7, 0, -2], 40, 18, "cruise"), ([8, 0, 9], 40, 55, "landing"),
                ([16, 0, 9], 40, 55, "cruise"), ([5, 0, 0], 9, 55, "landing"),
                ([1, 6, 0], 40, 55, "right"), ([1, -6, 0], 40, 55, "left")]:
            with self.subTest(leg=leg, depth=depth), warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)  # upstream np.cross on 2D vectors
                case = task([0, 0, 0], [3, 0, 0], leg, [end_x, 0, 0])
                episodes = [observation(-2)] + [{}] * 4 + [observation(0, depth)]
                stages = self.assist.get_assist_notice([episodes], [case.reference], [None], [case.position])
                stage = TravelJudge(case, episodes[0]).stage(episodes)
                self.assertEqual(stage, stages[0])
                self.assertEqual(stage, expected)

    def test_radius_thresholds(self):
        self.assertEqual(self.step(observation(20, 79), planned=20, detected=True), "stop")
        self.assertIs(self.judge.success, True)
        self.assertIs(self.judge.oracle, False)

    def test_early_detection_latches(self):
        self.assertIsNone(self.step(observation(30, 82), detected=True))
        self.assertIs(self.judge.early_end, True)
        self.assertIsNone(self.step(observation(22, 65), planned=19))
        self.assertEqual(self.step(observation(18, 82), detected=True), "early_stop")
        self.assertIs(self.judge.success, False)

    def test_collision_has_priority(self):
        self.assertEqual(self.step(observation(17), 11, collision=True, detected=True), "collision")
        self.assertIs(self.judge.oracle, True)

    def test_depth_difference_is_uint8_and_last_camera_only(self):
        self.assertIsNone(self.step(observation(36, 66)))  # 65 - 66 wraps to 255
        new = observation(32, 20)
        new["depth"][-1].fill(64)
        self.assertEqual(self.step(new), "collision")

    def test_obstacle_in_another_view(self):
        new = observation(36, 79)
        new["depth"][1, :26] = 1
        self.assertEqual(self.step(new), "collision")

    def test_ten_non_decreasing_distances_include_initial(self):
        for x in range(41, 49):
            self.assertIsNone(self.step(observation(x, 60 if x % 2 else 70)))
        self.assertEqual(self.step(observation(49, 60)), "diverging")


if __name__ == "__main__":
    unittest.main()
