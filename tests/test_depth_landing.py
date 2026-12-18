import json
import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from aerodive.depth_landing import clearance, descend, read_clearance, verified_hover
from aerodive.profiles import DEPTH, LANDING_V2, evaluation_rows, run_folder
from aerodive.sim import vec
from aerodive.skydive_only import landing_loopback_text
from scripts.compare_landing import trace


def image(a, deg=-90):
    pitch = math.radians(deg)/2
    return dict(width=256, height=256, image_data_float=a,
                camera_orientation=vec([0, math.sin(pitch), 0, math.cos(pitch)]))


def sample(pos):
    return {"sensors": {"state": {"position": list(pos), "linear_velocity":[0,0,0]}}}


class DepthTests(unittest.TestCase):
    def test_stale_image_after_reset_is_not_used(self):
        sim = self.make_sim()
        sim.last_sensors = self.episodes[-1]["sensors"]
        sim.rpc = Mock(return_value=[dict(image(np.full((256,256), 12.)), camera_position=vec([0,0,0]))])
        self.assertIsNone(read_clearance(sim))

    def test_projection_handles_tilt_and_invalid_centre(self):
        data = np.full((256,256), 24.)
        data[124:132,124:132] = 1.
        self.assertAlmostEqual(clearance(image(data)), 1., places=2)
        self.assertAlmostEqual(clearance(image(data,-70)), 24., delta=.1)
        self.assertIsNone(clearance(image(data,0)))
        data[128,128] = np.nan
        self.assertIsNone(clearance(image(data)))
        self.assertIsNone(clearance(image([])))
        self.assertIsNone(clearance(image(np.zeros((256,256)))))

    def make_sim(self):
        self.pos = [21, 14, -35]
        self.episodes = [sample(self.pos)]
        self.decision = json.loads(landing_loopback_text(3, 4))
        def follow(path, *, descent):
            self.assertTrue(descent)
            self.pos = path[4]
            return [sample(p) for p in path[:5]], False
        return SimpleNamespace(collision=False, follow=Mock(side_effect=follow),
                               hold=Mock(side_effect=lambda: (sample(self.pos), True)))

    def test_one_request_descends_multiple_segments_without_target(self):
        sim = self.make_sim()
        with patch("aerodive.depth_landing.read_clearance", side_effect=lambda s:-self.pos[2]):
            reason, record = descend(sim, self.episodes, self.decision, 200)
        self.assertIsNone(reason)
        self.assertEqual(sim.follow.call_count, 7)
        self.assertEqual(record["state_samples"], 36)
        self.assertEqual(record["controller"]["outcome"], "hover")
        self.assertEqual(self.pos, [21,14,-4])
        self.assertEqual(len(record["world_waypoints"]), 49)
        sim.hold.assert_called_once()
        stats = trace([o["sensors"]["state"]["position"] for o in self.episodes],
                      [record, dict(predict_done=True)], [21,14,0])
        self.assertEqual(stats["depth_segments"], 7)
        self.assertEqual(stats["depth_hovers"], 1)
        self.assertEqual(stats["landing_net_down_m"], 31)
        self.assertEqual(stats["final_m"], 4)

    def test_no_blind_descent_or_motion_at_low_clearance(self):
        for height in (None,1.0,3.9):
            sim = self.make_sim()
            with patch("aerodive.depth_landing.read_clearance",return_value=height):
                _, record = descend(sim, self.episodes, self.decision, 200)
            sim.follow.assert_not_called()
            sim.hold.assert_not_called()
            self.assertEqual(record["state_samples"], 0)
            self.assertEqual(record["world_waypoints"], [])
            self.assertEqual(record["controller"]["outcome"]=="hover", height==3.9)

    def test_one_direct_request_flies_to_final_height(self):
        for height in (5.7, 17.7, 35.36, 64.3):
            sim = self.make_sim()
            self.pos[2] = -height
            self.episodes = [sample(self.pos)]
            with patch("aerodive.depth_landing.read_clearance", side_effect=lambda s: -self.pos[2]):
                reason, event = descend(sim, self.episodes, self.decision, 200, direct=True)
            control = event["controller"]
            self.assertIsNone(reason)
            self.assertTrue(verified_hover(control))
            self.assertAlmostEqual(control["final_m"], 4)
            self.assertAlmostEqual(control["down_m"], height-4)
            self.assertEqual(control["mode"], "direct")
            self.assertEqual(len(control["segments"]), math.ceil((height-4)/5))
            sim.hold.assert_called_once()

    def test_direct_corrects_high_hover_within_one_request(self):
        sim = self.make_sim()
        self.pos[2] = -9.
        self.episodes = [sample(self.pos)]
        def hold():
            if sim.hold.call_count == 1:
                self.pos[2] = -5.6
            return sample(self.pos), True
        sim.hold.side_effect = hold
        with patch("aerodive.depth_landing.read_clearance", side_effect=lambda s: -self.pos[2]):
            _, event = descend(sim, self.episodes, self.decision, 200, direct=True)
        self.assertTrue(verified_hover(event["controller"]))
        self.assertEqual(sim.follow.call_count, 2)
        self.assertEqual(sim.hold.call_count, 2)
        self.assertEqual(event["state_samples"], 12)
        self.assertAlmostEqual(event["controller"]["final_m"], 4)

    def test_direct_never_accepts_high_unsteady_or_drifting_hold(self):
        for height, speed, dx, why in [(6,0,0,"segment_limit"), (4,.8,0,"unsettled"),
                                       (4,0,2,"lateral_drift"), (2,0,0,"low_clearance")]:
            sim = self.make_sim()
            result = sample([21+dx,14,-height])
            result["sensors"]["state"]["linear_velocity"] = [0,0,speed]
            sim.hold.side_effect = lambda: (result, True)
            with patch("aerodive.depth_landing.read_clearance", side_effect=[9.,4.,height]):
                _, event = descend(sim,self.episodes,self.decision,1,direct=True)
            self.assertFalse(verified_hover(event["controller"]))
            self.assertEqual(event["controller"]["outcome"],why)
            sim.follow.assert_called_once()


    def test_depth_jump_and_budget_both_interrupt(self):
        for remaining, second, result in [(20,20,"surface_changed"),(1,30,"segment_limit")]:
            sim = self.make_sim()
            with patch("aerodive.depth_landing.read_clearance", side_effect=[35,second,second]):
                _, record = descend(sim,self.episodes,self.decision,remaining)
            sim.follow.assert_called_once()
            self.assertEqual(record["controller"]["outcome"],result)

    def test_collision_immediately_ends(self):
        sim = self.make_sim()
        sim.collision = True
        sim.follow.side_effect = lambda path, **kw: ([sample(p) for p in path[:5]], True)
        with patch("aerodive.depth_landing.read_clearance",return_value=24):
            reason, record = descend(sim,self.episodes,self.decision,200)
        self.assertEqual(reason, "collision")
        sim.hold.assert_not_called()
        self.assertEqual(record["state_samples"],5)

    def test_aborted_path_does_not_unpause_to_hover(self):
        for end, why in [([21.5,14,-34.99],"stalled"), ([23,14,-33.3],"lateral_drift")]:
            sim = self.make_sim()
            sim.follow.side_effect = lambda *a, **kw: ([sample(end) for _ in range(5)], False)
            with patch("aerodive.depth_landing.read_clearance", side_effect=[5.7,4.0]):
                _, record = descend(sim,self.episodes,self.decision,200)
            self.assertEqual(record["controller"]["outcome"],why)
            self.assertFalse(record["controller"]["settled"])
            sim.hold.assert_not_called()

    def test_same_five_cases_separate_scores(self):
        rows = [dict(id=f"{s}-{i}", scene="TropicalIsland", split=s, offset=i)
                for s in ("seen", "unseen") for i in range(10)]
        self.assertEqual(evaluation_rows(DEPTH, rows),evaluation_rows(LANDING_V2,rows))
        self.assertEqual(len(evaluation_rows(DEPTH,rows)),5)
        self.assertNotEqual(run_folder(DEPTH),run_folder(LANDING_V2))
