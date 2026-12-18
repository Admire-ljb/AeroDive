import json
import queue
import time
from contextlib import nullcontext
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from aerodive.skydive_only import (PublicFrame, apply_decision, loopback_text, parse_decision,
                                   landing_loopback_text, LANDING_CONTEXT)
from aerodive.travel_session import interact, prediction, transmit_observation
from aerodive.profiles import SOLO, LANDING, VERIFY, DIRECT, REACQUIRE, REACQUIRE_MAPS, CONTEXT_MAPS, SEARCH_MAPS
from scripts.compare_landing import trace


def sample(position):
    return dict(sensors=dict(state=dict(position=position, orientation=[0, 0, 0, 1])),
                instruction="At a yaw angle of 90.0 degrees from you. A white tent.", rgb=[])


class SoloTests(unittest.TestCase):
    def direct_trial(self, choices, invalid_depth=False, profile=DIRECT):
        from aerodive.skydive_only import DIRECT_CONTEXT, REACQUIRE_CONTEXT, SCENE_CONTEXT, SEARCH_CONTEXT
        args = SimpleNamespace(profile=profile,policy="skydive",turns=200,seconds=7200)
        down = json.loads(landing_loopback_text(3,4))
        move = json.loads(loopback_text(1,4))
        commands = {"land":down, "move":move, "stop":dict(predict_done=True)}
        sim = Mock(collision=False)
        ep = [sample([0,0,-30])]
        ep[0]["sensors"]["state"]["linear_velocity"] = [0,0,0]
        def follow(path, **kwargs):
            return [sample(list(point)) for point in path[:5]], False
        sim.follow.side_effect = follow
        def hold():
            result = sample(ep[-1]["sensors"]["state"]["position"])
            result["sensors"]["state"]["linear_velocity"] = [0,0,0]
            return result, True
        sim.hold.side_effect = hold
        feed = Mock()
        answers = [(feed,str(i),dict(commands[action],step=i),i,0)
                   for i,action in enumerate(choices,1)]
        depth = lambda s: None if invalid_depth else -ep[-1]["sensors"]["state"]["position"][2]
        with tempfile.TemporaryDirectory() as tmp, patch("aerodive.travel_session.mosaic"), \
                patch("aerodive.travel_session.decision_link",return_value=nullcontext(Mock(side_effect=answers))), \
                patch("aerodive.travel_session.score",return_value=dict(success=False,oracle=False)), \
                patch("aerodive.depth_landing.read_clearance",side_effect=depth):
            root = Path(tmp)
            interact(SimpleNamespace(position=[125,0,0]),root,sim,ep,None,args)
            context = REACQUIRE_CONTEXT if profile in (REACQUIRE, REACQUIRE_MAPS) else DIRECT_CONTEXT
            if profile == CONTEXT_MAPS:
                context = SCENE_CONTEXT
            if profile == SEARCH_MAPS:
                context = SEARCH_CONTEXT
            self.assertEqual(json.loads((root/"session.json").read_text())["context"], context)
            self.assertNotIn("probe", context.lower())
            events = [json.loads(row) for row in (root/"events.jsonl").read_text().splitlines()]
        return sim, events

    def test_map_prompt_changes_only_text_for_the_same_decisions(self):
        for script, invalid in [(["move","land","stop"],False), (["stop","stop"],False),
                                (["land","stop","stop"],True), (["land","move","stop","stop"],False)]:
            traces = [self.direct_trial(script,invalid,p)[1]
                      for p in (REACQUIRE_MAPS, CONTEXT_MAPS, SEARCH_MAPS)]
            self.assertEqual(len(set(map(len,traces))),1)
            for events in zip(*traces):
                hints = [e["observation"].pop("refined_prompt") for e in events]
                self.assertEqual(len(set(hints)),3)
                for e in events:
                    e.pop("elapsed_s")
                self.assertEqual(events[0],events[1])
                self.assertEqual(events[0],events[2])
        _, events = self.direct_trial(["move","land","stop"],profile=CONTEXT_MAPS)
        for hint, e in zip(["clearance","flanks","landmarks"],events):
            self.assertIn(hint,e["observation"]["refined_prompt"])

    def test_search_prompt_uses_public_history_and_same_full_descent(self):
        from aerodive.skydive_only import SEARCH_CONTEXT, _DEPTH_REQUEST
        for term in ("history_waypoint", "cruising Z", "landmark", _DEPTH_REQUEST):
            self.assertIn(term, SEARCH_CONTEXT)
        _, events = self.direct_trial(["move","land","stop"],profile=SEARCH_MAPS)
        for hint, e in zip(["level route","XY repeats","landmark relation"],events):
            self.assertIn(hint,e["observation"]["refined_prompt"])
        self.assertEqual(events[1]["controller"]["outcome"],"hover")
        self.assertEqual(events[2]["termination"],"stop")

    def test_reacquire_is_prompt_only_during_flight(self):
        _, old = self.direct_trial(["move","land","stop"])
        _, new = self.direct_trial(["move","land","stop"], profile=REACQUIRE)
        _, maps = self.direct_trial(["move","land","stop"], profile=REACQUIRE_MAPS)
        for a, b in zip(new, maps):
            self.assertEqual(a["observation"], b["observation"])
            self.assertEqual(a.get("controller"), b.get("controller"))
            self.assertEqual(a["termination"], b["termination"])
        for a, b in zip(old, new):
            x, y = a["observation"].copy(), b["observation"].copy()
            x.pop("refined_prompt")
            y.pop("refined_prompt")
            self.assertEqual(x, y)
        self.assertIn("before takeoff",new[0]["observation"]["refined_prompt"])
        self.assertIn("REAR",new[1]["observation"]["refined_prompt"])
        self.assertEqual(old[1]["controller"],new[1]["controller"])
        self.assertEqual(old[2]["observation"],new[2]["observation"])
        self.assertEqual(new[2]["termination"],"stop")
        _, stopped = self.direct_trial(["stop","stop"], profile=REACQUIRE)
        self.assertEqual(stopped[-1]["termination"],"incomplete_descent")

    def test_direct_one_landing_then_stop(self):
        sim, (land, stop) = self.direct_trial(["land","stop"])
        self.assertEqual(land["controller"]["mode"],"direct")
        self.assertEqual(land["controller"]["outcome"],"hover")
        self.assertIn("Verified hover",stop["observation"]["refined_prompt"])
        self.assertAlmostEqual(stop["observation"]["history_waypoint"][-1],26.)
        self.assertEqual(stop["termination"],"stop")
        sim.hold.assert_called_once()

    def test_direct_rejects_stop_before_landing_and_allows_correction(self):
        sim, events = self.direct_trial(["stop","land","stop"])
        self.assertTrue(events[0]["stop_rejected"])
        self.assertIn("Stop deferred",events[1]["observation"]["refined_prompt"])
        self.assertEqual(events[-1]["termination"],"stop")
        sim.hold.assert_called_once()

    def test_repeated_stop_cannot_bypass_missing_failed_or_stale_hover(self):
        for prefix, invalid in [([],False),(["land"],True),(["land","move"],False)]:
            sim, events = self.direct_trial(prefix+["stop","stop"],invalid)
            self.assertTrue(events[-2]["stop_rejected"])
            self.assertEqual(events[-1]["termination"],"incomplete_descent")
            if not prefix or invalid:
                sim.follow.assert_not_called()


    def test_verification_is_text_only_and_keeps_the_depth_controller(self):
        from aerodive.skydive_only import VERIFY_CONTEXT, landing_observation
        initial = sample([0,0,0])
        basis = PublicFrame(initial)
        data = basis.observation([initial], "take off")
        for pending, control, expected in [
                (False, None, "object itself"), (True, None, "same view"),
                (False, dict(outcome="hover", final_m=4.321), "recognizable match"),
                (False, dict(outcome="stalled"), "interrupted")]:
            obs = landing_observation(basis,[initial],"take off",pending,
                                      verify=True,depth=True,controller=control)
            self.assertIn(expected, obs["refined_prompt"])
            self.assertNotIn("4.321", str(obs))
            self.assertEqual(dict(obs,refined_prompt=data["refined_prompt"]),data)
        sim = Mock(collision=False)
        feed = Mock()
        args = SimpleNamespace(profile=VERIFY, policy="skydive", turns=200, seconds=7200)
        decision = dict(json.loads(landing_loopback_text(3,4)),step=1)
        responses = [(feed,"1",decision,1,0),(feed,"2",dict(step=2,predict_done=True),2,0)]
        with tempfile.TemporaryDirectory() as tmp, patch("aerodive.travel_session.mosaic"), \
                patch("aerodive.travel_session.decision_link",return_value=nullcontext(Mock(side_effect=responses))), \
                patch("aerodive.travel_session.score",return_value=dict(success=False,oracle=False)), \
                patch("aerodive.depth_landing.read_clearance",return_value=4.0):
            root = Path(tmp)
            initial["sensors"]["state"]["linear_velocity"] = [0,0,0]
            interact(SimpleNamespace(position=[125,0,0]),root,sim,[initial],None,args)
            self.assertEqual(json.loads((root/"session.json").read_text())["context"], VERIFY_CONTEXT)
            a,b = [json.loads(row) for row in (root/"events.jsonl").read_text().splitlines()]
            self.assertEqual(a["controller"]["outcome"],"hover")
            self.assertIn("recognizable match",b["observation"]["refined_prompt"])
            self.assertEqual(b["termination"],"stop")
            sim.follow.assert_not_called()

    def test_v2_rejects_climb_and_level_landing_then_accepts_explicit_replan(self):
        feed = SimpleNamespace(mail=queue.Queue(), pipe=Mock(loopback=False))
        down = json.loads(landing_loopback_text(3, 4))
        up = dict(json.loads(loopback_text(3,4)), stage="landing")
        flat = dict(down, waypoint=[1,0,0,5], trajectory=[[i,0,0] for i in range(1,8)])
        for i, decision in enumerate([up, flat, down]):
            feed.mail.put(dict(command_id=str(i), frame=7,
                               command=dict(type="computer.text", text=json.dumps(decision))))
        reply = prediction(feed, set(), time.monotonic()+3, 7, step=3, check_descent=True)
        self.assertEqual(reply, ("2", down))
        self.assertEqual(feed.pipe.event.call_count, 2)
        self.assertTrue(all(not c.args[0]["succeeded"] for c in feed.pipe.event.call_args_list))
        # A climb is still available when the pilot explicitly chooses it.
        up["stage"] = "take off"
        feed.mail.put(dict(command_id="3", frame=7,
                           command=dict(type="computer.text", text=json.dumps(up))))
        self.assertEqual(prediction(feed,set(),time.monotonic()+3,7,step=3,check_descent=True),("3",up))

    def landing_trial(self, decisions):
        args = SimpleNamespace(profile=LANDING, policy="skydive", turns=200, seconds=7200)
        sim = Mock()
        sim.follow.side_effect = [([sample([0,0,-5])], False), ([sample([0,0,-2.5])], False)]
        feed = Mock()
        responses = [(feed, str(i), decision, i, 0) for i, decision in enumerate(decisions)]
        with tempfile.TemporaryDirectory() as tmp, \
                patch("aerodive.travel_session.mosaic"), \
                patch("aerodive.travel_session.decision_link", return_value=nullcontext(Mock(side_effect=responses))), \
                patch("aerodive.travel_session.score", return_value=dict(success=False, oracle=False)):
            root = Path(tmp)
            interact(SimpleNamespace(position=[125,0,0]), root, sim, [sample([0,0,0])], None, args)
            self.assertEqual(json.loads((root/"session.json").read_text())["context"], LANDING_CONTEXT)
            events = [json.loads(row) for row in (root/"events.jsonl").read_text().splitlines()]
        return sim, events

    def test_landing_review_can_confirm_without_inventing_motion(self):
        sim, events = self.landing_trial([dict(step=i, predict_done=True) for i in [1,2]])
        self.assertEqual([e["termination"] for e in events], [None, "stop"])
        self.assertTrue(events[0]["stop_pending"])
        self.assertTrue(events[1]["reviewed_stop"])
        sim.follow.assert_not_called()

    def test_landing_review_executes_only_model_descent_then_stops(self):
        decisions = [parse_decision(landing_loopback_text(i,4),i) for i in range(1,5)]
        sim, events = self.landing_trial(decisions)
        self.assertEqual(sim.follow.call_count, 2)
        first, pending, approach, stop = events
        self.assertTrue(pending["stop_pending"])
        self.assertTrue(approach["reviewed_stop"])
        self.assertIn("Stationary check", approach["observation"]["refined_prompt"])
        for key in ("history_waypoint","orientation","stage","prompt"):
            self.assertEqual(pending["observation"][key], approach["observation"][key])
        self.assertEqual(approach["stage"], "landing")
        self.assertEqual(stop["observation"]["stage"], "landing")
        self.assertEqual(stop["termination"], "stop")
        np.testing.assert_allclose(sim.follow.call_args.args[0][:,2], [-4.5,-4,-3.5,-3,-2.5,-2,-1.5])
        points = [[0, 0, -i] for i in range(6)] + [[0, 0, -5+i/2] for i in range(1,6)]
        stats = trace(points, events, [0, 0, 15])
        self.assertEqual(stats["reviews"], 1)
        self.assertEqual(stats["landing_descents"], 1)
        self.assertEqual(stats["landing_climbs"], 0)
        self.assertEqual(stats["landing_negative_z_commands"], 0)
        self.assertEqual(stats["landing_net_down_m"], 2.5)
        self.assertEqual(stats["final_m"], 17.5)

    def test_chart_separates_actual_climbs_from_landing_label(self):
        up = json.loads(loopback_text(1,2))
        up["stage"] = "landing"
        points = [[0, 0, -i] for i in range(6)]
        stats = trace(points, [up], [0,0,5])
        self.assertEqual(stats["landing_moves"], 1)
        self.assertEqual(stats["landing_climbs"], 1)
        self.assertEqual(stats["landing_negative_z_commands"], 1)
        self.assertEqual(stats["landing_descents"], 0)
        self.assertEqual(stats["landing_net_down_m"], -5)

    def test_disconnect_after_motion_resumes_same_observation_without_flying_twice(self):
        initial, after = sample([0, 0, 0]), sample([0, 0, -5])
        args = SimpleNamespace(profile=SOLO, policy="skydive", turns=200, seconds=7200)
        sim = Mock()
        sim.follow.return_value = ([after], False)
        first, second = Mock(), Mock()
        first.wait_encoded.return_value = second.wait_encoded.return_value = 1
        move = json.loads(loopback_text(1, 2))
        stop = json.loads(loopback_text(2, 2))
        with tempfile.TemporaryDirectory() as tmp, \
                patch("aerodive.travel_session.mosaic"), \
                patch("aerodive.travel_session._channel", side_effect=[nullcontext(first), nullcontext(second)]), \
                patch("aerodive.travel_session.prediction", side_effect=[("a", move), EOFError(), ("a", stop)]), \
                patch("aerodive.travel_session.score", return_value=dict(success=True, oracle=True)):
            root = Path(tmp)
            interact(None, root, sim, [initial], None, args)
            logs = [json.loads(row) for row in (root/"events.jsonl").read_text().splitlines()]
            self.assertEqual([(row["step"], row["segment"]) for row in logs], [(1, 0), (2, 1)])
            self.assertEqual(logs[-1]["termination"], "stop")
            self.assertEqual(json.loads((root/"reconnect-1.json").read_text())["step"], 2)
            sim.follow.assert_called_once()
            resent = json.loads(second.pipe.append.call_args_list[0].args[0])
            self.assertEqual(resent, dict(logs[-1]["observation"], step=2))
            self.assertEqual(resent["history_waypoint"], [0, 0, 0, 0, 0, -5])

    def test_relative_history_and_world_are_inverse_without_a_task(self):
        first, now = sample([123, 350, -10]), sample([121, 355, -13])
        axes = PublicFrame(first)
        obs = axes.observation([first, now], "left")
        self.assertEqual(obs["stage"], "left")
        np.testing.assert_allclose(obs["history_waypoint"], [0, 0, 0, -2, 5, -3])
        np.testing.assert_allclose(axes.world(first, [[-2, 5, -3]]), [[121, 355, -13]])
        shifted = [sample([0, 0, 0]), sample([-2, 5, -3])]
        self.assertEqual(obs, PublicFrame(shifted[0]).observation(shifted, "left"))
        pipe = Mock()
        transmit_observation(pipe, {**obs, "reference": "hidden", "target": "hidden"}, step=2)
        self.assertEqual(json.loads(pipe.append.call_args.args[0]), dict(obs, step=2))

    def test_stop_returns_immediately_even_at_the_start(self):
        first = sample([0, 0, 0])
        episodes = [first]
        sim = Mock()
        decision = parse_decision('{"step":1,"predict_done":true}', 1)
        result, record = apply_decision(sim, episodes, PublicFrame(first), decision)
        self.assertEqual(result, "stop")
        self.assertEqual(record, {"predict_done": True})
        self.assertEqual(episodes, [first])
        sim.follow.assert_not_called()

    def test_no_trajectory_completion_or_repair(self):
        first = sample([50, 60, -10])
        command = json.loads(loopback_text(1, 2))
        command["waypoint"] = [1, 0, 0, 5]
        command["trajectory"] = [[i, i*i/10, -.3*i] for i in range(1, 8)]
        sim = Mock()
        sim.follow.return_value = ([sample([49, 64, -11])]*5, False)
        episodes = [first]
        reason, log = apply_decision(sim, episodes, PublicFrame(first), parse_decision(json.dumps(command), 1))
        self.assertIsNone(reason)
        self.assertEqual(len(episodes), 6)
        self.assertGreater(log["fifth_point_error_m"], 0)
        np.testing.assert_allclose(sim.follow.call_args.args[0],
                                   [[50+i, 60+i*i/10, -10-.3*i] for i in range(1,8)])

    def test_only_launch_yaw_rotates_path(self):
        first = sample([3, 1, -5])
        first["sensors"]["state"]["orientation"] = [0,0,.5**.5,.5**.5]
        path = [[0, 5, -2]]
        for instruction in ["yaw angle of 90 degrees", "yaw angle of -130 degrees", "no angle"]:
            first["instruction"] = instruction
            point = PublicFrame(first).world(first, path)
            np.testing.assert_allclose(point, [[-2, 1, -7]])

    def test_invalid_or_stale_responses_are_not_flight_decisions(self):
        valid = json.loads(loopback_text(1, 2))
        for changes in ({"step": 2}, {"step": True}, {"predict_done": 1}, {"predict_done": True},
                        {"waypoint": [1,2,3]}, {"stage": "hidden"},
                        {"trajectory": [[0,1,2]]*6}, {"trajectory": [[0, True, 2]]*7},
                        {"trajectory": [[0, float("inf"), 2]]*7}):
            with self.assertRaises(ValueError):
                parse_decision(json.dumps({**valid, **changes}), 1)
        for bad in ("stop()", "[1,0,0,5]", '{"step":1,"predict_done":false,"predict_done":true}'):
            with self.assertRaises(ValueError):
                parse_decision(bad, 1)
