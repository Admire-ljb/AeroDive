import json
from pathlib import Path
import queue
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from aerodive.profiles import TRAVEL, budget, run_folder
from aerodive.travel import load, score
from aerodive.travel_session import export_episode, prediction, transmit_observation


class TravelSessionTests(unittest.TestCase):
    def test_wire_allowlist_and_long_history(self):
        pipe = Mock()
        data = dict(prompt="Instruction: object", refined_prompt="object", stage="cruise",
                    history_waypoint=[i / 7 for i in range(600)], orientation=[0, 0, 0])
        transmit_observation(pipe, dict(data, reference="private", world_waypoints="private",
                                        rgb_record="private", target="private"), "c1")
        parts = [call.args[0] for call in pipe.append.call_args_list]
        self.assertGreater(len(parts), 1)
        wire = json.loads("".join(parts))
        self.assertEqual(wire, dict(data, command_id="c1", type="pyrua.result",
                                    status="SUCCESS", succeeded=True))

    def test_invalid_and_stale_actions_do_not_advance(self):
        feed = SimpleNamespace(pipe=Mock(loopback=False), mail=queue.Queue())
        for cid, frame, text in [("a", 1, "[1,0,0,1]"), ("b", 3, "stop()"),
                                 ("b", 3, "stop()"), ("c", 4, "[0,1,0,5]")]:
            feed.mail.put(dict(command_id=cid, frame=frame,
                               command={"type": "computer.text", "text": text}))
        cid, raw = prediction(feed, set(), time.monotonic()+2, 3)
        self.assertEqual(cid, "c")
        self.assertEqual(raw.tolist(), [0, 1, 0, 5])
        self.assertEqual(feed.pipe.event.call_count, 2)
        self.assertFalse(any(c.args[0]["succeeded"] for c in feed.pipe.event.call_args_list))

    def test_official_export_and_planned_oracle(self):
        self.assertEqual(budget(TRAVEL)[0], 200)
        self.assertEqual(run_folder(TRAVEL).name, "full-travel-mllm")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"object_description.json").write_text("{}")
            task = SimpleNamespace(folder=root, seq="ep", reference=[dict(position=[0,0,0]),
                                   dict(position=[65,0,0])], position=[65,0,0])
            states = [dict(position=[i,0,0]) for i in range(6)]
            episodes = [dict(sensors=dict(state=state, imu={})) for state in states]
            for i in (0, 5):
                episodes[i].update(rgb=[np.array([[[1,2,3]]], np.uint8)]*5,
                                   depth=[np.zeros((1,1), np.uint8)]*5)
            judge = SimpleNamespace(success=False, oracle=True)
            result = score(task, states, "early_stop", judge=judge)
            self.assertGreater(result["closest_m"], 20)
            self.assertTrue(result["oracle"])
            export_episode(root, task, episodes, result)
            folder = root/"predictions/oracle_ep"
            self.assertEqual(load(folder/"log/000001.json"), dict(frame=1, sensors=episodes[1]["sensors"]))
            self.assertEqual(len(list((folder/"log").iterdir())), 6)
            self.assertEqual(len(list((folder/"downcamera_depth").iterdir())), 2)
            with Image.open(folder/"frontcamera/000005.png") as image:
                self.assertEqual(image.getpixel((0,0)), (3,2,1))
