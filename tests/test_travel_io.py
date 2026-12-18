"""Check TravelUAV input parity without importing the upstream GPU model."""

from __future__ import annotations

import ast
import copy
import json
import math
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from aerodive.travel import REPO
from aerodive.travel_io import displacement, mosaic, parse_waypoint, prepare


TASK = ("The target is at a yaw angle of 90.0 degrees from you. A green tent. "
        "Please control the drone and find the target.")


def observation(position, yaw=0., rgb=True):
    c, s = math.cos(yaw), math.sin(yaw)
    imu = dict(rotation=[[c, -s, 0], [s, c, 0], [0, 0, 1]])
    state = dict(position=position, orientation=[0, 0, math.sin(yaw/2), math.cos(yaw/2)])
    row = dict(sensors=dict(state=state, imu=imu))
    if rgb:
        row.update(instruction=TASK, rgb=[np.zeros((2, 2, 3), dtype=np.uint8)] * 5)
    return row


def upstream_inputs(episodes, target, stage):
    # Run just the pinned data preparation functions. Stub the GPU image encoder and
    # tokenization after capturing the exact string and unembedded feature vectors.
    path = REPO / "src/model_wrapper/utils/travel_util.py"
    tree = ast.parse(path.read_text(encoding="utf8"))
    keep = {"rotation_matrix_from_vector", "transform_point", "to_eularian_angles",
            "project_this_state2target_state_axis", "preprocess_multimodal", "prepare_data_to_inputs"}
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in keep]

    def capture(sources, *args, **kwargs):
        return {"input_ids": [None], "labels": [None], "prompt": sources[0][0]["value"]}

    namespace = dict(np=np, math=math, copy=copy, DEFAULT_IMAGE_TOKEN="<image>",
                     conversation_lib=SimpleNamespace(default_conversation=SimpleNamespace(version="imgsp_uav")),
                     torch=SimpleNamespace(tensor=lambda x: SimpleNamespace(view=np.asarray(x).reshape)),
                     euler_to_rotation_matrix=lambda _: np.eye(3),  # only orientation is used here
                     preprocess=capture)
    exec(compile(tree, str(path), "exec"), namespace)
    processor = SimpleNamespace(preprocess=lambda *a, **k: {"pixel_values": None})
    options = SimpleNamespace(input_prompt=None, refine_prompt=True, mm_use_im_start_end=False)
    return namespace["prepare_data_to_inputs"](episodes, None, processor, options, np.array(target), stage)


class TravelIOTests(unittest.TestCase):
    def test_upstream_parity(self):
        first = observation([82, 13, -22], math.pi/2)
        hidden = observation([97, -750, 13], rgb=False)
        last = observation([74, 6, -24], -.45)
        target = [-320, -7, 44]
        for rows, stage in [([first], None), ([first, hidden, last], "right"),
                            ([first] + [hidden]*19 + [last], None)]:
            with self.subTest(n=len(rows)):
                payload, rotation = prepare(rows, target, stage)
                expected, expected_rotation = upstream_inputs(rows, target, stage)
                self.assertEqual(payload["prompt"], expected["prompt"])
                for key in ("history_waypoint", "orientation"):
                    np.testing.assert_allclose(payload[key], expected[key], atol=1e-10)
                np.testing.assert_allclose(rotation, expected_rotation, atol=1e-10)

    def test_initial_prompt_and_frame(self):
        initial = observation([3400, 3200, -710])
        payload, rotation = prepare([initial], [3400, 3225, -120])
        self.assertEqual(payload["prompt"],
                         "Stage:take off\n\nPrevious displacement:0.0,0.0,-1.0"
                         "\n\nCurrent position:0.0,0.0,0.0\n\nCurrent image:<image>\n\nInstruction:" + TASK)
        self.assertEqual(payload["refined_prompt"],
                         "Please pay attention to the obstacles in images and approach the object described below: A green tent.")
        np.testing.assert_allclose(rotation, [[0,-1,0], [1,0,0], [0,0,1]])
        later = observation([3397, 3204, -710])
        data, _ = prepare([initial, later], [3400, 3225, -120], "landing")
        self.assertIn("Previous displacement:0.8,0.6,0.0", data["prompt"])
        self.assertEqual(data["history_waypoint"], [0., 0., 0., 4., 3., 0.])
        self.assertEqual(data, prepare([initial, later], [3400, 3650, 175], "landing")[0])
        self.assertEqual(set(data), {"stage", "prompt", "refined_prompt", "history_waypoint", "orientation"})
        json.dumps(data, allow_nan=False)
        with self.assertRaises(ValueError):
            prepare([initial], [3400, 3200, -7])

    def test_mosaic_order_and_resize(self):
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (220, 128, 2), (255, 255, 255)]
        images = [Image.new("RGB", (256, 256), c) for c in colors]
        images[0].paste((0, 255, 255), (0, 0, 14, 32))
        result = mosaic(np.stack(images))
        self.assertEqual((result.mode, result.size), ("RGB", (1280, 720)))
        centers = [(280, 180), (640, 180), (1000, 180), (460, 540), (820, 540)]
        self.assertEqual([result.getpixel(xy) for xy in centers], colors)
        config = REPO / "Model/LLaMA-UAV/llamavid/processor/clip-patch14-224/preprocessor_config.json"
        cfg = json.loads(config.read_text(encoding="utf8"))
        expected = images[0].resize((cfg["size"],)*2, cfg["resample"]).resize((352, 352), Image.Resampling.BICUBIC)
        self.assertEqual(result.crop((104, 4, 456, 356)).tobytes(), expected.tobytes())
        with self.assertRaises(ValueError):
            mosaic(images[:4])
        with self.assertRaises(ValueError):
            mosaic(images[:4] + [Image.new("L", (256, 256))])

    def test_waypoint(self):
        raw = parse_waypoint(" \n[3, 4.0, 0, -1e1]\n")
        self.assertEqual(raw.shape, (4,))
        np.testing.assert_allclose(displacement(raw), np.array([-30, -40, 0]) / (5 + 1e-6))
        np.testing.assert_array_equal(displacement([0,0,0,5]), [0,0,0])
        for bad in [None, [1,2,3,4], "move(1,2,3)", "[1,2,3]", "[1,2,3,4,5]", "[[1],2,3,4]",
                    "[NaN,2,3,4]", "[true,2,3,4]", "[1e500,2,3,4]", "[1,2,3,4] stop()",
                    '[1,2,"3",4]', "[1,2,3,4] [5,6,7,8]", "[1,2,3,4,]"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_waypoint(bad)


if __name__ == "__main__":
    unittest.main()
