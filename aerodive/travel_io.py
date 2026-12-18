"""TravelUAV's MLLM observation and waypoint interface for a single Skydive stream."""

import json
import math

import numpy as np
from PIL import Image


def _attitude(quaternion):
    """Match travel_util.to_eularian_angles, including its pitch/roll/yaw order."""
    x, y, z, w = quaternion
    return np.array([
        math.asin(max(-1., min(1., 2 * (w*y - z*x)))),
        math.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y)),
        math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)),
    ])


def _triple(values):
    return ",".join(str(round(x, 1)) for x in values)


def prepare(episodes, target_point, stage=None):
    """Return JSON fields for Skydive and the local frame rotation for the trajectory model.

    Use the same image-bearing history samples and target-aligned horizontal basis as
    src/model_wrapper/utils/travel_util.py. Only the relative fields cross the wire.
    """
    first, last = episodes[0]["sensors"], episodes[-1]["sensors"]
    origin = np.asarray(first["state"]["position"], dtype=float)
    world_to_initial = np.asarray(first["imu"]["rotation"], dtype=float).T
    x, y, _ = world_to_initial @ (np.asarray(target_point) - origin)
    along = np.array([x, y, 0.])
    norm = np.linalg.norm(along)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("undefined horizontal target bearing")
    along /= norm
    right = np.array([-along[1], along[0], 0.])
    right /= np.linalg.norm(right)
    rotation = np.column_stack((along, right, [0., 0., 1.]))
    return relative_inputs(episodes, world_to_initial, rotation, stage), rotation


def relative_inputs(episodes, world_to_initial, rotation, stage):
    first, last = episodes[0]["sensors"], episodes[-1]["sensors"]
    origin = np.asarray(first["state"]["position"], dtype=float)
    samples = [world_to_initial @ (item["sensors"]["state"]["position"] - origin)
               for item in episodes if "rgb" in item]
    if not samples:
        raise ValueError("no RGB observation in episode")
    history = np.asarray(samples) @ rotation
    previous = history[-1] - history[-2] if len(history) > 1 else np.array([0., 0., -4.5])
    previous = previous / (np.linalg.norm(previous) + 1e-8)
    orientation = _attitude(last["state"]["orientation"]) - _attitude(first["state"]["orientation"])

    if stage is None:
        stage = "cruise" if len(episodes) > 20 else "take off"
    instruction = episodes[-1]["instruction"].replace("<image>", "").strip()
    prompt = (f"Stage:{stage}\n\nPrevious displacement:{_triple(previous)}"
              f"\n\nCurrent position:{_triple(history[-1])}\n\nCurrent image:<image>"
              f"\n\nInstruction:{instruction}")
    description = instruction.replace("\n", "").split("degrees from you.")[-1]
    description = description.replace("Please control the drone and find the target.", "").strip()
    payload = dict(stage=stage, prompt=prompt,
                   refined_prompt="Please pay attention to the obstacles in images and approach the object described below: " + description,
                   history_waypoint=history.ravel().tolist(), orientation=orientation.tolist())
    return payload


def mosaic(rgb):
    """Top row front, left, right. Centered lower row rear, down. All views are square."""
    if len(rgb) != 5:
        raise ValueError("five TravelUAV camera images required")
    canvas = Image.new("RGB", (1280, 720))
    origins = [(104, 4), (464, 4), (824, 4), (284, 364), (644, 364)]
    for view, xy in zip(rgb, origins):
        image = view if isinstance(view, Image.Image) else Image.fromarray(view)
        if image.mode != "RGB" or image.size != (256, 256):
            raise ValueError("expected 256 x 256 RGB camera views")
        # clip-patch14-224 uses bicubic resize. Square inputs need no cropping.
        # Keep RGB values on the wire, tensor normalization belongs to the encoder.
        tile = image.resize((224, 224), Image.Resampling.BICUBIC)
        canvas.paste(tile.resize((352, 352), Image.Resampling.BICUBIC), xy)
    return canvas


def parse_waypoint(text):
    """Accept exactly one JSON array with four finite numeric scalars."""
    if not isinstance(text, str) or len(text) > 512:
        raise ValueError("expected one short JSON waypoint")
    try:
        values = json.loads(text, parse_int=float)
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid JSON waypoint") from exc
    if not (type(values) is list and len(values) == 4 and
            all(type(v) is float and math.isfinite(v) for v in values)):
        raise ValueError("expected four finite waypoint numbers")
    return np.asarray(values)


def displacement(raw):
    """Convert TravelModelWrapper.run_llm_model's [x, y, z, scale] output to metres."""
    raw = np.asarray(raw, dtype=float)
    if raw.shape != (4,) or not np.isfinite(raw).all():
        raise ValueError("expected four finite waypoint numbers")
    return raw[:3] / (1e-6 + np.linalg.norm(raw[:3])) * raw[3]
