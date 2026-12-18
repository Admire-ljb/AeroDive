"""Single-episode version of TravelUAV's assisted evaluation.

The official eval.sh uses both always_help and use_gt. Keep the reference
trajectory and the target point local. Only the stage label is a model input.
"""
from collections import deque

import numpy as np

from .travel import REPO, load


def object_description(task):
    """GroundingDINO caption from EvalBatchState._get_object_info."""
    rows = load(REPO / "data/meta/object_description.json")
    captions = {row["object_name"]: row["object_desc"] for row in rows}
    return captions.get(task.asset.replace("AA", ""))


def _position(observation):
    return np.asarray(observation["sensors"]["state"]["position"], dtype=float)


def _depth_collision(previous, current):
    # Match Assist.check_collision_by_depth exactly. Its final test uses only
    # the last camera's difference, with subtraction in the original uint8.
    down_diff = np.abs(previous["depth"][-1] - current["depth"][-1]).mean()
    close = any(np.count_nonzero(view <= 1) > .1 * view.size for view in current["depth"])
    return down_diff < 3 or close or np.linalg.norm(_position(previous) - _position(current)) < .1


class TravelJudge:
    """Evaluate one task with the state transitions of Assist and EvalBatchState."""

    def __init__(self, task, initial):
        self._target = np.asarray(task.position, dtype=float)
        self._reference = np.asarray([s["position"] for s in task.reference], dtype=float)
        self._distances = deque([np.linalg.norm(_position(initial) - self._target)], maxlen=10)
        self.success = self.oracle = self.early_end = False

    def stage(self, episodes):
        """Read one observation per closed-loop step, five sampled states apart."""
        if len(episodes) < 6:
            return "take off"
        current = _position(episodes[-1])
        previous = current - _position(episodes[-6])
        # From the nearest reference point, look ahead to the first point
        # more than three horizontal metres away, falling back to the end.
        distances = np.linalg.norm(self._reference[:, :2] - current[:2], axis=1)
        nearest = np.argmin(distances)
        ahead = np.flatnonzero(distances[nearest:] > 3)
        index = nearest + ahead[0] if ahead.size else -1
        leg = self._reference[index] - current
        if leg[2] < -3:
            return "take off"
        if leg[2] < 0:
            down = episodes[-1]["depth"][-1]
            if down[64:192, 64:192].min() / 2.55 < 7:
                return "take off"
        elif distances[-1] < 10 or (np.argmax(np.abs(leg)) == 2 and leg[2] > 7):
            return "landing"

        a, b = previous[:2], leg[:2]
        cosine = np.dot(a, b) / (np.linalg.norm(a) + 1e-6) / (np.linalg.norm(b) + 1e-6)
        if np.arccos(cosine) * 180 / np.pi > 20:
            # The official implementation casts the 2D cross product to int.
            return "right" if int(a[0]*b[1] - a[1]*b[0]) > 0 else "left"
        return "cruise"

    def update(self, previous, observations, world, collision, detected):
        """Apply one seven-waypoint plan and its five observed states.

        detected is the upstream DINO decision after its own depth check.
        The planned-path oracle and the observed stopping distance are distinct.
        """
        self.oracle |= any(np.linalg.norm(point - self._target) < 20 for point in world)
        current = observations[-1]
        distance = np.linalg.norm(_position(current) - self._target)
        self._distances.append(distance)
        if collision or _depth_collision(previous, current):
            return "collision"
        if len(self._distances) == 10 and np.all(np.diff(self._distances) >= 0):
            return "diverging"
        if detected:
            if distance <= 20 and not self.early_end:
                self.success = True
                return "stop"
            if distance > 20:
                self.early_end = True
            if self.oracle and self.early_end:
                return "early_stop"
        return None
