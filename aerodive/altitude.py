"""V3.8 tracking of a model-selected level in the fixed launch frame."""
import math


LIMIT_M = .8
# AirSim moveToPathPosition suppresses vertical velocity inside the
# SimpleFlight 0.5 m position tolerance. Approach it from below so that
# tracking loss, not each level command, triggers vertical thrust.
BIAS_M = .48
MAX_ERROR_M = 1.5


class CruiseAltitude:
    """Per episode. Only call plan after the original action passes preflight."""
    def __init__(self):
        self.target_m = None

    def plan(self, raw, episodes):
        def z(obs):
            return obs["sensors"]["state"]["position"][2]

        height = float(z(episodes[0]) - z(episodes[-1]))
        points = raw["trajectory"]
        x, y, dz = points[4]
        distance = math.hypot(x, y)
        correction = 0.
        if raw["stage"] == "landing":
            self.target_m = None
            mode = "landing"
        elif any(p[2] != 0 for p in points) or raw["waypoint"][2] != 0:
            # The simulator returns control at point five, even on a curved path.
            self.target_m = height - dz
            mode = "explicit"
        elif raw["stage"] not in ("cruise", "left", "right") or distance < 2:
            mode = "pass"
        else:
            if self.target_m is None:
                self.target_m = height
            error = self.target_m - height
            if abs(error) > MAX_ERROR_M:
                # Do not try to recapture a distant level autonomously.
                self.target_m = None
                mode = "released"
            else:
                mode = "hold"
                correction = min(LIMIT_M, max(0., error + BIAS_M))
                points = [[x,y,-correction * min(i/5.,1.)]
                          for i,(x,y,_) in enumerate(points,1)]
        return points, dict(mode=mode, height_m=height, target_m=self.target_m,
                            correction_m=correction)

    def hint(self):
        if self.target_m is None:
            return "Reassess cruise height and clearance from the views."
        return (f"Selected height {self.target_m:.1f} m relative to launch. "
                "Use all Z=0 for level flight. Recheck obstacles and DOWN.")
