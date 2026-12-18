"""V3.9 attitude check after a normal AirSim move, before the next observation."""
from contextlib import closing
import math
import time

import msgpack

from .depth_landing import read_clearance
from .sim import VEHICLE
from .travel_sim import _PathRpc


TRIGGER_DEG = 25.
TRIGGER_SPEED = 2.5
MAX_SIM_S = 5.
MAX_DRIFT = 5.
MAX_DROP = 5.


def tilt(state):
    x,y,z,w = state["orientation"]
    norm = x*x + y*y + z*z + w*w
    if not .98 < norm < 1.02:
        raise ValueError("invalid vehicle orientation")
    return math.degrees(math.acos(max(-1., min(1., 1-2*(x*x+y*y)/norm))))


def disturbed(state):
    return tilt(state) >= TRIGGER_DEG or math.hypot(*state["linear_velocity"]) >= TRIGGER_SPEED


def stable(state):
    return (tilt(state) <= 8 and math.hypot(*state["linear_velocity"]) < .3
            and math.hypot(*state["angular_velocity"]) < .25)


class _Brake(_PathRpc):
    def start(self):
        # Cancel the unfinished lookahead by requesting zero velocity in all axes.
        # The separate connection lets the sensor loop pause early on contact.
        self.seq += 1
        args = [0.,0.,0.,MAX_SIM_S,0,dict(is_rate=True, yaw_or_rate=0.),VEHICLE]
        self.sock.sendall(msgpack.packb([0,self.seq,"moveByVelocity",args],use_bin_type=True))
        self.done = False


def brake(sim):
    """Use a bounded physical brake, without resetting the pose or assuming clearance."""
    first = sim.last_sensors["state"]
    initial = first["position"]
    start = first["timestamp"]
    steady = 0
    peak_drift = peak_drop = 0.
    prev = start
    def limits(state):
        nonlocal peak_drift, peak_drop
        pos = state["position"]
        peak_drift = max(peak_drift, math.dist(initial[:2], pos[:2]))
        peak_drop = max(peak_drop, pos[2]-initial[2])
        return (peak_drift > MAX_DRIFT or peak_drop > MAX_DROP
                or (state["timestamp"]-start)*1e-9 > MAX_SIM_S)

    with closing(_Brake(sim.port)) as motion:
        motion.start()
        deadline = time.monotonic() + 2.
        try:
            sim.rpc("simPause", False)
            while time.monotonic() < deadline:
                motion.check()
                state = sim._state()
                if sim.collision or limits(state) or motion.done:
                    break
                if state["timestamp"] > prev:
                    steady = steady+1 if stable(state) else 0
                    prev = state["timestamp"]
                    if steady >= 3:
                        break
                time.sleep(.005)
        finally:
            sim.rpc("simPause", True)
    sim.last_sensors = sim._sample("Imu")
    final = sim.last_sensors["state"]
    sim.states.append(final)
    beyond = limits(final)
    item = sim._with_images({"sensors":sim.last_sensors})
    settled = not sim.collision and not beyond and steady >= 3 and stable(final)
    clearance = None
    if settled:
        clearance = read_clearance(sim)
        if clearance is None:
            clearance = read_clearance(sim)
    reason = ("collision" if sim.collision else "attitude_unstable" if not settled
              else "clearance_unavailable" if clearance is None else None)
    meta = dict(settled=settled, tilt_before_deg=tilt(first), tilt_after_deg=tilt(final),
                drift_m=math.dist(initial[:2],final["position"][:2]), clearance_m=clearance,
                peak_drift_m=peak_drift, peak_drop_m=peak_drop, speed_before_mps=math.hypot(*first["linear_velocity"]),
                speed_after_mps=math.hypot(*final["linear_velocity"]),
                elapsed_sim_s=(final["timestamp"]-start)*1e-9)
    return item, meta, reason


def check_after_move(sim, episodes, decision):
    """The additional sample belongs to this move. It can never certify a landing."""
    if sim.collision:
        return "collision"
    if not disturbed(sim.last_sensors["state"]):
        return None
    item, meta, reason = brake(sim)
    episodes.append(item)
    decision.update(recovery=meta, state_samples=6)
    return reason
