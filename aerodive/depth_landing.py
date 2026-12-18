"""Depth-controlled vertical approach in the local TravelUAV simulator only."""
import math

import numpy as np

from .sim import VEHICLE, xyz
from .travel_sim import _rotation


HOVER_M = 4.0
MAX_SEGMENTS = 40
CONTROLLER_REVISION = "vertical-progress-v3.1"
DIRECT_REVISION = "direct-v3.3"
MEASURED_REVISION = "direct-v3.11"


def verified_hover(controller):
    """A STOP is eligible only at the immediately preceding verified hover."""
    return bool(controller and controller.get("mode") == "direct"
                and controller["outcome"] == "hover" and controller["settled"]
                and controller["final_m"] is not None and 3 <= controller["final_m"] <= 5
                and controller["drift_m"] <= 1.5 and controller["final_speed_mps"] < .3)


def clearance(image):
    """Project depth rays onto world down, compensating for camera tilt.

    TravelUAV sets DownCamera at the vehicle origin with a 90 degree horizontal
    field of view. DepthPerspective gives radial distance, in metres.
    """
    if image.get("width") != 256 or image.get("height") != 256:
        return None
    try:
        q = np.asarray(xyz(image["camera_orientation"], "xyzw"), dtype=float)
        depth = np.asarray(image["image_data_float"], dtype=float).reshape(256, 256)
    except (KeyError, TypeError, ValueError):
        return None
    norm = np.linalg.norm(q)
    if not .99 < norm < 1.01:
        return None
    # In the camera's NED basis, rays are [forward, image-right, image-down].
    x, y, z = _rotation(q/norm)[2]
    if x < .80:
        return None
    u, v = round(127.5+128*y/x), round(127.5+128*z/x)
    patch = depth[v-6:v+7, u-6:u+7]
    ok = np.isfinite(patch) & (patch > 0) & (patch <= 200)
    if ok.mean() < .9 or not ok[5:8,5:8].all():
        return None
    dy, dx = np.mgrid[v-6:v+7, u-6:u+7]
    dy, dx = (dy-127.5)/128, (dx-127.5)/128
    vertical = patch * ((x + y*dx + z*dy) / np.sqrt(1 + dx*dx + dy*dy))
    # Prefer the nearer surface even when a small object occupies only the centre.
    return float(min(np.percentile(vertical[ok], 5), vertical[5:8,5:8].min()))


def read_clearance(sim):
    request = dict(camera_name="DownCamera", image_type=2, pixels_as_float=True, compress=False)
    images = sim.rpc("simGetImages", [request], VEHICLE, False)
    if len(images) != 1:
        return None
    # Do not act on a stale rendered frame immediately after a reset.
    camera = images[0].get("camera_position")
    if not camera or not math.dist(xyz(camera), sim.last_sensors["state"]["position"]) <= .75:
        return None
    return clearance(images[0])


def descend(sim, episodes, decision, remaining, *, direct=False, measured=False):
    """Execute one continuous model-requested descent, entirely inside AirSim."""
    first = episodes[-1]["sensors"]["state"]["position"]
    start = len(episodes)
    path, trace = [], []
    initial = depth = read_clearance(sim)
    limit = min(MAX_SEGMENTS, remaining)
    settled = False
    outcome = "segment_limit"
    holds = 0
    while True:
        if depth is None or depth < 3:
            outcome = "invalid_depth" if depth is None else "low_clearance"
            break
        state = episodes[-1]["sensors"]["state"]
        pos = state["position"]
        if math.dist(first[:2], pos[:2]) > 1.5:
            outcome = "lateral_drift"
            break
        if depth <= HOVER_M + .9 or len(trace) >= limit:
            # Releasing an already low, stationary spawn can drop the unarmed
            # body. Count its measured pose without an unnecessary flight.
            if not trace and math.hypot(*state["linear_velocity"]) < .25:
                settled = True
                outcome = "hover" if depth <= 5 else "segment_limit"
                break
            if not trace and limit <= 0:
                break
            before_hold = depth
            hold, settled = sim.hold()
            holds += 1
            episodes.append(hold)
            held = hold["sensors"]["state"]
            depth = None if sim.collision else read_clearance(sim)
            if sim.collision:
                outcome = "collision"
            elif not settled or math.hypot(*held["linear_velocity"]) >= .3:
                outcome = "unsettled"
            elif depth is None:
                outcome = "invalid_depth"
            elif math.dist(first[:2], held["position"][:2]) > 1.5:
                outcome = "lateral_drift"
            elif depth < 3:
                outcome = "low_clearance"
            elif depth <= 5:
                outcome = "hover"
            elif direct and len(trace) < limit:
                # Braking may leave the vehicle above the desired band. Correct
                # from a fresh depth reading, without a second policy request.
                if abs(depth - (before_hold - (held["position"][2]-pos[2]))) > 2.5:
                    outcome = "surface_changed"
                else:
                    continue
            else:
                outcome = "segment_limit" if len(trace) >= limit else "above_band"
            break

        remaining_m = depth - HOVER_M
        drop = remaining_m / math.ceil(remaining_m / 5)
        points = [[first[0], first[1], pos[2] + drop*i/5] for i in range(1,8)]
        if measured:
            tracking = {}
            samples, hit = sim.follow(points, descent=True, tracking=tracking)
        else:
            samples, hit = sim.follow(points, descent=True)
        settled = False
        episodes.extend(samples)
        path.extend(points)
        after = episodes[-1]["sensors"]["state"]["position"]
        delta = float(after[2]-pos[2])
        trace.append(dict(clearance_m=depth, requested_m=drop, actual_m=delta))
        if measured:
            trace[-1].update(samples=len(samples), tracking=tracking)
        if hit or sim.collision:
            depth = None
            outcome = "collision"
            break
        if measured and tracking["outcome"]=="stalled":
            depth = read_clearance(sim)
            outcome = "descent_stalled"
            break
        depth = read_clearance(sim)
        if delta < .2:
            outcome = "stalled"
            break
        if depth is not None and abs(depth - (trace[-1]["clearance_m"]-delta)) > 2.5:
            outcome = "surface_changed"
            break

    final_state = episodes[-1]["sensors"]["state"]
    final = final_state["position"]
    controller = dict(outcome=outcome, initial_m=initial, final_m=depth, settled=settled,
                      down_m=final[2]-first[2], drift_m=math.dist(first[:2], final[:2]), segments=trace)
    if direct:
        controller.update(mode="direct", target_clearance_m=HOVER_M, holds=holds,
                          final_speed_mps=math.hypot(*final_state["linear_velocity"]))
    record = dict(**decision, controller=controller, world_waypoints=path,
                  state_samples=len(episodes)-start)
    reason = "collision" if sim.collision else "descent_stalled" if outcome=="descent_stalled" else None
    return reason, record
