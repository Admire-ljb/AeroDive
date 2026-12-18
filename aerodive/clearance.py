"""V3.7 preflight checks in the paused simulator. No target or route planner."""
import math

from .depth_landing import HOVER_M, read_clearance


# Experimental margins for this AirSim profile only. The range under the drone
# cannot certify a corridor, an overhead gap or the surface at another waypoint.
TRANSIT_M = HOVER_M + 2.0
LEVEL_M = HOVER_M + 1.0
ESCAPE_M = 2.0
MAX_REJECTIONS = 3
HOLD_SPEED = .25


def rejection(decision, height, speed, *, airborne=False):
    """Check the submitted path, including its lookahead. Never adjust points."""
    if decision["predict_done"]:
        return None
    if height is None or not math.isfinite(height) or height <= 0 or not math.isfinite(speed):
        return "invalid_clearance"
    if decision["stage"] == "landing":
        # Match the existing direct controller's near-surface brake branch.
        # A stationary arrival in the hover band needs no physical manoeuvre.
        if height < 3.0 or (height <= HOVER_M + .9 and speed >= HOLD_SPEED):
            return "unsafe_brake"
        return None
    path = decision["trajectory"]
    radius = max(math.hypot(x,y) for x,y,_ in path)
    drop = max(z for _,_,z in path)
    # Leave the hover band before setting off. Established non-descending
    # flight can briefly pass above a raised surface with a smaller buffer.
    floor = LEVEL_M if airborne and drop <= 0 else TRANSIT_M
    if height - max(0.,drop) >= floor:
        return None
    if drop > 0:
        return "low_path"
    # A deliberate vertical climb can leave a low starting point. A short
    # horizontal retreat remains possible under cover with braking room.
    if radius <= .05 and path[4][2] < 0:
        return None
    if height >= HOVER_M and radius <= ESCAPE_M:
        return None
    return "low_path"


def inspect_action(sim, decision):
    """Read in metres while paused. Keep depth and velocity in the local log."""
    height = read_clearance(sim)
    if height is None:
        height = read_clearance(sim)
    speed = math.hypot(*sim.last_sensors["state"]["linear_velocity"])
    airborne = len(sim.states)>1 and speed >= HOLD_SPEED
    reason = rejection(decision, height, speed, airborne=airborne)
    return reason, dict(clearance_m=height, speed_mps=speed, airborne=airborne)


def feedback(reason):
    message = {
        "unsafe_brake": "Too little room to brake safely. Recheck alignment from safe clearance.",
        "low_path": "Insufficient clearance for this path. Check overhead before a vertical climb. "
                    "Under cover, consider a short clear retreat if safe.",
        "invalid_clearance": "Clearance unavailable.",
    }[reason]
    return ("Action rejected. Still paused at the same pose. "+message+
            " Choose a different safe action. No hover was verified.")
