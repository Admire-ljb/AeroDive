"""V3.11 vertical progress measured on the AirSim clock."""
from collections import deque
import math
import time


PROGRESS_M = .10
STALL_S = 2.
WALL_LIMIT_S = 5.


def track(sim, motion, points, initial, log):
    """Track a single downward leg. A short read alone never implies contact."""
    start = previous = advanced = initial["timestamp"]
    anchor = initial["position"][2]  # world NED, down is positive
    samples = []
    legacy = deque(maxlen=20)
    log.update(polls=0, duplicate_ticks=0, legacy_stall_windows=0, max_no_progress_s=0.)
    deadline = time.monotonic()+WALL_LIMIT_S
    while True:
        time.sleep(.005)
        if time.monotonic() > deadline:
            raise TimeoutError("AirSim descent exceeded wall-clock deadline")
        motion.check()
        sensors = sim._sample("Imu")
        state = sensors["state"]
        stamp, pos = state["timestamp"], state["position"]
        log["polls"] += 1
        # A collision notification can arrive before the next kinematic tick.
        if sim.collision:
            samples.append({"sensors":sensors})
            outcome = "contact"
            break
        # Evaluate the old rule in parallel for diagnostics only.
        legacy.append((stamp,pos))
        if len(legacy)==legacy.maxlen and math.dist(legacy[0][1],pos)<.1:
            log["legacy_stall_windows"] += 1
            if "first_legacy_window_s" not in log:
                log["first_legacy_window_s"] = (stamp-legacy[0][0])*1e-9
                log["legacy_vz_mps"] = state["linear_velocity"][2]
        if stamp < previous:
            raise RuntimeError("AirSim clock moved backwards during descent")
        if stamp == previous:
            log["duplicate_ticks"] += 1
            continue
        previous = stamp
        elapsed = (stamp-advanced)*1e-9
        log["max_no_progress_s"] = max(log["max_no_progress_s"],elapsed)
        # Neither horizontal motion nor oscillation around a prior low point
        # can refresh this deadline. Keep the actual pose, even on interruption.
        if pos[2] >= anchor+PROGRESS_M:
            advanced, anchor = stamp, pos[2]
        crossed = pos[2] >= points[len(samples)][2]
        if crossed:
            samples.append({"sensors":sensors})
            if len(samples)==5:
                outcome = "complete"
                break
        if stamp-advanced >= int(STALL_S*1e9):
            if not crossed:
                samples.append({"sensors":sensors})
            outcome = "stalled"
            break
    log.update(outcome=outcome,elapsed_sim_s=(stamp-start)*1e-9)
    return samples
