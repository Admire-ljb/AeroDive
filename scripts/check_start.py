"""Offline AirSim start-frame regression, without opening an RTC session."""
import argparse
from contextlib import closing
import json
import time

from full_eval import PORTS, launch, stop_group
from aerodive.profiles import DIRECT, REACQUIRE, evaluation_rows, run_folder
from aerodive.sim import VEHICLE, pose, vec
from aerodive.travel import ROOT, Task, load
from aerodive.travel_sim import TravelSimulator


def exercise(port, row, delayed):
    task = Task.read(ROOT/"data"/row["scene"]/row["id"])
    with closing(TravelSimulator(port)) as sim:
        sim.skydive_only = True
        sim.sync_start = not delayed
        obs = sim.begin(task)
        if delayed:
            # Only in this offline diagnostic, let the unarmed body fall briefly
            # before resetting the reported pose in a paused scene.
            sim.rpc("simPause", False)
            try:
                time.sleep(.25)
            finally:
                sim.rpc("simPause", True)
            start = task.reference[0]
            kin = pose(start["position"], start["orientation"])
            for field in ("linear_velocity","angular_velocity","linear_acceleration","angular_acceleration"):
                kin[field] = vec([0,0,0])
            sim.rpc("simSetKinematics", kin, True, VEHICLE)
            sim._capture_start(start)
            obs = sim._sync_start(start, kin)
        assert sim.start_checks[-1]["accepted"] and len(sim.states) == 1
        assert obs["sensors"]["state"] is sim.states[0]
        return dict(id=row["id"], delayed=delayed, checks=sim.start_checks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=41578)
    args = parser.parse_args()
    rows = load(run_folder(DIRECT)/"manifest.json")
    if evaluation_rows(REACQUIRE, rows) != rows:
        raise ValueError("unexpected V3.3 pilot order")
    PORTS[REACQUIRE] = args.port
    process = launch("TropicalIsland", REACQUIRE)
    try:
        for row in rows:
            for delayed in (False, True):
                print(json.dumps(exercise(args.port, row, delayed)), flush=True)
    finally:
        stop_group(process)


if __name__ == "__main__":
    main()
