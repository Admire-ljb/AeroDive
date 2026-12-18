"""Replay recorded flight commands in AirSim, without any online policy session."""
import argparse
import json
import math
from contextlib import closing

from full_eval import PORTS, launch, stop_group
from aerodive.depth_landing import CONTROLLER_REVISION, DIRECT_REVISION, descend, verified_hover
from aerodive.profiles import DEPTH, PROBE, DIRECT, run_folder
from aerodive.travel import ROOT, Task, load
from aerodive.travel_sim import TravelSimulator


def replay(row, port, *, direct=False):
    root = run_folder(PROBE if direct else DEPTH)
    seq = row["id"]
    record = load(root/"records"/(seq+".json"))
    folder = ROOT/record["run"]/"sessions"/seq
    task = Task.read(ROOT/"data"/row["scene"]/seq)
    states = load(folder/"trajectory.json")
    events = [json.loads(s) for s in (folder/"events.jsonl").read_text().splitlines()]
    with closing(TravelSimulator(port)) as sim:
        sim.skydive_only = True
        episode = [sim.begin(task)]
        for e in events:
            if e.get("stop_pending"):
                continue
            if e["predict_done"]:
                break
            if e["stage"] == "landing":
                i = len(episode)-1
                delta = math.dist(states[i]["position"], sim.states[-1]["position"])
                if delta > .5:
                    return dict(outcome="replay_diverged", error_m=delta)
                request = {key:e[key] for key in ("stage","step","predict_done","trajectory","waypoint")}
                _, action = descend(sim, episode, request, 200-i//5, direct=direct)
                control = action["controller"]
                result = dict(error_m=delta, **control)
                if direct:
                    # Diagnostics only, after the controller has finished.
                    result.update(verified=verified_hover(control),
                                  old_end_m=record["result"]["distance_to_object_m"],
                                  distance_m=math.dist(sim.states[-1]["position"], task.position))
                return result
            samples, hit = sim.follow(e["world_waypoints"])
            episode.extend(samples)
            if hit:
                return dict(outcome="approach_interrupted")
    return dict(outcome="no_landing")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--direct", action="store_true",
                        help="replay the V3.2 approaches ending in stop with V3.3 control")
    direct = parser.parse_args().direct
    root = run_folder(PROBE if direct else DEPTH)
    rows = load(root/"manifest.json")
    if len(rows) != 5 or any(r["scene"] != "TropicalIsland" for r in rows):
        raise ValueError("expected the five TropicalIsland pilots")
    profile = DIRECT if direct else DEPTH
    revision = DIRECT_REVISION if direct else CONTROLLER_REVISION
    if direct:
        rows = [r for r in rows if
                load(root/"records"/(r["id"]+".json"))["result"]["termination"] == "stop"]
    else:
        PORTS[DEPTH] = 41571
    process = launch("TropicalIsland", profile)
    try:
        for row in rows:
            result = replay(row, PORTS[profile], direct=direct)
            print(json.dumps(dict(id=row["id"], revision=revision, **result)), flush=True)
    finally:
        stop_group(process)


if __name__ == "__main__":
    main()
