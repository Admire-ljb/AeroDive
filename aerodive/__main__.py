import argparse
import json
import math
import subprocess
import time
from contextlib import closing
from pathlib import Path

from .bridge import run
from .sim import Simulator
from .travel import ROOT, REPO, Task, export, save, score, split_ids, summary


def main():
    p = argparse.ArgumentParser(description="One TravelUAV split, one already-running local scene")
    p.add_argument("--policy", choices=["loopback", "heading", "skydive"], required=True)
    p.add_argument("--scene", default="TropicalIsland")
    p.add_argument("--split", choices=["seen", "unseen"], default="seen")
    p.add_argument("--limit", type=int, default=1)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--turns", type=int, default=32)
    p.add_argument("--seconds", type=int, default=240)
    p.add_argument("--port", type=int, default=41551)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--binary", default="freefall")
    args = p.parse_args()
    if min(args.limit, args.turns, args.seconds) < 1 or args.offset < 0:
        p.error("invalid budget or offset")
    if args.policy == "skydive":
        subprocess.run(["codex", "login", "status"], check=True)
    ids = split_ids(args.scene, args.split)[args.offset:args.offset+args.limit]
    if len(ids) != args.limit:
        p.error("requested episode range not in split")
    tasks = [Task.read(ROOT/"data"/args.scene/seq) for seq in ids]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    metadata = dict(policy=args.policy, scene=args.scene, split=args.split, ids=ids,
                    turns=args.turns, seconds=args.seconds, started_at=time.time(),
                    versions={repo.name: subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],
                    text=True).strip() for repo in [REPO, ROOT/"vendor/PyRUA-Lean"]})
    save(out/"run.json", metadata)
    scores = []
    for task in tasks:
        episode = out/"sessions"/task.seq
        episode.mkdir(parents=True)
        with closing(Simulator(args.port)) as sim:
            first = sim.begin(task)
            try:
                reason = run(sim, first, task.instruction, episode, args.policy,
                             args.turns, args.seconds, args.binary)
            finally:
                save(episode/"trajectory.json", sim.states)
            if args.policy == "loopback":
                dist = math.dist(sim.initial["position"], sim.states[-1]["position"])
                if reason != "stop" or not 4 < dist < 9 or abs(sim.feedback()["yaw_from_start_deg"]-30)>5:
                    raise RuntimeError("unexpected motion in RTC smoke test")
                print("RTC + AirSim smoke test passed", sim.feedback(), flush=True)
                continue
            result = score(task, sim.states, reason)
            save(episode/"result.json", result)
            export(task, sim.states, result, out)
            scores.append(result)
            print(json.dumps(result), flush=True)
    if scores:
        metrics = summary(scores)
        save(out/"summary.json", dict(**metadata, **metrics, episodes=scores))
        print(json.dumps(metrics))
        with (out/"official.log").open("w") as log:
            import sys
            subprocess.run([sys.executable, str(REPO/"utils/metric.py"), "--root_dir", str(out),
                            "--analysis_list", "predictions", "--path_type_list", "full"],
                           stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
