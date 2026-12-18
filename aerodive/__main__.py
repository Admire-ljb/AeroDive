import argparse
import json
import math
import subprocess
import time
from contextlib import closing
from pathlib import Path

from .bridge import run
from .profiles import (BASELINE, RUN_PROFILES, V2, TRAVEL, DEPTH_PROFILES, DIRECT_PROFILES,
                       REACQUIRE_PROFILES, CLEARANCE_MAPS, ALTITUDE_MAPS, RECOVERY_MAPS, COLOR_MAPS, DESCENT_MAPS, LANDING_PROTOCOLS, pilot_cases,
                       TRAVEL_PROFILES, SOLO_PROFILES, budget)
from .sim import Simulator
from .travel import ROOT, REPO, Task, export, save, score, split_ids, summary


def main():
    p = argparse.ArgumentParser(description="One TravelUAV split, one already-running local scene")
    p.add_argument("--policy", choices=["loopback", "heading", "skydive"], required=True)
    p.add_argument("--profile", choices=RUN_PROFILES, default=BASELINE)
    p.add_argument("--scene", default="TropicalIsland")
    p.add_argument("--split", choices=["seen", "unseen"], default="seen")
    p.add_argument("--limit", type=int, default=1)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--turns", type=int)
    p.add_argument("--seconds", type=int)
    p.add_argument("--port", type=int, default=41551)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--binary", default="freefall")
    args = p.parse_args()
    turns, seconds = budget(args.profile)
    travel_format = args.profile in TRAVEL_PROFILES
    if args.profile in LANDING_PROTOCOLS and args.policy == "skydive":
        allowed = pilot_cases(args.profile)
        if (not 1 <= args.limit <= len(allowed) or any(
                (args.scene, args.split, j) not in allowed for j in range(args.offset, args.offset+args.limit))):
            p.error("this profile is restricted to its five pilot cases")
    if args.turns is None:
        args.turns = 2 if travel_format and args.policy == "loopback" else turns
        if args.profile in LANDING_PROTOCOLS and args.policy == "loopback":
            args.turns = 4
    if args.seconds is None:
        args.seconds = seconds
    if travel_format and (args.policy == "heading" or args.turns > turns):
        p.error(f"{args.profile} requires skydive or loopback and at most 200 decisions")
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
    metadata = dict(policy=args.policy, profile=args.profile, scene=args.scene, split=args.split, ids=ids,
                    turns=args.turns, seconds=args.seconds, started_at=time.time(),
                    versions={repo.name: subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],
                    text=True).strip() for repo in [REPO, ROOT/"vendor/PyRUA-Lean"]})
    if args.profile == TRAVEL:
        metadata.update(always_help=True, use_gt=True, trajectory_model="model_5.pth",
                        stop_model="groundingdino_swint_ogc.pth", waypoint_dim=4)
    if args.profile in SOLO_PROFILES:
        metadata.update(always_help=False, use_gt=False, trajectory_model=None, stop_model=None,
                        decision_source=args.policy, waypoint_dim=4, axes="launch_frd")
        if args.profile in LANDING_PROTOCOLS:
            metadata.update(landing_protocol=LANDING_PROTOCOLS[args.profile])
        if args.profile in DEPTH_PROFILES:
            from .depth_landing import CONTROLLER_REVISION, HOVER_M
            metadata.update(landing_controller="DownCamera.DepthPerspective", hover_m=HOVER_M,
                            controller_revision=CONTROLLER_REVISION)
            if args.profile in DIRECT_PROFILES:
                from .depth_landing import DIRECT_REVISION
                metadata.update(controller_revision=DIRECT_REVISION, require_verified_hover=True)
            if args.profile in REACQUIRE_PROFILES:
                metadata.update(start_camera_sync=True)
            if args.profile == DESCENT_MAPS:
                from .depth_landing import MEASURED_REVISION
                from .descent_progress import PROGRESS_M, STALL_S
                metadata.update(controller_revision=MEASURED_REVISION,
                                descent_progress=dict(progress_m=PROGRESS_M, stall_sim_s=STALL_S))
            if args.profile in (COLOR_MAPS, DESCENT_MAPS):
                metadata.update(color_order="bgr_to_rgb")
            if args.profile in (RECOVERY_MAPS, COLOR_MAPS, DESCENT_MAPS):
                from .recovery import TRIGGER_DEG, TRIGGER_SPEED, MAX_DRIFT, MAX_SIM_S
                metadata.update(attitude_recovery=dict(tilt_deg=TRIGGER_DEG, speed_mps=TRIGGER_SPEED,
                                                       drift_limit_m=MAX_DRIFT, sim_limit_s=MAX_SIM_S))
            if args.profile in (ALTITUDE_MAPS, RECOVERY_MAPS, COLOR_MAPS, DESCENT_MAPS):
                from .altitude import LIMIT_M, BIAS_M, MAX_ERROR_M
                metadata.update(level_hold=dict(frame="launch", upward_limit_m=LIMIT_M,
                                                bias_m=BIAS_M, release_error_m=MAX_ERROR_M))
            if args.profile in (CLEARANCE_MAPS, ALTITUDE_MAPS, RECOVERY_MAPS, COLOR_MAPS, DESCENT_MAPS):
                from .clearance import TRANSIT_M, LEVEL_M, ESCAPE_M, MAX_REJECTIONS
                metadata.update(clearance_check=dict(transit_m=TRANSIT_M, level_m=LEVEL_M, escape_m=ESCAPE_M,
                                                     max_rejections=MAX_REJECTIONS))
    save(out/"run.json", metadata)
    models = None
    if travel_format:
        from .travel_session import evaluate_travel
    if args.profile == TRAVEL:
        from .travel_models import TravelModels
        models = TravelModels(ROOT/"downloads"/"travel-weights")
    scores = []
    for task in tasks:
        episode = out/"sessions"/task.seq
        episode.mkdir(parents=True)
        if travel_format:
            result = evaluate_travel(task, episode, models, args)
            if result is not None:
                scores.append(result)
                print(json.dumps(result), flush=True)
            continue
        with closing(Simulator(args.port, stabilize=args.profile == V2)) as sim:
            first = sim.begin(task)
            try:
                reason = run(sim, first, task.instruction, episode, args.policy,
                             args.turns, args.seconds, args.binary, profile=args.profile)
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
