"""Replay the recorded V3.10 Town04 approach with V3.11 descent tracking, offline."""
import json
import math
from contextlib import closing

from full_eval import PORTS, launch, scene_port, stop_group
from aerodive.altitude import CruiseAltitude
from aerodive.clearance import inspect_action, rejection
from aerodive.depth_landing import descend, verified_hover
from aerodive.profiles import COLOR_MAPS, run_folder
from aerodive.recovery import check_after_move
from aerodive.skydive_only import PublicFrame, apply_decision
from aerodive.travel import ROOT, Task, load, save
from aerodive.travel_sim import TravelSimulator


SCENE = "Carla_Town04"
OUT = ROOT/"runs"/"analysis"/"descent-v311"


def measurements(states):
    stamps = [s["timestamp"] for s in states]
    start, end = states[0]["position"], states[-1]["position"]
    return dict(timestamps_ns=stamps, unique_timestamps=len(set(stamps)),
                repeated_timestamps=len(stamps)-len(set(stamps)),
                elapsed_sim_s=(stamps[-1]-stamps[0])*1e-9,
                down_m=end[2]-start[2], drift_m=math.dist(start[:2],end[:2]),
                final_vz_mps=states[-1]["linear_velocity"][2],
                contact=any(s["collision"]["has_collided"] for s in states))


def archived(seq):
    record = load(run_folder(COLOR_MAPS)/"records"/(seq+".json"))
    session = ROOT/record["run"]/"sessions"/seq
    events = [json.loads(s) for s in (session/"events.jsonl").read_text().splitlines()]
    if (record["profile"] != COLOR_MAPS or record["id"] != seq or len(events) != 53
            or any(e["step"] != i or e["predict_done"] or e.get("replan_reason")
                   or (e["stage"] == "landing") != (i == 53) for i,e in enumerate(events,1))):
        raise ValueError("Expected 52 V3.10 Town04 moves and one landing")
    states = load(session/"trajectory.json")
    start = sum(e.get("state_samples",5) for e in events[:-1])
    final = events[-1]
    if len(states) != start+1+final["state_samples"]:
        raise ValueError("Archived state count mismatch")
    info = measurements(states[start:])
    if not math.isclose(info["down_m"],final["controller"]["down_m"],abs_tol=1e-5):
        raise ValueError("Archived descent and trajectory disagree")
    info.update(termination=final["termination"],controller=final["controller"])
    return events, states[start]["position"], info


def replay(sim, initial, events, old_position, summary):
    ep = [initial]
    basis, hold = PublicFrame(initial), CruiseAltitude()
    for e in events:
        raw = {k:e[k] for k in ("step","stage","predict_done","waypoint","trajectory")}
        n = raw["step"]
        why, reading = inspect_action(sim,raw)
        if why:
            raise RuntimeError(f"step {n} preflight rejected: {why}")
        points, meta = hold.plan(raw,ep)
        why = rejection(dict(raw,trajectory=points), reading["clearance_m"],
                        reading["speed_mps"], airborne=reading["airborne"])
        if why:
            raise RuntimeError(f"step {n} corrected path rejected: {why}")
        if raw["stage"] != "landing":
            reason, rec = apply_decision(sim,ep,basis,raw,execution_points=points)
            if not reason:
                reason = check_after_move(sim,ep,rec)
            if "recovery" in rec:
                summary["recoveries"].append(dict(step=n,**rec["recovery"]))
                hold.target_m = None
            if reason or sim.collision:
                raise RuntimeError(f"step {n} interrupted: {reason or 'collision'}")
            if n in (1,15,30,45,52):
                print("approach",n,"height",round(meta["height_m"],3),flush=True)
            continue

        start = len(sim.states)-1
        current = sim.states[start]["position"]
        summary.update(approach_steps=n-1, approach_error_m=math.dist(current,old_position),
                       approach_xy_error_m=math.dist(current[:2],old_position[:2]),preflight=reading)
        reason, rec = descend(sim,ep,raw,200-n+1,direct=True,measured=True)
        ctrl = rec["controller"]
        new = measurements(sim.states[start:])
        logs = [s["tracking"] for s in ctrl["segments"]]
        for field in ("polls","duplicate_ticks","legacy_stall_windows"):
            new[field] = sum(log[field] for log in logs)
        new["max_no_progress_s"] = max((log["max_no_progress_s"] for log in logs),default=0.)
        summary.update(controller=ctrl,diagnostics=new,hover_verified=verified_hover(ctrl),
                       state_samples=rec["state_samples"],collision=bool(sim.collision))
        print("descent",ctrl["outcome"],"segments",len(logs),"drop",round(new["down_m"],3),
              "duplicate ticks",new["duplicate_ticks"],"legacy windows",new["legacy_stall_windows"],
              "clearance",ctrl["final_m"],"verified",summary["hover_verified"],flush=True)
        if (len(ep) != len(sim.states) or len(ep)-1-start != rec["state_samples"]
                or not math.isclose(new["down_m"],ctrl["down_m"],abs_tol=1e-5)):
            raise RuntimeError("Replay state count or displacement mismatch")
        if (reason or sim.collision or new["contact"] or not logs or not summary["hover_verified"]
                or any(log["outcome"] != "complete" for log in logs)):
            raise RuntimeError(f"Descent verification failed: {reason or ctrl['outcome']}")


def main():
    row, = [r for r in load(run_folder(COLOR_MAPS)/"manifest.json") if r["scene"] == SCENE]
    seq = row["id"]
    events, old_position, source = archived(seq)
    task = Task.read(ROOT/"data"/SCENE/seq)
    PORTS[COLOR_MAPS] = 41730
    port = scene_port(SCENE,COLOR_MAPS)
    OUT.mkdir(parents=True,exist_ok=False)
    summary = dict(status="running",scene=SCENE,id=seq,port=port,source=source,
                   source_profile=COLOR_MAPS,hover_verified=False,recoveries=[],start_attempts=[])
    print("Recorded descent",source["down_m"],"m, repeated timestamps",
          source["repeated_timestamps"],"contact",source["contact"],flush=True)
    try:
        proc = launch(SCENE,COLOR_MAPS)
        try:
            for attempt in range(1,4):
                with closing(TravelSimulator(port)) as sim:
                    sim.skydive_only = sim.sync_start = True
                    try:
                        initial = sim.begin(task)
                    except RuntimeError as exc:
                        if "start cameras out of sync" not in str(exc) or attempt == 3:
                            raise
                        print("Retrying camera synchronization",attempt,flush=True)
                        continue
                    finally:
                        summary["start_attempts"].append(sim.start_checks)
                    replay(sim,initial,events,old_position,summary)
                    break
        finally:
            stop_group(proc)
        summary["status"] = "complete"
    except Exception as exc:
        summary.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save(OUT/"summary.json",summary)
    print("REPLAY_COMPLETE",flush=True)


if __name__=="__main__":
    main()
