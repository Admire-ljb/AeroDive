"""Offline paired AirSim replay of the first 42 V3.5 Town04 actions. No policy or scoring."""
from contextlib import closing
from copy import deepcopy
import math

from check_clearance import moves, request
from full_eval import PORTS, launch, scene_port, stop_group
from aerodive.altitude import CruiseAltitude
from aerodive.clearance import inspect_action, rejection
from aerodive.depth_landing import descend, verified_hover
from aerodive.profiles import CONTEXT_MAPS, run_folder
from aerodive.skydive_only import PublicFrame, apply_decision
from aerodive.travel import ROOT, Task, load, save
from aerodive.travel_sim import TravelSimulator


SCENE = "Carla_Town04"
OUT = ROOT / "runs" / "analysis" / "altitude-v38b"


def replay(task, events, port, result, *, compensate):
    hold = CruiseAltitude() if compensate else None
    with closing(TravelSimulator(port)) as sim:
        # begin() resets the vehicle, clears the old path and synchronizes the cameras.
        sim.skydive_only = sim.sync_start = True
        ep = [sim.begin(task)]
        basis = PublicFrame(ep[0])
        start = ep[0]["sensors"]["state"]["position"]
        for event in events:
            raw = deepcopy(request(event))
            step = raw["step"]
            reason, reading = inspect_action(sim, raw)
            sample = dict(step=step, stage=raw["stage"], preflight=reading)
            result["actions"].append(sample)
            if reason:
                raise RuntimeError(f"step {step} proposal rejected: {reason}")
            points = raw["trajectory"]
            if compensate:
                points, meta = hold.plan(raw, ep)
                sample["altitude"] = meta
                for candidate in (raw, dict(raw, trajectory=points)):
                    why = rejection(candidate, reading["clearance_m"], reading["speed_mps"],
                                    airborne=reading["airborne"])
                    if why:
                        raise RuntimeError(f"step {step} altitude preflight rejected: {why}")
            if raw["stage"] == "landing":
                if points != event["trajectory"]:
                    raise RuntimeError(f"step {step} changed landing request")
                reason, record = descend(sim, ep, raw, 200-step+1, direct=True)
                control = record["controller"]
                result.update(hover_verified=verified_hover(control),
                              final_clearance_m=control["final_m"], outcome=control["outcome"])
            else:
                if (len(points) != 7 or any(len(p) != 3 or not all(map(math.isfinite,p))
                                            for p in points)):
                    raise ValueError(f"step {step} invalid execution path")
                # Check all seven relative XY pairs, including the lookahead.
                xy_ok = all(tuple(p[:2]) == tuple(q[:2]) for p,q in zip(points,event["trajectory"]))
                result["xy_unchanged"] &= xy_ok
                if not xy_ok:
                    raise RuntimeError(f"step {step} changed horizontal command")
                if compensate:
                    reason, record = apply_decision(sim, ep, basis, raw, execution_points=points)
                else:
                    reason, record = apply_decision(sim, ep, basis, raw)
            here = ep[-1]["sensors"]["state"]["position"]
            sample["gain_m"] = start[2] - here[2]
            if step in (16,41):
                result[f"height_{step}_m"] = sample["gain_m"]
            if step == 41:
                result["loss_16_41_m"] = result["height_16_m"] - result["height_41_m"]
            if step in (1,16,41,42) or reason:
                print(result["label"], "step", step, "height above launch", round(sample["gain_m"],3),
                      "m", reason or "ok", flush=True)
            if reason or sim.collision:
                raise RuntimeError(f"step {step} terminated: {reason or 'collision'}")
    print(result["label"], "drop 16-41 (m)", round(result["loss_16_41_m"],3),
          "relative XY unchanged", result["xy_unchanged"], "hover clearance (m)",
          result["final_clearance_m"], "verified", result["hover_verified"], flush=True)
    if not result["hover_verified"]:
        raise RuntimeError(f"hover verification failed: {result['outcome']}")


def main():
    manifest = load(run_folder(CONTEXT_MAPS)/"manifest.json")
    row, = [r for r in manifest if r["scene"] == SCENE]
    seq = row["id"]
    events = moves(CONTEXT_MAPS, seq)[:42]
    if (len(events) != 42 or any(e["step"] != i or e["predict_done"] or e.get("replan_reason")
                                 or (e["stage"] == "landing") != (i == 42)
                                 or len(e["trajectory"]) != 7 for i,e in enumerate(events,1))
            or any(p[2] != 0 for e in events[16:41] for p in e["trajectory"])):
        raise ValueError("Expected V3.5 Town04 moves, level steps 17-41 and landing step 42")
    task = Task.read(ROOT/"data"/SCENE/seq)
    OUT.mkdir(parents=True, exist_ok=False)
    summary = dict(scene=SCENE, id=seq, source=CONTEXT_MAPS, status="running", runs=[])
    PORTS[CONTEXT_MAPS] = 41670
    port = scene_port(SCENE, CONTEXT_MAPS)
    try:
        proc = launch(SCENE, CONTEXT_MAPS)
        try:
            for label, enabled in (("baseline", False), ("v38", True)):
                result = dict(label=label, xy_unchanged=True, actions=[])
                summary["runs"].append(result)
                replay(task, events, port, result, compensate=enabled)
                save(OUT/"summary.json", summary)
        finally:
            stop_group(proc)
        base, test = summary["runs"]
        change = base["loss_16_41_m"] - test["loss_16_41_m"]
        summary.update(status="complete", drop_reduction_m=change)
        print("Drop reduction (m)", round(change,3), flush=True)
    except Exception as exc:
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save(OUT/"summary.json", summary)
    print("REPLAY_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
