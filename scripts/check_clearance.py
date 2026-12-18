"""Offline AirSim check of the V3.7 guard. No Skydive session or benchmark scoring."""
import json
import math
from contextlib import closing

from full_eval import PORTS, launch, scene_port, stop_group
from aerodive.clearance import inspect_action
from aerodive.depth_landing import descend, verified_hover
from aerodive.profiles import CONTEXT_MAPS, SEARCH_MAPS, run_folder
from aerodive.skydive_only import PublicFrame, apply_decision
from aerodive.travel import ROOT, Task, load, save
from aerodive.travel_sim import TravelSimulator


def moves(profile, seq):
    saved = load(run_folder(profile)/"records"/(seq+".json"))
    path = ROOT/saved["run"]/"sessions"/seq/"events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def request(e):
    return {k:e[k] for k in ("step","stage","predict_done","waypoint","trajectory")}


def check(row, port):
    scene, seq = row["scene"], row["id"]
    old = moves(CONTEXT_MAPS, seq)
    low = moves(SEARCH_MAPS, seq)
    task = Task.read(ROOT/"data"/scene/seq)
    result = dict(scene=scene, id=seq, archived_actions=[], outcome="departure_only")
    with closing(TravelSimulator(port)) as sim:
        sim.skydive_only = sim.sync_start = True
        ep = [sim.begin(task)]
        basis = PublicFrame(ep[0])
        pos = ep[0]["sensors"]["state"]["position"]
        # Evaluate both archived proposals at exactly the same paused pose.
        # Never fly a V3.6 action here. V3.5 is a fixed replay, not a fallback.
        before = sim._state()
        for label, event in (("v36",low[0]),("v35",old[0])):
            why, reading = inspect_action(sim,request(event))
            result[label] = dict(waypoint=event["waypoint"],rejected=why,**reading)
        after = sim._state()
        result["frozen"] = (before["timestamp"]==after["timestamp"]
                            and before["position"]==after["position"])
        if not result["frozen"]:
            raise RuntimeError("Simulator advanced during preflight")
        # Longer positive control: Town04 was the successful V3.5 case.
        for event in old if scene=="Carla_Town04" else old[:2]:
            if event["predict_done"]:
                break
            raw = request(event)
            why, reading = inspect_action(sim, raw)
            sample = dict(step=raw["step"], stage=raw["stage"], rejected=why, **reading)
            result["archived_actions"].append(sample)
            if why:
                result["outcome"] = "replan"
                break
            if raw["stage"]=="landing":
                reason, record = descend(sim,ep,raw,200-raw["step"]+1,direct=True)
                control = record["controller"]
                sample["hover"] = verified_hover(control)
                sample["final_clearance_m"] = control["final_m"]
                result["outcome"] = control["outcome"]
            else:
                reason, record = apply_decision(sim,ep,basis,raw)
            here = ep[-1]["sensors"]["state"]["position"]
            sample["gain_m"] = pos[2]-here[2]
            if raw["stage"]!="landing":
                sample["distance_to_archived_fifth_m"] = math.dist(here,event["world_waypoints"][4])
            if reason:
                result["outcome"] = reason
                break
    return result


def main():
    manifest=load(run_folder(CONTEXT_MAPS)/"manifest.json")
    if len(manifest)!=5 or manifest!=load(run_folder(SEARCH_MAPS)/"manifest.json"):
        raise ValueError("Expected the five matching cross-map records")
    out=ROOT/"runs"/"analysis"/"clearance-v37-final"
    out.mkdir(parents=True,exist_ok=False)
    PORTS[CONTEXT_MAPS]=41650
    results=[]
    for row in manifest:
        scene=row["scene"]
        proc=launch(scene,CONTEXT_MAPS)
        try:
            result=check(row,scene_port(scene,CONTEXT_MAPS))
            results.append(result)
            save(out/"replay.json",results)
            print(scene, result["v36"]["rejected"],result["v35"]["rejected"],
                  len(result["archived_actions"]), result["outcome"],flush=True)
        finally:
            stop_group(proc)
    print("REPLAY_COMPLETE",flush=True)


if __name__=="__main__":
    main()
