"""Offline AirSim pause check. Replay saved relative actions, never call a policy."""
from contextlib import closing
import json
import math
import statistics
import time

from full_eval import launch, scene_port, stop_group, PORTS
from aerodive.depth_landing import descend
from aerodive.profiles import SEARCH_MAPS, run_folder
from aerodive.sim import VEHICLE, xyz
from aerodive.skydive_only import PublicFrame, apply_decision
from aerodive.travel import ROOT, Task, load, save
from aerodive.travel_sim import TravelSimulator


SOURCE = run_folder(SEARCH_MAPS)
OUT = ROOT / "runs" / "analysis" / "pause-v36"


def snapshot(sim):
    # Do not call sim._state() here. It also latches contact for the controller.
    state = sim.rpc("getMultirotorState", VEHICLE)
    raw = state["kinematics_estimated"]
    hit = sim.rpc("simGetCollisionInfo", VEHICLE)
    return dict(timestamp=state["timestamp"], position=xyz(raw["position"]),
                velocity=xyz(raw["linear_velocity"]), orientation=xyz(raw["orientation"], "xyzw"),
                contact=hit["has_collided"], hit_stamp=hit["time_stamp"])


def dwell(sim, seconds):
    t0 = time.monotonic()
    a = snapshot(sim)
    if seconds:
        time.sleep(seconds)
    b = snapshot(sim)
    return dict(wall_s=time.monotonic()-t0, requested_s=seconds, before=a, after=b,
                clock_ns=b["timestamp"]-a["timestamp"], drift_m=math.dist(a["position"], b["position"]),
                dv_mps=math.dist(a["velocity"], b["velocity"]),
                dq=math.dist(a["orientation"], b["orientation"]),
                hit_changed=(a["hit_stamp"],a["contact"])!=(b["hit_stamp"],b["contact"]))


def replay(task, events, port, delayed, log):
    rows=[]
    with closing(TravelSimulator(port)) as sim:
        sim.skydive_only=sim.sync_start=True
        episode=[sim.begin(task)]
        basis=PublicFrame(episode[0])
        for event in events:
            n=event["step"]
            raw={key:event[key] for key in ("step","stage","predict_done","waypoint","trajectory")}
            # The same point in the real loop waits for WebRTC + inference.
            seconds = (8. if n==3 else 4. if n==len(events) else 1.5) if delayed else 0.
            check=dwell(sim,seconds)
            saved=episode[-1]["sensors"]["state"]
            cur=check["before"]
            start=time.monotonic()
            if raw["stage"]=="landing":
                reason,record=descend(sim,episode,raw,200-n+1,direct=True)
            else:
                reason,record=apply_decision(sim,episode,basis,raw)
            duration=time.monotonic()-start
            end=episode[-1]["sensors"]["state"]
            paused=snapshot(sim)
            row=dict(scene=task.folder.parent.name,delayed=delayed,step=n,wait=check,
                     stage=raw["stage"],move_wall_s=duration,reason=reason,
                     command_z_m=raw["trajectory"][4][2],actual_z_m=end["position"][2]-saved["position"][2],
                     motion_clock_s=(paused["timestamp"]-cur["timestamp"])/1e9,
                     motion_m=math.dist(cur["position"],paused["position"]),
                     state_to_pause_m=math.dist(end["position"],paused["position"]),
                     state_to_pause_s=(paused["timestamp"]-end["timestamp"])/1e9,
                     post=paused,control=record.get("controller"))
            print(json.dumps(row,allow_nan=False),file=log,flush=True)
            rows.append(row)
            if reason:
                break
    waits=[r["wait"] for r in rows]
    peak=lambda k:max(abs(w[k]) for w in waits)
    return dict(scene=rows[0]["scene"],delayed=delayed,steps=len(rows),
                reason=rows[-1]["reason"],contact=rows[-1]["post"]["contact"],
                total_wait_s=sum(w["requested_s"] for w in waits),
                speed_at_long_wait=math.hypot(*max(waits,key=lambda w:w["requested_s"])["before"]["velocity"]),
                clock_ns=peak("clock_ns"),drift_m=peak("drift_m"),dv_mps=peak("dv_mps"),dq=peak("dq"),
                contact_changes=sum(w["hit_changed"] for w in waits),
                median_motion_s=statistics.median(r["motion_clock_s"] for r in rows),
                median_motion_m=statistics.median(r["motion_m"] for r in rows),
                max_state_to_pause_m=max(r["state_to_pause_m"] for r in rows),
                end_position=rows[-1]["post"]["position"])


def main():
    if load(SOURCE/"progress.json")["status"]!="complete":
        raise RuntimeError("The five recorded tasks must be closed")
    manifest={r["scene"]:r for r in load(SOURCE/"manifest.json")}
    OUT.mkdir(parents=True,exist_ok=False)
    summaries=[]
    # These ports are private to this diagnostic process. No benchmark worker.
    PORTS[SEARCH_MAPS]=41630
    with (OUT/"samples.jsonl").open("x",encoding="utf8") as log:
        for scene in ("Carla_Town04","ModularPark"):
            seq=manifest[scene]["id"]
            task=Task.read(ROOT/"data"/scene/seq)
            record=load(SOURCE/"records"/(seq+".json"))
            session=ROOT/record["run"]/"sessions"/seq
            events=[json.loads(line) for line in (session/"events.jsonl").read_text().splitlines()]
            if len(events)>200 or any(e["predict_done"] for e in events):
                raise ValueError("Expected a recorded movement-only sequence")
            process=launch(scene,SEARCH_MAPS)
            try:
                for delayed in (False,True):
                    result=replay(task,events,scene_port(scene,SEARCH_MAPS),delayed,log)
                    print(json.dumps(result),flush=True)
                    summaries.append(result)
            finally:
                stop_group(process)
    save(OUT/"summary.json",summaries)


if __name__=="__main__":
    main()
