"""AirSim diagnostic only. Reuse V3.8 actions, never call a policy or score a task."""
from contextlib import closing
import math

from check_clearance import moves, request
from full_eval import PORTS, launch, scene_port, stop_group
from aerodive.altitude import CruiseAltitude
from aerodive.clearance import inspect_action, rejection
from aerodive.profiles import ALTITUDE_MAPS, run_folder
from aerodive.recovery import check_after_move, tilt
from aerodive.sim import VEHICLE, pose, vec
from aerodive.skydive_only import PublicFrame, apply_decision
from aerodive.travel import ROOT, Task, load, save
from aerodive.travel_sim import TravelSimulator


SCENE = "Carla_Town07"
OUT = ROOT/"runs"/"analysis"/"recovery-v39"


def perturb(sim):
    # Controlled offline test only, far from the archived incident. Preserve
    # the real position and inject a roll at the end of the third vertical climb.
    state = sim.last_sensors["state"]
    if state["position"][2] > sim.initial["position"][2]-12:
        raise ValueError("missing the expected test altitude")
    angle = math.radians(32)/2
    kin = pose(state["position"],[math.sin(angle),0.,0.,math.cos(angle)])
    kin["linear_velocity"] = vec([0.,0.,1.])
    kin["angular_velocity"] = vec([0.,0.,0.])
    sim.rpc("simSetKinematics",kin,False,VEHICLE)
    sim.last_sensors = sim._sample("Imu")


def replay(task, events, port, *, inject):
    result = dict(injected=inject, outcome="no_trigger", actions=[])
    with closing(TravelSimulator(port)) as sim:
        sim.skydive_only = sim.sync_start = True
        ep = [sim.begin(task)]
        basis, hold = PublicFrame(ep[0]), CruiseAltitude()
        for event in events[:3 if inject else 13]:
            raw = request(event)
            assert raw["stage"] != "landing" and not raw["predict_done"]
            rejected, a = inspect_action(sim,raw)
            if rejected:
                result["outcome"] = rejected
                break
            points,meta = hold.plan(raw,ep)
            assert not rejection(dict(raw,trajectory=points), a["clearance_m"],
                                 a["speed_mps"], airborne=a["airborne"])
            reason, decision = apply_decision(sim,ep,basis,raw,execution_points=points)
            if not reason and inject and raw["step"] == 3:
                perturb(sim)
            row = dict(step=raw["step"], tilt_deg=tilt(sim.last_sensors["state"]), altitude=meta)
            result["actions"].append(row)
            if not reason:
                reason = check_after_move(sim,ep,decision)
            if "recovery" in decision:
                assert len(ep)==len(sim.states) and decision["state_samples"]==6
                result["recovery"] = decision["recovery"]
                result["outcome"] = reason or "recovered"
                break
            if reason:
                result["outcome"] = reason
                break
    print("injected" if inject else "archived",len(result["actions"]),result["outcome"],
          result.get("recovery"),flush=True)
    return result


def main():
    manifest = load(run_folder(ALTITUDE_MAPS)/"manifest.json")
    row, = [r for r in manifest if r["scene"]==SCENE]
    task = Task.read(ROOT/"data"/SCENE/row["id"])
    events = moves(ALTITUDE_MAPS,row["id"])
    assert events[13]["replan_reason"]=="invalid_clearance"
    OUT.mkdir(parents=True,exist_ok=False)
    PORTS[ALTITUDE_MAPS]=41690
    port = scene_port(SCENE,ALTITUDE_MAPS)
    summary = dict(id=row["id"],scene=SCENE,status="running")
    proc = launch(SCENE,ALTITUDE_MAPS)
    try:
        for key in ("archived","injected"):
            summary[key]=replay(task,events,port,inject=key=="injected")
            save(OUT/"summary.json",summary)
        if summary["injected"]["outcome"]!="recovered":
            raise RuntimeError("offline attitude test did not stabilize")
        summary["status"]="complete"
    finally:
        stop_group(proc)
        save(OUT/"summary.json",summary)
    print("REPLAY_COMPLETE",flush=True)


if __name__=="__main__":
    main()
