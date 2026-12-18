"""Measure AirSim channel order with synchronous raw and PNG exposures, no policy."""
import argparse
from contextlib import closing
import io
import time

import numpy as np
from PIL import Image

from aerodive.profiles import RECOVERY_MAPS, run_folder
from aerodive.sim import VEHICLE, xyz
from aerodive.travel import ROOT, Task, load, save
from aerodive.travel_sim import CAMERAS, TravelSimulator, _camera_check


OUT = ROOT/"runs"/"analysis"/"channels-v310"


def compare(raw, png):
    if raw.shape != (256,256,3) or png.shape != raw.shape:
        raise ValueError("unexpected image dimensions")
    def error(im):
        d = np.abs(im.astype(np.int16)-png)
        return float(d.mean()), int(d.max())

    direct, max_direct = error(raw)
    swapped, max_swapped = error(raw[:,:,::-1])
    order = ("bgr" if swapped < direct and swapped <= .1*direct else
             "rgb" if direct < swapped and direct <= .1*swapped else "unknown")
    return dict(raw_mae=direct, corrected_mae=swapped, raw_max=max_direct,
                corrected_max=max_swapped, order=order)


def capture(sim, task):
    sim.skydive_only = sim.sync_start = True
    sim.begin(task)
    before = sim._state()
    requests = [dict(camera_name=camera, image_type=0, pixels_as_float=False, compress=c)
                for camera in CAMERAS for c in (False,True)]
    replies = sim.rpc("simGetImages",requests,VEHICLE,False)
    after = sim._state()
    if before["timestamp"] != after["timestamp"] or before["position"] != after["position"]:
        raise RuntimeError("simulator advanced during exposure")
    poses = [(r["time_stamp"],xyz(r["camera_position"]),xyz(r["camera_orientation"],"xyzw"))
             for r in replies]
    sync = _camera_check(poses,before,-1)
    if not sync["accepted"]:
        raise RuntimeError(f"unaligned camera exposures: {sync}")
    raw, png, readings = [], [], {}
    for i,camera in enumerate(CAMERAS):
        a,b = replies[2*i:2*i+2]
        if (a["width"],a["height"],b["width"],b["height"]) != (256,256,256,256):
            raise ValueError("bad camera size")
        wire = np.frombuffer(bytes(a["image_data_uint8"]),dtype=np.uint8).reshape(256,256,3)
        with Image.open(io.BytesIO(bytes(b["image_data_uint8"]))) as decoded:
            if decoded.format != "PNG":
                raise ValueError("expected a lossless PNG reference")
            rgb = np.asarray(decoded.convert("RGB"))
        readings[camera] = compare(wire,rgb)
        raw.append(wire)
        png.append(rgb)
    return dict(sync=sync,cameras=readings), raw, png


def measure():
    from full_eval import PORTS, launch, scene_port, stop_group
    rows = load(run_folder(RECOVERY_MAPS)/"manifest.json")
    if len(rows)!=5:
        raise ValueError("expected five scenes")
    OUT.mkdir(exist_ok=True,parents=True)
    PORTS[RECOVERY_MAPS] = 41710
    report = dict(status="measuring",scenes={})
    metrics = []
    if (OUT/"summary.json").exists():
        report = load(OUT/"summary.json")
        if report["status"]!="measuring":
            raise FileExistsError("channel measurement already complete")
    for row in rows:
        scene = row["scene"]
        if scene in report["scenes"]:
            with np.load(OUT/(scene+".npz"),allow_pickle=False) as z:
                checks = {cam:compare(a,b) for cam,a,b in zip(CAMERAS,z["wire"],z["reference"])}
            if checks != report["scenes"][scene]["cameras"] or not report["scenes"][scene]["sync"]["accepted"]:
                raise ValueError("inconsistent saved calibration")
            metrics.extend(checks.values())
            print(scene, "verified saved exposures",flush=True)
            continue
        proc = launch(scene,RECOVERY_MAPS)
        try:
            # Only the offline calibration may retry an unsynchronized start.
            # Never admit a batch that fails the original sync criteria.
            for attempt in range(4):
                try:
                    with closing(TravelSimulator(scene_port(scene,RECOVERY_MAPS))) as sim:
                        data,raw,png = capture(sim,Task.read(ROOT/"data"/scene/row["id"]))
                    break
                except RuntimeError as exc:
                    if attempt==3 or "start cameras out of sync" not in str(exc):
                        raise
                    print(scene,"retrying camera sync",attempt+1,flush=True)
                    time.sleep(.5)
            np.savez_compressed(OUT/(scene+".npz"),wire=raw,reference=png)
            report["scenes"][scene]=data
            values = list(data["cameras"].values())
            metrics.extend(values)
            print(scene, "order", [v["order"] for v in values],
                  "raw MAE",round(float(np.mean([v["raw_mae"] for v in values])),4),
                  "swapped MAE",round(float(np.mean([v["corrected_mae"] for v in values])),4),flush=True)
            save(OUT/"summary.json",report)
        finally:
            stop_group(proc)
    report.update(status="complete",pairs=len(metrics),
                  raw_mae=float(np.mean([v["raw_mae"] for v in metrics])),
                  corrected_mae=float(np.mean([v["corrected_mae"] for v in metrics])),
                  bgr=sum(v["order"]=="bgr" for v in metrics),
                  rgb=sum(v["order"]=="rgb" for v in metrics))
    save(OUT/"summary.json",report)
    print("CHANNEL_CHECK_COMPLETE",{k:v for k,v in report.items() if k!="scenes"},flush=True)


def verify():
    from aerodive.profiles import COLOR_MAPS
    from aerodive.travel_session import policy_mosaic
    from aerodive.travel_io import mosaic
    summary = load(OUT/"summary.json")
    assert summary["status"]=="complete" and len(summary["scenes"])==5
    for scene in summary["scenes"]:
        with np.load(OUT/(scene+".npz"),allow_pickle=False) as z:
            wire,ref = z["wire"],z["reference"]
        old = np.asarray(policy_mosaic(wire,RECOVERY_MAPS))
        actual = np.asarray(policy_mosaic(wire,COLOR_MAPS))
        expected = np.asarray(mosaic(ref))
        assert np.array_equal(old,np.asarray(mosaic(wire)))
        assert np.array_equal(actual,old[:,:,::-1])
        delta = float(np.abs(actual.astype(np.int16)-expected).mean())
        print(scene,"corrected Skydive mosaic MAE",delta,flush=True)
        if delta>.5 or delta>=np.abs(old.astype(np.int16)-expected).mean():
            raise ValueError("corrected stream disagrees with PNG")
        summary["scenes"][scene]["mosaic_mae"] = delta
    summary["stream_checked"]=True
    save(OUT/"summary.json",summary)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    verify() if parser.parse_args().verify else measure()
