"""Read-only audit of the five archived AeroDive flights. Python 3.10+, no dependencies.

Run python -B paper/cvpr/trajectories.py in the AeroDive checkout. No CSV
summaries, simulator, policy, network access or archive extraction are used.
"""
import json
import re
from math import ceil, dist, hypot
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "runs/analysis/v34-flight-samples-5.zip"
MAPS = ROOT / "vendor/TravelUAV/data/meta/map_spawnarea_info.json"
IDS = ("002420", "003bcd", "01aac6", "056f2f", "042ea3")


def equal(actual, expected):
    assert abs(actual - expected) < 1e-7, (actual, expected)


def length(points):
    return sum(map(dist, points, points[1:]))


def check_crossings(uid, poses, goal):
    """Check just the plotted series and the open/filled markers in crossings.tex."""
    # Replace the last segment endpoint with its post-braking hover, not an extra segment.
    distances = [dist(p, goal) for p in poses[:-2:5] + [poses[-1]]]
    first = next(j for j, d in enumerate(distances) if d <= 20)
    last = len(distances) - 1
    assert last - first == 3, (uid, first, last)
    print(f"  plotted D (m): {' '.join(f'{d:.5f}' for d in distances)}  first <=20: {first}  hover: {last}")
    color = {"003bcd": "Sea", "01aac6": "Ochre", "056f2f": "Azure"}[uid[:6]]
    tex = Path(__file__).with_name("crossings.tex").read_text(encoding="utf-8")
    path, = re.findall(rf"\\draw\[{color},[^]]*\]\s+plot\[[^]]*\]\s+coordinates\s*\{{([^}}]+)\}}", tex)
    points = re.findall(r"\((\d+),\s*([\d.]+)\)", path)
    markers = re.findall(rf"(\d+)/([\d.]+)/{color}\b", tex)
    assert len(points) == len(distances) and len(markers) == 2
    for pairs, indices in ((points, range(len(distances))), (markers, [first, last])):
        for (x, y), j in zip(pairs, indices):
            assert int(x) == j and float(y) == round(distances[j], 5), (uid, j, y, distances[j])


def check_descent(uid, event, poses, speed, goal):
    """These three requests each ended with one brake/hold after the last segment."""
    ctrl = event["controller"]
    segments = ctrl["segments"]
    assert ctrl["mode"] == "direct" and ctrl["holds"] == 1 and 0 < len(segments) <= 40
    assert len(poses) == 5 * len(segments) + 2 and len(event["world_waypoints"]) == 7 * len(segments)
    equal(ctrl["initial_m"], segments[0]["clearance_m"])
    print(f"  request {event['step']}  D={dist(poses[0], goal):.4f} -> {dist(poses[-1], goal):.4f} m")
    for j, seg in enumerate(segments):
        h = seg["clearance_m"]
        assert h > 4.9
        delta = (h - 4) / ceil((h - 4) / 5)
        z = poses[5*j][2]
        dz = poses[5*j+5][2] - z
        equal(seg["requested_m"], delta)
        equal(seg["actual_m"], dz)
        for k in range(7):
            point = (*poses[0][:2], z + delta * (k + 1) / 5)
            equal(dist(event["world_waypoints"][7*j+k], point), 0)
        assert dz >= .2
        if j + 1 < len(segments):
            residual = segments[j+1]["clearance_m"] - (h - dz)
            assert abs(residual) <= 2.5
            label = "surface"
        else:
            residual = ctrl["final_m"] - (h - (poses[-1][2] - z))
            label = "surface+hold"
        print(f"    {j+1} H={h:.5f} requested={delta:.5f} actual={dz:.5f} "
              f"error={dz-delta:+.5f} {label}={residual:+.5f} m")
    drift = dist(poses[0][:2], poses[-1][:2])
    equal(ctrl["drift_m"], drift)
    equal(ctrl["final_speed_mps"], speed)
    equal(ctrl["down_m"], poses[-1][2] - poses[0][2])
    assert ctrl["outcome"] == "hover" and ctrl["settled"] and 3 <= ctrl["final_m"] <= 5
    assert drift <= 1.5 and speed < .3
    check_crossings(uid, poses, goal)
    print(f"  verified hover H={ctrl['final_m']:.5f} m, drift={drift:.5f} m, speed={speed:.5f} m/s, "
          f"braking dz={poses[-1][2]-poses[-2][2]:.5f} m")


def audit(archive, maps, number, row):
    uid, scene = row["id"], row["scene"]
    prefix = f"{number:02d}-{uid[:6]}/"
    raw = ROOT / "data" / scene / uid
    mark = json.loads((raw / "mark.json").read_bytes())["target"]["position"]
    areas = (a for a in maps[scene] if len(a) >= 18)
    area = min(areas, key=lambda a: dist(mark, (a[0]+1, a[1]+1, a[2]+.5)))
    goal = area[9:12]
    ref = [s["position"] for s in json.loads((raw / "merged_data.json").read_bytes())["trajectory_raw_detailed"]]
    frames = json.loads(archive.read(prefix + "frames.json"))
    result = json.loads(archive.read(prefix + "result.json"))
    states = json.loads(archive.read(prefix + "trajectory.json"))
    events = [json.loads(line) for line in archive.read(prefix + "events.jsonl").splitlines()]
    p = [s["position"] for s in states]
    assert uid == frames["id"] == result["id"] and dist(goal, frames["target_post_eval"]) < 1e-7
    assert dist(p[0], ref[0]) <= .5 and [e["step"] for e in events] == list(range(1, len(events)+1))
    sync = json.loads(archive.read(prefix + "start_sync.json"))
    first = sync[-1]
    assert 2 <= len(sync) <= 6 and first["accepted"] and first["max_error_m"] <= .10 and first["max_angle_deg"] <= 1
    assert first["camera_min"] == first["camera_max"] == first["timestamp"] == states[0]["timestamp"]
    assert first["timestamp"] > max(sync[-2]["timestamp"], sync[-2]["camera_max"])
    print(f"{uid[:6]}  {len(events)} decisions, {len(p)} poses")
    i = cycles = requests = 0
    moves = [(0, 0, "start")]
    for step, e in enumerate(events, 1):
        assert bool(e["termination"]) == (step == len(events)) and not e["stop_pending"]
        if e["predict_done"]:
            assert step > 1 and events[step-2].get("controller") and e["termination"] == "stop"
            assert not e.get("world_waypoints") and "Verified hover" in e["observation"]["refined_prompt"]
            continue
        end = i + e.get("state_samples", 5)
        if e["stage"] == "landing":
            check_descent(uid, e, p[i:end+1], hypot(*states[end]["linear_velocity"]), goal)
            assert events[step]["predict_done"]
            requests += 1
            cycles += len(e["controller"]["segments"])
        else:
            assert "controller" not in e and len(e["world_waypoints"]) == 7 and end == i + 5
            cycles += 1
        i = end
        moves.append((i, step, e["stage"]))
    assert i == len(p)-1 and len(events) <= 200 and cycles <= 200
    assert moves == [(m["sample"], m["step"], m["stage"]) for m in frames["moves"]]
    contact = states[-1]["collision"]["has_collided"]
    reason = "collision" if contact else "stop" if events[-1]["predict_done"] else "waypoint_limit"
    assert reason == result["termination"] == events[-1]["termination"]
    assert reason != "waypoint_limit" or 200 in (cycles, len(events))
    d = [dist(x, goal) for x in p]
    success = reason == "stop" and d[-1] <= 20
    planned = any(dist(w, goal) < 20 for e in events for w in e.get("world_waypoints", []))
    assert result["success"] == success and result["oracle"] == (success or planned)
    assert result["sampled_oracle"] == (success or min(d) < 20)
    a = max(length(ref) - 20, 0)
    scores = dict(path_m=length(p), reference_m=length(ref), closest_m=min(d), distance_to_object_m=d[-1],
                  ne_m=dist(p[-1], ref[-1]), spl=success * a / max(a, length(p), 1e-12))
    for name, value in scores.items():
        equal(result[name], value)
    print(f"  {reason} SR={int(success)} plan={int(result['oracle'])} sampled={int(result['sampled_oracle'])} "
          f"D={d[-1]:.5f} NE={scores['ne_m']:.5f} m SPL={100*scores['spl']:.4f}%")
    return requests


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not use -O. Audit assertions are required.")
    with ZipFile(ARCHIVE) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert tuple(row["id"][:6] for row in manifest) == IDS
        maps = json.loads(MAPS.read_bytes())
        counts = [audit(archive, maps, i, row) for i, row in enumerate(manifest, 1)]
        assert counts == [0, 1, 1, 1, 0]
    print("Verified 5 records and 3 requests. Raw depth, pre-brake final depth and settling samples "
          "are unavailable. The final surface residual includes braking. Depth estimates and settled "
          "flags are logged values. An accepted stop cannot verify semantic recognition.")
