"""Report matched, completed episodes without opening a simulator or policy session."""
import argparse
import csv
import json
import math

from aerodive.profiles import (BASELINE, LANDING, LANDING_V2, DEPTH, VERIFY, PROBE, DIRECT, REACQUIRE,
                               MAP_PROFILES, LANDING_PROTOCOLS, SOLO, evaluation_rows, run_folder,
                               RECOVERY_MAPS, ALTITUDE_MAPS, CONTEXT_MAPS, COLOR_MAPS, DESCENT_MAPS)
from aerodive.skydive_only import validate_descent
from aerodive.travel import ROOT, Task, load


def trace(points, events, target):
    # A depth landing may contain several moves and a final hover sample.
    h = [math.dist(p[:2], target[:2]) for p in points]
    z = [target[2] - p[2] for p in points]
    distances = [math.hypot(a, b) for a, b in zip(h, z)]
    nearest = distances.index(min(distances))
    i = reviews = landings = descent_moves = climb_moves = climb_commands = 0
    landing_delta = 0.
    conflicts = replans = 0
    segments = hovers = 0
    probes = probe_moves = probe_segments = probe_confirmed = 0
    probe_down = 0.
    first_probe_xy = first_landing_xy = None
    for event in events:
        if "replan_reason" in event:
            reason = event["replan_reason"]
            count = event.get("state_samples")
            if (not isinstance(reason, str) or not reason.strip()
                    or event.get("predict_done") is not False
                    or type(count) is not int or count != 0
                    or event.get("world_waypoints") != [] or "controller" in event):
                raise ValueError("a replan requires a reason and no executed movement or controller")
            # The proposal consumes a decision, but the next action begins at the same pose.
            replans += 1
            continue
        if event.get("stop_pending"):
            reviews += 1
        if event["predict_done"]:
            continue
        count = event.get("state_samples", 5)
        if not 0 <= count < len(points)-i:
            raise ValueError("invalid event sample count")
        control = event.get("controller", {})
        if control.get("mode") == "probe":
            if first_probe_xy is None:
                first_probe_xy = h[i]
            probes += 1
            probe_segments += len(control["segments"])
            probe_moves += bool(control["segments"])
            probe_down += points[i+count][2] - points[i][2]
        elif event["stage"] == "landing":
            if first_landing_xy is None:
                first_landing_xy = h[i]
            landings += 1
            probe_confirmed += control.get("mode") == "full"
            segments += len(control.get("segments", []))
            hovers += control.get("outcome") == "hover"
            try:
                validate_descent(event)
            except ValueError:
                conflicts += 1
            delta = points[i+count][2] - points[i][2]
            landing_delta += delta
            descent_moves += delta >= .5
            climb_moves += delta <= -.5
            climb_commands += event["trajectory"][4][2] < 0
        i += count
    if i+1 != len(points):
        raise ValueError("event and pose counts disagree")
    return dict(decisions=len(events), reviews=reviews, landing_moves=landings,
                landing_descents=descent_moves, landing_climbs=climb_moves,
                landing_negative_z_commands=climb_commands, v2_replan_candidates=conflicts,
                landing_net_down_m=landing_delta, depth_segments=segments, depth_hovers=hovers,
                overhead_5m=any(a <= 5 and b > 0 for a, b in zip(h,z)),
                closest_m=distances[nearest], horizontal_at_closest_m=h[nearest],
                above_at_closest_m=z[nearest], final_horizontal_m=h[-1],
                final_above_m=z[-1], final_m=distances[-1],
                probe_requests=probes, probe_moves=probe_moves, probe_segments=probe_segments,
                probe_down_m=probe_down, probe_confirmed=probe_confirmed,
                first_probe_xy_m=first_probe_xy, first_landing_xy_m=first_landing_xy,
                replans=replans)


def compare(pilot):
    rows = evaluation_rows(pilot, load(run_folder(BASELINE)/"manifest.json"))
    if pilot == DESCENT_MAPS:
        profiles = (RECOVERY_MAPS, COLOR_MAPS, DESCENT_MAPS)
    elif pilot == COLOR_MAPS:
        profiles = (RECOVERY_MAPS, COLOR_MAPS)
    elif pilot == RECOVERY_MAPS:
        profiles = (CONTEXT_MAPS, ALTITUDE_MAPS, RECOVERY_MAPS)
    elif pilot in MAP_PROFILES:
        # Each cross-map pilot compares the same five IDs up to its own revision.
        profiles = MAP_PROFILES[:MAP_PROFILES.index(pilot)+1]
    else:
        profiles = {LANDING:(SOLO, LANDING), LANDING_V2:(SOLO, LANDING, LANDING_V2),
                    DEPTH:(LANDING_V2, DEPTH), VERIFY:(DEPTH, VERIFY), PROBE:(VERIFY, PROBE),
                    DIRECT:(VERIFY, DIRECT), REACQUIRE:(VERIFY, PROBE, DIRECT, REACQUIRE)}[pilot]
    for row in rows:
        seq = row["id"]
        task = Task.read(ROOT/"data"/row["scene"]/seq)
        for profile in profiles:
            record = run_folder(profile)/"records"/(seq+".json")
            if not record.is_file():
                continue
            entry = load(record)
            folder = ROOT/entry["run"]
            meta = load(folder/"run.json")
            if (entry["profile"] != profile or entry["id"] != seq or meta["profile"] != profile
                    or meta["axes"] != "launch_frd" or meta["use_gt"] or meta["always_help"]
                    or meta.get("landing_protocol") != LANDING_PROTOCOLS.get(profile)):
                raise ValueError(f"unexpected settings for {record}")
            session = folder/"sessions"/seq
            points = [s["position"] for s in load(session/"trajectory.json")]
            with (session/"events.jsonl").open(encoding="utf8") as f:
                events = [json.loads(line) for line in f]
            metrics = entry["result"]
            details = trace(points, events, task.position)
            if (abs(details["closest_m"] - metrics["closest_m"]) > 1e-5
                    or abs(details["final_m"] - metrics["distance_to_object_m"]) > 1e-5
                    or events[-1]["termination"] != metrics["termination"]):
                raise ValueError(f"record does not match trajectory for {seq}")
            yield dict(id=seq, split=row["split"], profile=profile,
                       termination=metrics["termination"], success=metrics["success"],
                       oracle=metrics["oracle"], ne_m=metrics["ne_m"], **details)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=tuple(LANDING_PROTOCOLS), default=LANDING)
    args = parser.parse_args()
    rows = list(compare(args.profile))
    if not rows:
        raise SystemExit("No pilot or baseline results available")
    out = run_folder(args.profile)
    out.mkdir(parents=True, exist_ok=True)
    path = out/"comparison.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: round(v, 3) if type(v) is float else v for k, v in r.items()})
            print(r["id"][:6], r["profile"], "steps", r["decisions"], "reviews", r["reviews"],
                  "replans", r["replans"], "probes", r["probe_requests"], "landing", r["landing_moves"],
                  "net down %.1fm" % r["landing_net_down_m"],
                  "closest %.1fm" % r["closest_m"], "end %.1fm" % r["final_m"],
                  r["termination"], r["success"])
    print(path)


if __name__ == "__main__":
    main()
