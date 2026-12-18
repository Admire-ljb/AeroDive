"""Check V3.8 commands and telemetry after scoring. No model or simulator calls."""
import csv
import json
import math
from pathlib import Path
from statistics import mean
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]/"runs"/"analysis"


def measurements(events, states, target):
    index = 0
    origin = states[0]["position"]
    for step, event in enumerate(events, 1):
        assert event["step"] == step
        before = states[index]["position"]
        count = 0 if event["predict_done"] else event.get("state_samples", 5)
        index += count
        after = states[index]["position"]
        alt = event.get("altitude", {})
        mode = alt.get("mode")
        reason = event.get("replan_reason")
        height = origin[2] - after[2]
        error = None
        if reason:
            assert count == 0 and not event.get("world_waypoints") and not alt
        elif mode:
            assert abs(origin[2]-before[2]-alt["height_m"]) < 1e-5
            assert 0 <= alt["correction_m"] <= .8
            if mode == "hold":
                assert all(z == 0 for _,_,z in event["trajectory"])
                assert event["stage"] in ("cruise", "left", "right")
                assert count == 5 and len(event["world_waypoints"]) == 7
                for n, (x,y,z) in enumerate(event["world_waypoints"], 1):
                    desired = before[2] - alt["correction_m"]*min(1.,n/5)
                    assert abs(z-desired) < 1e-5
                    radius = math.dist(before[:2], (x,y))
                    assert abs(radius-math.hypot(*event["trajectory"][n-1][:2])) < 1e-5
                error = height - alt["target_m"]
            else:
                assert alt["correction_m"] == 0
        elif not event["predict_done"]:
            raise ValueError(f"missing altitude record at step {step}")
        yield (step, event.get("stage","stop"), mode, reason, count,
               event.get("preflight",{}).get("clearance_m"), origin[2]-before[2],
               alt.get("target_m"), alt.get("correction_m"), height, error,
               math.dist(target[:2], after[:2]), target[2]-after[2], event["termination"])
    assert index == len(states)-1


def main():
    dst = ROOT/"flight-v38-maps"
    dst.mkdir(exist_ok=True)
    errors = []
    with ZipFile(ROOT/"v38-maps-flight-samples-5.zip") as z, \
            (dst/"altitude.csv").open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.writer(out)
        writer.writerow(["地图","轮次","动作","控制模式","退回原因","新增状态数","动作前机下净空_m",
                         "动作前相对起点高度_m","设定高度_m","向上补偿指令_m","轮末相对起点高度_m",
                         "轮末平飞高度减设定值_m","轮末水平目标距离_m","轮末高于目标_m","终止原因"])
        for i, row in enumerate(json.loads(z.read("manifest.json")), 1):
            key = f"{i:02}-{row['id'][:6]}/"
            events = [json.loads(b) for b in z.read(key+"events.jsonl").splitlines()]
            states = json.loads(z.read(key+"trajectory.json"))
            target = json.loads(z.read(key+"frames.json"))["target_post_eval"]
            rows = list(measurements(events, states, target))
            for entry in rows:
                writer.writerow([row["scene"],*entry])
            # A collision can end a segment before reaching waypoint five.
            err = [abs(x[10]) for x in rows if x[10] is not None and x[-1] != "collision"]
            errors.extend(err)
            print(row["scene"], "finished holds", len(err), "mean abs error (m)",
                  round(mean(err),3) if err else None)
    if errors:
        print("total", len(errors), "mean abs error (m)", round(mean(errors),3),
              "maximum (m)", round(max(errors),3))


if __name__ == "__main__":
    main()
