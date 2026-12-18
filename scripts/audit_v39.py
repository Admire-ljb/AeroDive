"""Offline paired audit of five cross-map flights.

Compare V3.5, V3.8 and V3.9 by default, V3.9 and V3.10 with --v310,
or V3.9 through V3.11 with --v311. Use --baselines-only to skip the newest archive.
No simulator, policy, model, or network dependencies.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
import struct
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1] / "runs" / "analysis"
CAMERAS = ["FrontCamera", "LeftCamera", "RightCamera", "RearCamera", "DownCamera"]
END = {"waypoint_limit": "轮数上限", "collision": "碰撞判停", "incomplete_descent": "下降未完成",
       "attitude_unstable": "姿态未恢复", "descent_stalled": "下降卡滞（无接触）",
       "clearance_limit": "净空重选上限", "clearance_unavailable": "净空不可用"}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def close(value, expected, label):
    check(math.isclose(value, expected, abs_tol=1e-5), f"{label} {value} != {expected}")


def tilt(state):
    x, y, z, w = state["orientation"]
    cosine = 1 - 2 * (x*x + y*y) / (x*x + y*y + z*z + w*w)
    return math.degrees(math.acos(max(-1., min(1., cosine))))


def check_altitude(event, before, origin):
    alt = event["altitude"]
    check(0 <= alt["correction_m"] <= .8, "compensation outside limits")
    close(alt["height_m"], origin[2]-before[2], "launch-relative height")
    if alt["mode"] != "hold":
        check(alt["correction_m"] == 0, "unexpected compensation")
        return None
    check(event["stage"] in ("cruise", "left", "right"), "invalid hold stage")
    for j, (x, y, z) in enumerate(event["world_waypoints"], 1):
        dx, dy, dz = event["trajectory"][j-1]
        check(dz == 0, "hold on explicit vertical motion")
        close(math.dist(before[:2], (x, y)), math.hypot(dx, dy), "horizontal radius")
        close(z, before[2]-alt["correction_m"]*min(1., j/5), "hold waypoint height")
    return alt["target_m"]


def check_descent(event, revision, frames, old, end, contact):
    control = event["controller"]
    segments = control["segments"]
    holds = control["holds"]
    check(not event.get("recovery") and len(event["world_waypoints"]) == 7*len(segments),
          "invalid descent waypoints")
    if revision < 11:
        check(end-old == 5*len(segments)+holds, "invalid descent sample count")
        return

    # A hold adds one sample and its own image. The final movement may stop
    # early, with its last real sample also serving as the last image.
    samples = []
    for j, segment in enumerate(segments, 1):
        count, tracking = segment["samples"], segment["tracking"]
        status = tracking["outcome"]
        check(type(count) is int and 1 <= count <= 5, "invalid segment sample count")
        for field in ("duplicate_ticks", "legacy_stall_windows"):
            check(type(tracking[field]) is int and tracking[field] >= 0, f"invalid {field}")
        if status == "complete":
            check(count == 5, "incomplete descent marked complete")
        else:
            check(j == len(segments) and status in ("stalled", "contact"), "invalid interrupted descent")
            reason = "descent_stalled" if status == "stalled" else "collision"
            check(event["termination"] == control["outcome"] == reason, "descent termination mismatch")
            if status == "stalled":
                check(not contact, "descent stall with recorded contact")
        samples.append(count)
    if event["termination"] == "descent_stalled" or control["outcome"] == "descent_stalled":
        check(segments and segments[-1]["tracking"]["outcome"] == "stalled", "untracked descent stall")
    check(event["state_samples"] == sum(samples)+holds, "invalid descent sample count")
    borders = [i for i in frames if old <= i <= end]
    widths = [b-a for a, b in zip(borders, borders[1:])]
    check(sorted(widths) == sorted(samples + [1]*holds)
          and (not samples or samples[-1] == 5 or widths[-1] == samples[-1]),
          "descent images do not match segment samples")


def events_summary(events, states, meta, revision, *, descent_stats=False):
    pos = [s["position"] for s in states]
    target = meta["target_post_eval"]
    xy = [math.dist(p[:2], target[:2]) for p in pos]
    up = [target[2]-p[2] for p in pos]
    frames = meta["frames"]
    check(frames == sorted(set(frames)) and frames[0] == 0 and frames[-1] == len(pos)-1,
          "invalid frame indices")
    moves = {m["step"]: m for m in meta["moves"]}
    check(len(moves) == len(meta["moves"]) and moves[0]["sample"] == 0, "invalid move index")
    index = 0
    search = [(0, pos[0][:2])]
    near, landings, revisits, replans = [], [], [], []
    holds, interrupted, recoveries = [], [], []
    descent_contacts = repeated_samples = 0
    for step, e in enumerate(events, 1):
        check(e["step"] == step and bool(e["termination"]) == (step == len(events)),
              f"step {step} sequence or termination")
        plans, control, recovery = e.get("world_waypoints", []), e.get("controller"), e.get("recovery")
        if e["termination"] == "descent_stalled":
            check(revision == 11 and e.get("stage") == "landing" and control, "stall outside descent")
        if e["predict_done"] or e.get("replan_reason"):
            check(not plans and not recovery and not control and not e.get("state_samples"),
                  f"step {step} stationary decision changed state")
            if e.get("replan_reason"):
                check(not e["predict_done"] and e["state_samples"] == 0, "invalid rejection")
                replans.append(f"{step} {e['replan_reason']}")
            continue

        old = index
        count = e.get("state_samples", 5)
        index += count
        check(0 <= count and index < len(pos) and index in frames and moves[step]["sample"] == index
              and moves[step]["stage"] == e["stage"],
              f"step {step} samples and images differ")
        if e["stage"] == "landing":
            contact = any(s["collision"]["has_collided"] for s in states[old+1:index+1])
            descent_contacts += int(contact)
            if descent_stats:
                # Count stored repeats separately from clock ticks filtered out
                # by the V3.11 controller before saving the trajectory.
                repeated_samples += sum(states[i]["timestamp"] == states[i-1]["timestamp"]
                                        for i in range(old+1, index+1))
            check_descent(e, revision, frames, old, index, contact)
            close(control["down_m"], pos[index][2]-pos[old][2], "descent")
            close(control["drift_m"], math.dist(pos[old][:2], pos[index][:2]), "descent drift")
            landings.append((step, old, control))
        else:
            check(not control and len(plans) == 7 and count == (6 if recovery else 5),
                  f"step {step} invalid search motion")
            if xy[old] <= 5 and up[old] > 0:
                near.append((step, old))
            if any(step-j >= 10 and math.dist(pos[index][:2], p) <= 5 for j, p in search):
                revisits.append(step)
            search.append((step, pos[index][:2]))

        level = check_altitude(e, pos[old], pos[0]) if revision >= 8 else None
        if control:
            continue
        # Sample five ends the interrupted action, sample six is the recovery.
        # Apply the V3.9 thresholds retrospectively to separate earlier disturbances.
        motion = old + 5
        angle = tilt(states[motion])
        speed = math.hypot(*states[motion]["linear_velocity"])
        disturbed = angle >= 25 or speed >= 2.5
        if revision >= 9 and e["termination"] != "collision":
            check(disturbed == bool(recovery), f"step {step} recovery trigger")
        if recovery or disturbed or e["termination"] == "collision":
            mode = e.get("altitude", {}).get("mode", "")
            error = "" if level is None else f" 高度偏差{pos[0][2]-pos[motion][2]-level:+.2f}m"
            interrupted.append(f"第{step}轮 {e['stage']} {mode} 采样{motion} "
                               f"倾角{angle:.1f}° 速度{speed:.2f}m/s{error}")
        elif level is not None:
            holds.append(abs(pos[0][2]-pos[index][2]-level))
        if recovery:
            check(revision >= 9 and moves[step]["motion_sample"] == motion and motion in frames
                  and isinstance(recovery["settled"], bool), f"step {step} recovery samples")
            close(recovery["tilt_before_deg"], angle, "pre-recovery tilt")
            close(recovery["tilt_after_deg"], tilt(states[index]), "post-recovery tilt")
            close(recovery["drift_m"], math.dist(pos[motion][:2], pos[index][:2]), "recovery drift")
            clearance = recovery["clearance_m"]
            recoveries.append(
                f"第{step}轮 采样{index} {'稳定' if recovery['settled'] else '未稳定'} "
                f"倾角{recovery['tilt_before_deg']:.1f}°→{recovery['tilt_after_deg']:.1f}° "
                f"漂移{recovery['drift_m']:.2f}m 净空"
                + ("未知" if clearance is None else f"{clearance:.2f}m"))
    check(index+1 == len(pos), "unused trajectory samples")
    check(len(moves) == len(search)+len(landings), "unused motion indices")
    if events[-1]["termination"] == "stop":
        check(events[-1]["predict_done"] and landings and landings[-1][0] == len(events)-1,
              "stop without preceding descent")
        c = landings[-1][2]
        check(c["mode"] == "direct" and c["outcome"] == "hover" and c["settled"]
              and 3 <= c["final_m"] <= 5 and c["drift_m"] <= 1.5 and c["final_speed_mps"] < .3,
              "stop without verified hover")
    closest = xy.index(min(xy))
    contacts = [i for i, s in enumerate(states) if s["collision"]["has_collided"]]
    summary = {
        "轮次": len(events), "采样数": len(pos), "终点水平_m": xy[-1], "终点高于目标_m": up[-1],
        "最小水平_m": xy[closest], "水平最近时高于目标_m": up[closest],
        "水平5米内上方未选下降的搜索轮数": len(near),
        "上述首轮": near[0][0] if near else None,
        "上述首轮高于目标_m": up[near[0][1]] if near else None,
        "下降轮数": len(landings), "末次下降前水平_m": xy[landings[-1][1]] if landings else None,
        "末次下降前高于目标_m": up[landings[-1][1]] if landings else None,
        "末次下降后净空_m": landings[-1][2]["final_m"] if landings else None,
        "搜索轮数": len(search)-1, "水平5米内间隔至少10轮重访数": len(revisits),
        "AirSim接触采样数": len(contacts), "首次接触采样": contacts[0] if contacts else None,
        "终点倾角_度": tilt(states[-1]), "重连数": max(e.get("segment", 0) for e in events),
        "退回重选": " | ".join(replans), "正常平飞轮数": len(holds),
        "正常平飞平均绝对误差_m": mean(holds) if holds else None, "恢复次数": len(recoveries),
        "异常或中断的控制事件": " | ".join(interrupted), "姿态恢复": " | ".join(recoveries),
    }
    if descent_stats:
        controls = [c for _, _, c in landings]
        segments = [s for c in controls for s in c["segments"]]
        tracked = [s["tracking"] for s in segments if "tracking" in s]
        summary.update({
            "下降段数": len(segments), "下降段采样数_不含悬停": sum(s.get("samples", 5) for s in segments),
            "下降净位移_m": sum(c["down_m"] for c in controls),
            "下降后悬停达标轮数": sum(c["outcome"] == "hover" for c in controls),
            "下降接触轮数": descent_contacts,
            "下降碰撞判停轮数": sum(c["outcome"] == "collision" for c in controls),
            "下降卡滞判停轮数": sum(c["outcome"] == "descent_stalled" for c in controls),
            "下降记录相邻同时间戳数": repeated_samples,
            "下降不足5采样段数": sum(s.get("samples", 5) < 5 for s in segments),
            "下降跟踪接触段数": sum(t["outcome"] == "contact" for t in tracked) if revision == 11 else None,
            "下降重复时间戳次数": sum(t["duplicate_ticks"] for t in tracked) if revision == 11 else None,
            "旧卡滞判据触发窗口数": sum(t["legacy_stall_windows"] for t in tracked) if revision == 11 else None,
            "触发旧判据仍完成的下降段数": sum(t["legacy_stall_windows"] > 0 and t["outcome"] == "complete"
                                               for t in tracked) if revision == 11 else None,
        })
    return summary


def audit(z, revision, number, row, paired, *, color_pair=False, descent_stats=False):
    key = f"{number:02}-{row['id'][:6]}/"
    def read(name):
        return json.loads(z.read(key+name+".json"))
    meta, states, run = read("frames"), read("trajectory"), read("run")
    result, measures = read("result"), read("measures")
    events = [json.loads(line) for line in z.read(key+"events.jsonl").splitlines()]
    check(row["id"] == meta["id"] == result["id"] and run["ids"] == [row["id"]]
          and row["scene"] == run["scene"] and row["split"] == run["split"] == meta["split"],
          "incorrect task identity")
    sync = read("start_sync")[-1]
    check(run["policy"] == run["decision_source"] == "skydive" and run["turns"] == 200
          and run["landing_protocol"].startswith(f"depth-v3.{revision}-")
          and run["require_verified_hover"] and run["start_camera_sync"] and sync["accepted"]
          and not any(run[k] for k in ("use_gt", "always_help", "stop_model", "trajectory_model")),
          "inconsistent evaluation settings")
    if revision == 10:
        check(run["profile"] == "skydive-color-maps" and run["landing_protocol"] == "depth-v3.10-color"
              and run.get("color_order") == "bgr_to_rgb", "incorrect V3.10 color settings")
    if revision == 11:
        check(run["profile"] == "skydive-descent-maps" and run["landing_protocol"] == "depth-v3.11-descent"
              and run.get("color_order") == "bgr_to_rgb" and run["controller_revision"] == "direct-v3.11",
              "incorrect V3.11 descent settings")
        if "descent_progress" in run:
            check(run["descent_progress"] == {"progress_m": .1, "stall_sim_s": 2.},
                  "incorrect V3.11 progress thresholds")
    check(meta["cameras"] == CAMERAS and all(key+f"frames/{i:06}.jpg" in z.NameToInfo for i in meta["frames"]),
          "missing camera or frame")
    points, target = [s["position"] for s in states], meta["target_post_eval"]
    conditions = (meta["instruction"], target, points[0], states[0]["orientation"], run["versions"],
                  result["reference_m"], run["axes"], run["hover_m"])
    if color_pair or descent_stats:
        if revision == 9:
            check(run["profile"] == "skydive-recovery-maps" and run["landing_protocol"] == "depth-v3.9-recovery",
                  "incorrect V3.9 baseline")
        conditions += (meta["reference_endpoint_post_eval"],
                       run["landing_controller"], run["attitude_recovery"], run["level_hold"],
                       run["clearance_check"])
    if descent_stats:
        if revision < 11:
            check(run["controller_revision"] == "direct-v3.3", "incorrect baseline descent controller")
        check(sync["camera_min"] == sync["camera_max"] == sync["timestamp"] == states[0]["timestamp"]
              and sync["max_error_m"] <= .10 and sync["max_angle_deg"] <= 1., "first camera alignment")
        with z.open(key+"000.png") as image:
            check(image.read(24) == b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + struct.pack(">II", 1280, 720),
                  "incorrect first video frame")
        conditions += (events[0]["observation"],)
    elif color_pair:
        conditions += (run["controller_revision"],)
    check(paired.setdefault(row["id"], conditions) == conditions, "different instruction, target or launch")
    summary = events_summary(events, states, meta, revision, descent_stats=descent_stats)
    if descent_stats:
        summary.update({"首帧位置最大误差_m": sync["max_error_m"], "首帧角度最大误差_度": sync["max_angle_deg"]})
    distances = [math.dist(p, target) for p in points]
    path = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    reason = events[-1]["termination"]
    success = reason == "stop" and distances[-1] <= 20
    planned = any(math.dist(p, target) < 20 for e in events for p in e.get("world_waypoints", []))
    allowance = max(0., result["reference_m"]-20)
    spl = float(success)*allowance/max(allowance, path, 1e-12)
    check(reason == result["termination"] and success == result["success"]
          and (success or planned) == result["oracle"]
          and (success or min(distances) < 20) == result["sampled_oracle"], "result flags")
    for field, expected in [("distance_to_object_m", distances[-1]), ("closest_m", min(distances)),
                            ("path_m", path), ("spl", spl)]:
        close(result[field], expected, field)
    for field, expected in [("final_m", distances[-1]), ("closest_m", min(distances)),
                            ("landing_moves", summary["下降轮数"]), ("decisions", len(events)),
                            ("final_horizontal_m", summary["终点水平_m"]), ("final_above_m", summary["终点高于目标_m"])]:
        close(measures[field], expected, field)
    endpoint = meta.get("reference_endpoint_post_eval")
    if endpoint is not None:
        paired[row["id"], "endpoint"] = endpoint
    paired[row["id"], revision] = points[-1]
    description = ("成功" if success else "超距误停") if reason == "stop" else END.get(reason, reason)
    return {"地图": row["scene"], "版本": f"V3.{revision}", "分组": row["split"], "任务ID": row["id"],
            "结果": description, "终止代码": reason, "成功": success, "规划OSR": result["oracle"],
            "实飞OSR": result["sampled_oracle"], "SPL_pct": 100*spl, "NE_m": result["ne_m"],
            "终点距离_m": distances[-1], "最近距离_m": min(distances), "航程_m": path, **summary}


def report(rows):
    print("距离单位为米。高度差为终点高于目标的距离，净空由下视深度测得。")
    for group in zip(*rows):
        print(group[0]["地图"], group[0]["任务ID"][:6])
        for r in group:
            parts = [f"{r['版本']} {r['轮次']}轮 {r['结果']}",
                     f"终点{r['终点距离_m']:.1f}（水平{r['终点水平_m']:.1f}，高度差{r['终点高于目标_m']:+.1f}）"]
            if r["末次下降后净空_m"] is not None:
                parts.append(f"下降后净空{r['末次下降后净空_m']:.1f}")
            if "下降段数" in r and r["下降轮数"]:
                parts.append(f"下降{r['下降轮数']}轮{r['下降段数']}段，净降{r['下降净位移_m']:.1f}")
                if r["下降记录相邻同时间戳数"]:
                    parts.append(f"下降记录连续重复时间戳{r['下降记录相邻同时间戳数']}次")
                if r["旧卡滞判据触发窗口数"]:
                    parts.append(f"旧判据触发{r['旧卡滞判据触发窗口数']}个窗口")
            if r["上述首轮"] and not r["成功"]:
                parts.append(f"水平5米内有{r['水平5米内上方未选下降的搜索轮数']}轮未选下降"
                             f"（首轮#{r['上述首轮']}，高出{r['上述首轮高于目标_m']:.1f}）")
            parts.append(f"重访{r['水平5米内间隔至少10轮重访数']}/{r['搜索轮数']}")
            if r["AirSim接触采样数"] or r["终止代码"] in ("collision", "descent_stalled"):
                parts.append(f"接触记录{r['AirSim接触采样数']}个采样")
            if r["退回重选"]:
                parts.append(f"退回{r['退回重选']}，终点倾角{r['终点倾角_度']:.1f}°")
            print("  " + "，".join(parts))
            if r["异常或中断的控制事件"]:
                print("    异常或中断", r["异常或中断的控制事件"])
            if r["恢复次数"]:
                print("    恢复", r["姿态恢复"])
    for batch in rows:
        holds = sum(r["正常平飞轮数"] for r in batch)
        abs_error = sum(r["正常平飞轮数"]*(r["正常平飞平均绝对误差_m"] or 0.) for r in batch)
        print(batch[0]["版本"], f"成功 {sum(r['成功'] for r in batch)}/5，"
              f"OSR {mean(r['规划OSR'] for r in batch):.0%}，NE {mean(r['NE_m'] for r in batch):.2f} m，"
              f"SPL {mean(r['SPL_pct'] for r in batch):.2f}%，姿态恢复 {sum(r['恢复次数'] for r in batch)} 次"
              + (f"，正常平飞 {holds} 轮，高度平均绝对误差 {abs_error/holds:.3f} m" if holds else ""))
        if "下降段数" in batch[0]:
            print(f"  下降 {sum(r['下降段数'] for r in batch)} 段，"
                  f"悬停达标 {sum(r['下降后悬停达标轮数'] for r in batch)} 轮，"
                  f"下降接触 {sum(r['下降接触轮数'] for r in batch)} 轮，"
                  f"下降碰撞判停 {sum(r['下降碰撞判停轮数'] for r in batch)} 轮，"
                  f"下降卡滞判停 {sum(r['下降卡滞判停轮数'] for r in batch)} 轮")
            if batch[0]["下降重复时间戳次数"] is not None:
                print(f"  重复时间戳 {sum(r['下降重复时间戳次数'] for r in batch)} 次，"
                      f"旧判据触发 {sum(r['旧卡滞判据触发窗口数'] for r in batch)} 个窗口，"
                      f"触发旧判据仍完成 {sum(r['触发旧判据仍完成的下降段数'] for r in batch)} 段")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--v310", action="store_true", help="compare V3.9 with V3.10 on the same five tasks")
    group.add_argument("--v311", action="store_true", help="compare V3.9, V3.10 and V3.11 on the same five tasks")
    parser.add_argument("--baselines-only", action="store_true",
                        help="validate earlier versions without writing a CSV")
    args = parser.parse_args()
    revisions = (9, 10, 11) if args.v311 else (9, 10) if args.v310 else (5, 8, 9)
    if args.baselines_only:
        revisions = revisions[:-1]
    rows, paired, manifest = [], {}, None
    for n in revisions:
        path = ROOT / f"v3{n}-maps-flight-samples-5.zip"
        if not path.exists():
            parser.error(f"missing {path.name}")
        with ZipFile(path) as z:
            check(z.testzip() is None, f"CRC {path.name}")
            items = json.loads(z.read("manifest.json"))
            if manifest is None:
                manifest = items
                check(len(items) == len({r["id"] for r in items}) == 5, "expected five unique tasks")
            check(items == manifest, f"manifest mismatch {path.name}")
            batch = []
            for i, row in enumerate(items, 1):
                try:
                    batch.append(audit(z, n, i, row, paired, color_pair=args.v310, descent_stats=args.v311))
                except (KeyError, IndexError, ValueError) as exc:
                    raise ValueError(f"V3.{n} {row['scene']} {row['id']}: {exc}") from exc
            rows.append(batch)
    for n, batch in zip(revisions, rows):
        for r in batch:
            endpoint = paired.get((r["任务ID"], "endpoint"))
            r["NE已复核"] = endpoint is not None
            if endpoint is not None:
                close(r["NE_m"], math.dist(paired[r["任务ID"], n], endpoint), "NE")
    if not all(r["NE已复核"] for r in rows[-1]):
        print("缺参考终点的任务沿用档案 NE，未独立复算。")
    report(rows)
    if not args.baselines_only:
        path = ROOT / f"flight-v3{revisions[-1]}-maps" / "diagnostics.csv"
        path.parent.mkdir(exist_ok=True)
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0][0].keys())
            writer.writeheader()
            for group in zip(*rows):
                for r in group:
                    writer.writerow({k: round(v, 5) if type(v) is float else v for k, v in r.items()})
        print(path)


if __name__ == "__main__":
    main()
