"""Audit the geometric diagnostics from the saved TravelUAV development exports.

Run with Python 3.10+ from any directory in this checkout. No model, simulator,
or third-party library is needed. All lengths are in metres. The object-relative
coordinates below are privileged evaluation data and are never policy inputs.
"""
import csv
import json
from collections import Counter
from math import ceil, hypot, sqrt
from pathlib import Path
from statistics import mean, median

if not __debug__:
    raise RuntimeError("Run without -O so audit assertions remain enabled.")

DATA = Path(__file__).resolve().parents[2] / "runs" / "analysis"
MAIN, PROBE = "V3.4", "V3.2"
RADIUS, DRIFT_LIMIT = 20.0, 1.5
IDS = ("002420", "003bcd", "01aac6", "056f2f", "042ea3")


def rows(suffix=""):
    with (DATA / f"skydive-v34-online-5{suffix}.csv").open(encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r["版本"] in (MAIN, PROBE)]


def export(name):
    return json.loads((DATA / name).read_text(encoding="utf-8-sig"))


def key(r):
    return r["版本"], r["任务ID"]


def episode(v, uid):
    """Boundary t is the state AFTER decision t. Action j starts at t=j-1."""
    row = summary[v, uid]
    pts = sorted((p for p in poses if key(p) == (v, uid)), key=lambda p: int(p["决策轮次"]))
    req = sorted((a for a in actions if key(a) == (v, uid)), key=lambda a: int(a["决策轮次"]))
    assert [int(p["决策轮次"]) for p in pts] == list(range(int(row["决策轮数"]) + 1))
    assert [int(a["决策轮次"]) for a in req] == [
        j for j, p in enumerate(pts) if "true" in (p["完整下降请求"], p["试降请求"])]
    assert len(req) == int(row["试降请求"]) + int(row["完整下降请求"])
    assert all(abs(hypot(float(p["水平误差_m"]), float(p["高于目标_m"])) - float(p["距实际目标_m"])) < .00121 for p in pts)
    assert abs(float(pts[-1]["距实际目标_m"]) - float(row["最终三维距离_m"])) < .00051
    for a in req:
        j = int(a["决策轮次"])
        before, after = pts[j-1], pts[j]
        assert a["下一动作"] == pts[j+1]["动作"] and a["动作"] == ("direct" if v == MAIN else "probe")
        assert before["距实际目标_m"] == a["开始三维距离_m"] and after["距实际目标_m"] == a["结束三维距离_m"]
        assert before["水平误差_m"] == a["开始水平误差_m"]
        # Boundary coordinates are rounded to millimetres. Drift is the norm of
        # the XY displacement, not the difference of two horizontal ranges.
        assert abs(float(before["高于目标_m"]) - float(after["高于目标_m"]) - float(a["实际下降_m"])) < .00101
        assert abs(float(before["水平误差_m"]) - float(after["水平误差_m"])) <= float(a["水平漂移_m"]) + .00101
    return row, pts, req


def windows(points, radius):
    return [i for i, p in enumerate(points) if float(p["水平误差_m"]) <= radius]


def main_policy():
    print("All five flights. Boundaries include t=0 and exclude the first request/terminal outcome.")
    totals, crossings, final, ne, spl = [], [], [], [], []
    for uid in pilot:
        r, pts, req = episode(MAIN, uid)
        assert len(req) <= 1 and r["实验配置"] == "skydive-reacquire"
        cut = int(req[0]["决策轮次"]) if req else int(r["决策轮数"])
        w, w_plus = (windows(pts[:cut], limit) for limit in (RADIUS, RADIUS + DRIFT_LIMIT))
        totals.append((cut, len(w), len(w_plus)))
        distance = float(r["最终三维距离_m"])
        assert abs(hypot(float(r["最终水平误差_m"]), float(r["最终高于目标_m"])) - distance) < .00002
        success = r["终止原因"] == "stop" and distance <= RADIUS
        assert success == (r["成功"] == "true")
        # The snapshot supplies only the task's reference length (rounded to mm).
        length = max(0.0, reference[uid] - RADIUS)
        expected = 100 * success * length / max(length, float(r["路径长度_m"]), 1e-12)
        assert abs(expected - float(r["SPL_pct"])) < .0003
        final.append(distance)
        ne.append(float(r["NE_m"]))
        spl.append(float(r["SPL_pct"]))
        print(f"{uid[:6]} n={cut}  W20={w}  W21.5={w_plus}  D={distance:.5f}  "
              f"NE={ne[-1]:.5f}  SPL={spl[-1]:.5f}%  {r['终止原因']}")
        if req:
            a = req[0]
            c0, c1 = float(a["下降前净空_m"]), float(a["下降后净空_m"])
            # b = signed height above the object minus measured surface clearance.
            b0, b1 = float(pts[cut-1]["高于目标_m"]) - c0, float(r["最终高于目标_m"]) - c1
            assert a["控制结果"] == "hover" and a["下一动作"] == "stop" and r["完整下降悬停达标"] == "1"
            assert 3 <= c1 <= 5 and float(a["水平漂移_m"]) <= DRIFT_LIMIT and float(a["完成时速度_mps"]) < .3
            assert success and len(pts) == cut + 2 and abs(float(a["结束三维距离_m"]) - distance) < .00051
            outside = float(a["开始三维距离_m"]) > RADIUS
            crossings.append(outside and distance <= RADIUS)
            print(f"  request={cut} segments={a['分段数']}  XY0={r['首次完整下降时水平误差_m']}  D0={a['开始三维距离_m']}  "
                  f"clearance={c0:.5f}->{c1:.5f}  b={b0:+.3f}->{b1:+.5f}  entered={crossings[-1]}")
    print("Boundaries / W20 / W21.5:", *(sum(s) for s in zip(*totals)))
    print("Episodes reaching each window:", *(sum(bool(t[k]) for t in totals) for k in (1, 2)))
    print("Requests / verified hovers / outside-to-inside:", len(crossings),
          sum(int(summary[MAIN, uid]["完整下降悬停达标"]) for uid in pilot), sum(crossings))
    print("SR count / planned OSR count:", *(sum(summary[MAIN, uid][k] == "true" for uid in pilot)
                                             for k in ("成功", "规划到达")))
    print(f"Mean D={mean(final):.6f}  median D={median(final):.5f}  "
          f"mean NE={mean(ne):.6f}  mean SPL={mean(spl):.6f}%")


def probes():
    print("\nProbe requests. First requests use one observation per flight.")
    first, all_h, stopped = {}, [], set()
    for uid in pilot:
        r, _, req = episode(PROBE, uid)
        assert req and r["实验配置"] == "skydive-probe"
        first[uid] = req[0]
        distances = [float(a["开始水平误差_m"]) for a in req]
        all_h.extend(distances)
        if r["终止原因"] == "stop":
            assert len(req) == 1 and req[0]["下一动作"] == "stop"
            stopped.add(uid)
        print(f"{uid[:6]}  count={len(req)}  first XY={distances[0]:.3f}  "
              f"first D={req[0]['开始三维距离_m']}  {r['终止原因']}")
    for label, h in (("First", [float(a["开始水平误差_m"]) for a in first.values()]), ("All", all_h)):
        print(label, "requests / XY <=20 / XY <=21.5 / XY >21.5:", len(h), sum(x <= RADIUS for x in h),
              sum(x <= RADIUS + DRIFT_LIMIT for x in h), sum(x > RADIUS + DRIFT_LIMIT for x in h))
    # An observed coincidence, not the replay selection rule.
    assert stopped == {uid for uid, a in first.items() if float(a["开始水平误差_m"]) <= RADIUS}
    return {uid: a for uid, a in first.items() if uid in stopped}


def replay(selected):
    src = export("direct-v33-offline.json")
    assert src["source_profile"] == "skydive-probe" and src["online_skydive"] is False
    assert Counter(r["id"] for r in src["records"]) == Counter(selected.keys())
    print("\nMatched-prefix controller replay, conditional on explicit probe stops.")
    print("ID       XY     height    slack   extra drop   D_old      D*        D_obs     |error|   E_raw    E_safe(mm)")
    old, new = [], []
    for r in src["records"]:
        uid = r["id"]
        a, p = selected[uid], summary[PROBE, uid]
        assert 3 <= r["final_m"] <= 5 and r["drift_m"] <= DRIFT_LIMIT and r["final_speed_mps"] < .3
        assert r["revision"] == "direct-v3.3" and r["verified"] and r["error_m"] <= .5
        h, z = float(p["最终水平误差_m"]), float(p["最终高于目标_m"])
        assert abs(hypot(h, z) - r["old_end_m"]) < .00001
        old.append(r["old_end_m"])
        new.append(r["distance_m"])
        slack = sqrt(RADIUS**2 - h**2) - abs(z)
        delta = r["down_m"] - float(a["实际下降_m"])
        star = hypot(h, z - delta)
        residual = abs(star - new[-1])
        # Both drifts measure request-start to action-end XY displacements.
        # error_m bounds the 3-D difference of the two request-start positions.
        # By the reverse triangle inequality, these three norms bound the residual.
        bound = r["error_m"] + float(a["水平漂移_m"]) + r["drift_m"]
        # Four CSV fields (h,z,probe drop,probe drift) are rounded to 1e-5 m.
        # The first three perturb D* by <= hypot(.5,1)*1e-5, the last E by .5e-5.
        safe = bound + .00002
        assert residual <= safe, uid
        print(f"{uid[:6]}  {h:7.4f}  {z:7.4f}  {slack:+7.4f}   {delta:8.5f}  {old[-1]:9.5f}  "
              f"{star:9.5f}  {new[-1]:9.5f}  {residual:8.6f}  {bound:.6f}  {ceil(1000*safe):4}")
    print(f"Mean D: {mean(old):.6f} -> {mean(new):.6f}. No policy decisions were replay-scored.")


if __name__ == "__main__":
    records, poses, actions = rows(), rows("-distances"), rows("-actions")
    summary = {key(r): r for r in records}
    pilot = [r["任务ID"] for r in records if r["版本"] == MAIN]
    assert tuple(uid[:6] for uid in pilot) == IDS
    assert len(summary) == len(records) == 10 and set(summary) == {(v, i) for v in (MAIN, PROBE) for i in pilot}
    assert all(key(r) in summary for r in poses + actions)
    reference = {r["id"]: r["reference_m"] for r in export("snapshot-29.json")}
    main_policy()
    replay(probes())
