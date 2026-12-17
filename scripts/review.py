"""Build an offline flight review. Run from the project root with python -m scripts.review."""
import json
import math
import os
from pathlib import Path
from aerodive.travel import ROOT, Task, load, score, summary, save

BASE = ROOT/"runs"


def thin(states):
    result = []
    for item in states:
        p = item["position"]
        if not result or math.dist(result[-1], p) >= 0.8:
            result.append([round(x, 2) for x in p])
    result.append([round(x, 2) for x in states[-1]["position"]])
    return result


def read_run(run, split):
    folder = BASE/(run+"-"+split)
    meta = load(folder/"summary.json")
    assert meta["split"] == split and meta["policy"] == run
    result = {}
    for saved in meta["episodes"]:
        seq = saved["id"]
        case = folder/"sessions"/seq
        task = Task.read(ROOT/"data"/meta["scene"]/seq)
        states = load(case/"trajectory.json")
        metrics = score(task, states, saved["termination"])
        for key in ("ne_m","spl","distance_to_object_m","path_m","closest_m","reference_m"):
            if not math.isclose(saved[key],metrics[key],abs_tol=.0001):
                raise ValueError((seq,key))
        assert saved["success"]==metrics["success"] and saved["oracle"]==metrics["oracle"]
        events = [json.loads(l) for l in (case/"events.jsonl").read_text(encoding="utf8").splitlines()]
        transport = load(case/"transport.json")
        result[seq] = dict(**metrics, scene=meta["scene"], split=split, track=thin(states),
                           gt=thin(task.reference), target=task.position, instruction=task.instruction,
                           video=(case/"camera.mp4").relative_to(BASE).as_posix(),
                           image=(case/"000.png").relative_to(BASE).as_posix(),
                           events=[[e["frame"],e["command"].get("text", e["command"]["type"]),e["status"]]
                                   for e in events], transport=transport)
    stats = summary(list(result.values()))
    for k in stats:
        assert math.isclose(meta[k], stats[k], abs_tol=1e-6)
    return result


def main():
    cases = []
    aggregate = {}
    for split in ("seen","unseen"):
        nav, fixed = [read_run(k, split) for k in ("skydive","heading")]
        assert nav.keys() == fixed.keys()
        for seq, item in nav.items():
            item["baseline"] = fixed[seq]["track"]
            item["heading_ne"] = fixed[seq]["ne_m"]
            cases.append(item)
        aggregate[split] = dict(skydive=summary(list(nav.values())),heading=summary(list(fixed.values())))
    aggregate["pilot"] = summary(cases)
    save(BASE/"pilot.json", aggregate)
    source = (ROOT/"scripts/review.html").read_text(encoding="utf8")
    raw = json.dumps(cases, separators=(",",":"), ensure_ascii=False, allow_nan=False).replace("<",r"\u003c")
    (BASE/"review.html").write_text(source.replace("__FLIGHTS__",raw),encoding="utf8")
    print(aggregate)


if __name__ == "__main__":
    main()
