"""TravelUAV inputs and scoring, kept outside the policy boundary."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "vendor/TravelUAV"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")


def split_ids(scene, split, repo=REPO):
    rows = load(repo/f"data/uav_dataset/{split}_valset.json")
    return sorted({r["json"].split("/")[1] for r in rows if r["json"].startswith(scene+"/")})


@dataclass(frozen=True)
class Task:
    seq: str
    folder: Path
    instruction: str
    reference: list
    asset: str
    position: list
    orientation: list
    scale: float

    @classmethod
    def read(cls, folder, repo=REPO):
        merged = load(folder/"merged_data.json")
        mark = load(folder/"mark.json")
        areas = load(repo/"data/meta/map_spawnarea_info.json")[folder.parent.name]
        target = mark["target"]["position"]
        area = min((a for a in areas if len(a) >= 18),
                   key=lambda a: math.dist(target, [a[0]+1, a[1]+1, a[2]+0.5]))
        return cls(folder.name, folder.resolve(), merged["conversations"][0]["value"].replace("<image>", "").strip(),
                   merged["trajectory_raw_detailed"], area[16], area[9:12],
                   [*area[13:16], area[12]], area[17])


def length(points):
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def score(task, states, reason, *, judge=None):
    # TravelUAV uses a spawned object's position for success and the trajectory end for NE.
    points = [s["position"] for s in states]
    gt = [s["position"] for s in task.reference]
    distances = [math.dist(p, task.position) for p in points]
    success = (reason == "stop" and distances[-1] <= 20) if judge is None else bool(judge.success)
    oracle = success or (min(distances) < 20 if judge is None else bool(judge.oracle))
    travelled = length(points)
    allowance = max(0.0, length(gt)-20.0)
    return dict(id=task.seq, termination=reason, success=success, oracle=oracle,
                ne_m=math.dist(points[-1], gt[-1]), distance_to_object_m=distances[-1],
                closest_m=min(distances), path_m=travelled, reference_m=length(gt),
                spl=float(success)*allowance/max(allowance, travelled, 1e-12))


def export(task, states, result, out):
    # Keep sessions, screenshots and aggregate files OUTSIDE the directory scanned by metric.py.
    tag = "success_" if result["success"] else "oracle_" if result["oracle"] else ""
    folder = out / "predictions" / (tag + task.seq)
    (folder/"log").mkdir(parents=True)
    save(folder/"ori_info.json", {"ori_traj_dir": str(task.folder)})
    for i, state in enumerate(states):
        save(folder/"log"/f"{i:06d}.json", {"sensors": {"state": state}})


def summary(scores):
    if not scores:
        raise ValueError("no completed episodes")
    def mean(key):
        return sum(s[key] for s in scores)/len(scores)
    return dict(n=len(scores), SR_pct=100*mean("success"), OSR_pct=100*mean("oracle"),
                NE_m=mean("ne_m"), SPL_pct=100*mean("spl"))
