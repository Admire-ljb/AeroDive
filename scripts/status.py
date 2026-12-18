"""Print a progress snapshot and optionally re-check the official metrics on finished rows."""
from pathlib import Path
import argparse
import collections
import json
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aerodive.profiles import BASELINE, PROFILES, SOLO_PROFILES, budget, run_folder, evaluation_rows


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def latest_decision(out, active):
    folder = out/"jobs"/active["split"]/active["id"]
    attempt = max(folder.glob("attempt-*"), default=None)
    if not attempt:
        return None
    events = attempt/"sessions"/active["id"]/"events.jsonl"
    if events.is_file():
        # The online worker flushes one complete line per accepted step.
        lines = events.read_bytes().splitlines(keepends=True)
        for line in reversed(lines):
            if line.endswith(b"\n"):
                return json.loads(line)
    return None


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--profile",choices=PROFILES,default=BASELINE)
    args.add_argument("--check",action="store_true",help="recompute official metrics on a fixed snapshot")
    opt = args.parse_args()
    out = run_folder(opt.profile)
    progress = read(out/"progress.json")
    manifest = read(run_folder(BASELINE)/"manifest.json")
    records = {p.stem:read(p) for p in (out/"records").glob("*.json")}
    if progress.get("profile",BASELINE) != opt.profile or any(
            r.get("profile",BASELINE) != opt.profile for r in records.values()):
        raise ValueError(f"mixed profiles under {out}")
    assert len(manifest)==len({r["id"] for r in manifest})==3005
    manifest = evaluation_rows(opt.profile, manifest)
    assert not set(records).difference(r["id"] for r in manifest)
    print("Profile",opt.profile,"| Last worker update", progress["updated"],progress["status"],progress.get("active"))
    if opt.profile in SOLO_PROFILES and progress["status"] == "running" and progress.get("active"):
        event = latest_decision(out, progress["active"])
        if event:
            print("Last decision", event["step"], "/", budget(opt.profile)[0],
                  "| Stage", event.get("stage", event["observation"]["stage"]),
                  "| Segment", event.get("segment", 0), "| Elapsed %.1f s" % event["elapsed_s"],
                  "| End", event.get("termination"))
    if progress["status"] == "auth_blocked":
        retry = progress.get("retry_at")
        print("Skydive offer failed HTTP",progress["http_status"],
              "| Retrying same episode at "+retry if retry else "| No automatic retry")
    print("Completed",len(records),"/",len(manifest),"| Remaining",len(manifest)-len(records))
    print("Reasons",dict(collections.Counter(r["result"]["termination"] for r in records.values())))
    print("Split          n / total     SR %    OSR %      NE m   SPL %")
    for split in ("seen","unseen","all"):
        scores = [v["result"] for v in records.values() if v["split"]==split or split=="all"]
        total = sum(1 for r in manifest if r["split"]==split or split=="all")
        n = len(scores)
        if n:
            def avg(field):
                return sum(s[field] for s in scores)/n
            print(f"{split:10s} {n:5d} / {total:<5d} {100*avg('success'):7.2f} {100*avg('oracle'):8.2f} "
                  f"{avg('ne_m'):9.2f} {100*avg('spl'):7.2f}")
    print("Scene                     done  prepared   total")
    for scene in progress["scenes"]:
        ids = [r["id"] for r in manifest if r["scene"]==scene]
        if not ids:
            continue
        prepared = sum((ROOT/"data"/scene/seq/"merged_data.json").exists() for seq in ids)
        print(f"{scene:24s} {sum(seq in records for seq in ids):5d} {prepared:9d} {len(ids):7d}")
    if opt.check:
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            splits = set()
            for row in records.values():
                dest = Path(tmp)/row["split"]
                dest.mkdir(exist_ok=True)
                splits.add(row["split"])
                result = row["result"]
                tag = "success_" if result["success"] else "oracle_" if result["oracle"] else ""
                name = tag+row["id"]
                source = ROOT/row["run"]/"predictions"/name
                if not source.is_dir():
                    raise FileNotFoundError(source)
                (dest/name).symlink_to(source,target_is_directory=True)
            if splits:
                subprocess.run([sys.executable,str(ROOT/"vendor/TravelUAV/utils/metric.py"),
                                "--root_dir",tmp,"--analysis_list",*sorted(splits),"--path_type_list","full"],check=True)


if __name__=="__main__":
    main()
