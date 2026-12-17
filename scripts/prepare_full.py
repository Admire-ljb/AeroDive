"""Prepare only official evaluation episodes. Resume per file, map volume and episode."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import runpy
import struct
import subprocess
import sys
import tempfile
import time
import traceback

from prepare_island import (DL, ROOT, TRAVEL, VOLUME, get_range, read_directory, episode_files)

OUT = ROOT/"runs/full"
SCENES = ["TropicalIsland", "ModernCityMap", "ModularPark", "NewYorkCity", "NYCEnvironmentMegapa",
          "Carla_Town01", "Carla_Town04", "Carla_Town05", "Carla_Town06", "Carla_Town07",
          "Carla_Town10HD", "Carla_Town15"]


def write(path, value):
    tmp = path.with_suffix(f".{os.getpid()}.part")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def manifest():
    OUT.mkdir(exist_ok=True, parents=True)
    entries = []
    for split in ("seen", "unseen"):
        rows = json.loads((TRAVEL/f"data/uav_dataset/{split}_valset.json").read_text())
        grouped = defaultdict(set)
        for row in rows:
            scene, seq, name = row["json"].split("/")
            if scene not in SCENES or name != "merged_data.json" or not seq.replace("-", "").isalnum():
                raise ValueError(row)
            grouped[scene].add(seq)
        for scene in SCENES:
            for i, seq in enumerate(sorted(grouped[scene])):
                entries.append(dict(scene=scene, split=split, id=seq, offset=i))
    if len(entries) != 3005 or len({x["id"] for x in entries}) != len(entries):
        raise ValueError("Unexpected split or duplicate id")
    write(OUT/"manifest.json", entries)
    return entries


def listing(name, stem):
    meta = DL/(name + ".json")
    if not meta.exists():
        url = "https://huggingface.co/api/datasets/wangxiangyu0814/" + name + "/tree/main?limit=500"
        raw = subprocess.check_output(["curl", "-fsSL", "--retry", "4", "--max-time", "90", url])
        write(meta, json.loads(raw))
    files = sorted((r for r in json.loads(meta.read_text()) if r["path"].startswith(stem + ".z")),
                   key=lambda r: r["path"])
    if not files or files[-1]["path"] != stem+".zip":
        raise ValueError(f"missing volume {stem}")
    return files


def fetch_blocks(resource, dest, start, end, workers):
    if dest.exists() and dest.stat().st_size == end-start:
        return
    tmp = dest.with_suffix(dest.suffix+".partial")
    block = 32 << 20
    resume = dest.with_suffix(dest.suffix+".resume")
    done = set(resume.read_text().splitlines()) if resume.exists() and tmp.exists() else set()
    with tmp.open("r+b" if tmp.exists() else "w+b") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        f.truncate(end-start)
        def download(begin):
            stop = min(begin+block, end)
            buf = get_range("", 0, begin, stop, filename=resource)
            n = os.pwrite(f.fileno(), buf, begin-start)
            if n != stop-begin:
                raise IOError("short write")
            return begin
        pending = [pool.submit(download, b) for b in range(start, end, block) if str(b) not in done]
        with resume.open("a") as index:
            for item in as_completed(pending):
                print(item.result(), file=index, flush=True)
    tmp.replace(dest)
    resume.unlink(missing_ok=True)


def directory(scene, files):
    if any(x["size"] != VOLUME for x in files[:-1]):
        raise ValueError("Unexpected split size")
    last = files[-1]
    resource = "TravelUAV/resolve/main/" + last["path"]
    dest = DL/(scene+".dir")
    if not dest.exists():
        end = last["size"]
        tail = get_range("", 0, end-65536, end, filename=resource)
        index = tail.rfind(b"PK\x06\x06")
        if index >= 0:
            _, _, _, _, disk, origin, _, _, size, start = struct.unpack_from("<4sQ2H2L4Q",tail,index)
        else:
            index = tail.rfind(b"PK\x05\x06")
            _, disk, origin, _, _, size, start, _ = struct.unpack_from("<4s4H2LH",tail,index)
        if origin != disk or disk != len(files)-1 or start+size > end:
            raise ValueError("ZIP directory spans multiple volumes")
        fetch_blocks(resource, dest, start, start+size, 3)
    return dest


def generator():
    saved, argv = random.seed, sys.argv
    try:
        sys.argv = ["generate_merged_json.py"]
        return runpy.run_path(str(TRAVEL/"Model/LLaMA-UAV/tools/generate_merged_json.py"))["merge_map_logs"]
    finally:
        random.seed, sys.argv = saved, argv


def tasks(scene, rows, merge, workers):
    files = listing("TravelUAV", scene)
    ids = [row["id"] for row in rows if row["scene"] == scene]
    root = ROOT/"data"/scene
    needed = {seq: [] for seq in ids if not (root/seq/"merged_data.json").is_file()}
    if not needed:
        return []
    path = directory(scene, files)
    print(time.ctime(), scene, len(needed), "pending", flush=True)
    for m in read_directory(path):
        parts = m.name.split("/", 2)
        if len(parts) == 3 and parts[0] == scene and parts[1] in needed:
            if parts[2] in ("mark.json","object_description.json") or parts[2].startswith(("log/","frontcamera/")):
                needed[parts[1]].append(m)
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        work = {pool.submit(episode_files, item, files):item[0] for item in needed.items()}
        for item in as_completed(work):
            seq = work[item]
            folder = root/seq
            try:
                item.result()
                json.loads((folder/"mark.json").read_text())
                random.seed(1)
                # Only expose a fully prepared task to the independent evaluation process.
                with tempfile.TemporaryDirectory(dir=DL) as stage:
                    inputs = Path(stage)/seq
                    inputs.mkdir()
                    for part in ["log", "frontcamera", "object_description.json"]:
                        (inputs/part).symlink_to(folder/part)
                    merge(stage)
                    data = json.loads((inputs/"merged_data.json").read_text())
                    data["image_feature_path"] = str(folder/"feature.tensor")
                    write(folder/"merged_data.json", data)
            except Exception as exc:
                failed.append(seq)
                print("task error", scene, seq, repr(exc), flush=True)
    return failed


def environments(group, workers):
    files = listing("TravelUAV_env", group)
    for r in files:
        dest = DL/r["path"]
        print(time.ctime(), "checking", dest.name, flush=True)
        for trial in range(3):
            fetch_blocks("TravelUAV_env/resolve/main/"+dest.name, dest, 0, r["size"], workers)
            h = hashlib.sha256()
            with dest.open("rb") as f:
                for buf in iter(lambda: f.read(8 << 20), b""):
                    h.update(buf)
            if h.hexdigest() == r["lfs"]["oid"]:
                print("verified",dest.name,h.hexdigest(),flush=True)
                break
            dest.rename(dest.with_suffix(dest.suffix+f".invalid-{time.time_ns()}"))
        else:
            raise IOError(dest)
    # Do not overwrite the active TropicalIsland installation or its runtime state.
    where = ROOT/"envs"
    where.mkdir(exist_ok=True)
    cmd = ["7z","x","-y","-aos","-bsp0",str(DL/(group+".zip")),f"-o{where}"]
    if group == "closeloop_envs":
        cmd.extend(["-x!closeloop_envs/TropicalIsland/*", "-x!closeloop_envs/TropicalIsland.sh"])
    subprocess.run(cmd,check=True)
    for scene in SCENES:
        if scene.startswith("Carla_") != (group=="carla_town_envs"):
            continue
        if scene.startswith("Carla_"):
            exe = where/group/scene[6:]/"LinuxNoEditor/CarlaUE4.sh"
        else:
            exe = where/group/(scene+".sh")
        if not exe.is_file():
            raise FileNotFoundError(exe)
    (where/(group+".ready")).touch()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["tasks","envs","manifest"])
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    rows = manifest()
    if args.action == "manifest":
        return
    DL.mkdir(exist_ok=True)
    merge = generator() if args.action == "tasks" else None
    todo = SCENES[:] if merge else ["closeloop_envs", "carla_town_envs"]
    for attempt in range(6):
        failed = []
        for scene in todo:
            try:
                if merge:
                    errors = tasks(scene, rows, merge, args.workers)
                    write(OUT/(scene+".missing.json"), errors)
                    if errors:
                        failed.append(scene)
                elif not (ROOT/"envs"/(scene+".ready")).is_file():
                    environments(scene,args.workers)
            except Exception:
                traceback.print_exc()
                failed.append(scene)
        if not failed:
            print("COMPLETE", args.action, flush=True)
            return
        todo = failed
        time.sleep(min(60*(attempt+1),300))
    raise SystemExit("not prepared: "+str(todo))


if __name__ == "__main__":
    main()
