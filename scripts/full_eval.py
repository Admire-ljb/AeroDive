"""Serial, resumable evaluation of both TravelUAV splits. Run inside tmux on Linux."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback

from prepare_full import OUT, SCENES, manifest, write, ROOT
from aerodive.travel import load, summary, REPO

PORT = 41561
RUNS = ROOT/"runs"
STOP = OUT/"PAUSE"


def time_string():
    return time.strftime("%Y-%m-%d %H:%M:%S %z")


def running(name):
    return subprocess.run(["tmux","has-session","-t","="+name],capture_output=True).returncode == 0


def ready(row):
    scene = row["scene"]
    if scene != "TropicalIsland":
        group = "carla_town_envs" if scene.startswith("Carla_") else "closeloop_envs"
        if not (ROOT/"envs"/(group+".ready")).is_file():
            return False
    folder = ROOT/"data"/scene/row["id"]
    return (folder/"merged_data.json").is_file() and (folder/"mark.json").is_file()


def adopt(folder, row, completed):
    seq = row["id"]
    result = folder/"sessions"/seq/"result.json"
    if seq in completed or not result.is_file():
        return
    meta, metrics = load(folder/"run.json"), load(result)
    if not (meta["policy"] == "skydive" and meta["split"] == row["split"]
            and meta["scene"] == row["scene"] and seq in meta["ids"] and seq == metrics["id"]
            and meta["turns"] == 32 and meta["seconds"] == 240):
        raise ValueError(f"configuration mismatch {result}")
    prefix = "success_" if metrics["success"] else "oracle_" if metrics["oracle"] else ""
    pred = folder/"predictions"/(prefix+seq)
    if not (pred/"ori_info.json").exists():
        return
    # A process interrupted halfway through exporting states must not count as complete.
    if len(list((pred/"log").glob("*.json"))) != len(load(result.parent/"trajectory.json")):
        return
    link = OUT/"predictions"/row["split"]/pred.name
    link.parent.mkdir(exist_ok=True, parents=True)
    if not link.is_symlink():
        link.symlink_to(pred, target_is_directory=True)
    if link.resolve() != pred.resolve():
        raise RuntimeError("inconsistent prediction link")
    record = dict(**row, result=metrics, run=str(folder.relative_to(ROOT)), imported=time_string())
    write(OUT/"records"/(seq+".json"), record)
    completed[seq] = record
    print(time_string(),len(completed),row["split"],seq,metrics["termination"],metrics["success"],flush=True)


def import_batches(index, completed):
    for prefix in ["skydive","next"]:
        for split in ["seen","unseen"]:
            base = RUNS/(prefix+"-"+split)
            if (base/"run.json").is_file():
                for seq in load(base/"run.json")["ids"]:
                    adopt(base,index[seq],completed)


def report(rows, completed, status, active=None, **extra):
    def group(selected):
        done = [completed[row["id"]]["result"] for row in selected if row["id"] in completed]
        return dict(total=len(selected), completed=len(done), successes=sum(r["success"] for r in done),
                    metrics=summary(done) if done else None)
    info = dict(updated=time_string(),status=status,active=active,
                overall=group(rows),splits={s:group([r for r in rows if r["split"]==s]) for s in ["seen","unseen"]},
                scenes={s:group([r for r in rows if r["scene"]==s]) for s in SCENES},**extra)
    write(OUT/"progress.json",info)


def stop_group(p):
    if p is None or p.poll() is not None:
        return
    try:
        os.killpg(p.pid,signal.SIGTERM)
        p.wait(timeout=18)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,signal.SIGKILL)
        p.wait(timeout=10)
    except ProcessLookupError:
        pass


def release_initial_scene():
    pidfile = ROOT/"logs/ue.pid"
    if not pidfile.exists():
        return
    pid = int(pidfile.read_text())
    cmd = Path(f"/proc/{pid}/cmdline")
    if cmd.exists() and os.getpgid(pid) == pid:
        args = cmd.read_bytes().split(b"\x00")
        if (os.fsencode(ROOT/"envs/closeloop_envs/TropicalIsland.sh") in args and
                os.fsencode("-settings="+str(ROOT/"logs/airsim-41551.json")) in args):
            os.killpg(pid,signal.SIGTERM)
            print("Released initial AeroDive scene",pid,flush=True)


def launch(scene):
    print(time_string(),"launch",scene,flush=True)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", PORT))
    with (ROOT/"logs"/(scene+".ue.log")).open("ab") as log:
        proc = subprocess.Popen([sys.executable,"scripts/launch.py","--scene",scene,"--port",str(PORT)],
                                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        for _ in range(100):
            if proc.poll() is not None:
                raise RuntimeError("UE exited during startup")
            try:
                with socket.create_connection(("127.0.0.1",PORT),timeout=1):
                    time.sleep(3)
                    return proc
            except OSError:
                time.sleep(1)
        raise TimeoutError("UE startup")
    except BaseException:
        stop_group(proc)
        raise


def evaluate(row,completed):
    seq = row["id"]
    parent = OUT/"jobs"/row["split"]/seq
    parent.mkdir(parents=True,exist_ok=True)
    for folder in sorted(parent.glob("attempt-*")):
        adopt(folder,row,completed)
    if seq in completed:
        return
    folder = parent/f"attempt-{time.time_ns()}"
    cmd = [sys.executable,"-m","aerodive","--policy","skydive","--split",row["split"],
           "--scene",row["scene"],"--offset",str(row["offset"]),"--limit","1",
           "--port",str(PORT),"--out",str(folder)]
    with (parent/"worker.log").open("ab") as log:
        child = subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            result = child.wait(timeout=370)
        finally:
            stop_group(child)
    adopt(folder,row,completed)
    if seq not in completed:
        raise RuntimeError(f"episode exited {result}, see {parent/'worker.log'}")


def official():
    with (OUT/"official.log").open("w") as log:
        subprocess.run([sys.executable,str(REPO/"utils/metric.py"),"--root_dir",str(OUT/"predictions"),
                        "--analysis_list","seen","unseen","--path_type_list","full"],
                       stdout=log,stderr=subprocess.STDOUT,check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect-only",action="store_true")
    parser.add_argument("--after",help="wait for a named pilot tmux session before taking ownership")
    args = parser.parse_args()
    os.chdir(ROOT)
    rows = manifest()
    index = {r["id"]:r for r in rows}
    records = OUT/"records"
    records.mkdir(exist_ok=True)
    lock = (OUT/"worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    completed = {f.stem:load(f) for f in records.glob("*.json")}
    if not completed.keys() <= index.keys():
        raise ValueError("unexpected result id")
    while True:
        import_batches(index,completed)
        report(rows,completed,"importing")
        if args.collect_only or STOP.exists():
            return
        if not args.after or not running(args.after):
            break
        time.sleep(20)
    import_batches(index,completed)
    release_initial_scene()
    errors = {}
    cooldown = {}
    consecutive = 0
    current,ue = None,None
    try:
        while len(completed) < len(rows):
            if STOP.exists():
                report(rows,completed,"paused")
                return
            if shutil.disk_usage(ROOT).free < 60*1024**3:
                report(rows,completed,"low_disk")
                return
            candidates = [r for r in rows if r["id"] not in completed and errors.get(r["id"],0)<4]
            possible = sorted(candidates,key=lambda r:(r["scene"]!=current,SCENES.index(r["scene"]),r["offset"]))
            row = next((r for r in possible if cooldown.get(r["id"],0) <= time.time() and ready(r)),None)
            if not row:
                stop_group(ue)
                current,ue = None,None
                waiting = any(running(t) for t in ("ad_tasks","ad_envs"))
                waiting = waiting or any(cooldown.get(r["id"],0)>time.time() for r in candidates)
                pending = [r for r in rows if r["id"] not in completed]
                write(OUT/"remaining.json",pending)
                report(rows,completed,"waiting_for_data" if waiting else "incomplete",errors=errors)
                if not waiting:
                    return
                time.sleep(60)
                continue
            seq = row["id"]
            report(rows,completed,"running",row,errors=errors)
            try:
                if ue is None or current != row["scene"] or ue.poll() is not None:
                    stop_group(ue)
                    current = row["scene"]
                    ue = launch(current)
                evaluate(row,completed)
                consecutive = 0
                errors.pop(seq,None)
                cooldown.pop(seq,None)
            except Exception:
                traceback.print_exc()
                stop_group(ue)
                current,ue = None,None
                consecutive += 1
                errors[seq] = errors.get(seq,0)+1
                cooldown[seq] = time.time()+300*errors[seq]
                report(rows,completed,"retry_backoff",row,errors=errors)
                if consecutive >= 3:
                    # Do not burn through the dataset on quota, service or account failures.
                    time.sleep(1800)
                else:
                    time.sleep(10)
        stop_group(ue)
        report(rows,completed,"scoring")
        official()
        report(rows,completed,"complete")
        write(OUT/"remaining.json",[])
    finally:
        stop_group(ue)


if __name__ == "__main__":
    main()
