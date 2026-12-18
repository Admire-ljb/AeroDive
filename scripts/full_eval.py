"""Serial, resumable evaluation of both TravelUAV splits. Run inside tmux on Linux."""
import argparse
from functools import partial
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback

from prepare_full import SCENES, manifest, write, ROOT
from aerodive.profiles import (BASELINE, V2, TRAVEL, SOLO, LANDING, LANDING_V2, DEPTH, VERIFY, DIRECT, REACQUIRE, LANDING_PROTOCOLS, RUN_PROFILES, SOLO_PROFILES,
                               TRAVEL_PROFILES, REACQUIRE_MAPS, CONTEXT_MAPS, SEARCH_MAPS, CLEARANCE_MAPS, ALTITUDE_MAPS, MAP_PROFILES, MAP_CASES,
                               RECOVERY_MAPS, COLOR_MAPS, DESCENT_MAPS, evaluation_rows, run_folder, budget)
from aerodive.travel import load, summary, REPO

PORTS = {BASELINE: 41561, V2: 41562, TRAVEL: 41564, SOLO: 41566,
         LANDING: 41568, LANDING_V2: 41569, DEPTH: 41570, VERIFY: 41572, DIRECT: 41574,
         REACQUIRE: 41576, REACQUIRE_MAPS: 41580, CONTEXT_MAPS: 41590, SEARCH_MAPS: 41610,
         CLEARANCE_MAPS: 41640, ALTITUDE_MAPS: 41660, RECOVERY_MAPS: 41680, COLOR_MAPS: 41700,
         DESCENT_MAPS: 41720}
RUNS = ROOT/"runs"


class AuthBlocked(RuntimeError):
    """A session was rejected before navigation started."""

    def __init__(self, code):
        self.code = code
        super().__init__(f"Skydive offer failed (HTTP {code})")


def check_offer(log):
    if log.is_file():
        match = re.search(r"Skydive offer failed \(HTTP (401|403)\b", log.read_text(errors="replace"))
        if match:
            raise AuthBlocked(int(match[1]))


def wait_for_retry(stop, seconds):
    deadline = time.monotonic() + seconds
    while not stop.exists():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(remaining, 5))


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


def adopt(folder, row, completed, profile):
    seq = row["id"]
    result = folder/"sessions"/seq/"result.json"
    if seq in completed or not result.is_file():
        return
    meta, metrics = load(folder/"run.json"), load(result)
    if profile in SOLO_PROFILES and (meta.get("decision_source") != "skydive"
                            or meta.get("axes") != "launch_frd"
                            or (profile in LANDING_PROTOCOLS and meta.get("landing_protocol") != LANDING_PROTOCOLS[profile])
                            or meta.get("stop_model") is not None or meta.get("trajectory_model") is not None
                            or meta.get("always_help") is not False
                            or meta.get("use_gt") is not False):
        raise ValueError(f"configuration mismatch for {profile}: {result}")
    if not (meta.get("profile", BASELINE) == profile
            and meta["policy"] == "skydive" and meta["split"] == row["split"]
            and meta["scene"] == row["scene"] and seq in meta["ids"] and seq == metrics["id"]
            and (meta.get("turns"),meta.get("seconds")) == budget(profile)):
        raise ValueError(f"configuration mismatch {result}")
    prefix = "success_" if metrics["success"] else "oracle_" if metrics["oracle"] else ""
    pred = folder/"predictions"/(prefix+seq)
    if not (pred/"ori_info.json").exists():
        return
    # A process interrupted halfway through exporting states must not count as complete.
    if len(list((pred/"log").glob("*.json"))) != len(load(result.parent/"trajectory.json")):
        return
    out = run_folder(profile)
    link = out/"predictions"/row["split"]/pred.name
    link.parent.mkdir(exist_ok=True, parents=True)
    if not link.is_symlink():
        link.symlink_to(pred, target_is_directory=True)
    if link.resolve() != pred.resolve():
        raise RuntimeError("inconsistent prediction link")
    record = dict(**row, profile=profile, result=metrics, run=str(folder.relative_to(ROOT)), imported=time_string())
    write(out/"records"/(seq+".json"), record)
    completed[seq] = record
    print(time_string(),len(completed),row["split"],seq,metrics["termination"],metrics["success"],flush=True)


def import_batches(index, completed):
    for prefix in ["skydive","next"]:
        for split in ["seen","unseen"]:
            base = RUNS/(prefix+"-"+split)
            if (base/"run.json").is_file():
                for seq in load(base/"run.json")["ids"]:
                    adopt(base,index[seq],completed,BASELINE)


def report(rows, completed, status, active=None, *, profile, **extra):
    def group(selected):
        done = [completed[row["id"]]["result"] for row in selected if row["id"] in completed]
        return dict(total=len(selected), completed=len(done), successes=sum(r["success"] for r in done),
                    metrics=summary(done) if done else None)
    info = dict(updated=time_string(),profile=profile,status=status,active=active,
                overall=group(rows),splits={s:group([r for r in rows if r["split"]==s]) for s in ["seen","unseen"]},
                scenes={s:group([r for r in rows if r["scene"]==s]) for s in SCENES},**extra)
    write(run_folder(profile)/"progress.json",info)


def start_group(cmd, log):
    p = subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    p._aerodive_pgid = p.pid
    return p


def group_alive(p):
    # Reap the launcher, but its UE process can still own the socket. Linux
    # reserves the PGID until the last member exits. A *new* leader at that
    # PID after waitpid means the old group has gone and the ID was reused.
    if p.poll() is not None and Path(f"/proc/{p.pid}").exists():
        return False
    try:
        os.killpg(p.pid, 0)
        return True
    except ProcessLookupError:
        return False


def stop_group(p):
    if p is None or getattr(p, "_aerodive_pgid", None) != p.pid:
        return
    for sig, grace in ((signal.SIGTERM, 18), (signal.SIGKILL, 10)):
        if not group_alive(p):
            break
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + grace
        while group_alive(p):
            if time.monotonic() >= deadline:
                break
            time.sleep(0.2)
        else:
            break
    else:
        raise TimeoutError(f"managed process group {p.pid} still alive after SIGKILL")
    p._aerodive_pgid = None  # cleanup may be called again from a finally block
    p.wait(timeout=1)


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


def scene_port(scene, profile):
    # A previous UE process can leave the TCP port in TIME_WAIT between maps.
    if profile in MAP_PROFILES:
        return PORTS[profile] + [s for s, _, _ in MAP_CASES].index(scene)
    return PORTS[profile]


def launch(scene, profile):
    port = scene_port(scene, profile)
    print(time_string(),"launch",scene,flush=True)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    name = scene if profile == BASELINE else f"{scene}.{profile}"
    (ROOT/"logs").mkdir(exist_ok=True)
    with (ROOT/"logs"/(name+".ue.log")).open("ab") as log:
        extra = ["--clock","10"] if profile in TRAVEL_PROFILES else []
        proc = start_group([sys.executable,"scripts/launch.py","--scene",scene,"--port",str(port),*extra],log)
    try:
        for _ in range(100):
            if proc.poll() is not None:
                raise RuntimeError("UE exited during startup")
            try:
                with socket.create_connection(("127.0.0.1",port),timeout=1):
                    time.sleep(3)
                    return proc
            except OSError:
                time.sleep(1)
        raise TimeoutError("UE startup")
    except BaseException:
        stop_group(proc)
        raise


def evaluate(row,completed,profile):
    seq = row["id"]
    parent = run_folder(profile)/"jobs"/row["split"]/seq
    parent.mkdir(parents=True,exist_ok=True)
    for folder in sorted(parent.glob("attempt-*")):
        adopt(folder,row,completed,profile)
    if seq in completed:
        return
    folder = parent/f"attempt-{time.time_ns()}"
    cmd = [sys.executable,"-m","aerodive","--policy","skydive","--split",row["split"],
           "--scene",row["scene"],"--offset",str(row["offset"]),"--limit","1",
           "--port",str(scene_port(row["scene"],profile)),"--profile",profile,"--out",str(folder)]
    with (parent/"worker.log").open("ab") as log:
        child = start_group(cmd,log)
        try:
            result = child.wait(timeout=budget(profile)[1]+130)
        finally:
            stop_group(child)
    adopt(folder,row,completed,profile)
    if seq not in completed:
        check_offer(folder/"sessions"/seq/"freefall.log")
        raise RuntimeError(f"episode exited {result}, see {parent/'worker.log'}")


def official(out):
    with (out/"official.log").open("w") as log:
        subprocess.run([sys.executable,str(REPO/"utils/metric.py"),"--root_dir",str(out/"predictions"),
                        "--analysis_list","seen","unseen","--path_type_list","full"],
                       stdout=log,stderr=subprocess.STDOUT,check=True)


def main():
    import fcntl  # Linux tmux worker

    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=RUN_PROFILES, default=BASELINE)
    parser.add_argument("--collect-only",action="store_true")
    parser.add_argument("--after",help="wait for a named pilot tmux session before taking ownership")
    args = parser.parse_args()
    os.chdir(ROOT)
    out = run_folder(args.profile)
    out.mkdir(exist_ok=True,parents=True)
    with (out/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        worker(args, manifest())


def worker(args, rows):
    profile = args.profile
    if profile not in RUN_PROFILES:
        raise ValueError(f"not a runnable profile: {profile}")
    rows = evaluation_rows(profile, rows)
    out = run_folder(profile)
    stop = out/"PAUSE"
    index = {r["id"]:r for r in rows}
    records = out/"records"
    records.mkdir(exist_ok=True,parents=True)
    completed = {f.stem:load(f) for f in records.glob("*.json")}
    if not completed.keys() <= index.keys():
        raise ValueError("unexpected result id")
    if any(r.get("profile",BASELINE) != profile for r in completed.values()):
        raise ValueError(f"mixed profiles under {records}")
    if profile in SOLO_PROFILES and any(load(ROOT/r["run"]/"run.json").get("axes") != "launch_frd"
                               for r in completed.values()):
        raise ValueError(f"mixed coordinate frames under {records}")
    if profile in LANDING_PROTOCOLS:
        if any(load(ROOT/r["run"]/"run.json").get("landing_protocol") != LANDING_PROTOCOLS[profile]
               for r in completed.values()):
            raise ValueError(f"mixed landing protocols under {records}")
        write(out/"manifest.json", rows)
        # The exporter checks that official scoring completed. Inspecting a
        # finished pilot must not replace that state with "importing".
        progress = out/"progress.json"
        if args.collect_only and len(completed) == len(rows) and progress.is_file():
            previous = load(progress)
            if previous.get("profile") == profile and previous.get("status") == "complete":
                return
    update = partial(report, rows, completed, profile=profile)
    while True:
        if profile == BASELINE:
            import_batches(index,completed)
        update("paused" if stop.exists() else "importing")
        if args.collect_only or stop.exists():
            return
        if not args.after or not running(args.after):
            break
        time.sleep(20)
    if profile == BASELINE:
        import_batches(index,completed)
        release_initial_scene()
    errors = {}
    cooldown = {}
    consecutive = 0
    current,ue = None,None
    retry = None
    try:
        while len(completed) < len(rows):
            if stop.exists():
                update("paused")
                return
            if shutil.disk_usage(ROOT).free < 60*1024**3:
                update("low_disk")
                return
            candidates = [r for r in rows if r["id"] not in completed and errors.get(r["id"],0)<4]
            possible = sorted(candidates,key=lambda r:(r["scene"]!=current,SCENES.index(r["scene"]),r["offset"]))
            row = retry or next((r for r in possible if cooldown.get(r["id"],0) <= time.time() and ready(r)),None)
            retry = None
            if not row:
                stop_group(ue)
                current,ue = None,None
                waiting = any(running(t) for t in ("ad_tasks","ad_envs"))
                waiting = waiting or any(cooldown.get(r["id"],0)>time.time() for r in candidates)
                pending = [r for r in rows if r["id"] not in completed]
                write(out/"remaining.json",pending)
                update("waiting_for_data" if waiting else "incomplete",errors=errors)
                if not waiting:
                    return
                time.sleep(60)
                continue
            seq = row["id"]
            update("running",row,errors=errors)
            try:
                if ue is None or current != row["scene"] or ue.poll() is not None:
                    stop_group(ue)
                    current = row["scene"]
                    ue = launch(current,profile)
                evaluate(row,completed,profile)
                consecutive = 0
                errors.pop(seq,None)
                cooldown.pop(seq,None)
            except AuthBlocked as exc:
                if profile in LANDING_PROTOCOLS:
                    update("auth_blocked",row,errors=errors,http_status=exc.code,retry_at=None)
                    return
                stop_group(ue)
                current,ue = None,None
                retry = row
                retry_at = time.strftime("%Y-%m-%d %H:%M:%S %z", time.localtime(time.time()+1800))
                print(time_string(),exc,"retrying",seq,"at",retry_at,flush=True)
                update("auth_blocked",row,errors=errors,http_status=exc.code,retry_at=retry_at)
                wait_for_retry(stop,1800)
            except Exception:
                traceback.print_exc()
                if profile in LANDING_PROTOCOLS:
                    update("incomplete",row,errors={seq:1})
                    return
                stop_group(ue)
                current,ue = None,None
                consecutive += 1
                errors[seq] = errors.get(seq,0)+1
                cooldown[seq] = time.time()+300*errors[seq]
                update("retry_backoff",row,errors=errors)
                if consecutive >= 3:
                    # Do not burn through the dataset on quota, service or account failures.
                    wait_for_retry(stop,1800)
                else:
                    time.sleep(10)
        stop_group(ue)
        update("scoring")
        official(out)
        update("complete")
        write(out/"remaining.json",[])
    finally:
        stop_group(ue)


if __name__ == "__main__":
    main()
