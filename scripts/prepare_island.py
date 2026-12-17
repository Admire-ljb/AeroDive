"""Fetch a reproducible subset from the authors' multi-volume ZIPs by byte range."""
import argparse
import concurrent.futures
import hashlib
import json
import re
import struct
import subprocess
import zlib
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
DL = ROOT / "downloads"
TRAVEL = ROOT / "vendor/TravelUAV"
HF = "https://huggingface.co/datasets/wangxiangyu0814/"
MAP = "TropicalIsland"
VOLUME = 4037017600
# ZIP64 end records of the public release, not offsets into concatenated volumes.
CENTRAL = {"raw": (3625267762, 3826963760), "env": (2539498222, 2539575135)}
ENV_HASH = "9c8d745acbcc3519146f8c15d52980a77d6c9c2f6bc2d8a04073c801cfca0827"


class Member(NamedTuple):
    name: str
    disk: int
    offset: int
    compressed: int
    size: int
    crc: int
    method: int


def get_range(kind, disk, start, end, *, filename=None):
    """end is exclusive. Never accept a silent 200 response to a Range request."""
    suffix = "zip" if disk == (13 if kind == "raw" else 4) else f"z{disk+1:02}"
    stem = "TravelUAV/resolve/main/TropicalIsland" if kind == "raw" else "TravelUAV_env/resolve/main/closeloop_envs"
    resource = filename or f"{stem}.{suffix}"
    url = f"{HF}{resource}?download=true&start={start}"
    for attempt in range(3):
        result = subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-filesize", str(end-start),
            "--connect-timeout", "15", "--max-time", "240", "-r", f"{start}-{end-1}", url],
            stdout=subprocess.PIPE)
        if result.returncode == 0 and len(result.stdout) == end-start:
            return result.stdout
    raise RuntimeError(f"range failed {kind} {disk} [{start},{end})")


def members(kind):
    path = DL / (kind + ".dir")
    start, end = CENTRAL[kind]
    if not path.exists() or path.stat().st_size != end-start:
        path.write_bytes(get_range(kind, 13 if kind == "raw" else 4, start, end))
    yield from read_directory(path)


def read_directory(path):
    with path.open("rb") as src:
        while True:
            head = src.read(46)
            if not head or head[:4] in (b"PK\x06\x06", b"PK\x05\x06"):
                break
            if head[:4] != b"PK\x01\x02":
                raise ValueError("invalid ZIP directory")
            method, _, _, crc, compressed, size, n, extra, comment, disk, _, _, offset = \
                struct.unpack_from("<3H3I5H2I", head, 10)
            name = src.read(n).decode("utf-8")
            src.seek(extra+comment, 1)
            yield Member(name, disk, offset, compressed, size, crc, method)


def extract(m, src, base, destination):
    out = (destination / m.name).resolve()
    if not out.is_relative_to(destination.resolve()):
        raise ValueError(m.name)
    if out.is_file() and out.stat().st_size == m.size:
        with out.open("rb") as f:
            crc = 0
            for part in iter(lambda: f.read(1 << 20), b""):
                crc = zlib.crc32(part, crc)
            if crc == m.crc:
                return
    out.parent.mkdir(parents=True, exist_ok=True)
    src.seek(m.offset-base)
    head = src.read(30)
    if head[:4] != b"PK\x03\x04" or m.method not in (0, 8):
        raise ValueError(f"unsupported member {m}")
    n, extra = struct.unpack_from("<HH", head, 26)
    if src.read(n).decode("utf-8") != m.name:
        raise ValueError(m.name)
    src.seek(extra, 1)
    decoder = zlib.decompressobj(-15) if m.method == 8 else None
    crc, left = 0, m.compressed
    tmp = out.with_suffix(out.suffix + ".part")
    with tmp.open("wb") as dst:
        while left:
            block = src.read(min(1 << 20, left))
            if not block:
                raise EOFError(m.name)
            left -= len(block)
            contents = decoder.decompress(block) if decoder else block
            dst.write(contents)
            crc = zlib.crc32(contents, crc)
    if crc != m.crc or tmp.stat().st_size != m.size:
        raise ValueError(f"CRC or size mismatch {out}")
    tmp.replace(out)


def episode_files(item, volumes=None):
    import io
    seq, entries = item
    required = [m for m in entries if re.search(r"/(mark\.json|object_description\.json|log/\d+\.json|frontcamera/\d+\.png)$", m.name)]
    if not required:
        raise RuntimeError(f"empty episode {seq}")
    groups = []
    for m in sorted(required, key=lambda k: (k.disk, k.offset)):
        pos = m.disk * VOLUME + m.offset
        if not groups or pos - groups[-1][1] > 256 * 1024:
            groups.append([pos, pos, []])
        groups[-1][1] = pos + m.compressed + 512
        groups[-1][2].append(m)
    print(seq, len(required), "members", len(groups), "ranges", flush=True)
    for start, end, records in groups:
        if all((ROOT/"data"/m.name).is_file() for m in records):
            continue
        parts = []
        offset = start
        while offset < end:
            disk, begin = divmod(offset, VOLUME)
            size = volumes[disk]["size"] if volumes else (VOLUME if disk < 13 else CENTRAL["raw"][1])
            stop = min(size, begin + end-offset)
            if stop <= begin:
                raise ValueError("invalid volume offset")
            name = "TravelUAV/resolve/main/" + volumes[disk]["path"] if volumes else None
            parts.append(get_range("raw", disk, begin, stop, filename=name))
            offset += stop - begin
        src = io.BytesIO(b"".join(parts))
        for m in records:
            extract(m, src, start - m.disk * VOLUME, ROOT/"data")


def prepare_tasks(count):
    import runpy
    import sys
    import random

    selection = {}
    for split in ("seen", "unseen"):
        rows = json.loads((TRAVEL / f"data/uav_dataset/{split}_valset.json").read_text())
        selection[split] = sorted({r["json"].split("/")[1] for r in rows
                                   if r["json"].startswith(MAP + "/")})[:count]
    wanted = {s: [] for ids in selection.values() for s in ids}
    for m in members("raw"):
        fields = m.name.split("/", 2)
        if len(fields) == 3 and fields[0] == MAP and fields[1] in wanted:
            wanted[fields[1]].append(m)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(episode_files, wanted.items()))
    # Use the released language template and detailed trajectory. Fix the RNG seed
    # per episode since upstream mistakenly assigns to random.seed on import.
    saved_seed, saved_argv = random.seed, sys.argv
    try:
        sys.argv = ["generate_merged_json.py"]
        generate = runpy.run_path(str(TRAVEL / "Model/LLaMA-UAV/tools/generate_merged_json.py"))
    finally:
        random.seed, sys.argv = saved_seed, saved_argv
    for seq in wanted:
        random.seed(1)
        folder = ROOT/"data"/MAP/seq
        if not (folder/"merged_data.json").exists():
            import tempfile
            with tempfile.TemporaryDirectory(dir=DL) as stage:
                (Path(stage)/seq).symlink_to(folder, target_is_directory=True)
                generate["merge_map_logs"](stage)
            path = folder/"merged_data.json"
            data = json.loads(path.read_text())
            data["image_feature_path"] = str(folder/"feature.tensor")
            path.write_text(json.dumps(data))
        if not (folder/"mark.json").is_file():
            raise FileNotFoundError(folder/"mark.json")
    (ROOT/"data/selection.json").write_text(json.dumps(selection, indent=2))
    print(selection)


def prepare_map():
    tail = DL/"closeloop_envs.zip"
    if not tail.exists():
        tmp = tail.with_suffix(".part")
        with tmp.open("wb") as dst:
            for start in range(0, CENTRAL["env"][1], 32 << 20):
                dst.write(get_range("env", 4, start, min(start+(32 << 20), CENTRAL["env"][1])))
        tmp.replace(tail)
    sha = hashlib.sha256()
    with tail.open("rb") as src:
        for block in iter(lambda: src.read(8 << 20), b""):
            sha.update(block)
    if sha.hexdigest() != ENV_HASH:
        raise ValueError("map SHA-256 mismatch")
    first = DL/"closeloop_envs.z01"
    if not first.exists() or first.stat().st_size < 6247000:
        first = DL/"engine.bin"
        first.write_bytes(get_range("env", 0, 0, 6247291))
    for m in members("env"):
        if m.name.endswith("/") or not m.name.startswith(
                ("closeloop_envs/Engine/", "closeloop_envs/TropicalIsland/", "closeloop_envs/TropicalIsland.sh")):
            continue
        if "/Saved/" in m.name:
            continue
        with {0:first, 4:tail}[m.disk].open("rb") as src:
            extract(m, src, 0, ROOT/"envs")
    root = ROOT/"envs/closeloop_envs"
    for binary in [root/"TropicalIsland.sh", root/"TropicalIsland/Binaries/Linux/TropicalIsland"]:
        binary.chmod(0o755)
    print("TropicalIsland extracted, all selected CRCs verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("tasks", "map"))
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args()
    DL.mkdir(exist_ok=True)
    if args.count <= 0:
        parser.error("--count must be positive")
    prepare_tasks(args.count) if args.what == "tasks" else prepare_map()
