"""Start one local UE4 scene using only the settings literal from TravelUAV."""
import argparse
import ast
import json
import os
import socket
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=41551)
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--clock", type=float, default=3.0)
parser.add_argument("--scene", default="TropicalIsland")
args = parser.parse_args()
if not args.scene.isidentifier() or not 0 < args.clock <= 10:
    parser.error("Invalid scene or clock speed")
script = root / "vendor/TravelUAV/airsim_plugin/AirVLNSimulatorServerTool.py"
tree = ast.parse(script.read_text(encoding="utf8"))
settings = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", None) == "AIRSIM_SETTINGS_TEMPLATE")
with socket.socket() as s:
    s.bind(("127.0.0.1", args.port))
settings.update(ApiServerPort=args.port, LocalHostIp="127.0.0.1", ClockSpeed=args.clock)
log = root / "logs"
log.mkdir(exist_ok=True)
config = log / f"airsim-{args.port}.json"
config.write_text(json.dumps(settings, indent=2))
if args.scene.startswith("Carla_Town"):
    exe = root / "envs/carla_town_envs" / args.scene[6:] / "LinuxNoEditor/CarlaUE4.sh"
else:
    exe = root / f"envs/closeloop_envs/{args.scene}.sh"
if not exe.is_file():
    raise FileNotFoundError(exe)
os.chdir(exe.parent)
os.execvp("bash", ["bash", str(exe), "-RenderOffscreen", "-NoSound", "-NoVSync",
                   f"-GraphicsAdapter={args.gpu}", f"-settings={config}", "-unattended",
                   f"-abslog={log / ('ue-' + str(args.port) + '.log')}"])
