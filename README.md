# AeroDive

> We've completely solved zero-shot UAV vision-language navigation.<br>
> A new era—the AeroDive era—is coming. 👀

<p align="center">
  <img src="docs/images/which-palm-tree.webp" width="680" alt="A cat pilot hears “Turn left at the palm tree.” The island is covered in palms. “Which one?”">
</p>

## Introduction

AeroDive is a framework for zero-shot UAV vision-language navigation in simulation. It connects PyRUA-Skydive to TravelUAV so you can give a drone a flight instruction in plain language.

At each step, Skydive uses the front, left, right, rear and downward camera views to plan the next move, request a descent or stop. AeroDive executes the commands in AirSim and returns updated views and motion feedback to Skydive.

## Flight demo

**Find the purple car angled across the road beside the rock face.**

<p align="center">
  <img src="docs/images/town04-purple-car.webp" width="744" alt="The drone follows a road in Town04. A purple car appears in the front view, then fills the downward view as the drone descends and hovers above it.">
  <br>
  <em>Time-lapse of a flight in Town04, with synchronized front and downward camera views.</em>
</p>

## Getting started

Use Bash on Linux with Git, Python 3.11 and `venv`. You can prepare the task list without a GPU or a Skydive account.

```bash
git clone https://github.com/Admire-ljb/AeroDive.git
cd AeroDive
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

mkdir -p vendor
git clone --no-checkout https://github.com/buaa-colalab/TravelUAV.git vendor/TravelUAV
GIT_LFS_SKIP_SMUDGE=1 git -C vendor/TravelUAV checkout --detach \
  5730117a572cc80c6dc6c47bda0e4a6043e56c9e

git clone --branch Skydive --no-checkout \
  https://github.com/DAGroup-PKU/PyRUA-Lean.git vendor/PyRUA-Lean
git -C vendor/PyRUA-Lean checkout --detach \
  80838c818d8cadf0ca5f4cd409378ab053e77a33
```

## Preparation

### 1. Prepare the task list

Run the remaining commands from the AeroDive root. In each new terminal, run `source scripts/env.sh` to load the project environment.

```bash
source scripts/env.sh
python scripts/full_eval.py --profile skydive-descent-maps --collect-only
```

`--collect-only` builds a manifest from the TravelUAV task lists without starting AirSim or contacting Skydive.

### 2. Build Freefall and prepare AirSim

For simulation, use a Vulkan-capable GPU and a Rust toolchain with 2024 edition support. On Debian or Ubuntu, install the system packages and build Freefall.

```bash
sudo apt-get update
sudo apt-get install -y build-essential curl patch pkg-config cmake clang \
  libclang-dev nasm libpipewire-0.3-dev libwayland-dev libxkbcommon-dev \
  libxkbcommon-x11-dev libxcb1-dev libxdo-dev libegl-mesa0 libgl1-mesa-dri \
  ffmpeg p7zip-full tmux
bash vendor/PyRUA-Lean/scripts/skydive/build_freefall.sh --fetch
command -v freefall freefall-rtc ffmpeg 7z
```

Install TropicalIsland first. It provides the shared engine and a launch script that the other scenes require during setup.

```bash
python scripts/prepare_island.py map
```

<details>
<summary>Optional — run AirSim locally without a Skydive account</summary>

In the first terminal, prepare a sample task and start the island.

```bash
python scripts/prepare_island.py tasks --count 1
python scripts/launch.py --scene TropicalIsland --clock 10
```

Wait for the scene to load. In a second terminal, run the local WebRTC test with a fresh output directory.

```bash
source scripts/env.sh
python -m aerodive --policy loopback --profile skydive-descent-maps \
  --scene TropicalIsland --split seen --out runs/v311-loopback
```

Look for `TravelUAV + RTC loopback passed`. Stop the simulator with Ctrl+C in the first terminal before continuing.

</details>

### 3. Download the scenes and episode data

The online run requires **Skydive access**. The two scene archives total **about 59 GiB**. Keep at least **60 GiB free after extraction** or the runner will pause.

```bash
python scripts/prepare_full.py envs
```

Use the manifest from step 1 to download only the selected episodes.

```bash
PYTHONPATH="$PWD/scripts:$PYTHONPATH" python - <<'PY'
from prepare_full import generator, tasks
from full_eval import ready
from aerodive.profiles import DESCENT_MAPS, run_folder
from aerodive.travel import load

merge = generator()
for row in load(run_folder(DESCENT_MAPS) / "manifest.json"):
    scene = row["scene"]
    if tasks(scene, [row], merge, workers=4) or not ready(row):
        raise SystemExit(f"Missing data or environment for {scene}")
    print(scene, "ready")
PY
```

The script prints `ready` for each prepared scene. You can find the scenes in `envs/` and the episode data in `data/<scene>/<id>/`.

## Usage

### Run AeroDive with Skydive

Install the Codex CLI with `npm install -g @openai/codex` if needed. Sign in with your Skydive-enabled ChatGPT account.

```bash
source scripts/env.sh
codex login status || codex login
```

The runner starts AirSim and sends camera views, instructions and motion feedback to Skydive. The reference path and target coordinates stay local. **Online flights consume account quota.**

```bash
python -u scripts/full_eval.py --profile skydive-descent-maps
```

Keep the `--profile` flag to run only the selected tasks. Without it, the runner defaults to the full dataset. To resume after an interruption, rerun the same command. The runner skips completed episodes.

### Monitor a run

Check progress from a second terminal.

```bash
source scripts/env.sh
python scripts/status.py --profile skydive-descent-maps
```

AeroDive stores the task list in `manifest.json` and the current run state in `progress.json` under `runs/pilot-skydive-depth-v311-maps/`. AirSim writes its logs to `logs/`.
