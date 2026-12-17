# Running AeroDive

The offline tests check the navigation commands, camera layout, scoring, and dataset splits. They run without a simulator, GPU, or online account. The flight examples use a Linux simulator and never connect to a physical aircraft.

## Install and test

Use Bash, Git, and Python 3.11. Run the commands from the AeroDive repository root. The two upstream repositories live under `vendor/` and stay outside version control.

```bash
git clone https://github.com/Admire-ljb/AeroDive.git
cd AeroDive
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

mkdir -p vendor
GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout https://github.com/buaa-colalab/TravelUAV.git vendor/TravelUAV
GIT_LFS_SKIP_SMUDGE=1 git -C vendor/TravelUAV checkout --detach 5730117a572cc80c6dc6c47bda0e4a6043e56c9e
git clone --branch Skydive --no-checkout https://github.com/DAGroup-PKU/PyRUA-Lean.git vendor/PyRUA-Lean
git -C vendor/PyRUA-Lean checkout --detach 80838c818d8cadf0ca5f4cd409378ab053e77a33

source scripts/env.sh
python -m unittest discover -s tests -v
python scripts/prepare_full.py manifest
```

The last command builds `runs/full/manifest.json` from the two TravelUAV validation indexes. It checks for 3,005 unique episode IDs without downloading flight recordings or environments. In each new terminal, run `source scripts/env.sh` from the AeroDive root before using the project.

## Run a local simulation

Use a Linux machine with a Vulkan-capable GPU and drivers, curl, FFmpeg with libx264, and the [PyRUA build prerequisites](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/80838c818d8cadf0ca5f4cd409378ab053e77a33/docs/skydive/RECIPE.md). The build fetches and compiles Freefall. The preparation commands download parts of the TravelUAV archives and require several gigabytes of disk space.

In the first terminal, prepare the scene and leave the simulator running.

```bash
source scripts/env.sh
bash vendor/PyRUA-Lean/scripts/skydive/build_freefall.sh --fetch
python scripts/prepare_island.py map
python scripts/prepare_island.py tasks --count 1
python scripts/launch.py --scene TropicalIsland
```

In a second terminal, wait for the scene to load and run a local WebRTC loopback test. Use a new output directory each time.

```bash
source scripts/env.sh
python -m aerodive --policy loopback --out runs/loopback
```

Look for `RTC + AirSim smoke test passed`. The test checks the video and command exchange and verifies the simulated motion. It does not produce a navigation score.

| Policy | Behavior |
| --- | --- |
| `loopback` | Runs a fixed sequence locally to check the simulator and transport. |
| `heading` | Uses the initial bearing in the instruction as a baseline and ignores camera images. |
| `skydive` | Sends simulated camera frames, task instructions, and motion feedback to the online service. Requires the Codex CLI and an account with Skydive access. |

For an online flight, sign in with the Codex CLI first. Check access and usage limits before starting a batch.

```bash
codex login status
python -m aerodive --policy skydive --scene TropicalIsland --split seen --out runs/online-test
```

The default limits are 32 commands and 240 seconds per episode. Inspect `sessions/<episode ID>/` under the output directory for the camera video, action log, and trajectory. Scored runs also produce `summary.json` and `official.log`.

## Run the full evaluation

Stop the manually launched simulator first. Install `7z` and `tmux`, and reserve space for the [dataset](https://huggingface.co/datasets/wangxiangyu0814/TravelUAV), [simulator environments](https://huggingface.co/datasets/wangxiangyu0814/TravelUAV_env), and videos. The batch worker pauses below 60 GiB free. The downloads and extracted scenes need additional space.

Prepare `TropicalIsland` before extracting the other maps. The full environment extractor preserves that scene. The batch worker launches its own simulator on port 41561 and uses the online Skydive policy.

```bash
source scripts/env.sh
mkdir -p logs
python scripts/prepare_island.py map
python scripts/prepare_full.py tasks
python scripts/prepare_full.py envs
python -u scripts/full_eval.py
```

Run `python scripts/status.py` in another terminal to check progress. To pause between episodes, create `runs/full/PAUSE`. Move the marker out of that directory before restarting the worker. Completed records under `runs/full/records/` are reused.

The run is complete when `runs/full/progress.json` reports `status` as `complete` and `overall.completed` as `3005`. Use `python scripts/status.py --check` to rescore a snapshot of completed predictions. Partial results depend on the order in which maps and episodes ran.
