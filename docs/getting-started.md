# Running AeroDive V3.11

Use `skydive-descent-maps` to evaluate five fixed TravelUAV tasks in simulation. This profile runs zero-shot. Skydive chooses the route, identifies the object, requests descent and decides when to stop. AeroDive checks clearance, controls the aircraft in AirSim and verifies the hover before accepting a stop. No training, GroundingDINO, frozen trajectory model or reference-based navigation hints are required.

The offline checks below use only code and the upstream validation indexes. Preparing simulator assets involves downloads. Only the [online evaluation](#run-the-five-online-episodes) requires a Skydive account.

## Install and verify the code

Use Bash on Linux and Python 3.11. Start in a clean checkout. The two upstream repositories stay under `vendor/` and outside AeroDive version control. The pinned revisions below also supply the upstream metric script and the PyRUA WebRTC interface.

```bash
git clone https://github.com/Admire-ljb/AeroDive.git
cd AeroDive
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check

mkdir -p vendor
GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout https://github.com/buaa-colalab/TravelUAV.git vendor/TravelUAV
GIT_LFS_SKIP_SMUDGE=1 git -C vendor/TravelUAV checkout --detach 5730117a572cc80c6dc6c47bda0e4a6043e56c9e
git clone --branch Skydive --no-checkout https://github.com/DAGroup-PKU/PyRUA-Lean.git vendor/PyRUA-Lean
git -C vendor/PyRUA-Lean checkout --detach 80838c818d8cadf0ca5f4cd409378ab053e77a33

source scripts/env.sh
python -c "from pyrualean.skydive.sim_pipe import SimPipe; from aerodive.profiles import DESCENT_MAPS; print(DESCENT_MAPS)"
```

Run all subsequent commands from the AeroDive root. In each new shell, run `source scripts/env.sh` to put the project virtual environment, PyRUA sources and Freefall binaries on the search paths.

## Check the five tasks offline

These commands require no GPU, simulator, account or model weights. The optional frozen-model test is skipped unless `AERODIVE_TRAVEL_WEIGHTS` is set. The `--collect-only` command writes a manifest and progress snapshot and preserves a completed V3.11 run with its records. Use `status.py` for read-only progress checks.

```bash
python -m unittest discover -s tests -v
python scripts/prepare_full.py manifest
python scripts/full_eval.py --profile skydive-descent-maps --collect-only
python scripts/status.py --profile skydive-descent-maps
python -m json.tool runs/pilot-skydive-depth-v311-maps/manifest.json
```

The manifest under `runs/full/` checks 3,005 unique IDs across the seen and unseen validation splits. The second manifest selects exactly five IDs. The worker exits before launching AirSim or opening a policy session. On a new checkout, expect `Completed 0 / 5`. The initial progress status may read `importing` after the command exits.

| Scene | Split | Offset within the sorted scene and split |
| --- | --- | --- |
| ModernCityMap | seen | 0 |
| ModularPark | unseen | 0 |
| NewYorkCity | seen | 0 |
| Carla_Town04 | unseen | 0 |
| Carla_Town07 | seen | 0 |

## Prepare AirSim and the transport

For simulation, use a Vulkan-capable GPU with working drivers, curl, 7-Zip (`7z`), tmux and FFmpeg with libx264. Install the [PyRUA build prerequisites](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/80838c818d8cadf0ca5f4cd409378ab053e77a33/docs/skydive/RECIPE.md). The build fetches and compiles Freefall. The simulator renders offscreen.

```bash
bash vendor/PyRUA-Lean/scripts/skydive/build_freefall.sh --fetch
command -v freefall freefall-rtc ffmpeg curl 7z tmux
mkdir -p logs
python scripts/prepare_island.py map
python scripts/prepare_island.py tasks --count 1
```

Run `python scripts/prepare_island.py map` **before** `python scripts/prepare_full.py envs`. The latter skips the island during extraction and checks for its launch script. The island also provides the shared engine and a local transport test. Check the [TravelUAV dataset](https://huggingface.co/datasets/wangxiangyu0814/TravelUAV) and [environment archives](https://huggingface.co/datasets/wangxiangyu0814/TravelUAV_env) for download sizes and terms. Allow space for cached volumes, extracted scenes, predictions and videos. The worker stops if less than 60 GiB remains free on the project filesystem.

### Optional local loopback

In one terminal, start the island and leave it running.

```bash
python scripts/launch.py --scene TropicalIsland --clock 10
```

In a second terminal, wait for the scene to load. Use a new output directory each time.

```bash
source scripts/env.sh
python -m aerodive --policy loopback --profile skydive-descent-maps \
  --scene TropicalIsland --split seen --out runs/v311-loopback
```

Look for `TravelUAV + RTC loopback passed`. Local scripted commands exercise the WebRTC connection and simulated control. This test has no navigation score. Stop the manual simulator before starting the batch worker.

### Prepare the five benchmark tasks

The environment extractor downloads both multi-volume scene groups. The task helper below limits the episode downloads to the five rows selected earlier. The separate CLI command `python scripts/prepare_full.py tasks` prepares **all 3,005** validation tasks.

```bash
python scripts/prepare_full.py envs
PYTHONPATH="$PWD/scripts:$PYTHONPATH" python - <<'PY'
from prepare_full import DL, generator, tasks
from aerodive.profiles import DESCENT_MAPS, run_folder
from aerodive.travel import load

rows = load(run_folder(DESCENT_MAPS) / "manifest.json")
DL.mkdir(exist_ok=True)
merge = generator()
for row in rows:
    failed = tasks(row["scene"], [row], merge, workers=4)
    if failed:
        raise SystemExit(f"Task preparation failed for {failed}")
PY
```

| Location | Expected contents |
| --- | --- |
| `downloads/` | Cached archive volumes, indexes and download state |
| `data/<scene>/<id>/` | Episode files including `mark.json` and `merged_data.json` |
| `envs/closeloop_envs/` | Shared engine, scene directories and launch scripts |
| `envs/carla_town_envs/<town>/LinuxNoEditor/` | CARLA launch script and binaries, for example `Town04/LinuxNoEditor/CarlaUE4.sh` |
| `envs/` | The extractor creates `closeloop_envs.ready` and `carla_town_envs.ready` after checking the launch scripts |
| `logs/` and `runs/` | Local simulator logs, experiment records, predictions and analysis outputs |

## Run the five online episodes

Proceed only with permission to send the five simulated RGB views, public instructions, relative flight history and action feedback to the online Skydive service. The service can consume account quota and incur charges. The reference trajectory and exact target coordinates stay local. Use the Codex CLI's interactive login or its [headless sign-in procedure](https://developers.openai.com/codex/auth/). Check account access and usage limits separately. A successful CLI login alone does not establish Skydive access. Keep credentials and run artifacts out of version control.

```bash
source scripts/env.sh
codex login status
mkdir -p logs
python -u scripts/full_eval.py --profile skydive-descent-maps
```

Always pass the profile explicitly. Omitting it selects the full baseline evaluation. The V3.11 worker starts its own simulator, processes one episode at a time and stops after the five tasks. Each episode has a 200-decision limit and a two-hour transport watchdog. Session or authentication failures can interrupt the pilot. Check `progress.json` before resuming. Rerun the same command to reuse completed records. To pause between episodes, create `runs/pilot-skydive-depth-v311-maps/PAUSE` and move the marker aside before resuming.

## Inspect and rescore a run

Run these commands locally with the source data and predictions available. They do not open online sessions.

```bash
source scripts/env.sh
python scripts/status.py --profile skydive-descent-maps
python scripts/status.py --profile skydive-descent-maps --check
python scripts/compare_landing.py --profile skydive-descent-maps
```

* Check for `complete` and `Completed 5 / 5`. The status report groups success rate (SR), oracle success rate (OSR), navigation error (NE) and path-length-weighted success (SPL) by split. The `--check` flag invokes TravelUAV's metric script on a snapshot of completed predictions.
* Success requires an accepted stop within 20 m of the target in 3D. NE measures distance to the reference trajectory endpoint. OSR uses planned points or success. The separate `sampled_oracle` field uses recorded positions or success. A close pass alone can still end in failure. Five episodes support case-by-case comparison, with limited evidence about wider benchmark performance.
* Find `records/`, `progress.json`, `official.log` and `comparison.csv` under `runs/pilot-skydive-depth-v311-maps/`. The CSV includes any matching V3.9 and V3.10 records already available. Each record points to the attempt directory containing `run.json`, `predictions/` and `sessions/<id>/`. Inspect `events.jsonl`, `trajectory.json` and `result.json` in that session.
* During V3.11 descent, the controller checks progress against AirSim timestamps. A stalled descent without contact has termination `descent_stalled`. A short final segment can contain fewer than five real samples. The logs preserve the actual samples.

## Optional three-version replay

The visual comparison needs completed, matching V3.9, V3.10 and V3.11 runs. The repository contains code only. Skip this section if you have only V3.11 results. Each additional online profile would consume separate quota.

From a workspace containing the three completed runs, export their replay packages. V3.9 also checks the V3.5 and V3.8 task lists. The loop creates only missing manifests, with no online calls. Each exporter refuses to overwrite an existing archive. If you already have the three ZIPs in `runs/analysis/`, skip directly to the viewer commands.

```bash
source scripts/env.sh
for pair in skydive-context-maps:v35 skydive-altitude-maps:v38; do
  test -f "runs/pilot-skydive-depth-${pair#*:}-maps/manifest.json" || \
    python scripts/full_eval.py --profile "${pair%:*}" --collect-only
done
mkdir -p runs/analysis
for tag in v39 v310 v311; do
  file="$tag-maps-flight-samples-5.zip"
  if [ ! -e "runs/analysis/$file" ]; then
    test -f "runs/$file" || python scripts/export_map_flights.py "--$tag"
    cp "runs/$file" runs/analysis/
  fi
done
```

The final-frame viewer uses only the Python standard library. Open `runs/analysis/flight-v311-maps/end-views.html` locally to switch between scenes and cameras. The viewer preserves V3.9's original red and blue channel swap. V3.10 and V3.11 use RGB.

```bash
python scripts/compare_end_views.py
```

For full playback, install Pillow, FFmpeg with libx264 and a font that supports Chinese text. The renderer looks for Microsoft YaHei on Windows and Noto Sans CJK at `/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc` on Linux. To override the font, set `AERODIVE_CJK_FONT` to a local font file.

```bash
# Optional if the default font is available
# export AERODIVE_CJK_FONT=/path/to/font.ttc
python scripts/flight_review.py --v311
```

This writes `index.html`, videos and CSVs to `runs/analysis/flight-v311-maps/`. The exported packages include scene imagery and post-evaluation metadata. Keep them local unless sharing is authorized.

## Earlier experiment profiles

The following profiles use different observation or control rules. Keep their scores separate.

| Profile | Behavior |
| --- | --- |
| `baseline` | Single-camera control, 32 commands and 240 seconds. Its `heading` policy uses only the initial bearing. |
| `skydive-v2` | Same budget, with launch-relative progress feedback, stabilized movement and a local encoder check. |
| `skydive-only` | Five views and relative state. Skydive predicts seven trajectory points and can stop directly. |
| `travel-mllm` | Assisted interface with reference-derived stage hints and frozen downstream models. |

The first three profiles use the base dependencies. All four profiles above can run all 3,005 tasks. Each maintains separate progress and predictions. For a full-split experiment, prepare all tasks with `python scripts/prepare_full.py tasks` and use the same profile for the loopback, worker and status commands. Check the data permissions and account budget again before starting any larger online run.

The `skydive-only` profile introduced the five-view interface used by later pilots. Its fixed axes point forward and right at launch, with positive Z down. A motion reply echoes `step`, sets `predict_done` to false and provides a stage, a four-number waypoint and seven XYZ offsets. A stop reply carries only `step` and `predict_done`. In V3.11, the adapter can reject an unsafe motion or a premature stop and ask Skydive for another decision while the simulator remains paused.

### Optional assisted TravelUAV-MLLM interface

The `travel-mllm` profile substitutes Skydive for the four-number prediction in [TravelModelWrapper](https://github.com/buaa-colalab/TravelUAV/blob/5730117a572cc80c6dc6c47bda0e4a6043e56c9e/src/model_wrapper/travel_llm.py). This is assisted, zero-shot Skydive inference. The downstream trajectory and detection models use their published weights. The profile follows the reference `vendor/TravelUAV/scripts/eval.sh` settings `always_help=True`, `use_gt=True` and `maxWaypoints=200`. Keep its scores separate from unassisted runs.

| Component | Data or action |
| --- | --- |
| Observation | Front, left, right, rear and down cameras at the latest decision. The wire channel order follows the upstream client. The 256 px views use the CLIP 224 px resize, then appear in two rows of three and two square tiles. |
| Language and state | Stage, previous normalized displacement, current position, image placeholder, instruction, refined object prompt, flattened position history and pitch/roll/yaw changes in radians. The initial IMU and target direction define the fixed coordinates. Positive Z points down. |
| Assistance | The reference trajectory and down-camera depth determine the stage locally. The model gets the label and transformed history. The absolute target and raw reference stay on the host. |
| Prediction | One JSON array `[dx, dy, dz, distance_m]` per decision, carried by `computer.text`. The first three components are divided by their norm plus 1e-6 and multiplied by the fourth. Only this vector enters trajectory completion. |
| Execution | The [frozen trajectory model](https://huggingface.co/wangxiangyu0814/traveluav-traj-model) uses the front view and body-frame displacement to generate seven 3D points. These are converted to world coordinates. AirSim follows the path at 1 m/s and returns five state samples per decision. |
| Termination | The [GroundingDINO weights](https://huggingface.co/ShilongLiu/GroundingDINO) and [BERT](https://huggingface.co/google-bert/bert-base-uncased) operate locally on the two 1024 px record views and object caption. Detection uses the reference thresholds and the center-pixel depth check. Scoring preserves the early-stop latch, planned-waypoint oracle, depth/stuck checks and ten-distance termination. |

Skydive receives a compressed 15 Hz WebRTC mosaic and serialized values in a continuing session. The upstream neural network consumes separate normalized image and numeric tensors. This difference in encoding and session history remains even with aligned observations and predictions. The adapter runs one episode per worker at a time. A two-hour transport watchdog aborts a failed session without scoring it.

Use the dependencies and vendor revisions described above. These extra downloads apply only to the assisted profile. Use a compatible CUDA installation and run the commands from the repository root.

```bash
source scripts/env.sh
python -m pip install -r requirements-travel.txt
python scripts/prepare_travel_models.py
python scripts/prepare_travel_models.py --check
export AERODIVE_TRAVEL_WEIGHTS="$PWD/downloads/travel-weights"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m unittest discover -s tests -v
python scripts/launch.py --scene TropicalIsland --port 41565 --clock 10
```

In another shell, source `scripts/env.sh` and use the same model environment. The local assisted loopback runs two decisions.

```bash
python -m aerodive --policy loopback --profile travel-mllm --port 41565 --out runs/travel-rtc
```

Stop the manual simulator afterward. An online `travel-mllm` run also sends target-aligned position history and assisted stage labels to Skydive. Obtain permission for those inputs before starting an assisted run.
