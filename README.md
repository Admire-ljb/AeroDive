# AeroDive

> We've completely solved zero-shot UAV vision-language navigation.<br>
> A new era—the AeroDive era—is coming. 👀

😉 So far, V3.11 has succeeded on **[3 of 5 flights across five maps](#five-map-pilot)**.

AeroDive connects [PyRUA-Skydive](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Skydive) to the [TravelUAV](https://github.com/buaa-colalab/TravelUAV) simulator. Given a written instruction and five camera views, Skydive chooses a route, identifies the target, requests descent and decides when to stop. The adapter executes each move in AirSim and records the flight for scoring and replay.

[Getting started](docs/getting-started.md) · [Five-map pilot](#five-map-pilot) · [Unseen progress](#unseen-progress) · [How it works](#closed-loop-experiment-design) · [Dataset](#full-evaluation-set)

**Manuscript** · [English PDF](paper/cvpr/AeroDive.pdf) · [中文 PDF](paper/cvpr/AeroDive-zh.pdf) · [LaTeX source](paper/cvpr/AeroDive-CVPR-source.zip) · [Flight scores](paper/cvpr/v311-results.csv)

<p align="center">
  <img src="docs/images/which-palm-tree.webp" width="680" alt="A cat pilot hears “Turn left at the palm tree.” The island is covered in palms. “Which one?”">
</p>

## Five-map pilot

**V3.11 succeeded on 3 of 5 fixed episodes.** Each version flew once on the same three seen and two unseen tasks. These episodes were used during development. The results describe those five flights per version and do not estimate performance on the full 3,005-episode validation set.

| Version | Success (SR) ↑ | Oracle success (OSR) ↑ | SPL ↑ | Navigation error (NE) ↓ | Decisions |
| --- | ---: | ---: | ---: | ---: | ---: |
| V3.9 | 2/5 (40%) | 40% | 32.80% | 61.01 m | 339 |
| V3.10 | 1/5 (20%) | 40% | 14.88% | 72.68 m | 178 |
| **V3.11** | **3/5 (60%)** | **60%** | **49.37%** | 64.97 m | 165 |

Success requires an explicit stop within 20 m of the object. OSR counts success or a planned waypoint reaching the target region. SPL weights success by path efficiency. NE measures the distance to the reference trajectory endpoint. The distances below are measured to the object itself.

| Map | Split | Target | V3.11 outcome | Final distance |
| --- | --- | --- | --- | ---: |
| ModernCityMap | seen | Green motorcycle | Success | 4.65 m |
| ModularPark | unseen | Red car | Stopped near a different red car | 237.77 m |
| NewYorkCity | seen | Warning sign | Lost altitude during cruise and failed to stabilize | 77.14 m |
| Carla_Town04 | unseen | Purple car | Success | 5.70 m |
| Carla_Town07 | seen | Blue car | Success | 5.41 m |

All four requested descents reached a stable hover. The ModularPark flight illustrates why hovering safely and identifying the right object need separate checks. Multiple red cars matched the neighborhood description. The final position was 48° off the bearing in the instruction, measured from the launch point.

## Unseen progress

We paused V3.11 after **19 of 1,587** unseen episodes. All 19 were on TropicalIsland, and 14 had appeared in an earlier monocular experiment. Skydive succeeded on **11/19 (57.89%)**, with 68.42% sampled oracle success and 50.21% SPL. These numbers describe the completed island flights only.

Four of the eight failed flights passed within 5 m of the target horizontally without requesting descent. On the same recorded paths, stopping automatically at the first verified hover would also have succeeded 11 times. Skydive declined two out-of-range stops, but neither flight ultimately succeeded.

To reproduce the main tables from the [published flight scores](paper/cvpr/v311-results.csv) with Python 3.10 or later, run the following command offline.

```bash
python -B paper/cvpr/audit_v311.py --csv
```

## Run V3.11

Follow the [setup guide](docs/getting-started.md) to install the Python dependencies and check out the pinned TravelUAV and PyRUA sources. From the repository root on Linux, run the offline checks and inspect the five selected tasks without starting AirSim or contacting Skydive.

```bash
source scripts/env.sh
python -m unittest discover -s tests
python scripts/full_eval.py --profile skydive-descent-maps --collect-only
cat runs/pilot-skydive-depth-v311-maps/manifest.json
```

For online flights, prepare the simulator assets and Freefall as described in the guide. You need a Vulkan-capable GPU and an account with Skydive access. The following run sends simulated camera views, instructions and motion feedback to the online service and consumes account quota.

```bash
codex login status
python -u scripts/full_eval.py --profile skydive-descent-maps
python scripts/status.py --profile skydive-descent-maps --check
```

Keep the explicit `--profile` argument. It selects [five fixed tasks](aerodive/profiles.py), allows up to 200 decisions per episode and resumes from recorded results. Omitting it selects the full baseline evaluation. Logs and predictions go to `runs/pilot-skydive-depth-v311-maps/`. The repository includes [replay](scripts/flight_review.py) and [diagnostic](scripts/audit_v39.py) tools. Generate the flight archives locally to compare versions.

## Closed-loop experiment design

```mermaid
flowchart LR
    T["Instruction"] --> M["Skydive"]
    S["TravelUAV / AirSim"] -->|Five RGB views| V["PyRUA WebRTC"]
    V -->|15 Hz mosaic| M
    M -->|Trajectory, descent or stop| A["AeroDive adapter"]
    A -->|Motion commands| S
    S -->|Pose and motion history| M
    S -->|Local depth and contact| A
    S -->|Trajectory and stop reason| E["Evaluation"]
```

1. **Observe.** AirSim pauses while Skydive considers the latest front, left, right, rear and downward views. V3.10 and V3.11 convert the raw BGR images to RGB once before streaming. The model receives launch-relative state history. The reference path and exact target coordinates stay out of the policy input.
2. **Navigate.** Skydive selects the route and cruise height. The [altitude controller](aerodive/altitude.py) tracks that height relative to launch on level moves. The adapter checks local clearance and monitors flight stability. V3.11 asks the model to check a candidate's placement, orientation and relationship to landmarks when several objects share a color.
3. **Descend and stop.** On request, the [descent controller](aerodive/depth_landing.py) targets a hover 4 m above the surface. V3.11 [measures progress](aerodive/descent_progress.py) using simulator time. Less than 10 cm of downward progress in two simulated seconds counts as a stall. Contact ends the maneuver immediately. After a verified hover, Skydive checks the close-up views and decides whether to stop.

The five-map pilot uses no task-specific training, external object detector or ground-truth navigation hints. The separate assisted `travel-mllm` profile uses different inputs and models.

## Full evaluation set

TravelUAV's validation indexes cover **3,005 episodes across 12 maps**. Some maps appear in both splits. The [manifest builder](scripts/prepare_full.py) checks the episode IDs and split membership.

| Validation split | Maps | Frame entries | Episodes |
| --- | ---: | ---: | ---: |
| `seen` | 11 | 75,374 | 1,418 |
| `unseen` | 9 | 89,222 | 1,587 |
| **Total** | **12** | **164,596** | **3,005** |

<p align="center">
  <img src="docs/images/works-on-my-island.webp" width="420" alt="A smug cat pilot with a laptop on a tiny tropical island says “It works on my island.”">
</p>
