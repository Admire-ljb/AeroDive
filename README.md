# AeroDive

> I've completely solved zero-shot UAV vision-language navigation.<br>
> A new era—the AeroDive era—is coming.<br>
> Code coming soon.

<p align="center">
  <img src="docs/images/which-palm-tree.webp" width="680" alt="A cat pilot hears “Turn left at the palm tree.” The island is covered in palms. “Which one?”">
</p>

🏝️ The full TravelUAV evaluation covers **3,005 episodes across 12 maps**. [Verify the counts](#verify-the-dataset-counts) · [Experiment design](#closed-loop-experiment-design)

## Zero-shot UAV vision-language navigation

Can a drone follow a written instruction, recover from a wrong turn, and stop near its target without any task-specific training?

AeroDive explores that question in [TravelUAV](https://github.com/buaa-colalab/TravelUAV) using [PyRUA-Skydive](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Skydive). The model gets a first-person camera feed and motion feedback. Each move changes what the drone can see, giving the model a chance to correct its course.

The simulator integration and flight results haven’t been released yet.

## Full evaluation set

TravelUAV indexes individual frames. Frames from the same episode share a path to `<map>/<episode ID>/merged_data.json`. Counting distinct paths gives the number of navigation episodes in each split.

| Validation split | Maps | Frame entries | Episodes |
| --- | ---: | ---: | ---: |
| `seen` | 11 | 75,374 | 1,418 |
| `unseen` | 9 | 89,222 | 1,587 |
| **Total** | **12** | **164,596** | **3,005** |

The splits share eight maps, including `TropicalIsland`. Each episode belongs to exactly one split.

### Verify the dataset counts

Run this in Bash with Git and Python 3.9 or later. The example uses only the Python standard library. You can run it without a GPU, model weights, or a simulator.

It reads the validation indexes from `vendor/TravelUAV` when available. On a fresh clone, it downloads two JSON files from a pinned GitHub revision (about 20 MB total).

```bash
git clone https://github.com/Admire-ljb/AeroDive.git
cd AeroDive
python3 - <<'PY'
import json
from pathlib import Path
from urllib.request import urlopen

rev = "5730117a572cc80c6dc6c47bda0e4a6043e56c9e"
base = f"https://raw.githubusercontent.com/buaa-colalab/TravelUAV/{rev}"
all_episodes = set()
total_frames = 0

for split in ("seen", "unseen"):
    path = f"data/uav_dataset/{split}_valset.json"
    local = Path("vendor/TravelUAV") / path
    if local.is_file():
        rows = json.loads(local.read_bytes())
    else:
        with urlopen(f"{base}/{path}", timeout=60) as response:
            rows = json.load(response)
    episodes = {row["json"] for row in rows}
    maps = {path.split("/")[0] for path in episodes}
    assert all_episodes.isdisjoint(episodes), "An episode appears in both splits"
    all_episodes.update(episodes)
    total_frames += len(rows)
    print(f"{split}: {len(maps)} maps, {len(rows):,} entries, {len(episodes):,} episodes")

all_maps = {path.split("/")[0] for path in all_episodes}
print(f"total: {len(all_maps)} maps, {total_frames:,} entries, {len(all_episodes):,} episodes")
PY
```

The script checks the evaluation indexes without running the simulator.

```text
seen: 11 maps, 75,374 entries, 1,418 episodes
unseen: 9 maps, 89,222 entries, 1,587 episodes
total: 12 maps, 164,596 entries, 3,005 episodes
```

If your counts differ, compare your local indexes with [TravelUAV at `5730117`](https://github.com/buaa-colalab/TravelUAV/tree/5730117a572cc80c6dc6c47bda0e4a6043e56c9e/data/uav_dataset).

## Closed-loop experiment design

```mermaid
flowchart LR
    T["Instruction"] --> M["Skydive"]
    S["TravelUAV simulator"] -->|Camera frames| V["PyRUA video stream"]
    V -->|Live video| M
    M -->|Action request| A["AeroDive adapter"]
    A -->|Simulated motion| S
    S -->|Motion feedback| M
    S -->|Trajectory and stop reason| E["Evaluation"]
```

1. **Offline replay.** Match each instruction to its camera frames and pose logs, then check that the timestamps line up.
2. **Closed-loop flight.** For each simulated flight, record the view and pose before and after each action, along with its latency, so we can trace a wrong turn back to the decision that caused it.
3. **Evaluation by split.** Report success rate, navigation error, and interaction latency separately for `seen` and `unseen`. Keep the episode IDs so others can replay failures.

<p align="center">
  <img src="docs/images/works-on-my-island.webp" width="420" alt="A smug cat pilot with a laptop on a tiny tropical island says “It works on my island.”">
</p>

## Upstream resources

| Resource | What you’ll find |
| --- | --- |
| [TravelUAV paper](https://arxiv.org/abs/2410.07087) · [Source code](https://github.com/buaa-colalab/TravelUAV/tree/5730117a572cc80c6dc6c47bda0e4a6043e56c9e) | Navigation tasks, simulator design, and evaluation methods |
| [TravelUAV dataset](https://huggingface.co/datasets/wangxiangyu0814/TravelUAV) · [Simulation environments](https://huggingface.co/datasets/wangxiangyu0814/TravelUAV_env) | Trajectories, camera images, and runnable scenes |
| [PyRUA-Skydive](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/80838c818d8cadf0ca5f4cd409378ab053e77a33/README.md) · [Setup guide](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/80838c818d8cadf0ca5f4cd409378ab053e77a33/docs/skydive/RECIPE.md) | Real-time video, action interfaces, and robotics examples |

Third-party code, datasets, model weights, and simulator binaries are distributed by their respective projects. Please follow each project’s license and citation guidelines.
