# AeroDive

> I've completely solved zero-shot UAV vision-language navigation.<br>
> A new era—the AeroDive era—is coming.<br>
> Code coming soon.

<p align="center">
  <img src="docs/images/which-palm-tree.webp" width="680" alt="A cat pilot hears “Turn left at the palm tree.” The island is covered in palms. “Which one?”">
</p>

🏝️ **[Pick six episodes](#reproduce-the-selection)** from TravelUAV’s `TropicalIsland` map with a short Python example. The simulator integration and flight results haven’t been released yet.

## Zero-shot UAV vision-language navigation

Can a drone follow a written instruction, recover from a wrong turn, and stop near its target without any task-specific training?

AeroDive explores that question in [TravelUAV](https://github.com/buaa-colalab/TravelUAV) using [PyRUA-Skydive](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Skydive). The model gets a first-person camera feed and motion feedback. Each move changes what the drone can see, giving the model a chance to correct its course.

## Start with six flights

TravelUAV indexes individual frames. Multiple frames can point to the same `<map>/<episode ID>/merged_data.json` file, so counting rows would overstate the number of flights.

| Validation split | Frame entries on `TropicalIsland` | Unique episodes | Sample size |
| --- | ---: | ---: | ---: |
| `seen` | 10,118 | 165 | 3 |
| `unseen` | 17,451 | 266 | 3 |

For each split, we keep only `TropicalIsland` entries, sort the unique episode IDs in lexicographic order, and take the first three. That gives everyone the same six flights for checking data loading and replay. We’ll use the full validation splits to measure navigation performance.

### Reproduce the selection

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
for split in ("seen", "unseen"):
    path = f"data/uav_dataset/{split}_valset.json"
    local = Path("vendor/TravelUAV") / path
    if local.is_file():
        rows = json.loads(local.read_bytes())
    else:
        with urlopen(f"{base}/{path}", timeout=60) as response:
            rows = json.load(response)
    paths = [r["json"] for r in rows if r["json"].startswith("TropicalIsland/")]
    ids = sorted({p.split("/")[1] for p in paths})
    print(f"{split}: {len(paths)} entries, {len(ids)} episodes")
    print("  sample:", *ids[:3], sep="\n    ")
PY
```

The script prints the counts and three IDs per split. Check the first ID in each group against this table.

| Split | First episode ID |
| --- | --- |
| `seen` | `002420e9-9fd9-4bc9-abd7-661597c317d3` |
| `unseen` | `003bcdd9-efe0-448c-b484-4eebe8b324d0` |

If your counts or IDs differ, compare your local indexes with [TravelUAV at `5730117`](https://github.com/buaa-colalab/TravelUAV/tree/5730117a572cc80c6dc6c47bda0e4a6043e56c9e/data/uav_dataset).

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
2. **Single flight.** Run one episode in the simulator. Record the view and pose before and after each action, along with its latency, so we can trace a wrong turn back to the decision that caused it.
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
