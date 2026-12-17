# AeroDive

> I've completely solved zero-shot UAV vision-language navigation.<br>
> A new era—the AeroDive era—is coming.<br>
> Code coming soon 👀

<p align="center">
  <img src="docs/images/which-palm-tree.webp" width="680" alt="A cat pilot hears “Turn left at the palm tree.” The island is covered in palms. “Which one?”">
</p>

🏝️ The full TravelUAV evaluation covers **3,005 episodes across 12 maps**. [Dataset breakdown](#full-evaluation-set) · [Experiment design](#closed-loop-experiment-design)

## Zero-shot UAV vision-language navigation

Can a drone follow a written instruction, recover from a wrong turn, and stop near its target without any task-specific training?

AeroDive explores that question in [TravelUAV](https://github.com/buaa-colalab/TravelUAV) using [PyRUA-Skydive](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Skydive). The model gets a first-person camera feed and motion feedback. Each move changes what the drone can see, giving the model a chance to correct its course.

**The code is here.** [Get started](docs/getting-started.md) with the offline tests, then try the [simulator bridge](aerodive/bridge.py) or run the [full evaluation](scripts/full_eval.py). The table below describes the benchmark. Flight results are not included in this release.

## Full evaluation set

| Validation split | Maps | Frame entries | Episodes |
| --- | ---: | ---: | ---: |
| `seen` | 11 | 75,374 | 1,418 |
| `unseen` | 9 | 89,222 | 1,587 |
| **Total** | **12** | **164,596** | **3,005** |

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
