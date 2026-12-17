# AeroDive

> I've completely solved zero-shot UAV vision-language navigation.<br>
> A new era—the AeroDive era—is coming.<br>
> Code coming soon.

😉 **实际进度**　目前可以复现 `TropicalIsland` 验证集统计，选出 6 条轨迹。完整仿真代码和闭环评测结果尚未发布。

## 无人机零样本视觉语言导航

只给一句导航指令和连续的机载画面，没有针对任务的额外训练，模型能否识别地标、及时修正航向，并在目标附近停下？

AeroDive 从 `TropicalIsland` 地图开始，计划把 [TravelUAV](https://github.com/buaa-colalab/TravelUAV) 的无人机仿真任务接入 [PyRUA-Skydive](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Skydive) 的实时视频交互框架，逐步验证模型在飞行中根据新画面调整决策的能力。

## 从 6 条轨迹开始

TravelUAV 的验证集按帧建立索引。同一条轨迹的多帧记录指向同一个 `<地图>/<轨迹 ID>/merged_data.json`。因此，挑选任务时先按地图过滤，再按轨迹 ID 去重。

| 验证集 | TropicalIsland 索引条目 | 独立轨迹 | 首轮选取 |
| --- | ---: | ---: | ---: |
| `seen` | 10,118 | 165 | 3 |
| `unseen` | 17,451 | 266 | 3 |

为方便不同机器复现，两个集合各自按 ID 字典序取前 3 条。这个小样本用于检查数据和回放流程，完整评测应覆盖各自的验证集。

### 复现选样

在 Bash 中运行以下命令。只需 Git 和 Python 3.9+，无需 GPU、模型权重或仿真器。脚本优先读取本地 `vendor/TravelUAV`，缺少索引时会从 GitHub 读取固定版本的两份 JSON，合计约 20 MB。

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

程序会列出每组的统计和 3 个完整 ID。可用每组第一个 ID 核对结果。

| 验证集 | 首条轨迹 ID |
| --- | --- |
| `seen` | `002420e9-9fd9-4bc9-abd7-661597c317d3` |
| `unseen` | `003bcdd9-efe0-448c-b484-4eebe8b324d0` |

如果本地统计有差异，请先检查 `vendor/TravelUAV` 的版本。上表使用 [TravelUAV @ 5730117](https://github.com/buaa-colalab/TravelUAV/tree/5730117a572cc80c6dc6c47bda0e4a6043e56c9e/data/uav_dataset) 的索引。

## 闭环实验设计

```mermaid
flowchart LR
    T["导航指令"] --> M["Skydive"]
    S["TravelUAV 仿真环境"] -->|相机画面| V["PyRUA 视频接口"]
    V -->|实时视频| M
    M -->|动作请求| A["AeroDive 动作适配器"]
    A -->|仿真动作| S
    S -->|轨迹与终止状态| E["评测记录"]
```

1. **离线回放**　对齐选中轨迹的指令、前视图像和位姿日志，按帧检查时间顺序。
2. **单任务闭环**　接入仿真相机，将模型请求转换为仿真动作。每步记录动作前后的画面、位姿和耗时，便于回看模型在哪里偏离路线。
3. **分组评测**　分别报告 `seen` 与 `unseen` 的导航成功率、终点误差和交互延迟，保留轨迹 ID 以便复查失败案例。

## 上游资源

| 资源 | 用途 |
| --- | --- |
| [TravelUAV 论文](https://arxiv.org/abs/2410.07087) · [代码](https://github.com/buaa-colalab/TravelUAV/tree/5730117a572cc80c6dc6c47bda0e4a6043e56c9e) | 了解导航任务、仿真平台和评测方法 |
| [TravelUAV 数据集](https://huggingface.co/datasets/wangxiangyu0814/TravelUAV) · [仿真环境](https://huggingface.co/datasets/wangxiangyu0814/TravelUAV_env) | 获取轨迹、相机图像和可运行的场景 |
| [PyRUA-Skydive 中文说明](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/80838c818d8cadf0ca5f4cd409378ab053e77a33/README_zh.md) · [环境配置](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/80838c818d8cadf0ca5f4cd409378ab053e77a33/docs/skydive/RECIPE.md) | 了解实时视频传输和动作接口，参考上游机器人示例 |

仓库不分发第三方源码、数据、权重或仿真程序。若使用上游资源，请遵循各项目的许可和引用说明。
