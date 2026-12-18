# AeroDive 双栏论文

[英文主稿](AeroDive.pdf) · [中文阅读稿](AeroDive-zh.pdf) · [英文入口](main.tex) · [中文入口](main-zh.tex) · [逐条统计](v311-results.csv) · [核数脚本](audit_v311.py)

## 2026 年 12 月 18 日修订

两版均为 7 页正文和 1 页参考文献。文章的核心问题是，无人机选定一个位置后，实际下降、稳定悬停和模型复核分别改变了什么。Skydive 负责搜索、识别、发起下降和决定停止。执行器用深度反馈控制接近，悬停达标后才能接受下一次停止。代码里的 landing 对应正文的 Dive，指向低空悬停。

| 证据 | 范围 | 可支持的判断 |
| --- | --- | --- |
| 表 1 的 M 组 | 7 个版本反复使用同一组五地图任务，三条已见、两条未见 | V3.11 成功 3/5。各版本同时涉及多项改动，不能单独归因于提示或控制器。 |
| 表 1 的 U 组 | 暂停时完成的未见队列前 19 条，均来自 TropicalIsland | 11/19 成功，13/19 曾到达范围内。覆盖未见物体 19/629、未见场景 0/958。第 20 条中途暂停，不计分。 |
| 表 2 | 在两组 V3.11 的实际路径上截断，按截断距离重算 SPL | U 组首次请求时停止、首次悬停达标时停止和实际策略分别成功 1、11、11 条。两次放弃范围外停止后均未成功。固定历史重算不等同于重新运行策略。 |
| 图 3 和表 3 | U 组八条失败与 M 组的一次车辆误停 | U10、U11、U13、U18 飞抵目标上方水平距离 5 米内但没有请求下降。U13 和 U19 曾进入三维计分范围。 |
| 图 1、图 4、表 4 | V3.4 岛屿预实验及 V3.2 航路上的 V3.3 控制器回放 | 三条配对航路的终点目标距离均值从 16.24 米降至 9.34 米。回放没有再调用模型判停。 |

U 组 19 个任务 ID 对应 16 组目标坐标。最前两个 ID 在 V3.4 岛屿预实验中出现过，剔除后成功 9/17。前 14 个 ID 还在更早的单目实验中出现过，剔除这 14 个后为 2/5。两种剔除范围有包含关系。以上结果不能当作完整未见划分的成绩。未补跑其他任务。

## 编译与查数

采用 [CVPR 作者包](https://github.com/cvpr-org/author-kit) 的 cvpr.sty 和 ieeenat_fullname.bst，保留匿名预印本格式。英文用 pdfLaTeX，中文用 XeLaTeX 和 Fandol 字体。两个入口共用样式、图、表和文献，正文分别在 english.tex 与 chinese.tex。源码包内已包含编译所需的全部图表，不需要仿真器、账号或原始飞行归档。以 TeX Live 2025 和 Python 3.10 以上版本在源码目录运行。

```text
latexmk -pdf -halt-on-error -outdir=build main.tex
latexmk -xelatex -halt-on-error -outdir=build main-zh.tex
python -B audit_v311.py --csv
```

生成文件位于 build 子目录。发布的中文 PDF 为缺少 Unicode 映射的 GB1 字体补充了 Adobe-GB1-UCS2 映射，便于复制和检索。直接编译所得 PDF 的显示内容相同。

CSV 共 59 行飞行记录，包含七轮五地图实验、19 条已完成的岛屿任务和五条 V3.4 岛屿预实验。它们合计只有 27 个任务 ID。按 group 区分批次，prefix 是 U 组，v311-maps 是 V3.11 的 M 组。order 从 1 开始，跨组不能用 order 连接。各次飞行的 SPL 在 CSV 中是比例，论文乘以 100。delay_steps 从首次在目标上方水平距离 5 米内的决策到首次下降请求计步，absent 表示截止首次请求或终止尚未满足该条件，no_dive 表示满足条件但没有下降。nearest_step 在全部决策中取水平距离最小处。repeats 仅比较四元位移提议，涵盖未获执行的命令。

## 原始证据索引

在完整项目的 paper/cvpr 目录运行以下命令，仅需 Python 标准库。原始飞行归档仅保留在本地。GitHub 仓库和源码包均不包含完整仿真数据、账号或服务日志。只需复核已发布的主表时，请使用上文的 --csv 命令。

```text
python -B audit_v311.py
python -B trajectories.py
python -B evidence.py
```

- audit_v311.py 读取 runs/full/manifest.json、runs/analysis 下各版五条飞行归档、v311-unseen-paused-19.zip、channels-v310/summary.json 和 episodes-29.csv。它逐条复核采样距离、事件顺序、截断得分、旧判据触发和子集重叠。加 --write 会从这些归档重新生成 benchrows.tex、failrows.tex、v311-results.csv 及图 3 的三张图像。图 3d 坐标随脚本核验。表 2 手工排版，计分值由脚本独立核对。
- trajectories.py 核验 V3.4 岛屿预实验的 319 次决策、1,638 个机体状态和 13 段下降，并检查图 4。evidence.py 核验配对回放、距离残差及误差界。表 4 的回放数据来自 runs/analysis/direct-v33-offline.json。图 1 取自 V3.4 当时的归档。V3.10 才修正相机通道，早期帧不用于比较颜色。
- 方法对应 aerodive 下的 skydive_only.py、travel_io.py、travel_session.py、travel_sim.py、descent_progress.py 和 depth_landing.py。原始深度图和制动过程中的连续速度样本未完整留档，相关核验依赖日志。模型服务后端版本也无法固定。

## 投稿前核对

保持匿名。作者信息、单位、基金、利益冲突、图像与日志公开权限，以及目标会议当期的格式和披露要求仍需作者确认。OpenAI Codex 辅助了代码阅读、核数、写作、翻译和排版。后续补充实验时须区分版本、开发任务重叠和未见子集，保留停止时机对照的同路径假设。
