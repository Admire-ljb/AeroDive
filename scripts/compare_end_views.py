"""Build an offline, side-by-side view of the final recorded camera images."""

import base64
import json
import math
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1] / "runs" / "analysis"
VERSIONS = ("V3.9", "V3.10", "V3.11")
CAMERAS = ["FrontCamera", "LeftCamera", "RightCamera", "RearCamera", "DownCamera"]
TARGETS = {"ModernCityMap": "绿色摩托车", "ModularPark": "红色汽车",
           "NewYorkCity": "警告标志", "Carla_Town04": "紫色汽车", "Carla_Town07": "蓝色汽车"}
REASONS = {"stop": "主动判停", "waypoint_limit": "达到轮数上限", "collision": "碰撞或路径卡滞",
           "incomplete_descent": "下降未完成", "clearance_limit": "净空重选达上限",
           "clearance_unavailable": "净空数据不可用", "attitude_unstable": "姿态未稳定",
           "descent_stalled": "下降卡滞"}


def last_view(archive, index, row, version):
    folder = f"{index:02}-{row['id'][:6]}/"
    meta, states, result = (json.loads(archive.read(folder + name + ".json"))
                            for name in ("frames", "trajectory", "result"))
    sample = meta["frames"][-1]
    if (meta["id"] != row["id"] or result["id"] != row["id"] or
            meta["cameras"] != CAMERAS or sample != len(states) - 1):
        raise ValueError(f"{version} {row['scene']} final image and trajectory disagree")
    pos, target = states[-1]["position"], meta["target_post_eval"]
    distance = math.dist(pos, target)
    if not math.isclose(distance, result["distance_to_object_m"], abs_tol=.001):
        raise ValueError(f"{version} {row['scene']} final distance mismatch")
    raw = archive.read(folder + f"frames/{sample:06}.jpg")
    reason = result["termination"]
    view = dict(version=version, sample=sample, success=result["success"],
                reason=REASONS.get(reason, reason), distance=distance,
                horizontal=math.dist(pos[:2], target[:2]),
                image=base64.b64encode(raw).decode("ascii"))
    return meta["instruction"], target, pos[:2], view


def collect(versions=VERSIONS):
    manifest = None
    scenes = {}
    for version in versions:
        tag = version.lower().replace(".", "")
        with zipfile.ZipFile(ROOT / f"{tag}-maps-flight-samples-5.zip") as archive:
            rows = json.loads(archive.read("manifest.json"))
            if manifest is None:
                manifest = rows
                if len(rows) != 5 or {r["scene"] for r in rows} != set(TARGETS):
                    raise ValueError("Expected one matched task per map")
            elif rows != manifest:
                raise ValueError(f"{version} benchmark manifest mismatch")
            for i, row in enumerate(rows, 1):
                scene = row["scene"]
                prompt, target, xy, view = last_view(archive, i, row, version)
                case = scenes.setdefault(scene, dict(name=TARGETS[scene], prompt=prompt,
                                                    target=target, positions={}, views=[]))
                if case["prompt"] != prompt or math.dist(case["target"], target) > .001:
                    raise ValueError(f"{version} {scene} task mismatch")
                case["positions"][version] = xy
                case["views"].append(view)
    for case in scenes.values():
        xy = case.pop("positions")
        case.pop("target")
        if "V3.10" in xy and "V3.11" in xy:
            case["gap"] = math.dist(xy["V3.10"], xy["V3.11"])
    return scenes


PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>AeroDive · 飞行末帧对比</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#091522;color:#eff6fe;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1250px;margin:auto;padding:28px 22px}header{font-weight:650;color:#6fe1c5;letter-spacing:.1em;font-size:13px}
h1{font-size:clamp(23px,3vw,32px);margin:8px 0}p,small,dt{color:#aec1d5}p{margin:10px 0}.bar,.row,nav{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.bar,.row{justify-content:space-between}button,select{color:inherit;background:#102132;border:1px solid #36506a;border-radius:7px;padding:8px 13px;font:inherit;cursor:pointer}
button[aria-pressed=true]{color:#081720;background:#6fe1c5;border-color:#6fe1c5}
button:hover,select:hover{border-color:#6fe1c5}#cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(280px,100%),1fr));gap:15px;margin:18px 0}
article{border:1px solid #29415a;border-radius:13px;padding:15px;background:#102131;min-width:0}h2{margin:0;font-size:22px}
.frame{position:relative;aspect-ratio:1;overflow:hidden;background:#050b11;margin:10px 0;border-radius:6px}
img{display:block;position:absolute;width:500%;height:100%;max-width:none;top:0}
#cards.full{grid-template-columns:1fr}.full .frame{aspect-ratio:5}.full img{width:100%}
dl{margin:10px 0 0;display:flex;gap:32px}dt{font-size:14px}dd{margin:0;font-size:21px;font-variant-numeric:tabular-nums}
.good,#gap,summary{color:#6fe1c5}.bad{color:#ffbd85}summary{cursor:pointer}details{padding:12px 0;border-top:1px solid #29415a}
#prompt{white-space:pre-wrap}#gap{font-size:18px}#notice{font-size:14px}
@media(max-width:640px){main{padding:16px}button,select{padding:7px 10px}dl{gap:18px}}
</style></head>
<body><main>
<header>AERODIVE　/　TRAVELUAV</header>
<h1>飞行末帧对比</h1>
<p>每个版本展示同一任务最后保存的画面，包括失败终止时的画面。各版飞行时长和终点可能不同。</p>
<div class="bar"><label>场景　<select id="scene"></select></label><nav id="cams" aria-label="相机视角"></nav></div>
<p id="gap"></p>
<div id="cards"></div>
<template id="card"><article>
<div class="row"><h2></h2><b></b></div>
<div class="frame"><img></div>
<div class="row"><small></small><small></small></div>
<dl><div><dt>到目标三维距离</dt><dd></dd></div><div><dt>到目标水平距离</dt><dd></dd></div></dl>
</article></template>
<p id="notice">V3.9 保留了当时的原始画面，红蓝通道互换。后续版本使用 RGB。所有画面直接取自归档，未做调色。</p>
<details><summary>查看英文原任务</summary><p id="prompt" lang="en"></p></details>
</main><script>
const scenes=__DATA__, labels=['前视','左视','右视','后视','下视','全幅']
const el=id=>document.getElementById(id)
const meters=value=>value.toFixed(2)+' m'
let camera=4
function draw(){
 const name=el('scene').value, task=scenes[name], full=camera===5
 el('prompt').textContent=task.prompt
 el('gap').textContent=task.gap==null?'':'V3.10 与 V3.11 的飞行终点水平相距 '+meters(task.gap)
 Array.from(el('cams').children).forEach((b,i)=>b.setAttribute('aria-pressed',String(i===camera)))
 const cards=el('cards')
 cards.replaceChildren()
 cards.classList.toggle('full',full)
 for(const view of task.views){
   const card=el('card').content.firstElementChild.cloneNode(true)
   card.querySelector('h2').textContent=view.version
   const outcome=card.querySelector('b')
   outcome.className=view.success?'good':'bad'
   outcome.textContent=(view.success?'成功':'失败')+' · '+view.reason
   const img=card.querySelector('img')
   img.alt=[name,view.version,labels[camera],'末帧'].join(' ')
   img.src='data:image/jpeg;base64,'+view.image
   img.style.left=full?'0':(-100*camera)+'%'
   const [cameraLabel,sample]=card.querySelectorAll('small')
   cameraLabel.textContent=full?'从左至右 · 前、左、右、后、下':labels[camera]
   sample.textContent='采样 '+view.sample
   const [distance,horizontal]=card.querySelectorAll('dd')
   distance.textContent=meters(view.distance)
   horizontal.textContent=meters(view.horizontal)
   cards.append(card)
 }
}
for(const [name,task] of Object.entries(scenes))el('scene').add(new Option(name+' · '+task.name,name))
el('scene').value='ModularPark'
el('scene').onchange=draw
labels.forEach((label,index)=>{
 const b=document.createElement('button')
 b.textContent=label
 b.onclick=()=>{camera=index;draw()}
 el('cams').append(b)
})
draw()
</script></body></html>
"""


def render(scenes):
    data = json.dumps(scenes, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return PAGE.replace("__DATA__", data.replace("<", r"\u003c"))


if __name__ == "__main__":
    html = render(collect())
    output = ROOT / "flight-v311-maps" / "end-views.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(output)
