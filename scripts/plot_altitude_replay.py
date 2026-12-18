"""Build a standalone comparison from the paired altitude-v38b AirSim replay."""
import json
import math
from pathlib import Path


OUT = Path(__file__).resolve().parents[1] / "runs/analysis/altitude-v38b"
STEPS = range(16, 42)


def relative(run):
    actions = run["actions"]
    if [a["step"] for a in actions] != list(range(1, 43)) or actions[-1]["stage"] != "landing":
        raise ValueError("Expected 41 approach actions and one landing")
    values = [actions[i-1]["gain_m"] - actions[15]["gain_m"] for i in STEPS]
    if not all(map(math.isfinite, values)) or not math.isclose(
            -values[-1], run["loss_16_41_m"], abs_tol=1e-6):
        raise ValueError("Measured heights and net drop disagree")
    return values


def chart(series):
    low = min(-.5, math.floor(min(map(min, series))*2)/2)
    high = max(.5, math.ceil(max(map(max, series))*2)/2)
    x = lambda i: 68 + 32*i
    y = lambda v: 20 + (high-v)*246/(high-low)
    parts = []
    for i in range(round(2*low), round(2*high)+1):
        level = y(i/2)
        parts.append(f'<path d="M68 {level} H868" stroke="{"#7491a5" if i==0 else "#263d50"}"/>'
                     f'<text x="54" y="{level+5}" text-anchor="end">{i/2:g}</text>')
    for i in range(0,26,5):
        parts.append(f'<text x="{x(i)}" y="292" text-anchor="middle">{16+i}</text>')
    for j, values in enumerate(series):
        coords = " ".join(f"{x(i)},{y(v):.3f}" for i,v in enumerate(values))
        dash = 'stroke-dasharray="7 5"' if j == 0 else ""
        parts.append(f'<polyline points="{coords}" fill="none" stroke="var(--c{j})" '
                     f'stroke-width="3" stroke-linejoin="round" {dash}/>')
        for i,v in enumerate(values):
            parts.append(f'<circle cx="{x(i)}" cy="{y(v):.3f}" r="3" fill="var(--c{j})"/>')
    return "".join(parts)


def main():
    data = json.loads((OUT/"summary.json").read_text(encoding="utf8"))
    a,b = data["runs"]
    if data["scene"] != "Carla_Town04" or data["status"] != "complete" or a["label"] != "baseline":
        raise ValueError("Expected completed Town04 baseline and V3.8 replay")
    series = [relative(a), relative(b)]
    saved = series[1][-1] - series[0][-1]
    rows = []
    for j, (label, run) in enumerate((("未补偿",a),("V3.8 补偿",b))):
        rows.append(f'<tr><th style="color:var(--c{j})">{label}</th>'
                    f'<td>{run["loss_16_41_m"]:.3f} m</td>'
                    f'<td>{"未变" if run["xy_unchanged"] else "已改变"}</td>'
                    f'<td>{"通过" if run["hover_verified"] else "未通过"}</td>'
                    f'<td>{run["final_clearance_m"]:.2f} m</td></tr>')
    doc = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AeroDive · Town04 平飞高度复盘</title>
<style>
:root{{--c0:#ffbb76;--c1:#62ebca;background:#091520;color:#ecf6ff;font:16px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}}
main{{max-width:960px;margin:auto;padding:3vh 2vw}}section{{background:#102131;border:1px solid #294154;border-radius:14px;padding:18px 22px}}
header,footer,.row{{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}}
header,small,p,footer{{color:#a9c0d0;font-size:14px}}header b,strong{{color:var(--c1)}}h1{{font-size:clamp(21px,3vw,30px);margin:13px 0 4px}}
svg{{width:100%;display:block;fill:#b7cbda;font-size:15px;cursor:crosshair}}input{{width:100%;accent-color:var(--c1)}}
.row{{margin:7px 0}}output{{font-weight:600}}#a{{color:var(--c0)}}#b{{color:var(--c1)}}
table{{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;margin:12px 0}}
th,td{{padding:10px 7px;border-bottom:1px solid #294154}}th:first-child{{text-align:left}}thead th{{font-size:14px;color:#a9c0d0;font-weight:400}}
@media(max-width:640px){{section{{padding:12px}}.row,table{{font-size:13px}}th,td{{padding:8px 4px}}svg{{font-size:21px}}}}
</style><main>
<header><b>AERODIVE　/　TRAVELUAV</b><span>Carla_Town04　·　AirSim 离线重放</span></header>
<h1>25 步平飞，净掉高{"减少" if saved >= 0 else "增加"} {abs(saved):.3f} 米</h1>
<p>重放 V3.5 已保存的同一组动作。两组分别以第 16 步结束时的高度为零点，负值表示低于各自的起始高度。</p>
<section><div class="row"><b>相对高度变化 / m</b><small>横轴为动作步数</small></div>
<svg id="plot" viewBox="0 0 905 306" role="img" aria-label="第16至41步，两组相对高度变化">
{chart(series)}<path id="mark" d="M868 10V270" stroke="#dceaf4" stroke-dasharray="2 4"/></svg>
<div class="row"><b id="step"></b><output id="a"></output><output id="b"></output></div>
<input type="range" aria-label="选择动作步数" min="16" max="41" step="1" value="41" id="pick">
</section>
<div style="overflow-x:auto"><table><thead><tr><th>组别</th><th>净掉高</th><th>XY 指令</th><th>悬停验证</th><th>最终净空</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p>净掉高按第 16 步高度减去第 41 步高度计算。XY 核验逐一比较提交的水平航点与原指令，实际航迹可能有偏差。第 42 步执行下降，最终净空取自悬停时的下视深度测量。</p>
<footer>本次仅检查飞行控制，未调用 Skydive，未测导航成功率（SR）。</footer></main>
<script>
const s={json.dumps(series,allow_nan=False)}, $=id=>document.getElementById(id),p=$('pick');
function update(){{
 const i=Number(p.value)-16;
 $('step').textContent='第 '+p.value+' 步';
 $('a').textContent='┄ 未补偿　'+s[0][i].toFixed(3)+' m';
 $('b').textContent='━ V3.8 补偿　'+s[1][i].toFixed(3)+' m';
 $('mark').setAttribute('transform','translate('+(32*(i-25))+' 0)');
}}
p.oninput=update;
$('plot').onpointermove=e=>{{const r=$('plot').getBoundingClientRect();p.value=16+Math.round(((e.clientX-r.left)*905/r.width-68)/32);update()}};
update();
</script></html>"""
    (OUT/"replay.html").write_text(doc,encoding="utf8")
    print(OUT/"replay.html", [round(s[-1],4) for s in series])


if __name__ == "__main__":
    main()
