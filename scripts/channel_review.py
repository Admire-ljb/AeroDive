"""Offline visual comparison of actual Skydive input mosaics and the independent PNG measurements."""
import base64
import json
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]/"runs"/"analysis"
LABEL = {"FrontCamera":"前视","LeftCamera":"左视","RightCamera":"右视",
         "RearCamera":"后视","DownCamera":"下视"}


def read():
    result=json.loads((ROOT/"channels-v310"/"summary.json").read_text(encoding="utf8"))
    assert result["stream_checked"] and result["pairs"]==result["bgr"]==25
    assert result["corrected_mae"]==0
    scenes=[]
    with ZipFile(ROOT/"v39-maps-flight-samples-5.zip") as old, \
            ZipFile(ROOT/"v310-maps-flight-samples-5.zip") as new:
        manifest=json.loads(old.read("manifest.json"))
        assert manifest==json.loads(new.read("manifest.json"))
        for i,row in enumerate(manifest,1):
            name=row["scene"]
            scene=result["scenes"][name]
            assert scene["sync"]["accepted"] and scene["mosaic_mae"]==0
            measurements=[]
            for key,label in LABEL.items():
                entry=scene["cameras"][key]
                assert entry["order"]=="bgr" and entry["corrected_max"]==0
                measurements.append([label,entry["raw_mae"],entry["corrected_mae"]])
            key=f"{i:02}-{row['id'][:6]}/000.png"
            images=[base64.b64encode(z.read(key)).decode("ascii") for z in (old,new)]
            scenes.append(dict(name=name,images=images,measurements=measurements))
    return scenes


PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AeroDive · 相机通道验证</title>
<style>
*{box-sizing:border-box}body{background:#0b1520;color:#e8f1f8;margin:0;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1340px;margin:auto;padding:3vw}header{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
small,a,strong{color:#64e4d1}a{text-decoration:none}h1{font-size:clamp(22px,3vw,34px);margin:.5rem 0}h2{font-size:18px}
p{color:#aec6d7;margin:10px 0 22px}button{font:inherit;color:#c6dcec;border:1px solid #38536a;background:#102434;border-radius:7px;padding:6px 12px;cursor:pointer}
button[aria-pressed=true]{background:#66e8d6;color:#092127;border-color:#66e8d6}nav{display:flex;flex-wrap:wrap;gap:8px}
section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-top:20px}
figure{margin:0;border:1px solid #273f54;background:#102232;border-radius:12px;overflow:hidden}
figcaption{padding:10px 16px}img{display:block;width:100%;height:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid #273f54;padding:7px;text-align:right}td:first-child,th:first-child{text-align:left}
th{color:#9ebed5;font-size:14px}td:last-child{color:#66e8d6}
@media(max-width:740px){section{grid-template-columns:1fr}main{padding:16px}body{font-size:14px}}
</style><main>
<header><small>AERODIVE　/　TRAVELUAV</small><a href="index.html">打开两版飞行回放 →</a></header>
<h1>五个场景的相机颜色对照</h1>
<p>下图来自两次在线任务在同一起点保存的实际首帧。相机顺序为前、左、右、后、下。两次渲染的光照和细节可能略有差异。</p>
<nav aria-label="选择场景"></nav>
<section><figure><figcaption>V3.9　原始字节按 RGB 读取</figcaption><img alt="旧版五视角首帧"></figure>
<figure><figcaption>V3.10　<strong>将 BGR 转为 RGB</strong></figcaption><img alt="修正后五视角首帧"></figure></section>
<section><div><h2>独立同帧验证</h2>
<p>将仿真冻结后，对每路相机同时请求未压缩数据和无损 PNG，核验时间戳与姿态后逐像素比较。表中数值来自这次独立采集，单位为 8 位通道值，范围 0 至 255。</p>
<p><strong>25 / 25 路换序后均与 PNG 完全一致。</strong>五张编码前的拼图也通过了相同检查。</p></div>
<table><thead><tr><th>相机</th><th>原平均绝对误差</th><th>换序后误差</th></tr></thead><tbody></tbody></table></section>
</main><script>
const scenes=__SCENES__,nav=document.querySelector("nav");
function show(i){
  const current=scenes[i];
  Array.from(nav.children).forEach((b,j)=>b.setAttribute("aria-pressed",String(i===j)));
  document.querySelectorAll("img").forEach((img,j)=>{img.src="data:image/png;base64,"+current.images[j]});
  const t=document.querySelector("tbody");t.replaceChildren();
  for(const [label,raw,converted] of current.measurements){
    const row=t.insertRow();
    for(const val of [label,raw.toFixed(3),converted.toFixed(3)])row.insertCell().textContent=val;
  }
}
scenes.forEach((s,i)=>{const b=document.createElement("button");b.textContent=s.name;b.onclick=()=>show(i);nav.append(b)});show(1);
</script></html>"""


if __name__=="__main__":
    data=json.dumps(read(),separators=(",",":")).replace("<",r"\u003c")
    path=ROOT/"flight-v310-maps"/"channels.html"
    path.write_text(PAGE.replace("__SCENES__",data),encoding="utf8")
    print(path)
