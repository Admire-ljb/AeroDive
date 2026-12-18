"""Offline flight review. Use --maps for V3.4 or --v35 through --v311 for comparisons."""
import argparse
import base64
import csv
import io
import json
import math
import os
from pathlib import Path
import subprocess
import zipfile

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1] / "runs" / "analysis"
NAMES = ["白衣行人", "绿色帐篷 ①", "迷彩帐篷", "绿色帐篷 ②", "灰犀牛"]
MAP_NAMES = {"ModernCityMap": "绿色摩托车", "ModularPark": "红色汽车", "NewYorkCity": "警告标志",
             "Carla_Town04": "紫色汽车", "Carla_Town07": "蓝色汽车"}
STAGE = {"start": "起点", "take off": "爬升", "cruise": "巡航", "left": "左移",
         "right": "右移", "landing": "下降", "hover": "悬停", "stop": "判停"}
END = {"waypoint_limit": "达到轮数上限", "stop": "主动判停", "collision": "碰撞",
       "incomplete_descent": "未完成下降", "clearance_limit": "净空重选达上限",
       "clearance_unavailable": "净空数据不可用", "attitude_unstable": "姿态未稳定",
       "descent_stalled": "下降卡滞"}
FPS = 12
FONTS = {}


def replay_font(bold):
    custom = os.environ.get("AERODIVE_CJK_FONT")
    if custom:
        path = Path(custom).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"AERODIVE_CJK_FONT file not found: {path}")
        return path
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    noto = Path("/usr/share/fonts/opentype/noto")
    for weight in ([True, False] if bold else [False]):
        for path in (windows/("msyhbd.ttc" if weight else "msyh.ttc"),
                     noto/("NotoSansCJK-Bold.ttc" if weight else "NotoSansCJK-Regular.ttc")):
            if path.is_file():
                return path
    raise FileNotFoundError("Install a Chinese font or set AERODIVE_CJK_FONT to a font file.")


def write_text(draw, xy, text, size=21, color="#f6fafb", bold=False):
    if (size,bold) not in FONTS:
        FONTS[size,bold] = ImageFont.truetype(str(replay_font(bold)),size)
    draw.text(xy,text,font=FONTS[size,bold],fill=color,anchor="lm")


def load_case(z, row, index):
    folder = f"{index:02}-{row['id'][:6]}/"
    def get(f):
        return json.loads(z.read(folder+f))
    meta, states, result = [get(f) for f in ("frames.json","trajectory.json","result.json")]
    events = [json.loads(v) for v in z.read(folder+"events.jsonl").splitlines()]
    assert row['id']==meta['id']==result['id']
    assert meta['cameras']==['FrontCamera','LeftCamera','RightCamera','RearCamera','DownCamera']
    pos = [v['position'] for v in states]
    target = meta['target_post_eval']
    def pt(p):
        return [round(p[1]-pos[0][1],4),round(pos[0][0]-p[0],4)]
    def distance(p):
        return [round(math.dist(p,target),4), round(math.dist(p[:2],target[:2]),4),
                round(target[2]-p[2],4)]
    assert abs(distance(pos[-1])[0]-result['distance_to_object_m'])<.001
    if "reference_endpoint_post_eval" in meta:
        assert abs(math.dist(pos[-1],meta["reference_endpoint_post_eval"])-result["ne_m"])<.001
    assert result['termination']==events[-1]['termination']
    frames = []
    def capture(k,step,label,code,final=False):
        frame = dict(sample=k,step=step,label=label,code=code,d=distance(pos[k]),
                     image=f"{folder}frames/{k:06}.jpg",final=final)
        # Only attach the setpoint reported for this decision. A launch frame or
        # landing without one must not inherit the last cruise setpoint.
        altitude=events[step-1].get("altitude") if step and code!="recovery" else None
        if altitude:
            frame["altitude"]={name:altitude[name] for name in ("target_m","correction_m","mode")
                               if name in altitude}
        frame["ticks"] = 30 if final else 16 if k==0 else 12 if code in ("landing","hover","replan","recovery") else 3
        frames.append(frame)
    capture(0,0,"起点","start")
    k = 0
    for step,e in enumerate(events,1):
        assert e["step"]==step
        # Each preflight reads the paused pose BEFORE this action. In a replay
        # it belongs to the preceding image, including at launch.
        clearance = e.get("preflight",{}).get("clearance_m")
        if clearance is not None and frames[-1]["code"]!="recovery":
            frames[-1]["clearance_m"] = clearance
        if e.get("replan_reason"):
            # The proposal itself was rejected, including a proposed landing.
            assert not e["predict_done"] and e["state_samples"]==0
            assert not e.get("controller") and e["world_waypoints"]==[]
            capture(k,step,"退回重选","replan",bool(e["termination"]))
            frames[-1].update(reason=e["replan_reason"],preflight=e.get("preflight",{}))
            continue
        if e['predict_done']:
            capture(k,step,"停止请求被拒" if e.get("stop_rejected") else "判停","stop",bool(e["termination"]))
            continue
        hi = k + e.get('state_samples',5)
        if hi==k:
            assert e["stage"]=="landing"
            hover = e["controller"]["outcome"]=="hover"
            capture(k,step,"原位悬停" if hover else "下降中断","hover" if hover else "landing",bool(e["termination"]))
            continue
        # Image indices are real sample numbers. The last segment of a V3.11
        # descent may finish before the fifth sample, with no padding.
        images = [v for v in meta['frames'] if k<v<=hi]
        assert images[-1]==hi
        recovery=e.get("recovery")
        if recovery is not None:
            assert hi==k+6 and images==[hi-1,hi]
            assert e["stage"] in ("take off","cruise","left","right")
            capture(hi-1,step,STAGE[e["stage"]]+" · 恢复前",e["stage"])
            frames[-1]["ticks"]=12
            capture(hi,step,"姿态恢复", "recovery",bool(e["termination"]))
            frames[-1].update(recovery=recovery,clearance_m=recovery["clearance_m"])
            k=hi
            continue
        for j,num in enumerate(images,1):
            code = e["stage"]
            label = STAGE[code]
            if code=="landing":
                if num==hi and e["controller"]["outcome"]=="hover":
                    code="hover"
                    label="悬停" if e["controller"]["segments"] else "原位悬停"
                elif num==hi and not e["controller"]["segments"] and e["controller"].get("holds"):
                    label="原位制动"
                else:
                    label=f"下降 · 第 {j} 段"
            capture(num,step,label,code,e['termination'] is not None and num==hi)
            if num==hi and code=="landing" and e["termination"] in ("descent_stalled","collision"):
                segments=e["controller"]["segments"]
                last=segments[-1] if segments else {}
                tracking=last.get("tracking",{})
                # A later hold can make contact even after the last descent
                # segment completed. Do not label that hold as a short segment.
                if tracking.get("outcome") in ("stalled","contact"):
                    frames[-1]["descent_samples"]=last["samples"]
                    frames[-1]["tracking"]=tracking
                    frames[-1]["label"]=f"下降 · 第 {len(segments)} 段未完成"
            if num==hi and e.get("controller",{}).get("final_m") is not None:
                frames[-1]["clearance_m"]=e["controller"]["final_m"]
        k = hi
    assert k+1==len(states)
    assert list(dict.fromkeys(f["sample"] for f in frames))==meta['frames']
    # Diagnostics use achieved positions only and are never part of an observation.
    # A landing or recovery may save several images for one decision. Only
    # the final position counts towards the decision's height and revisit.
    endpoints={f["step"]:f["sample"] for f in frames}
    assert list(endpoints)==list(range(len(events)+1))
    heights=[round(pos[0][2]-pos[k][2],3) for k in endpoints.values()]
    search=[(0,pos[0][:2])]
    revisits=[]
    for e in events:
        if e["predict_done"] or e.get("replan_reason") or e.get("stage")=="landing":
            continue
        i=e["step"]
        xy=pos[endpoints[i]][:2]
        if any(i-j>=10 and math.dist(xy,old)<=5 for j,old in search):
            revisits.append(i)
        search.append((i,xy))
    name=NAMES[index-1] if row["scene"]=="TropicalIsland" else MAP_NAMES[row["scene"]]
    landings=[e for e in events if e.get("stage")=="landing" and not e.get("replan_reason") and not e["predict_done"]]
    replans=sum(f["code"]=="replan" for f in frames)
    recoveries=[f["recovery"] for f in frames if f["code"]=="recovery"]
    return dict(number=index,name=name,scene=row["scene"],id=row['id'],steps=len(events),
                closest=result["closest_m"],final_m=result["distance_to_object_m"],
                ne=result["ne_m"],spl=100*result["spl"],oracle=result["oracle"],
                attempts=len(landings),hovers=sum(e["controller"]["outcome"]=="hover" for e in landings),
                replans=replans,recoveries=len(recoveries),
                settled_recoveries=sum(r["settled"] for r in recoveries),
                reconnects=max(e.get("segment",0) for e in events),
                contact=any(s["collision"]["has_collided"] for s in states),
                heights=heights,peak=max(heights),search_steps=len(search)-1,
                revisits=len(revisits),revisit_steps=revisits,
                max_error=get("start_sync.json")[-1]["max_error_m"],
                outcome=END[result['termination']],success=result['success'],split=row['split'],
                path=[pt(p) for p in pos],target=pt(target),frames=frames,
                prompt=meta["instruction"]),states,target


def movie_frame(case, f, sheet, i):
    img=Image.new("RGB",(1600,960),"#0b1723")
    dr=ImageDraw.Draw(img)
    mint,muted,amber="#53e5c1","#aac2d5","#ffc272"
    def label(x,y,s,n=21,c="#f4fbff",b=False):
        write_text(dr,(x,y),s,n,c,b)
    label(38,42,"AERODIVE   /   "+case["version"],24,mint,True)
    label(359,42,f"{case['number']:02}   {case['scene']}   ·   {case['name']}   ·   {case['id'][:6]}",25,b=True)
    label(1192,42,"TRAVELUAV    /    采样回放",21,muted,True)
    for cam,x,y,side,title in [(4,38,95,676,"下视"),(0,726,95,329,"前视"),(3,1067,95,329,"后视"),
                              (1,726,442,329,"左视"),(2,1067,442,329,"右视")]:
        # Preserve the whole camera image. Do not interpolate between exposures.

        tile=sheet.crop((cam*256,0,(cam+1)*256,256)).resize((side,side),Image.Resampling.BICUBIC)
        img.paste(tile,(x,y))
        dr.rounded_rectangle((x+7,y+7,x+73,y+42),radius=6,fill="#112739")
        label(x+19,y+24,title,20,b=True)
    label(1421,113,"轨迹俯视",20,mint,True)
    label(1421,149,"上北 · 右东",18,muted)
    path=case['path']
    target=case['target']
    a,b=zip(*path,target)
    scale=min(125/max(12,max(a)-min(a)),360/max(12,max(b)-min(b)))
    def dot(p):
        return 1487+(p[0]-(max(a)+min(a))/2)*scale,387+(p[1]-(max(b)+min(b))/2)*scale
    def point(p,r,c,outline=None):
        u,v=dot(p)
        dr.ellipse((u-r,v-r,u+r,v+r),fill=c,outline=outline,width=2)
    dr.line([dot(v) for v in path],fill="#415364",width=3)
    if f['sample']:
        dr.line([dot(v) for v in path[:f["sample"]+1]],fill=mint,width=4)
    point(target,10,None,amber)
    point(path[f["sample"]],5,mint)
    label(1421,627,"●  当前",18,mint)
    label(1421,662,"○  目标",18,amber)
    label(1421,729,"事后标注",18,muted)
    caption=f"第 {f['step']} / {case['steps']} 轮"
    if f['code'] in ("replan","recovery") and f['final']:
        caption+=" · "+f["label"]
    label(38,814,caption,25,b=True)
    label(38,864,case["outcome"] if f['final'] else f["label"],28,
          amber if f['final'] and not case['success'] else mint,True)
    for x,title,n in zip((370,706,1042),("三维距离","水平距离","高于目标"),f['d']):
        label(x,814,title,21,muted)
        label(x,862,f"{n:.2f} m",30,b=True)
    label(1350,815,"采样编号",20,muted)
    label(1350,862,f"{f['sample']:04}",29,b=True)
    dr.rectangle((38,907,1556,911),fill="#264355")
    dr.rectangle((38,907,38+1518*i/(len(case['frames'])-1),911),fill=mint)
    footer="采样图像按动作顺序播放，下降段放慢。距离根据飞行记录计算，未发给 Skydive。"
    if f.get("recovery"):
        r=f["recovery"]
        footer="姿态恢复后已稳定" if r["settled"] else "姿态恢复后未稳定"
        footer+=f"　倾角 {r['tilt_before_deg']:.1f}° → {r['tilt_after_deg']:.1f}°　漂移 {r['drift_m']:.2f} m"
        footer+=f"　净空 {r['clearance_m']:.2f} m" if r["clearance_m"] is not None else "　净空不可用"
    elif "descent_samples" in f:
        tracking=f["tracking"]
        footer=f"下降末段采样 {f['descent_samples']} / 5"
        if "duplicate_ticks" in tracking:
            footer+=f"　重复时间戳 {tracking['duplicate_ticks']} 次"
        if "legacy_stall_windows" in tracking:
            footer+=f"　旧卡滞判据触发 {tracking['legacy_stall_windows']} 个窗口"
    elif f.get("altitude"):
        altitude=f["altitude"]
        height=f["d"][2]-case["frames"][0]["d"][2]
        footer=f"相对起点高度 {height:.2f} m"
        if altitude.get("target_m") is not None:
            footer+=f"　巡航设定 {altitude['target_m']:.2f} m"
        if altitude.get("correction_m") is not None:
            footer+=f"　计划补偿 {altitude['correction_m']:+.2f} m（向上为正）"
    label(38,935,footer,16,muted)
    return img


def export_film(z,case,out_dir):
    filename=f"{case['number']:02}-{case['id'][:6]}.mp4"
    args=['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','1600x960',
          '-framerate',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-preset','veryfast','-crf','17',
          '-threads','4','-pix_fmt','yuv420p','-movflags','+faststart',str(out_dir/filename)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        for i,f in enumerate(case["frames"]):
            sheet=Image.open(io.BytesIO(z.read(f["image"])))
            assert sheet.size==(1280,256)
            rgb=movie_frame(case,f,sheet,i).tobytes()
            for _ in range(f['ticks']):
                proc.stdin.write(rgb)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg encoding error")
    return filename


def read_baseline(manifest, cases, version):
    previous=[]
    with zipfile.ZipFile(ROOT/f"v3{version}-maps-flight-samples-5.zip") as z:
        if json.loads(z.read("manifest.json"))!=manifest:
            raise ValueError("The evaluation manifests differ")
        for i,(row,current) in enumerate(zip(manifest,cases),1):
            old,_,_=load_case(z,row,i)
            if old["prompt"]!=current["prompt"] or math.dist(old["target"],current["target"])>.01:
                raise ValueError("Different navigation inputs or start pose")
            old["version"]=f"V3.{version}"
            for frame in old["frames"]:
                frame["image"]=base64.b64encode(z.read(frame["image"])).decode("ascii")
            previous.append(old)
    return previous


def write_comparison(out_dir, batches):
    with (out_dir/"comparison.csv").open("w",newline="",encoding="utf-8-sig") as out:
        writer=csv.writer(out)
        headings=["地图","分组","任务ID","目标","版本","成功","结束原因","决策轮数","最近距离_m",
                  "终点距离_m","NE_m","SPL_pct","OSR命中","下降请求","悬停达标","重连次数","记录到AirSim接触",
                  "轮末相对起点最大爬升_m","搜索移动轮数","重访轮数_间隔至少10轮且水平5米内"]
        fields=["scene","split","id","name","version","success","outcome","steps","closest",
                "final_m","ne","spl","oracle","attempts","hovers","reconnects","contact",
                "peak","search_steps","revisits"]
        revision=int(batches[0][0]["version"].split(".")[-1])
        if revision>=7:
            headings.append("退回重选轮数")
            fields.append("replans")
        if revision>=9:
            headings.extend(["姿态恢复次数","恢复稳定次数"])
            fields.extend(["recoveries","settled_recoveries"])
        writer.writerow(headings)
        for pair in zip(*reversed(batches)):
            for case in pair:
                writer.writerow([case[k] for k in fields])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--maps",action="store_true")
    group=parser.add_mutually_exclusive_group()
    for n in (5,6,7,8,9,10,11):
        group.add_argument(f"--v3{n}",dest="revision",action="store_const",const=n)
    args=parser.parse_args()
    revision=args.revision or 4
    maps=args.maps or revision>4
    version=f"v3{revision}"
    tag=version+("-maps" if maps else "")
    OUT = ROOT / ("flight-"+tag)
    archive = ROOT / (tag+"-flight-samples-5.zip")
    OUT.mkdir(exist_ok=True)
    files=[]
    cases=[]
    t=0
    with zipfile.ZipFile(archive) as z, (OUT/"trajectory.csv").open("w",newline="",encoding="utf-8-sig") as out:
        assert z.testzip() is None
        w=csv.writer(out)
        w.writerow(["task","id","sample","timestamp_ns","north_m","east_m","down_m","vx","vy","vz",
                    "qx","qy","qz","qw","distance_m","horizontal_m","above_target_m","has_image","collision"])
        manifest=json.loads(z.read("manifest.json"))
        assert len(manifest)==5 and {r["scene"] for r in manifest}==(set(MAP_NAMES) if maps else {"TropicalIsland"})
        for i,row in enumerate(manifest,1):
            if revision>=10:
                cfg=json.loads(z.read(f"{i:02}-{row['id'][:6]}/run.json"))
                assert cfg["color_order"]=="bgr_to_rgb"
                if revision==11:
                    assert cfg["profile"]=="skydive-descent-maps"
                    assert cfg["controller_revision"]=="direct-v3.11"
                else:
                    assert cfg["profile"]=="skydive-color-maps"
            c,states,goal=load_case(z,row,i)
            c['version']=f"V3.{revision}"
            images={f['sample'] for f in c["frames"]}
            for j,s in enumerate(states):
                p=s['position']
                w.writerow([c["name"],c["id"],j,s["timestamp"],*p,*s["linear_velocity"],*s["orientation"],
                            math.dist(p,goal),math.dist(p[:2],goal[:2]),goal[2]-p[2],j in images,s['collision']['has_collided']])
            c['begin']=round(t,3)
            files.append(export_film(z,c,OUT))
            print(files[-1],len(images),len(states),c['begin'],flush=True)
            for f in c["frames"]:
                t+=f["ticks"]/FPS
                f['image']=base64.b64encode(z.read(f['image'])).decode('ascii')
            cases.append(c)
    with (OUT/"scores.csv").open("w",newline="",encoding="utf-8-sig") as out:
        fields=["scene","split","id","name","steps","outcome","success","oracle","closest",
                "final_m","ne","spl","attempts","hovers","reconnects","max_error","begin"]
        writer=csv.writer(out)
        headings=["地图","划分","任务ID","目标","决策轮数","终止原因","成功","规划到达",
                  "最近距离_m","最终距离_m","NE_m","SPL_pct","下降请求","稳定悬停","重连次数",
                  "首帧最大位置偏差_m","视频开始_s"]
        if revision>=7:
            headings.append("退回重选轮数")
            fields.append("replans")
        if revision>=9:
            headings.extend(["姿态恢复次数","恢复稳定次数"])
            fields.extend(["recoveries","settled_recoveries"])
        writer.writerow(headings)
        for case in cases:
            writer.writerow([case[key] for key in fields])
    (OUT/"clips.txt").write_text("".join("file '"+s+"'\n" for s in files),encoding="ascii")
    subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','1','-i','clips.txt',
                    '-c','copy','-movflags','+faststart',version+'-flights.mp4'],cwd=OUT,check=True)
    print("Duration",t,flush=True)
    page=Path(__file__).with_suffix(".html")
    if page.exists():
        batches=[cases]
        prior={11:(10,9),10:(9,),9:(8,5)}.get(revision,tuple(n for n in (6,5,4) if n<revision))
        for n in prior:
            batches.append(read_baseline(manifest,cases,n))
        if len(batches)>1:
            write_comparison(OUT,batches)
        info=json.dumps(batches,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
        (OUT/'index.html').write_text(page.read_text(encoding='utf8').replace('__CASES__',info),encoding='utf8')


if __name__=="__main__":
    main()
