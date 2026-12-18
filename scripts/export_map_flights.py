"""Create a replay package from the five finished cross-map jobs only."""
import argparse
from aerodive.profiles import REACQUIRE_MAPS, CONTEXT_MAPS, SEARCH_MAPS, run_folder, LANDING_PROTOCOLS, pilot_cases
from aerodive.skydive_only import REACQUIRE_CONTEXT, SCENE_CONTEXT, SEARCH_CONTEXT
from aerodive.depth_landing import DIRECT_REVISION, verified_hover
from scripts.compare_landing import trace
from aerodive.travel import ROOT,load,Task
from aerodive.travel_sim import CAMERAS
from aerodive.travel_io import mosaic
from PIL import Image
import numpy as np
import io,json,zipfile,hashlib
parser=argparse.ArgumentParser()
versions=parser.add_mutually_exclusive_group()
for n in (5,6,7,8,9,10,11):
    versions.add_argument(f"--v3{n}",dest="revision",action="store_const",const=n)
args=parser.parse_args()
revision=args.revision or 4
baselines={4:(REACQUIRE_MAPS,REACQUIRE_CONTEXT),5:(CONTEXT_MAPS,SCENE_CONTEXT),
           6:(SEARCH_MAPS,SEARCH_CONTEXT)}
if revision==11:
    from aerodive.depth_landing import MEASURED_REVISION
    from aerodive.profiles import DESCENT_MAPS, COLOR_MAPS, RECOVERY_MAPS
    from aerodive.skydive_only import IDENTITY_CONTEXT
    profile,context=DESCENT_MAPS,IDENTITY_CONTEXT
elif revision==10:
    from aerodive.profiles import COLOR_MAPS, RECOVERY_MAPS
    from aerodive.skydive_only import RECOVERY_CONTEXT
    profile,context=COLOR_MAPS,RECOVERY_CONTEXT
elif revision==9:
    from aerodive.profiles import ALTITUDE_MAPS, RECOVERY_MAPS
    from aerodive.skydive_only import RECOVERY_CONTEXT
    profile,context=RECOVERY_MAPS,RECOVERY_CONTEXT
elif revision==8:
    from aerodive.profiles import ALTITUDE_MAPS
    from aerodive.skydive_only import ALTITUDE_CONTEXT
    profile,context=ALTITUDE_MAPS,ALTITUDE_CONTEXT
elif revision==7:
    from aerodive.profiles import CLEARANCE_MAPS
    from aerodive.skydive_only import CLEARANCE_CONTEXT
    profile,context=CLEARANCE_MAPS,CLEARANCE_CONTEXT
else:
    profile,context=baselines[revision]
version=f"v3{revision}"
p=run_folder(profile)
path=ROOT/"runs"/f"{version}-maps-flight-samples-5.zip"
manifest=load(p/"manifest.json")
assert tuple((r["scene"],r["split"],r["offset"]) for r in manifest)==pilot_cases(profile)
# Require the same task order for every baseline used in this comparison.
older_profiles=([RECOVERY_MAPS,COLOR_MAPS] if revision==11 else
                [RECOVERY_MAPS] if revision==10 else
                [CONTEXT_MAPS,ALTITUDE_MAPS] if revision==9 else
                [older for n,(older,_) in baselines.items() if n<revision])
for older in older_profiles:
    assert manifest==load(run_folder(older)/"manifest.json")
assert load(p/"progress.json")["status"]=="complete"
print('CHECK34')
tmp=path.with_suffix('.zip.tmp')
if path.exists():raise FileExistsError(path)
with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    z.write(p/"manifest.json","manifest.json")
    for i,x in enumerate(manifest,1):
        seq=x["id"]
        r=load(p/"records"/(seq+".json"))
        f=ROOT/r["run"]
        a=f/"sessions"/seq
        cfg=load(f/'run.json')
        assert cfg["profile"]==r["profile"]==profile
        if revision>=10:
            assert cfg["color_order"]=="bgr_to_rgb"
        assert cfg["decision_source"]==cfg["policy"]=="skydive"
        assert cfg["start_camera_sync"] and cfg["require_verified_hover"]
        assert cfg["landing_protocol"]==LANDING_PROTOCOLS[profile]
        expected_controller=MEASURED_REVISION if revision==11 else DIRECT_REVISION
        assert cfg["controller_revision"]==expected_controller and cfg["turns"]==200
        assert cfg["ids"]==[seq] and cfg["scene"]==x["scene"] and cfg["split"]==x["split"]
        assert not any(cfg[k] for k in ("use_gt","always_help","stop_model","trajectory_model"))
        assert load(a/"session.json")["context"]==context
        assert load(a/"start_sync.json")[-1]["accepted"]
        assert len(list(f.parent.glob("attempt-*/sessions/*/result.json")))==1
        b=next((f/"predictions").glob("*"+seq))
        task=Task.read(ROOT/'data'/x['scene']/seq)
        key="%02d-%s/"%(i,seq[:6])
        for file in ('events.jsonl','trajectory.json','result.json','start_sync.json','000.png'):
            z.write(a/file,key+file)
        steps=[json.loads(l) for l in (a/"events.jsonl").read_text().splitlines()]
        end=0
        index=[dict(sample=0,step=0,stage="start")]
        for e in steps:
            if e.get("replan_reason"):
                assert revision>=7 and not e["predict_done"] and e["state_samples"]==0
                assert not e.get("controller") and e["world_waypoints"]==[]
                continue
            if e["predict_done"]:continue
            if revision==11 and e["stage"]=="landing":
                # A shortened segment contributes only its actual samples.
                control=e["controller"]
                counts=[v["samples"] for v in control["segments"]]
                assert all(1<=n<=5 for n in counts)
                assert e["state_samples"]==sum(counts)+control.get("holds",0)
            end+=e.get("state_samples",5)
            item=dict(sample=end,step=e["step"],stage=e["stage"])
            if e.get("recovery") is not None:
                # One decision, two images. sample is the final pose, which is
                # also the only pose sent to the model before the next move.
                assert revision>=9 and e["state_samples"]==6 and len(e["world_waypoints"])==7
                assert e["stage"] in ("take off","cruise","left","right")
                item["motion_sample"]=end-1
            index.append(item)
        state=load(a/"trajectory.json")
        assert len(state)==end+1
        result=load(a/'result.json')
        details=trace([s["position"] for s in state],steps,task.position)
        if revision>=7:
            assert details["landing_moves"]==sum(e.get("stage")=="landing" and not e.get("replan_reason")
                                                  for e in steps if not e["predict_done"])
        assert abs(details["final_m"]-result["distance_to_object_m"])<.0001
        assert steps[-1]["termination"]==result["termination"] and result==r["result"]
        assert [e["step"] for e in steps]==list(range(1,len(steps)+1))
        if result["termination"]=="stop":assert verified_hover(steps[-2].get("controller"))
        assert all(e.get("segment",0)>=0 for e in steps)
        z.writestr(key+"measures.json",json.dumps(details))
        z.write(f/'run.json',key+'run.json')
        frames=[]
        for q in sorted((b/"frontcamera").glob("*.png")):
            num=int(q.stem)
            # PIL reads the cv2 prediction PNGs as RGB. Match the actual stream
            # used for this run, including the old red/blue swap through V3.9.
            tiles=[np.asarray(Image.open(b/k.lower()/q.name)) for k in CAMERAS]
            if revision<10:
                tiles=[tile[:,:,::-1] for tile in tiles]
            if not num:
                assert np.array_equal(np.asarray(mosaic(tiles)),np.asarray(Image.open(a/"000.png")))
            stream=io.BytesIO()
            Image.fromarray(np.concatenate(tiles,axis=1)).save(stream,"JPEG",quality=85,subsampling=2,optimize=True)
            z.writestr(key+"frames/"+q.stem+".jpg",stream.getvalue(),compress_type=zipfile.ZIP_STORED)
            frames.append(num)
        assert set(v["sample"] for v in index)<=set(frames)
        assert {v["motion_sample"] for v in index if "motion_sample" in v}<=set(frames)
        meta=dict(id=seq,split=r['split'],cameras=CAMERAS,frames=frames,moves=index,target_post_eval=list(task.position),instruction=task.instruction)
        if revision>=9:
            meta["reference_endpoint_post_eval"]=list(task.reference[-1]["position"])
        z.writestr(key+"frames.json",json.dumps(meta,ensure_ascii=False))
        print(key,len(frames),len(steps),len(state),flush=True)
tmp.rename(path)
print(path.name,path.stat().st_size)
print(hashlib.sha256(path.read_bytes()).hexdigest())
print("DONE34")
