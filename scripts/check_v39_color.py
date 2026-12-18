"""Post-evaluation only. Sample the ModularPark target in the original archived frames."""
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]/"runs"/"analysis"


def sample(state, target, down):
    x,y,z,w = state["orientation"]
    body_to_world = np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    forward,right,depth = body_to_world.T @ (np.asarray(target)-state["position"])
    # TravelUAV DownCamera is co-located with the vehicle, 256 px square, 90 deg FOV.
    assert depth>0 and down.shape==(256,256,3)
    u,v = round(127.5+128*right/depth), round(127.5-128*forward/depth)
    assert 3 <= u <= 252 and 3 <= v <= 252
    rgb = down[v-3:v+4,u-3:u+4].mean(axis=(0,1))
    return u,v,*rgb.round(2)


def main():
    out=ROOT/"flight-v39-maps"/"color-check.csv"
    out.parent.mkdir(exist_ok=True)
    with ZipFile(ROOT/"v39-maps-flight-samples-5.zip") as z:
        manifest=json.loads(z.read("manifest.json"))
        i,row=next((i,r) for i,r in enumerate(manifest,1) if r["scene"]=="ModularPark")
        key=f"{i:02}-{row['id'][:6]}/"
        meta=json.loads(z.read(key+"frames.json"))
        assert meta["cameras"][-1]=="DownCamera" and "red car" in meta["instruction"].lower()
        indices={m["step"]:m["sample"] for m in meta["moves"]}
        states=json.loads(z.read(key+"trajectory.json"))
        with out.open("w",encoding="utf-8-sig",newline="") as fp:
            writer=csv.writer(fp)
            writer.writerow(["轮末","状态编号","下视横坐标","下视纵坐标","回放R均值","回放G均值","回放B均值"])
            for step in range(53,61):
                idx=indices[step]
                frame=np.array(Image.open(io.BytesIO(z.read(key+f"frames/{idx:06}.jpg"))))
                writer.writerow([step,idx,*sample(states[idx],meta["target_post_eval"],frame[:,-256:])])


if __name__=="__main__":
    main()
