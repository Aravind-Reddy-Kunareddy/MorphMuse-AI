"""Download selected Quick, Draw! simplified NDJSON files and rasterise to 28x28 images."""
from pathlib import Path
import json, urllib.request, gzip, io, random, argparse
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["tree","house","flower","bird","sun","cloud","mountain","moon"]
BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/"

def drawing_to_image(drawing, size=28):
    points = [(x,y) for stroke in drawing for x,y in zip(stroke[0], stroke[1])]
    canvas = Image.new("L", (size,size), 0)
    if not points:
        return np.zeros((size,size), dtype=np.uint8)
    xs, ys = zip(*points); minx,maxx=min(xs),max(xs); miny,maxy=min(ys),max(ys)
    spanx=max(maxx-minx,1); spany=max(maxy-miny,1)
    scale=20/max(spanx,spany)
    ox=(size-(maxx-minx)*scale)/2; oy=(size-(maxy-miny)*scale)/2
    draw=ImageDraw.Draw(canvas)
    for stroke in drawing:
        coords=[(int((x-minx)*scale+ox),int((y-miny)*scale+oy)) for x,y in zip(stroke[0],stroke[1])]
        if len(coords)==1: draw.ellipse((coords[0][0]-1,coords[0][1]-1,coords[0][0]+1,coords[0][1]+1), fill=255)
        elif len(coords)>1: draw.line(coords, fill=255, width=2)
    return np.asarray(canvas, dtype=np.uint8)

def download_class(name, limit, cache_dir):
    cache_dir.mkdir(parents=True, exist_ok=True)
    path=cache_dir/f"{name}.ndjson"
    if not path.exists():
        url=BASE_URL+name+".ndjson"
        print(f"Downloading {name}...")
        urllib.request.urlretrieve(url, path)
    samples=[]
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row=json.loads(line)
            if row.get("recognized") and row.get("drawing"):
                samples.append(drawing_to_image(row["drawing"]))
                if len(samples)>=limit: break
    return samples

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--per-class",type=int,default=3000)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed)
    cache=ROOT/"datasets"/"quickdraw"
    out=ROOT/"datasets"/"processed"; out.mkdir(parents=True,exist_ok=True)
    xs=[]; ys=[]
    for label,name in enumerate(CLASSES):
        samples=download_class(name,args.per_class,cache)
        print(f"{name}: {len(samples)} drawings")
        xs.extend(samples); ys.extend([label]*len(samples))
    X=np.asarray(xs,dtype=np.uint8)[...,None]
    y=np.asarray(ys,dtype=np.int64)
    indices=np.random.permutation(len(y)); X=X[indices]; y=y[indices]
    n=len(y); n_train=int(.8*n); n_val=int(.1*n)
    np.savez_compressed(out/"quickdraw_28x28.npz",
        x_train=X[:n_train], y_train=y[:n_train],
        x_val=X[n_train:n_train+n_val], y_val=y[n_train:n_train+n_val],
        x_test=X[n_train+n_val:], y_test=y[n_train+n_val:])
    (ROOT/"models"/"labels.json").write_text(json.dumps(CLASSES,indent=2),encoding="utf-8")
    print(f"Saved {n} images to {out/'quickdraw_28x28.npz'}")

if __name__=="__main__": main()
