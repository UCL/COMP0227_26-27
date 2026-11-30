"""A labelled set of a saved run, for pySLAM's object detector: the true box of every object in some of its frames.

    pixi run python ../sim/make_boxes.py $E [--every 5] [--classes "sofa, cushion, ..."] [--out $E/labelled]
    pixi run -e semantics object-detection --method YOLOE --prompt "sofa, cushion, ..." \\
        --evaluate $E/labelled --images $E/images

Reads the run's object annotations (results/object*.png and objects.json, from explore_demo.py --objects or
add_objects.py) and writes OUT/boxes.json in the COCO format, as Lab 04's labelled set: one box per object in
each chosen frame, around all its pixels, named with Replica's class names. An object of which a frame shows
fewer than --min-pixels pixels gets no box there (too small to be fair to a detector).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_data import RunData  # noqa: E402

# Replica's classes of things a robot could be asked about (not the walls, floor, windows, doors, plugs ...)
THINGS = ("sofa, cushion, table, chair, stool, lamp, book, vase, indoor-plant, plant-stand, pot, basket, blanket, "
          "plate, candle, cabinet, rug, picture, shelf, tv-screen, bed, pillow, bin, bowl, cup, bottle, box, clock")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", help="a saved run with object annotations (--objects, or add_objects.py)")
    ap.add_argument("--every", type=int, default=5, help="use every N-th saved frame (default 5)")
    ap.add_argument("--classes", default=THINGS, help="Replica's classes to label, separated by commas "
                                                      "(default: the things of a room; only those in the run count)")
    ap.add_argument("--min-pixels", type=int, default=600, help="the fewest pixels of an object which get a box")
    ap.add_argument("--out", help="the labelled set's folder (default EXPORT/labelled)")
    args = ap.parse_args()

    run = RunData(args.export)
    if not (run.dir / "objects.json").exists():
        raise SystemExit(f"{run.dir} has no objects.json: run add_objects.py on it first")
    objects = {o["id"]: o for o in json.loads((run.dir / "objects.json").read_text())["objects"]}
    wanted = [c.strip() for c in args.classes.split(",") if c.strip()]
    out = Path(args.out) if args.out else run.dir / "labelled"
    out.mkdir(parents=True, exist_ok=True)

    images, annotations, used = [], [], {}
    for k in range(0, len(run.frames), args.every):
        ids = np.asarray(Image.open(run.dir / "results" / f"object{k:06d}.png")).astype(np.int64) - 1
        image_id = len(images) + 1
        images.append({"id": image_id, "file_name": f"frame{k:06d}.jpg", "width": run.width, "height": run.height})
        counts = np.bincount(ids[ids >= 0].ravel())
        for oid in np.flatnonzero(counts >= args.min_pixels):
            o = objects.get(int(oid))
            if o is None or o["class"] not in wanted:
                continue
            v, u = np.nonzero(ids == oid)
            x0, y0, x1, y1 = int(u.min()), int(v.min()), int(u.max()) + 1, int(v.max()) + 1
            used[o["class"]] = used.get(o["class"], 0) + 1
            annotations.append({"id": len(annotations) + 1, "image_id": image_id,
                                "category_id": wanted.index(o["class"]) + 1, "bbox": [x0, y0, x1 - x0, y1 - y0],
                                "area": (x1 - x0) * (y1 - y0), "iscrowd": 0, "object_id": int(oid)})
    categories = [{"id": i + 1, "name": c} for i, c in enumerate(wanted)]
    info = {"description": f"The true boxes of Replica's objects in every {args.every}th saved frame of "
                           f"{run.dir.name}, made by sim/make_boxes.py from its object annotations: one box per "
                           f"object, around all its pixels (objects of fewer than {args.min_pixels} pixels left out). "
                           "Class names are Replica's."}
    (out / "boxes.json").write_text(json.dumps({"info": info, "images": images, "annotations": annotations,
                                                "categories": categories}))
    per = ", ".join(f"{c} {used[c]}" for c in wanted if c in used)
    print(f"\033[92mSummary: labelled set of {len(images)} frames, {len(annotations)} boxes in {len(used)} classes "
          f"({per}); saved in {out}\033[0m")


if __name__ == "__main__":
    main()
