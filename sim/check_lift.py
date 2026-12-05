"""Check lift_detections() alone: are the points it lifts on the object they came from?

    pixi run python ../sim/check_lift.py EXPORT [--detections DET] [--poses slam] [--every 10] [--code FILE]

Detections are lifted with your lift_detections(), and each detection's points are compared with the
annotated box (objects.json, grown by --margin) of the object its mask shows: the true object under most of
its pixels (results/object*.png). Reported, per class and overall: how many detections were lifted (the rest
returned None), and the share of their points inside the right box.

Without --detections the detections are the oracle's (the true masks, see inventory.py --oracle): exact
masks, so this checks the geometry (intrinsics, pose, which way the axes go). With --detections (YOLOE's),
the masks spill over the objects' edges onto what lies behind: this checks which pixels you trust. With the
true poses it checks your function alone; with pySLAM's (--poses slam), it adds pySLAM's error.

--csv FILE writes a row per detection: its frame, class, true object, mask size, the share of the mask on
that object (below 1: the detector's mask spills onto other things), the median depth under it, how many
points your function kept, and the share of them in the box. Sort it, group it by class or by depth, and
look at the worst frames (EXPORT/images/frameNNNNNN.jpg) to see where and why the lifting fails.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))

import assessment  # noqa: E402
from inventory import CLASS_MAPS, MIN_PIXELS, Run, lift_detections, read_detections  # noqa: E402


def inside(points: np.ndarray, box: dict, margin: float) -> np.ndarray:
    """Which points lie in the box (center, sizes, rotation: its axes as columns), grown by margin."""
    R = np.asarray(box["rotation"], dtype=float)
    local = (points - np.asarray(box["center"], dtype=float)) @ R
    return np.all(np.abs(local) <= np.asarray(box["sizes"], dtype=float) / 2 + margin, axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", help="a run: a folder of explore_demo.py --export ... --objects")
    ap.add_argument("--detections", metavar="DIR", help="a detector's saved detections (default: the oracle's)")
    ap.add_argument("--min-score", type=float, default=0.3, help="with --detections: the lowest score used (default 0.3)")
    ap.add_argument("--poses", choices=("true", "slam"), default="true", help="the camera poses (default true)")
    ap.add_argument("--every", type=int, default=1, help="check every Nth saved frame (default 1: all of them)")
    ap.add_argument("--csv", metavar="FILE", help="write one row per detection, to find where the lifting fails")
    ap.add_argument("--margin", type=float, default=0.05, help="m by which each box is grown (default 0.05)")
    ap.add_argument("--class-map", choices=sorted(CLASS_MAPS), default="yoloe",
                    help="the classes checked: those of this class map (default yoloe)")
    ap.add_argument("--code", help="the file with your functions (default: Assessments/Assessment_03/queryable_map.py)")
    args = ap.parse_args()
    assessment.use(args.code)

    run = Run(args.export, args.poses)
    objects = {o["id"]: o for o in json.loads((Path(args.export) / "objects.json").read_text())["objects"]}
    class_map = CLASS_MAPS[args.class_map]
    detected = read_detections(args.detections, args.min_score) if args.detections else None
    per_class: dict[str, list] = {}
    rows: list[dict] = []
    none = 0
    for fr in run.frames[:: args.every]:
        k = fr["frame"]
        T = run.poses.get(k)
        if T is None:
            continue
        ids = run.object_ids(k)
        depth = run.depth(k)
        if detected is None:  # the oracle: each object of the class map in view, its true mask
            dets = [(int(oid), ids == oid) for oid in np.unique(ids)
                    if int(oid) in objects and objects[int(oid)]["class"] in class_map]
        else:  # the detector's masks, each with the true object under most of its pixels
            dets = []
            for _, _, mask in detected(k):
                under = ids[mask]
                under = under[under >= 0]
                if len(under):
                    dets.append((int(np.bincount(under).argmax()), mask))
        for oid, mask in dets:
            o = objects.get(oid)
            pixels = int(np.count_nonzero(mask))
            if o is None or o["class"] not in class_map or pixels < MIN_PIXELS:
                continue
            on_object = float(np.mean(ids[mask] == oid))  # 1 for the oracle; below 1: the mask spills off the object
            d = depth[mask]
            d = d[d > 0]
            row = {"frame": k, "class": class_map[o["class"]], "object_id": oid, "mask_pixels": pixels,
                   "mask_on_object": round(on_object, 3),
                   "median_depth_m": round(float(np.median(d)), 3) if len(d) else "",
                   "points": 0, "share_in_box": ""}
            P = lift_detections(mask, depth, run.K, T)
            if P is None or len(P) == 0:
                none += 1
                rows.append(row)
                continue
            P = np.asarray(P, dtype=float).reshape(-1, 3)
            share = float(inside(P, o, args.margin).mean())
            row.update(points=len(P), share_in_box=round(share, 3))
            rows.append(row)
            per_class.setdefault(class_map[o["class"]], []).append((share, len(P)))

    print(f"{'class':<14} {'lifted':>6} {'median share in box':>20} {'median points':>14}")
    for cls in sorted(per_class):
        v = np.array(per_class[cls])
        print(f"{cls:<14} {len(v):>6} {np.median(v[:, 0]):>20.2f} {np.median(v[:, 1]):>14.0f}")
    allv = np.array([x for v in per_class.values() for x in v]) if per_class else np.zeros((0, 2))
    if len(allv) == 0:
        raise SystemExit("no detection was lifted")
    source = Path(args.detections).name if args.detections else "oracle"
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{len(rows)} detections written to {args.csv} (share_in_box empty: lift_detections returned None)")
    print(f"\033[92mSummary: lift_detections, {source}, {args.poses} poses: {len(allv)} of {len(allv) + none} detections "
          f"lifted; median share of points in the right box (+{args.margin:.2f} m) {np.median(allv[:, 0]):.2f}, "
          f"{np.mean(allv[:, 0] >= 0.9):.0%} of detections with at least 90% in it\033[0m")


if __name__ == "__main__":
    main()
