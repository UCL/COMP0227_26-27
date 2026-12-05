"""Stage 3 of Assessment 3: an inventory of the objects in the room, from a run's export.

    pixi run python ../sim/inventory.py EXPORT --detections DET [--poses slam] [--out inventory.json]
    pixi run python ../sim/inventory.py EXPORT --oracle            # the true object masks as the detector

EXPORT is a folder written by `explore_demo.py --export EXPORT --every N --objects`; DET is a folder
written by pySLAM's detector on its frames:

    pixi run -e semantics python main_object_detection.py --method YOLO \\
        --images EXPORT/images --pattern '*.jpg' --save DET --headless

Each detection is lifted into the world: every pixel of its mask (eroded a little, with the depth
outliers removed) is back-projected with the frame's depth and pose (the true poses, or pySLAM's with
--poses slam). The detections of a class are then merged into objects by how much their 3D points
overlap, and each object gets a gravity-aligned box (Replica's world has z up). The result,
inventory.json, is what score_inventory.py compares with the room's annotations.

With --oracle the export's true object masks (results/object*.png) replace the detector: each object
in view becomes a detection of its class (mapped to the detector's names, see CLASS_MAPS), with score
1, and the object ids are thrown away. What is lost then is lost by the lifting and the merging alone.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import assessment

# Replica's classes -> the detector's names. "coco": YOLO's classes, as Lab 04's room0 set. "yoloe": the
# words of YOLOE's prompt (YOLOE_PROMPT), one per Replica class (the furniture and the things on it). For
# Replica's tables, "coffee table": YOLOE says "table" 3 times in 300 frames of room_0, "coffee table" 117
# times (and "side table" never).
CLASS_MAPS = {
    "coco": {"sofa": "couch", "table": "dining table", "chair": "chair", "stool": "chair", "vase": "vase",
             "book": "book", "indoor-plant": "potted plant"},
    "yoloe": {"sofa": "sofa", "chair": "armchair", "stool": "stool", "table": "coffee table", "vase": "vase",
              "book": "book", "indoor-plant": "potted plant", "cushion": "cushion", "lamp": "lamp", "basket": "basket",
              "blanket": "blanket", "pot": "plant pot", "plate": "plate", "candle": "candle", "picture": "picture",
              "cabinet": "cabinet"},
}
CLASS_MAP = CLASS_MAPS["coco"]
YOLOE_PROMPT = ", ".join(dict.fromkeys(CLASS_MAPS["yoloe"].values()))

VOXEL = 0.05          # m: the cell of the voxel sets that objects are merged by
ERODE = 3             # pixels: the mask is eroded by this much, so that its edges (often the background) are not lifted
STRIDE = 2            # every STRIDE-th pixel of the mask, in both directions, is lifted
MIN_PIXELS = 200      # a detection needs this many pixels with depth after the erosion
MAX_DEPTH = 6.0       # m: pixels further than this are not lifted


# ---------------------------------------------------------------------------------------------
# Reading a run
# ---------------------------------------------------------------------------------------------

def read_tum(path: Path) -> dict[float, np.ndarray]:
    """A TUM trajectory (t x y z qx qy qz qw) as {t: 4x4 camera-to-world}."""
    out = {}
    for row in np.loadtxt(path, comments="#", ndmin=2):
        t, p, q = row[0], row[1:4], row[4:8]
        x, y, z, w = q / np.linalg.norm(q)
        T = np.eye(4)
        T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        T[:3, 3] = p
        out[round(float(t), 6)] = T
    return out


class Run:
    """The saved frames of an export: images, depth, intrinsics, and a pose per frame."""

    def __init__(self, folder: str | Path, poses: str = "true"):
        self.dir = Path(folder)
        cam = json.loads((self.dir / "cam_params.json").read_text())["camera"]
        self.K = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1.0]])
        self.depth_scale = float(cam["scale"])
        with open(self.dir / "frames.csv", newline="") as f:
            self.frames = [dict(frame=int(r["frame"]), step=int(r["step"]), t=float(r["t"]), state=r["state"])
                           for r in csv.DictReader(f)]
        if poses == "true":
            traj = np.loadtxt(self.dir / "traj.txt").reshape(-1, 4, 4)
            self.poses = {k: traj[k] for k in range(len(traj))}
        elif poses == "slam":  # pySLAM's final poses, in the true world (see export.py); untracked frames have none
            final = read_tum(self.dir / "slam" / "trajectory_final.txt")
            self.poses = {fr["frame"]: final[round(fr["t"], 6)] for fr in self.frames if round(fr["t"], 6) in final}
        else:
            raise ValueError(f"poses: 'true' or 'slam', not {poses!r}")

    def depth(self, k: int) -> np.ndarray:
        d = cv2.imread(str(self.dir / "results" / f"depth{k:06d}.png"), cv2.IMREAD_UNCHANGED)
        return d.astype(np.float32) / self.depth_scale

    def object_ids(self, k: int) -> np.ndarray:
        """The true object id of each pixel (-1: nothing; ids of objects.json)."""
        return cv2.imread(str(self.dir / "results" / f"object{k:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.int32) - 1


def read_detections(folder: str | Path, min_score: float):
    """pySLAM's saved detections (main_object_detection.py --save): {frame: [(class, score, mask)]},
    the masks read lazily from masks/%06d.png (the detection's index at each pixel, 0 for none)."""
    folder = Path(folder)
    rows: dict[int, list] = {}
    with open(folder / "detections.csv", newline="") as f:
        for r in csv.DictReader(f):
            if float(r["score"]) >= min_score:
                rows.setdefault(int(r["frame"]), []).append((r["class"], float(r["score"]), int(r["index"])))

    def frame_detections(k: int):
        if k not in rows:
            return []
        index = cv2.imread(str(folder / "masks" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED)
        return [(cls, score, index == i) for cls, score, i in rows[k]]

    return frame_detections


def oracle_detections(run: Run, objects: dict[int, dict], class_map: dict = CLASS_MAP, min_pixels: int = MIN_PIXELS):
    """The true masks as detections: each mapped object in view, with its detector class and score 1."""

    def frame_detections(k: int):
        ids = run.object_ids(k)
        out = []
        for oid in np.unique(ids):
            o = objects.get(int(oid))
            if o is None or o["class"] not in class_map:
                continue
            mask = ids == oid
            if np.count_nonzero(mask) >= min_pixels:
                out.append((class_map[o["class"]], 1.0, mask))
        return out

    return frame_detections


# ---------------------------------------------------------------------------------------------
# The three steps of the inventory
# ---------------------------------------------------------------------------------------------

def lift_detections(mask: np.ndarray, depth: np.ndarray, K: np.ndarray, T_world_camera: np.ndarray) -> np.ndarray | None:
    """The 3D points (N x 3, world) of a detection, or None to skip it. Yours: queryable_map.py."""
    return assessment.code().lift_detections(mask, depth, K, T_world_camera)


def voxels(points: np.ndarray) -> set:
    return set(map(tuple, np.floor(points / VOXEL).astype(np.int64)))


def dilate(cells: set) -> set:
    """The cells and their 26 neighbours: a little slack for the pose and depth errors."""
    offsets = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    return {(x + a, y + b, z + c) for x, y, z in cells for a, b, c in offsets}


def associate_detections_with_objects(cls: str, cells: set, centre: np.ndarray, objects: list[dict], min_overlap: float, radius: float):
    """The object a detection belongs to, or None for a new one. Yours: queryable_map.py."""
    return assessment.code().associate_detections_with_objects(cls, cells, centre, objects, min_overlap, radius)


def fit_box_to_object(points: np.ndarray) -> dict:
    """A gravity-aligned box round an object's points. Yours: queryable_map.py."""
    return assessment.required(assessment.code().fit_box_to_object(points), "fit_box_to_object")


def merge_fragments(objects: list[dict], gap: float, min_touch: float = 0.1, log=print) -> list[dict]:
    """Merge objects of a class that are pieces of one: the part of an object seen between two others
    (a sofa between its cushions) or from two sides (a stool) does not overlap the rest in 3D, so the
    detections start two objects. Two objects of a class are merged when at least min_touch of the
    smaller one's voxels lie within gap (m) of the larger one's; repeated until nothing changes."""
    if gap <= 0:
        return objects
    reach = max(1, int(round(gap / VOXEL)))
    merged = True
    while merged:
        merged = False
        objects.sort(key=lambda o: -len(o["cells"]))
        for i, big in enumerate(objects):
            near = big["cells"]
            for _ in range(reach):
                near = dilate(near)
            for small in objects[i + 1:]:
                if small["class"] != big["class"]:
                    continue
                if len(small["cells"] & near) >= min_touch * len(small["cells"]):
                    for key in ("points", "frames", "scores"):
                        big[key] += small[key]
                    big["cells"] |= small["cells"]
                    big["dilated"] |= small["dilated"]
                    objects.remove(small)
                    merged = True
                    break
            if merged:
                break
    return objects


# ---------------------------------------------------------------------------------------------
# The inventory
# ---------------------------------------------------------------------------------------------

def build_inventory(run: Run, detections, min_overlap: float = 0.25, radius: float = 0.3,
                    min_observations: int = 2, fragment_gap: float = 0.0, max_points: int = 20000, log=print) -> dict:
    objects: list[dict] = []
    lifted = skipped = 0
    for fr in run.frames:
        k = fr["frame"]
        T = run.poses.get(k)
        dets = detections(k)
        if T is None or not dets:
            continue
        depth = run.depth(k)
        for cls, score, mask in dets:
            P = lift_detections(mask, depth, run.K, T)
            if P is None:
                skipped += 1
                continue
            lifted += 1
            cells = voxels(P)
            centre = np.median(P, axis=0)
            o = associate_detections_with_objects(cls, cells, centre, objects, min_overlap, radius)
            if o is None:
                o = dict(id=len(objects), **{"class": cls}, cells=set(), dilated=set(), points=[], frames=[], scores=[])
                objects.append(o)
            o["cells"] |= cells
            o["dilated"] |= dilate(cells)
            o["points"].append(P[np.random.default_rng(k).choice(len(P), min(len(P), 2000), replace=False)])
            o["frames"].append(k)
            o["scores"].append(score)
            pts = np.concatenate(o["points"])
            o["centre"] = np.median(pts, axis=0)
    candidates = len(objects)
    objects = merge_fragments(objects, fragment_gap, log=log)
    kept = []
    for o in objects:
        n = len(set(o["frames"]))
        if n < min_observations:
            continue
        pts = np.concatenate(o["points"])
        if len(pts) > max_points:
            pts = pts[np.random.default_rng(0).choice(len(pts), max_points, replace=False)]
        box = fit_box_to_object(pts)
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * box["sizes"] / 2
        kept.append({"id": len(kept), "class": o["class"], "center": box["center"].round(4).tolist(),
                     "sizes": box["sizes"].round(4).tolist(), "rotation": box["rotation"].round(6).tolist(),
                     "yaw_deg": round(np.degrees(box["yaw"]), 1),
                     "corners": (box["center"] + corners @ box["rotation"].T).round(4).tolist(),
                     "volume": round(float(np.prod(box["sizes"])), 5), "frames_seen": n,
                     "detections": len(o["frames"]), "mean_score": round(float(np.mean(o["scores"])), 3)})
    log(f"inventory: {len(kept)} objects ({len(objects) - len(kept)} more seen in fewer than {min_observations} "
        f"frames) from {lifted} detections ({skipped} too small to lift)"
        + (f"; {candidates - len(objects)} fragments merged" if fragment_gap > 0 else ""))
    return {"objects": kept, "lifted": lifted, "skipped": skipped, "candidates": candidates}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("export", help="a folder of explore_demo.py --export ... --objects")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--detections", metavar="DIR", help="pySLAM's saved detections (main_object_detection.py --save)")
    src.add_argument("--oracle", action="store_true", help="the true object masks as the detector (see above)")
    ap.add_argument("--poses", choices=("true", "slam"), default="true",
                    help="the poses to lift with: the true ones, or pySLAM's final ones (default true)")
    ap.add_argument("--min-score", type=float, default=0.5, help="detections below this score are ignored (default 0.5)")
    ap.add_argument("--min-overlap", type=float, default=0.25,
                    help="a detection joins an object of its class if this fraction of its voxels lies in the object's (default 0.25)")
    ap.add_argument("--radius", type=float, default=0.3,
                    help="else it joins the nearest object of its class whose centre is within this (m, default 0.3)")
    ap.add_argument("--min-observations", type=int, default=2, help="objects seen in fewer frames are dropped (default 2)")
    ap.add_argument("--fragment-gap", type=float, default=0.0,
                    help="merge objects of a class whose points come within this distance of each other (m; "
                         "default 0: off; see merge_fragments)")
    ap.add_argument("--class-map", choices=sorted(CLASS_MAPS), default="coco",
                    help="the detector's class names: coco (YOLO) or yoloe (YOLOE with --prompt \"%s\")" % YOLOE_PROMPT.replace("%", "%%"))
    ap.add_argument("--out", help="where to write the inventory (default EXPORT/inventory_<source>_<poses>.json)")
    ap.add_argument("--code", help="the file with your functions (default: Assessments/Assessment_03/queryable_map.py)")
    args = ap.parse_args()
    assessment.use(args.code)

    run = Run(args.export, args.poses)
    if args.oracle:
        truth = {o["id"]: o for o in json.loads((Path(args.export) / "objects.json").read_text())["objects"]}
        detections, source = oracle_detections(run, truth, CLASS_MAPS[args.class_map]), f"oracle-{args.class_map}"
    else:
        detections, source = read_detections(args.detections, args.min_score), Path(args.detections).name
    inv = build_inventory(run, detections, args.min_overlap, args.radius, args.min_observations, args.fragment_gap)
    inv["settings"] = {"export": str(args.export), "source": source, "poses": args.poses, "min_score": args.min_score,
                       "min_overlap": args.min_overlap, "radius": args.radius,
                       "min_observations": args.min_observations, "fragment_gap": args.fragment_gap, "voxel": VOXEL,
                       "class_map_name": args.class_map,
                       "class_map": CLASS_MAPS[args.class_map]}
    out = Path(args.out) if args.out else Path(args.export) / f"inventory_{source}_{args.poses}.json"
    out.write_text(json.dumps(inv, indent=1))
    counts: dict[str, int] = {}
    for o in inv["objects"]:
        counts[o["class"]] = counts.get(o["class"], 0) + 1
    print(f"Summary: {len(inv['objects'])} objects: " + ", ".join(f"{c} x{n}" for c, n in sorted(counts.items()))
          + f"; written to {out}")


if __name__ == "__main__":
    sys.exit(main())
