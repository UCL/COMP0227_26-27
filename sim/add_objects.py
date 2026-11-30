"""Add Replica's object annotations to a saved run, as explore_demo.py --export --objects would have saved them.

    pixi run python ../sim/add_objects.py $E [--scene ../data/replica/room_0]

For each saved frame, renders the id of the annotated object at every pixel from the frame's true pose, and
writes results/object%06d.png and objects.json (see export.py). The frames themselves are not touched, so a
run saved without --objects (such as Lab 06's provided run) gains its ground truth without being driven again.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "replica" / "wgpu-renderer"))
sys.path.insert(0, str(ROOT / "sim"))

from export import box_corners  # noqa: E402
from replica_wgpu import Camera, Renderer  # noqa: E402
from run_data import RunData  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", help="a folder written by explore_demo.py --export")
    ap.add_argument("--scene", help="the Replica scene (default: the one recorded in the run's run.json, "
                                    "else ../data/replica/room_0)")
    ap.add_argument("--adapter", help="GPU for the renderer")
    args = ap.parse_args()

    run = RunData(args.export)
    scene = args.scene
    if scene is None:
        info = json.loads((run.dir / "run.json").read_text()) if (run.dir / "run.json").exists() else {}
        recorded = info.get("run", {}).get("scene")
        scene = recorded if recorded and Path(recorded).exists() else str(ROOT / "data" / "replica" / "room_0")
    camera = Camera.replica_pyslam()
    if (camera.width, camera.height) != (run.width, run.height):
        raise SystemExit(f"the run's images are {run.width}x{run.height}, the renderer's {camera.width}x{camera.height}")
    t0 = time.time()
    renderer = Renderer(scene, camera, adapter=args.adapter)
    objects = renderer.objects()
    frames, pixels = {}, {}
    poses = run.poses("true")
    for k in sorted(poses):
        ids = renderer.render_objects(poses[k])
        Image.fromarray((ids + 1).astype(np.uint16)).save(run.dir / "results" / f"object{k:06d}.png")
        counts = np.bincount(ids[ids >= 0].ravel())
        for oid in np.flatnonzero(counts):
            frames[int(oid)] = frames.get(int(oid), 0) + 1
            pixels[int(oid)] = pixels.get(int(oid), 0) + int(counts[oid])
    out = []
    for oid in sorted(objects):
        o = objects[oid]
        out.append({"id": int(oid), "class": o.class_name,
                    "center": np.round(o.center, 6).tolist(), "sizes": np.round(o.sizes, 6).tolist(),
                    "rotation": np.round(o.rotation, 9).tolist(),
                    "corners": np.round(box_corners(o.center, o.sizes, o.rotation), 6).tolist(),
                    "volume": round(o.volume, 6),
                    "frames_seen": frames.get(int(oid), 0), "pixels_seen": pixels.get(int(oid), 0)})
    note = ("Boxes in the true world: corner = center + rotation @ (signs * sizes / 2). Ids are those of "
            "results/object*.png minus 1; faces of the mesh with no annotation have id 0, which is not listed. "
            "frames_seen / pixels_seen count the saved frames only.")
    (run.dir / "objects.json").write_text(json.dumps({"note": note, "objects": out}, indent=1))
    seen = sum(1 for o in out if o["frames_seen"] > 0)
    print(f"\033[92mSummary: objects added to {len(poses)} frames in {time.time() - t0:.0f} s: {len(out)} annotated "
          f"objects, {seen} seen in at least one frame; saved in {run.dir}\033[0m")


if __name__ == "__main__":
    main()
