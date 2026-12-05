"""Write a run's floor plan: the room's floor with its walls but without its furniture, and its doors.

    pixi run python ../sim/make_floor_plan.py --scene SCENE EXPORT [--door INDEX]

Staff tool, from the scene's mesh and its annotations (the plan comes with the provided runs). Writes:

    EXPORT/floor_plan.png    one byte per CELL x CELL cell: 255 where there is floor and no wall, 0 elsewhere.
                             Row r, column c is the cell centred on x = x0 + (c + 0.5) * cell,
                             y = y0 + (r + 0.5) * cell (so +y runs down the image: flip it to view it as a map)
    EXPORT/floor_plan.json   {"comment", "cell", "x0", "y0", "floor_z", "doors": [{"x", "y"}], "carry_width"}

Walls are what reaches above 1.8 m (and below the ceiling: the most common height above 1.8 m), so a cupboard
taller than that is part of the plan, as the walls are: it is not moved. "doors" holds one door, the one the robot must use: the room's only annotated
door, or, if it has several, the one --door picks (its index in the order they are listed when it is
missing).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "replica" / "wgpu-renderer"))

from replica_wgpu.scene import read_ply  # noqa: E402

CELL = 0.05          # m
CARRY_WIDTH = 0.6    # m: the width of a mover carrying an object, turned edgeways
COMMENT = ("The empty floor plan: floor_plan.png marks, in cell x cell squares, where there is floor and no wall, "
           "with no furniture (anything above 1.8 m counts as wall). Add the objects' footprints, from their "
           "boxes, to make your floor plan. Row r, column c of the image is the cell centred on "
           "x = x0 + (c + 0.5) * cell, y = y0 + (r + 0.5) * cell (m). floor_z is the floor's height, doors holds "
           "the centre of the door the robot must use, and carry_width is the width of the path it needs (m).")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", help="a run's folder, with its objects.json")
    ap.add_argument("--scene", required=True, help="the Replica scene's folder (with mesh.ply)")
    ap.add_argument("--door", type=int, help="the index of the door the robot must use, if the room has several")
    args = ap.parse_args()

    P = read_ply(str(Path(args.scene) / "mesh.ply"))[0].astype(np.float64)
    floor = float(np.percentile(P[:, 2], 1))
    x0, y0 = float(P[:, 0].min()), float(P[:, 1].min())
    W, H = int((P[:, 0].max() - x0) / CELL) + 1, int((P[:, 1].max() - y0) / CELL) + 1

    def cells(Q):
        return ((Q[:, 1] - y0) / CELL).astype(int), ((Q[:, 0] - x0) / CELL).astype(int)

    has_floor = np.zeros((H, W), np.uint8)
    has_floor[cells(P[P[:, 2] < floor + 0.05])] = 1
    has_floor = cv2.morphologyEx(has_floor, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    z = P[:, 2] - floor
    hist, edges = np.histogram(z[z > 1.8], bins=np.arange(1.8, z.max() + 0.05, 0.05))
    ceiling = float(edges[np.argmax(hist)])  # fittings reach higher
    wall = np.zeros((H, W), np.uint8)
    wall[cells(P[(z > 1.8) & (z < ceiling - 0.15)])] = 1
    plan = ((has_floor > 0) & (wall == 0)).astype(np.uint8) * 255

    objects = json.loads((Path(args.export) / "objects.json").read_text())["objects"]
    doors = [{"x": round(o["center"][0], 3), "y": round(o["center"][1], 3)} for o in objects if o["class"] == "door"]
    if not doors:
        raise SystemExit("no door among the annotated objects")
    listing = "\n".join(f"  {i}: x {d['x']}, y {d['y']}" for i, d in enumerate(doors))
    if args.door is None and len(doors) > 1:
        raise SystemExit(f"{len(doors)} doors: choose the one the robot must use with --door INDEX\n{listing}")
    if args.door is not None and not 0 <= args.door < len(doors):
        raise SystemExit(f"--door {args.door}: there is no such door; the room's doors are\n{listing}")
    door = doors[args.door if args.door is not None else 0]
    cv2.imwrite(str(Path(args.export) / "floor_plan.png"), plan)
    meta = {"comment": COMMENT, "cell": CELL, "x0": round(x0, 4), "y0": round(y0, 4), "floor_z": round(floor, 3), "doors": [door],
            "carry_width": CARRY_WIDTH}
    (Path(args.export) / "floor_plan.json").write_text(json.dumps(meta, indent=1))
    print(f"floor plan {W} x {H} cells of {CELL} m, {np.count_nonzero(plan) * CELL * CELL:.1f} m2 of floor, "
          f"door at x {door['x']}, y {door['y']}; written to {Path(args.export) / 'floor_plan.png'} and floor_plan.json")


if __name__ == "__main__":
    main()
