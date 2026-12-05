"""Plan a route round a room for the scripted controller: viewpoints spread over the free floor, visited in a
short tour, with a look at the furniture from each.

    pixi run python ../sim/make_route.py --scene SCENE --start START --radius 0.2 --out route.txt
    pixi run python ../sim/preview_route.py route.txt --scene SCENE --start START --radius 0.2   # check it

Staff tool, from the scene's mesh (like the floor map, it is the simulator's knowledge, not the robot's):

  1. the floor the robot can reach (floor_map.py, at --radius), less a further --margin so that the route
     keeps clear of furniture the level camera cannot see;
  2. viewpoints: from the start, repeatedly the reachable point furthest from those chosen, until every
     reachable point is within --spacing of one;
  3. the order: nearest first, by the length of the path on the reachable floor; paths are shortened to
     straight lines where the floor allows;
  4. at each viewpoint the robot turns to the heading that shows the most furniture (cells with something
     between 0.1 and 1.0 m above the floor, not walls) within 3.5 m in its 60-degree view, and looks.

Writes a script of moves (scripted.py): turns at --turn rad/s on the spot, drives at --speed m/s.
"""
from __future__ import annotations

import argparse
import heapq
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "replica" / "wgpu-renderer"))
sys.path.insert(0, str(ROOT / "sim"))

from floor_map import CELL, FloorMap  # noqa: E402
from robot import Robot  # noqa: E402


def geodesic(mask: np.ndarray, src: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Path lengths (m) from src over the mask's cells (8-connected), and each cell's predecessor."""
    H, W = mask.shape
    dist = np.full((H, W), np.inf)
    prev = np.full((H, W, 2), -1, np.int32)
    dist[src] = 0.0
    q = [(0.0, src)]
    steps = [(a, b, math.hypot(a, b) * CELL) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    while q:
        d, (r, c) = heapq.heappop(q)
        if d > dist[r, c]:
            continue
        for a, b, w in steps:
            rr, cc = r + a, c + b
            if 0 <= rr < H and 0 <= cc < W and mask[rr, cc] and d + w < dist[rr, cc]:
                dist[rr, cc] = d + w
                prev[rr, cc] = (r, c)
                heapq.heappush(q, (d + w, (rr, cc)))
    return dist, prev


def line_clear(mask: np.ndarray, a, b) -> bool:
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + 1
    for t in np.linspace(0, 1, n + 1):
        r, c = int(round(a[0] + t * (b[0] - a[0]))), int(round(a[1] + t * (b[1] - a[1])))
        if not mask[r, c]:
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--start", required=True, help="file of camera-to-world poses; the robot starts at the first")
    ap.add_argument("--radius", type=float, default=0.2, help="the robot's size (explore_demo.py --radius)")
    ap.add_argument("--margin", type=float, default=0.1, help="m kept clear of the reachable floor's edge")
    ap.add_argument("--wall", type=float, default=0.8,
                    help="m kept from walls, where the camera would see a blank wall (relaxed if that cuts off the start)")
    ap.add_argument("--facing", type=float, default=1.5,
                    help="drive backwards where driving forwards would end facing a wall nearer than this (m)")
    ap.add_argument("--spacing", type=float, default=1.0, help="m: every reachable point this close to a viewpoint")
    ap.add_argument("--height", type=float, default=1.2)
    ap.add_argument("--speed", type=float, default=0.3)
    ap.add_argument("--turn", type=float, default=0.3)
    ap.add_argument("--look", type=float, default=1.5, help="s standing still at each viewpoint")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from replica_wgpu.scene import read_ply

    P = read_ply(str(Path(args.scene) / "mesh.ply"))[0].astype(np.float64)
    floor = float(np.percentile(P[:, 2], 1))
    fm = FloorMap.from_mesh(args.scene, floor + args.height, args.radius)
    robot = Robot.from_camera_pose(np.loadtxt(args.start).reshape(-1, 4, 4)[0])
    x, y = fm.nearest_free(robot.x, robot.y)
    yaw = robot.yaw

    # furniture seen from above, not walls: something 0.1-1.0 m above the floor, nothing above 1.8 m
    def grid(Q):
        g = np.zeros(fm.main.shape, bool)
        r = ((Q[:, 1] - fm.y0) / CELL).astype(int)
        c = ((Q[:, 0] - fm.x0) / CELL).astype(int)
        ok = (r >= 0) & (r < g.shape[0]) & (c >= 0) & (c < g.shape[1])
        g[r[ok], c[ok]] = True
        return g
    z = P[:, 2] - floor
    hist, edges = np.histogram(z[z > 1.8], bins=np.arange(1.8, z.max() + 0.05, 0.05))
    ceiling = float(edges[np.argmax(hist)])  # the most common height above 1.8 m (fittings reach higher)
    tall = grid(P[(z > 1.8) & (z < ceiling - 0.15)])  # walls and tall cupboards, not the ceiling
    furniture = grid(P[(z > 0.1) & (z < 1.0)]) & ~tall
    walls = tall  # what fills a level camera's view when close
    wall_dist = cv2.distanceTransform((~walls).astype(np.uint8), cv2.DIST_L2, 5) * CELL
    inner = cv2.distanceTransform(fm.main.astype(np.uint8), cv2.DIST_L2, 5) * CELL >= args.margin
    s0 = fm.cell(x, y)
    for keep in (args.wall, 0.6, 0.4, 0.0):  # as far from walls as still leaves room to move
        trial = inner & (wall_dist >= keep)
        if trial.sum() * CELL * CELL > 0.5 * inner.sum() * CELL * CELL:
            inner = trial
            break
    print(f"route kept {keep} m from walls")
    s = fm.cell(x, y)
    if not inner[s]:  # start on the margin: step to the nearest inner cell
        rr, cc = np.nonzero(inner)
        k = int(np.argmin((rr - s[0]) ** 2 + (cc - s[1]) ** 2))
        s = (int(rr[k]), int(cc[k]))
    d0, _ = geodesic(inner, s)
    reach = np.isfinite(d0)

    fr, fc = np.nonzero(furniture)
    fx, fy = fm.x0 + (fc + 0.5) * CELL, fm.y0 + (fr + 0.5) * CELL

    def best_heading(px, py) -> float:
        dx, dy = fx - px, fy - py
        r = np.hypot(dx, dy)
        a = np.arctan2(dy, dx)
        near = (r > 0.5) & (r < 3.5)
        scores = [np.sum(near & (np.abs((a - h + np.pi) % (2 * np.pi) - np.pi) < np.radians(30)))
                  for h in np.radians(np.arange(0, 360, 15))]
        return float(np.radians(15 * int(np.argmax(scores))))

    # viewpoints: furthest-point sampling over the reachable floor
    rr, cc = np.nonzero(reach)
    pts = np.stack([rr, cc], 1)
    chosen = [s]
    dmin = np.hypot(*(pts - np.array(s)).T) * CELL
    while dmin.max() > args.spacing:
        k = int(np.argmax(dmin))
        chosen.append((int(pts[k, 0]), int(pts[k, 1])))
        dmin = np.minimum(dmin, np.hypot(*(pts - pts[k]).T) * CELL)

    # tour: nearest by path length, from the start
    order, todo, here = [s], set(range(1, len(chosen))), s
    paths = []
    while todo:
        dist, prev = geodesic(inner, here)
        k = min(todo, key=lambda i: dist[chosen[i]])
        todo.remove(k)
        path, p = [], chosen[k]
        while p != here and p[0] >= 0:
            path.append(p)
            p = tuple(prev[p])
        path = [here] + path[::-1]
        simple, i = [path[0]], 0  # string pulling
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not line_clear(inner, path[i], path[j]):
                j -= 1
            simple.append(path[j])
            i = j
        paths.append(simple[1:])
        order.append(chosen[k])
        here = chosen[k]

    def xy(cell):
        return fm.x0 + (cell[1] + 0.5) * CELL, fm.y0 + (cell[0] + 0.5) * CELL

    lines, total, travelled = [], 0.0, 0.0

    DT = 1 / 25  # the simulator's step: moves last whole steps, so track what the robot will really do

    def open_ahead(px, py, hd) -> float:
        """How far (m, up to 3) a level camera at (px, py) sees along heading hd before a wall."""
        for L in np.arange(0.0, 3.0, CELL):
            r, c = fm.cell(px + L * math.cos(hd), py + L * math.sin(hd))
            if not (0 <= r < walls.shape[0] and 0 <= c < walls.shape[1]) or walls[r, c]:
                return float(L)
        return 3.0

    def turn_to(h, why):
        nonlocal yaw, total
        d = (h - yaw + math.pi) % (2 * math.pi) - math.pi
        # go the way round that sweeps past fewer headings facing a wall within 1.2 m (blank views lose tracking)
        other = d - math.copysign(2 * math.pi, d) if abs(d) > 1e-6 else d
        def blank(delta):
            return sum(open_ahead(x, y, yaw + f * delta) < 1.2 for f in np.linspace(0, 1, 13))
        if abs(other) < 1.6 * math.pi and blank(other) < blank(d):
            d = other
        n = int(round(abs(d) / args.turn / DT))
        if n:
            lines.append(f"{n * DT:7.2f}  0.0  {math.copysign(args.turn, d):5.2f}   # {why}")
            total += n * DT
            yaw += math.copysign(n * DT * args.turn, d)

    def drive(px, py, why):
        """Drive to (px, py); backwards if driving forwards would end facing a wall within 1.5 m (the wall
        fills the view and pySLAM loses track), so that the camera looks back into the room."""
        nonlocal x, y, total, travelled
        h = math.atan2(py - y, px - x)
        back = open_ahead(px, py, h) < args.facing and open_ahead(px, py, h + math.pi) > open_ahead(px, py, h)
        turn_to(h + math.pi if back else h, f"turn {'away from' if back else 'towards'} ({px:.2f}, {py:.2f})")
        d = math.hypot(px - x, py - y)
        n = int(round(d / args.speed / DT))
        if n:
            v = -args.speed if back else args.speed
            lines.append(f"{n * DT:7.2f}  {v:4.1f}   0.0    # drive {d:.2f} m {'backwards ' if back else ''}{why}")
            total += n * DT
            travelled += n * DT * args.speed
            x += n * DT * v * math.cos(yaw)
            y += n * DT * v * math.sin(yaw)

    def look(why):
        nonlocal total
        lines.append(f"{args.look:7.2f}  0.0   0.0    # look: {why}")
        total += args.look

    sx, sy = xy(s)
    if math.hypot(sx - x, sy - y) > 0.02:
        drive(sx, sy, "off the edge")
    h = best_heading(x, y)
    turn_to(h, f"turn to face {math.degrees(h):.0f} deg (the most furniture)")
    look(f"viewpoint 1 at ({x:.2f}, {y:.2f})")
    for n, path in enumerate(paths, 2):
        for cell in path:
            px, py = xy(cell)
            if math.hypot(px - x, py - y) >= 0.02:
                drive(px, py, f"to ({px:.2f}, {py:.2f})")
        h = best_heading(x, y)
        turn_to(h, f"turn to face {math.degrees(h):.0f} deg (the most furniture)")
        look(f"viewpoint {n} at ({x:.2f}, {y:.2f})")

    head = [f"# A route round {Path(args.scene).name} for a robot of radius {args.radius} m (make_route.py: spacing "
            f"{args.spacing} m, margin {args.margin} m), from {Path(args.start).name}.",
            f"# {len(order)} viewpoints; {travelled:.1f} m; {total:.1f} s in all ({round(total * 25)} steps of 1/25 s); "
            f"then the robot stands still",
            "# seconds  speed  turn"]
    Path(args.out).write_text("\n".join(head + lines) + "\n")
    print(f"\033[92mSummary: {Path(args.scene).name}: {reach.sum() * CELL * CELL:.1f} m2 reachable at radius "
          f"{args.radius} m (margin {args.margin}); {len(order)} viewpoints, {travelled:.1f} m, {total:.1f} s "
          f"({round(total * 25)} steps); written to {args.out}\033[0m")


if __name__ == "__main__":
    main()
