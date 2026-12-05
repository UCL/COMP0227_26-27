"""Stage 4 of Assessment 3: score an inventory (inventory.py) against the room's annotations.

    python sim/score_inventory.py EXPORT/inventory_DET_true.json [--truth EXPORT/objects.json]

For each class of the inventory's class map (settings.class_map: Replica's class -> the detector's), the inventory's objects are matched one to one (Hungarian
assignment) with the true objects of that class, by the distance between box centres: a pair counts
if the distance is within the gate, max(--gate, half the true box's diagonal seen from above), so that
large objects (a 2.4 m sofa) are not held to a small object's tolerance. Unmatched inventory objects
are false positives; unmatched true objects are misses.

Two recalls are given: over the true objects that the saved frames showed (at least --min-pixels
pixels over at least --min-frames frames: what the robot saw), and over all of them (what it should
have seen). For the matches, the centre error, the size error (the sorted sizes compared, so that the
box's axis order does not matter) and the 3D IoU of the two boxes (both upright: overlap of their
footprints seen from above, times the overlap of their heights).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from inventory import CLASS_MAP


def footprint(o: dict) -> np.ndarray:
    """The 4 corners (4 x 2, counter-clockwise) of a box seen from above. Replica's boxes and the
    inventory's are upright (one axis along z), so the footprint is the rectangle of the two others."""
    R, s, c = np.asarray(o["rotation"]), np.asarray(o["sizes"]), np.asarray(o["center"])
    vertical = int(np.argmax(np.abs(R[2, :])))  # the box axis closest to z
    a, b = [i for i in range(3) if i != vertical]
    ea, eb = R[:2, a] * s[a] / 2, R[:2, b] * s[b] / 2
    pts = np.array([c[:2] + ea + eb, c[:2] - ea + eb, c[:2] - ea - eb, c[:2] + ea - eb])
    if np.cross(pts[1] - pts[0], pts[2] - pts[1]) < 0:
        pts = pts[::-1]
    return pts


def z_range(o: dict) -> tuple[float, float]:
    z = np.asarray(o["corners"])[:, 2]
    return float(z.min()), float(z.max())


def clip(subject: np.ndarray, clipper: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman: the part of convex polygon subject inside convex polygon clipper (both CCW)."""
    out = subject
    for i in range(len(clipper)):
        a, b = clipper[i], clipper[(i + 1) % len(clipper)]
        inp, out = out, []
        if len(inp) == 0:
            break
        side = lambda p: np.cross(b - a, p - a)  # noqa: E731
        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]
            sp, sq = side(p), side(q)
            if sp >= 0:
                out.append(p)
            if sp * sq < 0:
                out.append(p + (q - p) * sp / (sp - sq))
        out = np.array(out)
    return np.asarray(out)


def area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def inside_box(point, o: dict) -> bool:
    """Is the point inside the upright box o (center, sizes, rotation)?"""
    local = (np.asarray(point, dtype=float) - np.asarray(o["center"], dtype=float)) @ np.asarray(o["rotation"], dtype=float)
    return bool(np.all(np.abs(local) <= np.asarray(o["sizes"], dtype=float) / 2))


def iou_3d(a: dict, b: dict) -> float:
    fa, fb = footprint(a), footprint(b)
    inter_xy = area(clip(fa, fb))
    (za0, za1), (zb0, zb1) = z_range(a), z_range(b)
    inter = inter_xy * max(0.0, min(za1, zb1) - max(za0, zb0))
    va, vb = area(fa) * (za1 - za0), area(fb) * (zb1 - zb0)
    return inter / (va + vb - inter) if va + vb - inter > 0 else 0.0


def score(inventory: dict, truth: list[dict], gate: float = 0.5, min_pixels: int = 2000, min_frames: int = 2) -> dict:
    class_map = inventory.get("settings", {}).get("class_map", CLASS_MAP)
    classes = sorted(set(class_map.values()))
    rows, matches = [], []
    for cls in classes:
        true = [o for o in truth if class_map.get(o["class"]) == cls]
        seen = [o for o in true if o["pixels_seen"] >= min_pixels and o["frames_seen"] >= min_frames]
        pred = [o for o in inventory["objects"] if o["class"] == cls]
        pairs = []
        if true and pred:
            D = np.array([[np.linalg.norm(np.subtract(p["center"], t["center"])) for t in true] for p in pred])
            G = np.array([max(gate, 0.5 * float(np.hypot(*sorted(t["sizes"])[-2:]))) for t in true])
            cost = np.where(D <= G[None, :], D, 1e6)
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 1e6:
                    pairs.append((pred[i], true[j], float(D[i, j])))
        matched_true = {t["id"] for _, t, _ in pairs}
        matched_pred = {p["id"] for p, _, _ in pairs}
        tp_seen = sum(1 for t in seen if t["id"] in matched_true)
        # the association's two errors: one true object split into several inventory objects (an unmatched one
        # within the gate of a true object that another took), and several true objects merged into one (a seen,
        # unmatched true object whose centre is inside the box of an inventory object of its class that matched
        # another)
        tc = {t["id"]: (np.asarray(t["center"]), max(gate, 0.5 * float(np.hypot(*sorted(t["sizes"])[-2:])))) for t in true}
        duplicates = sum(1 for p in pred if p["id"] not in matched_pred and any(
            tid in matched_true and np.linalg.norm(np.subtract(p["center"], c)) <= g for tid, (c, g) in tc.items()))
        merged = sum(1 for t in seen if t["id"] not in matched_true and any(
            p["id"] in matched_pred and inside_box(t["center"], p) for p in pred))
        rows.append({"class": cls, "true": len(true), "seen": len(seen), "found": len(pred), "matched": len(pairs),
                     "false": len(pred) - len(pairs), "missed_seen": len(seen) - tp_seen,
                     "duplicates": duplicates, "merged": merged,
                     "precision": len(pairs) / len(pred) if pred else None,
                     "recall_seen": tp_seen / len(seen) if seen else None,
                     "recall_all": len(pairs) / len(true) if true else None})
        for p, t, d in pairs:
            matches.append({"class": cls, "inventory_id": p["id"], "true_id": t["id"], "true_class": t["class"],
                            "centre_error": round(d, 3),
                            "size_error": np.round(np.sort(p["sizes"]) - np.sort(t["sizes"]), 3).tolist(),
                            "iou": round(iou_3d(p, t), 3),
                            "volume_ratio": round(float(np.prod(p["sizes"]) / max(np.prod(t["sizes"]), 1e-9)), 3)})
    tot = {k: sum(r[k] for r in rows)
           for k in ("true", "seen", "found", "matched", "false", "missed_seen", "duplicates", "merged")}
    tp_seen = tot["seen"] - tot["missed_seen"]
    tot.update(precision=tot["matched"] / tot["found"] if tot["found"] else None,
               recall_seen=tp_seen / tot["seen"] if tot["seen"] else None,
               recall_all=tot["matched"] / tot["true"] if tot["true"] else None)
    if matches:
        tot["centre_error_median"] = float(np.median([m["centre_error"] for m in matches]))
        tot["iou_median"] = float(np.median([m["iou"] for m in matches]))
        tot["volume_ratio_median"] = float(np.median([m["volume_ratio"] for m in matches]))
    # the volume to move: everything in the inventory, against the true objects of its classes that the run saw
    tot["volume"] = float(sum(np.prod(o["sizes"]) for o in inventory["objects"] if o["class"] in classes))
    tot["volume_true_seen"] = float(sum(np.prod(o["sizes"]) for o in truth if class_map.get(o["class"]) in classes
                                        and o["pixels_seen"] >= min_pixels and o["frames_seen"] >= min_frames))
    return {"classes": rows, "total": tot, "matches": matches,
            "settings": {"gate": gate, "min_pixels": min_pixels, "min_frames": min_frames}}


def fmt(x):
    return "-" if x is None else f"{x:.2f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("inventory", help="an inventory.json of inventory.py")
    ap.add_argument("--truth", help="objects.json of the export (default: the export the inventory was made from)")
    ap.add_argument("--gate", type=float, default=0.5, help="m: the smallest distance between centres that counts (default 0.5)")
    ap.add_argument("--min-pixels", type=int, default=2000, help="a true object counts as seen with this many pixels ... (default 2000)")
    ap.add_argument("--min-frames", type=int, default=2, help="... over this many saved frames (default 2)")
    args = ap.parse_args()

    inv = json.loads(Path(args.inventory).read_text())
    truth_path = Path(args.truth) if args.truth else Path(inv["settings"]["export"]) / "objects.json"
    truth = json.loads(truth_path.read_text())["objects"]
    s = score(inv, truth, args.gate, args.min_pixels, args.min_frames)
    print(f"{'class':14s} {'true':>4s} {'seen':>4s} {'found':>5s} {'match':>5s} {'false':>5s} {'dupl':>4s} {'merged':>6s} "
          f"{'prec':>5s} {'rec(seen)':>9s} {'rec(all)':>8s}")
    for r in s["classes"] + [dict(s["total"], **{"class": "all"})]:
        print(f"{r['class']:14s} {r['true']:4d} {r['seen']:4d} {r['found']:5d} {r['matched']:5d} {r['false']:5d} "
              f"{r['duplicates']:4d} {r['merged']:6d} "
              f"{fmt(r['precision']):>5s} {fmt(r['recall_seen']):>9s} {fmt(r['recall_all']):>8s}")
    for m in s["matches"]:
        print(f"  {m['class']:13s} inventory {m['inventory_id']:3d} = true {m['true_id']:3d} ({m['true_class']}): "
              f"centre {m['centre_error']:.2f} m, sizes {m['size_error']} m, IoU {m['iou']:.2f}, volume x{m['volume_ratio']:.2f}")
    t = s["total"]
    print(f"Summary: {inv['settings']['source']}, {inv['settings']['poses']} poses: {t['matched']} of {t['found']} objects "
          f"right (precision {fmt(t['precision'])}); {t['seen'] - t['missed_seen']} of {t['seen']} seen objects found "
          f"(recall {fmt(t['recall_seen'])}), {t['matched']} of {t['true']} in the room; {t['duplicates']} duplicates, "
          f"{t['merged']} merged; median centre error "
          f"{t.get('centre_error_median', float('nan')):.2f} m, median IoU {t.get('iou_median', float('nan')):.2f}; "
          f"volume to move {t['volume']:.2f} m3 (true {t['volume_true_seen']:.2f} m3), matched objects' median "
          f"volume / true {t.get('volume_ratio_median', float('nan')):.2f}")
    out = Path(args.inventory).with_name(Path(args.inventory).stem + "_score.json")
    out.write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
