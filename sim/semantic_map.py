"""An open-vocabulary map of a saved run: every 10 cm cell of the room labelled with one of the words you give.

    pixi run -e semantics python ../sim/semantic_map.py $E --fusion ../Labs/Lab_07_-_Open-Vocabulary_Maps/fusion.py \\
        --rule log-product [--poses true|slam] [--labels "sofa, cushion, ..."] [--headless]

  1. CLIP gives each patch (about 50 x 50 pixels) of every 5th saved frame a probability for each label: the
     softmax of its similarity to "a photo of <label>." (features shared with clip_query.py, kept in $E/clip/);
  2. each patch is placed in the room at its centre pixel's depth, with the frame's pose (--poses true: the
     simulator's; slam: pySLAM's, for the frames it tracked), and so falls in a cell;
  3. fuse() of the --fusion file combines the observations of each cell with --rule, and the cell takes the
     label with the highest score.

Scored with the run's object annotations (objects.json and results/object*.png: add_objects.py): each patch
truly shows one of Replica's classes, so each observation can be checked, alone (one view) and through its cell
(the fused map). The summary gives both, and the plan of the map is saved in $E/clip/maps/.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))

from clip_query import features, load_clip, text_features  # noqa: E402
from run_data import RunData  # noqa: E402

LABELS = ("sofa, cushion, table, chair, stool, lamp, book, vase, plant, basket, blanket, plate, cabinet, rug, "
          "picture, wall, floor, ceiling, window, blinds, door")
# Replica's class -> the label it counts as (when the label is in the list); others are their own names
REPLICA = {"indoor-plant": "plant", "wall-cabinet": "cabinet"}
CELL = 0.10  # m


def load_fusion(path: str):
    spec = importlib.util.spec_from_file_location("fusion", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"--fusion {path}: not a Python file")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", help="a saved run, with object annotations (add_objects.py)")
    ap.add_argument("--fusion", required=True, help="the file with fuse() (your Lab 07 fusion.py)")
    ap.add_argument("--rule", default="majority", help="the rule fuse() applies (majority, product, log-product, "
                                                       "dirichlet), or 'none': each cell as its last view says")
    ap.add_argument("--poses", choices=("true", "slam"), default="true")
    ap.add_argument("--labels", default=LABELS, help="the words a cell can be labelled with, separated by commas")
    ap.add_argument("--scale", type=float, default=100.0, help="the softmax's sharpness (CLIP's own: 100)")
    ap.add_argument("--every", type=int, default=5, help="use every N-th saved frame (default 5)")
    ap.add_argument("--model", default="ViT-B/32", choices=("ViT-B/32", "ViT-B/16"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--headless", action="store_true", help="no window")
    args = ap.parse_args()

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    run = RunData(args.export)
    if not (run.dir / "objects.json").exists():
        raise SystemExit(f"{run.dir} has no objects.json: run add_objects.py on it first")
    fusion = load_fusion(args.fusion)
    labels = [w.strip() for w in args.labels.split(",") if w.strip()]
    L = len(labels)
    feats, model = features(run, args.model, args.every, device)
    if model is None:
        model = load_clip(args.model, torch.device(device))
    T = text_features(model, labels, torch.device(device))  # L x D
    classes = {o["id"]: o["class"] for o in json.loads((run.dir / "objects.json").read_text())["objects"]}
    label_of_class = {c: labels.index(REPLICA.get(c, c)) for c in set(classes.values()) if REPLICA.get(c, c) in labels}
    poses = run.poses(args.poses)

    rows, cols = next(iter(feats.values())).shape[:2]
    us = ((np.arange(cols) + 0.5) * run.width / cols).astype(int)
    vs = ((np.arange(rows) + 0.5) * run.height / rows).astype(int)
    U, V = np.meshgrid(us, vs)
    rays = (np.linalg.inv(run.K) @ np.stack([U.ravel(), V.ravel(), np.ones(U.size)])).T
    P_all, prob_all, truth_all, frame_all = [], [], [], []
    for k in sorted(feats):
        if k not in poses:
            continue
        f = feats[k].astype(np.float32).reshape(-1, feats[k].shape[-1])
        s = f @ T.T * args.scale
        p = np.exp(s - s.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        z = run.depth(k)[V.ravel(), U.ravel()]
        ids = np.asarray(Image.open(run.dir / "results" / f"object{k:06d}.png")).astype(np.int64) - 1
        # what each patch truly shows: the object of most of its pixels
        h, w = run.height // rows, run.width // cols
        truth = np.full(rows * cols, -1)
        for r in range(rows):
            for c in range(cols):
                block = ids[r * h:(r + 1) * h, c * w:(c + 1) * w].ravel()
                block = block[block >= 0]
                if block.size:
                    oid = int(np.bincount(block).argmax())
                    truth[r * cols + c] = label_of_class.get(classes.get(oid, ""), -1)
        ok = (z > 0.1) & (z < 5.0)
        Tk = poses[k]
        P_all.append(((Tk[:3, :3] @ (rays * z[:, None]).T).T + Tk[:3, 3])[ok])
        prob_all.append(p[ok])
        truth_all.append(truth[ok])
        frame_all.append(np.full(ok.sum(), k))
    P, probs, truth, frame = map(np.concatenate, (P_all, prob_all, truth_all, frame_all))
    keys, cell = np.unique(np.floor(P / CELL).astype(np.int64), axis=0, return_inverse=True)
    cell = cell.ravel()
    n_cells = len(keys)

    t0 = time.time()
    if args.rule == "none":
        last = np.full(n_cells, -1)
        np.maximum.at(last, cell, np.arange(len(cell)))  # the last observation of each cell (frames in order)
        scores = np.zeros((n_cells, L))
        scores[np.arange(n_cells), probs[last].argmax(axis=1)] = 1.0
    else:
        scores = fusion.fuse(probs, cell, n_cells, args.rule)
        if scores is None:
            raise SystemExit(f"fuse() in {args.fusion} returned None for --rule {args.rule}: write it first (Lab 07, Activity 4)")
        scores = np.asarray(scores, np.float64)
    fuse_s = time.time() - t0
    label = scores.argmax(axis=1)
    dead = int(np.sum(np.all(scores == 0, axis=1)))  # cells whose scores all came out 0 (e.g. underflow)
    views = np.bincount(cell, minlength=n_cells)

    scored = truth >= 0
    single = float(np.mean(probs[scored].argmax(axis=1) == truth[scored]))
    fused = float(np.mean(label[cell[scored]] == truth[scored]))
    per_class = [float(np.mean(label[cell[scored & (truth == c)]] == c)) for c in range(L) if np.any(scored & (truth == c))]
    conf = getattr(fusion, "confidence", lambda s, r: None)(scores, args.rule)
    extra = f"; mean confidence {float(np.mean(conf)):.2f}" if conf is not None else ""

    # the plan: each column of cells drawn from the bottom up, without the ceiling
    out = run.dir / "clip" / "maps"
    out.mkdir(parents=True, exist_ok=True)
    centres = (keys + 0.5) * CELL
    lo, hi = centres[:, :2].min(0) - 0.2, centres[:, :2].max(0) + 0.2
    scale = 760 / max(hi - lo)
    W, H = int((hi[0] - lo[0]) * scale) + 1, int((hi[1] - lo[1]) * scale) + 1
    plan = np.full((H + 30 + 22 * ((L + 3) // 4), W, 3), 255, np.uint8)
    palette = ["e6194b", "3cb44b", "4363d8", "f58231", "911eb4", "42d4f4", "f032e6", "bfef45", "fabed4", "469990",
               "dcbeff", "9a6324", "800000", "aaffc3", "808000", "ffd8b1", "000075", "a9a9a9", "ffe119", "000000",
               "5f9ea0", "d2691e", "6b8e23", "b0c4de"]  # distinct colours (Sasha Trubetskoy's list), then more
    colours = [tuple(int(palette[i % len(palette)][j:j + 2], 16) for j in (4, 2, 0)) for i in range(L)]  # BGR
    skip = {labels.index(w) for w in ("ceiling", "floor") if w in labels}  # drawn from above: hide what covers all
    for i in np.argsort(centres[:, 2]):
        if label[i] in skip:
            continue
        x, y = centres[i, :2]
        u, v = int((x - lo[0]) * scale), int((hi[1] - y) * scale)
        cv2.rectangle(plan, (u - 2, v - 2), (u + 2, v + 2), colours[label[i]], -1)
    for i, w in enumerate(labels):
        u, v = 10 + (i % 4) * (W // 4), H + 25 + 22 * (i // 4)
        cv2.rectangle(plan, (u, v - 10), (u + 12, v + 2), colours[i], -1)
        cv2.putText(plan, w, (u + 18, v), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    name = f"{args.rule}_{args.poses}"
    cv2.imwrite(str(out / f"map_{name}.png"), plan)

    line = (f"Summary: map, {args.rule}, {args.poses} poses, {L} labels: {n_cells:,} cells from {len(probs):,} "
            f"observations of {len(feats)} frames (up to {views.max()} per cell); correct: one view {single:.1%}, fused map {fused:.1%} "
            f"(mean over classes {np.mean(per_class):.1%}); {dead} cells with no score{extra}; fused in {fuse_s:.1f} s; "
            f"plan in {out / f'map_{name}.png'}")
    if not args.headless:
        cv2.imshow("Open-vocabulary map, from above (q closes)", plan)
        while cv2.waitKey(50) & 0xFF not in (ord("q"), 27):
            pass
        cv2.destroyAllWindows()
    print(f"\033[92m{line}\033[0m")


if __name__ == "__main__":
    main()
