"""Ask where something is in a saved run, in words: CLIP's per-patch features, placed in the room with depth and poses.

    pixi run -e semantics python ../sim/clip_query.py $E "something to sit on" ["a plant" ...] \\
        [--poses true|slam] [--expect sofa,chair,stool] [--headless]

The first run computes CLIP's feature of every patch (about 50 x 50 pixels) of every 5th saved frame and keeps
them in $E/clip/ (about 15 s on a GPU, a minute or two on a laptop's CPU); later queries reuse them, so a
query takes a second. For each query:

  1. relevance: how much more like the query each patch is than like a few words which describe anything
     ("object", "things", "stuff", "texture"): 0.5 is no preference, 1 all for the query;
  2. the frames whose patches are most relevant, saved with the relevance drawn over them;
  3. each patch placed in the room at its centre pixel's depth, with the frame's pose (--poses true: the
     simulator's; slam: pySLAM's, for the frames it tracked), and averaged in 10 cm cells seen from 2 frames
     or more; the most relevant cell is the answer, drawn on a plan of the room.

With --expect (Replica's class names), the summary says how far the answer is from the nearest annotated
object of those classes (objects.json: run add_objects.py first), i.e. whether CLIP found it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pyslam"))
sys.path.insert(0, str(ROOT / "sim"))

from run_data import RunData  # noqa: E402

NEGATIVES = ("object", "things", "stuff", "texture")
SHORT_SIDE = 448  # pixels: a ViT-B/32 patch is then about 50 pixels of a 1200 x 680 frame
CELL = 0.10  # m


def load_clip(model_name: str, device):
    import pyslam.config  # noqa: F401  (pySLAM's paths)
    from pyslam.semantics.semantic_segmentation_clip import load_openai_clip
    model, _ = load_openai_clip(model_name, device)
    return model


def text_features(model, words: list[str], device) -> np.ndarray:
    import torch
    from open_clip import tokenize
    with torch.no_grad():
        t = model.encode_text(tokenize([f"a photo of {w}." for w in words]).to(device)).float()
    t /= t.norm(dim=-1, keepdim=True)
    return t.cpu().numpy()


def patch_features(model, rgb: np.ndarray, device) -> np.ndarray:
    """CLIP's feature of each patch of an image: (rows, cols, D), unit length."""
    import torch
    p = model.visual.patch_size
    h, w = rgb.shape[:2]
    s = SHORT_SIDE / min(h, w)
    H, W = int(round(h * s / p)) * p, int(round(w * s / p)) * p
    img = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    mean, std = np.array([0.48145466, 0.4578275, 0.40821073]), np.array([0.26862954, 0.26130258, 0.27577711])
    x = torch.from_numpy(((img - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)).to(device)
    with torch.no_grad():
        f = model.get_patch_encodings(x).float()[0]
    f /= f.norm(dim=-1, keepdim=True)
    return f.reshape(H // p, W // p, -1).cpu().numpy()


def features(run: RunData, model_name: str, every: int, device_name: str):
    """The cached patch features of every `every`-th saved frame: {frame: (rows, cols, D) float16}."""
    cache = run.dir / "clip" / f"{model_name.replace('/', '-')}_every{every}.npz"
    if cache.exists():
        z = np.load(cache)
        return {int(k[1:]): z[k] for k in z.files}, None
    import torch
    device = torch.device(device_name)
    model = load_clip(model_name, device)
    t0 = time.time()
    feats = {}
    for k in range(0, len(run.frames), every):
        feats[k] = patch_features(model, run.rgb(k), device).astype(np.float16)
    cache.parent.mkdir(exist_ok=True)
    np.savez(cache, **{f"f{k}": v for k, v in feats.items()})
    print(f"CLIP {model_name}: patch features of {len(feats)} frames in {time.time() - t0:.0f} s on {device}, "
          f"kept in {cache}", flush=True)
    return feats, model


def relevance(feats: np.ndarray, q: np.ndarray, neg: np.ndarray, scale: float) -> np.ndarray:
    """For each patch: the smallest, over the negatives, of softmax(scale cos) of the query against that negative."""
    sq = feats @ q * scale
    sn = feats @ neg.T * scale
    return np.min(1.0 / (1.0 + np.exp(sn - sq[..., None])), axis=-1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", help="a saved run (explore_demo.py --export)")
    ap.add_argument("queries", nargs="+", help="what to look for, in words, e.g. \"something to sit on\"")
    ap.add_argument("--poses", choices=("true", "slam"), default="true")
    ap.add_argument("--expect", help="Replica's classes the answer should be, separated by commas (needs objects.json)")
    ap.add_argument("--every", type=int, default=5, help="use every N-th saved frame (default 5)")
    ap.add_argument("--model", default="ViT-B/32", choices=("ViT-B/32", "ViT-B/16"),
                    help="CLIP's image encoder (ViT-B/16: patches half the size, about 6x slower)")
    ap.add_argument("--scale", type=float, default=10.0, help="how sharply relevance separates the query from the "
                                                             "negatives (CLIP's own is 100)")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: the best there is)")
    ap.add_argument("--headless", action="store_true", help="no windows")
    args = ap.parse_args()

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    run = RunData(args.export)
    feats, model = features(run, args.model, args.every, device)
    if model is None:
        model = load_clip(args.model, torch.device(device))
    neg = text_features(model, list(NEGATIVES), torch.device(device))
    poses = run.poses(args.poses)
    objects = []
    if (run.dir / "objects.json").exists():
        objects = json.loads((run.dir / "objects.json").read_text())["objects"]
    out = run.dir / "clip" / "queries"
    out.mkdir(parents=True, exist_ok=True)

    # where each patch is in the room: its centre pixel's depth, with the frame's pose
    rows, cols = next(iter(feats.values())).shape[:2]
    us = (np.arange(cols) + 0.5) * run.width / cols
    vs = (np.arange(rows) + 0.5) * run.height / rows
    U, V = np.meshgrid(us, vs)
    Kinv = np.linalg.inv(run.K)
    rays = (Kinv @ np.stack([U.ravel(), V.ravel(), np.ones(U.size)])).T  # camera frame, z = 1
    places, used = {}, 0
    for k in feats:
        if k not in poses:
            continue
        d = run.depth(k)
        z = d[V.astype(int).ravel(), U.astype(int).ravel()]
        ok = (z > 0.1) & (z < 5.0)
        T = poses[k]
        places[k] = (np.where(ok[:, None], (T[:3, :3] @ (rays * z[:, None]).T).T + T[:3, 3], np.nan))
        used += 1
    true_xyz, _ = run.true_points()

    summaries = []
    for query in args.queries:
        q = text_features(model, [query], torch.device(device))[0]
        rel = {k: relevance(f.astype(np.float32), q, neg, args.scale) for k, f in feats.items()}
        # the best frames
        best = sorted(rel, key=lambda k: -float(np.percentile(rel[k], 98)))[:3]
        slug = "".join(c if c.isalnum() else "_" for c in query)[:40]
        for rank, k in enumerate(best):
            img = cv2.cvtColor(run.rgb(k), cv2.COLOR_RGB2BGR)
            heat = cv2.resize(rel[k], (run.width, run.height), interpolation=cv2.INTER_CUBIC)
            heat = cv2.applyColorMap(np.clip((heat - 0.5) * 2 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
            over = cv2.addWeighted(img, 0.55, heat, 0.45, 0)
            cv2.putText(over, f"{query}: frame {k}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(str(out / f"{slug}_{rank + 1}_frame{k:06d}.jpg"), over)
        # the cells of the room
        P = np.concatenate([places[k] for k in places])
        R = np.concatenate([rel[k].ravel() for k in places])
        ok = ~np.isnan(P[:, 0])
        P, R = P[ok], R[ok]
        cell = np.floor(P / CELL).astype(np.int64)
        keys, inv, count = np.unique(cell, axis=0, return_inverse=True, return_counts=True)
        mean = np.bincount(inv.ravel(), weights=R) / count  # the views of a cell, averaged
        mean[count < 2] = 0
        best_cell = int(np.argmax(mean))
        answer = (keys[best_cell] + 0.5) * CELL
        found = ""
        if args.expect and objects:
            want = [c.strip() for c in args.expect.split(",")]
            cand = [o for o in objects if o["class"] in want]
            if cand:
                def dist(o):
                    R_ = np.asarray(o["rotation"]); c = np.asarray(o["center"]); s = np.asarray(o["sizes"])
                    local = np.abs(R_.T @ (answer - c)) - s / 2
                    return float(np.linalg.norm(np.maximum(local, 0)))
                o = min(cand, key=dist)
                found = f"; nearest {o['class']} (object {o['id']}) {dist(o) * 100:.0f} cm away"
        # the plan
        lo = np.minimum(true_xyz[:, :2].min(0), answer[:2]) - 0.3
        hi = np.maximum(true_xyz[:, :2].max(0), answer[:2]) + 0.3
        scale = 700 / max(hi - lo)
        size = (int((hi[1] - lo[1]) * scale) + 1, int((hi[0] - lo[0]) * scale) + 1)
        plan = np.full(size + (3,), 255, np.uint8)
        px = lambda xy: (int((xy[0] - lo[0]) * scale), int((hi[1] - xy[1]) * scale))
        for p in true_xyz[::3]:
            cv2.circle(plan, px(p), 1, (200, 200, 200), -1)
        top = np.argsort(-mean)[:300]
        for i in top[::-1]:
            c = cv2.applyColorMap(np.array([[int(np.clip((mean[i] - 0.5) * 2 * 255, 0, 255))]], np.uint8),
                                  cv2.COLORMAP_JET)[0, 0].tolist()
            cv2.circle(plan, px((keys[i] + 0.5) * CELL), 3, c, -1)
        cv2.drawMarker(plan, px(answer), (0, 0, 0), cv2.MARKER_STAR, 22, 2)
        cv2.putText(plan, f"{query} ({args.poses} poses)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / f"{slug}_plan_{args.poses}.png"), plan)
        line = (f"\"{query}\" ({args.poses} poses): answer at ({answer[0]:.2f}, {answer[1]:.2f}, {answer[2]:.2f}), "
                f"relevance {mean[best_cell]:.2f}; best frames {', '.join(map(str, best))}{found}")
        summaries.append(line)
        if not args.headless:
            cv2.imshow("CLIP query: the room from above (q: next)", plan)
            cv2.imshow("CLIP query: the best frame", cv2.imread(str(out / f"{slug}_1_frame{best[0]:06d}.jpg")))
            while cv2.waitKey(50) & 0xFF not in (ord("q"), 27):
                pass
    cv2.destroyAllWindows()
    for line in summaries:
        print(f"\033[92mSummary: CLIP {args.model}, {used} frames: {line}; images in {out}\033[0m")


if __name__ == "__main__":
    main()
