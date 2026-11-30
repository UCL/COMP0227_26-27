"""VGGT's cameras for frames of a saved run, aligned to the room and compared with the true path and pySLAM's.

    pixi run -e full python ../sim/vggt_poses.py $E [--every 10] [--max 40] [--start 0]

VGGT (pySLAM's scene_from_views, an NVIDIA GPU) reconstructs the chosen frames (start, start + every, ..., at
most --max of them) in one pass, with no poses. Its cameras come in its own frame (the first camera at the
origin) and at its own scale, so they are aligned to the true path with a similarity (Umeyama: rotation,
translation and scale), and then scored: the RMS distance between each aligned camera and the true one (ATE),
and the same for pySLAM's estimates of the same frames, aligned the same way. Writes, in
$E/vggt/every<N>_max<M>_start<S>/: vggt_tum.txt
(the aligned cameras, TUM format, in the room's frame), true_tum.txt, slam_tum.txt, cameras.npz (the raw
cameras and intrinsics, in VGGT's frame and its 518-pixel images) and points.ply (the point cloud, aligned).

GPU memory: the summary gives what torch allocated, about 9.5 GB + 75 MB per image; the card needs about 4-5 GB
more (40 images: 10.8 GB allocated, about 15 GB on the card). A frame of the run is
images/frame%06d.jpg, row k of traj.txt, at t = k * every_saved * dt in the TUM files.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pyslam"))
sys.path.insert(0, str(ROOT / "sim"))

from run_data import RunData  # noqa: E402


def umeyama(src: np.ndarray, dst: np.ndarray):
    """The similarity (s, R, t) with dst ~ s R src + t, least squares."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / xs.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def aligned(T: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    out = T.copy()
    out[:, :3, :3] = R @ T[:, :3, :3]
    out[:, :3, 3] = (s * (R @ T[:, :3, 3].T)).T + t
    return out


def ate(est: np.ndarray, true: np.ndarray):
    """Similarity-aligned ATE: (rmse m, max m, mean rotation error deg, scale), and the aligned poses."""
    s, R, t = umeyama(est[:, :3, 3], true[:, :3, 3])
    A = aligned(est, s, R, t)
    err = np.linalg.norm(A[:, :3, 3] - true[:, :3, 3], axis=1)
    rot = [np.degrees(np.arccos(np.clip((np.trace(a[:3, :3].T @ g[:3, :3]) - 1) / 2, -1, 1))) for a, g in zip(A, true)]
    return (float(np.sqrt(np.mean(err ** 2))), float(err.max()), float(np.mean(rot)), float(s)), (s, R, t), A


def write_tum(path: Path, T: np.ndarray, times: list[float]) -> None:
    from scipy.spatial.transform import Rotation
    with open(path, "w") as f:
        for ti, M in zip(times, T):
            q = Rotation.from_matrix(M[:3, :3]).as_quat()  # x y z w
            f.write(f"{ti:.6f} " + " ".join(f"{v:.9f}" for v in [*M[:3, 3], *q]) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", help="a saved run (explore_demo.py --export)")
    ap.add_argument("--every", type=int, default=10, help="use every N-th saved frame (default 10)")
    ap.add_argument("--max", type=int, default=40, help="at most this many frames (default 40)")
    ap.add_argument("--start", type=int, default=0, help="the first frame (default 0)")
    args = ap.parse_args()

    import cv2
    import pyslam  # noqa: F401  (first, as main_scene_from_views.py: OpenMP settings)
    import torch
    from pyslam.scene_from_views import SceneFromViewsType, scene_from_views_factory

    run = RunData(args.export)
    frames = list(range(args.start, len(run.frames), args.every))[: args.max]
    if len(frames) < 3:
        raise SystemExit("VGGT needs at least 3 frames: lower --every or --start")
    images = [cv2.imread(str(run.dir / "images" / f"frame{k:06d}.jpg"), cv2.IMREAD_COLOR) for k in frames]
    times = [run.frames[k]["t"] for k in frames]
    out = run.dir / "vggt" / f"every{args.every}_max{args.max}_start{args.start}"  # one folder per choice of frames
    out.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    rec = scene_from_views_factory(scene_from_views_type=SceneFromViewsType.VGGT)
    t1 = time.time()
    res = rec.reconstruct(images=images, as_pointcloud=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t2 = time.time()
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0

    est = np.array([np.asarray(p, np.float64) for p in res.camera_poses])  # camera-to-world, VGGT's frame
    K = np.array([np.asarray(k, np.float64) for k in res.intrinsics]) if res.intrinsics is not None else None
    true = np.array([run.poses("true")[k] for k in frames])
    (rmse, emax, rot, scale), (s, R, t), est_aligned = ate(est, true)
    np.savez(out / "cameras.npz", frames=np.array(frames), T_world_camera_vggt=est, K_518=K)
    write_tum(out / "vggt_tum.txt", est_aligned, times)
    write_tum(out / "true_tum.txt", true, times)
    if res.global_point_cloud is not None:
        cloud = res.global_point_cloud.copy()
        cloud.vertices = (s * (R @ np.asarray(cloud.vertices).T)).T + t
        cloud.export(str(out / "points.ply"))

    slam = run.poses("slam")
    have = [i for i, k in enumerate(frames) if k in slam]
    slam_line = "pySLAM has none of these frames"
    if len(have) >= 3:
        S = np.array([slam[frames[i]] for i in have])
        (srmse, smax, _, _), _, S_aligned = ate(S, true[have])
        write_tum(out / "slam_tum.txt", S_aligned, [times[i] for i in have])
        slam_line = f"pySLAM's estimates of {len(have)} of them, aligned the same way: rmse {srmse:.3f} m, max {smax:.3f} m"
    path = float(np.linalg.norm(np.diff(true[:, :3, 3], axis=0), axis=1).sum())
    print(f"\033[92mSummary: VGGT, {len(frames)} frames ({frames[0]} to {frames[-1]}, every {args.every}), "
          f"{path:.1f} m of path: model {t1 - t0:.0f} s, reconstruction {t2 - t1:.1f} s, GPU memory {peak:.1f} GB; "
          f"aligned to the true path (scale {scale:.2f}): rmse {rmse:.3f} m, max {emax:.3f} m, rotation {rot:.1f} deg; "
          f"{slam_line}; saved in {out}\033[0m", flush=True)
    os._exit(0)  # VGGT's threads can keep the process alive


if __name__ == "__main__":
    main()
