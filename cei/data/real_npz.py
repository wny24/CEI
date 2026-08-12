"""Load real bimanual xHand NPZ episodes and convert to CEI tensors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


XHAND_DOF_PER_SIDE = 19
BIMANUAL_DOF = 38


@dataclass
class RealEpisode:
    path: Path
    qpos: np.ndarray  # (T, 38) or (T, 19)
    action: np.ndarray
    side: str  # left / right / both
    rgb_video: Path | None = None
    pointcloud: np.ndarray | None = None  # (T, N, 3) if available


def list_episodes(data_dir: str | Path) -> list[Path]:
    root = Path(data_dir)
    return sorted(p for p in root.rglob("episode_*.npz") if p.is_file())


def load_real_episode(
    path: str | Path,
    *,
    side: str = "right",
) -> RealEpisode:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        if "qpos" not in data.files or "action" not in data.files:
            raise KeyError(f"{path} missing qpos/action")
        qpos = np.asarray(data["qpos"], dtype=np.float32)
        action = np.asarray(data["action"], dtype=np.float32)
        rgb = None
        if "rgb_video_file" in data.files:
            rgb = path.parent / str(np.asarray(data["rgb_video_file"]).item())
        pcd = None
        if "pointcloud" in data.files:
            pcd = np.asarray(data["pointcloud"], dtype=np.float32)
        elif "pcd" in data.files:
            pcd = np.asarray(data["pcd"], dtype=np.float32)

    if qpos.ndim != 2:
        raise ValueError(f"qpos must be 2D, got {qpos.shape}")
    if action.shape != qpos.shape:
        raise ValueError(f"action/qpos shape mismatch: {action.shape} vs {qpos.shape}")

    side = side.lower()
    if qpos.shape[1] == BIMANUAL_DOF:
        if side == "left":
            qpos = qpos[:, :XHAND_DOF_PER_SIDE]
            action = action[:, :XHAND_DOF_PER_SIDE]
            if pcd is not None and pcd.ndim == 4:
                # unexpected; keep as-is
                pass
        elif side == "right":
            qpos = qpos[:, XHAND_DOF_PER_SIDE:]
            action = action[:, XHAND_DOF_PER_SIDE:]
        elif side != "both":
            raise ValueError("side must be left/right/both")
    elif qpos.shape[1] == XHAND_DOF_PER_SIDE:
        if side == "both":
            raise ValueError("episode is already single-side; cannot select both")
    else:
        raise ValueError(f"Unexpected qpos dim {qpos.shape[1]}")

    return RealEpisode(
        path=path,
        qpos=qpos,
        action=action,
        side=side,
        rgb_video=rgb,
        pointcloud=pcd,
    )


def synthesize_fallback_scene(
    n_frames: int,
    *,
    n_points: int = 2048,
    workspace: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (-0.5, -0.5, -0.02),
        (0.5, 0.5, 0.02),
    ),
    seed: int = 0,
) -> list[np.ndarray]:
    """Synthetic table-plane point cloud when RGB-D is unavailable.

    IMPORTANT: real motherboard-placement episodes currently contain RGB video
    only (no depth / point cloud). CEI observation synthesis requires a scene
    point cloud; this fallback enables pipeline validation. For paper-faithful
    results, convert RealSense RGB-D to (T,N,3) and store as `pointcloud` in NPZ.
    """
    rng = np.random.default_rng(seed)
    lo = np.asarray(workspace[0], dtype=np.float32)
    hi = np.asarray(workspace[1], dtype=np.float32)
    clouds = []
    for _ in range(n_frames):
        pts = rng.uniform(lo, hi, size=(n_points, 3)).astype(np.float32)
        clouds.append(pts)
    return clouds


def rgbd_to_pointcloud(
    depth: np.ndarray,
    rgb: np.ndarray | None,
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    depth_scale: float = 0.001,
    max_depth: float = 2.0,
) -> np.ndarray:
    """Convert a single depth frame (and optional RGB) to an XYZ cloud."""
    depth = np.asarray(depth)
    if depth.ndim != 2:
        raise ValueError("depth must be HxW")
    h, w = depth.shape
    zs = depth.astype(np.float32) * float(depth_scale)
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    mask = (zs > 0) & (zs < max_depth)
    xs = xs[mask].astype(np.float32)
    ys = ys[mask].astype(np.float32)
    zs = zs[mask]
    X = (xs - cx) * zs / fx
    Y = (ys - cy) * zs / fy
    pts = np.stack([X, Y, zs], axis=-1)
    return pts.astype(np.float32)
