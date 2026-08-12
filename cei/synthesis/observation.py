"""Observation / action synthesis (Section IV-C)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from cei.kinematics.embodiment import Embodiment
from cei.kinematics.mesh_sampler import farthest_point_sampling


@dataclass
class SynthConfig:
    workspace_min: tuple[float, float, float] = (-0.8, -0.8, -0.2)
    workspace_max: tuple[float, float, float] = (0.8, 0.8, 1.2)
    mask_tau: float = 0.005  # 5 mm
    n_points: int = 1024
    robot_sample_points: int = 512


def _in_workspace(points: np.ndarray, cfg: SynthConfig) -> np.ndarray:
    lo = np.asarray(cfg.workspace_min, dtype=np.float32)
    hi = np.asarray(cfg.workspace_max, dtype=np.float32)
    return np.all((points >= lo) & (points <= hi), axis=1)


def mask_source_robot(
    scene_points: np.ndarray,
    source_robot_points: np.ndarray,
    *,
    tau: float,
) -> np.ndarray:
    """Remove scene points within tau of any source-robot mesh sample."""
    if scene_points.size == 0:
        return scene_points
    if source_robot_points.size == 0:
        return scene_points
    # (N,1,3) - (1,M,3)
    d = scene_points[:, None, :] - source_robot_points[None, :, :]
    mind = np.linalg.norm(d, axis=-1).min(axis=1)
    return scene_points[mind > float(tau)]


def synthesize_pointcloud(
    scene_points: np.ndarray | None,
    source: Embodiment,
    target: Embodiment,
    source_q: torch.Tensor,
    target_q: torch.Tensor,
    *,
    cfg: SynthConfig | None = None,
) -> np.ndarray:
    """Crop source robot, add target robot points, FPS to fixed size."""
    cfg = cfg or SynthConfig()
    if scene_points is None:
        scene_points = np.zeros((0, 3), dtype=np.float32)
    else:
        scene_points = np.asarray(scene_points, dtype=np.float32).reshape(-1, 3)

    # workspace filter
    if scene_points.shape[0] > 0:
        scene_points = scene_points[_in_workspace(scene_points, cfg)]

    src_cloud = source.sample_robot_pointcloud(source_q, n_points=cfg.robot_sample_points)
    tgt_cloud = target.sample_robot_pointcloud(target_q, n_points=cfg.robot_sample_points)
    src_np = src_cloud.detach().cpu().numpy().reshape(-1, 3)
    tgt_np = tgt_cloud.detach().cpu().numpy().reshape(-1, 3)

    filtered = mask_source_robot(scene_points, src_np, tau=cfg.mask_tau)
    merged = np.concatenate([filtered, tgt_np], axis=0) if filtered.size else tgt_np
    if merged.shape[0] == 0:
        merged = tgt_np
    return farthest_point_sampling(merged, cfg.n_points)


def make_actions_from_q(target_q: np.ndarray) -> np.ndarray:
    """a_t = q_{t+1} (last action repeats terminal state)."""
    q = np.asarray(target_q, dtype=np.float32)
    actions = np.concatenate([q[1:], q[-1:]], axis=0)
    return actions


def synthesize_episode(
    scene_pointclouds: list[np.ndarray] | None,
    source: Embodiment,
    target: Embodiment,
    source_q: torch.Tensor,
    target_q: torch.Tensor,
    *,
    cfg: SynthConfig | None = None,
) -> dict[str, np.ndarray]:
    """Build target demonstration arrays for one episode."""
    cfg = cfg or SynthConfig()
    target_q_np = target_q.detach().cpu().numpy().astype(np.float32)
    source_q_np = source_q.detach().cpu().numpy().astype(np.float32)
    t_steps = target_q_np.shape[0]
    pcds = []
    for t in range(t_steps):
        scene = None if scene_pointclouds is None else scene_pointclouds[t]
        pcds.append(
            synthesize_pointcloud(
                scene,
                source,
                target,
                source_q[t],
                target_q[t],
                cfg=cfg,
            )
        )
    pointcloud = np.stack(pcds, axis=0)
    actions = make_actions_from_q(target_q_np)
    return {
        "qpos": target_q_np,
        "action": actions,
        "pointcloud": pointcloud,
        "source_qpos": source_q_np,
    }
