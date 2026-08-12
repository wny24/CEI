"""End-to-end CEI transfer: align + synthesize + save."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from cei.alignment.trajectory_align import AlignConfig, align_trajectory
from cei.data.real_npz import (
    list_episodes,
    load_real_episode,
    synthesize_fallback_scene,
)
from cei.kinematics.embodiment import Embodiment, get_embodiment
from cei.kinematics.mesh_sampler import farthest_point_sampling
from cei.synthesis.observation import (
    SynthConfig,
    _in_workspace,
    make_actions_from_q,
    mask_source_robot,
    synthesize_episode,
)


@dataclass
class PipelineConfig:
    source_name: str = "xhand_right"
    target_name: str = "g2"
    side: str = "right"  # left | right | both
    device: str = "cpu"
    stride: int = 1
    max_frames: int = 0
    use_fallback_scene: bool = True
    align: AlignConfig | None = None
    synth: SynthConfig | None = None


def _subsample_q(q: np.ndarray, stride: int, max_frames: int) -> np.ndarray:
    q = q[:: max(1, stride)]
    if max_frames > 0:
        q = q[:max_frames]
    return q


def _scene_list_for_episode(
    ep_pointcloud: np.ndarray | None,
    n_frames: int,
    *,
    stride: int,
    max_frames: int,
    use_fallback_scene: bool,
) -> list[np.ndarray] | None:
    if ep_pointcloud is not None:
        scenes = [ep_pointcloud[t] for t in range(0, ep_pointcloud.shape[0], max(1, stride))]
        if max_frames > 0:
            scenes = scenes[:max_frames]
        if len(scenes) != n_frames:
            scenes = scenes[:n_frames]
            while len(scenes) < n_frames:
                scenes.append(scenes[-1])
        return scenes
    if use_fallback_scene:
        return synthesize_fallback_scene(n_frames)
    return None


def _synthesize_bimanual_pointclouds(
    scenes: list[np.ndarray] | None,
    source_left: Embodiment,
    source_right: Embodiment,
    target: Embodiment,
    source_q_left: torch.Tensor,
    source_q_right: torch.Tensor,
    target_q_left: torch.Tensor,
    target_q_right: torch.Tensor,
    *,
    cfg: SynthConfig,
) -> np.ndarray:
    """Replace both source arms in the scene with both target G2 clouds."""
    t_steps = target_q_left.shape[0]
    pcds = []
    for t in range(t_steps):
        scene = None if scenes is None else np.asarray(scenes[t], dtype=np.float32).reshape(-1, 3)
        if scene is None:
            scene = np.zeros((0, 3), dtype=np.float32)
        elif scene.shape[0] > 0:
            scene = scene[_in_workspace(scene, cfg)]

        src_l = source_left.sample_robot_pointcloud(
            source_q_left[t], n_points=cfg.robot_sample_points
        ).detach().cpu().numpy().reshape(-1, 3)
        src_r = source_right.sample_robot_pointcloud(
            source_q_right[t], n_points=cfg.robot_sample_points
        ).detach().cpu().numpy().reshape(-1, 3)
        tgt_l = target.sample_robot_pointcloud(
            target_q_left[t], n_points=cfg.robot_sample_points
        ).detach().cpu().numpy().reshape(-1, 3)
        tgt_r = target.sample_robot_pointcloud(
            target_q_right[t], n_points=cfg.robot_sample_points
        ).detach().cpu().numpy().reshape(-1, 3)

        filtered = mask_source_robot(scene, src_l, tau=cfg.mask_tau)
        filtered = mask_source_robot(filtered, src_r, tau=cfg.mask_tau)
        merged = np.concatenate([filtered, tgt_l, tgt_r], axis=0) if filtered.size else np.concatenate(
            [tgt_l, tgt_r], axis=0
        )
        pcds.append(farthest_point_sampling(merged, cfg.n_points))
    return np.stack(pcds, axis=0)


class CEITransferPipeline:
    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self.align_cfg = cfg.align or AlignConfig()
        self.synth_cfg = cfg.synth or SynthConfig()
        self.target = get_embodiment(cfg.target_name, device=cfg.device)

        if cfg.side == "both":
            self.source_left = get_embodiment("xhand_left", device=cfg.device)
            self.source_right = get_embodiment("xhand_right", device=cfg.device)
            self.source = self.source_right  # unused for both; kept for API symmetry
        else:
            name = cfg.source_name
            if cfg.side == "left" and name == "xhand_right":
                name = "xhand_left"
            elif cfg.side == "right" and name == "xhand_left":
                name = "xhand_right"
            self.source = get_embodiment(name, device=cfg.device)
            self.source_left = None
            self.source_right = None

    def _align_side(
        self,
        source_q: torch.Tensor,
        source: Embodiment,
    ) -> tuple[torch.Tensor, list[float]]:
        return align_trajectory(
            source_q,
            source,
            self.target,
            cfg=self.align_cfg,
        )

    def transfer_episode(
        self,
        episode_path: str | Path,
        output_path: str | Path,
    ) -> dict:
        if self.cfg.side == "both":
            return self._transfer_episode_both(episode_path, output_path)
        return self._transfer_episode_single(episode_path, output_path)

    def _transfer_episode_single(
        self,
        episode_path: str | Path,
        output_path: str | Path,
    ) -> dict:
        ep = load_real_episode(episode_path, side=self.cfg.side)
        q = _subsample_q(ep.qpos, self.cfg.stride, self.cfg.max_frames)
        source_q = torch.from_numpy(q).float()

        target_q, losses = self._align_side(source_q, self.source)
        scenes = _scene_list_for_episode(
            ep.pointcloud,
            source_q.shape[0],
            stride=self.cfg.stride,
            max_frames=self.cfg.max_frames,
            use_fallback_scene=self.cfg.use_fallback_scene,
        )
        arrays = synthesize_episode(
            scenes,
            self.source,
            self.target,
            source_q,
            target_q,
            cfg=self.synth_cfg,
        )
        return self._save_episode(
            output_path,
            arrays,
            ep_path=ep.path,
            source_embodiment=self.source.spec.name,
            side=self.cfg.side,
            used_fallback=ep.pointcloud is None and self.cfg.use_fallback_scene,
            has_real_pcd=ep.pointcloud is not None,
            align_losses=np.asarray(losses, dtype=np.float32),
        )

    def _transfer_episode_both(
        self,
        episode_path: str | Path,
        output_path: str | Path,
    ) -> dict:
        """Align left and right independently, then pack one bimanual G2 demo."""
        assert self.source_left is not None and self.source_right is not None
        ep_left = load_real_episode(episode_path, side="left")
        ep_right = load_real_episode(episode_path, side="right")
        if ep_left.qpos.shape[0] != ep_right.qpos.shape[0]:
            raise ValueError(f"left/right length mismatch in {episode_path}")

        q_l = _subsample_q(ep_left.qpos, self.cfg.stride, self.cfg.max_frames)
        q_r = _subsample_q(ep_right.qpos, self.cfg.stride, self.cfg.max_frames)
        source_q_l = torch.from_numpy(q_l).float()
        source_q_r = torch.from_numpy(q_r).float()

        print(f"  aligning left ({source_q_l.shape[0]} frames)...")
        target_q_l, losses_l = self._align_side(source_q_l, self.source_left)
        print(f"  aligning right ({source_q_r.shape[0]} frames)...")
        target_q_r, losses_r = self._align_side(source_q_r, self.source_right)

        left_q = target_q_l.detach().cpu().numpy().astype(np.float32)
        right_q = target_q_r.detach().cpu().numpy().astype(np.float32)
        qpos = np.concatenate([left_q, right_q], axis=1)  # (T, 16)
        action = make_actions_from_q(qpos)
        source_qpos = np.concatenate(
            [
                source_q_l.detach().cpu().numpy().astype(np.float32),
                source_q_r.detach().cpu().numpy().astype(np.float32),
            ],
            axis=1,
        )  # (T, 38)

        scenes = _scene_list_for_episode(
            ep_left.pointcloud if ep_left.pointcloud is not None else ep_right.pointcloud,
            source_q_l.shape[0],
            stride=self.cfg.stride,
            max_frames=self.cfg.max_frames,
            use_fallback_scene=self.cfg.use_fallback_scene,
        )
        pointcloud = _synthesize_bimanual_pointclouds(
            scenes,
            self.source_left,
            self.source_right,
            self.target,
            source_q_l,
            source_q_r,
            target_q_l,
            target_q_r,
            cfg=self.synth_cfg,
        )

        arrays = {
            "qpos": qpos,
            "action": action,
            "pointcloud": pointcloud,
            "source_qpos": source_qpos,
            "left_qpos": left_q,
            "right_qpos": right_q,
            "left_action": make_actions_from_q(left_q),
            "right_action": make_actions_from_q(right_q),
        }
        losses_l_arr = np.asarray(losses_l, dtype=np.float32)
        losses_r_arr = np.asarray(losses_r, dtype=np.float32)
        align_losses = 0.5 * (losses_l_arr + losses_r_arr)

        meta = self._save_episode(
            output_path,
            arrays,
            ep_path=ep_left.path,
            source_embodiment="xhand_bimanual",
            side="both",
            used_fallback=(
                ep_left.pointcloud is None
                and ep_right.pointcloud is None
                and self.cfg.use_fallback_scene
            ),
            has_real_pcd=ep_left.pointcloud is not None or ep_right.pointcloud is not None,
            align_losses=align_losses,
            extra_npz={
                "align_losses_left": losses_l_arr,
                "align_losses_right": losses_r_arr,
            },
        )
        meta["mean_align_loss_left"] = float(np.mean(losses_l_arr)) if len(losses_l_arr) else None
        meta["mean_align_loss_right"] = float(np.mean(losses_r_arr)) if len(losses_r_arr) else None
        return meta

    def _save_episode(
        self,
        output_path: str | Path,
        arrays: dict[str, np.ndarray],
        *,
        ep_path: Path,
        source_embodiment: str,
        side: str,
        used_fallback: bool,
        has_real_pcd: bool,
        align_losses: np.ndarray,
        extra_npz: dict[str, np.ndarray] | None = None,
    ) -> dict:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            **arrays,
            "source_episode": str(ep_path),
            "source_embodiment": source_embodiment,
            "target_embodiment": self.cfg.target_name,
            "side": side,
            "used_fallback_scene": np.asarray(used_fallback),
            "align_losses": align_losses,
        }
        if extra_npz:
            payload.update(extra_npz)
        np.savez_compressed(output_path, **payload)
        return {
            "output": str(output_path),
            "source": str(ep_path),
            "side": side,
            "T": int(arrays["qpos"].shape[0]),
            "target_dof": int(arrays["qpos"].shape[1]),
            "mean_align_loss": float(np.mean(align_losses)) if align_losses.size else None,
            "used_fallback_scene": bool(used_fallback),
            "has_real_pointcloud": bool(has_real_pcd),
        }

    def transfer_directory(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        *,
        max_episodes: int = 0,
    ) -> list[dict]:
        episodes = list_episodes(input_dir)
        if max_episodes > 0:
            episodes = episodes[:max_episodes]
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        results = []
        for i, path in enumerate(episodes):
            out = output_dir / f"cei_{path.stem}.npz"
            print(f"[{i+1}/{len(episodes)}] {path.name} -> {out.name} (side={self.cfg.side})")
            results.append(self.transfer_episode(path, out))
        (output_dir / "manifest.json").write_text(json.dumps(results, indent=2))
        return results
