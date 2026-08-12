"""Differentiable embodiment FK and functional representations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import pytorch_kinematics as pk

from .mesh_sampler import sample_link_points_normals


# CEI package root (…/CEI). Robot assets live under CEI/assets/robots so this
# folder can be moved out of the monorepo and run standalone.
CEI_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class EmbodimentSpec:
    name: str
    urdf_path: Path
    controllable_joints: tuple[str, ...]
    functional_links: tuple[str, ...]
    # map controllable index -> full pk joint vector (for mimics)
    # if None, controllable joints are exactly pk joint parameter names
    expand_to_pk: tuple[tuple[int, ...], ...] | None = None
    points_per_link: int = 32


def default_xhand_right() -> EmbodimentSpec:
    return EmbodimentSpec(
        name="xarm7_xhand_right",
        urdf_path=CEI_ROOT / "assets/robots/xarm7_xhand/xarm7_xhand_right_hand.urdf",
        controllable_joints=(
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
            "joint7",
            "right_hand_thumb_bend_joint",
            "right_hand_thumb_rota_joint1",
            "right_hand_thumb_rota_joint2",
            "right_hand_index_bend_joint",
            "right_hand_index_joint1",
            "right_hand_index_joint2",
            "right_hand_mid_joint1",
            "right_hand_mid_joint2",
            "right_hand_ring_joint1",
            "right_hand_ring_joint2",
            "right_hand_pinky_joint1",
            "right_hand_pinky_joint2",
        ),
        functional_links=(
            "right_hand_thumb_rota_tip",
            "right_hand_index_rota_tip",
            "right_hand_mid_tip",
            "right_hand_ring_tip",
            "right_hand_pinky_tip",
        ),
        points_per_link=24,
    )


def default_xhand_left() -> EmbodimentSpec:
    return EmbodimentSpec(
        name="xarm7_xhand_left",
        urdf_path=CEI_ROOT / "assets/robots/xarm7_xhand/xarm7_xhand_left_hand.urdf",
        controllable_joints=(
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
            "joint7",
            "left_hand_thumb_bend_joint",
            "left_hand_thumb_rota_joint1",
            "left_hand_thumb_rota_joint2",
            "left_hand_index_bend_joint",
            "left_hand_index_joint1",
            "left_hand_index_joint2",
            "left_hand_mid_joint1",
            "left_hand_mid_joint2",
            "left_hand_ring_joint1",
            "left_hand_ring_joint2",
            "left_hand_pinky_joint1",
            "left_hand_pinky_joint2",
        ),
        functional_links=(
            "left_hand_thumb_rota_tip",
            "left_hand_index_rota_tip",
            "left_hand_mid_tip",
            "left_hand_ring_tip",
            "left_hand_pinky_tip",
        ),
        points_per_link=24,
    )


def default_g2() -> EmbodimentSpec:
    # pk exposes all joints including mimics; we control 8 DoF and copy drive to mimics.
    controllable = (
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
        "joint7",
        "drive_joint",
    )
    # pk order: joint1..7, drive, left_finger, left_inner, right_outer, right_finger, right_inner
    expand = (
        (0,),
        (1,),
        (2,),
        (3,),
        (4,),
        (5,),
        (6,),
        (7, 8, 9, 10, 11, 12),  # drive + mimics
    )
    return EmbodimentSpec(
        name="xarm7_g2_gripper",
        urdf_path=CEI_ROOT / "assets/robots/xarm7_g2_gripper/xarm7_with_gripper.urdf",
        controllable_joints=controllable,
        functional_links=("left_finger", "right_finger"),
        expand_to_pk=expand,
        points_per_link=48,
    )


class Embodiment:
    """Wraps URDF FK + local functional samples into world-frame X={(p,n)}."""

    def __init__(self, spec: EmbodimentSpec, device: str | torch.device = "cpu") -> None:
        self.spec = spec
        self.device = torch.device(device)
        data = Path(spec.urdf_path).read_bytes()
        self.chain = pk.build_chain_from_urdf(data).to(dtype=torch.float32, device=self.device)
        self.pk_joint_names = list(self.chain.get_joint_parameter_names())
        self.controllable = list(spec.controllable_joints)
        if len(self.controllable) == 0:
            raise ValueError("Embodiment must have controllable joints")

        # joint limits: pytorch_kinematics returns (lower_list, upper_list)
        limits = self.chain.get_joint_limits()
        if isinstance(limits, torch.Tensor):
            lo = limits[0]
            hi = limits[1]
        elif isinstance(limits, (tuple, list)) and len(limits) == 2:
            lo = torch.tensor(limits[0], dtype=torch.float32)
            hi = torch.tensor(limits[1], dtype=torch.float32)
        else:
            lo = torch.tensor([x[0] for x in limits], dtype=torch.float32)
            hi = torch.tensor([x[1] for x in limits], dtype=torch.float32)
        lo = lo.to(self.device)
        hi = hi.to(self.device)

        # map controllable indices in pk vector
        self._ctrl_idx = [self.pk_joint_names.index(n) for n in self.controllable]
        self.lower = lo[self._ctrl_idx].clone()
        self.upper = hi[self._ctrl_idx].clone()

        # local functional samples
        samples = sample_link_points_normals(
            spec.urdf_path,
            spec.functional_links,
            points_per_link=spec.points_per_link,
            seed=0,
        )
        pts = []
        nrms = []
        link_ids = []
        for i, link in enumerate(spec.functional_links):
            p, n = samples[link]
            pts.append(p)
            nrms.append(n)
            link_ids.extend([i] * p.shape[0])
        self._local_points = torch.cat(pts, dim=0).to(self.device)  # (N,3)
        self._local_normals = torch.cat(nrms, dim=0).to(self.device)
        self._point_link_index = torch.tensor(link_ids, dtype=torch.long, device=self.device)
        self.functional_links = list(spec.functional_links)
        self.n_points = int(self._local_points.shape[0])
        self.dof = len(self.controllable)

    def expand_q(self, q_ctrl: torch.Tensor) -> torch.Tensor:
        """Map controllable q (..., D) -> full pk joint vector (..., n_pk)."""
        if self.spec.expand_to_pk is None:
            # assume controllable == pk order
            if q_ctrl.shape[-1] != len(self.pk_joint_names):
                # scatter into pk vector
                out = q_ctrl.new_zeros(*q_ctrl.shape[:-1], len(self.pk_joint_names))
                for i, idx in enumerate(self._ctrl_idx):
                    out[..., idx] = q_ctrl[..., i]
                return out
            return q_ctrl

        out = q_ctrl.new_zeros(*q_ctrl.shape[:-1], len(self.pk_joint_names))
        for ctrl_i, pk_indices in enumerate(self.spec.expand_to_pk):
            for pk_i in pk_indices:
                out[..., pk_i] = q_ctrl[..., ctrl_i]
        return out

    def functional_representation(self, q_ctrl: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute world-frame points/normals for q.

        Args:
            q_ctrl: (B, D) or (D,)

        Returns:
            points (B, N, 3), normals (B, N, 3)
        """
        squeeze = False
        if q_ctrl.ndim == 1:
            q_ctrl = q_ctrl.unsqueeze(0)
            squeeze = True
        q_ctrl = q_ctrl.to(self.device, dtype=torch.float32)
        q_pk = self.expand_q(q_ctrl)
        transforms = self.chain.forward_kinematics(q_pk)

        # gather link transforms (B, L, 4, 4)
        mats = []
        for link in self.functional_links:
            mats.append(transforms[link].get_matrix())  # (B,4,4)
        T = torch.stack(mats, dim=1)  # (B,L,4,4)
        R = T[..., :3, :3]
        t = T[..., :3, 3]

        # local points assigned per link
        # (N,3) -> select link transform via index
        link_idx = self._point_link_index  # (N,)
        R_pts = R[:, link_idx]  # (B,N,3,3)
        t_pts = t[:, link_idx]  # (B,N,3)
        local_p = self._local_points  # (N,3)
        local_n = self._local_normals

        world_p = torch.einsum("bnij,nj->bni", R_pts, local_p) + t_pts
        world_n = torch.einsum("bnij,nj->bni", R_pts, local_n)
        world_n = world_n / (torch.linalg.norm(world_n, dim=-1, keepdim=True) + 1e-8)

        if squeeze:
            return world_p[0], world_n[0]
        return world_p, world_n

    def sample_robot_pointcloud(self, q_ctrl: torch.Tensor, n_points: int = 512) -> torch.Tensor:
        """Sample a denser robot surface cloud for masking / augmentation (no grad)."""
        with torch.no_grad():
            p, _ = self.functional_representation(q_ctrl)
            if p.ndim == 2:
                p = p.unsqueeze(0)
            # upsample by repeating with small noise for density
            b, n, _ = p.shape
            if n >= n_points:
                return p[:, :n_points]
            reps = int(torch.ceil(torch.tensor(n_points / n)).item())
            tiled = p.repeat(1, reps, 1)[:, :n_points]
            noise = 0.001 * torch.randn_like(tiled)
            return tiled + noise


def get_embodiment(name: str, device: str | torch.device = "cpu") -> Embodiment:
    key = name.lower().replace("-", "_")
    if key in {"xhand_right", "xarm7_xhand_right", "right_xhand"}:
        return Embodiment(default_xhand_right(), device=device)
    if key in {"xhand_left", "xarm7_xhand_left", "left_xhand"}:
        return Embodiment(default_xhand_left(), device=device)
    if key in {"g2", "xarm7_g2", "xarm7_g2_gripper", "g2_gripper"}:
        return Embodiment(default_g2(), device=device)
    raise KeyError(f"Unknown embodiment '{name}'")
