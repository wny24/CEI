"""Sequential trajectory alignment via DCD (Section IV-B)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from tqdm import tqdm

from cei.kinematics.embodiment import Embodiment
from cei.math.dcd import directional_chamfer_distance, joint_limit_penalty


@dataclass
class AlignConfig:
    lam: float = 0.5
    w1: float = 1.0
    w2: float = 1.0
    max_steps: int = 300
    early_stop_patience: int = 10
    lr: float = 0.05
    show_progress: bool = True


@torch.no_grad()
def _clone_detached(q: torch.Tensor) -> torch.Tensor:
    return q.detach().clone()


def align_single_frame(
    source_points: torch.Tensor,
    source_normals: torch.Tensor,
    target: Embodiment,
    q_init: torch.Tensor,
    *,
    cfg: AlignConfig,
) -> tuple[torch.Tensor, float]:
    """Optimize one target configuration against a fixed source functional set."""
    q = q_init.detach().clone().to(target.device).requires_grad_(True)
    opt = torch.optim.Adam([q], lr=cfg.lr)
    best_q = _clone_detached(q)
    best_loss = float("inf")
    stall = 0

    for _ in range(cfg.max_steps):
        opt.zero_grad(set_to_none=True)
        tp, tn = target.functional_representation(q)
        dcd = directional_chamfer_distance(
            source_points, source_normals, tp, tn, lam=cfg.lam
        )
        pen = joint_limit_penalty(q, target.lower, target.upper)
        loss = cfg.w1 * dcd + cfg.w2 * pen
        loss.backward()
        opt.step()

        val = float(loss.detach().item())
        if val + 1e-8 < best_loss:
            best_loss = val
            best_q = _clone_detached(q)
            stall = 0
        else:
            stall += 1
            if stall >= cfg.early_stop_patience:
                break

    # project to limits
    best_q = torch.max(torch.min(best_q, target.upper), target.lower)
    return best_q, best_loss


def align_trajectory(
    source_q: torch.Tensor,
    source: Embodiment,
    target: Embodiment,
    *,
    cfg: AlignConfig | None = None,
    q_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[float]]:
    """Sequentially align a source joint trajectory to the target embodiment.

    Args:
        source_q: (T, D_src)
        source / target: Embodiment wrappers
        q_init: optional initial target joints (D_tgt,). Defaults to mid-range.

    Returns:
        target_q: (T, D_tgt), per-frame losses
    """
    cfg = cfg or AlignConfig()
    source_q = source_q.to(source.device, dtype=torch.float32)
    t_steps = source_q.shape[0]

    if q_init is None:
        q_t = 0.5 * (target.lower + target.upper)
    else:
        q_t = q_init.to(target.device, dtype=torch.float32)

    out = []
    losses: list[float] = []
    iterator = range(t_steps)
    if cfg.show_progress:
        iterator = tqdm(iterator, desc="CEI align", leave=False)

    for t in iterator:
        sp, sn = source.functional_representation(source_q[t])
        q_hat, loss = align_single_frame(sp, sn, target, q_t, cfg=cfg)
        out.append(q_hat)
        losses.append(loss)
        q_t = q_hat  # sequential warm-start (paper Eq after (2))

    return torch.stack(out, dim=0), losses
