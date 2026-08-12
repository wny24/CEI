"""Directional Chamfer Distance (Eq. 1 in CEI)."""

from __future__ import annotations

import torch


def directional_chamfer_distance(
    points_a: torch.Tensor,
    normals_a: torch.Tensor,
    points_b: torch.Tensor,
    normals_b: torch.Tensor,
    *,
    lam: float = 0.5,
) -> torch.Tensor:
    """Bidirectional Directional Chamfer Distance.

    Args:
        points_a: (..., N, 3)
        normals_a: (..., N, 3) unit normals
        points_b: (..., M, 3)
        normals_b: (..., M, 3) unit normals
        lam: weight for directional alignment term

    Returns:
        Scalar (or batched) DCD loss.
    """
    # pairwise Euclidean: (..., N, M)
    diff = points_a.unsqueeze(-2) - points_b.unsqueeze(-3)
    dist = torch.linalg.norm(diff, dim=-1)

    # directional alignment via dot product
    dots = (normals_a.unsqueeze(-2) * normals_b.unsqueeze(-3)).sum(dim=-1)
    cost = dist - float(lam) * dots

    term_a = cost.min(dim=-1).values.mean(dim=-1)
    term_b = cost.min(dim=-2).values.mean(dim=-1)
    return term_a + term_b


def joint_limit_penalty(
    q: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> torch.Tensor:
    """Soft hinge penalty for out-of-range joints."""
    below = torch.relu(lower - q)
    above = torch.relu(q - upper)
    return (below.square() + above.square()).sum(dim=-1)
