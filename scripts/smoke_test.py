#!/usr/bin/env python3
"""Quick smoke test: embodiment FK + DCD + 1-frame align + ACT forward."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_CEI_ROOT = Path(__file__).resolve().parents[1]
if str(_CEI_ROOT) not in sys.path:
    sys.path.insert(0, str(_CEI_ROOT))

from cei.act.policy import build_act_policy
from cei.alignment.trajectory_align import AlignConfig, align_trajectory
from cei.kinematics.embodiment import get_embodiment
from cei.math.dcd import directional_chamfer_distance
from cei.synthesis.observation import SynthConfig, synthesize_episode


def main() -> None:
    device = "cpu"
    src = get_embodiment("xhand_right", device=device)
    tgt = get_embodiment("g2", device=device)
    print(f"source dof={src.dof} points={src.n_points}")
    print(f"target dof={tgt.dof} points={tgt.n_points}")

    q_src = 0.5 * (src.lower + src.upper)
    traj = torch.stack([q_src, q_src + 0.01, q_src + 0.02], dim=0)
    sp, sn = src.functional_representation(traj[0])
    tp, tn = tgt.functional_representation(0.5 * (tgt.lower + tgt.upper))
    dcd = directional_chamfer_distance(sp, sn, tp, tn, lam=0.5)
    print(f"DCD(init)={float(dcd):.4f}")

    aligned, losses = align_trajectory(
        traj,
        src,
        tgt,
        cfg=AlignConfig(max_steps=40, early_stop_patience=8, show_progress=False),
    )
    print(f"aligned shape={tuple(aligned.shape)} losses={losses}")

    arrays = synthesize_episode(None, src, tgt, traj, aligned, cfg=SynthConfig(n_points=256))
    print({k: v.shape for k, v in arrays.items() if isinstance(v, np.ndarray)})

    chunk = 4
    policy = build_act_policy(
        state_dim=tgt.dof,
        action_dim=tgt.dof,
        chunk_size=chunk,
        n_action_steps=chunk,
        dim_model=64,
        n_heads=4,
        dim_feedforward=128,
        n_encoder_layers=1,
        n_decoder_layers=1,
        n_vae_encoder_layers=1,
        kl_weight=1.0,
    )
    T = arrays["qpos"].shape[0]
    state = torch.from_numpy(arrays["qpos"][0:1].astype(np.float32))
    action = torch.from_numpy(arrays["action"].astype(np.float32))
    if action.shape[0] < chunk:
        pad = chunk - action.shape[0]
        action = torch.cat([action, action[-1:].repeat(pad, 1)], dim=0)
    else:
        action = action[:chunk]
    batch = {
        "observation.state": state,
        "observation.environment_state": state.clone(),
        "action": action.unsqueeze(0),
        "action_is_pad": torch.zeros(1, chunk, dtype=torch.bool),
    }
    loss, info = policy.forward(batch)
    print(f"ACT train loss (random init)={float(loss.detach()):.4f} info={info}")
    act = policy.select_action(
        {
            "observation.state": state,
            "observation.environment_state": state.clone(),
        }
    )
    print(f"ACT select_action shape={tuple(act.shape)} (T_demo={T})")
    print("SMOKE OK")


if __name__ == "__main__":
    main()
