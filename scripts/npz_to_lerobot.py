#!/usr/bin/env python3
"""Convert CEI NPZ episodes to a local LeRobotDataset for optional ``lerobot-train``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_CEI_ROOT = Path(__file__).resolve().parents[1]
if str(_CEI_ROOT) not in sys.path:
    sys.path.insert(0, str(_CEI_ROOT))

from cei.act.npz_to_lerobot import npz_dir_to_lerobot


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=str, required=True, help="Dir with cei_*.npz")
    p.add_argument("--output-dir", type=str, required=True, help="Empty dir for LeRobot dataset")
    p.add_argument("--repo-id", type=str, default="local/cei_act")
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--task", type=str, default="cei_cross_embodiment")
    p.add_argument("--robot-type", type=str, default="xarm7_g2")
    args = p.parse_args()
    out = npz_dir_to_lerobot(
        args.data_dir,
        args.output_dir,
        repo_id=args.repo_id,
        fps=args.fps,
        task=args.task,
        robot_type=args.robot_type,
    )
    print(f"Wrote LeRobot dataset to {out}")
    print(
        "Optional train via LeRobot CLI:\n"
        f"  lerobot-train --dataset.repo_id={args.repo_id} --dataset.root={out} "
        "--policy.type=act --output_dir=CEI/outputs/act_lerobot_cli "
        "--policy.device=cuda --wandb.enable=false --policy.push_to_hub=false"
    )


if __name__ == "__main__":
    main()
