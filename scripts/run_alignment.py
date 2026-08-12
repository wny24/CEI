#!/usr/bin/env python3
"""Run CEI trajectory alignment + observation synthesis on real NPZ demos."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_CEI_ROOT = Path(__file__).resolve().parents[1]
if str(_CEI_ROOT) not in sys.path:
    sys.path.insert(0, str(_CEI_ROOT))

from cei.alignment.trajectory_align import AlignConfig
from cei.pipeline import CEITransferPipeline, PipelineConfig
from cei.synthesis.observation import SynthConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input-dir",
        type=str,
        default=str(_CEI_ROOT.parent / "data/real/motherboard-placement"),
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(_CEI_ROOT / "outputs/xhand_to_g2"),
    )
    p.add_argument("--source", type=str, default="xhand_right")
    p.add_argument("--target", type=str, default="g2")
    p.add_argument(
        "--side",
        type=str,
        default="right",
        choices=("left", "right", "both"),
        help="left/right: one arm; both: align L+R and save one bimanual G2 demo (T,16)",
    )
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--stride", type=int, default=5, help="Subsample frames for faster alignment")
    p.add_argument("--max-frames", type=int, default=40, help="0 = all frames after stride")
    p.add_argument("--max-episodes", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=80, help="Adam steps per frame (paper: 300)")
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--no-fallback-scene", action="store_true")
    p.add_argument("--n-points", type=int, default=1024)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.side == "both":
        source_name = "xhand_bimanual"
    elif args.side == "left":
        source_name = "xhand_left"
    else:
        source_name = args.source if args.source != "xhand_left" else "xhand_right"

    cfg = PipelineConfig(
        source_name=source_name,
        target_name=args.target,
        side=args.side,
        device=args.device,
        stride=args.stride,
        max_frames=args.max_frames,
        use_fallback_scene=not args.no_fallback_scene,
        align=AlignConfig(
            lam=args.lam,
            max_steps=args.max_steps,
            early_stop_patience=10,
            lr=0.05,
            show_progress=True,
        ),
        synth=SynthConfig(n_points=args.n_points),
    )
    pipe = CEITransferPipeline(cfg)
    results = pipe.transfer_directory(
        args.input_dir,
        args.output_dir,
        max_episodes=args.max_episodes,
    )
    print("Done:", results)


if __name__ == "__main__":
    main()
