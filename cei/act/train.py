"""Train LeRobot ACT on CEI stage-1 NPZ demonstrations (state → action chunks)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

_CEI_ROOT = Path(__file__).resolve().parents[2]
if str(_CEI_ROOT) not in sys.path:
    sys.path.insert(0, str(_CEI_ROOT))

from cei.act.dataset import CEIACTDataset, compute_dataset_stats
from cei.act.policy import build_act_policy


def build_warmup_cosine(optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _stats_to_jsonable(stats: dict) -> dict:
    return {
        k: {sk: sv.tolist() for sk, sv in v.items()}
        for k, v in stats.items()
    }


def train(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    stats = compute_dataset_stats(args.data_dir)
    ds = CEIACTDataset(
        args.data_dir,
        chunk_size=args.chunk_size,
        stats=stats,
        normalize=not args.no_normalize,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=len(ds) >= args.batch_size,
    )
    if len(loader) == 0:
        raise RuntimeError(
            f"Not enough samples ({len(ds)}) for batch_size={args.batch_size}; "
            "collect more frames or lower --batch-size."
        )

    n_action_steps = args.n_action_steps if args.n_action_steps is not None else args.chunk_size
    policy = build_act_policy(
        state_dim=ds.state_dim,
        action_dim=ds.action_dim,
        chunk_size=args.chunk_size,
        n_action_steps=n_action_steps,
        dim_model=args.dim_model,
        n_heads=args.n_heads,
        dim_feedforward=args.dim_feedforward,
        n_encoder_layers=args.n_encoder_layers,
        n_decoder_layers=args.n_decoder_layers,
        kl_weight=args.kl_weight,
        use_vae=not args.no_vae,
    ).to(device)

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, len(loader))
    total_steps = steps_per_epoch * args.epochs
    sched = build_warmup_cosine(opt, args.warmup_steps, total_steps)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    (out_dir / "stats.json").write_text(json.dumps(_stats_to_jsonable(stats), indent=2))

    global_step = 0
    policy.train()
    for epoch in range(args.epochs):
        pbar = tqdm(loader, desc=f"epoch {epoch + 1}/{args.epochs}", leave=False)
        losses: list[float] = []
        for batch in pbar:
            batch = {
                k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()
            }
            loss, loss_dict = policy.forward(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            global_step += 1
            losses.append(float(loss.detach().item()))
            pbar.set_postfix(
                loss=float(loss.detach().item()),
                l1=loss_dict.get("l1_loss"),
                kld=loss_dict.get("kld_loss"),
                lr=opt.param_groups[0]["lr"],
            )

        mean_loss = sum(losses) / max(1, len(losses))
        ckpt = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "model": policy.state_dict(),
            "policy_config": policy.config.__dict__,
            "stats": _stats_to_jsonable(stats),
            "mean_loss": mean_loss,
            "state_dim": ds.state_dim,
            "action_dim": ds.action_dim,
            "chunk_size": args.chunk_size,
        }
        torch.save(ckpt, out_dir / "last.pt")
        if (epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs:
            torch.save(ckpt, out_dir / f"epoch_{epoch + 1:04d}.pt")
            # Also dump LeRobot-native weights for optional Hub / lerobot tooling.
            policy.save_pretrained(out_dir / f"pretrained_epoch_{epoch + 1:04d}")
        print(f"epoch {epoch + 1}: mean_loss={mean_loss:.6f}")

    policy.save_pretrained(out_dir / "pretrained_last")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Train LeRobot ACT on CEI NPZ data (no point cloud)")
    p.add_argument("--data-dir", type=str, required=True, help="Dir with cei_*.npz from stage-1")
    p.add_argument("--output-dir", type=str, default="CEI/outputs/act")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--grad-clip", type=float, default=10.0)
    p.add_argument("--chunk-size", type=int, default=100, help="ACT action chunk length")
    p.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="Actions executed per query (default: same as --chunk-size)",
    )
    p.add_argument("--dim-model", type=int, default=512)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--dim-feedforward", type=int, default=3200)
    p.add_argument("--n-encoder-layers", type=int, default=4)
    p.add_argument("--n-decoder-layers", type=int, default=1)
    p.add_argument("--kl-weight", type=float, default=10.0)
    p.add_argument("--no-vae", action="store_true")
    p.add_argument("--no-normalize", action="store_true")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--save-every", type=int, default=100)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
