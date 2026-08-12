"""ACT dataset over CEI stage-1 NPZ episodes (qpos + action; no point cloud)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def list_cei_npz_files(data_dir: str | Path) -> list[Path]:
    root = Path(data_dir)
    cei = sorted(root.glob("cei_*.npz"))
    if cei:
        return cei
    files = sorted(root.glob("episode_*.npz"))
    if not files:
        raise FileNotFoundError(f"No CEI episodes under {root}")
    return files


def compute_dataset_stats(data_dir: str | Path) -> dict[str, dict[str, np.ndarray]]:
    """Mean/std over all frames for observation.state and action."""
    files = list_cei_npz_files(data_dir)
    q_list: list[np.ndarray] = []
    a_list: list[np.ndarray] = []
    for path in files:
        with np.load(path) as data:
            q_list.append(np.asarray(data["qpos"], dtype=np.float64))
            a_list.append(np.asarray(data["action"], dtype=np.float64))
    q = np.concatenate(q_list, axis=0)
    a = np.concatenate(a_list, axis=0)
    return {
        "observation.state": {
            "mean": q.mean(axis=0).astype(np.float32),
            "std": np.clip(q.std(axis=0), 1e-2, None).astype(np.float32),
        },
        "action": {
            "mean": a.mean(axis=0).astype(np.float32),
            "std": np.clip(a.std(axis=0), 1e-2, None).astype(np.float32),
        },
    }


class CEIACTDataset(Dataset):
    """Samples (state, action_chunk) from CEI-aligned NPZ demos.

    LeRobot ACT requires either images or ``observation.environment_state``.
    Without cameras / point clouds we feed proprioception as both
    ``observation.state`` and ``observation.environment_state``.
    """

    def __init__(
        self,
        data_dir: str | Path,
        *,
        chunk_size: int = 100,
        stats: dict[str, dict[str, np.ndarray]] | None = None,
        normalize: bool = True,
    ) -> None:
        self.chunk_size = int(chunk_size)
        self.normalize = bool(normalize)
        self.files = list_cei_npz_files(data_dir)
        self.stats = stats if stats is not None else compute_dataset_stats(data_dir)

        self.episodes: list[dict[str, np.ndarray]] = []
        self.index: list[tuple[int, int]] = []
        for ei, path in enumerate(self.files):
            with np.load(path) as data:
                qpos = np.asarray(data["qpos"], dtype=np.float32)
                action = np.asarray(data["action"], dtype=np.float32)
            if qpos.shape[0] != action.shape[0]:
                raise ValueError(f"Length mismatch in {path}")
            if qpos.ndim != 2 or action.ndim != 2:
                raise ValueError(f"Expected (T, D) arrays in {path}")
            self.episodes.append({"qpos": qpos, "action": action})
            for t in range(qpos.shape[0]):
                self.index.append((ei, t))

        self.state_dim = int(self.episodes[0]["qpos"].shape[1])
        self.action_dim = int(self.episodes[0]["action"].shape[1])

    def __len__(self) -> int:
        return len(self.index)

    def _norm(self, key: str, x: np.ndarray) -> np.ndarray:
        if not self.normalize:
            return x
        mean = self.stats[key]["mean"]
        std = self.stats[key]["std"]
        return (x - mean) / std

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ei, t = self.index[idx]
        ep = self.episodes[ei]
        state = self._norm("observation.state", ep["qpos"][t])

        end = min(t + self.chunk_size, ep["action"].shape[0])
        chunk = ep["action"][t:end]
        pad_n = self.chunk_size - chunk.shape[0]
        if pad_n > 0:
            chunk = np.concatenate([chunk, np.repeat(chunk[-1:], pad_n, axis=0)], axis=0)
            is_pad = np.concatenate(
                [np.zeros(end - t, dtype=bool), np.ones(pad_n, dtype=bool)],
                axis=0,
            )
        else:
            is_pad = np.zeros(self.chunk_size, dtype=bool)

        action = self._norm("action", chunk.astype(np.float32))
        state_t = torch.from_numpy(state.astype(np.float32))
        return {
            "observation.state": state_t,
            # Satisfy LeRobot ACT (needs image or env_state); same proprioception.
            "observation.environment_state": state_t.clone(),
            "action": torch.from_numpy(action.astype(np.float32)),
            "action_is_pad": torch.from_numpy(is_pad),
        }
