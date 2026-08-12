"""Convert CEI stage-1 NPZ episodes to a local LeRobotDataset (state + action only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cei.act.dataset import list_cei_npz_files


def npz_dir_to_lerobot(
    data_dir: str | Path,
    output_dir: str | Path,
    *,
    repo_id: str = "local/cei_act",
    fps: int = 10,
    task: str = "cei_cross_embodiment",
    robot_type: str = "xarm7_g2",
) -> Path:
    """Write a LeRobot v3 dataset under ``output_dir`` from ``cei_*.npz``.

    Features (no cameras / point cloud):
      - observation.state
      - observation.environment_state  (same as state; required by ACT without images)
      - action
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    files = list_cei_npz_files(data_dir)
    with np.load(files[0]) as data:
        state_dim = int(np.asarray(data["qpos"]).shape[1])
        action_dim = int(np.asarray(data["action"]).shape[1])

    out = Path(output_dir)
    if out.exists():
        raise FileExistsError(f"Output dir already exists (LeRobot requires a new path): {out}")
    out.parent.mkdir(parents=True, exist_ok=True)

    joint_names = [f"joint_{i}" for i in range(state_dim)]
    action_names = [f"action_{i}" for i in range(action_dim)]
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": joint_names,
        },
        "observation.environment_state": {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": joint_names,
        },
        "action": {
            "dtype": "float32",
            "shape": (action_dim,),
            "names": action_names,
        },
    }

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=int(fps),
        robot_type=robot_type,
        root=out,
        use_videos=False,
        features=features,
    )

    for path in files:
        with np.load(path) as data:
            qpos = np.asarray(data["qpos"], dtype=np.float32)
            action = np.asarray(data["action"], dtype=np.float32)
        if qpos.shape[0] != action.shape[0]:
            raise ValueError(f"Length mismatch in {path}")
        for t in range(qpos.shape[0]):
            dataset.add_frame(
                {
                    "observation.state": qpos[t],
                    "observation.environment_state": qpos[t].copy(),
                    "action": action[t],
                    "task": task,
                }
            )
        dataset.save_episode()

    dataset.finalize()
    return out
