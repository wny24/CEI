"""Sample surface points and normals from URDF link meshes."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import trimesh


def _resolve_mesh_path(urdf_path: Path, filename: str) -> Path:
    raw = filename.replace("package://", "")
    candidate = (urdf_path.parent / raw).resolve()
    if candidate.exists():
        return candidate
    # fallback: search under assets/robots
    name = Path(raw).name
    for hit in urdf_path.parent.parent.rglob(name):
        return hit.resolve()
    raise FileNotFoundError(f"Mesh not found for {filename} (urdf={urdf_path})")


def _load_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Unsupported mesh type from {path}: {type(mesh)}")
    return mesh


def sample_link_points_normals(
    urdf_path: str | Path,
    link_names: Iterable[str],
    *,
    points_per_link: int = 32,
    seed: int = 0,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Sample local-frame points/normals for selected links.

    Returns mapping link_name -> (points[N,3], normals[N,3]) as float32 tensors.
    """
    urdf_path = Path(urdf_path).resolve()
    root = ET.parse(urdf_path).getroot()
    wanted = set(link_names)
    rng = np.random.default_rng(seed)
    out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    for link in root.findall("link"):
        name = link.get("name")
        if name not in wanted:
            continue
        pts_list: list[np.ndarray] = []
        nrm_list: list[np.ndarray] = []
        for visual in link.findall("visual"):
            geom = visual.find("geometry")
            if geom is None:
                continue
            mesh_node = geom.find("mesh")
            if mesh_node is None or mesh_node.get("filename") is None:
                continue
            mesh_path = _resolve_mesh_path(urdf_path, mesh_node.get("filename"))
            mesh = _load_mesh(mesh_path)
            if mesh.faces is None or len(mesh.faces) == 0:
                continue
            # optional visual origin
            origin = visual.find("origin")
            T = np.eye(4)
            if origin is not None:
                xyz = [float(x) for x in (origin.get("xyz") or "0 0 0").split()]
                rpy = [float(x) for x in (origin.get("rpy") or "0 0 0").split()]
                T[:3, 3] = xyz
                # RPY -> rotation
                roll, pitch, yaw = rpy
                cr, sr = np.cos(roll), np.sin(roll)
                cp, sp = np.cos(pitch), np.sin(pitch)
                cy, sy = np.cos(yaw), np.sin(yaw)
                T[:3, :3] = np.array(
                    [
                        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                        [-sp, cp * sr, cp * cr],
                    ]
                )
            mesh = mesh.copy()
            mesh.apply_transform(T)

            n = max(1, int(points_per_link))
            points, face_idx = trimesh.sample.sample_surface(mesh, n, seed=int(rng.integers(0, 1_000_000)))
            normals = mesh.face_normals[face_idx]
            norms = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8
            normals = normals / norms
            pts_list.append(points.astype(np.float32))
            nrm_list.append(normals.astype(np.float32))

        if not pts_list:
            # fallback: single origin point with +z normal
            pts = np.zeros((1, 3), dtype=np.float32)
            nrm = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
        else:
            pts = np.concatenate(pts_list, axis=0)[:points_per_link]
            nrm = np.concatenate(nrm_list, axis=0)[:points_per_link]
        out[name] = (torch.from_numpy(pts), torch.from_numpy(nrm))

    missing = wanted - set(out)
    if missing:
        raise KeyError(f"Links missing visual meshes in {urdf_path}: {sorted(missing)}")
    return out


def farthest_point_sampling(points: np.ndarray, n_samples: int) -> np.ndarray:
    """Naive FPS on (N,3) -> (n_samples,3)."""
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must be (N,3), got {points.shape}")
    n = points.shape[0]
    if n == 0:
        return np.zeros((n_samples, 3), dtype=np.float32)
    if n <= n_samples:
        reps = int(np.ceil(n_samples / n))
        tiled = np.tile(points, (reps, 1))[:n_samples]
        return tiled

    selected = np.zeros(n_samples, dtype=np.int64)
    selected[0] = 0
    dists = np.full(n, np.inf, dtype=np.float64)
    for i in range(1, n_samples):
        last = points[selected[i - 1]]
        d = np.sum((points - last) ** 2, axis=1)
        dists = np.minimum(dists, d)
        selected[i] = int(np.argmax(dists))
    return points[selected]
