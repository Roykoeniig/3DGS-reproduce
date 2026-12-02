"""初始化点云 sparse_pc.ply：只用该条件保留的训练 RGB、配准深度和实际输入位姿。"""
from pathlib import Path

import numpy as np

from .geometry import backproject


class PointAccumulator:
    """逐帧累积反投影点（每 4 像素取样、深度 ≤ 5 m），最后做体素平均与数量上限。"""

    def __init__(self, K, pixel_step=4, voxel_m=0.01, max_points=200000, max_depth_m=5.0, **_):
        self.K, self.step, self.voxel, self.max_points, self.max_depth = K, pixel_step, voxel_m, max_points, max_depth_m
        self.pts, self.cols = [], []

    def add(self, rgb, depth, c2w):
        X, u, v = backproject(depth, self.K, c2w, self.step, self.max_depth)
        if len(X):
            self.pts.append(X)
            self.cols.append(rgb[v.astype(int), u.astype(int)].astype(np.float64))

    def finish(self, seed=0):
        return voxel_average(self.pts, self.cols, self.voxel, self.max_points, seed)


def build_init_points(frames, K, pixel_step=4, voxel_m=0.01, max_points=200000, max_depth_m=5.0, seed=0):
    """frames: [(rgb_u8, depth_m, c2w_input), ...] → (点 (N,3) 米, 颜色 (N,3) uint8)。"""
    acc = PointAccumulator(K, pixel_step, voxel_m, max_points, max_depth_m)
    for rgb, depth, c2w in frames:
        acc.add(rgb, depth, c2w)
    return acc.finish(seed)


def voxel_average(pts, cols, voxel_m, max_points, seed):
    """1 cm 体素内取平均；超过上限时随机保留（固定种子，可复现）。"""
    if not pts:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
    X = np.concatenate(pts)
    C = np.concatenate(cols)
    key = np.floor(X / voxel_m).astype(np.int64)
    key -= key.min(0)
    span = key.max(0) + 1
    flat = (key[:, 0] * span[1] + key[:, 1]) * span[2] + key[:, 2]
    uniq, inv = np.unique(flat, return_inverse=True)
    inv = inv.ravel()
    cnt = np.bincount(inv).astype(np.float64)
    P = np.stack([np.bincount(inv, X[:, i]) / cnt for i in range(3)], 1)
    Q = np.stack([np.bincount(inv, C[:, i]) / cnt for i in range(3)], 1)
    if len(P) > max_points:
        keep = np.sort(np.random.default_rng(seed).choice(len(P), max_points, replace=False))
        P, Q = P[keep], Q[keep]
    return P.astype(np.float32), np.clip(np.round(Q), 0, 255).astype(np.uint8)


def write_ply(path, pts, cols):
    """二进制小端 PLY：x y z float32 + red green blue uchar（open3d 可读）。"""
    pts = np.asarray(pts, np.float32)
    cols = np.asarray(cols, np.uint8)
    rec = np.empty(len(pts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                     ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec["red"], rec["green"], rec["blue"] = cols[:, 0], cols[:, 1], cols[:, 2]
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(pts)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(rec.tobytes())


def read_ply(path):
    """读取 write_ply 写出的文件。"""
    with open(path, "rb") as f:
        data = f.read()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode("ascii").splitlines()
    n = next(int(line.split()[-1]) for line in header if line.startswith("element vertex"))
    rec = np.frombuffer(data[end:], dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                           ("red", "u1"), ("green", "u1"), ("blue", "u1")], count=n)
    pts = np.stack([rec["x"], rec["y"], rec["z"]], 1)
    cols = np.stack([rec["red"], rec["green"], rec["blue"]], 1)
    return pts, cols
