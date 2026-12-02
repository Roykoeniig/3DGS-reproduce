"""干净数据集（nerfstudio 格式 + WP2 附加信息）的读取、冻结划分与校验。

目录结构（convert_tum.py / make_demo.py 生成）：
  transforms.json   帧列表：file_path、depth_file_path、transform_matrix（OpenGL c2w，米）、timestamp、frame_id
  images/  depth/   RGB 8 位 PNG；深度 uint16 PNG（毫米，0=无效，已配准到 RGB）
  trajectory.json   约 100 Hz 的真值轨迹（运动模糊用）
冻结后新增：split.json、views.json、normalization.json、split.lock.json
"""
from functools import cached_property
from pathlib import Path

import numpy as np

from . import protocol as P
from .common import code_hash, imread_rgb, imread_u16, now_iso, read_json, sha256_file, sha256_json, write_json
from .geometry import Trajectory, fixed_normalization

FROZEN_FILES = ["split.json", "views.json", "normalization.json"]


class CleanData:
    def __init__(self, root):
        self.root = Path(root).resolve()
        if not (self.root / "transforms.json").exists():
            raise FileNotFoundError(f"no transforms.json in {self.root}")
        self.meta = read_json(self.root / "transforms.json")
        m = self.meta
        self.w, self.h = int(m["w"]), int(m["h"])
        # 我们自己的计算用 OpenCV 内参（像素中心在整数坐标）
        self.K = np.array([[m["fl_x"], 0, m["cx"]], [0, m["fl_y"], m["cy"]], [0, 0, 1.0]], float)
        frames = sorted(m["frames"], key=lambda f: (float(f["timestamp"]), f["file_path"]))
        self.ids = [f["frame_id"] for f in frames]
        self.frames = {f["frame_id"]: f for f in frames}
        self.wp2 = m.get("wp2", {})
        self.depth_scale = float(self.wp2.get("depth_scale_m", 0.001))

    # ---- 单帧数据 ----
    def c2w(self, fid) -> np.ndarray:
        return np.array(self.frames[fid]["transform_matrix"], float)

    def time(self, fid) -> float:
        return float(self.frames[fid]["timestamp"])

    def image_path(self, fid) -> Path:
        return self.root / self.frames[fid]["file_path"]

    def depth_path(self, fid) -> Path:
        return self.root / self.frames[fid]["depth_file_path"]

    def image(self, fid) -> np.ndarray:
        return imread_rgb(self.image_path(fid))

    def depth(self, fid) -> np.ndarray:
        """公制深度 [m]，无效为 0。"""
        return imread_u16(self.depth_path(fid)).astype(np.float32) * self.depth_scale

    @cached_property
    def trajectory(self) -> Trajectory:
        tr = read_json(self.root / self.wp2.get("trajectory_file", "trajectory.json"))
        a = np.asarray(tr["samples"], float)  # 每行 t, tx, ty, tz, qx, qy, qz, qw（OpenGL c2w）
        return Trajectory(a[:, 0], a[:, 4:8], a[:, 1:4])

    @property
    def source_frame_interval(self) -> float:
        return float(self.wp2["source_frame_interval_s"])

    # ---- 冻结信息 ----
    def _frozen(self, name):
        p = self.root / name
        if not p.exists():
            raise RuntimeError(f"{self.root} is not frozen (missing {name}); run scripts/freeze_split.py")
        return read_json(p)

    @cached_property
    def split(self) -> dict:
        return self._frozen("split.json")

    @property
    def train_ids(self):
        return list(self.split["train"])

    @property
    def val_ids(self):
        return list(self.split["val"])

    @property
    def test_ids(self):
        return list(self.split["test"])

    @cached_property
    def views(self) -> dict:
        return self._frozen("views.json")

    @cached_property
    def norm(self) -> dict:
        return self._frozen("normalization.json")

    @cached_property
    def lock(self) -> dict:
        return self._frozen("split.lock.json")

    @property
    def split_hash(self) -> str:
        return self.lock["split_sha256"]

    @property
    def norm_hash(self) -> str:
        return self.lock["normalization_sha256"]


def make_split(ids):
    """按时间编号：i%8==0 验证，i%8==4 最终测试，其余训练。"""
    val = [f for i, f in enumerate(ids) if i % P.SPLIT_MOD == P.VAL_RESIDUE]
    test = [f for i, f in enumerate(ids) if i % P.SPLIT_MOD == P.TEST_RESIDUE]
    train = [f for i, f in enumerate(ids) if i % P.SPLIT_MOD not in (P.VAL_RESIDUE, P.TEST_RESIDUE)]
    return train, val, test


def rep_views(lst, n=P.N_REP_VIEWS):
    """在时间上均匀取 n 个代表视角（位于 1/6、1/2、5/6 处）。"""
    if len(lst) <= n:
        return list(lst)
    return [lst[int((2 * j + 1) * len(lst) / (2 * n))] for j in range(n)]


def data_hash(d: CleanData) -> str:
    """干净数据指纹：帧 id、时间戳、位姿，以及每个图像/深度/轨迹文件的哈希。"""
    items = []
    for f in d.ids:
        fr = d.frames[f]
        items.append([f, fr["timestamp"], fr["transform_matrix"],
                      sha256_file(d.image_path(f)), sha256_file(d.depth_path(f))])
    traj = d.root / d.wp2.get("trajectory_file", "trajectory.json")
    items.append(["trajectory", sha256_file(traj) if traj.exists() else None])
    items.append(["intrinsics", [d.meta[k] for k in ("fl_x", "fl_y", "cx", "cy", "w", "h")]])
    return sha256_json(items)


def freeze(root, force=False) -> dict:
    """冻结并哈希互不相交的划分（在任何扰动之前），同时固定代表视角与归一化。"""
    d = CleanData(root)
    lock_path = d.root / "split.lock.json"
    if lock_path.exists() and not force:
        raise RuntimeError(f"{lock_path} exists: split already frozen")
    train, val, test = make_split(d.ids)
    if len(train) < 2 or not val or not test:
        raise RuntimeError(f"too few frames to split: train {len(train)} val {len(val)} test {len(test)}")
    split = {
        "rule": "frames sorted by timestamp, index i: i%8==0 -> val, i%8==4 -> test, else train",
        "train": train, "val": val, "test": test,
        "counts": {"train": len(train), "val": len(val), "test": len(test)},
    }
    views = {"val": rep_views(val), "test": rep_views(test),
             "rule": "3 views per held-out split at 1/6, 1/2, 5/6 of the time-ordered list"}
    norm = fixed_normalization(np.stack([d.c2w(f) for f in train]))
    write_json(d.root / "split.json", split)
    write_json(d.root / "views.json", views)
    write_json(d.root / "normalization.json", norm)
    lock = {
        "protocol": P.PROTOCOL,
        "split_sha256": sha256_file(d.root / "split.json"),
        "views_sha256": sha256_file(d.root / "views.json"),
        "normalization_sha256": sha256_file(d.root / "normalization.json"),
        "data_sha256": data_hash(d),
        "counts": split["counts"],
        "created": now_iso(),
        "code_hash": code_hash(),
    }
    write_json(lock_path, lock)
    return lock


def check_frozen(root):
    """校验冻结文件与数据未被改动、划分互斥且符合规则。返回 (ok, 信息, 问题列表)。"""
    d = CleanData(root)
    problems = []
    lock_path = d.root / "split.lock.json"
    if not lock_path.exists():
        return False, {}, [f"missing {lock_path}"]
    lock = read_json(lock_path)
    for name, key in [("split.json", "split_sha256"), ("views.json", "views_sha256"),
                      ("normalization.json", "normalization_sha256")]:
        p = d.root / name
        if not p.exists():
            problems.append(f"missing {name}")
        elif sha256_file(p) != lock.get(key):
            problems.append(f"{name} hash differs from split.lock.json")
    if data_hash(d) != lock.get("data_sha256"):
        problems.append("clean images/depth/poses changed after freezing")
    if not problems:
        s = d.split
        tr, va, te = make_split(d.ids)
        if (tr, va, te) != (s["train"], s["val"], s["test"]):
            problems.append("split does not follow the i%8 rule")
        if set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te):
            problems.append("split lists overlap")
        for k in ("val", "test"):
            if not set(d.views[k]) <= set(s[k]):
                problems.append(f"representative {k} views not in the {k} split")
    info = {"counts": lock.get("counts"), "split_sha256": lock.get("split_sha256"),
            "data_sha256": lock.get("data_sha256"), "views": d.views if not problems else None}
    return not problems, info, problems
