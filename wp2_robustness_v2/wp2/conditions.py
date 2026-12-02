"""条件生成：按协议顺序施加扰动、测量实际强度、写出 nerfstudio 训练目录。

顺序：stride → blur → exposure → noise → pose → drift；每个种子、每种扰动用独立随机流。
只有训练帧被扰动；验证/测试帧始终是干净图像 + 真值位姿。
"""
import os
import shutil
import time
from pathlib import Path

import numpy as np

from . import protocol as P
from .common import (code_hash, fmt_level, imwrite_rgb, link_or_copy, now_iso, read_json, round_sig,
                     sha256_bytes, sha256_file, sha256_json, write_json)
from .degradations import add_noise, apply_gain, motion_blur, rms_dn
from .geometry import (ate, mean_gradient_dn, normalize_c2w, normalize_points, reprojection_error, rot_angle_deg,
                       rpe, so3_exp, so3_log)
from .pointcloud import PointAccumulator, write_ply


# ---------------- 条件命名 ----------------
def canon_spec(spec: dict) -> dict:
    """规范化：按施加顺序排列，stride 取整，其余保留 6 位有效数字。"""
    unknown = set(spec) - set(P.APPLY_ORDER)
    if unknown:
        raise ValueError(f"unknown disturbance kinds {sorted(unknown)}")
    return {k: (int(spec[k]) if k == "stride" else round_sig(float(spec[k]))) for k in P.APPLY_ORDER if k in spec}


def is_stochastic(spec) -> bool:
    return any(k in P.STOCHASTIC for k in spec)


def cond_id(spec, seed) -> str:
    """条件目录名。只有含随机扰动时才带种子（确定性扰动各种子共用同一输入）。"""
    spec = canon_spec(spec)
    if not spec:
        return "clean"
    base = "+".join(f"{k}_{fmt_level(k, v)}" for k, v in spec.items())
    return base + (f"_s{int(seed)}" if is_stochastic(spec) else "")


def rng_for(seed, kind):
    return np.random.default_rng([int(seed), P.KIND_CODE[kind], 2024])


def ceiling(kind, clean, rules):
    """搜索上限：stride 至少保留 2 个训练帧；blur 不超过一个源帧间隔。"""
    if kind == "stride":
        return max(len(clean.train_ids) - 1, 1)
    if kind == "blur":
        return clean.source_frame_interval
    return float(rules["ceilings"][kind])


def retained_train(clean, spec):
    k = spec.get("stride")
    return list(clean.train_ids[::int(k)]) if k else list(clean.train_ids)


# ---------------- 位姿扰动 ----------------
def apply_drift(poses, ids, scale_pct, yaw_deg_per_m, up):
    """锚定第一帧，积分带偏差的相对运动。

    每步位移乘 (1 + scale%)，并绕世界上方向 up 旋转累计偏航 ψ = β·s（s 为已行走路程）。
    """
    out = {ids[0]: poses[ids[0]].copy()}
    s_cum, psi_prev = 0.0, 0.0
    beta = np.radians(yaw_deg_per_m)
    for a, b in zip(ids[:-1], ids[1:]):
        d = poses[b][:3, 3] - poses[a][:3, 3]
        s_cum += float(np.linalg.norm(d))
        psi = beta * s_cum
        new = poses[b].copy()
        new[:3, 3] = out[a][:3, 3] + (1.0 + scale_pct / 100.0) * (so3_exp(up * 0.5 * (psi_prev + psi)) @ d)
        new[:3, :3] = so3_exp(up * psi) @ poses[b][:3, :3]
        out[b] = new
        psi_prev = psi
    return out


def corrupt_poses(clean, ids, spec, seed):
    """返回 (真值位姿, 输入位姿)，均为 {id: 4x4 OpenGL c2w}。"""
    gt = {f: clean.c2w(f) for f in ids}
    cur = {f: gt[f].copy() for f in ids}
    if "pose_rot" in spec:  # 每帧独立：绕相机中心旋转，旋转向量每轴 N(0, σ²)
        rng, s = rng_for(seed, "pose_rot"), np.radians(spec["pose_rot"])
        for f in ids:
            cur[f][:3, :3] = cur[f][:3, :3] @ so3_exp(rng.normal(0.0, s, 3))
    if "pose_trans" in spec:  # 每帧独立：中心平移每轴 N(0, σ²)
        rng, s = rng_for(seed, "pose_trans"), spec["pose_trans"] / 100.0
        for f in ids:
            cur[f][:3, 3] = cur[f][:3, 3] + rng.normal(0.0, s, 3)
    if "drift_scale" in spec or "drift_yaw" in spec:
        cur = apply_drift(cur, ids, spec.get("drift_scale", 0.0), spec.get("drift_yaw", 0.0),
                          np.asarray(clean.norm["up"], float))
    return gt, cur


# ---------------- 实测强度 ----------------
def path_length(C):
    d = np.linalg.norm(np.diff(C[:, :3, 3], axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def slope0(x, y) -> float:
    """过原点的最小二乘斜率。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    den = float(np.dot(x, x))
    return float(np.dot(x, y) / den) if den > 0 else float("nan")


def signed_yaw_series(E, G, up):
    """每帧绕 up 轴的有符号偏航误差 [deg]，按相邻增量累加（避免 ±180° 折返）。"""
    out, acc, prev = [], 0.0, None
    for e, g in zip(E, G):
        a = float(np.dot(so3_log(e[:3, :3] @ g[:3, :3].T), up))
        acc = a if prev is None else acc + ((a - prev + np.pi) % (2 * np.pi) - np.pi)
        prev = a
        out.append(acc)
    return np.degrees(np.array(out))


def _thin(x, y, n=200):
    idx = np.unique(np.linspace(0, len(x) - 1, min(n, len(x))).astype(int))
    return [[round_sig(float(x[i]), 5), round_sig(float(y[i]), 5)] for i in idx]


def pose_measures(clean, ids, gt, est, spec) -> dict:
    G = np.stack([gt[f] for f in ids])
    E = np.stack([est[f] for f in ids])
    rot = np.array([rot_angle_deg(E[i, :3, :3] @ G[i, :3, :3].T) for i in range(len(ids))])
    tr = np.linalg.norm(E[:, :3, 3] - G[:, :3, 3], axis=1) * 100
    m = {"rot_rms_deg": float(np.sqrt(np.mean(rot ** 2))), "rot_max_deg": float(rot.max()),
         "trans_rms_cm": float(np.sqrt(np.mean(tr ** 2))), "trans_max_cm": float(tr.max())}
    m["ate_cm"], m["ate_max_cm"] = ate(E, G)
    m["ate_unaligned_cm"], _ = ate(E, G, align=False)
    m["rpe_trans_cm"], m["rpe_rot_deg"] = rpe(E, G)
    sel = ids[::max(1, len(ids) // 60)]
    m["reproj_mean_px"], m["reproj_behind_frac"] = reprojection_error(
        clean.K, clean.w, [(clean.depth(f), gt[f], est[f]) for f in sel], step=16)
    if "drift_scale" in spec or "drift_yaw" in spec:
        s = path_length(G)
        m["path_length_m"] = float(s[-1])
        m["err_slope_cm_per_m"] = slope0(s, tr)
        m["err_vs_dist"] = _thin(s, tr)  # [路程 m, 位置误差 cm]
        if "drift_scale" in spec:
            dg, de = G[:, :3, 3] - G[0, :3, 3], E[:, :3, 3] - E[0, :3, 3]
            m["scale_error_pct"] = (float(np.sum(dg * de) / max(np.sum(dg * dg), 1e-12)) - 1.0) * 100
        if "drift_yaw" in spec:
            yaw = signed_yaw_series(E, G, np.asarray(clean.norm["up"], float))
            m["yaw_slope_deg_per_m"] = slope0(s, yaw)
            m["yaw_total_deg"] = float(yaw[-1])
            m["yaw_vs_dist"] = _thin(s, yaw)
    return m


def stride_measures(clean, kept, k) -> dict:
    C = np.stack([clean.c2w(f) for f in kept])
    d = np.linalg.norm(np.diff(C[:, :3, 3], axis=0), axis=1) * 100
    r = [rot_angle_deg(C[i, :3, :3].T @ C[i + 1, :3, :3]) for i in range(len(C) - 1)]
    return {"stride": int(k), "n_retained": len(kept), "retained_ids": list(kept),
            "sep_mean_cm": float(d.mean()) if len(d) else float("nan"),
            "sep_max_cm": float(d.max()) if len(d) else float("nan"),
            "rot_mean_deg": float(np.mean(r)) if r else float("nan")}


class ImageCorruptor:
    """逐帧施加 blur → exposure → noise，并累积统计（不把全部图像留在内存里）。"""

    def __init__(self, clean, ids, spec, seed):
        self.clean, self.spec = clean, spec
        self.z = rng_for(seed, "exposure").normal(0.0, spec["exposure"], len(ids)) if "exposure" in spec else None
        self.noise_rng = rng_for(seed, "noise") if "noise" in spec else None
        self.idx = {f: i for i, f in enumerate(ids)}
        self.disp, self.cov, self.srcv, self.nsamp = [], [], [], []
        self.gain_clip = self.noise_clip = 0
        self.nd_sum = self.nd_sq = 0.0
        self.n_ch = 0
        self.rms_sq = 0.0

    def __call__(self, f, img, depth):
        clean_img = img
        if "blur" in self.spec:
            img, st = motion_blur(img, depth, self.clean.K, self.clean.trajectory, self.clean.time(f), self.spec["blur"])
            self.disp.append(st["disp"][::7])
            self.cov.append(st["valid_warp_coverage"])
            self.srcv.append(st["source_depth_valid"])
            self.nsamp.append(st["n_samples"])
        if self.z is not None:
            img, c = apply_gain(img, 2.0 ** self.z[self.idx[f]])
            self.gain_clip += c
        if self.noise_rng is not None:
            out, c = add_noise(img, self.spec["noise"], self.noise_rng)
            d = out.astype(np.float64) - img.astype(np.float64)
            self.nd_sum += float(d.sum())
            self.nd_sq += float((d * d).sum())
            self.noise_clip += c
            img = out
        self.n_ch += img.size
        self.rms_sq += rms_dn(img, clean_img) ** 2 * img.size
        return img

    def measures(self) -> dict:
        m = {"image_rms_dn": float(np.sqrt(self.rms_sq / max(self.n_ch, 1)))}
        if "blur" in self.spec:
            D = np.concatenate(self.disp) if self.disp else np.zeros(1)
            m.update(blur_exposure_s=self.spec["blur"], blur_mean_px=float(D.mean()),
                     blur_p90_px=float(np.percentile(D, 90)), valid_warp_coverage=float(np.mean(self.cov)),
                     source_depth_valid=float(np.mean(self.srcv)), blur_samples_max=int(max(self.nsamp)))
        if self.z is not None:
            m.update(ev_spread=float(np.std(self.z)), gain_min=float(2.0 ** self.z.min()),
                     gain_max=float(2.0 ** self.z.max()), exposure_clip_frac=self.gain_clip / max(self.n_ch, 1))
        if self.noise_rng is not None:
            mu = self.nd_sum / max(self.n_ch, 1)
            m.update(noise_dn_std=float(np.sqrt(max(self.nd_sq / max(self.n_ch, 1) - mu * mu, 0.0))),
                     noise_clip_frac=self.noise_clip / max(self.n_ch, 1))
        return m


# ---------------- 生成条件目录 ----------------
def build_condition(clean, spec, seed, out_dir, rules) -> dict:
    """生成一个条件（两条臂共用）：扰动后的训练图像、输入位姿、sparse_pc.ply、transforms.json。

    先写到 <out>.building，完成后改名，中断不会留下半成品。已存在则直接返回记录。
    """
    spec = canon_spec(spec)
    out_dir = Path(out_dir)
    if (out_dir / "condition.json").exists():
        return read_json(out_dir / "condition.json")
    t0 = time.time()
    for k, v in spec.items():
        if v > ceiling(k, clean, rules) * (1 + 1e-9):
            raise ValueError(f"{k}={v} exceeds the configured ceiling {ceiling(k, clean, rules)}")
    kept = retained_train(clean, spec)
    if len(kept) < rules["min_train_frames"]:
        raise ValueError(f"only {len(kept)} training frames retained")
    tmp = out_dir.with_name(out_dir.name + ".building")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "images").mkdir(parents=True)

    gt, est = corrupt_poses(clean, kept, spec, seed)
    measures = stride_measures(clean, kept, spec.get("stride", 1))
    if any(k in spec for k in P.GEOMETRIC):
        measures.update(pose_measures(clean, kept, gt, est, spec))
    corrupt = ImageCorruptor(clean, kept, spec, seed) if any(k in spec for k in P.IMAGE) else None
    acc = PointAccumulator(clean.K, **rules["init"])
    img_hash = []
    for f in kept:
        dst = tmp / "images" / f"{f}.png"
        depth = clean.depth(f)
        img = clean.image(f)
        if corrupt is not None:
            img = corrupt(f, img, depth)
            imwrite_rgb(dst, img)
        else:
            link_or_copy(clean.image_path(f), dst)  # 图像未改动：硬链接
        acc.add(img, depth, est[f])  # 初始化：该条件的 RGB + 配准深度 + 实际输入位姿
        img_hash.append(sha256_file(dst))
    if corrupt is not None:
        measures.update(corrupt.measures())
    for f in clean.val_ids:  # 验证帧（干净）只用于 nerfstudio 的数据完整性；测试帧从不进入训练目录
        link_or_copy(clean.image_path(f), tmp / "images" / f"{f}.png")

    N = clean.norm
    train_n = {f: normalize_c2w(est[f], N) for f in kept}
    input_hash = sha256_json([kept, [np.round(train_n[f], 9).tolist() for f in kept], img_hash])
    pts, cols = acc.finish(seed=int(sha256_bytes(cond_id(spec, seed).encode())[:8], 16))
    write_ply(tmp / "sparse_pc.ply", normalize_points(pts, N), cols)

    K = clean.K
    frames = [{"file_path": f"images/{f}.png", "transform_matrix": train_n[f].tolist()} for f in kept]
    frames += [{"file_path": f"images/{f}.png", "transform_matrix": normalize_c2w(clean.c2w(f), N).tolist()}
               for f in clean.val_ids]
    val_names = [f"images/{f}.png" for f in clean.val_ids]
    meta = {
        # nerfstudio/gsplat 以像素角为原点：cx、cy 加 0.5（我们自己的计算用整数像素中心）
        "camera_model": "OPENCV", "fl_x": K[0, 0], "fl_y": K[1, 1], "cx": K[0, 2] + 0.5, "cy": K[1, 2] + 0.5,
        "w": clean.w, "h": clean.h, "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
        "frames": frames,
        "train_filenames": [f"images/{f}.png" for f in kept],
        "val_filenames": val_names,
        "test_filenames": val_names,  # nerfstudio 要求三份列表；真正的测试帧密封，不放进训练目录
        "ply_file_path": "sparse_pc.ply",
    }
    write_json(tmp / "transforms.json", meta)
    reproj_ceiling = rules["reproj_ceiling_frac"] * clean.w
    rec = {
        "cond_id": cond_id(spec, seed), "spec": spec, "seed": int(seed) if is_stochastic(spec) else None,
        "kinds": list(spec), "retained_ids": kept, "n_train": len(kept), "measures": measures,
        "beyond_reproj_ceiling": bool(measures.get("reproj_mean_px", 0) > reproj_ceiling),
        "input_hash": input_hash,
        "ply": {"points": int(len(pts)), "sha256": sha256_file(tmp / "sparse_pc.ply")},
        "split_sha256": clean.split_hash, "normalization_sha256": clean.norm_hash,
        "clean_root": str(clean.root), "code_hash": code_hash(), "created": now_iso(),
        "build_s": round(time.time() - t0, 2),
    }
    write_json(tmp / "condition.json", rec)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.replace(tmp, out_dir)
    return rec


# ---------------- 探测：可分辨起点 ----------------
def probe_frames(clean, n):
    ids = clean.train_ids
    idx = sorted(set(np.round(np.linspace(0, len(ids) - 1, n)).astype(int).tolist()))
    return [ids[i] for i in idx]


class Prober:
    """在 8 个训练帧上快速测量某强度的效果：图像类为 RMS 变化 [DN]，几何类为平均重投影 [px]。"""

    def __init__(self, clean, rules):
        self.clean, self.rules = clean, rules
        self.frames = probe_frames(clean, rules["probe"]["frames"])
        self.img = {f: clean.image(f) for f in self.frames}
        self.dep = {f: clean.depth(f) for f in self.frames}
        self.grad = float(np.mean([mean_gradient_dn(self.img[f]) for f in self.frames]))

    def measure(self, kind, level, seed=0) -> float:
        c = self.clean
        if kind in P.IMAGE:
            corrupt = ImageCorruptor(c, self.frames, {kind: level}, seed)
            for f in self.frames:
                corrupt(f, self.img[f], self.dep[f])
            return corrupt.measures()["image_rms_dn"]
        gt, est = corrupt_poses(c, c.train_ids, {kind: level}, seed)  # 漂移要沿整条训练轨迹积分
        return reprojection_error(c.K, c.w, [(self.dep[f], gt[f], est[f]) for f in self.frames], step=8)[0]

    def threshold(self, kind) -> float:
        dn = self.rules["probe"]["dn"]
        return dn if kind in P.IMAGE else dn / max(self.grad, 1e-6)

    def reproj_ok(self, kind, level) -> bool:
        if kind not in P.GEOMETRIC:
            return True
        return self.measure(kind, level) <= self.rules["reproj_ceiling_frac"] * self.clean.w

    def start(self, kind) -> dict:
        """从极小值开始翻倍，取第一个达到 0.5 DN（或 0.5 DN/梯度 px）的强度。"""
        r = self.rules
        if kind == "stride":
            return {"start": int(r["probe"]["stride_start"]), "method": "fixed start"}
        if kind in r.get("start", {}):
            return {"start": round_sig(float(r["start"][kind])), "method": "start override (--init)"}
        thr, ceil = self.threshold(kind), ceiling(kind, self.clean, r)
        x, prev, log = float(r["probe"]["base"][kind]), None, []
        for _ in range(80):
            lvl = round_sig(min(x, ceil))
            val = self.measure(kind, lvl)
            log.append({"level": lvl, "measure": val, "identical_to_previous": prev is not None and val == prev})
            if val >= thr or lvl >= ceil:
                return {"start": lvl, "threshold": thr, "measure": val, "unit": "DN" if kind in P.IMAGE else "px",
                        "mean_gradient_dn_per_px": self.grad, "probe_frames": self.frames, "ladder": log,
                        "method": "probe" if val >= thr else "probe hit ceiling before threshold"}
            prev, x = val, x * 2
        raise RuntimeError(f"probe for {kind} did not terminate")
