"""训练/评估后端。

ns  ：Nerfstudio splatfacto（子进程 wp2.ns_train → wp2.ns_eval），日志 log_train.txt / log_eval.txt。
sim ：模拟分数，只用于自检与演示（不训练，输出文件格式与 ns 相同）。
"""
import hashlib
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from . import protocol as P
from .common import imwrite_rgb, imwrite_u16, python_exe, read_json, sha256_file, subprocess_env, write_json
from .geometry import denormalize_c2w

TRAIN_CATEGORY = {40: "oom", 41: "divergence", 42: "data_loading"}
EVAL_CATEGORY = {3: "mismatch", 40: "oom", 41: "divergence"}


class Backend:
    name = "?"

    def __init__(self, rules, clean):
        self.rules, self.clean = rules, clean
        self.procs = set()
        self.lock = threading.Lock()

    def check_env(self):
        return []

    def terminate_all(self):
        with self.lock:
            for p in list(self.procs):
                try:
                    p.terminate()
                except Exception:
                    pass


class NSBackend(Backend):
    name = "ns"

    def check_env(self):
        problems = []
        try:
            import torch
            if not torch.cuda.is_available():
                problems.append("torch.cuda.is_available() is False")
        except Exception as e:
            problems.append(f"import torch failed: {e!r}")
        for mod in ("nerfstudio", "gsplat", "cv2", "open3d"):
            try:
                __import__(mod)
            except Exception as e:
                problems.append(f"import {mod} failed: {e!r}")
        return problems

    def _call(self, cmd, log_path):
        with open(log_path, "w", encoding="utf-8") as logf:
            logf.write("$ " + " ".join(str(c) for c in cmd) + "\n")
            logf.flush()
            p = subprocess.Popen([str(c) for c in cmd], stdout=logf, stderr=subprocess.STDOUT, env=subprocess_env())
            with self.lock:
                self.procs.add(p)
            try:
                return p.wait()
            finally:
                with self.lock:
                    self.procs.discard(p)

    def run(self, run_dir: Path, cond_dir: Path, seed: int, arm: str) -> dict:
        r = self.rules
        res = {"backend": "ns"}
        t0 = time.time()
        rc = self._call([python_exe(), "-m", "wp2.ns_train", "--data", cond_dir, "--out", run_dir / "ns",
                         "--seed", seed, "--camera_opt", r["arms"][arm], "--iters", r["ns"]["iterations"],
                         "--result", run_dir / "train_result.json"], run_dir / "log_train.txt")
        tr = read_json(run_dir / "train_result.json") if (run_dir / "train_result.json").exists() else {}
        res.update({k: tr.get(k) for k in ("train_time_s", "gpu_peak_mb", "gpu_total_mb", "gpu_name", "n_gaussians",
                                           "checkpoint", "checkpoint_sha256", "bytes", "bytes_before", "ns_args")})
        res["train_wall_s"] = time.time() - t0
        if rc != 0:
            return dict(res, status="failed", stage="train", exit=rc, category=TRAIN_CATEGORY.get(rc, "error"),
                        message=tr.get("error", f"ns_train exit {rc}"))
        t1 = time.time()
        rc = self._call([python_exe(), "-m", "wp2.ns_eval", "--run_dir", run_dir, "--data", cond_dir,
                         "--clean", self.clean.root, "--result", run_dir / "metrics.json",
                         "--sealed", run_dir / "sealed", "--min_acc", r["eval"]["min_accumulation"]],
                        run_dir / "log_eval.txt")
        res["eval_time_s"] = time.time() - t1
        if rc != 0:
            msg = read_json(run_dir / "metrics.json").get("error") if (run_dir / "metrics.json").exists() else None
            return dict(res, status="failed", stage="eval", exit=rc, category=EVAL_CATEGORY.get(rc, "error"),
                        message=msg or f"ns_eval exit {rc}")
        return dict(res, status="ok")


# ---------------- 模拟后端 ----------------
SIM_TOL = {"noise": 8.0, "exposure": 0.5, "blur": 1.5, "pose_rot": 0.3, "pose_trans": 0.6,
           "drift_scale": 1.0, "drift_yaw": 0.5, "stride": 7.0}


def _u(*parts) -> float:
    """由字符串决定的 [0,1) 伪随机数（可复现）。"""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "little") / 2 ** 64


class SimBackend(Backend):
    """模拟分数：SSIM 随实测强度平滑下降（每个视角敏感度不同）+ 种子噪声。不代表真实结果。"""
    name = "sim"

    def _x(self, cond, arm):
        x2, geo = 0.0, 0.0
        for k in cond["spec"]:
            m = cond["measures"]
            v = m["stride"] - 1 if k == "stride" else m.get(P.MEASURE[k][0], 0.0)
            tol = SIM_TOL[k] * (4.0 if arm == "refine" and k in P.GEOMETRIC else 1.0)
            x2 += (abs(v) / tol) ** 2
            if k in P.GEOMETRIC:
                geo += (abs(v) / tol) ** 2
        return np.sqrt(x2), np.sqrt(geo)

    def _views(self, ids, cond, arm, seed, x, geo):
        views = []
        for f in ids:
            base = 0.78 + 0.12 * _u("base", f) - (0.002 if arm == "refine" else 0.0)
            w = 0.6 + 0.8 * _u("sens", f)
            drop = 0.3 * w * x ** 6 / (1 + x ** 6)
            rng = np.random.default_rng(int(_u("eps", arm, cond["cond_id"], seed, f) * 2 ** 32))
            ssim = float(np.clip(base - drop + rng.normal(0, 0.003), 0, 1))
            g = 0.3 * w * geo ** 6 / (1 + geo ** 6)
            rec = {"id": f, "ssim": ssim, "psnr": 28.0 - 40 * (base - ssim), "lpips": 0.15 + 0.9 * (base - ssim),
                   "depth_absrel": 0.04 + 0.5 * g, "depth_mae": 0.06 + 0.8 * g, "depth_rmse": 0.09 + 1.1 * g,
                   "depth_coverage": 0.95 - 0.5 * g, "depth_ratio_median": 1.0 + 0.2 * g, "rgb_shift_px": 0.2 + 5 * g}
            rec["unaligned"] = {k: (v - 0.5 * g * 0.1 if k == "ssim" else v) for k, v in rec.items() if k != "id"}
            views.append(rec)
        keys = ["ssim", "psnr", "lpips", "depth_mae", "depth_rmse", "depth_absrel", "depth_coverage",
                "depth_ratio_median", "rgb_shift_px"]
        mean = {k: float(np.mean([v[k] for v in views])) for k in keys}
        mean_u = {k: float(np.mean([v["unaligned"][k] for v in views])) for k in keys[:-1]}
        return views, mean, mean_u, float(np.mean([0.3 * (0.6 + 0.8 * _u("sens", f)) for f in ids]) * x ** 6 / (1 + x ** 6))

    def _renders(self, out_dir, prefix, ids, drop):
        import cv2
        for f in ids:
            img = self.clean.image(f)
            k = 2 * int(1 + 20 * drop) + 1
            imwrite_rgb(out_dir / f"{prefix}_{f}_rgb.png", cv2.GaussianBlur(img, (k, k), 0))
            d = self.clean.depth(f) * (1 + 0.3 * drop)
            imwrite_u16(out_dir / f"{prefix}_{f}_depth.png", np.clip(d * 1000, 0, 65535))

    def run(self, run_dir: Path, cond_dir: Path, seed: int, arm: str) -> dict:
        t0 = time.time()
        cond = read_json(cond_dir / "condition.json")
        meta = read_json(cond_dir / "transforms.json")
        x, geo = self._x(cond, arm)
        c = self.clean
        # 训练相机：输入位姿（条件里的归一化位姿换回公制）；优化臂把中心向真值拉回 75%
        names = [Path(fr["file_path"]).stem for fr in meta["frames"] if fr["file_path"] in set(meta["train_filenames"])]
        m_in = denormalize_c2w(np.array([fr["transform_matrix"] for fr in meta["frames"]
                                         if fr["file_path"] in set(meta["train_filenames"])]), c.norm)
        gt = np.stack([c.c2w(f) for f in names])
        ref = m_in.copy()
        if arm == "refine":
            ref[:, :3, 3] = gt[:, :3, 3] + 0.25 * (m_in[:, :3, 3] - gt[:, :3, 3])
        from .geometry import ate, rpe
        poses = {"camera_optimizer": P.ARMS[arm], "alignment": {"method": "sim", "angle_deg": 0.0, "trans_m": 0.0},
                 "ate_before_cm": ate(m_in, gt)[0], "ate_after_cm": ate(ref, gt)[0],
                 "ate_before_unaligned_cm": ate(m_in, gt, False)[0], "ate_after_unaligned_cm": ate(ref, gt, False)[0]}
        poses["rpe_trans_before_cm"], poses["rpe_rot_before_deg"] = rpe(m_in, gt)
        poses["rpe_trans_after_cm"], poses["rpe_rot_after_deg"] = rpe(ref, gt)
        write_json(run_dir / "poses.json", {"ids": names, "gt": gt[:, :3, 3], "input": m_in[:, :3, 3],
                                            "refined_aligned": ref[:, :3, 3], "alignment": np.eye(4)})
        val, vmean, vmean_u, vdrop = self._views(c.val_ids, cond, arm, seed, x, geo)
        test, tmean, tmean_u, tdrop = self._views(c.test_ids, cond, arm, seed, x, geo)
        self._renders(run_dir / "renders", "val", c.views["val"], vdrop)
        self._renders(run_dir / "sealed" / "renders", "test", c.views["test"], tdrop)
        ckpt = run_dir / "ns" / "wp2" / "splatfacto" / "run" / "nerfstudio_models" / "step-000029999.ckpt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_bytes(f"sim checkpoint {cond['cond_id']} {arm} {seed}".encode())
        checks = {"data_folder": True, "dataparser_identity": True, "ply_match": True, "normalization": True,
                  "ply_points_file": cond["ply"]["points"], "ply_points_loaded": cond["ply"]["points"]}
        common = {"run_dir": str(run_dir), "checks": checks, "poses": poses, "step": 29999, "simulated": True,
                  "n_gaussians": int(100000 * (1 - min(0.9, x / 3))), "checkpoint": str(ckpt)}
        write_json(run_dir / "sealed" / "test_metrics.json",
                   dict(common, split="test", views=test, mean=tmean, mean_unaligned=tmean_u, ok=True))
        write_json(run_dir / "metrics.json",
                   dict(common, split="val", views=val, mean=vmean, mean_unaligned=vmean_u, ok=True))
        for name in ("log_train.txt", "log_eval.txt"):
            (run_dir / name).write_text(f"simulated backend: no training ({cond['cond_id']}, {arm}, seed {seed})\n",
                                        encoding="utf-8")
        return {"backend": "sim", "status": "ok", "train_time_s": time.time() - t0, "eval_time_s": 0.0,
                "gpu_peak_mb": None, "gpu_total_mb": None, "gpu_name": "simulated", "n_gaussians": common["n_gaussians"],
                "checkpoint": str(ckpt), "checkpoint_sha256": sha256_file(ckpt), "bytes": ckpt.stat().st_size}


def make_backend(name, rules, clean):
    return {"ns": NSBackend, "sim": SimBackend}[name](rules, clean)
