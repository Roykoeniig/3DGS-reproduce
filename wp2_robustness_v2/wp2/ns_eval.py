"""子进程入口：评估一个训练好的 splatfacto 模型。

1. 核对加载的数据目录、点云数量与变换后的坐标（不符 → 退出码 3）。
2. 训练相机：输入位姿与（SO3xR3 时）优化后位姿，换回公制后计算 ATE/RPE。
3. 用训练相机做刚体对齐（SE(3)，保持公制尺度），在干净留出视角上渲染并打分；未对齐分数一并保存。
4. 验证集 → metrics.json；测试集 → sealed/（报告在清单锁定前不打开）。
退出码：0 成功；3 数据/点云不符；40 显存不足；41 数值异常；1 其他错误。
"""
import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np

EXIT_MISMATCH, EXIT_OOM, EXIT_DIVERGED = 3, 40, 41


def phase_shift(gt, pred) -> float:
    """相位相关估计渲染与真值的整体平移 [px]（坐标约定错误时会很大）。"""
    import cv2
    g = cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY).astype(np.float32)
    p = cv2.cvtColor(pred, cv2.COLOR_RGB2GRAY).astype(np.float32)
    win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(g, p, win)
    return float(np.hypot(dx, dy))


def depth_metrics(pred_m, acc, gt_m, min_acc) -> dict:
    """参考像素：真值深度有限且 > 0；支持像素：另有有限预测深度且累积不透明度 ≥ 0.5。"""
    ref = np.isfinite(gt_m) & (gt_m > 0)
    sup = ref & np.isfinite(pred_m) & (pred_m > 0) & (acc >= min_acc)
    n_ref, n_sup = int(ref.sum()), int(sup.sum())
    out = {"depth_coverage": n_sup / n_ref if n_ref else float("nan")}
    if n_sup:
        p, g = pred_m[sup].astype(np.float64), gt_m[sup].astype(np.float64)
        e = p - g
        out.update(depth_mae=float(np.abs(e).mean()), depth_rmse=float(np.sqrt((e * e).mean())),
                   depth_absrel=float((np.abs(e) / g).mean()), depth_ratio_median=float(np.median(p / g)))
    else:
        out.update(depth_mae=float("nan"), depth_rmse=float("nan"), depth_absrel=float("nan"),
                   depth_ratio_median=float("nan"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--data", required=True, help="condition folder used for training")
    ap.add_argument("--clean", required=True)
    ap.add_argument("--result", required=True)
    ap.add_argument("--sealed", required=True)
    ap.add_argument("--min_acc", type=float, default=0.5)
    a = ap.parse_args(argv)

    from .common import imwrite_rgb, imwrite_u16, read_json, write_json
    from .dataset import CleanData
    from .geometry import align_se3, ate, denormalize_c2w, normalize_c2w, rpe
    from .pointcloud import read_ply

    run_dir, data_dir = Path(a.run_dir).resolve(), Path(a.data).resolve()
    out = {"run_dir": str(run_dir), "checks": {}, "ok": False}

    def fail(code, msg):
        out["error"] = msg
        write_json(a.result, out)
        print("EVAL ERROR: " + msg, flush=True)
        sys.exit(code)

    import torch
    from nerfstudio.cameras.cameras import Cameras, CameraType
    from nerfstudio.utils.eval_utils import eval_setup

    clean = CleanData(a.clean)
    cond = read_json(data_dir / "condition.json")
    meta = read_json(data_dir / "transforms.json")
    cfgs = sorted((run_dir / "ns").rglob("config.yml"))
    if not cfgs:
        fail(1, "no nerfstudio config.yml under run_dir/ns")
    t0 = time.time()
    try:
        config, pipeline, ckpt, step = eval_setup(cfgs[-1], test_mode="inference")
    except Exception as e:
        traceback.print_exc()
        fail(EXIT_OOM if "out of memory" in str(e).lower() else 1, f"eval_setup failed: {e!r}")
    model = pipeline.model
    dpo = pipeline.datamanager.train_dataparser_outputs

    # ---- 1. 核对数据目录与初始化点云 ----
    loaded_dir = Path(str(config.pipeline.datamanager.data)).resolve()
    T = dpo.dataparser_transform.cpu().numpy()
    s_dp = float(dpo.dataparser_scale)
    pts, _ = read_ply(data_dir / "sparse_pc.ply")
    xyz = dpo.metadata.get("points3D_xyz")
    xyz = None if xyz is None else xyz.cpu().numpy()
    chk = {
        "data_folder": loaded_dir == data_dir,
        "dataparser_identity": bool(np.abs(T - np.eye(4)[:3]).max() < 1e-6 and abs(s_dp - 1.0) < 1e-6),
        "ply_points_file": int(len(pts)), "ply_points_loaded": None if xyz is None else int(len(xyz)),
        "ply_max_abs_diff": None, "normalization": cond.get("normalization_sha256") == clean.norm_hash,
    }
    if xyz is not None and len(xyz) == len(pts):
        chk["ply_max_abs_diff"] = float(np.abs(xyz - pts).max()) if len(pts) else 0.0
    chk["ply_match"] = xyz is not None and len(xyz) == len(pts) and chk["ply_max_abs_diff"] is not None \
        and chk["ply_max_abs_diff"] < 1e-4
    out["checks"] = chk
    bad = [k for k in ("data_folder", "dataparser_identity", "ply_match", "normalization") if not chk[k]]
    if bad:
        fail(EXIT_MISMATCH, f"point cloud or data folder mismatch: {bad} (loaded {loaded_dir}, expected {data_dir})")

    # ---- 2. 训练相机位姿（公制）与轨迹误差 ----
    N = clean.norm
    names = [Path(p).stem for p in dpo.image_filenames]
    c2w_in = np.tile(np.eye(4), (len(names), 1, 1))
    c2w_in[:, :3, :4] = dpo.cameras.camera_to_worlds.cpu().numpy()
    c2w_opt = c2w_in.copy()
    mode = model.config.camera_optimizer.mode
    if mode != "off":  # 与 CameraOptimizer.apply_to_camera 相同：世界系中左乘旋转、加平移
        with torch.no_grad():
            dev = model.camera_optimizer.pose_adjustment.device
            adj = model.camera_optimizer(torch.arange(len(names), device=dev)).cpu().numpy()
        c2w_opt[:, :3, :3] = adj[:, :3, :3] @ c2w_in[:, :3, :3]
        c2w_opt[:, :3, 3] = c2w_in[:, :3, 3] + adj[:, :3, 3]
    m_in, m_opt = denormalize_c2w(c2w_in, N), denormalize_c2w(c2w_opt, N)
    gt = np.stack([clean.c2w(f) for f in names])
    Talign, ainfo = align_se3(m_opt, gt)  # 两条臂都用同样的训练相机刚体对齐
    poses = {"camera_optimizer": mode, "alignment": ainfo,
             "ate_before_cm": ate(m_in, gt)[0], "ate_after_cm": ate(m_opt, gt)[0],
             "ate_before_unaligned_cm": ate(m_in, gt, False)[0], "ate_after_unaligned_cm": ate(m_opt, gt, False)[0]}
    poses["rpe_trans_before_cm"], poses["rpe_rot_before_deg"] = rpe(m_in, gt)
    poses["rpe_trans_after_cm"], poses["rpe_rot_after_deg"] = rpe(m_opt, gt)
    out["poses"] = poses
    out["n_gaussians"] = int(model.num_points)
    out["step"] = int(step)
    aligned_opt = np.einsum("ij,njk->nik", Talign, m_opt)
    write_json(run_dir / "poses.json", {"ids": names, "gt": gt[:, :3, 3], "input": m_in[:, :3, 3],
                                        "refined_aligned": aligned_opt[:, :3, 3], "alignment": Talign})

    # ---- 3. 渲染留出视角并打分 ----
    fx, fy, cx, cy = (float(meta[k]) for k in ("fl_x", "fl_y", "cx", "cy"))
    W, H = int(meta["w"]), int(meta["h"])
    Tinv = np.linalg.inv(Talign)

    def render(c2w_metric):
        c2w_n = normalize_c2w(c2w_metric, N)
        cam = Cameras(camera_to_worlds=torch.tensor(c2w_n[None, :3, :4], dtype=torch.float32),
                      fx=fx, fy=fy, cx=cx, cy=cy, width=W, height=H, camera_type=CameraType.PERSPECTIVE)
        with torch.no_grad():
            o = model.get_outputs_for_camera(cam)
        return o["rgb"], o["depth"][..., 0] / float(N["s"]), o["accumulation"][..., 0]

    def score(rgb, gt_img):
        g = torch.from_numpy(gt_img).float().div(255.0).permute(2, 0, 1)[None].to(rgb.device)
        p = rgb.clamp(0, 1).permute(2, 0, 1)[None]
        with torch.no_grad():
            return {"psnr": float(model.psnr(g, p)), "ssim": float(model.ssim(g, p)), "lpips": float(model.lpips(g, p))}

    def evaluate(ids, rep, render_dir, prefix):
        views = []
        for f in ids:
            gimg, gdep = clean.image(f), clean.depth(f)
            gdep = np.where(gdep > 0, gdep, np.nan)
            rec = {"id": f}
            for tag, c2w in (("aligned", Tinv @ clean.c2w(f)), ("unaligned", clean.c2w(f))):
                rgb, dep, acc = render(c2w)
                s = score(rgb, gimg)
                s.update(depth_metrics(dep.cpu().numpy(), acc.cpu().numpy(), gdep, a.min_acc))
                pred = (rgb.clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
                if tag == "aligned":
                    s["rgb_shift_px"] = phase_shift(gimg, pred)
                    rec.update(s)
                    if f in rep:
                        imwrite_rgb(render_dir / f"{prefix}_{f}_rgb.png", pred)
                        d = dep.cpu().numpy()
                        imwrite_u16(render_dir / f"{prefix}_{f}_depth.png",
                                    np.clip(np.nan_to_num(d * 1000, nan=0, posinf=0), 0, 65535))
                else:
                    rec["unaligned"] = s
            views.append(rec)
        keys = ["ssim", "psnr", "lpips", "depth_mae", "depth_rmse", "depth_absrel", "depth_coverage",
                "depth_ratio_median", "rgb_shift_px"]
        mean = {k: float(np.nanmean([v[k] for v in views])) for k in keys}
        mean_u = {k: float(np.nanmean([v["unaligned"][k] for v in views])) for k in keys[:-1]}
        return views, mean, mean_u

    try:
        val, vmean, vmean_u = evaluate(clean.val_ids, clean.views["val"], run_dir / "renders", "val")
        test, tmean, tmean_u = evaluate(clean.test_ids, clean.views["test"], Path(a.sealed) / "renders", "test")
    except Exception as e:
        traceback.print_exc()
        fail(EXIT_OOM if "out of memory" in str(e).lower() else 1, f"rendering failed: {e!r}")
    finite = all(np.isfinite([v["ssim"], v["psnr"], v["lpips"]]).all() for v in val + test)
    common = {"run_dir": str(run_dir), "checks": chk, "poses": poses, "n_gaussians": out["n_gaussians"],
              "step": out["step"], "checkpoint": str(ckpt)}
    write_json(Path(a.sealed) / "test_metrics.json",
               dict(common, split="test", views=test, mean=tmean, mean_unaligned=tmean_u, ok=finite))
    out.update(common, split="val", views=val, mean=vmean, mean_unaligned=vmean_u, ok=finite,
               eval_time_s=time.time() - t0)
    write_json(a.result, out)
    if not finite:
        print("EVAL ERROR: non-finite image metrics", flush=True)
        sys.exit(EXIT_DIVERGED)
    print(f"val ssim {vmean['ssim']:.4f} psnr {vmean['psnr']:.2f} lpips {vmean['lpips']:.4f} "
          f"gaussians {out['n_gaussians']}", flush=True)


if __name__ == "__main__":
    main()
