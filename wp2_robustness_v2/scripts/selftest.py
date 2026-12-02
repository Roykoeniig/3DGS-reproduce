"""离线自检（不需要 GPU）：手册"代码检查"五项修正 + 转换器/点云/补洞等基础功能。

python scripts/selftest.py
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wp2.common import ROOT, imwrite_rgb, imwrite_u16, read_json, write_json  # noqa: E402
from wp2.conditions import apply_drift, path_length, signed_yaw_series, slope0  # noqa: E402
from wp2.degradations import fill_depth_nearest, motion_blur  # noqa: E402
from wp2.geometry import (FLIP, Trajectory, align_se3, denormalize_c2w, fixed_normalization, normalize_c2w,  # noqa: E402
                          pose, quat_to_rot, rot_to_quat, rotation_between, so3_exp)
from wp2.pointcloud import read_ply, write_ply  # noqa: E402
from wp2.stats_v2 import Refs, calibrate, classify, interaction  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)


def rand_pose(rng, scale=2.0):
    return pose(so3_exp(rng.normal(0, 1, 3)), rng.normal(0, scale, 3))


def test_alignment():
    """1. 稀疏相机对齐：相同位姿零修正；2 个/共线中心用朝向确定绕连线的旋转。"""
    rng = np.random.default_rng(1)
    for n in (1, 2, 3, 10):
        P = np.stack([rand_pose(rng) for _ in range(n)])
        T, info = align_se3(P, P)
        check(f"alignment: identical poses, n={n} -> zero correction", np.array_equal(T, np.eye(4)), info["method"])
    Tt = rand_pose(rng)
    for n, label in ((2, "two cameras"), (10, "ten cameras")):
        P = np.stack([rand_pose(rng) for _ in range(n)])
        Q = np.einsum("ij,njk->nik", Tt, P)
        T, info = align_se3(P, Q)
        check(f"alignment: {label} recover known SE(3)", np.allclose(T, Tt, atol=1e-9), info["method"])
    line = np.stack([pose(so3_exp(rng.normal(0, 1, 3)), np.array([t, 0.0, 0.0])) for t in np.linspace(0, 1, 5)])
    Q = np.einsum("ij,njk->nik", Tt, line)
    T, info = align_se3(line, Q)
    check("alignment: collinear centres use orientations", info["method"] == "orientation" and np.allclose(T, Tt),
          info["method"])
    two = line[:2]
    T, info = align_se3(two, two.copy())
    check("alignment: two identical cameras give 0 deg (old code: 165.8 deg)", info["angle_deg"] == 0.0)


def test_yaw():
    """2. 累计偏航：22.54 m 轨迹上 +15°/m 必须恢复为 +15°/m（旧代码折返后得 -0.97°/m）。"""
    n, L = 600, 22.54
    r = L / (2 * np.pi)
    ids = list(range(n))
    poses = {}
    for i in ids:
        a = 2 * np.pi * i / (n - 1)
        f = np.array([-np.sin(a), np.cos(a), 0.0])
        x = np.cross(f, [0, 0, 1.0])
        poses[i] = pose(np.stack([x, np.cross(x, f), -f], 1), np.array([r * np.cos(a), r * np.sin(a), 1.0]))
    up = np.array([0, 0, 1.0])
    est = apply_drift(poses, ids, 0.0, 15.0, up)
    G = np.stack([poses[i] for i in ids])
    E = np.stack([est[i] for i in ids])
    s = path_length(G)
    yaw = signed_yaw_series(E, G, up)
    slope = slope0(s, yaw)
    check("cumulative yaw: +15 deg/m recovered on a 22.54 m trajectory", abs(slope - 15.0) < 1e-3 and s[-1] > 22,
          f"slope {slope:.4f} deg/m over {s[-1]:.2f} m, total {yaw[-1]:.1f} deg")
    est = apply_drift(poses, ids, 0.0, -40.0, up)
    sl = slope0(s, signed_yaw_series(np.stack([est[i] for i in ids]), G, up))
    check("cumulative yaw: -40 deg/m (several full turns) recovered", abs(sl + 40.0) < 1e-3, f"{sl:.4f}")


def test_blur():
    """3. 模糊覆盖率：统计投影深度为正且查找坐标在画面内的像素；源深度有效率单独记录。"""
    H, W = 60, 80
    K = np.array([[60.0, 0, 39.5], [0, 60.0, 29.5], [0, 0, 1]])
    img = (np.random.default_rng(0).random((H, W, 3)) * 255).astype(np.uint8)
    depth = np.full((H, W), 2.0, np.float32)
    traj = Trajectory([0.0, 1.0], [[0, 0, 0, 1], [0, 0, 0, 1]], [[-1.0, 0, 0], [1.0, 0, 0]])  # 2 m/s 横移
    out, st = motion_blur(img, depth, K, traj, 0.5, 0.0)
    check("blur: zero exposure leaves the image unchanged", np.array_equal(out, img))
    out, st = motion_blur(img, depth, K, traj, 0.5, 0.1)
    expect = 1 - 2 * 3 / W  # 模糊长度 6 px，左右两侧各有 3 列的查找移出画面
    check("blur: warp coverage counts out-of-frame lookups", st["valid_warp_coverage"] < 1.0
          and abs(st["valid_warp_coverage"] - expect) < 0.05 and st["source_depth_valid"] == 1.0,
          f"coverage {st['valid_warp_coverage']:.3f} (expected ~{expect:.3f}), source depth valid "
          f"{st['source_depth_valid']:.3f}, mean blur {float(st['disp'].mean()):.2f} px")
    holes = depth.copy()
    holes[:, :24] = 0
    _, st2 = motion_blur(img, holes, K, traj, 0.5, 0.0001)
    check("blur: source-depth validity is a separate field", abs(st2["source_depth_valid"] - 0.7) < 1e-6
          and st2["valid_warp_coverage"] > 0.95, f"source {st2['source_depth_valid']:.2f}, "
                                                 f"coverage {st2['valid_warp_coverage']:.3f}")


def test_decisions():
    """4. 测试集判定沿用验证集阈值；阈值能拒绝已知坏输入；交互作用要求同种子干净运行。"""
    rng = np.random.default_rng(3)
    views = [f"v{i}" for i in range(20)]
    base = rng.uniform(0.7, 0.9, 20)
    clean = {s: dict(zip(views, base + rng.normal(0, 0.004, 20))) for s in range(5)}
    refs = Refs(clean, views)
    cut = calibrate(refs)
    check("decisions: known-bad input rejected by the clean threshold", cut["known_bad"]["rejected"],
          f"q_min {cut['q_min']:.2f}, known-bad pass {cut['known_bad']['pass_fraction']:.2f}")
    # 测试视角有自己的参考（每视角最低 SSIM），但"稳定"阈值 q_min 用验证集标定值
    tviews = [f"t{i}" for i in range(12)]
    trefs = Refs({s: dict(zip(tviews, np.full(12, 0.5) + 0.01 * s)) for s in range(5)}, tviews)
    run = dict(zip(tviews, np.full(12, 0.505)))  # 只在 5 个参考集中的 4 个通过 → P = 0.8
    P = trefs.pass_fraction(run)
    strict = dict(cut, q_min=0.85)
    st_val, _ = classify(P, 0.505, strict, trefs, P)
    st_test, _ = classify(P, 0.505, dict(strict, q_min=calibrate(trefs)["q_min"]), trefs, P)
    check("decisions: test verdict follows the stored validation cutoff", (not st_val) and st_test,
          f"P {P:.2f}: with validation q_min 0.85 -> degraded; a test-recomputed q_min "
          f"{calibrate(trefs)['q_min']:.2f} would call it stable")
    bad = {s: dict(zip(views, base + (0.0 if s else -0.05))) for s in range(5)}  # 种子 0 在每个视角都最差
    bad[1] = dict(zip(views, base + 0.01))
    c0 = calibrate(Refs(bad, views))
    check("decisions: a clean set with q_min = 0 is flagged (cannot reject known-bad)",
          c0["q_min"] == 0 and not c0["known_bad"]["rejected"])
    q = [{"seed": 0, "clean_seed": 0, "clean": 0.8, "a": 0.78, "b": 0.77, "ab": 0.70},
         {"seed": 1, "clean_seed": 1, "clean": 0.8, "a": 0.78, "b": 0.77, "ab": 0.705}]
    r = interaction(q, 0.002)
    check("interaction: two matched quartets beyond clean range -> claim", r["claim"].startswith("synergistic"),
          r["claim"])
    q[1]["clean_seed"] = 3
    r = interaction(q, 0.002)
    check("interaction: quartet with a non-matching clean seed is excluded", r["n_complete"] == 1
          and r["claim"] == "insufficient quartets", r["claim"])


def test_normalization():
    """5. 训练坐标：只由干净训练相机决定，改动留出位姿不影响；与 nerfstudio 默认公式一致。"""
    rng = np.random.default_rng(5)
    train = np.stack([rand_pose(rng) for _ in range(30)])
    N1 = fixed_normalization(train)
    N2 = fixed_normalization(train.copy())
    check("normalization: deterministic and independent of held-out poses", N1 == N2)
    up = np.mean(train[:, :3, 1], 0)
    R = rotation_between(up / np.linalg.norm(up), [0, 0, 1])
    t = train[:, :3, 3].mean(0)
    Pn = (train[:, :3, 3] - t) @ R.T
    s = 1 / np.abs(Pn).max()
    n = normalize_c2w(train, N1)
    check("normalization: matches nerfstudio up/poses/auto-scale on training cameras",
          np.allclose(n[:, :3, 3], s * Pn) and np.allclose(n[:, :3, :3], R @ train[:, :3, :3])
          and abs(np.abs(n[:, :3, 3]).max() - 1) < 1e-12)
    check("normalization: inverse round trip", np.allclose(denormalize_c2w(n, N1), train))
    tmp = Path(tempfile.mkdtemp())
    try:
        shutil.copytree(ROOT / "demo_data" / "room_clean", tmp / "a")
        for f in ("split.lock.json", "split.json", "views.json", "normalization.json"):
            (tmp / "a" / f).unlink()
        shutil.copytree(tmp / "a", tmp / "b")
        meta = read_json(tmp / "b" / "transforms.json")
        sp = sorted(meta["frames"], key=lambda f: f["timestamp"])
        sp[0]["transform_matrix"] = (np.array(sp[0]["transform_matrix"]) @ pose(so3_exp([0.3, 0, 0]), [0.5, 0, 0])
                                     ).tolist()  # 帧 0 是验证帧
        write_json(tmp / "b" / "transforms.json", meta)
        from wp2.dataset import freeze
        freeze(tmp / "a")
        freeze(tmp / "b")
        na, nb = read_json(tmp / "a" / "normalization.json"), read_json(tmp / "b" / "normalization.json")
        check("normalization: changing a held-out pose leaves training normalization unchanged", na == nb)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_grids():
    """固定密度网格文件：8 种扰动齐全、强度为正且升序、联合网格完整；坏网格会被拒绝。"""
    from wp2.planner import validate_grid
    from wp2.protocol import default_rules
    rules = default_rules("ns")
    for name in ("grid_tum.json", "grid_demo.json"):
        g = read_json(ROOT / "configs" / name)
        probs = validate_grid(g, rules)
        check(f"fixed grid {name} is valid", not probs, "; ".join(probs))
        ok = all(x in g["levels"][k] for pair, ab in g["joint"].items()
                 for k, xs in zip(pair.split("+"), (ab["A"], ab["B"])) for x in xs)
        check(f"fixed grid {name}: joint levels reuse single-grid levels", ok)
    g = read_json(ROOT / "configs" / "grid_tum.json")
    check("grid_tum blur levels within one TUM source-frame interval (1/30 s)", max(g["levels"]["blur"]) <= 1 / 30)
    bad = {"seeds": [0], "levels": {"noise": [0.1, 0.01]}, "joint": {}}
    check("an invalid grid is rejected", len(validate_grid(bad, rules)) > 3)


def test_basics():
    rng = np.random.default_rng(7)
    d = rng.uniform(1, 5, (30, 40)).astype(np.float32)
    d[rng.random(d.shape) < 0.5] = 0
    f, _ = fill_depth_nearest(d)
    ys, xs = np.nonzero(d > 0)
    ok = True
    for y in range(30):
        for x in range(40):
            if d[y, x] == 0:
                dist = (ys - y) ** 2 + (xs - x) ** 2
                ok &= f[y, x] in d[ys[dist == dist.min()], xs[dist == dist.min()]]
    check("depth hole filling is nearest-neighbour", ok)
    tmp = Path(tempfile.mkdtemp())
    try:
        pts = rng.normal(0, 1, (1000, 3)).astype(np.float32)
        cols = rng.integers(0, 255, (1000, 3)).astype(np.uint8)
        write_ply(tmp / "p.ply", pts, cols)
        p2, c2 = read_ply(tmp / "p.ply")
        check("PLY write/read round trip", np.array_equal(pts, p2) and np.array_equal(cols, c2))
        q = rot_to_quat(so3_exp([0.4, -0.2, 0.9]))
        check("quaternion round trip", np.allclose(quat_to_rot(q), so3_exp([0.4, -0.2, 0.9])))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_convert_tum():
    """TUM 转换：时间戳配对、100 Hz 真值插值（跳过断点）、步长、深度 ×5000→毫米、划分规则。"""
    from wp2.demo_scene import camera_c2w, intrinsics, render
    tmp = Path(tempfile.mkdtemp())
    try:
        seq = tmp / "rgbd_dataset_freiburg3_synthetic"
        W, H = 80, 60
        K = intrinsics(W, H)
        rgb_lines, dep_lines = [], []
        for i in range(90):  # 30 Hz，3 s
            t = 1000.0 + i / 30.0
            img, z = render(camera_c2w(t - 1000.0), K, W, H)
            imwrite_rgb(seq / "rgb" / f"{t:.6f}.png", img)
            imwrite_u16(seq / "depth" / f"{t + 0.004:.6f}.png", np.clip(np.round(z * 5000), 0, 65535))
            rgb_lines.append(f"{t:.6f} rgb/{t:.6f}.png")
            dep_lines.append(f"{t + 0.004:.6f} depth/{t + 0.004:.6f}.png")
        gt_lines = []
        for k in range(321):  # 100 Hz，在 1001.0–1001.2 s 之间留一个断点
            t = round(999.9 + 0.01 * k, 4)
            if 1001.0 < t < 1001.2:
                continue
            c = camera_c2w(t - 1000.0) @ FLIP  # OpenGL → TUM 相机光学系
            q = rot_to_quat(c[:3, :3])
            gt_lines.append(f"{t:.4f} {c[0, 3]:.6f} {c[1, 3]:.6f} {c[2, 3]:.6f} {q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}")
        (seq / "rgb.txt").write_text("# rgb\n" + "\n".join(rgb_lines) + "\n")
        (seq / "depth.txt").write_text("# depth\n" + "\n".join(dep_lines) + "\n")
        (seq / "groundtruth.txt").write_text("# gt\n" + "\n".join(gt_lines) + "\n")
        out = tmp / "conv"
        p = subprocess.run([sys.executable, str(ROOT / "scripts" / "convert_tum.py"), "--seq", str(seq), "--out",
                            str(out), "--stride", "2"], capture_output=True, text=True)
        check("convert_tum runs", p.returncode == 0, (p.stdout + p.stderr).strip().splitlines()[-1])
        from wp2.dataset import CleanData
        d = CleanData(out)
        meta = read_json(out / "transforms.json")
        n_gap = sum(1 < (1000.0 + i / 30.0) - 1000.0 < 1.2 for i in range(90))
        check("convert_tum: frames inside the mocap gap are dropped, stride applied",
              meta["source"]["n_with_groundtruth"] == 90 - n_gap and len(d.ids) == (90 - n_gap + 1) // 2,
              f"{meta['source']['n_with_groundtruth']} with ground truth, {len(d.ids)} kept")
        f = d.ids[5]
        err = np.abs(d.c2w(f) - camera_c2w(d.time(f) - 1000.0)).max()
        check("convert_tum: interpolated pose matches the true pose", err < 2e-3, f"max abs diff {err:.2e}")
        z_true = render(camera_c2w(d.time(f) - 1000.0), K, W, H)[1]
        check("convert_tum: depth stored in millimetres", np.abs(d.depth(f) - z_true).max() < 2e-3)
        s = d.split
        check("convert_tum: split rule i%8 (0 val, 4 test)", s["val"][0] == d.ids[0] and s["test"][0] == d.ids[4]
              and not set(s["train"]) & set(s["val"] + s["test"]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    for t in (test_alignment, test_yaw, test_blur, test_decisions, test_normalization, test_grids, test_basics,
              test_convert_tum):
        print(f"-- {t.__name__}: {t.__doc__.strip().splitlines()[0] if t.__doc__ else ''}")
        t()
    n_bad = RESULTS.count(False)
    print("SELFTEST PASSED" if not n_bad else f"SELFTEST FAILED ({n_bad} checks)")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
