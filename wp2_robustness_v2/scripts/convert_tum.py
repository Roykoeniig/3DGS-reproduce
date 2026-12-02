"""TUM RGB-D 序列 → WP2 干净数据集（nerfstudio 格式 + 100 Hz 轨迹），并立即冻结划分。

python scripts/convert_tum.py --seq <rgbd_dataset_freiburg1_desk> --out <data_v2/fr1_desk> --stride 2

步骤：rgb/depth 按时间戳一对一配对（≤20 ms）；在 rgb 时刻插值动捕真值（相邻真值间隔 >50 ms 的帧丢弃）；
按时间每 k 帧保留 1 帧；fr1/fr2 按官方标定去畸变（深度用最近邻），fr3 原图已去畸变直接复制；
深度从 TUM 的 ×5000 换成毫米；位姿从 TUM（相机光学系）换成 OpenGL c2w。
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wp2.common import imread_rgb, imread_u16, imwrite_rgb, imwrite_u16, now_iso, write_json  # noqa: E402
from wp2.dataset import check_frozen, freeze  # noqa: E402
from wp2.geometry import FLIP, pose, quat_to_rot, rot_to_quat, slerp  # noqa: E402

# TUM 官方 Kinect 标定（fx, fy, cx, cy, k1, k2, p1, p2, k3）
CALIB = {
    "fr1": (517.3, 516.5, 318.6, 255.3, 0.2624, -0.9531, -0.0054, 0.0026, 1.1633),
    "fr2": (520.9, 521.0, 325.1, 249.7, 0.2312, -0.7849, -0.0033, -0.0001, 0.9172),
    "fr3": (535.4, 539.2, 320.1, 247.6, 0.0, 0.0, 0.0, 0.0, 0.0),
}


def read_list(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rows.append(line.split())
    return rows


def associate(ta, tb, max_dt):
    """TUM associate.py 的做法：候选对按时间差升序贪心一对一匹配。"""
    tb = np.asarray(tb)
    cand = []
    for i, t in enumerate(ta):
        j0, j1 = np.searchsorted(tb, t - max_dt), np.searchsorted(tb, t + max_dt, side="right")
        for j in range(j0, j1):
            cand.append((abs(tb[j] - t), i, j))
    cand.sort()
    ua, ub, pairs = set(), set(), []
    for _, i, j in cand:
        if i not in ua and j not in ub:
            ua.add(i)
            ub.add(j)
            pairs.append((i, j))
    return sorted(pairs)


def camera_of(seq: Path, override):
    if override:
        return override
    for k in ("freiburg1", "freiburg2", "freiburg3"):
        if k in seq.name:
            return "fr" + k[-1]
    raise SystemExit(f"cannot tell fr1/fr2/fr3 from '{seq.name}'; pass --camera")


def tum_to_gl(t, q):
    """TUM 真值：相机光学系（x 右 y 下 z 前）到世界 → OpenGL c2w。"""
    return pose(quat_to_rot(q), t) @ FLIP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--max_dt", type=float, default=0.02, help="rgb-depth association tolerance [s]")
    ap.add_argument("--max_gap", type=float, default=0.05, help="max gap between mocap samples [s]")
    ap.add_argument("--camera", choices=list(CALIB), default=None)
    a = ap.parse_args()
    seq, out = Path(a.seq), Path(a.out)
    if (out / "split.lock.json").exists():
        raise SystemExit(f"{out} already converted and frozen; use a new folder")
    cam = camera_of(seq, a.camera)
    rgb = [(float(r[0]), r[1]) for r in read_list(seq / "rgb.txt")]
    dep = [(float(r[0]), r[1]) for r in read_list(seq / "depth.txt")]
    gt = np.array([[float(x) for x in r[:8]] for r in read_list(seq / "groundtruth.txt")])
    gt = gt[np.argsort(gt[:, 0])]
    pairs = associate([t for t, _ in rgb], [t for t, _ in dep], a.max_dt)

    frames = []
    for i, j in pairs:
        t = rgb[i][0]
        k = int(np.searchsorted(gt[:, 0], t))  # 第一个时间 ≥ t 的真值
        if k < len(gt) and gt[k, 0] == t:
            g0 = g1 = gt[k]
        elif 0 < k < len(gt) and gt[k, 0] - gt[k - 1, 0] <= a.max_gap:
            g0, g1 = gt[k - 1], gt[k]
        else:
            continue  # 超出真值范围或落在动捕断点里
        s = 0.0 if g1[0] <= g0[0] else (t - g0[0]) / (g1[0] - g0[0])
        q = slerp(g0[4:8], g1[4:8], s)
        p = (1 - s) * g0[1:4] + s * g1[1:4]
        frames.append({"t": t, "rgb": rgb[i][1], "depth": dep[j][1], "c2w": tum_to_gl(p, q)})
    n_valid = len(frames)
    frames = frames[::a.stride]
    if a.max_frames:
        frames = frames[:a.max_frames]
    if len(frames) < 16:
        raise SystemExit(f"only {len(frames)} frames after association/stride")

    fx, fy, cx, cy, *dist = CALIB[cam]
    w = h = None
    maps = None
    out.mkdir(parents=True, exist_ok=True)
    meta_frames = []
    for n, fr in enumerate(frames):
        fid = f"frame_{n:05d}"
        img = imread_rgb(seq / fr["rgb"])
        d = imread_u16(seq / fr["depth"])
        if w is None:
            h, w = img.shape[:2]
            if any(dist):  # fr1/fr2：去畸变到新的针孔内参（alpha=0 裁掉黑边）
                import cv2
                K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
                Knew, _ = cv2.getOptimalNewCameraMatrix(K, np.array(dist), (w, h), 0, (w, h))
                maps = cv2.initUndistortRectifyMap(K, np.array(dist), None, Knew, (w, h), cv2.CV_32FC1)
                fx, fy, cx, cy = Knew[0, 0], Knew[1, 1], Knew[0, 2], Knew[1, 2]
        if maps is not None:
            import cv2
            img = cv2.remap(img, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            d = cv2.remap(d, maps[0], maps[1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            imwrite_rgb(out / "images" / f"{fid}.png", img)
        else:
            (out / "images").mkdir(exist_ok=True)
            shutil.copyfile(seq / fr["rgb"], out / "images" / f"{fid}.png")
        mm = np.round(d.astype(np.float64) / 5.0)  # TUM 5000 = 1 m → 毫米
        imwrite_u16(out / "depth" / f"{fid}.png", np.clip(mm, 0, 65535))
        meta_frames.append({"file_path": f"images/{fid}.png", "depth_file_path": f"depth/{fid}.png",
                            "transform_matrix": fr["c2w"].tolist(), "timestamp": fr["t"], "frame_id": fid,
                            "source_rgb": fr["rgb"], "source_depth": fr["depth"]})

    # 运动模糊用的高频真值轨迹（覆盖保留帧时间范围，两端各留 0.2 s）
    t0, t1 = frames[0]["t"] - 0.2, frames[-1]["t"] + 0.2
    sel = gt[(gt[:, 0] >= t0) & (gt[:, 0] <= t1)]
    samples = []
    for r in sel:
        c = tum_to_gl(r[1:4], r[4:8])
        samples.append([r[0], *c[:3, 3], *rot_to_quat(c[:3, :3])])
    rgb_t = np.array([t for t, _ in rgb])
    src_dt = float(np.median(np.diff(rgb_t)))
    meta = {
        "camera_model": "OPENCV", "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy, "w": w, "h": h,
        "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0, "frames": meta_frames,
        "source": {"dataset": "TUM RGB-D", "sequence": seq.name, "stride": a.stride, "camera": cam,
                   "undistorted": maps is not None, "max_dt_s": a.max_dt, "max_gap_s": a.max_gap,
                   "n_rgb": len(rgb), "n_associated": len(pairs), "n_with_groundtruth": n_valid,
                   "n_kept": len(frames), "max_frames": a.max_frames, "converted": now_iso()},
        "wp2": {"depth_scale_m": 0.001, "source_frame_interval_s": src_dt, "trajectory_file": "trajectory.json",
                "mocap_rate_hz": float(1.0 / np.median(np.diff(gt[:, 0]))),
                "pose_convention": "OpenGL camera-to-world, metres, TUM mocap world frame",
                "depth_convention": "uint16 millimetres registered to RGB, 0 = invalid",
                "intrinsics_convention": "OpenCV (pixel centres at integer coordinates)"},
    }
    write_json(out / "trajectory.json", {"columns": "t tx ty tz qx qy qz qw (OpenGL c2w)", "samples": samples})
    write_json(out / "transforms.json", meta)
    lock = freeze(out)
    ok, info, problems = check_frozen(out)
    c = lock["counts"]
    print(f"converted {len(frames)} frames from {seq.name} (associated {len(pairs)}, with ground truth {n_valid}, "
          f"stride {a.stride}, camera {cam}, undistorted {maps is not None})")
    print(f"split: train {c['train']} / val {c['val']} / test {c['test']}, split sha256 {lock['split_sha256']}")
    print(f"source frame interval {src_dt:.4f} s, mocap {meta['wp2']['mocap_rate_hz']:.0f} Hz, "
          f"trajectory samples {len(samples)}")
    if not ok:
        print("SPLIT CHECK FAILED: " + "; ".join(problems))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
