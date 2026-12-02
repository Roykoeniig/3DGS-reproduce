"""生成演示数据 demo_data/room_clean（程序化房间，96×72，64 帧，10 Hz，100 Hz 轨迹），并冻结划分。

python scripts/make_demo.py [--out demo_data/room_clean]
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wp2.common import ROOT, imwrite_rgb, imwrite_u16, now_iso, write_json  # noqa: E402
from wp2.dataset import freeze  # noqa: E402
from wp2.demo_scene import camera_c2w, intrinsics, render, trajectory_samples  # noqa: E402


def make(out: Path, n=64, W=96, H=72, rate=10.0):
    if out.exists():
        shutil.rmtree(out)
    K = intrinsics(W, H)
    frames = []
    for i in range(n):
        t = 100.0 + i / rate
        c2w = camera_c2w(t - 100.0)
        img, z = render(c2w, K, W, H)
        fid = f"frame_{i:05d}"
        imwrite_rgb(out / "images" / f"{fid}.png", img)
        imwrite_u16(out / "depth" / f"{fid}.png", np.clip(np.round(z * 1000), 0, 65535))
        frames.append({"file_path": f"images/{fid}.png", "depth_file_path": f"depth/{fid}.png",
                       "transform_matrix": c2w.tolist(), "timestamp": t, "frame_id": fid})
    samples = [[s[0] + 100.0, *s[1:]] for s in trajectory_samples(-0.3, (n - 1) / rate + 0.3)]
    write_json(out / "trajectory.json", {"columns": "t tx ty tz qx qy qz qw (OpenGL c2w)", "samples": samples})
    write_json(out / "transforms.json", {
        "camera_model": "OPENCV", "fl_x": K[0, 0], "fl_y": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "w": W, "h": H,
        "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0, "frames": frames,
        "source": {"dataset": "procedural demo room (simulated)", "stride": 1, "created": now_iso()},
        "wp2": {"depth_scale_m": 0.001, "source_frame_interval_s": 1.0 / rate, "trajectory_file": "trajectory.json",
                "mocap_rate_hz": 100.0, "pose_convention": "OpenGL camera-to-world, metres",
                "depth_convention": "uint16 millimetres, 0 = invalid",
                "intrinsics_convention": "OpenCV (pixel centres at integer coordinates)"},
    })
    return freeze(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "demo_data" / "room_clean"))
    a = ap.parse_args()
    lock = make(Path(a.out))
    print(f"demo data written to {a.out}: {lock['counts']}")


if __name__ == "__main__":
    main()
