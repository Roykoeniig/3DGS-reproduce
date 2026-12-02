"""演示/自检用的程序化室内场景（纯 numpy 光线投射）：带纹理的房间 + 3 个方盒。

只用于 demo_data/room_clean 与自检，不用于正式实验。
"""
import numpy as np

from .geometry import FLIP, pose, rot_to_quat

ROOM = (np.array([-3.0, -2.5, 0.0]), np.array([3.0, 2.5, 2.8]))
BOXES = [(np.array([0.8, 0.5, 0.4]), np.array([0.4, 0.3, 0.4])),
         (np.array([-1.0, -0.6, 0.6]), np.array([0.3, 0.3, 0.6])),
         (np.array([0.2, -1.2, 0.3]), np.array([0.5, 0.25, 0.3]))]
COLORS = np.array([[0.85, 0.80, 0.70], [0.70, 0.75, 0.85], [0.80, 0.55, 0.45], [0.45, 0.70, 0.50],
                   [0.75, 0.65, 0.40], [0.55, 0.50, 0.75], [0.90, 0.60, 0.70], [0.50, 0.80, 0.80],
                   [0.70, 0.70, 0.70]])
LIGHT = np.array([0.4, 0.3, 0.86]) / np.linalg.norm([0.4, 0.3, 0.86])


def camera_c2w(t):
    """平滑闭环轨迹（周期 6.4 s），看向缓慢移动的目标点；返回 OpenGL c2w。"""
    a = 2 * np.pi * t / 6.4
    c = np.array([1.6 * np.cos(a), 1.2 * np.sin(a), 1.4 + 0.1 * np.sin(2 * a)])
    target = np.array([0.2 * np.cos(3 * a), 0.2 * np.sin(2 * a), 0.7])
    f = target - c
    f /= np.linalg.norm(f)
    x = np.cross(f, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(x, f)  # 上
    return pose(np.stack([x, y, -f], 1), c)


def _texture(p, sid):
    u = p[:, 0] + 0.7 * p[:, 2]
    v = p[:, 1] - 0.5 * p[:, 2]
    pat = 0.5 + 0.25 * np.sin(7.3 * u) * np.cos(5.1 * v) + 0.15 * np.sign(np.sin(3.0 * u) * np.sin(3.0 * v)) \
        + 0.1 * np.sin(23.0 * (u + v))
    return COLORS[sid % len(COLORS)] * np.clip(pat, 0.05, 1.0)[:, None]


def render(c2w_gl, K, W, H):
    """返回 (sRGB uint8 图像, 相机 z 深度 [m])。"""
    vv, uu = np.mgrid[0:H, 0:W]
    d = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu, float)], -1).reshape(-1, 3)
    c = c2w_gl @ FLIP
    dw = d @ c[:3, :3].T
    dw /= np.linalg.norm(dw, axis=1, keepdims=True)
    o = c[:3, 3]
    n = len(dw)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo, hi = ROOM
        tb = np.where(dw > 0, (hi - o) / dw, (lo - o) / dw)  # 房间内部：各轴出射距离
        axis = np.argmin(tb, 1)
        t = tb[np.arange(n), axis]
        sid = axis * 2 + (dw[np.arange(n), axis] > 0)
        normal = np.zeros((n, 3))
        normal[np.arange(n), axis] = -np.sign(dw[np.arange(n), axis])
        for b, (bc, bh) in enumerate(BOXES):
            t1, t2 = (bc - bh - o) / dw, (bc + bh - o) / dw
            tn, tf = np.minimum(t1, t2), np.maximum(t1, t2)
            ax = np.argmax(tn, 1)
            tnear, tfar = tn[np.arange(n), ax], np.min(tf, 1)
            hit = (tnear > 1e-6) & (tnear < tfar) & (tnear < t)
            t = np.where(hit, tnear, t)
            sid = np.where(hit, 6 + b, sid)
            nb = np.zeros((n, 3))
            nb[np.arange(n), ax] = -np.sign(dw[np.arange(n), ax])
            normal = np.where(hit[:, None], nb, normal)
    p = o + dw * t[:, None]
    shade = 0.35 + 0.65 * np.clip(normal @ LIGHT, 0, 1)
    col = _texture(p, sid) * shade[:, None]
    srgb = np.where(col <= 0.0031308, 12.92 * col, 1.055 * np.power(np.clip(col, 0, 1), 1 / 2.4) - 0.055)
    img = np.clip(np.round(srgb * 255), 0, 255).astype(np.uint8).reshape(H, W, 3)
    z = (t * (dw @ c[:3, 2])).reshape(H, W)  # 沿光轴的深度
    return img, z


def intrinsics(W, H, hfov_deg=75.0):
    f = (W / 2) / np.tan(np.radians(hfov_deg / 2))
    return np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1.0]])


def trajectory_samples(t0, t1, rate=100.0):
    ts = np.arange(t0, t1 + 1e-9, 1.0 / rate)
    out = []
    for t in ts:
        c = camera_c2w(t)
        out.append([float(t), *c[:3, 3], *rot_to_quat(c[:3, :3])])
    return out
