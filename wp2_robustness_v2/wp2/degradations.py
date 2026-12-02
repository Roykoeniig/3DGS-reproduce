"""图像扰动：高斯噪声（sRGB）、曝光增益（线性光）、运动模糊（沿真值轨迹积分）。"""
import cv2
import numpy as np

from .geometry import gl_to_cv

# sRGB 8 位 → 线性光 查找表
_LIN = np.where(np.arange(256) / 255.0 <= 0.04045, (np.arange(256) / 255.0) / 12.92,
                ((np.arange(256) / 255.0 + 0.055) / 1.055) ** 2.4).astype(np.float32)


def lin_to_srgb(y):
    y = np.clip(y, 0.0, 1.0)
    return np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(y, 1 / 2.4) - 0.055)


def to_u8(x):
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


def add_noise(img, sigma, rng):
    """sRGB 0–1 上加 N(0, σ²)，截断后量化为 8 位。返回 (图像, 被截断的通道数)。"""
    x = img.astype(np.float32) / 255.0 + rng.normal(0.0, sigma, img.shape).astype(np.float32)
    clipped = int(np.count_nonzero((x < 0) | (x > 1)))
    return to_u8(np.clip(x, 0, 1)), clipped


def apply_gain(img, gain):
    """线性光中乘增益，再回 sRGB 8 位。返回 (图像, 新增饱和通道数)。"""
    lin = _LIN[img] * np.float32(gain)
    clip_hi = int(np.count_nonzero((lin > 1.0) & (img < 255)))
    return to_u8(lin_to_srgb(lin)), clip_hi


def rms_dn(a, b) -> float:
    """两幅 8 位图像的 RMS 差 [DN]。"""
    d = a.astype(np.float64) - b.astype(np.float64)
    return float(np.sqrt(np.mean(d * d)))


def fill_depth_nearest(depth):
    """最近邻补洞。返回 (补后深度或 None, 原始有效比例)。"""
    valid = np.isfinite(depth) & (depth > 0)
    frac = float(valid.mean())
    if valid.all():
        return depth.astype(np.float32), frac
    if not valid.any():
        return None, 0.0
    # 距离变换以"0 像素"为种子：有效像素设 0；DIST_LABEL_PIXEL 按行优先给每个 0 像素编号（从 1 起）
    src = np.where(valid, 0, 255).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(valid)
    filled = depth[ys[labels - 1], xs[labels - 1]].astype(np.float32)
    return filled, frac


def motion_blur(img, depth, K, traj, t, exposure, max_samples=64):
    """合成运动模糊：快门 [t-e/2, t+e/2] 内沿真值轨迹积分（线性光平均）。

    用 t 时刻的配准深度把像素反投影，再投到各采样时刻 τ_k 得刚体光流 f_k；
    输出 B(p) = mean_k I(p - f_k(p))（近似反向光流，忽略遮挡）。
    统计：
      valid_warp_coverage  所有采样时刻投影深度为正、查找坐标在画面内的像素比例
      source_depth_valid   原始深度有效的像素比例（单独记录，不再混作覆盖率）
    """
    H, W = img.shape[:2]
    filled, src_frac = fill_depth_nearest(depth)
    zero = {"exposure_s": float(exposure), "n_samples": 0, "disp": np.zeros(0, np.float32),
            "valid_warp_coverage": 1.0 if exposure <= 0 else 0.0, "source_depth_valid": src_frac}
    if exposure <= 0 or filled is None:
        return img.copy(), zero
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    Xc = np.stack([(uu - cx) / fx * filled, (vv - cy) / fy * filled, filled], -1).reshape(-1, 3)
    c0 = gl_to_cv(traj.at(t))
    Xw = (Xc @ c0[:3, :3].T + c0[:3, 3]).astype(np.float32)

    def proj(tau):
        c = gl_to_cv(traj.at(tau))
        Y = (Xw - c[:3, 3].astype(np.float32)) @ c[:3, :3].astype(np.float32)
        z = Y[:, 2]
        zs = np.where(np.abs(z) < 1e-6, 1e-6, z)
        return (fx * Y[:, 0] / zs + cx).reshape(H, W), (fy * Y[:, 1] / zs + cy).reshape(H, W), z.reshape(H, W)

    ua, va, _ = proj(t - exposure / 2)
    ub, vb, _ = proj(t + exposure / 2)
    extent = np.hypot(ub - ua, vb - va)  # 每像素模糊长度（首尾采样之间）
    valid_src = np.isfinite(depth) & (depth > 0)
    ext_valid = extent[valid_src] if valid_src.any() else extent.ravel()
    n = int(np.clip(np.ceil(np.nanmax(ext_valid)) + 1 if ext_valid.size else 8, 8, max_samples))

    lin = _LIN[img]
    acc = np.zeros_like(lin)
    ok = np.ones((H, W), bool)
    for k in range(n):
        tau = t - exposure / 2 + exposure * (k + 0.5) / n
        uk, vk, zk = proj(tau)
        mx = 2 * uu - uk  # 查找位置 p - f_k(p)
        my = 2 * vv - vk
        ok &= (zk > 1e-6) & (mx >= 0) & (mx <= W - 1) & (my >= 0) & (my <= H - 1)
        acc += cv2.remap(lin, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    out = to_u8(lin_to_srgb(acc / n))
    return out, {"exposure_s": float(exposure), "n_samples": n, "disp": ext_valid.astype(np.float32),
                 "valid_warp_coverage": float(ok.mean()), "source_depth_valid": src_frac}
