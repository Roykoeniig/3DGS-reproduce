"""几何工具：旋转、插值、投影、刚体对齐、轨迹误差、固定归一化。

约定：c2w 为 4x4 相机到世界矩阵（米），相机轴用 nerfstudio/OpenGL（x 右、y 上、z 后）。
投影与反投影内部换成 OpenCV（x 右、y 下、z 前），像素中心在整数坐标。
"""
import numpy as np

FLIP = np.diag([1.0, -1.0, -1.0, 1.0])  # OpenGL <-> OpenCV 相机轴（自逆）


def gl_to_cv(c2w):
    return np.asarray(c2w) @ FLIP


cv_to_gl = gl_to_cv


# ---------------- 旋转 ----------------
def quat_to_rot(q):
    """四元数 (x, y, z, w) → 旋转矩阵。"""
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rot_to_quat(R):
    """旋转矩阵 → 四元数 (x, y, z, w)，w ≥ 0。"""
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return -q if q[3] < 0 else q


def so3_exp(w):
    """旋转向量（弧度）→ 旋转矩阵（Rodrigues）。"""
    w = np.asarray(w, float)
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * (Kx @ Kx)


def so3_log(R):
    """旋转矩阵 → 旋转向量（弧度，角度在 [0, π]）。"""
    R = np.asarray(R, float)
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-9:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    if np.pi - th < 1e-6:  # 接近 180°：用对称部分求轴
        A = (R + np.eye(3)) / 2
        k = np.sqrt(np.clip(np.diag(A), 0, None))
        i = int(np.argmax(k))
        k = A[i] / max(k[i], 1e-12)
        k /= np.linalg.norm(k)
        return k * th
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v * th / (2 * np.sin(th))


def rot_angle_deg(R) -> float:
    c = np.clip((np.trace(np.asarray(R, float)) - 1) / 2, -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def project_to_so3(M):
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt)) or 1.0])
    return U @ D @ Vt


def slerp(q0, q1, a):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)


def pose(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


class Trajectory:
    """高频真值轨迹（约 100 Hz）上的插值：平移线性、旋转 slerp；超出范围时夹到端点。"""

    def __init__(self, times, quats, trans):
        o = np.argsort(times)
        self.t = np.asarray(times, float)[o]
        self.q = np.asarray(quats, float)[o]
        self.p = np.asarray(trans, float)[o]

    def at(self, t):
        t = float(np.clip(t, self.t[0], self.t[-1]))
        j = int(np.searchsorted(self.t, t))
        if j <= 0:
            return pose(quat_to_rot(self.q[0]), self.p[0])
        if j >= len(self.t):
            return pose(quat_to_rot(self.q[-1]), self.p[-1])
        t0, t1 = self.t[j - 1], self.t[j]
        a = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        return pose(quat_to_rot(slerp(self.q[j - 1], self.q[j], a)), (1 - a) * self.p[j - 1] + a * self.p[j])


# ---------------- 投影 ----------------
def project(Xw, c2w_gl, K):
    """世界点 (N,3) → 像素 (u, v) 与相机深度 z（OpenCV 约定）。"""
    c = gl_to_cv(c2w_gl)
    Xc = (np.asarray(Xw) - c[:3, 3]) @ c[:3, :3]  # = R^T (X - t)
    z = Xc[:, 2]
    zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    u = K[0, 0] * Xc[:, 0] / zs + K[0, 2]
    v = K[1, 1] * Xc[:, 1] / zs + K[1, 2]
    return u, v, z


def backproject(depth, K, c2w_gl, step=1, max_depth=None):
    """深度图 → 世界点；返回点 (N,3) 与像素坐标 (u, v)。无效深度（≤0 或非有限）跳过。"""
    H, W = depth.shape
    vv, uu = np.mgrid[0:H:step, 0:W:step]
    d = depth[vv, uu]
    m = np.isfinite(d) & (d > 0)
    if max_depth is not None:
        m &= d <= max_depth
    u, v, d = uu[m].astype(float), vv[m].astype(float), d[m].astype(float)
    Xc = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], 1)
    c = gl_to_cv(c2w_gl)
    return Xc @ c[:3, :3].T + c[:3, 3], u, v


def reprojection_error(K, width, items, step=16):
    """平均重投影误差 [px]：用真值位姿+真值深度反投影，再投到受扰位姿。

    items: [(depth_m, c2w_gt, c2w_est), ...]。相机后方的点记为 2W（保守，触发上限）。
    """
    errs = []
    behind = total = 0
    cap = 2.0 * width
    for depth, gt, est in items:
        X, u, v = backproject(depth, K, gt, step)
        if len(X) == 0:
            continue
        u2, v2, z2 = project(X, est, K)
        e = np.hypot(u2 - u, v2 - v)
        bad = z2 <= 1e-6
        e = np.where(bad, cap, np.minimum(e, cap))
        behind += int(bad.sum())
        total += len(e)
        errs.append(e)
    if not errs:
        return float("nan"), 0.0
    e = np.concatenate(errs)
    return float(e.mean()), behind / max(total, 1)


def mean_gradient_dn(img_u8) -> float:
    """灰度图平均梯度幅值 [DN/px]（中心差分）。"""
    g = img_u8.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    gx = 0.5 * (g[1:-1, 2:] - g[1:-1, :-2])
    gy = 0.5 * (g[2:, 1:-1] - g[:-2, 1:-1])
    return float(np.mean(np.hypot(gx, gy)))


# ---------------- 刚体对齐（含稀疏相机修正）----------------
def align_se3(src, dst, collinear_tol=1e-2):
    """求刚体变换 T（保持公制尺度），使 dst_i ≈ T @ src_i。

    - 位姿完全相同：返回单位阵（零修正）。
    - ≥3 个相机中心且不共线：Kabsch/Umeyama（无尺度）用中心位置求旋转。
    - ≤2 个中心或共线：位置无法确定绕连线的旋转，改用相机朝向的平均相对旋转。
    """
    src = np.asarray(src, float).reshape(-1, 4, 4)
    dst = np.asarray(dst, float).reshape(-1, 4, 4)
    n = len(src)
    info = {"method": "identity", "n": n, "angle_deg": 0.0, "trans_m": 0.0}
    if n == 0 or np.array_equal(src, dst):
        return np.eye(4), info
    P, Q = src[:, :3, 3], dst[:, :3, 3]
    mp, mq = P.mean(0), Q.mean(0)
    Pc, Qc = P - mp, Q - mq
    sv = np.linalg.svd(Pc, compute_uv=False) if n >= 3 else np.zeros(3)
    if n >= 3 and sv[0] > 1e-12 and sv[1] > collinear_tol * sv[0]:
        U, _, Vt = np.linalg.svd(Pc.T @ Qc)
        d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
        R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
        info["method"] = "umeyama"
    else:
        M = sum(dst[i, :3, :3] @ src[i, :3, :3].T for i in range(n))
        R = project_to_so3(M)
        if np.allclose(R, np.eye(3), atol=1e-12):
            R = np.eye(3)
        info["method"] = "orientation"
    t = mq - R @ mp
    T = pose(R, t)
    info["angle_deg"] = rot_angle_deg(R)
    info["trans_m"] = float(np.linalg.norm(t))
    return T, info


def ate(src, dst, align=True):
    """绝对轨迹误差：对齐后相机中心误差 RMSE 与最大值 [cm]。"""
    src = np.asarray(src, float).reshape(-1, 4, 4)
    dst = np.asarray(dst, float).reshape(-1, 4, 4)
    if len(src) == 0:
        return float("nan"), float("nan")
    T = align_se3(src, dst)[0] if align else np.eye(4)
    P = (T[:3, :3] @ src[:, :3, 3].T).T + T[:3, 3]
    e = np.linalg.norm(P - dst[:, :3, 3], axis=1) * 100
    return float(np.sqrt(np.mean(e ** 2))), float(e.max())


def rpe(src, dst):
    """相邻帧相对位姿误差：平移 RMSE [cm] 与旋转 RMSE [deg]（与全局对齐无关）。"""
    src = np.asarray(src, float).reshape(-1, 4, 4)
    dst = np.asarray(dst, float).reshape(-1, 4, 4)
    if len(src) < 2:
        return float("nan"), float("nan")
    et, er = [], []
    for i in range(len(src) - 1):
        a = np.linalg.inv(src[i]) @ src[i + 1]
        b = np.linalg.inv(dst[i]) @ dst[i + 1]
        E = np.linalg.inv(b) @ a
        et.append(np.linalg.norm(E[:3, 3]) * 100)
        er.append(rot_angle_deg(E[:3, :3]))
    return float(np.sqrt(np.mean(np.square(et)))), float(np.sqrt(np.mean(np.square(er))))


# ---------------- 固定归一化（只由干净训练相机决定）----------------
def rotation_between(a, b):
    """与 nerfstudio camera_utils.rotation_matrix_between 相同：把 a 转到 b。"""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b)
    if np.sum(np.abs(v)) < 1e-6:
        x = np.array([1.0, 0, 0]) if abs(a[0]) < 1e-6 else np.array([0, 1.0, 0])
        v = np.cross(a, x)
    v = v / np.linalg.norm(v)
    S = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    th = np.arccos(np.clip(np.dot(a, b), -1, 1))
    return np.eye(3) + np.sin(th) * S + (1 - np.cos(th)) * (S @ S)


def up_vector(c2ws):
    u = np.mean(np.asarray(c2ws)[:, :3, 1], axis=0)  # OpenGL 相机 y 轴 = 上
    return u / np.linalg.norm(u)


def fixed_normalization(train_c2ws) -> dict:
    """复现 nerfstudio 默认归一化（up 朝向、poses 居中、自动缩放到 ±1），但只用干净训练相机。

    所有条件、所有划分共用这一个变换；改动留出帧位姿不会改变它。
    """
    C = np.asarray(train_c2ws, float)
    up = up_vector(C)
    R = rotation_between(up, [0, 0, 1])
    t = C[:, :3, 3].mean(0)
    P = (C[:, :3, 3] - t) @ R.T
    m = float(np.max(np.abs(P)))
    s = 1.0 / m if m > 0 else 1.0
    return {"R": R.tolist(), "t": t.tolist(), "s": s, "up": up.tolist(),
            "method": "up/poses/auto-scale (nerfstudio defaults) from clean training cameras only"}


def _nrm(N):
    return np.asarray(N["R"], float), np.asarray(N["t"], float), float(N["s"])


def normalize_c2w(c2w, N):
    R, t, s = _nrm(N)
    c2w = np.asarray(c2w, float)
    out = c2w.copy()
    out[..., :3, :3] = R @ c2w[..., :3, :3]
    out[..., :3, 3] = s * ((c2w[..., :3, 3] - t) @ R.T)
    return out


def denormalize_c2w(c2w_n, N):
    R, t, s = _nrm(N)
    c2w_n = np.asarray(c2w_n, float)
    out = np.zeros(c2w_n.shape[:-2] + (4, 4))
    out[..., 3, 3] = 1.0
    out[..., :3, :3] = R.T @ c2w_n[..., :3, :3]
    out[..., :3, 3] = (c2w_n[..., :3, 3] / s) @ R + t
    return out


def normalize_points(X, N):
    R, t, s = _nrm(N)
    return s * ((np.asarray(X, float) - t) @ R.T)
