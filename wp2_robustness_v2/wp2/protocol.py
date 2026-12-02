"""WP2 协议 v2 的固定规则。改这里就是改协议：生产中需新的工作目录（或 --allow_rule_change）。

单位约定
  pose_rot    控制量：每轴旋转向量标准差 σ [deg]；实测：角度 RMS 误差 [deg]
  pose_trans  控制量：每轴平移标准差 σ [cm]；实测：平移 RMS 误差 [cm]
  drift_scale 控制量：每步相对平移偏差 [%]；实测：尺度误差 [%]
  drift_yaw   控制量：每米偏航偏差 [deg/m]；实测：有符号累计偏航斜率 [deg/m]
  blur        控制量：快门时间 [s]；实测：平均模糊位移 [px]
  exposure    控制量：log2 增益标准差 [EV]；实测：增益离散度 [EV]
  noise       控制量：sRGB 0–1 上的高斯 σ；实测：存储 8 位图像的噪声标准差 [DN]
  stride      控制量：每 k 帧保留 1 帧；实测：相邻保留帧平均间距 [cm]

WP1 的耦合模型（v2 拆成独立的两条曲线，只作对照，不进生产扫描）：
  pose(k)  = pose_rot σ=k° + pose_trans σ=2k cm
  drift(d) = drift_scale d% + drift_yaw 0.05·d °/m（从第一帧起积分）
"""

PROTOCOL = "WP2 protocol v2"

# ---- 划分：保留帧按时间编号 i，i%8==0 验证，i%8==4 最终测试，其余训练 ----
SPLIT_MOD = 8
VAL_RESIDUE = 0
TEST_RESIDUE = 4
N_REP_VIEWS = 3  # 每个留出划分固定 3 个代表视角

# ---- 扰动种类 ----
KINDS = ["pose_rot", "pose_trans", "drift_scale", "drift_yaw", "blur", "exposure", "noise", "stride"]
GEOMETRIC = ["pose_rot", "pose_trans", "drift_scale", "drift_yaw"]
IMAGE = ["blur", "exposure", "noise"]
MATCHED_KINDS = list(GEOMETRIC)  # 位姿优化臂只重放这四种
JOINT_PAIRS = [("pose_rot", "blur"), ("pose_trans", "blur"), ("exposure", "noise")]
# 施加顺序：stride → blur → exposure → noise → pose → drift
APPLY_ORDER = ["stride", "blur", "exposure", "noise", "pose_rot", "pose_trans", "drift_scale", "drift_yaw"]
STOCHASTIC = {"noise", "exposure", "pose_rot", "pose_trans"}  # 结果依赖随机种子
KIND_CODE = {k: i + 1 for i, k in enumerate(APPLY_ORDER)}  # 每种扰动独立随机流的编号

# 作图横轴：每种扰动的实测强度（condition.json 里的键）与单位
MEASURE = {
    "pose_rot": ("rot_rms_deg", "rotation RMS error [deg]"),
    "pose_trans": ("trans_rms_cm", "translation RMS error [cm]"),
    "drift_scale": ("scale_error_pct", "realized scale error [%]"),
    "drift_yaw": ("yaw_slope_deg_per_m", "cumulative signed yaw [deg/m]"),
    "blur": ("blur_mean_px", "mean blur displacement [px]"),
    "exposure": ("ev_spread", "log2-gain spread [EV]"),
    "noise": ("noise_dn_std", "realized noise std [DN]"),
    "stride": ("sep_mean_cm", "mean neighbour separation [cm]"),
}
CONTROL_UNIT = {
    "pose_rot": "sigma deg/axis", "pose_trans": "sigma cm/axis", "drift_scale": "bias %",
    "drift_yaw": "bias deg/m", "blur": "shutter s", "exposure": "sigma EV", "noise": "sigma (0-1 sRGB)",
    "stride": "keep every k-th",
}

# ---- 搜索上限（共享边界，不是性能阈值）----
CEILINGS = {
    "noise": 0.5, "exposure": 4.0, "blur": None,  # blur：一个源帧间隔（由数据集给出）
    "pose_rot": 30.0, "pose_trans": 100.0, "drift_scale": 50.0, "drift_yaw": 90.0,
}
REPROJ_CEILING_FRAC = 0.25  # 平均重投影误差 ≤ 图像宽度的 1/4
MIN_TRAIN_FRAMES = 2

# ---- 自适应采样 ----
PROBE_FRAMES = 8
PROBE_DN = 0.5  # 可分辨起点：0.5 DN RMS（几何类：0.5 DN / 平均图像梯度 [px]）
PROBE_BASE = {  # 探测阶梯的起始值，逐次翻倍
    "noise": 1e-4, "exposure": 1e-3, "blur": 1e-4, "pose_rot": 1e-4,
    "pose_trans": 1e-4, "drift_scale": 1e-4, "drift_yaw": 1e-4,
}
STRIDE_START = 2

ARMS = {"fixed": "off", "refine": "SO3xR3"}  # 臂名 → splatfacto camera optimizer 模式
CLEAN_SEEDS = [0, 1, 2, 3, 4]
REPEAT_SEEDS = [0, 1, 2, 3, 4]
REPLACEMENT_SEED0 = 100  # 失败种子的替补从 100 开始
MIN_REPEATS = 2
MAX_REPEATS = 5
LEAD = 2  # 一类领先 2 次重复才算可复现结论


def default_rules(backend: str) -> dict:
    """写入 rules.json 的全部设置。--init 只能在工作目录首次创建时覆盖其中的键。"""
    return {
        "protocol": PROTOCOL,
        "backend": backend,
        # 采样方式：adaptive（自适应密度，默认）或 fixed（固定密度，强度网格见 rules["grid"]）
        "sampling": "adaptive",
        "kinds": list(KINDS),
        "matched_kinds": list(MATCHED_KINDS),
        "joint_pairs": [list(p) for p in JOINT_PAIRS],
        "apply_order": list(APPLY_ORDER),
        "arms": dict(ARMS),
        "clean_seeds": list(CLEAN_SEEDS),
        "repeat_seeds": list(REPEAT_SEEDS),
        "min_repeats": MIN_REPEATS,
        "max_repeats": MAX_REPEATS,
        "lead": LEAD,
        "ceilings": dict(CEILINGS),
        "reproj_ceiling_frac": REPROJ_CEILING_FRAC,
        "min_train_frames": MIN_TRAIN_FRAMES,
        "probe": {"frames": PROBE_FRAMES, "dn": PROBE_DN, "base": dict(PROBE_BASE), "stride_start": STRIDE_START},
        "start": {},  # 可选：按种类指定起点（跳过探测），只用于演示
        "max_levels_per_kind": 16,  # GPU 预算：每种扰动最多测试的强度数
        "joint_halvings": 3,
        # 初始化点云：每 4 像素采样、1 cm 体素、≤20 万点、深度 ≤5 m
        "init": {"pixel_step": 4, "voxel_m": 0.01, "max_points": 200000, "max_depth_m": 5.0},
        "eval": {"min_accumulation": 0.5},
        "clean_check": {"max_shift_px": 3.0, "depth_ratio_tol": 0.05, "min_psnr": 15.0, "min_coverage": 0.5},
        # Nerfstudio 训练：splatfacto 默认超参；只改日志/保存相关项（不影响训练结果）
        "ns": {"method": "splatfacto", "iterations": 30000},
        "disk": {"start_gb": 150 if backend == "ns" else 0, "run_gb": 30 if backend == "ns" else 0},
        "conventions": {
            "poses": "camera-to-world 4x4, OpenGL/nerfstudio camera axes (x right, y up, z back), metres, "
                     "TUM mocap world frame; TUM quaternions (camera optical frame) converted by right-multiplying diag(1,-1,-1)",
            "intrinsics": "transforms.json of the clean data: OpenCV pixel-centre convention; condition folders for "
                          "nerfstudio/gsplat store cx+0.5, cy+0.5 (pixel-corner convention)",
            "depth": "uint16 PNG in millimetres, registered to RGB, 0 = invalid; metric depth = value * 0.001",
            "normalization": "one similarity transform from the clean training cameras (nerfstudio 'up'/'poses'/auto-scale "
                             "rule) reused for every condition and split; nerfstudio parser set to none/none/False",
            "rendered_depth": "splatfacto expected depth (RGB+ED) divided by the normalization scale -> metres",
        },
    }


def ns_train_args(rules: dict, data_dir, out_dir, seed: int, camera_opt: str) -> list:
    """ns-train 参数。训练超参全部用 splatfacto 默认；种子同时用于模型与相机采样顺序。

    --vis tensorboard + 关闭训练中评估：与默认 vis=viewer 一样不在训练中评估，且不占端口。
    --viewer.quit-on-train-completion True：否则无 viewer 时训练结束会报错。
    --steps-per-save = 总步数：只保存最终检查点（中途检查点无用，省磁盘写入）。
    数据解析器 none/none/False：不让 nerfstudio 用全部位姿重新归一化（固定归一化由我们写入）。
    """
    it = int(rules["ns"]["iterations"])
    return [
        rules["ns"]["method"],
        "--data", str(data_dir),
        "--output-dir", str(out_dir),
        "--experiment-name", "wp2",
        "--timestamp", "run",
        "--max-num-iterations", str(it),
        "--steps-per-save", str(it),
        "--machine.seed", str(int(seed)),
        "--pipeline.datamanager.train-cameras-sampling-seed", str(int(seed)),
        "--pipeline.model.camera-optimizer.mode", camera_opt,
        "--vis", "tensorboard",
        "--steps-per-eval-batch", "0",
        "--steps-per-eval-image", "0",
        "--steps-per-eval-all-images", "0",
        "--viewer.quit-on-train-completion", "True",
        "nerfstudio-data",
        "--orientation-method", "none",
        "--center-method", "none",
        "--auto-scale-poses", "False",
        "--load-3D-points", "True",
    ]


def expand_wp1(kind: str, level: float) -> dict:
    """WP1 耦合模型 → v2 的单独扰动（仅供对照）。"""
    if kind == "pose":
        return {"pose_rot": level, "pose_trans": 2.0 * level}
    if kind == "drift":
        return {"drift_scale": level, "drift_yaw": 0.05 * level}
    raise ValueError(kind)
