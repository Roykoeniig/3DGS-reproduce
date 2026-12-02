# WP2 v2：3DGS 训练数据扰动耐受度实验

本目录实现 VAMR mini-project WP2 的 GPU 实验计划（`WP2_GPU_Runbook`，Protocol v2）。
在 TUM RGB-D 的 fr1/desk 与 fr3/long_office_household 上，对训练数据施加 8 种扰动，
用 Nerfstudio 1.1.5 splatfacto（默认设置）从头训练，测量**留出视角中保持干净图像质量的比例**
随**实测扰动强度**的变化，给出每种扰动的退化起点（onset）与崩塌区（collapse）。

> **状态（2026-12-03）**：离线自检与模拟后端全流程已通过（两种版本都已测）；nerfstudio 代码路径已在 CPU 上核对。
> **真实 GPU 训练尚未运行**，按[下一步](#2-下一步待办清单)先做冒烟测试。

提供两种可人工选择的版本：**自适应密度**（默认，与手册一致，扰动强度由验证结果决定）与
**固定密度**（事先规定的强度网格，见 [1.2](#12-两种版本自适应密度与固定密度)）。

本目录自成一体，不依赖也不修改仓库里的 INRIA 3DGS 代码。

## 目录

1. [实验组成与两种版本](#1-实验组成与两种版本)
2. [下一步（待办清单）](#2-下一步待办清单)
3. [环境要求](#3-环境要求)
4. [快速开始（离线，无需 GPU）](#4-快速开始离线无需-gpu)
5. [目录结构](#5-目录结构)
6. [命令行参考](#6-命令行参考)
7. [数据与输出格式](#7-数据与输出格式)
8. [基础代码与 Python 接口](#8-基础代码与-python-接口)
9. [协议实现要点](#9-协议实现要点)
10. [退出码与故障处理](#10-退出码与故障处理)
11. [设计决定（手册未写明处）](#11-设计决定手册未写明处)
12. [测试与验证状态](#12-测试与验证状态)
13. [参考](#13-参考)

## 1. 实验组成与两种版本

### 1.1 实验组成

| 序列 | 固定训练位姿 | 额外比较 |
|---|---|---|
| `fr1/desk`（stride 沿用 WP1，缺省 2） | 干净参考 + 8 条单扰动曲线 | 4 条位姿优化（SO3xR3）匹配曲线 + 3 张联合扰动图 |
| `fr3/long_office_household`（stride 4） | 自己的干净参考 + 同样 8 条单扰动曲线 | 单独报告 |

- 每个条件 30,000 步、从头训练；两条臂：`fixed`（camera optimizer `off`）与 `refine`（`SO3xR3`）。
- 每条臂 5 个干净参考（种子 0–4）；扰动强度与重复次数由驱动根据验证集自动决定。
- 手册估计：RTX 4070 上每次训练含评估 10–15 分钟，fr1 约 300–400 次、fr3 约 140 次，单任务共 3–6 天。

### 1.2 两种版本：自适应密度与固定密度

| | 自适应密度（`--sampling adaptive`，默认） | 固定密度（`--sampling fixed`） |
|---|---|---|
| 测哪些强度 | 从可分辨起点翻倍，在起点区间细分，越过起点找崩塌（手册 Protocol v2） | 只测网格文件里事先规定的强度，不细分、不外推 |
| 强度来源 | 根据验证结果实时决定 | [`configs/grid_tum.json`](configs/grid_tum.json)（见 1.3） |
| 重复次数 | 每个强度先跑种子 0、1；结论未定时加到最多 5 次 | 相同 |
| 位姿优化匹配 | 重放固定臂全部输入，再让优化臂自适应 | 重放固定臂全部输入，优化臂只跑同一网格 |
| 联合扰动 | 由单扰动曲线的起点区间定轴，2×2 起步再扩展 | 网格文件里每对 3×3 |
| 评分、报告、锁定 | 相同 | 相同 |
| 优点 | 起点附近测得密，GPU 时间花在过渡区 | 强度事先固定、各场景可直接对比、成本可预估 |

选择在工作目录**首次创建**时生效并冻结在 `rules.json` 里：同一工作目录不能换版本或换网格（会以退出码 1 拒绝）。
两种版本请用不同的工作目录（例如 `work_v2\` 与 `work_v2_fixed\`）；干净数据集可以共用。

### 1.3 固定密度的强度网格（TUM 640×480）

| 扰动 | 控制量 | 规定的强度 | 依据（估计值） |
|---|---|---|---|
| `pose_rot` | 每轴 σ [°] | 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.25, 0.4, 0.7, 1.0 | fx ≈ 520 px：0.01° 约 0.16 px，1° 约 16 px 平均重投影 |
| `pose_trans` | 每轴 σ [cm] | 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 4.0 | 深度约 1 m：0.02 cm 约 0.2 px，4 cm 约 36 px |
| `drift_scale` | 偏差 [%] | 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5, 5.0 | fr1 离起点最远约 1.5 m：0.05% 约 0.4 px，5% 约 40 px |
| `drift_yaw` | 偏差 [°/m] | 0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.2, 0.5, 1.0 | fr1 路程约 9 m：终点偏航 0.05°–9°；fr3 路程更长，过渡更早出现 |
| `blur` | 快门 [s] | 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.033 | fr1 约 0.4 m/s、23°/s：1 ms 约 0.3 px，33 ms 约 10 px |
| `exposure` | σ [EV] | 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.7, 1.0, 1.5 | 0.02 EV 约 1–2 DN；1.5 EV 时增益约 0.35–2.8 倍 |
| `noise` | σ（sRGB 0–1） | 0.004, 0.008, 0.012, 0.016, 0.024, 0.032, 0.048, 0.064, 0.1, 0.15 | 约 1–38 DN；v1 模拟报告的崩塌约 9 DN |
| `stride` | k | 2, 3, 4, 6, 8, 12, 16, 24, 32, 48 | fr1 训练帧相邻约 4 cm：k=2 约 7 cm，k=48 约 1.8 m |

联合扰动（每对 3×3，强度取自上表，仅 A、仅 B 的同种子运行可直接复用）：

| 对 | A 强度 | B 强度 |
|---|---|---|
| `pose_rot` × `blur` | 0.04, 0.1, 0.25 | 0.003, 0.0075, 0.015 |
| `pose_trans` × `blur` | 0.1, 0.3, 0.8 | 0.003, 0.0075, 0.015 |
| `exposure` × `noise` | 0.1, 0.2, 0.45 | 0.012, 0.024, 0.048 |

- 强度按对数间隔铺开，覆盖从"可忽略"到"明显失败"，在 v1 模拟报告的崩塌点附近更密。依据栏是按 TUM 内参与平均运动速度的粗略估计，作图横轴仍用实测强度。
- 超出共享上限的强度（例如平均重投影超过图宽 1/4、stride 保留不到 2 帧）自动跳过并记入停止原因。
- 估计成本：fr1 约 330–360 次训练（单扰动 158、匹配 80、联合 54、干净 10，加补充重复），fr3 约 180 次；按每次 10–15 分钟，单任务共约 3.5–5.5 天，与自适应版本相当。两种版本都跑则时间加倍。
- 要改网格：复制 `grid_tum.json` 后修改，用 `--grid` 指向新文件，并使用新的工作目录。

## 2. 下一步（待办清单）

以下与手册第 3 节一一对应。每次只执行一条命令，看完输出再继续；中断后用**原命令**重跑即可续上。

- [ ] **步骤 A：把代码带到 GPU 电脑**
- [ ] **步骤 A2：选择版本**（自适应、固定密度，或两者都跑）
- [ ] **步骤 B：环境与调度器检查**（手册步骤 0–1）
- [ ] **步骤 C：转换数据并做 GPU 冒烟测试**（步骤 2–3）
- [ ] **步骤 D：fr1 干净参考、检查、单扰动**（步骤 4–5）
- [ ] **步骤 E：fr3 干净参考、检查、单扰动**（步骤 6）
- [ ] **步骤 F：fr1 位姿优化与联合扰动**（步骤 7）
- [ ] **步骤 G：一致性重跑，直到不再安排训练**（步骤 8）
- [ ] **步骤 H：报告、锁定、打开测试集、打包**（步骤 9–11）
- [ ] **步骤 I：交回结果**

### 步骤 A：把代码带到 GPU 电脑

本目录目前**未提交 git**。二选一：

```bash
# 方式 1：提交到团队仓库，GPU 电脑上 git pull 后把 wp2_robustness_v2 复制到 C:\wp2\
git add wp2_robustness_v2 && git commit -m "Add WP2 v2 pipeline" && git push

# 方式 2：打包后在 GPU 电脑解压到 C:\wp2（得到 C:\wp2\wp2_robustness_v2\scripts\）
zip -r wp2_robustness_v2.zip wp2_robustness_v2
```

记下所用的提交号。生产开始后不要再改代码：代码指纹冻结在每个工作目录的 `rules.json` 里，改动会被拒绝。

### 步骤 A2：选择版本

- **自适应密度**（手册默认）：按下面步骤 B–H 原样执行。
- **固定密度**：在步骤 B 定义变量之后，再定义下面这组变量，并把步骤 D–H 中的
  `@fr1`、`$w1`、`@fr3`、`$w3` 换成 `@fr1f`、`$wf1`、`@fr3f`、`$wf3`，打包文件名改为 `WP2_v2_fixed_results_*.zip`：

```powershell
$wf1 = "$base\work_v2_fixed\fr1_desk"
$wf3 = "$base\work_v2_fixed\fr3_office"
$fr1f = @('--clean', $d1, '--work', $wf1, '--backend', 'ns', '--log_file', "$wf1\driver.log", '--sampling', 'fixed', '--grid', 'configs\grid_tum.json')
$fr3f = @('--clean', $d3, '--work', $wf3, '--backend', 'ns', '--log_file', "$wf3\driver.log", '--sampling', 'fixed', '--grid', 'configs\grid_tum.json')
```

- **两者都跑**：先完成一个版本的步骤 D–H，再用另一组变量重复；两个版本共用步骤 C 转换的数据和冒烟测试。
  驱动是"一个工作目录一个"，两个版本也可以在两个窗口里同时跑（各用 `--jobs 1`，注意显存）。

### 步骤 B：环境与调度器检查（手册步骤 0–1）

在 WP1 的 Anaconda PowerShell 中：

```powershell
$base = 'C:\wp2'
Set-Location "$base\wp2_robustness_v2"
$d1 = "$base\data_v2\fr1_desk"
$d3 = "$base\data_v2\fr3_office"
$w1 = "$base\work_v2\fr1_desk"
$w3 = "$base\work_v2\fr3_office"
$fr1 = @('--clean', $d1, '--work', $w1, '--backend', 'ns', '--log_file', "$w1\driver.log")
$fr3 = @('--clean', $d3, '--work', $w3, '--backend', 'ns', '--log_file', "$w3\driver.log")
$demo = @('--clean', 'demo_data\room_clean', '--work', "$base\selftest_v2", '--backend', 'sim')

python -c "import torch,nerfstudio,gsplat,cv2,matplotlib; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0))"
python -c "from importlib.metadata import version; print(version('nerfstudio'))"
ns-train --help
nvidia-smi
Get-PSDrive C
python scripts\selftest.py
python scripts\freeze_split.py --data demo_data\room_clean --check
python scripts\wp2_sweep.py all --modes clean single --kinds noise stride @demo --init configs\init_demo.json --jobs 2
```

**期望**：RTX 4070、Nerfstudio 1.1.5、C 盘空闲 ≥ 150 GB；`SELFTEST PASSED`；`SPLIT CHECK PASSED`；
演示最后打印 `all: finished (clean single)`（分数是模拟的）。

### 步骤 C：转换数据并做 GPU 冒烟测试（手册步骤 2–3）

```powershell
$tum = $env:WP2_TUM_ROOT
if (-not $tum) { $tum = Read-Host 'Parent folder of the two WP1 TUM sequences' }
$wp1meta = "$base\data\fr1_desk\transforms.json"
$s1 = 2
if (Test-Path $wp1meta) {
    $old = (Get-Content $wp1meta -Raw | ConvertFrom-Json).source.stride
    if ("$old" -match '^[1-9][0-9]*$') { $s1 = [int]$old }
}
python scripts\convert_tum.py --seq "$tum\rgbd_dataset_freiburg1_desk" --out $d1 --stride $s1
python scripts\convert_tum.py --seq "$tum\rgbd_dataset_freiburg3_long_office_household" --out $d3 --stride 4
python scripts\freeze_split.py --data $d1 --check
python scripts\freeze_split.py --data $d3 --check
python scripts\smoke_test_ns.py --clean $d1 --work "$base\smoke_v2"
```

**期望**：两次 `SPLIT CHECK PASSED`，记下打印的 split sha256 与 train/val/test 数量；冒烟测试最后打印 `SMOKE TEST PASSED`。

这是 `wp2/ns_train.py` 与 `wp2/ns_eval.py` 第一次在 CUDA 上运行。失败时停下，交回 `FAIL` 行以及
`smoke_v2\runs\clean\*\log_train.txt`、`log_eval.txt` 的最后 60 行。训练或评估代码改动后，换一个新的冒烟目录重跑。

### 步骤 D–F：训练与检查（手册步骤 4–7）

```powershell
function Get-WP2Jobs($work) {
    $msg = python scripts\suggest_jobs.py --work $work
    Write-Host $msg
    if ($LASTEXITCODE -eq 0 -and $msg -match 'use --jobs ([12])$') {
        return [int]$Matches[1]
    }
    throw 'Missing GPU-memory recommendation. Check the clean runs.'
}

# D. fr1 干净参考（串行）与单扰动
python scripts\wp2_sweep.py clean @fr1 --jobs 1
python scripts\record_env.py --work $w1
python scripts\check_clean.py --work $w1
$j1 = Get-WP2Jobs $w1
python scripts\wp2_sweep.py all --modes clean single @fr1 --jobs $j1

# E. fr3 干净参考与单扰动
python scripts\wp2_sweep.py clean @fr3 --jobs 1
python scripts\record_env.py --work $w3
python scripts\check_clean.py --work $w3
$j3 = Get-WP2Jobs $w3
python scripts\wp2_sweep.py all --modes clean single @fr3 --jobs $j3

# F. fr1 位姿优化与联合扰动
python scripts\wp2_sweep.py all --modes clean single matched joint @fr1 --jobs $j1
```

**期望**：

| 命令 | 应看到 |
|---|---|
| `wp2_sweep.py clean` | `clean[fixed] K=5`，最后 `clean: finished (clean)` |
| `record_env.py` | 实际 GPU 名称与代码指纹 |
| `check_clean.py` | 每个干净运行 `PASS ...`，最后 `CLEAN CHECK PASSED` |
| `Get-WP2Jobs` | 一行，以 `use --jobs 1` 或 `use --jobs 2` 结尾 |
| `wp2_sweep.py all` | 最后 `all: finished (...)`，括号内为所请求的模式 |

运行中用 `Get-Content "$w1\driver.log" -Tail 30`（或 `$w3`）查看进度；`status.json` 记录当前状态。

### 步骤 G：一致性重跑（手册步骤 8）

```powershell
python scripts\wp2_sweep.py all --modes clean single matched joint @fr1 --jobs $j1
python scripts\wp2_sweep.py all --modes clean single @fr3 --jobs $j3
```

重复，直到两条命令都打印 `trainings this invocation: 0`。

### 步骤 H：报告、锁定、打开测试集、打包（手册步骤 9–11）

```powershell
python scripts\report.py --work $w1 --name "fr1/desk"
python scripts\report.py --work $w3 --name "fr3/long_office_household"
python scripts\lock_manifest.py --work $w1 --require clean single matched joint
python scripts\lock_manifest.py --work $w3 --require clean single
```

检查两份 `report_val\summary.md` 是否包含每种计划的扰动与臂。两个清单都锁定之前，**不要打开任何 `sealed\` 内容**。
锁定后该目录不再接受训练。

```powershell
python scripts\report.py --work $w1 --name "fr1/desk" --split test
python scripts\report.py --work $w3 --name "fr3/long_office_household" --split test
python scripts\pack_results.py --work $w1 --out "$base\WP2_v2_results_fr1_desk.zip"
python scripts\pack_results.py --work $w3 --out "$base\WP2_v2_results_fr3_office.zip"
```

`--split test` 会先核对锁定后文件未变，再写开封记录 `test_opened.json`，然后读取 `sealed\`。

### 步骤 I：交回结果

- `WP2_v2_results_fr1_desk.zip`、`WP2_v2_results_fr3_office.zip`（检查点留在 GPU 电脑）
- 四份 summary 全文：两个工作目录下的 `report_val\summary.md` 与 `report_test\summary.md`
- `pack_results.py` 打印的统计：实际 GPU、运行数、`train_time_s` 之和（每个运行取最后一次尝试）、按类别的失败数、规则变更
- 偏差及原因（例如因显存改为 `--jobs 1`、中途中断等）

只报告已完成的测量。

## 3. 环境要求

| 用途 | 要求 |
|---|---|
| 生产（GPU） | WP1 的 Anaconda 环境：Python 3.10、torch 2.1.2+cu118、gsplat 1.4.0、nerfstudio 1.1.5（自带 opencv、matplotlib、open3d、torchmetrics、pytorch-msssim），无需额外安装 |
| 硬件 | RTX 4070 12 GB；C 盘启动时空闲 ≥ 150 GB（约 40 GB 图像副本 + 60 GB 精简检查点 + 余量），运行中 ≥ 30 GB |
| 离线自检/演示 | Python ≥ 3.10，`numpy<2`、`opencv-python-headless`、`matplotlib`；不需要 GPU 和 nerfstudio |
| 系统 | 电脑保持唤醒并接电源；路径中避免非 ASCII 字符和空格 |

## 4. 快速开始（离线，无需 GPU）

在 `wp2_robustness_v2/` 下：

```bash
python scripts/selftest.py                                   # 30 项检查，结尾 SELFTEST PASSED
python scripts/freeze_split.py --data demo_data/room_clean --check
python scripts/wp2_sweep.py all --modes clean single --kinds noise stride \
    --clean demo_data/room_clean --work /tmp/wp2_demo --backend sim --init configs/init_demo.json --jobs 2
python scripts/report.py --work /tmp/wp2_demo --name "demo/room"   # 输出到 /tmp/wp2_demo/report_val/

# 固定密度版本（演示网格，另一个工作目录）
python scripts/wp2_sweep.py all --modes clean single --kinds noise stride \
    --clean demo_data/room_clean --work /tmp/wp2_demo_fixed --backend sim --init configs/init_demo.json \
    --sampling fixed --grid configs/grid_demo.json --jobs 2
```

`--backend sim` 不训练，只按实测强度生成模拟分数，用来检查调度、报告与锁定流程。

## 5. 目录结构

```text
wp2_robustness_v2/
├── README.md
├── configs/
│   ├── init_demo.json        演示用规则覆盖（仅在工作目录首次创建时生效）
│   ├── grid_tum.json         固定密度版本的强度网格（TUM，附单位与依据）
│   └── grid_demo.json        固定密度版本的演示网格
├── demo_data/room_clean/     程序化房间（96×72，64 帧，已冻结），仅用于模拟后端
├── scripts/                  命令行入口（见第 6 节）
└── wp2/                      Python 包
    ├── protocol.py           协议常量、搜索上限、ns-train 参数、默认规则
    ├── common.py             JSON/哈希/日志/目录锁/图像读写
    ├── dataset.py            干净数据集读取、划分冻结与校验
    ├── geometry.py           旋转、插值、投影、刚体对齐、ATE/RPE、固定归一化
    ├── degradations.py       噪声、曝光增益、运动模糊
    ├── pointcloud.py         初始化点云 sparse_pc.ply
    ├── conditions.py         条件生成、实测强度、可分辨起点探测
    ├── stats_v2.py           干净参考、标定、判定、起点/崩塌、交互作用
    ├── planner.py            自适应采样（干净、单扰动、匹配、联合）
    ├── backends.py           ns 与 sim 后端
    ├── ns_train.py           子进程：nerfstudio 训练 + 精简检查点
    ├── ns_eval.py            子进程：核对、对齐、渲染、打分、密封测试集
    ├── driver.py             调度主循环、清单、状态与决策记录
    └── demo_scene.py         演示/自检用光线投射场景
```

## 6. 命令行参考

所有脚本在 `wp2_robustness_v2/` 下运行，`--help` 查看完整参数。

| 脚本 | 作用 | 主要参数 |
|---|---|---|
| `convert_tum.py` | TUM 序列 → 干净数据集，并冻结划分 | `--seq` `--out` `--stride`（默认 2）`--max_frames` `--max_dt 0.02` `--max_gap 0.05` `--camera fr1\|fr2\|fr3` |
| `freeze_split.py` | 冻结划分；`--check` 只校验 | `--data` `--check` |
| `wp2_sweep.py` | 驱动（见下表） | `clean` 或 `all --modes ...` |
| `smoke_test_ns.py` | GPU 冒烟测试 | `--clean` `--work`（必须为空）`--iters 2000` |
| `record_env.py` | 写 `env.json` 与 `env_trainer_config_clean_s0.yml` | `--work` |
| `check_clean.py` | 干净参考合理性检查 | `--work` |
| `suggest_jobs.py` | 按显存峰值建议并行数（只打印一行） | `--work` |
| `report.py` | 验证集或测试集报告 | `--work` `--name` `--split val\|test` `--clean` |
| `lock_manifest.py` | 锁定清单 | `--work` `--require <模式...>` |
| `pack_results.py` | 打包交回结果（不含检查点） | `--work` `--out` |
| `selftest.py` | 离线自检 | 无 |
| `make_demo.py` | 重新生成演示数据 | `--out` |

`wp2_sweep.py` 参数：

| 参数 | 说明 |
|---|---|
| `clean` / `all --modes clean single matched joint` | `clean` 只训练固定位姿臂的 5 个干净参考；`all` 按所列模式依次完成 |
| `--clean DIR` `--work DIR` | 已冻结的干净数据；工作目录（一个目录只允许一个驱动） |
| `--backend ns\|sim` | `ns`：nerfstudio（生产）；`sim`：模拟分数 |
| `--jobs N` | 并行训练数，按 `suggest_jobs.py` 的建议取 1 或 2 |
| `--log_file FILE` | 输出同时追加到日志文件 |
| `--kinds ...` | 只处理部分扰动（演示用） |
| `--max_runs N` `--max_hours H` | 本次调用的预算；用尽时打印 `budget reached` 并以 0 退出，原命令续跑 |
| `--sampling adaptive\|fixed` | 版本选择：自适应密度（新目录默认）或固定密度；首次创建时冻结，之后可省略 |
| `--grid FILE` | 固定密度的强度网格，默认 `configs/grid_tum.json`；只与 `--sampling fixed` 一起用 |
| `--init FILE` | 规则覆盖，只在工作目录首次创建时生效（演示用） |
| `--allow_rule_change` | 允许规则或代码变化，**不用于生产** |

## 7. 数据与输出格式

### 7.1 干净数据集（`convert_tum.py` 输出）

```text
data_v2/fr1_desk/
├── transforms.json      帧：file_path、depth_file_path、transform_matrix、timestamp、frame_id；内参；source.stride
├── images/frame_00000.png        RGB 8 位（fr1/fr2 已去畸变）
├── depth/frame_00000.png         uint16 毫米，已配准到 RGB，0 = 无效
├── trajectory.json      约 100 Hz 动捕真值（运动模糊用）
├── split.json           train / val / test 列表（i%8：0 验证，4 测试）
├── views.json           每个留出划分 3 个代表视角
├── normalization.json   由干净训练相机求出的固定归一化
└── split.lock.json      以上文件与全部图像/深度/位姿的哈希
```

位姿为相机到世界 4×4 矩阵（米），相机轴采用 OpenGL/nerfstudio 约定（x 右、y 上、z 后）。

### 7.2 工作目录（`--work`）

| 文件/目录 | 内容 |
|---|---|
| `rules.json` | 冻结的规则、代码指纹、约定说明 |
| `calibration.json` | 每条臂的验证集阈值（q_min、带宽、差运行 SSIM 降幅）与各扰动探测起点 |
| `decisions.jsonl` | 每次安排、探测、标定、状态变化的记录 |
| `state_<臂>_<扰动>.json`、`state_joint_<A>_<B>.json` | 每条曲线/联合图的强度、结论、停止原因 |
| `joint_axes.json` | 冻结的联合图坐标轴（fr1） |
| `conditions/<条件>/` | `condition.json`（设定与实测强度、输入哈希）、`transforms.json`、`sparse_pc.ply`、`images/` |
| `runs/<条件>/<臂>_s<种子>/` | `run.json`、`metrics.json`（验证集）、`poses.json`、`log_train.txt`、`log_eval.txt`、`renders/`、`sealed/`（测试集）、`ns/`（配置与精简检查点） |
| `manifest/`（`runs.json`、`runs.csv`、`checkpoints.json`）、`failures.csv` | 运行清单（CSV 每次尝试一行）、检查点表、失败记录 |
| `check_clean/`、`env.json`、`env_trainer_config_clean_s0.yml` | 干净检查、环境记录 |
| `report_val/`、`report_test/` | 报告（见下） |
| `manifest.lock.json`、`test_opened.json` | 锁定指纹、测试集开封记录 |

报告目录内容：`summary.md`、`onset_collapse.md/.csv`、`levels.csv`、`per_view.csv`、`trajectory.csv`、
`interaction.csv`，以及 `fig_curve_*`、`fig_scores_*`、`fig_trajectory_*`、`fig_joint_*`、`fig_renders_*` 图。

## 8. 基础代码与 Python 接口

各模块都可以单独导入，便于检查或扩展。以下示例在 `wp2_robustness_v2/` 下运行，使用自带的演示数据。

| 模块 | 主要接口 |
|---|---|
| `wp2.dataset` | `CleanData(root)`、`freeze(root)`、`check_frozen(root)` |
| `wp2.conditions` | `build_condition(clean, spec, seed, out_dir, rules)`、`cond_id(spec, seed)`、`Prober(clean, rules)` |
| `wp2.degradations` | `add_noise(img, sigma, rng)`、`apply_gain(img, gain)`、`motion_blur(img, depth, K, traj, t, exposure)` |
| `wp2.geometry` | `align_se3(src, dst)`、`ate(src, dst)`、`rpe(src, dst)`、`fixed_normalization(c2ws)`、`normalize_c2w(c2w, N)` |
| `wp2.stats_v2` | `Refs(clean_runs, views)`、`calibrate(refs)`、`classify(...)`、`verdict(flags)`、`analyze_curve(levels)`、`interaction(...)` |
| `wp2.protocol` | `default_rules(backend)`、`ns_train_args(...)`、`KINDS`、`MEASURE`、`CEILINGS` |

### 读取干净数据

```python
import sys; sys.path.insert(0, ".")
import numpy as np
from wp2.dataset import CleanData

clean = CleanData("demo_data/room_clean")
print(clean.split["counts"])              # {'train': 48, 'val': 8, 'test': 8}
f = clean.train_ids[10]
img, depth, c2w = clean.image(f), clean.depth(f), clean.c2w(f)  # uint8 RGB、公制深度 [m]、4×4 位姿
print(clean.views["val"])                 # 3 个代表验证视角
```

### 生成一个扰动条件并查看实测强度

```python
from wp2.protocol import default_rules
from wp2.conditions import build_condition, cond_id

rules = default_rules("sim")
spec, seed = {"noise": 0.02}, 0           # 可组合多种扰动，按协议顺序施加
rec = build_condition(clean, spec, seed, f"/tmp/wp2_api/{cond_id(spec, seed)}", rules)
print(rec["cond_id"], rec["measures"]["noise_dn_std"])   # noise_0.02_s0 约 5.1 DN
print(rec["ply"]["points"])               # 初始化点云的点数
```

### 探测可分辨起点

```python
from wp2.conditions import Prober

prober = Prober(clean, rules)
st = prober.start("pose_rot")             # 8 个探测帧上首次达到 0.5 DN / 平均梯度 [px]
print(st["start"], st["threshold"], st["unit"])
print(prober.measure("pose_rot", 1.0))    # σ = 1° 时的平均重投影误差 [px]
```

### 单独调用图像扰动

```python
from wp2.degradations import add_noise, motion_blur

noisy, n_clipped = add_noise(img, 0.02, np.random.default_rng(0))
blurred, st = motion_blur(img, depth, clean.K, clean.trajectory, clean.time(f), exposure=0.05)
print(st["valid_warp_coverage"], st["source_depth_valid"], st["disp"].mean())  # 覆盖率、源深度有效率、平均模糊 [px]
```

### 刚体对齐与轨迹误差

```python
from wp2.geometry import align_se3, ate, pose, so3_exp

P = np.stack([clean.c2w(x) for x in clean.train_ids])
T, info = align_se3(P, P)                 # 位姿相同 → 单位阵（零修正）
print(info["method"], ate(P, P))          # identity (0.0, 0.0)

T_true = pose(so3_exp([0.0, 0.0, 0.3]), [0.5, 0.0, 0.0])
T2, info2 = align_se3(P[:2], T_true @ P[:2])   # 只有两个相机：用朝向确定旋转
print(info2["method"], np.allclose(T2, T_true))  # orientation True
```

### 评分与判定

```python
from wp2.stats_v2 import Refs, calibrate, classify, verdict

views = clean.val_ids
rng = np.random.default_rng(0)
base = rng.uniform(0.75, 0.9, len(views))
clean_ssim = {s: dict(zip(views, base + rng.normal(0, 0.003, len(views)))) for s in range(5)}
refs = Refs(clean_ssim, views)            # 5 个干净参考 → 5 个留一参考集
cut = calibrate(refs)                     # q_min、带宽、已知坏输入检验
run = dict(zip(views, base - 0.02))       # 每个视角都低于参考
P_ = refs.pass_fraction(run)              # 对 5 个四参考集平均的通过率
print(cut["q_min"], cut["known_bad"]["rejected"], P_)
print(classify(P_, float(np.mean(base - 0.02)), cut, refs, p_lowest=P_))  # (stable, poor)
print(verdict([True, True]), verdict([True, False]))   # yes pending（一类领先 2 次才有结论）
```

## 9. 协议实现要点

### 9.1 划分与初始化

- 保留帧按时间编号，`i % 8 == 0` 为验证、`i % 8 == 4` 为最终测试、其余训练；扰动前冻结并哈希。
- 只扰动训练帧；验证/测试始终用干净图像与真值位姿。
- 每个条件的 `sparse_pc.ply` 只用该条件保留的训练 RGB、配准深度与实际输入位姿：每 4 像素取样、深度 ≤ 5 m、1 cm 体素、≤ 20 万点。

### 9.2 八种扰动

| 扰动 | 控制量 | 作图横轴（实测） | 搜索上限 |
|---|---|---|---|
| `pose_rot` | 每轴旋转 σ [°] | 角度 RMS 误差 [°] | σ ≤ 30°，平均重投影 ≤ 图宽/4 |
| `pose_trans` | 每轴平移 σ [cm] | 平移 RMS 误差 [cm] | σ ≤ 100 cm，同上 |
| `drift_scale` | 每步平移偏差 [%] | 实测尺度误差 [%] | ≤ 50 %，同上 |
| `drift_yaw` | 偏航偏差 [°/m] | 有符号累计偏航斜率 [°/m] | ≤ 90 °/m，同上 |
| `blur` | 快门时间 [s] | 平均模糊位移 [px] | ≤ 一个源帧间隔 |
| `exposure` | log₂ 增益 σ [EV] | 增益离散度 [EV] | ≤ 4 EV |
| `noise` | sRGB 0–1 上的 σ | 8 位图像噪声标准差 [DN] | ≤ 0.5 |
| `stride` | 每 k 帧保留 1 帧 | 相邻保留帧平均间距 [cm] | 至少保留 2 个训练帧 |

施加顺序为 stride → blur → exposure → noise → pose → drift，每个种子、每种扰动使用独立随机流。
`condition.json` 还记录最大误差、ATE、RPE、重投影误差、误差-路程曲线、增益范围、截断比例、模糊覆盖率等。

### 9.3 强度选择（只看验证集）

**自适应密度**（默认）：

1. **起点**：在 8 个训练帧上从极小值翻倍，取首个达到 0.5 DN RMS（几何类为 0.5 DN / 平均图像梯度 [px]）的强度；stride 从 2 开始。
2. **夹出退化**：每个强度先跑种子 0、1；结论未定时加重复，最多 5 次；稳定就翻倍。
3. **细分**：在"最后稳定"与"最先退化"之间取几何中点（stride 取中间整数）；要求实测间隔 ≥ 2 × 分辨率且实测范围不重叠。
4. **越过起点**：继续翻倍，直到出现两个相邻的可复现差设置；记录回升、反转与所有停止原因。未出现崩塌时报告最强测试值并注明 "not observed within tested inputs"。

**固定密度**（`planner.plan_grid`）：每个网格强度先跑网格种子（0、1），结论未定时按同样规则加重复（最多 5 次）；
超出上限的强度跳过；网格跑完即结束。起点区间与崩塌区由网格上的结论得出，精度等于网格间距。

### 9.4 评分与判定

- **视角通过**：该视角 SSIM ≥ 4 个参考中的最低值。扰动运行对 5 个四参考集分别计算通过率再平均。
- **稳定/退化**：通过率 ≥ q_min（干净留一通过率的最小值）为稳定；一类领先 2 次重复才是可复现结论，3–2 仍为 mixed。
- **差运行**：已退化，平均 SSIM ≤ 干净最小值 − 干净极差，且通过率不高于该扰动最低通过率加一个带宽（带宽 = max(干净通过率极差, 1/视角数)）。
- **测试集**：阈值全部取自验证集标定；每个测试视角使用它自己的干净参考。
- **联合扰动**：比较联合 SSIM 损失与两个单独损失之和；至少 2 个同种子完整四元组，且每个差值都超过干净 SSIM 极差、方向一致，才宣称交互。

### 9.5 手册"代码检查"五项修正

| 检查 | 实现 |
|---|---|
| 稀疏相机对齐 | `geometry.align_se3`：位姿相同直接返回单位阵；≤ 2 个或共线中心用相机朝向求旋转 |
| 累计偏航 | `conditions.signed_yaw_series`：逐帧有符号增量累加后拟合斜率 |
| 模糊覆盖率 | `degradations.motion_blur`：`valid_warp_coverage` 统计各采样时刻投影深度为正且查找坐标在画面内；`source_depth_valid` 单独记录 |
| 测试集判定 | 阈值只在验证集标定并存入 `calibration.json`，`report.py --split test` 原样复用；标定时检验能否拒绝已知坏输入；交互作用只用干净种子一致的四元组 |
| 训练坐标 | 固定归一化只由干净训练相机决定，所有条件与划分共用；nerfstudio 解析器设为 `none/none/False` |

## 10. 退出码与故障处理

| 信号 | 含义 | 处理 |
|---|---|---|
| 退出码 0 | `finished` 或 `budget reached` | 完成则进入下一步；预算用尽则在 GPU 配额内重跑原命令 |
| 退出码 1 | 用法、规则冻结、目录已锁定、标定无法拒绝坏输入 | 按打印信息处理；规则不一致时换新工作目录 |
| 退出码 2 | 导入失败或磁盘不足（启动 < 150 GB，运行中 < 30 GB） | 修正环境/路径后重试；其他错误保留文件并报告 |
| 退出码 3 | 点云或数据目录不符 | 停止，交回打印信息、`status.json` 与该运行的 `metrics.json` |
| 退出码 4 | 两个并行任务时显存不足 | 该场景改用 `--jobs 1` 重跑，之后保持 1 |
| 退出码 5 | 一轮失败（已自动重试一次） | 重跑一次；仍失败则交回所列 `log_train.txt`、`log_eval.txt` 的最后 60 行 |
| 退出码 130 | 被中断（Ctrl-C） | 原命令重跑即可续上 |
| `SMOKE TEST FAILED` / `CLEAN CHECK FAILED` | 冒烟或干净检查失败 | 停止；冒烟交回 FAIL 行与日志尾部，干净检查交回 `check_clean.json`、`check_clean.png` |
| `LOCK FAILED` | 有未完成的模式或缺文件 | 对该场景再跑一次一致性重跑后重试锁定 |

驱动把单任务显存不足、数据加载失败、数值发散与质量下降分开统计（见 `failures.csv`）；失败的种子先重试一次，再换替补种子。

## 11. 设计决定（手册未写明处）

- 重复种子 s 同时用于扰动随机流与训练（`--machine.seed` 与 `--pipeline.datamanager.train-cameras-sampling-seed`）。替补种子：单扰动从 100 起，干净参考从 5 起；联合图只用有干净参考的种子 0–4。
- 与 splatfacto 默认不同的只有日志/保存项：`--vis tensorboard`、关闭训练中评估、`--viewer.quit-on-train-completion True`、只存最终检查点；训练超参不变。检查点去掉优化器状态后保存（精简检查点）。
- 写给 nerfstudio 的 `cx, cy` 加 0.5（gsplat 以像素角为原点）；本包自己的投影用整数像素中心。
- 细分停止条件中的"分辨率"取可分辨起点的实测强度；每种扰动最多 16 个强度（GPU 预算）。
- 测试集"差运行"判据：验证集标定的 SSIM 降幅，相对于测试集干净参考的最小值。
- 联合图：可容忍对已退化时，对角线最多减半 3 次直到稳定，再在边界附近分别变动单轴；否则在可容忍对与退化对之间细分一次。
- 偏航漂移绕干净训练相机的平均上方向；运动模糊在线性光中积分，深度空洞用最近邻补齐，忽略遮挡。
- 固定密度版本不做可分辨起点探测；网格种子 0、1 加同样的可复现规则；整个网格写入 `rules.json` 冻结；联合网格每对 3×3，强度取自单扰动网格。
- 程序打印的信息使用 ASCII 英文，避免 Windows 重定向输出时出现编码错误；代码注释为中文。

## 12. 测试与验证状态

| 范围 | 方法 | 结果 |
|---|---|---|
| 五项代码检查修正、网格文件、TUM 转换、补洞、PLY、四元数 | `python scripts/selftest.py` | 36 项通过 |
| 自适应版本全流程（手册步骤 4–11） | 模拟后端，演示数据，四种模式 | 通过；共 291 次模拟训练，重跑不再安排训练 |
| 固定密度版本全流程 | 模拟后端，`grid_demo.json`，四种模式 | 通过；每条曲线恰好测完网格（结论未定处补重复），共 192 次，锁定、测试报告、打包均正常 |
| 版本冻结 | 在固定密度目录改用自适应或换网格 | 以退出码 1 拒绝 |
| 中断、预算、续跑 | 中途 Ctrl-C、`--max_runs 10` 后续跑 | 与一次跑完的运行集合和指标完全一致 |
| 失败处理 | 注入显存不足、未知错误、数据不符 | 退出码 4、5、3 与替补种子符合手册 |
| nerfstudio 代码路径 | nerfstudio 1.1.5 + CPU 版 torch（开发时核对，脚本未收入本目录） | ns-train 参数解析、默认超参、数据解析、点云初始化、精简检查点重新加载、优化后位姿读出均通过 |
| CUDA 训练与渲染 | — | **未验证**，由步骤 C 的冒烟测试首次验证 |

## 13. 参考

- `WP2_GPU_Runbook`（Protocol v2）：实验设计、评分规则与运行步骤的原始来源
- [Nerfstudio 安装文档](https://docs.nerf.studio/quickstart/installation.html)
- [gsplat 预编译轮子](https://docs.gsplat.studio/whl/gsplat/)
- [TUM RGB-D 数据集](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)
