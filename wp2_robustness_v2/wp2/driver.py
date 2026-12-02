"""调度主循环（scripts/wp2_sweep.py 调用）。

每一轮：读取全部已完成运行 → 标定（验证集）→ 规划下一批训练 → 并行执行 → 写清单。
退出码：0 完成/预算用尽；1 用法或规则问题；2 环境（导入、磁盘）；3 数据/点云不符；
4 两个并行任务时显存不足；5 一轮失败（已重试一次）；130 被中断。
"""
import argparse
import csv
import json
import shutil
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from . import protocol as P
from .backends import make_backend
from .common import (ROOT, DirLock, Log, append_jsonl, code_hash, fmt_level, free_gb, git_revision, now_iso, read_json,
                     round_sig, sha256_file, sha256_json, write_json)
from .conditions import Prober, build_condition, cond_id
from .dataset import CleanData, check_frozen
from .planner import (Context, Level, Rep, grid_level, joint_axes_for, plan_clean, plan_grid, plan_joint, plan_kind,
                      plan_matched, validate_grid)
from .stats_v2 import Refs, calibrate, classify

MODES = ["clean", "single", "matched", "joint"]
EXIT_USAGE, EXIT_ENV, EXIT_MISMATCH, EXIT_OOM2, EXIT_ROUND, EXIT_INT = 1, 2, 3, 4, 5, 130
VOLATILE = {"created", "clean_dataset_path", "rule_changes"}


class Fatal(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


class Work:
    """工作目录布局。"""

    def __init__(self, root):
        self.root = Path(root).resolve()

    def p(self, *a) -> Path:
        return self.root.joinpath(*a)

    def run_dir(self, arm, cond, seed) -> Path:
        return self.root / "runs" / cond / f"{arm}_s{int(seed)}"

    def cond_dir(self, cond) -> Path:
        return self.root / "conditions" / cond

    @property
    def locked(self) -> bool:
        return self.p("manifest.lock.json").exists()


def load_runs(work: Work):
    return [read_json(p) for p in sorted(work.root.glob("runs/*/*/run.json"))]


def deep_update(d, u):
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            deep_update(d[k], v)
        else:
            d[k] = v
    return d


# ---------------- 规则冻结 ----------------
DEFAULT_GRID = ROOT / "configs" / "grid_tum.json"


def freeze_rules(work: Work, backend, init_path, clean, allow_change, log, sampling=None, grid_path=None):
    """rules.json 在工作目录首次运行时写入；之后必须一致（代码指纹、采样方式与强度网格都算规则）。"""
    path = work.p("rules.json")
    have = read_json(path) if path.exists() else None
    base = have.get("init_overrides", {}) if have else {}
    if init_path:
        overrides = read_json(init_path)
    else:
        overrides = {k: v for k, v in base.items() if k not in ("sampling", "grid")}
    # 采样方式：命令行优先；未给出时沿用该目录已冻结的设置；新目录默认自适应
    s = sampling or base.get("sampling") or overrides.get("sampling") or "adaptive"
    overrides["sampling"] = s
    if s == "fixed":
        overrides["grid"] = read_json(grid_path) if grid_path else (base.get("grid") or read_json(DEFAULT_GRID))
    else:
        if grid_path:
            raise Fatal(EXIT_USAGE, "--grid needs --sampling fixed")
        overrides.pop("grid", None)
    want = deep_update(P.default_rules(backend), overrides)
    if s == "fixed":
        want["grid"] = overrides["grid"]  # 网格整体替换，不做逐键合并
        probs = validate_grid(want["grid"], want)
        if probs:
            raise Fatal(EXIT_USAGE, f"invalid fixed grid: {probs}")
    want["init_overrides"] = overrides
    want["clean_dataset"] = {"split_sha256": clean.split_hash, "normalization_sha256": clean.norm_hash,
                             "data_sha256": clean.lock["data_sha256"]}
    want["code_hash"] = code_hash()
    if have is None:
        write_json(path, dict(want, created=now_iso(), clean_dataset_path=str(clean.root), git=git_revision()))
        return want
    a = {k: v for k, v in have.items() if k not in VOLATILE | {"git"}}
    b = {k: v for k, v in want.items() if k not in VOLATILE}
    diff = sorted(k for k in set(a) | set(b) if sha256_json(a.get(k)) != sha256_json(b.get(k)))
    if diff:
        if not allow_change:
            raise Fatal(EXIT_USAGE, f"frozen rules differ in {diff} (rules.json). Use a fresh work folder; "
                                    "--allow_rule_change is not for production")
        log(f"WARNING: rule change accepted for {diff} (--allow_rule_change)")
        append_jsonl(work.p("decisions.jsonl"), {"time": now_iso(), "event": "rule_change", "keys": diff})
        changes = have.get("rule_changes", []) + [{"time": now_iso(), "keys": diff}]
        write_json(path, dict(want, created=have.get("created"), clean_dataset_path=str(clean.root),
                              git=git_revision(), rule_changes=changes))
    return want


# ---------------- 已完成运行的视图 ----------------
class DB:
    """split="val" 供调度；split="test" 只在清单锁定后由报告使用（读 sealed/）。"""

    def __init__(self, work: Work, clean: CleanData, rules, split="val"):
        self.work, self.clean, self.rules, self.split = work, clean, rules, split
        self.views = clean.val_ids if split == "val" else clean.test_ids
        self.runs = load_runs(work)
        self.by_key = {(r["arm"], r["cond_id"], int(r["seed"])): r for r in self.runs}
        self._cond, self._met = {}, {}

    def cond(self, cid):
        if cid not in self._cond:
            self._cond[cid] = read_json(self.work.cond_dir(cid) / "condition.json")
        return self._cond[cid]

    def metrics_path(self, r) -> Path:
        rd = self.work.run_dir(r["arm"], r["cond_id"], r["seed"])
        return rd / "metrics.json" if self.split == "val" else rd / "sealed" / "test_metrics.json"

    def metrics(self, r):
        k = r["run_id"]
        if k not in self._met:
            self._met[k] = read_json(self.metrics_path(r))
        return self._met[k]

    def view_ssim(self, r):
        return {v["id"]: v["ssim"] for v in self.metrics(r)["views"]}

    def state(self, arm, spec, seed):
        r = self.by_key.get((arm, cond_id(spec, seed), int(seed)))
        return r["status"] if r else None

    def clean_seeds(self, arm):
        rs = [r for r in self.runs if r["arm"] == arm and r["cond_id"] == "clean"]
        return {r["seed"] for r in rs if r["status"] == "ok"}, {r["seed"] for r in rs if r["status"] != "ok"}

    def refs(self, arm, n=5, seeds=None):
        """干净参考：验证时取前 5 个成功种子；测试时必须用标定时冻结的同一组种子。"""
        ok = sorted(seeds) if seeds is not None else sorted(self.clean_seeds(arm)[0])[:n]
        if len(ok) < n:
            return None
        return Refs({s: self.view_ssim(self.by_key[(arm, "clean", s)]) for s in ok}, self.views)

    def _levels(self, runs, keyf, levelf, refs, cut, measure_key):
        oks = [r for r in runs if r["status"] == "ok"]
        Ps = {r["run_id"]: refs.pass_fraction(self.view_ssim(r)) for r in oks}
        p_low = min(Ps.values()) if Ps else 0.0
        out = {}
        for r in runs:
            L = out.setdefault(keyf(r), Level(levelf(r)))
            if r["status"] != "ok":
                L.failed.add(int(r["seed"]))
                continue
            vs = self.view_ssim(r)
            ms = sum(vs[v] for v in refs.views) / len(refs.views)
            st, poor = classify(Ps[r["run_id"]], ms, cut, refs, p_low)
            meas = self.cond(r["cond_id"])["measures"].get(measure_key) if measure_key else None
            L.repeats.append(Rep(int(r["seed"]), Ps[r["run_id"]], ms, st, poor, meas))
        for L in out.values():
            L.finalize(self.rules)
        return out

    def levels(self, arm, kind, refs, cut):
        runs = [r for r in self.runs if r["arm"] == arm and list(r["spec"]) == [kind]]
        return self._levels(runs, lambda r: fmt_level(kind, r["spec"][kind]), lambda r: r["spec"][kind],
                            refs, cut, P.MEASURE[kind][0])

    def joint_levels(self, pair, refs, cut):
        A, B = pair
        runs = [r for r in self.runs if r["arm"] == "fixed" and set(r["spec"]) == {A, B}]
        return self._levels(runs, lambda r: (round_sig(r["spec"][A]), round_sig(r["spec"][B])),
                            lambda r: (r["spec"][A], r["spec"][B]), refs, cut, None)


# ---------------- 清单 ----------------
MANIFEST_FIELDS = ["run_id", "arm", "mode", "cond_id", "spec", "seed", "attempt", "latest", "status", "category",
                   "train_time_s", "eval_time_s", "gpu_peak_mb", "gpu_name", "n_gaussians", "measures",
                   "checkpoint", "started", "finished", "message"]


def write_manifest(work: Work):
    runs = load_runs(work)
    rows, fails, ckpts = [], [], {}
    for r in runs:
        meas = {}
        cj = work.cond_dir(r["cond_id"]) / "condition.json"
        if cj.exists():
            m = read_json(cj)["measures"]
            meas = {P.MEASURE[k][0]: m.get(P.MEASURE[k][0]) for k in r["spec"]}
        for i, a in enumerate(r["attempts"]):
            row = {k: a.get(k, r.get(k)) for k in MANIFEST_FIELDS}
            row.update(attempt=i + 1, latest=i == len(r["attempts"]) - 1, measures=meas, spec=r["spec"],
                       run_id=r["run_id"], arm=r["arm"], mode=r["mode"], cond_id=r["cond_id"], seed=r["seed"])
            rows.append(row)
            if a.get("status") != "ok":
                fails.append(row)
        if r["status"] == "ok" and r.get("checkpoint"):
            ckpts[r["run_id"]] = {"path": r["checkpoint"], "sha256": r.get("checkpoint_sha256"),
                                  "bytes": r.get("checkpoint_bytes")}
    write_json(work.p("manifest", "runs.json"), runs)
    write_json(work.p("manifest", "checkpoints.json"), ckpts)
    for name, data in (("manifest/runs.csv", rows), ("failures.csv", fails)):
        with open(work.p(*name.split("/")), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, MANIFEST_FIELDS)
            w.writeheader()
            for row in data:
                w.writerow({k: (json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v)
                            for k, v in row.items()})


def lock_hashes(work: Work) -> dict:
    """锁定时记录的文件指纹：规则、标定、决策、清单、状态、联合轴，以及每个密封测试文件。"""
    names = ["rules.json", "calibration.json", "decisions.jsonl", "manifest/runs.json", "manifest/checkpoints.json",
             "joint_axes.json"] + sorted(p.name for p in work.root.glob("state_*.json"))
    out = {n: sha256_file(work.p(*n.split("/"))) for n in names if work.p(*n.split("/")).exists()}
    for p in sorted(work.root.glob("runs/*/*/sealed/test_metrics.json")):
        out[p.relative_to(work.root).as_posix()] = sha256_file(p)
    return out


# ---------------- 驱动 ----------------
class Driver:
    def __init__(self, a, modes):
        self.a, self.modes = a, modes
        self.work = Work(a.work)
        self.log = Log(a.log_file)
        self.t_start = time.time()
        self.started = 0
        self.flags = {"oom2": None, "round_failed": None, "abort": None, "budget": False}
        self.cond_locks, self.cond_locks_lock = {}, threading.Lock()
        self.manifest_lock = threading.Lock()
        self.prober = None
        self.printed_k = {}

    # ---- 初始化 ----
    def setup(self):
        a, w = self.a, self.work
        if w.locked:
            raise Fatal(EXIT_USAGE, f"{w.root} is locked (manifest.lock.json): training is closed in this folder")
        w.root.mkdir(parents=True, exist_ok=True)
        self.dirlock = DirLock(w.p("driver.lock"))
        ok, info, problems = check_frozen(a.clean)
        if not ok:
            raise Fatal(EXIT_MISMATCH, f"clean data folder check failed: {problems}")
        self.clean = CleanData(a.clean)
        self.rules = freeze_rules(w, a.backend, a.init, self.clean, a.allow_rule_change, self.log,
                                  a.sampling, a.grid)
        r, c = self.rules, self.clean
        self.log(f"wp2_sweep {self.a.cmd} modes={self.modes} backend={a.backend} jobs={a.jobs} "
                 f"sampling={r['sampling']} work={w.root}")
        cnt = c.split["counts"]
        self.log(f"frozen split: train {cnt['train']} / val {cnt['val']} / test {cnt['test']}, "
                 f"split sha256 {c.split_hash[:16]}, views val {c.views['val']} test {c.views['test']}")
        self.log(f"code hash {code_hash()[:16]}")
        self.backend = make_backend(a.backend, r, c)
        problems = self.backend.check_env()
        if problems:
            raise Fatal(EXIT_ENV, f"environment check failed: {problems}")
        need = r["disk"]["start_gb"] if not w.p("manifest", "runs.json").exists() else r["disk"]["run_gb"]
        if free_gb(w.root) < need:
            raise Fatal(EXIT_ENV, f"insufficient disk: {free_gb(w.root):.0f} GB free < {need} GB")
        self.status("running")

    def status(self, state, **kw):
        write_json(self.work.p("status.json"), dict({"state": state, "cmd": self.a.cmd, "modes": self.modes,
                                                     "backend": self.a.backend, "jobs": self.a.jobs,
                                                     "trainings_this_invocation": self.started,
                                                     "updated": now_iso()}, **kw))

    def decide(self, **kw):
        append_jsonl(self.work.p("decisions.jsonl"), dict({"time": now_iso()}, **kw))

    # ---- 标定与探测（只用验证集）----
    def calibration(self, db, arm):
        refs = db.refs(arm)
        if refs is None:
            return None
        cut = calibrate(refs)
        path = self.work.p("calibration.json")
        cal = read_json(path) if path.exists() else {}
        stored = cal.get("arms", {}).get(arm)
        if stored is None:
            cal.setdefault("arms", {})[arm] = {"val": cut, "seeds": refs.seeds, "frozen": now_iso()}
            write_json(path, cal)
            self.decide(event="calibration", arm=arm, q_min=cut["q_min"], band_width=cut["band_width"],
                        poor_ssim_drop=cut["poor_ssim_drop"], known_bad=cut["known_bad"])
            self.log(f"calibration[{arm}] q_min {cut['q_min']:.3f} band {cut['band_width']:.3f} "
                     f"clean SSIM min {cut['clean_min']:.4f} range {cut['clean_range']:.4f}")
        elif sha256_json({k: stored["val"][k] for k in ("q_min", "band_width", "poor_ssim_drop")}) != \
                sha256_json({k: cut[k] for k in ("q_min", "band_width", "poor_ssim_drop")}):
            raise Fatal(EXIT_USAGE, f"calibration for arm {arm} changed after freezing")
        if not cut["known_bad"]["rejected"]:
            raise Fatal(EXIT_USAGE, f"clean threshold for arm {arm} does not reject a known-bad input "
                                    f"(q_min={cut['q_min']:.3f}); check the clean runs")
        return refs, cut

    def starts(self, kinds):
        path = self.work.p("calibration.json")
        cal = read_json(path) if path.exists() else {}
        probe = cal.setdefault("probe", {})
        todo = [k for k in kinds if k not in probe]
        if todo:
            for k in todo:
                probe[k] = self.get_prober().start(k)
                self.log(f"probe {k}: start {probe[k]['start']} ({probe[k]['method']})")
                self.decide(event="probe", kind=k, start=probe[k]["start"], method=probe[k]["method"],
                            threshold=probe[k].get("threshold"))
            cal = read_json(path) if path.exists() else {}
            cal["probe"] = dict(cal.get("probe", {}), **probe)
            write_json(path, cal)
        return probe

    def get_prober(self):
        if self.prober is None:
            self.prober = Prober(self.clean, self.rules)
        return self.prober

    # ---- 规划 ----
    def plan(self, db):
        r, modes = self.rules, self.modes
        kinds = [k for k in r["kinds"] if k in (self.a.kinds or r["kinds"])]
        arms = ["fixed"] + (["refine"] if "matched" in modes else [])
        jobs, sts = [], {}
        if "clean" in modes:
            for arm in arms:
                ok, failed = db.clean_seeds(arm)
                jobs += plan_clean(arm, ok, failed, r)
        need_fixed = any(m in modes for m in ("single", "matched", "joint"))
        cal = {arm: self.calibration(db, arm) for arm in arms}
        if jobs:
            return jobs, sts
        for arm in arms:
            ok, _ = db.clean_seeds(arm)
            if self.printed_k.get(arm) != len(ok):
                self.printed_k[arm] = len(ok)
                self.log(f"clean[{arm}] K={len(ok)}")
        if not need_fixed:
            return jobs, sts
        if cal["fixed"] is None:
            raise Fatal(EXIT_USAGE, "fixed-arm clean references missing: run 'wp2_sweep.py clean' first")
        grid = r["grid"] if r.get("sampling") == "fixed" else None
        starts = self.starts(kinds) if grid is None else {}  # 固定密度不需要探测起点
        ctx = Context(r, self.clean, self.get_prober(), starts)
        refs, cut = cal["fixed"]
        fixed = {}
        for k in kinds:
            lv = db.levels("fixed", k, refs, cut)
            j, st = plan_grid("single", "fixed", k, lv, grid["levels"][k], ctx) if grid else \
                plan_kind("single", "fixed", k, lv, ctx)
            fixed[k] = st
            sts[("fixed", k)] = st
            if "single" in modes:
                jobs += j
        if "matched" in modes:
            if cal["refine"] is None:
                raise Fatal(EXIT_USAGE, "refinement-arm clean references missing (need 'clean' in --modes)")
            rrefs, rcut = cal["refine"]
            for k in [k for k in r["matched_kinds"] if k in kinds]:
                j, st = plan_matched(k, db.levels("fixed", k, refs, cut), db.levels("refine", k, rrefs, rcut),
                                     fixed[k]["done"], ctx, grid["levels"][k] if grid else None)
                sts[("refine", k)] = st
                jobs += j
        if "joint" in modes:
            for A, B in r["joint_pairs"]:
                key = ("joint", f"{A}+{B}")
                if A not in kinds or B not in kinds:
                    continue
                if not (fixed[A]["done"] and fixed[B]["done"]):
                    sts[key] = {"mode": "joint", "pair": [A, B], "done": False, "phase": "waiting for single sweeps"}
                    continue
                axes = self.joint_axes(A, B, fixed, grid)
                ok, _ = db.clean_seeds("fixed")
                pts = [(a, b) for a in axes["A"]["levels"] for b in axes["B"]["levels"]] if grid else None
                j, st = plan_joint((A, B), axes, db.joint_levels((A, B), refs, cut),
                                   lambda spec, s: db.state("fixed", spec, s), ok, ctx, pts)
                sts[key] = st
                jobs += j
        uniq = {}
        for j in jobs:
            if db.by_key.get(j.key) is None:
                uniq.setdefault(j.key, j)
        return list(uniq.values()), sts

    def joint_axes(self, A, B, fixed, grid=None):
        """联合图的两轴在单扰动曲线完成后冻结一次（joint_axes.json）。

        自适应：取单扰动曲线的"最后可容忍/最先退化"；固定密度：直接用网格文件给出的强度。
        """
        path = self.work.p("joint_axes.json")
        data = read_json(path) if path.exists() else {}
        key = f"{A}+{B}"
        if key not in data:
            if grid:
                g = grid["joint"][key]
                data[key] = {"A": {"kind": A, "levels": [grid_level(A, x) for x in g["A"]]},
                             "B": {"kind": B, "levels": [grid_level(B, x) for x in g["B"]]},
                             "source": "fixed grid", "frozen": now_iso()}
                desc = f"{A} {data[key]['A']['levels']} x {B} {data[key]['B']['levels']}"
            else:
                data[key] = {"A": joint_axes_for(A, fixed[A]), "B": joint_axes_for(B, fixed[B]),
                             "source": "single-curve onset brackets", "frozen": now_iso()}
                desc = f"{A} {data[key]['A']['tol']}/{data[key]['A']['deg']}, " \
                       f"{B} {data[key]['B']['tol']}/{data[key]['B']['deg']}"
            write_json(path, data)
            self.decide(event="joint_axes", pair=key, axes=data[key])
            self.log(f"joint axes {key}: {desc}")
        return data[key]

    def write_states(self, sts):
        for key, st in sts.items():
            path = self.work.p("state_" + "_".join(key).replace("+", "_") + ".json")
            core = {k: st.get(k) for k in ("phase", "done", "stop_reasons", "analysis", "points")}
            core["verdicts"] = [(L["level"], L["verdict"], L["poor_verdict"], L["n"]) for L in st.get("levels", [])]
            dg = sha256_json(core)
            old = read_json(path) if path.exists() else {}
            if old.get("digest") != dg:
                self.decide(event="status", key=list(key), phase=st.get("phase"), done=st.get("done"),
                            stop_reasons=st.get("stop_reasons"), analysis=st.get("analysis"),
                            verdicts=core["verdicts"], points=st.get("points"))
            write_json(path, dict(st, digest=dg, updated=now_iso()))

    # ---- 执行 ----
    def cond_lock(self, cid):
        with self.cond_locks_lock:
            return self.cond_locks.setdefault(cid, threading.Lock())

    def execute(self, job):
        w, r, c = self.work, self.rules, self.clean
        cid = job.cond
        rd = w.run_dir(job.arm, cid, job.seed)
        if (rd / "run.json").exists():
            return read_json(rd / "run.json")
        record = {"run_id": f"{cid}/{job.arm}_s{job.seed}", "arm": job.arm, "mode": job.mode, "cond_id": cid,
                  "spec": job.spec, "seed": int(job.seed), "camera_optimizer": r["arms"][job.arm],
                  "backend": self.a.backend, "jobs": self.a.jobs, "reason": job.reason, "code_hash": code_hash(),
                  "iterations": r["ns"]["iterations"], "attempts": []}
        with self.cond_lock(cid):
            try:
                cond = build_condition(c, job.spec, job.seed, w.cond_dir(cid), r)
            except ValueError as e:
                record.update(status="failed", category="input", message=str(e), finished=now_iso())
                record["attempts"].append({"status": "failed", "category": "input", "message": str(e)})
                write_json(rd / "run.json", record)
                return record
        record["input_hash"] = cond["input_hash"]
        for attempt in (1, 2):
            if rd.exists():
                keep = rd.parent / f"{rd.name}.attempt{attempt - 1}"
                if attempt > 1:  # 保留上一次尝试的日志
                    if keep.exists():
                        shutil.rmtree(keep)
                    rd.rename(keep)
                else:
                    shutil.rmtree(rd)  # 上次被中断的半成品
            rd.mkdir(parents=True)
            t0 = now_iso()
            res = self.backend.run(rd, w.cond_dir(cid), int(job.seed), job.arm)
            if self.flags["abort"]:
                shutil.rmtree(rd, ignore_errors=True)
                return None
            res.update(started=t0, finished=now_iso())
            record["attempts"].append(res)
            if res["status"] == "ok":
                break
            cat = res.get("category")
            self.log(f"FAILED {record['run_id']} attempt {attempt}: {cat}: {res.get('message')}")
            if cat == "mismatch":
                record.update(status="failed", category=cat, message=res.get("message"))
                write_json(rd / "run.json", record)
                self.flags["abort"] = Fatal(EXIT_MISMATCH, f"{res.get('message')} (run {rd}; see metrics.json)")
                return record
            if cat == "oom" and self.a.jobs >= 2:  # 不记失败：用 --jobs 1 重跑同一种子
                shutil.rmtree(rd, ignore_errors=True)
                self.flags["oom2"] = rd
                return None
        last = record["attempts"][-1]
        record.update({k: last.get(k) for k in ("train_time_s", "eval_time_s", "gpu_peak_mb", "gpu_total_mb",
                                                "gpu_name", "n_gaussians", "checkpoint", "checkpoint_sha256",
                                                "ns_args", "category", "message")})
        record["checkpoint_bytes"] = last.get("bytes")
        record["status"] = last["status"]
        record["finished"] = now_iso()
        write_json(rd / "run.json", record)
        if record["status"] != "ok" and record.get("category") == "error":
            self.flags["round_failed"] = rd
        with self.manifest_lock:
            write_manifest(w)
        if record["status"] == "ok":
            m = read_json(rd / "metrics.json")["mean"]
            self.log(f"done   {record['run_id']}: val SSIM {m['ssim']:.4f} PSNR {m['psnr']:.2f} "
                     f"LPIPS {m['lpips']:.4f} (train {record.get('train_time_s') or 0:.0f} s)")
        return record

    def budget_hit(self):
        a = self.a
        return (a.max_runs is not None and self.started >= a.max_runs) or \
               (a.max_hours is not None and time.time() - self.t_start > a.max_hours * 3600)

    def run_round(self, jobs):
        pending = list(jobs)
        running = {}
        ex = ThreadPoolExecutor(max_workers=max(1, self.a.jobs))
        try:
            while pending or running:
                while pending and len(running) < max(1, self.a.jobs) and not any(
                        self.flags[k] for k in ("oom2", "round_failed", "abort")):
                    if self.budget_hit():
                        self.flags["budget"] = True
                        break
                    need = self.rules["disk"]["run_gb"]
                    if free_gb(self.work.root) < need:
                        self.flags["abort"] = Fatal(EXIT_ENV, f"insufficient disk during execution: "
                                                              f"{free_gb(self.work.root):.0f} GB < {need} GB")
                        break
                    j = pending.pop(0)
                    self.decide(event="schedule", mode=j.mode, arm=j.arm, spec=j.spec, seed=j.seed, cond=j.cond,
                                reason=j.reason)
                    self.log(f"start  {j.arm} {j.cond} seed {j.seed} ({j.mode}: {j.reason})")
                    running[ex.submit(self.execute, j)] = j
                    self.started += 1
                    self.status("running", running=[f"{x.arm} {x.cond} s{x.seed}" for x in running.values()])
                if not running:
                    break
                done, _ = wait(list(running), timeout=1.0, return_when=FIRST_COMPLETED)
                for f in done:
                    j = running.pop(f)
                    e = f.exception()
                    if e is not None:
                        self.log("".join(traceback.format_exception(type(e), e, e.__traceback__)))
                        self.flags["abort"] = e if isinstance(e, Fatal) else Fatal(
                            EXIT_ROUND, f"round failed in {j.arm} {j.cond} seed {j.seed}: {e!r}")
                if self.flags["abort"] and running:
                    self.backend.terminate_all()
        except KeyboardInterrupt:
            self.flags["abort"] = Fatal(EXIT_INT, "interrupted; rerun the same command to resume")
            self.backend.terminate_all()
            ex.shutdown(wait=False, cancel_futures=True)
            raise self.flags["abort"]
        ex.shutdown(wait=True)
        if self.flags["abort"]:
            raise self.flags["abort"]
        if self.flags["oom2"]:
            raise Fatal(EXIT_OOM2, f"out of memory with --jobs {self.a.jobs} ({self.flags['oom2']}); "
                                   "rerun the same command with --jobs 1 and keep one job for this scene")
        if self.flags["round_failed"]:
            rd = self.flags["round_failed"]
            raise Fatal(EXIT_ROUND, f"round failed twice: see {rd / 'log_train.txt'} and {rd / 'log_eval.txt'}")

    def main(self):
        self.setup()
        rnd = 0
        while True:
            db = DB(self.work, self.clean, self.rules)
            jobs, sts = self.plan(db)
            self.write_states(sts)
            waiting = [k for k, s in sts.items() if str(s.get("phase", "")).startswith("waiting") and not jobs]
            if not jobs:
                if waiting:
                    raise Fatal(EXIT_USAGE, f"blocked: {waiting} wait for single sweeps; include 'single' in --modes")
                break
            if self.budget_hit():
                self.flags["budget"] = True
            if self.flags["budget"]:
                break
            rnd += 1
            self.log(f"round {rnd}: {len(jobs)} training(s) planned")
            self.status("running", round=rnd, planned=len(jobs))
            self.run_round(jobs)
            if self.flags["budget"]:
                break
        with self.manifest_lock:
            write_manifest(self.work)
        label = " ".join(m for m in MODES if m in self.modes)
        if self.flags["budget"]:
            self.status("budget", message="budget reached")
            self.log(f"{self.a.cmd}: budget reached ({label}); rerun the same command to continue")
        else:
            self.status("finished", finished_modes=self.modes)
            self.log(f"{self.a.cmd}: finished ({label})")
        self.log(f"trainings this invocation: {self.started}")
        return 0


def parse(argv=None):
    ap = argparse.ArgumentParser(description="WP2 v2 adaptive sweep driver")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("clean", "all"):
        s = sub.add_parser(name)
        s.add_argument("--clean", required=True, help="frozen clean dataset folder")
        s.add_argument("--work", required=True, help="work folder (one driver per folder)")
        s.add_argument("--backend", choices=["ns", "sim"], default="ns")
        s.add_argument("--jobs", type=int, default=1)
        s.add_argument("--log_file", default=None)
        s.add_argument("--init", default=None, help="JSON overrides for rules (only when the work folder is created)")
        s.add_argument("--kinds", nargs="+", default=None, choices=P.KINDS)
        s.add_argument("--max_runs", type=int, default=None, help="budget: trainings in this invocation")
        s.add_argument("--max_hours", type=float, default=None, help="budget: wall-clock hours in this invocation")
        s.add_argument("--allow_rule_change", action="store_true", help="not for production")
        s.add_argument("--sampling", choices=["adaptive", "fixed"], default=None,
                       help="adaptive (default for a new work folder) or fixed grid; frozen per work folder")
        s.add_argument("--grid", default=None,
                       help="fixed-grid JSON (default configs/grid_tum.json); only with --sampling fixed")
        if name == "all":
            s.add_argument("--modes", nargs="+", required=True, choices=MODES)
    return ap.parse_args(argv)


def run_cli(argv=None) -> int:
    a = parse(argv)
    modes = ["clean"] if a.cmd == "clean" else [m for m in MODES if m in a.modes]
    d = Driver(a, modes)
    try:
        return d.main()
    except Fatal as e:
        d.log(f"ERROR (exit {e.code}): {e}")
        try:
            d.status("error", exit_code=e.code, message=str(e))
        except Exception:
            pass
        return e.code
    except KeyboardInterrupt:
        d.log("ERROR (exit 130): interrupted; rerun the same command to resume")
        return EXIT_INT
