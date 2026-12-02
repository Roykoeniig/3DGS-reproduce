"""自适应采样（只看验证集）：干净参考、单扰动、位姿优化匹配、联合扰动。

所有决定都从已完成的运行重新推出（无隐藏状态），因此中断后用原命令重跑即可续上。
"""
import math
from dataclasses import dataclass, field

from . import protocol as P
from .common import fmt_level, round_sig
from .conditions import canon_spec, ceiling, cond_id
from .stats_v2 import analyze_curve, stability, verdict


@dataclass
class Job:
    mode: str
    arm: str
    spec: dict
    seed: int
    reason: str

    @property
    def cond(self):
        return cond_id(self.spec, self.seed)

    @property
    def key(self):
        return (self.arm, self.cond, int(self.seed))


@dataclass
class Rep:
    seed: int
    P: float
    mean_ssim: float
    stable: bool
    poor: bool
    measure: float


@dataclass
class Level:
    level: float
    repeats: list = field(default_factory=list)
    failed: set = field(default_factory=set)
    verdict: str = "pending"
    poor_verdict: str = "pending"

    def finalize(self, rules):
        self.repeats.sort(key=lambda r: r.seed)
        self.verdict = stability([r.stable for r in self.repeats], rules)
        self.poor_verdict = verdict([r.poor for r in self.repeats], rules["min_repeats"], rules["max_repeats"],
                                    rules["lead"])
        return self

    @property
    def seeds(self):
        return {r.seed for r in self.repeats}

    def mstats(self):
        m = [r.measure for r in self.repeats if r.measure is not None and math.isfinite(r.measure)]
        if not m:
            return float("nan"), float("nan"), float("nan")
        return sum(m) / len(m), min(m), max(m)

    def as_dict(self):
        mean, lo, hi = self.mstats()
        return {"level": self.level, "verdict": self.verdict, "poor_verdict": self.poor_verdict,
                "n": len(self.repeats), "n_stable": sum(r.stable for r in self.repeats),
                "n_poor": sum(r.poor for r in self.repeats), "failed_seeds": sorted(self.failed),
                "measure_mean": mean, "measure_min": lo, "measure_max": hi,
                "repeats": [r.__dict__ for r in self.repeats]}


class Context:
    def __init__(self, rules, clean, prober, starts):
        self.rules, self.clean, self.prober, self.starts = rules, clean, prober, starts
        self._within = {}

    def ceiling(self, kind):
        return ceiling(kind, self.clean, self.rules)

    def within(self, kind, level):
        """固定网格用：强度是否在共享搜索上限内（几何类还要平均重投影 ≤ 图宽/4）。结果缓存。"""
        key = (kind, fmt_level(kind, level))
        if key not in self._within:
            ceil = self.ceiling(kind)
            if level > ceil * (1 + 1e-9):
                self._within[key] = (False, f"above input bound {ceil:.4g}")
            elif kind in P.GEOMETRIC and not self.prober.reproj_ok(kind, level):
                self._within[key] = (False, "mean reprojection above image width / 4")
            else:
                self._within[key] = (True, None)
        return self._within[key]

    def next_up(self, kind, top):
        """翻倍（夹到上限）；几何类还要满足平均重投影 ≤ 图宽/4，必要时二分找到最大可行值。"""
        ceil = self.ceiling(kind)
        if kind == "stride":
            c = int(min(2 * int(top), ceil))
            return (c, None) if c > top else (None, "input bound: stride ceiling (>= 2 training frames)")
        c = round_sig(min(2.0 * top, ceil))
        if c <= top:
            return None, "input bound: configured ceiling"
        if kind in P.GEOMETRIC and not self.prober.reproj_ok(kind, c):
            lo, hi = top, c
            for _ in range(14):
                mid = math.sqrt(lo * hi)
                lo, hi = (mid, hi) if self.prober.reproj_ok(kind, mid) else (lo, mid)
            c = round_sig(lo)
            if c <= top * (1 + 1e-6):
                return None, "input bound: mean reprojection ceiling (image width / 4)"
        return c, None


def next_seed(L: Level, rules, reserved=(), pool=None):
    """下一个重复种子：先用 0–4；每个失败（已重试一次）的标准种子可换一个 100 起的替补。"""
    used = L.seeds | L.failed | set(reserved)
    std = list(pool if pool is not None else rules["repeat_seeds"])
    for s in std:
        if s not in used:
            return s
    if pool is not None:
        return None
    n_fail = len(L.failed & set(std))
    n_repl = len([s for s in used if s >= P.REPLACEMENT_SEED0])
    if n_repl < n_fail:
        s = P.REPLACEMENT_SEED0
        while s in used:
            s += 1
        return s
    return None


def _repeat_jobs(mode, arm, kind, L, rules, need):
    jobs, reserved = [], set()
    for _ in range(need):
        s = next_seed(L, rules, reserved)
        if s is None:
            break
        reserved.add(s)
        jobs.append(Job(mode, arm, canon_spec({kind: L.level}), s, f"repeat ({L.verdict}/{L.poor_verdict})"))
    return jobs


def repeats_needed(L: Level, rules, settle_poor=False) -> int:
    n = len(L.repeats)
    if n >= rules["max_repeats"]:
        return 0
    if n < rules["min_repeats"]:
        return rules["min_repeats"] - n
    if L.verdict == "pending":
        return 1
    if settle_poor and L.verdict == "degraded" and L.poor_verdict == "pending":
        return 1
    return 0


def plan_kind(mode, arm, kind, levels: dict, ctx: Context):
    """单扰动曲线：起点 → 翻倍找退化 → 区间细分 → 越过起点找连续两个差设置。"""
    rules = ctx.rules
    start = ctx.starts[kind]["start"]
    lv = sorted(levels.values(), key=lambda L: L.level)
    st = {"mode": mode, "arm": arm, "kind": kind, "start": start, "phase": "start", "done": False,
          "stop_reasons": [], "levels": [L.as_dict() for L in lv]}
    two = rules["repeat_seeds"][:rules["min_repeats"]]
    if not lv:
        return [Job(mode, arm, canon_spec({kind: start}), s, "resolvable start") for s in two], st
    an = analyze_curve([L.as_dict() for L in lv])
    st["analysis"] = an
    d1 = an["first_degraded"]
    # 1) 补重复：结论未定的强度（越过起点后还要判定"差"）
    jobs, blocked = [], []
    for L in lv:
        if len(L.failed) >= 3 and len(L.repeats) < rules["min_repeats"]:
            blocked.append(L.level)
            continue
        need = repeats_needed(L, rules, settle_poor=d1 is not None and L.level >= d1)
        jobs += _repeat_jobs(mode, arm, kind, L, rules, need)
    if jobs:
        st["phase"] = "repeats"
        return jobs, st
    if blocked:
        st["stop_reasons"].append(f"failures: no result at levels {blocked} after retries and replacement seeds")
    cap = len(lv) >= rules["max_levels_per_kind"]
    top = lv[-1].level
    # 2) 夹出退化：结果仍在干净波动内就翻倍
    if d1 is None:
        st["phase"] = "bracket"
        if cap:
            return _done(st, "GPU allocation: level cap reached before reproducible degradation")
        c, why = ctx.next_up(kind, top)
        if c is None:
            return _done(st, f"onset not observed within tested inputs ({why})")
        return [Job(mode, arm, canon_spec({kind: c}), s, "bracket: double while stable") for s in two], st
    # 3) 细分起点区间 [最后稳定, 最先退化]
    st["phase"] = "refine"
    s_lvl = an["last_stable"]
    if s_lvl is None:
        st["stop_reasons"].append("refine: degraded already at the resolvable start (onset <= start)")
    elif an["mixed_in_bracket"]:
        st["stop_reasons"].append(f"refine: uncertainty, mixed verdict inside bracket at {an['mixed_in_bracket']}")
    else:
        S = levels[_key(levels, s_lvl)]
        D = levels[_key(levels, d1)]
        ok, why, m = refine_candidate(kind, S, D, levels, start)
        if ok and not cap:
            return [Job(mode, arm, canon_spec({kind: m}), s, "refine: midpoint of onset bracket") for s in two], st
        st["stop_reasons"].append("refine: " + (why if not ok else "GPU allocation: level cap"))
    # 4) 越过起点：找两个相邻的可复现差设置
    st["phase"] = "past_onset"
    if an["collapse"] is not None:
        return _done(st, "low-performance region: two consecutive reproducibly poor settings")
    if cap:
        return _done(st, "collapse not observed within tested inputs (GPU allocation: level cap)")
    c, why = ctx.next_up(kind, top)
    if c is None:
        return _done(st, f"collapse not observed within tested inputs ({why})")
    return [Job(mode, arm, canon_spec({kind: c}), s, "past onset: double to find collapse") for s in two], st


def _done(st, reason):
    st["stop_reasons"].append(reason)
    st["done"] = True
    return [], st


# ---------------- 固定密度（预先规定的强度网格）----------------
def grid_level(kind, x):
    return int(x) if kind == "stride" else round_sig(float(x))


def validate_grid(grid, rules) -> list:
    """检查网格文件：8 种扰动齐全、强度为正且升序、联合网格的对与协议一致。返回问题列表。"""
    probs = []
    lv = grid.get("levels", {})
    for k in rules["kinds"]:
        xs = lv.get(k)
        if not xs:
            probs.append(f"levels.{k} missing or empty")
            continue
        if any(x <= 0 for x in xs) or list(xs) != sorted(set(xs)):
            probs.append(f"levels.{k} must be positive, unique and ascending")
        if k == "stride" and any(int(x) != x or x < 2 for x in xs):
            probs.append("levels.stride must be integers >= 2")
    unknown = set(lv) - set(rules["kinds"])
    if unknown:
        probs.append(f"unknown kinds in levels: {sorted(unknown)}")
    for A, B in rules["joint_pairs"]:
        j = grid.get("joint", {}).get(f"{A}+{B}")
        if not j or not j.get("A") or not j.get("B"):
            probs.append(f"joint.{A}+{B} needs non-empty A and B lists")
    if not grid.get("seeds") or len(grid["seeds"]) < rules["min_repeats"]:
        probs.append(f"seeds must list at least {rules['min_repeats']} seeds")
    return probs


def plan_grid(mode, arm, kind, levels: dict, grid, ctx: Context):
    """固定密度：只测网格里的强度。每个强度先跑网格种子；结论未定时按同样规则加重复（最多 5 次）。

    超出共享上限的强度跳过并记录原因；网格跑完即结束，不再细分或外推。
    """
    rules = ctx.rules
    g = rules["grid"]
    seeds = [int(s) for s in g["seeds"]]
    extend = bool(g.get("extend_repeats", True))
    lv = sorted(levels.values(), key=lambda L: L.level)
    an = analyze_curve([L.as_dict() for L in lv])
    d1 = an["first_degraded"]
    st = {"mode": mode, "arm": arm, "kind": kind, "sampling": "fixed", "grid": list(grid), "phase": "fixed grid",
          "done": False, "stop_reasons": [], "levels": [L.as_dict() for L in lv], "analysis": an}
    jobs, skipped = [], []
    for x in (grid_level(kind, v) for v in grid):
        ok, why = ctx.within(kind, x)
        if not ok:
            skipped.append(f"{x} ({why})")
            continue
        L = levels.get(fmt_level(kind, x)) or Level(x)
        if len(L.failed) >= 3 and len(L.repeats) < rules["min_repeats"]:
            skipped.append(f"{x} (failures after retries and replacement seeds)")
            continue
        spec = canon_spec({kind: x})
        todo = [s for s in seeds if s not in L.seeds and s not in L.failed]
        jobs += [Job(mode, arm, spec, s, "fixed grid") for s in todo]
        if todo:
            continue
        if extend:  # 与自适应版本相同的可复现规则
            need = repeats_needed(L, rules, settle_poor=d1 is not None and x >= d1)
        else:  # 只补齐失败的网格种子
            need = max(0, len(seeds) - len(L.repeats))
        reserved = set()
        for _ in range(need):
            s = next_seed(L, rules, reserved)
            if s is None:
                break
            reserved.add(s)
            jobs.append(Job(mode, arm, spec, s, f"fixed grid repeat ({L.verdict}/{L.poor_verdict})"))
    if skipped:
        st["stop_reasons"].append("skipped grid levels: " + ", ".join(skipped))
    if jobs:
        return jobs, st
    st["stop_reasons"].append("fixed grid complete; " + ("low-performance region: two consecutive reproducibly poor "
                                                         "settings" if an["collapse"] is not None
                                                         else "collapse not observed within tested inputs"))
    st["done"] = True
    return [], st


def _key(levels, lvl):
    return min(levels, key=lambda k: abs(levels[k].level - lvl))


def refine_candidate(kind, S: Level, D: Level, levels, start):
    """连续量：几何中点，且实测间隔 ≥ 2×分辨率、实测范围不重叠；stride：严格介于两者之间的整数。"""
    if kind == "stride":
        a, b = int(S.level), int(D.level)
        if b - a < 2:
            return False, "resolution: adjacent integer strides", None
        m = min(max(int(round(math.sqrt(a * b))), a + 1), b - 1)
        return True, None, m
    s_mean, _, s_hi = S.mstats()
    d_mean, d_lo, _ = D.mstats()
    res = levels[_key(levels, start)].mstats()[0] if levels else float("nan")  # 分辨率：可分辨起点的实测强度
    gap = d_mean - s_mean
    if not (math.isfinite(gap) and math.isfinite(res)) or gap < 2 * abs(res):
        return False, f"resolution: measured gap {gap:.4g} < 2 x resolution {abs(res):.4g}", None
    if s_hi >= d_lo:
        return False, "resolution: realized severity ranges overlap", None
    m = round_sig(math.sqrt(S.level * D.level))
    if not (S.level < m < D.level):
        return False, "resolution: midpoint not distinct", None
    return True, None, m


# ---------------- 干净参考 ----------------
def plan_clean(arm, ok_seeds, failed_seeds, rules):
    """每条臂 5 个独立种子（0–4）；失败的种子用 5、6… 替补。"""
    need = len(rules["clean_seeds"]) - len(ok_seeds)
    jobs, s = [], 0
    pool = list(rules["clean_seeds"]) + list(range(max(rules["clean_seeds"]) + 1, max(rules["clean_seeds"]) + 6))
    for s in pool:
        if need <= 0:
            break
        if s in ok_seeds or s in failed_seeds:
            continue
        jobs.append(Job("clean", arm, {}, s, "clean reference"))
        need -= 1
    return jobs


# ---------------- 位姿优化匹配 ----------------
def plan_matched(kind, fixed_levels, refine_levels, fixed_done, ctx, grid=None):
    """先逐一重放固定臂所有成功的 (强度, 种子)，再让优化臂自适应（固定密度时只跑同一网格）；
    新设置都配一个固定臂运行。"""
    st = {"mode": "matched", "arm": "refine", "kind": kind, "done": False, "stop_reasons": []}
    if not fixed_done:
        st["phase"] = "waiting for fixed-arm sweep"
        return [], st
    jobs = []
    for L in sorted(fixed_levels.values(), key=lambda x: x.level):
        R = refine_levels.get(_match(refine_levels, L.level))
        for r in L.repeats:
            if R is None or (r.seed not in R.seeds and r.seed not in R.failed):
                jobs.append(Job("matched", "refine", canon_spec({kind: L.level}), r.seed, "replay fixed-arm input"))
    if jobs:
        st["phase"] = "replay"
        return jobs, st
    if grid is not None:
        rj, rst = plan_grid("matched", "refine", kind, refine_levels, grid, ctx)
    else:
        rj, rst = plan_kind("matched", "refine", kind, refine_levels, ctx)
    out = []
    for j in rj:
        out.append(j)
        F = fixed_levels.get(_match(fixed_levels, j.spec[kind]))
        if F is None or (j.seed not in F.seeds and j.seed not in F.failed):
            out.append(Job("matched", "fixed", j.spec, j.seed, "fixed-pose pair for refinement setting"))
    rst["phase"] = "refine-arm " + rst.get("phase", "")
    return out, rst


def _match(levels, lvl):
    for k, L in levels.items():
        if abs(L.level - lvl) <= 1e-9 * max(1.0, abs(lvl)):
            return k
    return None


# ---------------- 联合扰动 ----------------
def joint_axes_for(kind, fixed_status):
    """取单扰动曲线的"最后可容忍"与"最先可复现退化"设置；缺失时用已测强度回退并注明。"""
    an = fixed_status.get("analysis") or {}
    lv = [L["level"] for L in fixed_status.get("levels", [])]
    tol, deg, note = an.get("last_stable"), an.get("first_degraded"), []
    if tol is None:
        tol = min(lv)
        note.append("no reproducibly stable level: lowest tested used as tolerable")
    if deg is None:
        deg = max(lv)
        note.append("no reproducibly degraded level: strongest tested used")
    if deg <= tol:
        deg = max([x for x in lv if x > tol], default=tol * 2)
        note.append("degraded axis moved above tolerable")
    return {"kind": kind, "tol": tol, "deg": deg, "notes": note}


def _gm(a, b):
    return round_sig(math.sqrt(a * b))


def joint_points(axes, point_verdict, rules):
    """2×2 网格；若可容忍对已退化：对角线逐次减半直到稳定，再在边界附近分别变动单轴；否则在可容忍对与退化对之间细分一次。"""
    A, B = axes["A"], axes["B"]
    pts = [(a, b) for a in (A["tol"], A["deg"]) for b in (B["tol"], B["deg"])]
    if any(point_verdict(p) == "pending" for p in pts):
        return pts
    base = (A["tol"], B["tol"])
    if point_verdict(base) == "degraded":
        prev = base
        for k in range(1, rules["joint_halvings"] + 1):
            p = (round_sig(A["tol"] / 2 ** k), round_sig(B["tol"] / 2 ** k))
            pts.append(p)
            v = point_verdict(p)
            if v == "pending":
                return pts
            if v == "stable":
                pts += [(prev[0], p[1]), (p[0], prev[1])]
                break
            prev = p
    else:
        pts += [(_gm(A["tol"], A["deg"]), B["tol"]), (A["tol"], _gm(B["tol"], B["deg"])),
                (_gm(A["tol"], A["deg"]), _gm(B["tol"], B["deg"]))]
    return list(dict.fromkeys(pts))


def plan_joint(pair, axes, joint_levels, run_state, clean_ok_seeds, ctx, points=None):
    """联合图：每个网格点、每个种子都要一套同种子四元组（干净、仅 A、仅 B、A+B）。

    joint_levels: {(a, b): Level}（A+B 运行）；run_state(spec, seed) → "ok" / "failed" / None（固定臂）。
    联合重复只用有干净参考的种子 0–4，保证每个四元组都有匹配的干净种子。
    points：固定密度时直接给出全部网格点；否则按自适应规则由 axes 推出。
    """
    rules = ctx.rules
    A, B = pair
    pool = [s for s in rules["repeat_seeds"] if s in clean_ok_seeds]

    def jl(p):
        return joint_levels.get((round_sig(p[0]), round_sig(p[1])))

    def pv(p):
        L = jl(p)
        return L.verdict if L is not None else "pending"

    pts = [(round_sig(a), round_sig(b)) for a, b in points] if points is not None else joint_points(axes, pv, rules)
    jobs, rows = [], []
    for p in pts:
        L = jl(p) or Level(p)
        spec_ab = canon_spec({A: p[0], B: p[1]})
        reserved = set()
        for _ in range(repeats_needed(L, rules)):
            s = next_seed(L, rules, reserved, pool)
            if s is None:
                break
            reserved.add(s)
            jobs.append(Job("joint", "fixed", spec_ab, s, "joint A+B"))
        for s in sorted(L.seeds | reserved):  # 四元组的单独成员（同种子）
            for spec in (canon_spec({A: p[0]}), canon_spec({B: p[1]})):
                if run_state(spec, s) is None:
                    jobs.append(Job("joint", "fixed", spec, s, "joint quartet single member"))
        rows.append({"point": list(p), "verdict": L.verdict, "n": len(L.repeats), "seeds": sorted(L.seeds)})
    uniq = {j.key: j for j in jobs}
    st = {"mode": "joint", "pair": list(pair), "axes": axes, "points": rows, "done": not uniq,
          "stop_reasons": [] if uniq else ["all grid points have verdicts and complete quartets"]}
    return list(uniq.values()), st
