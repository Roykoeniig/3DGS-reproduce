"""评分与判定。

阈值（q_min、差运行的 SSIM 降幅、带宽）只在验证集上用干净参考标定一次，存入 calibration.json；
测试集原样复用这些阈值，只有"参考"（每个测试视角自己的干净参考 SSIM）取自测试集的干净运行。
"""
import numpy as np


class Refs:
    """一条臂在某划分上的干净参考：5 个种子 × 每视角 SSIM。"""

    def __init__(self, clean_runs: dict, views):
        self.seeds = sorted(clean_runs)
        self.views = list(views)
        if len(self.seeds) < 2:
            raise ValueError("need at least 2 clean references")
        self.S = np.array([[clean_runs[s][v] for v in self.views] for s in self.seeds], float)
        # 留一参考集：去掉一个种子后其余 4 个在每个视角上的最低 SSIM
        self.loo_min = {s: np.min(np.delete(self.S, i, 0), axis=0) for i, s in enumerate(self.seeds)}
        self.clean_mean = {s: float(self.S[i].mean()) for i, s in enumerate(self.seeds)}
        self.clean_min = min(self.clean_mean.values())
        self.clean_range = max(self.clean_mean.values()) - self.clean_min
        # 每个干净运行对其余 4 个参考的通过率（图上标为 "leave-one-out, 4 references"）
        self.q_clean = {s: float(np.mean(self.S[i] >= self.loo_min[s])) for i, s in enumerate(self.seeds)}

    def pass_fraction(self, ssim: dict) -> float:
        """扰动运行：分别对 5 个四参考集计算通过率（SSIM ≥ 该视角最低参考），再取平均。"""
        x = np.array([ssim[v] for v in self.views], float)
        return float(np.mean([np.mean(x >= self.loo_min[s]) for s in self.seeds]))

    def view_pass(self, ssim: dict) -> dict:
        """每个视角在 5 个参考集中通过的比例（逐视角表用）。"""
        return {v: float(np.mean([ssim[v] >= self.loo_min[s][j] for s in self.seeds]))
                for j, v in enumerate(self.views)}


def calibrate(refs: Refs) -> dict:
    """验证集标定：q_min、带宽、差运行判据，并检验阈值能否拒绝已知坏输入。"""
    q = refs.q_clean
    q_min, q_range = min(q.values()), max(q.values()) - min(q.values())
    cut = {
        "q_min": q_min,
        "q_range": q_range,
        "band_width": max(q_range, 1.0 / len(refs.views)),
        "poor_ssim_drop": refs.clean_range,  # 差运行：平均 SSIM ≤ 干净最小值 − 干净极差
        "n_views": len(refs.views),
        "q_by_seed": {str(k): v for k, v in q.items()},
        "clean_mean_by_seed": {str(k): v for k, v in refs.clean_mean.items()},
        "clean_min": refs.clean_min,
        "clean_range": refs.clean_range,
    }
    # 已知坏输入：每个视角都比最低参考低一截 → 通过率 0，必须判为退化
    bad = {v: float(refs.S[:, j].min() - max(0.05, 10 * refs.clean_range)) for j, v in enumerate(refs.views)}
    pb = refs.pass_fraction(bad)
    cut["known_bad"] = {"pass_fraction": pb, "rejected": bool(pb < q_min)}
    return cut


def classify(P, mean_ssim, cut, refs: Refs, p_lowest):
    """单次重复：stable = 通过率 ≥ q_min；poor = 退化且 SSIM 低于干净下限一截且接近该扰动最低通过率。"""
    stable = P >= cut["q_min"]
    poor = (not stable) and mean_ssim <= refs.clean_min - cut["poor_ssim_drop"] \
        and P <= p_lowest + cut["band_width"]
    return bool(stable), bool(poor)


def verdict(flags, min_rep=2, max_rep=5, lead=2) -> str:
    """一类领先 ≥2 次才算可复现：yes / no；5 次仍分不出为 mixed；否则 pending（需加重复）。"""
    n, a = len(flags), int(sum(flags))
    b = n - a
    if n >= min_rep and a - b >= lead:
        return "yes"
    if n >= min_rep and b - a >= lead:
        return "no"
    return "mixed" if n >= max_rep else "pending"


def stability(flags, rules) -> str:
    v = verdict(flags, rules["min_repeats"], rules["max_repeats"], rules["lead"])
    return {"yes": "stable", "no": "degraded"}.get(v, v)


def analyze_curve(levels) -> dict:
    """levels：按强度升序的 dict（level、verdict、poor_verdict）。求起点区间、低性能区、回升。"""
    out = {"last_stable": None, "first_degraded": None, "collapse": None, "low_region": [],
           "reversals": [], "recoveries": [], "mixed_in_bracket": [], "strongest": None}
    if not levels:
        return out
    out["strongest"] = levels[-1]["level"]
    deg = [L for L in levels if L["verdict"] == "degraded"]
    d1 = deg[0]["level"] if deg else None
    out["first_degraded"] = d1
    st = [L["level"] for L in levels if L["verdict"] == "stable" and (d1 is None or L["level"] < d1)]
    out["last_stable"] = st[-1] if st else None
    if d1 is not None:
        out["reversals"] = [L["level"] for L in levels if L["level"] > d1 and L["verdict"] == "stable"]
        lo = out["last_stable"] if out["last_stable"] is not None else -np.inf
        out["mixed_in_bracket"] = [L["level"] for L in levels if lo < L["level"] < d1]
        above = [L for L in levels if L["level"] >= d1]
        for a, b in zip(above[:-1], above[1:]):  # 两个相邻的可复现差设置 → 低性能区
            if a["poor_verdict"] == "yes" and b["poor_verdict"] == "yes":
                out["collapse"] = a["level"]
                break
        if out["collapse"] is not None:
            after = [L for L in above if L["level"] >= out["collapse"]]
            out["low_region"] = [L["level"] for L in after if L["poor_verdict"] == "yes"]
            out["recoveries"] = [L["level"] for L in after
                                 if L["poor_verdict"] == "no" or L["verdict"] == "stable"]
    return out


def interaction(quartets, clean_range) -> dict:
    """联合 SSIM 损失与两个单独损失之和的差（I = ΔAB − ΔA − ΔB）。

    只用同种子完整四元组，且四元组里的干净运行种子必须一致；
    至少 2 个四元组、每个 |I| 都超过干净 SSIM 极差且方向一致，才宣称存在交互。
    """
    rows, valid = [], []
    for q in quartets:
        ok = all(q.get(k) is not None for k in ("clean", "a", "b", "ab")) and q.get("clean_seed") == q.get("seed")
        r = dict(q, complete=ok)
        if ok:
            la, lb, lab = q["clean"] - q["a"], q["clean"] - q["b"], q["clean"] - q["ab"]
            r.update(loss_a=la, loss_b=lb, loss_ab=lab, interaction=lab - (la + lb))
            valid.append(r)
        rows.append(r)
    I = [r["interaction"] for r in valid]
    claim = "insufficient quartets"
    if len(valid) >= 2:
        if all(abs(x) > clean_range for x in I) and (all(x > 0 for x in I) or all(x < 0 for x in I)):
            claim = "synergistic (joint loss > sum)" if I[0] > 0 else "antagonistic (joint loss < sum)"
        else:
            claim = "no interaction beyond clean SSIM range"
    return {"rows": rows, "n_complete": len(valid), "claim": claim, "clean_range": clean_range}
