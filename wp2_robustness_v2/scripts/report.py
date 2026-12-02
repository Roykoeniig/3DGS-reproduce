"""汇总报告。验证集随时可出；测试集只在清单锁定后出（先写开封记录，再读 sealed/）。

python scripts/report.py --work W --name "fr1/desk"               → W/report_val/
python scripts/report.py --work W --name "fr1/desk" --split test  → W/report_test/
测试集沿用验证集标定的全局阈值，不重新计算；每个测试视角用它自己的干净参考。
"""
import argparse
import csv
import getpass
import math
import socket
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from wp2 import protocol as P  # noqa: E402
from wp2.common import code_hash, imread_rgb, imread_u16, now_iso, read_json, sha256_file, write_json  # noqa: E402
from wp2.dataset import CleanData  # noqa: E402
from wp2.driver import DB, Work, lock_hashes  # noqa: E402
from wp2.stats_v2 import analyze_curve, interaction  # noqa: E402

COLOR = {"fixed": "#1f77b4", "refine": "#d62728"}
LABEL = {"fixed": "fixed poses (camera optimizer off)", "refine": "pose refinement (SO3xR3)"}
MKEYS = ["ssim", "psnr", "lpips", "depth_mae", "depth_rmse", "depth_absrel", "depth_coverage"]


def fnum(x, nd=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{x:.{nd}g}" if isinstance(x, float) else str(x)


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r)) if rows else ["empty"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: fnum(v, 6) if isinstance(v, float) else v for k, v in r.items()})


def open_test(work: Work, out_dir: Path):
    """测试集开封：必须已锁定、锁定后文件未变；写开封记录。"""
    lp = work.p("manifest.lock.json")
    if not lp.exists():
        raise SystemExit("REPORT ERROR: manifest.lock.json missing; lock the manifest before opening the test split")
    lock = read_json(lp)
    now = lock_hashes(work)
    changed = sorted(k for k in set(now) | set(lock["files"]) if now.get(k) != lock["files"].get(k))
    if changed:
        raise SystemExit(f"REPORT ERROR: files changed after locking: {changed[:10]}")
    rec_path = work.p("test_opened.json")
    rec = read_json(rec_path) if rec_path.exists() else {"openings": []}
    rec["openings"].append({"time": now_iso(), "host": socket.gethostname(), "user": getpass.getuser(),
                            "lock_sha256": sha256_file(lp), "report_dir": str(out_dir), "code_hash": code_hash()})
    write_json(rec_path, rec)


class Report:
    def __init__(self, a):
        self.a = a
        self.work = Work(a.work)
        self.rules = read_json(self.work.p("rules.json"))
        self.cal = read_json(self.work.p("calibration.json"))
        self.clean = CleanData(a.clean or self.rules["clean_dataset_path"])
        self.split = a.split
        self.out = self.work.p(f"report_{self.split}")
        self.out.mkdir(exist_ok=True)
        if self.split == "test":
            open_test(self.work, self.out)
        self.db = DB(self.work, self.clean, self.rules, self.split)
        self.arms = [arm for arm in ("fixed", "refine") if arm in self.cal.get("arms", {})]
        self.refs = {arm: self.db.refs(arm, seeds=self.cal["arms"][arm]["seeds"]) for arm in self.arms}
        self.cut = {arm: self.cal["arms"][arm]["val"] for arm in self.arms}  # 验证集阈值，原样使用
        self.sim = self.rules.get("backend") == "sim"

    # ---- 数据整理 ----
    def ok_runs(self, arm, spec_kinds):
        return [r for r in self.db.runs if r["arm"] == arm and r["status"] == "ok" and set(r["spec"]) == set(spec_kinds)]

    def clean_mean(self, arm):
        rs = [self.db.by_key[(arm, "clean", s)] for s in self.cal["arms"][arm]["seeds"]]
        return {k: float(np.nanmean([self.db.metrics(r)["mean"][k] for r in rs])) for k in MKEYS}, rs

    def kind_table(self, arm, kind):
        """一条曲线：每个强度的重复结论、实测强度和平均指标。"""
        levels = self.db.levels(arm, kind, self.refs[arm], self.cut[arm])
        lv = sorted(levels.values(), key=lambda L: L.level)
        base, _ = self.clean_mean(arm)
        rows = []
        for L in lv:
            rs = [r for r in self.ok_runs(arm, [kind]) if abs(r["spec"][kind] - L.level) <= 1e-9 * max(1, L.level)]
            ms = [self.db.metrics(r) for r in rs]
            d = L.as_dict()
            row = {"arm": arm, "kind": kind, "level": L.level, "control": P.CONTROL_UNIT[kind],
                   "measure": P.MEASURE[kind][1], "measure_mean": d["measure_mean"], "measure_min": d["measure_min"],
                   "measure_max": d["measure_max"], "n": d["n"], "n_stable": d["n_stable"], "n_poor": d["n_poor"],
                   "verdict": d["verdict"], "poor_verdict": d["poor_verdict"],
                   "pass_fraction_mean": float(np.mean([r.P for r in L.repeats])) if L.repeats else float("nan"),
                   "failed_seeds": " ".join(map(str, d["failed_seeds"]))}
            for k in MKEYS:
                v = float(np.nanmean([m["mean"][k] for m in ms])) if ms else float("nan")
                row[k] = v
                row["d_" + k] = v - base[k]
            for k in ("ssim", "psnr", "lpips"):
                row["unaligned_" + k] = float(np.nanmean([m["mean_unaligned"][k] for m in ms])) if ms else float("nan")
            for k in ("ate_before_cm", "ate_after_cm"):
                row[k] = float(np.nanmean([m["poses"][k] for m in ms])) if ms else float("nan")
            rows.append(row)
        return lv, rows, analyze_curve([L.as_dict() for L in lv])

    def run_at(self, arm, kind, level):
        rs = [r for r in self.ok_runs(arm, [kind]) if abs(r["spec"][kind] - level) <= 1e-9 * max(1, level)]
        return min(rs, key=lambda r: r["seed"]) if rs else None

    def run_dir(self, r):
        return self.work.run_dir(r["arm"], r["cond_id"], r["seed"])

    # ---- 图 ----
    def fig_curve(self, kind, data):
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        xs_all = [L.mstats()[0] for arm in data for L in data[arm][0] if math.isfinite(L.mstats()[0])]
        pos = [x for x in xs_all if x > 0]
        logx = len(pos) == len(xs_all) and len(pos) > 1
        x_clean = min(pos) / 2 if logx else 0.0
        for ai, (arm, (lv, rows, an)) in enumerate(data.items()):
            c = COLOR[arm]
            xs, ys = [], []
            for L in lv:
                for r in L.repeats:
                    ax.scatter(r.measure, r.P, s=18, color=c, alpha=0.55, edgecolors="none")
                xs.append(L.mstats()[0])
                ys.append(np.mean([r.P for r in L.repeats]) if L.repeats else np.nan)
            ax.plot(xs, ys, "-", color=c, lw=1.6, label=LABEL[arm])
            q = list(self.refs[arm].q_clean.values())
            xq = x_clean * (1.12 ** ai if logx else 1) + (0 if logx else 0.02 * ai * (max(xs_all) or 1))
            ax.scatter([xq] * len(q), q, marker="D", s=26, color=c, edgecolors="k", linewidths=0.5, zorder=4,
                       alpha=0.8)
            ax.axhline(self.cut[arm]["q_min"], color=c, ls=":", lw=1)
            if arm == "fixed" and an["first_degraded"] is not None:
                xd = self._mx(lv, an["first_degraded"])
                xs_ = self._mx(lv, an["last_stable"]) if an["last_stable"] is not None else x_clean
                ax.axvspan(xs_, xd, color=c, alpha=0.08, label="onset bracket (fixed)")
            if an["collapse"] is not None:
                ax.axvline(self._mx(lv, an["collapse"]), color=c, ls="--", lw=1)
        ax.annotate("clean: leave-one-out,\n4 references", (x_clean, 1.07), fontsize=7, ha="center", va="bottom")
        if logx:
            ax.set_xscale("log")
        ax.set_ylim(-0.03, 1.2)
        ax.set_xlabel(P.MEASURE[kind][1] + " (measured)")
        ax.set_ylabel(f"fraction of {self.split} views retaining clean SSIM")
        ax.set_title(f"{self.a.name} - {kind} ({self.split})" + (" [SIMULATED]" if self.sim else ""))
        ax.legend(fontsize=7, loc="center right")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(self.out / f"fig_curve_{kind}.png", dpi=130)
        plt.close(fig)

    @staticmethod
    def _mx(lv, level):
        for L in lv:
            if abs(L.level - level) <= 1e-9 * max(1, abs(level)):
                return L.mstats()[0]
        return float("nan")

    def fig_scores(self, kind, data):
        keys = [("d_ssim", "delta SSIM"), ("d_psnr", "delta PSNR [dB]"), ("d_lpips", "delta LPIPS"),
                ("depth_absrel", "depth AbsRel"), ("depth_coverage", "depth coverage"),
                ("unaligned_ssim", "unaligned SSIM")]
        fig, axs = plt.subplots(2, 3, figsize=(11, 6))
        for ax, (k, lab) in zip(axs.ravel(), keys):
            for arm, (lv, rows, an) in data.items():
                x = [r["measure_mean"] for r in rows]
                ax.plot(x, [r[k] for r in rows], "o-", color=COLOR[arm], ms=3, lw=1.2, label=arm)
            if all(r["measure_mean"] > 0 for arm in data for r in data[arm][1]):
                ax.set_xscale("log")
            ax.set_title(lab, fontsize=9)
            ax.grid(alpha=0.25)
            ax.tick_params(labelsize=7)
        axs[0, 0].legend(fontsize=7)
        fig.suptitle(f"{self.a.name} - {kind}: scores vs {P.MEASURE[kind][1]} ({self.split})", fontsize=10)
        fig.tight_layout()
        fig.savefig(self.out / f"fig_scores_{kind}.png", dpi=110)
        plt.close(fig)

    def fig_trajectory(self, kind, data):
        fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 4.6))
        R = np.asarray(self.clean.norm["R"])
        shown = False
        for arm, (lv, rows, an) in data.items():
            x = [r["measure_mean"] for r in rows]
            a1.plot(x, [r["ate_before_cm"] for r in rows], "o--", color=COLOR[arm], ms=3, label=f"{arm}: input")
            a1.plot(x, [r["ate_after_cm"] for r in rows], "o-", color=COLOR[arm], ms=3, label=f"{arm}: after")
            lvl = an["first_degraded"] if an["first_degraded"] is not None else (lv[-1].level if lv else None)
            r = self.run_at(arm, kind, lvl) if lvl is not None else None
            if r is not None and (self.run_dir(r) / "poses.json").exists():
                pj = read_json(self.run_dir(r) / "poses.json")
                g, i, o = (np.asarray(pj[k]) @ R.T for k in ("gt", "input", "refined_aligned"))
                if not shown:
                    a0.plot(g[:, 0], g[:, 1], "k-", lw=1.5, label="ground truth")
                    a0.plot(i[:, 0], i[:, 1], ":", color="gray", lw=1.2, label=f"input ({kind}={lvl})")
                    shown = True
                if arm == "refine":
                    a0.plot(o[:, 0], o[:, 1], "-", color=COLOR[arm], lw=1.2, label="refined (aligned)")
        a0.set_aspect("equal", "datalim")
        a0.set_title("top view [m] (up = normalization z)", fontsize=9)
        a0.legend(fontsize=7)
        a1.set_xlabel(P.MEASURE[kind][1])
        a1.set_ylabel("ATE [cm] (training cameras, SE(3)-aligned)")
        a1.legend(fontsize=7)
        a1.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(self.out / f"fig_trajectory_{kind}.png", dpi=110)
        plt.close(fig)

    def fig_renders(self, kind, data):
        lv, rows, an = data["fixed"]
        sel = [("clean", self.db.by_key.get(("fixed", "clean", min(self.cal["arms"]["fixed"]["seeds"]))))]
        if an["first_degraded"] is not None:
            sel.append((f"transition {kind}={an['first_degraded']}", self.run_at("fixed", kind, an["first_degraded"])))
        top = an["strongest"]  # 最强测试强度，展示失败的最终形态
        if top is not None and top != an["first_degraded"]:
            sel.append((f"strongest {kind}={top}", self.run_at("fixed", kind, top)))
        sel = [(t, r) for t, r in sel if r is not None]
        views = self.clean.views[self.split]
        fig, axs = plt.subplots(2 * len(views), 1 + len(sel), figsize=(2.6 * (1 + len(sel)), 2.0 * 2 * len(views)))
        axs = np.atleast_2d(axs)
        sub = "renders" if self.split == "val" else "sealed/renders"
        for vi, f in enumerate(views):
            gt, gd = self.clean.image(f), self.clean.depth(f)
            vmax = np.percentile(gd[gd > 0], 98) if (gd > 0).any() else 5
            cols = [("ground truth", gt, gd)]
            for title, r in sel:
                rd = self.run_dir(r) / sub
                rgb = imread_rgb(rd / f"{self.split}_{f}_rgb.png") if (rd / f"{self.split}_{f}_rgb.png").exists() else None
                dep = imread_u16(rd / f"{self.split}_{f}_depth.png") / 1000.0 \
                    if (rd / f"{self.split}_{f}_depth.png").exists() else None
                cols.append((title, rgb, dep))
            for ci, (title, rgb, dep) in enumerate(cols):
                for k, (img, cmap) in enumerate(((rgb, None), (dep, "viridis"))):
                    ax = axs[2 * vi + k, ci]
                    ax.axis("off")
                    if img is not None:
                        ax.imshow(img, cmap=cmap, vmin=0 if cmap else None, vmax=vmax if cmap else None)
                    if vi == 0 and k == 0:
                        ax.set_title(title, fontsize=7)
        fig.suptitle(f"{self.a.name} - {kind}: {self.split} views {views}" + (" [SIMULATED]" if self.sim else ""),
                     fontsize=8)
        fig.tight_layout()
        fig.savefig(self.out / f"fig_renders_{kind}.png", dpi=100)
        plt.close(fig)

    def joint(self):
        rows, claims = [], []
        if "fixed" not in self.refs:
            return rows, claims
        refs, cut = self.refs["fixed"], self.cut["fixed"]
        axes = read_json(self.work.p("joint_axes.json")) if self.work.p("joint_axes.json").exists() else {}
        for A, B in self.rules["joint_pairs"]:
            jl = self.db.joint_levels((A, B), refs, cut)
            if not jl:
                continue

            def ms(spec, s):
                from wp2.conditions import cond_id
                r = self.db.by_key.get(("fixed", cond_id(spec, s), s))
                return (self.db.metrics(r)["mean"]["ssim"] if r and r["status"] == "ok" else None), (r["seed"] if r else None)

            pts = []
            for (a, b), L in sorted(jl.items()):
                quart = []
                for rep in L.repeats:
                    s = rep.seed
                    c, cs = ms({}, s)
                    quart.append({"pair": f"{A}+{B}", "a_level": a, "b_level": b, "seed": s, "clean_seed": cs,
                                  "clean": c, "a": ms({A: a}, s)[0], "b": ms({B: b}, s)[0], "ab": rep.mean_ssim,
                                  "ab_pass_fraction": rep.P, "ab_stable": rep.stable})
                res = interaction(quart, refs.clean_range)
                for q in res["rows"]:
                    rows.append(dict(q, point_verdict=L.verdict, claim=res["claim"]))
                pts.append((a, b, L, res))
                claims.append({"pair": f"{A}+{B}", "a": a, "b": b, "verdict": L.verdict, "n": len(L.repeats),
                               "complete_quartets": res["n_complete"], "claim": res["claim"]})
            self.fig_joint(A, B, pts, axes.get(f"{A}+{B}"))
        return rows, claims

    def fig_joint(self, A, B, pts, axes):
        fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 4.4))
        cmap = plt.get_cmap("RdYlGn")
        xa = sorted({a for a, _, _, _ in pts})
        yb = sorted({b for _, b, _, _ in pts})
        for a, b, L, res in pts:  # 只画测过的格子，未测区域留白
            pf = np.mean([r.P for r in L.repeats]) if L.repeats else np.nan
            i, j = xa.index(a), yb.index(b)
            a0.add_patch(plt.Rectangle((i - 0.45, j - 0.45), 0.9, 0.9, color=cmap(pf), ec="k"))
            a0.text(i, j, f"{L.verdict}\npass {pf:.2f}\nn={len(L.repeats)}", ha="center", va="center", fontsize=7,
                    color="white" if pf < 0.3 else "black")
        a0.set_xlim(-0.6, len(xa) - 0.4)
        a0.set_ylim(-0.6, len(yb) - 0.4)
        a0.set_xticks(range(len(xa)))
        a0.set_xticklabels([f"{x:.3g}" for x in xa], fontsize=7)
        a0.set_yticks(range(len(yb)))
        a0.set_yticklabels([f"{y:.3g}" for y in yb], fontsize=7)
        a0.set_xlabel(f"{A} ({P.CONTROL_UNIT[A]})")
        a0.set_ylabel(f"{B} ({P.CONTROL_UNIT[B]})")
        a0.set_title("tested points only (blank = untested); colour = mean pass fraction", fontsize=8)
        labels, vals, errs = [], [], []
        for a, b, L, res in pts:
            I = [r["interaction"] for r in res["rows"] if r.get("complete")]
            if I:
                labels.append(f"{a:.3g}\n{b:.3g}")
                vals.append(np.mean(I))
                errs.append([np.mean(I) - min(I), max(I) - np.mean(I)])
        if vals:
            a1.bar(range(len(vals)), vals, yerr=np.array(errs).T, color="#888", capsize=3)
            a1.set_xticks(range(len(vals)))
            a1.set_xticklabels(labels, fontsize=6)
        cr = self.refs["fixed"].clean_range
        a1.axhspan(-cr, cr, color="green", alpha=0.12, label="clean SSIM range")
        a1.axhline(0, color="k", lw=0.8)
        a1.set_ylabel("joint SSIM loss - (loss A + loss B)")
        a1.legend(fontsize=7)
        fig.suptitle(f"{self.a.name} - joint {A} x {B} ({self.split})" + (" [SIMULATED]" if self.sim else ""),
                     fontsize=9)
        fig.tight_layout()
        fig.savefig(self.out / f"fig_joint_{A}_{B}.png", dpi=110)
        plt.close(fig)

    # ---- 主流程 ----
    def run(self):
        r = self.rules
        kinds = [k for k in r["kinds"] if any(self.ok_runs("fixed", [k]))]
        levels_rows, oc_rows, traj_rows, pv_rows = [], [], [], []
        for kind in kinds:
            data = {}
            for arm in self.arms:
                if arm == "refine" and kind not in r["matched_kinds"]:
                    continue
                lv, rows, an = self.kind_table(arm, kind)
                if not lv:
                    continue
                data[arm] = (lv, rows, an)
                levels_rows += rows
                oc_rows.append(self.onset_row(arm, kind, lv, an))
            self.fig_curve(kind, data)
            self.fig_scores(kind, data)
            if kind in P.GEOMETRIC:
                self.fig_trajectory(kind, data)
            self.fig_renders(kind, data)
        for run in self.db.runs:
            if run["status"] != "ok":
                continue
            m = self.db.metrics(run)
            ref = self.refs.get(run["arm"])
            vp = ref.view_pass({v["id"]: v["ssim"] for v in m["views"]}) if ref else {}
            for v in m["views"]:
                row = {"run_id": run["run_id"], "arm": run["arm"], "spec": run["spec"], "seed": run["seed"],
                       "view": v["id"], "pass_share": vp.get(v["id"])}
                row.update({k: v.get(k) for k in MKEYS + ["depth_ratio_median", "rgb_shift_px"]})
                row.update({"unaligned_" + k: v["unaligned"].get(k) for k in MKEYS})
                pv_rows.append(row)
            if set(run["spec"]) & set(P.GEOMETRIC) or run["cond_id"] == "clean":
                traj_rows.append(dict({"run_id": run["run_id"], "arm": run["arm"], "spec": run["spec"],
                                       "seed": run["seed"]}, **{k: v for k, v in m["poses"].items()
                                                               if not isinstance(v, dict)}))
        jrows, claims = self.joint()
        write_csv(self.out / "levels.csv", levels_rows)
        write_csv(self.out / "onset_collapse.csv", oc_rows)
        write_csv(self.out / "per_view.csv", pv_rows)
        write_csv(self.out / "trajectory.csv", traj_rows)
        write_csv(self.out / "interaction.csv", jrows)
        (self.out / "onset_collapse.md").write_text(self.onset_md(oc_rows), encoding="utf-8")
        (self.out / "summary.md").write_text(self.summary_md(oc_rows, claims), encoding="utf-8")
        print(f"report written to {self.out} ({len(levels_rows)} levels, {len(pv_rows)} view rows)")

    def onset_row(self, arm, kind, lv, an):
        st_path = self.work.p(f"state_{arm}_{kind}.json")
        st = read_json(st_path) if st_path.exists() else {}

        def ev(level):
            for L in lv:
                if level is not None and abs(L.level - level) <= 1e-9 * max(1, abs(level)):
                    return f"{sum(r.stable for r in L.repeats)}/{len(L.repeats)} stable, " \
                           f"{sum(r.poor for r in L.repeats)} poor"
            return "-"

        mx = lambda lvl: self._mx(lv, lvl) if lvl is not None else None  # noqa: E731
        col = an["collapse"]
        return {
            "arm": arm, "kind": kind, "measure": P.MEASURE[kind][1], "control": P.CONTROL_UNIT[kind],
            "start": self.cal.get("probe", {}).get(kind, {}).get("start"),
            "last_stable": an["last_stable"], "last_stable_measured": mx(an["last_stable"]),
            "last_stable_evidence": ev(an["last_stable"]),
            "first_degraded": an["first_degraded"], "first_degraded_measured": mx(an["first_degraded"]),
            "first_degraded_evidence": ev(an["first_degraded"]),
            "collapse": col, "collapse_measured": mx(col),
            "collapse_status": (f"low-performance region from {fnum(mx(col))}" if col is not None
                                else "not observed within tested inputs"),
            "low_region": " ".join(fnum(x) for x in an["low_region"]),
            "recoveries": " ".join(fnum(x) for x in an["recoveries"]),
            "reversals": " ".join(fnum(x) for x in an["reversals"]),
            "mixed_in_bracket": " ".join(fnum(x) for x in an["mixed_in_bracket"]),
            "strongest": an["strongest"], "strongest_measured": mx(an["strongest"]),
            "n_levels": len(lv), "n_runs": sum(len(L.repeats) for L in lv),
            "stop_reasons (validation scheduling)": " | ".join(st.get("stop_reasons", [])),
        }

    def onset_md(self, rows):
        out = [f"# Onset and collapse - {self.a.name} ({self.split})", ""]
        if self.split == "test":
            out += ["Verdicts recomputed on the sealed test views with the validation-calibrated thresholds "
                    "(no new runs; scheduling used validation only).", ""]
        for arm in self.arms:
            rs = [r for r in rows if r["arm"] == arm]
            if not rs:
                continue
            out += [f"## {LABEL[arm]}", "",
                    "| disturbance | measured unit | onset bracket (last stable -> first degraded) | evidence | "
                    "collapse | strongest tested | stop reasons |", "|---|---|---|---|---|---|---|"]
            for r in rs:
                br = f"{fnum(r['last_stable_measured'])} -> {fnum(r['first_degraded_measured'])} " \
                     f"(control {fnum(r['last_stable'])} -> {fnum(r['first_degraded'])})"
                evid = f"{r['last_stable_evidence']}; {r['first_degraded_evidence']}"
                out.append(f"| {r['kind']} | {r['measure']} | {br} | {evid} | {r['collapse_status']} | "
                           f"{fnum(r['strongest_measured'])} (control {fnum(r['strongest'])}) | "
                           f"{r['stop_reasons (validation scheduling)']} |")
            out.append("")
        return "\n".join(out)

    def summary_md(self, oc_rows, claims):
        runs = self.db.runs
        ok = [r for r in runs if r["status"] == "ok"]
        fails = {}
        for r in runs:
            for a in r["attempts"]:
                if a.get("status") != "ok":
                    fails[a.get("category", "?")] = fails.get(a.get("category", "?"), 0) + 1
        ttime = sum((r.get("train_time_s") or 0) for r in runs)
        gpus = sorted({r.get("gpu_name") for r in runs if r.get("gpu_name")})
        env = read_json(self.work.p("env.json")) if self.work.p("env.json").exists() else {}
        tag = "fixed grid" if self.rules.get("sampling") == "fixed" else "adaptive"
        L = [f"# WP2 summary - {self.a.name} ({self.split}, {tag})", ""]
        if self.sim:
            L += ["**SIMULATED BACKEND: scores are synthetic and only test the scheduler.**", ""]
        samp = self.rules.get("sampling", "adaptive")
        if samp == "fixed":
            g = self.rules["grid"]["levels"]
            samp = "fixed density (predefined grid: " + ", ".join(f"{k} {len(v)}" for k, v in g.items()) + " levels)"
        else:
            samp = "adaptive density (levels chosen from validation results)"
        L += [f"- sampling: {samp}",
              f"- generated {now_iso()}, code hash `{code_hash()[:16]}`, rules code hash "
              f"`{self.rules.get('code_hash', '')[:16]}`",
              f"- clean data: `{self.clean.root}`, split sha256 `{self.clean.split_hash[:16]}`",
              f"- GPU: {', '.join(gpus) or env.get('gpu', '-')}; runs: {len(runs)} ({len(ok)} ok); "
              f"sum train_time_s (latest attempt per run): {ttime:.0f} s ({ttime / 3600:.1f} h)",
              f"- failures by category (all attempts): {fails or 'none'}",
              f"- {self.split} views: {len(self.db.views)}; representative views {self.clean.views[self.split]}", ""]
        L += ["## Calibration (validation, applied unchanged on test)", "",
              "| arm | q_min | band width | clean SSIM min | clean SSIM range | known-bad rejected |",
              "|---|---|---|---|---|---|"]
        for arm in self.arms:
            c = self.cut[arm]
            L.append(f"| {arm} | {c['q_min']:.3f} | {c['band_width']:.3f} | {c['clean_min']:.4f} | "
                     f"{c['clean_range']:.4f} | {c['known_bad']['rejected']} |")
        if self.split == "test":
            L += ["", "Test references: each test view uses its own clean references "
                      "(the same calibration seeds, sealed test metrics)."]
        L += ["", "## Where each disturbance begins to degrade or collapse", "",
              "| arm | disturbance | measured unit | last stable | first degraded | collapse | strongest tested |",
              "|---|---|---|---|---|---|---|"]
        for r in oc_rows:
            L.append(f"| {r['arm']} | {r['kind']} | {r['measure']} | {fnum(r['last_stable_measured'])} | "
                     f"{fnum(r['first_degraded_measured'])} | {r['collapse_status']} | "
                     f"{fnum(r['strongest_measured'])} |")
        mrows = {(r["arm"], r["kind"]): r for r in oc_rows}
        if any(a == "refine" for a, _ in mrows):
            L += ["", "## Pose refinement (matched inputs)", "",
                  "| disturbance | first degraded, fixed | first degraded, SO3xR3 |", "|---|---|---|"]
            for k in self.rules["matched_kinds"]:
                f_, g_ = mrows.get(("fixed", k)), mrows.get(("refine", k))
                if f_ and g_:
                    L.append(f"| {k} | {fnum(f_['first_degraded_measured'])} | {fnum(g_['first_degraded_measured'])} |")
        if claims:
            L += ["", "## Joint disturbances (fixed poses)", "",
                  "| pair | A level | B level | verdict | complete quartets | interaction claim |",
                  "|---|---|---|---|---|---|"]
            for c in claims:
                L.append(f"| {c['pair']} | {fnum(c['a'])} | {fnum(c['b'])} | {c['verdict']} | "
                         f"{c['complete_quartets']} | {c['claim']} |")
        rc = self.rules.get("rule_changes")
        L += ["", "## Deviations", "", f"- rule changes: {rc or 'none'}",
              "- see failures.csv and decisions.jsonl for every stop reason and failure", "",
              "## Files", "", "onset_collapse.md/.csv, levels.csv, per_view.csv, trajectory.csv, interaction.csv, "
              "fig_curve_*.png, fig_scores_*.png, fig_trajectory_*.png, fig_joint_*.png, fig_renders_*.png", ""]
        return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--clean", default=None, help="clean data folder if it moved since the sweep")
    a = ap.parse_args()
    Report(a).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
