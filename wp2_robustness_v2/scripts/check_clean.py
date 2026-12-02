"""干净参考的合理性检查（在扫描前必须 CLEAN CHECK PASSED）。

python scripts/check_clean.py --work W
每个干净运行（验证集）：RGB 平移 ≤ 3 px、预测/参考深度中位比在 1±5%、PSNR ≥ 15 dB、深度覆盖率 ≥ 0.5；
固定位姿臂的训练相机对齐必须是零修正（输入位姿 = 真值）；标定阈值必须能拒绝已知坏输入。
输出 W/check_clean/check_clean.json 与 check_clean.png。
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from wp2.common import imread_rgb, now_iso, read_json, write_json  # noqa: E402
from wp2.dataset import CleanData  # noqa: E402
from wp2.driver import Work, load_runs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    w = Work(a.work)
    rules = read_json(w.p("rules.json"))
    th = rules["clean_check"]
    cal = read_json(w.p("calibration.json")) if w.p("calibration.json").exists() else {}
    runs = [r for r in load_runs(w) if r["cond_id"] == "clean" and r["status"] == "ok"]
    res = {"time": now_iso(), "thresholds": th, "runs": [], "problems": []}
    if len([r for r in runs if r["arm"] == "fixed"]) < 5:
        res["problems"].append("fewer than 5 clean fixed-pose references")
    for r in sorted(runs, key=lambda r: (r["arm"], r["seed"])):
        m = read_json(w.run_dir(r["arm"], r["cond_id"], r["seed"]) / "metrics.json")
        v = m["views"]
        row = {"run": r["run_id"],
               "rgb_shift_px_median": float(np.nanmedian([x["rgb_shift_px"] for x in v])),
               "depth_ratio_median": float(np.nanmedian([x["depth_ratio_median"] for x in v])),
               "psnr_mean": m["mean"]["psnr"], "depth_coverage_mean": m["mean"]["depth_coverage"],
               "alignment_angle_deg": m["poses"]["alignment"].get("angle_deg"),
               "alignment_trans_m": m["poses"]["alignment"].get("trans_m"),
               "load_checks": m.get("checks", {})}
        fails = []
        if not row["rgb_shift_px_median"] <= th["max_shift_px"]:
            fails.append(f"RGB shift {row['rgb_shift_px_median']:.2f} px > {th['max_shift_px']}")
        if not abs(row["depth_ratio_median"] - 1) <= th["depth_ratio_tol"]:
            fails.append(f"median depth ratio {row['depth_ratio_median']:.3f} outside 1+-{th['depth_ratio_tol']}")
        if not row["psnr_mean"] >= th["min_psnr"]:
            fails.append(f"PSNR {row['psnr_mean']:.2f} < {th['min_psnr']}")
        if not row["depth_coverage_mean"] >= th["min_coverage"]:
            fails.append(f"depth coverage {row['depth_coverage_mean']:.2f} < {th['min_coverage']}")
        if r["arm"] == "fixed" and (row["alignment_angle_deg"] or row["alignment_trans_m"]):
            fails.append("non-zero training-camera alignment on identical poses")
        row["fails"] = fails
        res["runs"].append(row)
        res["problems"] += [f"{r['run_id']}: {f}" for f in fails]
    for arm, c in cal.get("arms", {}).items():
        if not c["val"]["known_bad"]["rejected"]:
            res["problems"].append(f"calibration[{arm}] does not reject a known-bad input")
    out = w.p("check_clean")
    out.mkdir(exist_ok=True)
    write_json(out / "check_clean.json", res)
    # 图：四项检查的数值与阈值，加一个代表视角的真值/渲染对比
    fig, axs = plt.subplots(1, 5, figsize=(17, 3.4))
    names = [x["run"].replace("clean/", "") for x in res["runs"]]
    for ax, (k, t, lab) in zip(axs[:4], [("rgb_shift_px_median", th["max_shift_px"], "RGB shift [px] (<=)"),
                                         ("depth_ratio_median", None, "median depth ratio (1+-5%)"),
                                         ("psnr_mean", th["min_psnr"], "PSNR [dB] (>=)"),
                                         ("depth_coverage_mean", th["min_coverage"], "depth coverage (>=)")]):
        ax.bar(range(len(names)), [x[k] for x in res["runs"]], color="#4c72b0")
        if t is not None:
            ax.axhline(t, color="r", ls="--")
        else:
            ax.axhspan(1 - th["depth_ratio_tol"], 1 + th["depth_ratio_tol"], color="g", alpha=0.15)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=60, fontsize=6)
        ax.set_title(lab, fontsize=8)
    r0 = next((r for r in runs if r["arm"] == "fixed"), None)
    if r0:
        clean = CleanData(rules["clean_dataset_path"])
        f = clean.views["val"][len(clean.views["val"]) // 2]
        p = w.run_dir("fixed", "clean", r0["seed"]) / "renders" / f"val_{f}_rgb.png"
        if p.exists():
            axs[4].imshow(np.concatenate([clean.image(f), imread_rgb(p)], 1))
            axs[4].set_title(f"{f}: ground truth | render (seed {r0['seed']})", fontsize=8)
    axs[4].axis("off")
    fig.tight_layout()
    fig.savefig(out / "check_clean.png", dpi=110)
    plt.close(fig)
    for row in res["runs"]:
        print(("PASS " if not row["fails"] else "FAIL ") + row["run"] + ("" if not row["fails"] else
                                                                            ": " + "; ".join(row["fails"])))
    if res["problems"]:
        print("CLEAN CHECK FAILED: " + " | ".join(res["problems"]))
        return 1
    print("CLEAN CHECK PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
