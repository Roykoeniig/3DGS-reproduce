"""GPU 冒烟测试：生产代码路径上的短训练（固定位姿 + SO3xR3 位姿优化），外加 8 种扰动的条件生成。

python scripts/smoke_test_ns.py --clean D --work W [--iters 2000]
检查 LPIPS、公制深度、初始化（数据目录/点云/坐标）、渲染、密封测试文件、精简检查点。
训练或评估代码改动后，换一个新的冒烟目录重跑。
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wp2 import protocol as P  # noqa: E402
from wp2.backends import NSBackend  # noqa: E402
from wp2.common import read_json, write_json  # noqa: E402
from wp2.conditions import build_condition, cond_id  # noqa: E402
from wp2.dataset import CleanData, check_frozen  # noqa: E402
from wp2.driver import Work  # noqa: E402

SMALL = {"stride": 2, "noise": 0.01, "exposure": 0.2, "blur": 0.005, "pose_rot": 0.2, "pose_trans": 0.5,
         "drift_scale": 1.0, "drift_yaw": 1.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--iters", type=int, default=2000)
    a = ap.parse_args()
    w = Work(a.work)
    if w.root.exists() and any(w.root.iterdir()):
        print(f"SMOKE TEST FAILED: {w.root} is not empty; use a fresh smoke folder")
        return 1
    w.root.mkdir(parents=True, exist_ok=True)
    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok)))
        print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)
        return ok

    ok, info, problems = check_frozen(a.clean)
    if not check("clean data frozen and unchanged", ok, "; ".join(problems)):
        print("SMOKE TEST FAILED")
        return 1
    clean = CleanData(a.clean)
    rules = P.default_rules("ns")
    rules["ns"]["iterations"] = a.iters
    write_json(w.p("rules.json"), dict(rules, clean_dataset_path=str(clean.root), note="smoke test only"))
    be = NSBackend(rules, clean)
    env = be.check_env()
    if not check("imports (torch+CUDA, nerfstudio, gsplat, cv2, open3d)", not env, "; ".join(env)):
        print("SMOKE TEST FAILED")
        return 1
    # 1) 每种扰动生成一个小强度条件（只验证数据管线，不训练）
    for k, v in SMALL.items():
        try:
            rec = build_condition(clean, {k: v}, 0, w.cond_dir(cond_id({k: v}, 0)), rules)
            m = rec["measures"].get(P.MEASURE[k][0])
            extra = ""
            if k == "blur":
                extra = f", warp coverage {rec['measures']['valid_warp_coverage']:.3f}, " \
                        f"source depth valid {rec['measures']['source_depth_valid']:.3f}"
            check(f"condition {k}={v}", m is not None and math.isfinite(m) and rec["ply"]["points"] > 0,
                  f"{P.MEASURE[k][1]} = {m:.4g}, init points {rec['ply']['points']}{extra}")
        except Exception as e:
            check(f"condition {k}={v}", False, repr(e))
    # 2) 干净条件上的两条臂短训练
    cond = build_condition(clean, {}, 0, w.cond_dir("clean"), rules)
    for arm in ("fixed", "refine"):
        rd = w.run_dir(arm, "clean", 0)
        rd.mkdir(parents=True)
        res = be.run(rd, w.cond_dir("clean"), 0, arm)
        write_json(rd / "run.json", dict(res, run_id=f"clean/{arm}_s0", arm=arm, cond_id="clean", seed=0, spec={},
                                         attempts=[res]))
        if not check(f"[{arm}] train + eval ({a.iters} iterations)", res["status"] == "ok",
                     res.get("message") or f"train {res.get('train_time_s') or 0:.0f} s, "
                                           f"peak {res.get('gpu_peak_mb') or 0:.0f} MB"):
            print(f"  see {rd / 'log_train.txt'} and {rd / 'log_eval.txt'}")
            continue
        m = read_json(rd / "metrics.json")
        c = m["checks"]
        check(f"[{arm}] initialization (data folder, point count, coordinates)",
              c["data_folder"] and c["dataparser_identity"] and c["ply_match"] and c["normalization"],
              f"points {c['ply_points_loaded']}/{cond['ply']['points']}, max diff {c['ply_max_abs_diff']}")
        lp = [v["lpips"] for v in m["views"]]
        check(f"[{arm}] LPIPS", all(math.isfinite(x) for x in lp), f"mean {np.mean(lp):.4f}")
        ratio = float(np.nanmedian([v["depth_ratio_median"] for v in m["views"]]))
        cov = m["mean"]["depth_coverage"]
        check(f"[{arm}] metric depth", cov > 0.2 and 0.7 < ratio < 1.3,
              f"median ratio {ratio:.3f}, coverage {cov:.3f}, AbsRel {m['mean']['depth_absrel']:.3f}")
        rend = [rd / "renders" / f"val_{f}_{t}.png" for f in clean.views["val"] for t in ("rgb", "depth")]
        check(f"[{arm}] renders", all(p.exists() for p in rend), f"{sum(p.exists() for p in rend)}/{len(rend)}")
        sp = rd / "sealed" / "test_metrics.json"
        st = read_json(sp) if sp.exists() else {"views": []}
        check(f"[{arm}] sealed test file", len(st["views"]) == len(clean.test_ids) and st.get("ok"),
              f"{len(st['views'])} test views")
        import torch
        try:
            ck = torch.load(res["checkpoint"], map_location="cpu", weights_only=False)
        except TypeError:
            ck = torch.load(res["checkpoint"], map_location="cpu")
        check(f"[{arm}] slim checkpoint", set(ck) == {"step", "pipeline"} and res["bytes"] < res["bytes_before"],
              f"{res['bytes'] / 2 ** 20:.0f} MB (was {res['bytes_before'] / 2 ** 20:.0f} MB)")
        po = m["poses"]
        if arm == "fixed":
            check("[fixed] zero alignment correction on identical poses",
                  po["alignment"]["angle_deg"] == 0 and po["alignment"]["trans_m"] == 0, str(po["alignment"]))
        else:
            check("[refine] camera optimizer SO3xR3 and refined poses recorded",
                  po["camera_optimizer"] == "SO3xR3" and math.isfinite(po["ate_after_cm"]),
                  f"ATE before {po['ate_before_cm']:.3f} cm, after {po['ate_after_cm']:.3f} cm")
        print(f"  val SSIM {m['mean']['ssim']:.4f} PSNR {m['mean']['psnr']:.2f} Gaussians {m['n_gaussians']}")
    bad = [n for n, ok in results if not ok]
    print("SMOKE TEST PASSED" if not bad else f"SMOKE TEST FAILED ({len(bad)} checks)")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
