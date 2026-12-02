"""打包要交回的结果（不含检查点与图像副本，检查点留在 GPU 主机）。

python scripts/pack_results.py --work W --out WP2_v2_results_fr1_desk.zip
同时打印交回所需的统计：GPU、运行数、train_time_s 之和（每个运行取最后一次尝试）、按类别的失败数、规则变更。
"""
import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wp2.common import read_json  # noqa: E402
from wp2.driver import Work, load_runs  # noqa: E402

TOP = ["rules.json", "calibration.json", "decisions.jsonl", "status.json", "joint_axes.json", "failures.csv",
       "env.json", "env_trainer_config_clean_s0.yml", "manifest.lock.json", "test_opened.json", "driver.log",
       "jobs_recommendation.json"]
RUN_FILES = ["run.json", "metrics.json", "poses.json", "train_result.json", "sealed/test_metrics.json"]
CLEAN_FILES = ["split.json", "views.json", "split.lock.json", "normalization.json", "transforms.json"]


def tail(path, n=200):
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n:]) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    w = Work(a.work)
    rules = read_json(w.p("rules.json"))
    clean = Path(rules["clean_dataset_path"])
    runs = load_runs(w)
    n_files = 0
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        def add(p, arc):
            nonlocal n_files
            if Path(p).exists():
                z.write(p, arc)
                n_files += 1
        for name in TOP:
            add(w.p(name), name)
        for p in sorted(w.root.glob("state_*.json")):
            add(p, p.name)
        for sub in ("manifest", "check_clean", "report_val", "report_test"):
            for p in sorted(w.p(sub).rglob("*")) if w.p(sub).exists() else []:
                if p.is_file():
                    add(p, p.relative_to(w.root).as_posix())
        for name in CLEAN_FILES:
            add(clean / name, f"clean_data/{name}")
        for p in sorted(w.root.glob("conditions/*/condition.json")):
            add(p, p.relative_to(w.root).as_posix())
        for r in runs:
            rd = w.run_dir(r["arm"], r["cond_id"], r["seed"])
            rel = rd.relative_to(w.root).as_posix()
            for name in RUN_FILES:
                add(rd / name, f"{rel}/{name}")
            for p in sorted(rd.glob("renders/*.png")) + sorted(rd.glob("sealed/renders/*.png")):
                add(p, p.relative_to(w.root).as_posix())
            for p in sorted(rd.glob("ns/**/config.yml")):
                add(p, p.relative_to(w.root).as_posix())
            for log in ("log_train.txt", "log_eval.txt"):  # 成功运行只留日志尾部，失败运行保留全文
                if (rd / log).exists():
                    if r["status"] == "ok":
                        z.writestr(f"{rel}/{log[:-4]}_tail.txt", tail(rd / log))
                        n_files += 1
                    else:
                        add(rd / log, f"{rel}/{log}")
    fails = {}
    for r in runs:
        for at in r["attempts"]:
            if at.get("status") != "ok":
                fails[at.get("category", "?")] = fails.get(at.get("category", "?"), 0) + 1
    ttime = sum((r.get("train_time_s") or 0) for r in runs)
    gpus = sorted({r.get("gpu_name") for r in runs if r.get("gpu_name")})
    print(f"packed {n_files} files into {a.out} (checkpoints stay on this host)")
    print(f"GPU: {', '.join(gpus) or '-'}")
    print(f"runs: {len(runs)} ({sum(r['status'] == 'ok' for r in runs)} ok)")
    print(f"sum train_time_s (latest attempt per run): {ttime:.0f} s = {ttime / 3600:.1f} h")
    print(f"failures by category (all attempts): {fails or 'none'}")
    print(f"rule changes: {rules.get('rule_changes') or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
