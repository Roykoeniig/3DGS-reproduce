"""锁定清单（之后该目录不再训练，才能打开测试集）。

python scripts/lock_manifest.py --work W --require clean single matched joint
检查：没有驱动在运行；最近一次驱动正常结束；所需模式全部完成；每个成功运行都有验证指标、
密封测试文件和检查点。通过后写 manifest.lock.json（含各文件指纹）。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wp2.common import DirLock, code_hash, now_iso, read_json, write_json  # noqa: E402
from wp2.driver import MODES, Work, load_runs, lock_hashes, write_manifest  # noqa: E402


def problems_for(work: Work, require):
    rules = read_json(work.p("rules.json"))
    st = read_json(work.p("status.json")) if work.p("status.json").exists() else {}
    out = []
    if st.get("state") != "finished":
        out.append(f"last driver run did not finish (status.json state={st.get('state')!r}); "
                   "rerun the consistency pass")
    runs = load_runs(work)
    arms = ["fixed"] + (["refine"] if "matched" in require else [])
    for arm in arms:
        k = len([r for r in runs if r["arm"] == arm and r["cond_id"] == "clean" and r["status"] == "ok"])
        if k < 5:
            out.append(f"clean[{arm}] K={k} < 5")
    states = {}
    for p in work.root.glob("state_*.json"):
        states[p.stem[6:]] = read_json(p)
    if "single" in require:
        for k in rules["kinds"]:
            s = states.get(f"fixed_{k}")
            if not s or not s.get("done"):
                out.append(f"single sweep not finished: {k}")
    if "matched" in require:
        for k in rules["matched_kinds"]:
            s = states.get(f"refine_{k}")
            if not s or not s.get("done"):
                out.append(f"matched refinement sweep not finished: {k}")
    if "joint" in require:
        for A, B in rules["joint_pairs"]:
            s = states.get(f"joint_{A}_{B}")
            if not s or not s.get("done"):
                out.append(f"joint map not finished: {A}+{B}")
    for r in runs:
        if r["status"] != "ok":
            continue
        rd = work.run_dir(r["arm"], r["cond_id"], r["seed"])
        for need in ("metrics.json", "sealed/test_metrics.json"):
            if not (rd / need).exists():
                out.append(f"{r['run_id']}: missing {need}")
        if r.get("checkpoint") and not Path(r["checkpoint"]).exists():
            out.append(f"{r['run_id']}: missing checkpoint {r['checkpoint']}")
    return out, len(runs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--require", nargs="+", required=True, choices=MODES)
    a = ap.parse_args()
    work = Work(a.work)
    if work.locked:
        lock = read_json(work.p("manifest.lock.json"))
        changed = [k for k, v in lock["files"].items() if lock_hashes(work).get(k) != v]
        if changed:
            print(f"LOCK FAILED: already locked but files changed since: {changed[:10]}")
            return 1
        print(f"already locked at {lock['time']} ({lock['n_runs']} runs); files unchanged")
        return 0
    try:
        dl = DirLock(work.p("driver.lock"))
    except RuntimeError as e:
        print(f"LOCK FAILED: {e}")
        return 1
    try:
        write_manifest(work)
        probs, n = problems_for(work, a.require)
        if probs:
            print("LOCK FAILED:")
            for p in probs:
                print("  - " + p)
            return 1
        rules = read_json(work.p("rules.json"))
        write_json(work.p("manifest.lock.json"), {
            "time": now_iso(), "required_modes": a.require, "n_runs": n, "code_hash": code_hash(),
            "rules_code_hash": rules.get("code_hash"), "files": lock_hashes(work)})
        print(f"LOCKED {work.root}: {n} runs, modes {' '.join(a.require)}; training is now closed in this folder")
        return 0
    finally:
        dl.release()


if __name__ == "__main__":
    sys.exit(main())
