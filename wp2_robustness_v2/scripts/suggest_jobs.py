"""根据干净运行实测的显存峰值建议并行数。只打印一行（PowerShell 用正则取 'use --jobs N'）。

python scripts/suggest_jobs.py --work W
规则：2 × (单个训练的峰值 + 0.6 GB CUDA 上下文) ≤ 显存总量的 90% 时建议 2，否则 1。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wp2.common import now_iso, write_json  # noqa: E402
from wp2.driver import Work, load_runs  # noqa: E402

CONTEXT_MB = 600


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    w = Work(a.work)
    rs = [r for r in load_runs(w) if r["cond_id"] == "clean" and r["status"] == "ok"
          and r.get("gpu_peak_mb") and r.get("gpu_total_mb")]
    if not rs:
        print("no GPU-memory measurement in the clean runs")
        return 1
    peak = max(r["gpu_peak_mb"] for r in rs)
    total = max(r["gpu_total_mb"] for r in rs)
    jobs = 2 if 2 * (peak + CONTEXT_MB) <= 0.9 * total else 1
    write_json(w.p("jobs_recommendation.json"), {"time": now_iso(), "peak_mb": peak, "total_mb": total,
                                                 "context_mb": CONTEXT_MB, "jobs": jobs, "n_runs": len(rs)})
    print(f"{w.root.name}: peak {peak / 1024:.1f} GB of {total / 1024:.1f} GB per training "
          f"({len(rs)} clean runs); use --jobs {jobs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
