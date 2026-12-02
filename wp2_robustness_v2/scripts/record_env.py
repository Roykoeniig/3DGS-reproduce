"""记录运行环境：env.json（GPU、驱动、库版本、代码指纹/版本、约定）与 env_trainer_config_clean_s0.yml。

python scripts/record_env.py --work W
"""
import argparse
import platform
import shutil
import socket
import subprocess
import sys
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wp2.common import code_hash, git_revision, now_iso, read_json, write_json  # noqa: E402
from wp2.driver import Work  # noqa: E402

PKGS = ["torch", "torchvision", "nerfstudio", "gsplat", "numpy", "opencv-python-headless", "opencv-python",
        "matplotlib", "torchmetrics", "pytorch-msssim", "open3d", "tyro"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    w = Work(a.work)
    rules = read_json(w.p("rules.json"))
    env = {"time": now_iso(), "host": socket.gethostname(), "platform": platform.platform(),
           "python": sys.version.split()[0], "packages": {}, "code_hash": code_hash(),
           "rules_code_hash": rules.get("code_hash"), "git": git_revision(),
           "backend": rules.get("backend"), "conventions": rules.get("conventions"),
           "clean_dataset": dict(rules.get("clean_dataset", {}), path=rules.get("clean_dataset_path"))}
    for p in PKGS:
        try:
            env["packages"][p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    try:
        import torch
        env["cuda"] = torch.version.cuda
        env["cudnn"] = torch.backends.cudnn.version()
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["gpu_total_mb"] = torch.cuda.get_device_properties(0).total_memory / 2 ** 20
    except Exception as e:
        env["torch_error"] = repr(e)
    if shutil.which("nvidia-smi"):
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True)
        env["nvidia_smi"] = q.stdout.strip()
    write_json(w.p("env.json"), env)
    cfgs = sorted(w.run_dir("fixed", "clean", 0).glob("ns/**/config.yml"))
    if cfgs:
        shutil.copyfile(cfgs[-1], w.p("env_trainer_config_clean_s0.yml"))
    print(f"GPU: {env.get('gpu', 'none')}; nerfstudio {env['packages'].get('nerfstudio', '-')}; "
          f"code hash {env['code_hash'][:16]} (rules {str(env['rules_code_hash'])[:16]}); git {env['git']}")
    if env["code_hash"] != env["rules_code_hash"]:
        print("WARNING: current code differs from the code frozen in rules.json")
    print(f"env.json written{' and trainer config copied' if cfgs else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
