"""子进程入口：用 nerfstudio 自己的训练流程训练一个条件，然后精简最终检查点。

python -m wp2.ns_train --data <条件目录> --out <run>/ns --seed 0 --camera_opt off --iters 30000 --result <json>
退出码：0 成功；40 显存不足；41 数值发散；42 数据加载失败；1 其他错误。
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

EXIT_OOM, EXIT_DIVERGED, EXIT_DATA = 40, 41, 42


def _is_oom(e) -> bool:
    import torch
    return isinstance(e, getattr(torch.cuda, "OutOfMemoryError", RuntimeError)) and "out of memory" in str(e).lower() \
        or "CUDA out of memory" in str(e)


def slim_checkpoint(ckpt: Path) -> dict:
    """只保留 step 与 pipeline（去掉优化器、调度器状态），eval_setup 仍可直接加载。"""
    import torch
    before = ckpt.stat().st_size
    try:
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
    except TypeError:  # 旧版 torch 无 weights_only 参数
        state = torch.load(ckpt, map_location="cpu")
    slim = {"step": state["step"], "pipeline": state["pipeline"]}
    tmp = ckpt.parent.parent / (ckpt.name + ".slim")  # 写在检查点目录外，避免 eval 解析文件名出错
    torch.save(slim, tmp)
    tmp.replace(ckpt)
    return {"bytes_before": before, "bytes": ckpt.stat().st_size}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--camera_opt", required=True, choices=["off", "SO3xR3"])
    ap.add_argument("--iters", type=int, required=True)
    ap.add_argument("--result", required=True)
    a = ap.parse_args(argv)

    from .common import code_hash, sha256_file, write_json
    from .protocol import ns_train_args
    result = {"ok": False, "code_hash": code_hash()}

    def finish(code, **kw):
        result.update(kw)
        write_json(a.result, result)
        sys.exit(code)

    import torch
    import tyro
    from nerfstudio.configs.method_configs import AnnotatedBaseConfigUnion
    try:
        from nerfstudio.scripts.train import _set_random_seed
    except ImportError:
        import random

        import numpy as np

        def _set_random_seed(seed):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

    args = ns_train_args({"ns": {"method": "splatfacto", "iterations": a.iters}}, a.data, a.out, a.seed, a.camera_opt)
    result["ns_args"] = args
    print("ns-train " + " ".join(args), flush=True)
    config = tyro.cli(AnnotatedBaseConfigUnion, args=args)
    # 与 nerfstudio.scripts.train.main 相同的准备步骤；不经 launch()，以免它吞掉 Ctrl-C
    if config.data:
        config.pipeline.datamanager.data = config.data
    config.set_timestamp()
    config.print_to_terminal()
    config.save_config()
    t0 = time.time()
    try:
        _set_random_seed(config.machine.seed)
        trainer = config.setup(local_rank=0, world_size=1)
        try:
            trainer.setup()
        except Exception as e:  # 数据加载/初始化失败与质量损失分开统计
            traceback.print_exc()
            finish(EXIT_OOM if _is_oom(e) else EXIT_DATA, error=repr(e), stage="setup")
        trainer.train()
    except SystemExit:
        raise
    except Exception as e:
        traceback.print_exc()
        finish(EXIT_OOM if _is_oom(e) else 1, error=repr(e), stage="train", train_time_s=time.time() - t0)
    train_time = time.time() - t0
    model = trainer.pipeline.model
    n = int(model.num_points)
    finite = all(bool(torch.isfinite(p).all()) for p in model.gauss_params.values())
    dev = torch.cuda.current_device()
    gpu = {"gpu_name": torch.cuda.get_device_name(dev),
           "gpu_peak_mb": torch.cuda.max_memory_reserved(dev) / 2 ** 20,
           "gpu_total_mb": torch.cuda.get_device_properties(dev).total_memory / 2 ** 20}
    if not finite or n == 0:
        finish(EXIT_DIVERGED, error=f"non-finite Gaussian parameters or no Gaussians (n={n})",
               train_time_s=train_time, n_gaussians=n, **gpu)
    ckpts = sorted(Path(config.get_checkpoint_dir()).glob("step-*.ckpt"))
    if not ckpts:
        finish(1, error="no checkpoint written", train_time_s=train_time, **gpu)
    sizes = slim_checkpoint(ckpts[-1])
    from importlib.metadata import version
    result.update(ok=True, train_time_s=train_time, n_gaussians=n, checkpoint=str(ckpts[-1]),
                  checkpoint_sha256=sha256_file(ckpts[-1]), config=str(config.get_base_dir() / "config.yml"),
                  torch=torch.__version__, cuda=torch.version.cuda, nerfstudio=version("nerfstudio"),
                  gsplat=version("gsplat"), **sizes, **gpu)
    write_json(a.result, result)
    print(json.dumps({k: result[k] for k in ("train_time_s", "n_gaussians", "gpu_peak_mb")}), flush=True)


if __name__ == "__main__":
    main()
