"""通用工具：JSON、哈希、日志、目录锁、图像读写、磁盘空间。"""
import datetime as _dt
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # wp2_robustness_v2/


def now_iso() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def _clean_nan(o):
    """JSON 不支持 NaN/Inf，统一写成 null。"""
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _clean_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_nan(v) for v in o]
    return o


def dumps(obj, indent=2) -> str:
    return json.dumps(_clean_nan(json.loads(json.dumps(obj, default=_default))), indent=indent, sort_keys=False)


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj, indent=2):
    """原子写入：先写临时文件再替换，中断时不会留下半个文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(dumps(obj, indent))
    os.replace(tmp, path)


def append_jsonl(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(dumps(obj, None) + "\n")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return sha256_bytes(json.dumps(_clean_nan(json.loads(json.dumps(obj, default=_default))),
                                   sort_keys=True).encode("utf-8"))


_CODE_HASH = None


def code_hash() -> str:
    """代码指纹：wp2/、scripts/、configs/ 下全部源码与配置。"""
    global _CODE_HASH
    if _CODE_HASH is None:
        h = hashlib.sha256()
        files = sorted(list((ROOT / "wp2").glob("*.py")) + list((ROOT / "scripts").glob("*.py"))
                       + list((ROOT / "configs").glob("*.json")))
        for p in files:
            h.update(p.relative_to(ROOT).as_posix().encode())
            h.update(p.read_bytes().replace(b"\r\n", b"\n"))  # 换行符不影响指纹
        _CODE_HASH = h.hexdigest()
    return _CODE_HASH


def git_revision():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=ROOT,
                                   capture_output=True, text=True, timeout=10).stdout.strip()
            return out.stdout.strip() + ("+dirty" if dirty else "")
    except Exception:
        pass
    return None


def round_sig(x: float, n: int = 6) -> float:
    if x == 0 or not math.isfinite(x):
        return float(x)
    return float(f"{x:.{n}g}")


def fmt_level(kind: str, x) -> str:
    """强度的规范字符串（用于目录名与比较）。"""
    if kind == "stride":
        return str(int(x))
    return f"{round_sig(float(x)):.6g}"


def free_gb(path) -> float:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


class Log:
    """打印并追加到日志文件（输出只用 ASCII 英文，避免 Windows 重定向编码错误）。"""

    def __init__(self, log_file=None):
        self.path = Path(log_file) if log_file else None
        self.lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str):
        line = f"[{_dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
        with self.lock:
            print(line, flush=True)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")


class DirLock:
    """一个工作目录只允许一个驱动：对 driver.lock 加操作系统级独占锁。"""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "a+")
        try:
            if os.name == "nt":
                import msvcrt
                self.f.seek(0)
                msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.f.close()
            raise RuntimeError(f"another driver holds {self.path}; use one driver per work folder")
        try:  # 仅作记录；Windows 上已加锁的区域写失败也无妨
            self.f.write(f"{os.getpid()} {now_iso()}\n")
            self.f.flush()
        except OSError:
            pass

    def release(self):
        try:
            self.f.close()
        except Exception:
            pass


# ---- 图像读写（imdecode/imencode 支持 Windows 非 ASCII 路径）----
def imread_rgb(path) -> np.ndarray:
    import cv2
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read image {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def imwrite_rgb(path, img: np.ndarray):
    import cv2
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if not ok:
        raise IOError(f"cannot encode {path}")
    buf.tofile(str(path))


def imread_u16(path) -> np.ndarray:
    import cv2
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"cannot read depth {path}")
    return img


def imwrite_u16(path, img: np.ndarray):
    import cv2
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img.astype(np.uint16))
    if not ok:
        raise IOError(f"cannot encode {path}")
    buf.tofile(str(path))


def link_or_copy(src, dst):
    """优先硬链接（不占额外磁盘），失败则复制。"""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def subprocess_env() -> dict:
    """子进程环境：能导入 wp2 包，并强制 UTF-8 输出（nerfstudio 打印表情符号）。"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def python_exe() -> str:
    return sys.executable
