"""冻结并哈希划分（扰动之前），或用 --check 校验已冻结的划分。

python scripts/freeze_split.py --data D          # 冻结（已冻结则拒绝覆盖）
python scripts/freeze_split.py --data D --check  # 校验并打印划分、哈希、代表视角
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wp2.dataset import CleanData, check_frozen, freeze  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if not a.check:
        lock = freeze(a.data)
        print(f"frozen: {lock['counts']} split sha256 {lock['split_sha256']}")
    ok, info, problems = check_frozen(a.data)
    if not ok:
        print("SPLIT CHECK FAILED: " + "; ".join(problems))
        return 1
    d = CleanData(a.data)
    c = info["counts"]
    print(f"data: {d.root}")
    print(f"counts: train {c['train']} / val {c['val']} / test {c['test']} (frames {len(d.ids)})")
    print(f"split sha256: {info['split_sha256']}")
    print(f"data sha256: {info['data_sha256']}")
    print(f"normalization sha256: {d.norm_hash}")
    print(f"representative views: val {d.views['val']} test {d.views['test']}")
    print("SPLIT CHECK PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
