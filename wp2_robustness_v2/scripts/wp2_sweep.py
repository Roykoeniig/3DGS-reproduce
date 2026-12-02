"""WP2 v2 驱动：自动选择扰动强度与重复次数（只看验证集）。

python scripts/wp2_sweep.py clean --clean D --work W --backend ns --jobs 1 --log_file W/driver.log
python scripts/wp2_sweep.py all --modes clean single matched joint --clean D --work W --backend ns --jobs 1
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wp2.driver import run_cli  # noqa: E402

if __name__ == "__main__":
    sys.exit(run_cli())
