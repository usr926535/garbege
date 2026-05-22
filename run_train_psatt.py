"""启动 PSATT 训练（不依赖 python -m training，任意目录可运行本文件）。"""
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    script = root / "training" / "train_psatt.py"
    sys.exit(subprocess.call([sys.executable, str(script)] + sys.argv[1:], cwd=str(root)))
