"""启动指定模型版本训练：v8n / v8nlite / v8n_psatt。"""
import argparse
import subprocess
import sys
from pathlib import Path

from utils.model_variants import MODEL_VARIANT_CHOICES, variant_from_name


_SCRIPT_BY_VARIANT = {
    "v8n": "train_baseline.py",
    "v8nlite": "train_lite.py",
    "v8n_psatt": "train_psatt.py",
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=f"训练模型版本：{', '.join(MODEL_VARIANT_CHOICES)}"
    )
    parser.add_argument("model", nargs="?", default=None, help="模型版本或别名")
    parser.add_argument("--model", dest="model_option", default=None, help="模型版本或别名")
    args, passthrough = parser.parse_known_args()

    model_name = args.model_option or args.model or "v8n"
    try:
        variant = variant_from_name(model_name)
    except ValueError as e:
        raise SystemExit(str(e)) from e

    root = Path(__file__).resolve().parent
    script = root / "training" / _SCRIPT_BY_VARIANT[variant.id]
    return subprocess.call([sys.executable, str(script), *passthrough], cwd=str(root))


if __name__ == "__main__":
    sys.exit(main())
