"""

YOLOv8n-LITE（v8nlite）：使用当前 Ultralytics 自带的 Ghost 检测结构（yolov8-ghost.yaml，C3Ghost），

并用本地 yolov8n.pt 做迁移初始化（与旧版 yolov8n-ghost.pt 权重文件不兼容，勿再用 ghost.pt）。



用法:

  python run_train_lite.py

  python training\\train_lite.py

试跑: --epochs 5



完成后:

  - runs/thesis_weights/v8nlite.pt（及 .pth）

  - runs/thesis_weights/v8nlite_fp16.onnx（可选导出）

"""

from __future__ import annotations



import argparse

import sys

from pathlib import Path



_PR = Path(__file__).resolve().parent.parent

if str(_PR) not in sys.path:

    sys.path.insert(0, str(_PR))



from ultralytics import YOLO



from training.common import (

    DATA_YAML,

    ROOT,

    lite_ghost_yaml_path,

    resolve_yolov8n_pretrained_pt,

    transfer_friendly_train_kwargs,

    copy_best_to_thesis,

    ensure_dirs,

)
from utils.model_variants import variant_from_name

VARIANT = variant_from_name("v8nlite")





def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=None)

    parser.add_argument("--name", type=str, default=VARIANT.default_run_name)

    parser.add_argument("--no-export", action="store_true", help="跳过 FP16 ONNX 导出")

    parser.add_argument(

        "--base-pt",

        type=str,

        default=None,

        help="迁移用 yolov8n.pt 路径（默认同目录 weights/models 下查找）",

    )

    args = parser.parse_args()



    if not DATA_YAML.is_file():

        raise SystemExit(f"缺少数据配置: {DATA_YAML}")



    ensure_dirs()

    kw = transfer_friendly_train_kwargs()

    if args.epochs is not None:

        kw["epochs"] = args.epochs



    try:

        ghost_yaml = lite_ghost_yaml_path()

        base_pt = resolve_yolov8n_pretrained_pt(args.base_pt)

    except FileNotFoundError as e:

        raise SystemExit(f"{e}\n说明见 weights\\README.txt")



    print(f"[LITE] Ghost 结构 YAML: {ghost_yaml}")

    print(f"[LITE] 迁移预训练: {base_pt}")



    model = YOLO(str(ghost_yaml))

    model.train(

        data=str(DATA_YAML),

        project=str(ROOT / "runs" / "detect"),

        name=args.name,

        exist_ok=True,

        pretrained=base_pt,

        **kw,

    )

    save_dir = Path(model.trainer.save_dir)

    wdir = save_dir / "weights"

    best_pt = copy_best_to_thesis(wdir, VARIANT.weight_stem)
    for legacy_stem in VARIANT.legacy_weight_stems:
        copy_best_to_thesis(wdir, legacy_stem)

    print(f"[完成] 论文权重已保存: {best_pt} 及 .pth")



    if not args.no_export:

        try:

            m = YOLO(str(best_pt))

            exp = m.export(format="onnx", half=True, simplify=True)

            if exp:

                p = Path(exp)

                if p.is_file():

                    import shutil



                    dest = ROOT / "runs" / "thesis_weights" / f"{VARIANT.weight_stem}_fp16.onnx"

                    shutil.copy2(p, dest)

                    print(f"[导出] FP16 ONNX: {dest}")

        except Exception as e:

            print(f"[导出] 跳过 ONNX（{e}）")





if __name__ == "__main__":

    main()


