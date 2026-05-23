LITE 训练（v8nlite / YOLOv8n-LITE）需要本地 yolov8n.pt，不再使用 yolov8n-ghost.pt：
  - 旧版官方 ghost.pt 内含 C2fGhost，与当前 Ultralytics（C3Ghost）不兼容，torch.load 会报错。
  - 脚本改为：用当前库自带的 yolov8-ghost.yaml 建网络，再用 yolov8n.pt 做层迁移（pretrained）。

请将 yolov8n.pt 放到本目录或 models\ 下（与 train_lite 默认查找一致），避免自动下载时 SSL 失败：

  发布页: https://github.com/ultralytics/assets/releases
  搜索 yolov8n.pt 下载即可。

也可命令行（若 GitHub 可访问）：
  curl -L -o yolov8n.pt "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"

训练时可选指定路径：
  python training\train_lite.py --base-pt D:\weights\yolov8n.pt

统一训练入口：
  python run_train_model.py v8n
  python run_train_model.py v8nlite
  python run_train_model.py v8n_psatt
