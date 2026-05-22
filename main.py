# 垃圾分类检测系统 —— 程序入口
import sys
import os

# 将工作目录切换至脚本所在目录，确保相对路径正确解析（兼容中文路径）
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from PyQt6.QtWidgets import QApplication
from ui.login_window import LoginWindow


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    login = LoginWindow()
    login.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
