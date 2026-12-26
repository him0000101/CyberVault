import sys
import os
import traceback


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)


def main():
    try:

        from PySide6.QtWidgets import QApplication
        from frontend.welcome_ui import CyberMainHub

        print("=" * 60)
        print(" 🚀 CyberVault 启动中...")
        print(" 📦 图片分类 · 视频分类 · 视频切片")
        print("=" * 60)


        app = QApplication(sys.argv)


        hub = CyberMainHub()
        hub.show()


        sys.exit(app.exec())

    except Exception as e:

        print("\n❌ [致命崩溃] 启动失败！赛博仓引擎遭遇异常。")
        print("-" * 60)
        traceback.print_exc()
        print("-" * 60)
        input("\n[请截图上方报错信息，然后按下回车键退出...]")


if __name__ == "__main__":
    main()
