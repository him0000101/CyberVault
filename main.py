import sys
import os
import traceback

# 确保项目根目录被加入系统路径，防止各种模块找不到的报错
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)


def main():
    try:
        # 将导包移入 try 块内，这样即使由于文件贴错导致找不到模块，也能被完美拦截并打印！
        from PySide6.QtWidgets import QApplication
        from frontend.welcome_ui import CyberMainHub

        print("=" * 60)
        print(" 🚀 【CyberVault AI Studio】赛博仓 3.0 启动中...")
        print(" 💠 核心架构: 多模态视觉大脑 + 智能长视频切片提纯")
        print("=" * 60)

        # 实例化 Qt 应用
        app = QApplication(sys.argv)

        # 启动清新明亮版主控台
        hub = CyberMainHub()
        hub.show()

        # 进入事件主循环
        sys.exit(app.exec())

    except Exception as e:
        # ✨ 终极防闪退护盾：如果发生任何致命崩溃，强行拦截并打印堆栈，保留控制台窗口！
        print("\n❌ [致命崩溃] 启动失败！赛博仓引擎遭遇异常。")
        print("-" * 60)
        traceback.print_exc()
        print("-" * 60)
        input("\n[请截图上方报错信息，然后按下回车键退出...]")


if __name__ == "__main__":
    main()