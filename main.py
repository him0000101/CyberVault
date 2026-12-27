import sys
import os
import traceback
from pathlib import Path


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)


def _configure_streams():
    log_stream = None
    if sys.stdout is None or sys.stderr is None:
        try:
            log_dir = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "CyberVault" / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_stream = open(log_dir / "app.log", "a", encoding="utf-8", buffering=1)
        except Exception:
            pass
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if stream is None:
            if log_stream is not None:
                setattr(sys, name, log_stream)
        else:
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def main():
    _configure_streams()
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

    except Exception:

        print("\n❌ [致命崩溃] 启动失败！赛博仓引擎遭遇异常。")
        print("-" * 60)
        traceback.print_exc()
        print("-" * 60)
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox
            if QApplication.instance() is not None:
                QMessageBox.critical(None, "CyberVault 启动失败", "程序启动失败，错误详情：\n\n" + traceback.format_exc())
        except Exception:
            pass
        try:
            if sys.stdin is not None and sys.stdin.isatty():
                input("\n[请截图上方报错信息，然后按下回车键退出...]")
        except Exception:
            pass


if __name__ == "__main__":
    main()
