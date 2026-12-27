import sys
import os
from PySide6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout,
                               QLabel, QPushButton, QFrame, QStackedWidget)
from PySide6.QtCore import Qt, QTimer


from frontend.plugin_cluster.workspace_ui import CyberWorkspaceUI as ClusterWorkspaceUI
from frontend.plugin_video_cluster.workspace_ui import CyberVideoWorkspaceUI
from frontend.plugin_video_slicer.workspace_ui import CyberSlicerWorkspaceUI
from frontend.plugin_settings.settings_ui import CyberSettingsUI
from frontend.model_manager import show_startup_model_notice


class CyberMainHub(QWidget):


    def __init__(self):
        super().__init__()

        QApplication.instance().main_hub = self
        self.active_worker = None
        self.init_ui()
        QTimer.singleShot(250, self._show_startup_model_notice)

    def _show_startup_model_notice(self):
        show_startup_model_notice(self)

    def refresh_model_availability(self):
        for workspace in (self.cluster_workspace, self.video_workspace, self.slicer_workspace):
            refresh = getattr(workspace, "refresh_model_availability", None)
            if callable(refresh):
                refresh()
        self.settings_workspace.check_offline_model_integrity()

    def init_ui(self):
        self.setWindowTitle("CyberVault")
        self.resize(1200, 800)
        self.setStyleSheet("QWidget { background-color: #F7F8FA; font-family: 'Microsoft YaHei', 'Segoe UI'; }")

        self.main_layout = QHBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)


        self.sidebar = QFrame()
        self.sidebar.setFixedWidth(240)
        self.sidebar.setStyleSheet("""
            QFrame { background-color: #FFFFFF; border-right: 1px solid #E5E6EB; }
            QLabel#logo_title { color: #1D2129; font-size: 18px; font-weight: 900; padding: 20px 10px; border: none; }
            QPushButton.nav_btn { text-align: left; padding: 12px 20px; font-size: 14px; color: #4E5969; border: none; border-radius: 6px; margin: 4px 12px; background-color: transparent; }
            QPushButton.nav_btn:hover { background-color: #F2F3F5; color: #1D2129; }
            QPushButton.nav_btn:checked { background-color: #1677FF; color: #FFFFFF; font-weight: bold; }
        """)
        sidebar_layout = QVBoxLayout(self.sidebar)
        sidebar_layout.setContentsMargins(0, 10, 0, 20)

        logo_lbl = QLabel("💠 CyberVault")
        logo_lbl.setObjectName("logo_title")
        sidebar_layout.addWidget(logo_lbl)


        self.btn_nav_cluster = QPushButton("🖼️ 图片分类")
        self.btn_nav_cluster.setCheckable(True)
        self.btn_nav_cluster.setChecked(True)
        self.btn_nav_cluster.setProperty("class", "nav_btn")
        self.btn_nav_cluster.clicked.connect(lambda: self.switch_page(0))
        sidebar_layout.addWidget(self.btn_nav_cluster)


        self.btn_nav_video = QPushButton("🎬 视频分类")
        self.btn_nav_video.setCheckable(True)
        self.btn_nav_video.setProperty("class", "nav_btn")
        self.btn_nav_video.clicked.connect(lambda: self.switch_page(1))
        sidebar_layout.addWidget(self.btn_nav_video)


        self.btn_nav_slicer = QPushButton("✂️ 视频切片")
        self.btn_nav_slicer.setCheckable(True)
        self.btn_nav_slicer.setProperty("class", "nav_btn")
        self.btn_nav_slicer.clicked.connect(lambda: self.switch_page(2))
        sidebar_layout.addWidget(self.btn_nav_slicer)

        sidebar_layout.addStretch()


        self.btn_nav_settings = QPushButton("⚙️ 系统设置")
        self.btn_nav_settings.setCheckable(True)
        self.btn_nav_settings.setProperty("class", "nav_btn")
        self.btn_nav_settings.clicked.connect(lambda: self.switch_page(3))
        sidebar_layout.addWidget(self.btn_nav_settings)

        self.main_layout.addWidget(self.sidebar)


        self.view_stack = QStackedWidget()


        self.cluster_workspace = ClusterWorkspaceUI()
        self.view_stack.addWidget(self.cluster_workspace)


        self.video_workspace = CyberVideoWorkspaceUI()
        self.view_stack.addWidget(self.video_workspace)


        self.slicer_workspace = CyberSlicerWorkspaceUI()
        self.view_stack.addWidget(self.slicer_workspace)


        self.settings_workspace = CyberSettingsUI()
        self.view_stack.addWidget(self.settings_workspace)

        self.main_layout.addWidget(self.view_stack)

    def switch_page(self, index):

        self.view_stack.setCurrentIndex(index)
        self.btn_nav_cluster.setChecked(index == 0)
        self.btn_nav_video.setChecked(index == 1)
        self.btn_nav_slicer.setChecked(index == 2)
        self.btn_nav_settings.setChecked(index == 3)


        current_widget = self.view_stack.widget(index)
        if index == 3:

            current_widget.refresh_all_settings()
        elif hasattr(current_widget, "stack"):

            if not (self.active_worker and self.active_worker.isRunning()):
                current_widget.stack.setCurrentIndex(0)
                if hasattr(current_widget, "load_history_list"):
                    current_widget.load_history_list()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    hub = CyberMainHub()
    hub.show()
    sys.exit(app.exec())
