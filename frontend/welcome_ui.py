import sys
import os
from PySide6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout,
                               QLabel, QPushButton, QFrame, QStackedWidget)
from PySide6.QtCore import Qt

# 🔗 核心链接：引入所有的独立自治插件大厅
from frontend.plugin_cluster.workspace_ui import CyberWorkspaceUI as ClusterWorkspaceUI
from frontend.plugin_video_cluster.workspace_ui import CyberVideoWorkspaceUI
from frontend.plugin_video_slicer.workspace_ui import CyberSlicerWorkspaceUI
from frontend.plugin_settings.settings_ui import CyberSettingsUI


class CyberMainHub(QWidget):
    """
    赛博仓 3.0 极简大厅总壳 (Microkernel Shell - 增量看门狗版)
    只负责左侧菜单的路由分发，并提供全局 active_worker 状态追踪。
    """

    def __init__(self):
        super().__init__()
        # ✨ 将大厅实例注册到全局 QApplication 单例上，供子插件零耦合穿梭调用
        QApplication.instance().main_hub = self
        self.active_worker = None  # 🛰️ 核心看门狗：追踪全局正在运行 of 子线程 (QThread)
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("AI 智能视觉工作站")
        self.resize(1200, 800)
        self.setStyleSheet("QWidget { background-color: #F7F8FA; font-family: 'Microsoft YaHei', 'Segoe UI'; }")

        self.main_layout = QHBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)

        # ==========================================
        # 左侧边栏 (Sidebar) 架构 - 纯导航不碰业务
        # ==========================================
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

        logo_lbl = QLabel("💠 AI Studio")
        logo_lbl.setObjectName("logo_title")
        sidebar_layout.addWidget(logo_lbl)

        # 🧠 插件 1：AI 智能图片分类
        self.btn_nav_cluster = QPushButton("🖼️ AI 图片智能分类")
        self.btn_nav_cluster.setCheckable(True)
        self.btn_nav_cluster.setChecked(True)
        self.btn_nav_cluster.setProperty("class", "nav_btn")
        self.btn_nav_cluster.clicked.connect(lambda: self.switch_page(0))
        sidebar_layout.addWidget(self.btn_nav_cluster)

        # 🎬 插件 2：AI 短片视频聚类提纯
        self.btn_nav_video = QPushButton("🎬 AI 视频智能分类")
        self.btn_nav_video.setCheckable(True)
        self.btn_nav_video.setProperty("class", "nav_btn")
        self.btn_nav_video.clicked.connect(lambda: self.switch_page(1))
        sidebar_layout.addWidget(self.btn_nav_video)

        # ✂️ 插件 3：AI 视频智能切片
        self.btn_nav_slicer = QPushButton("✂️ AI 视频智能切片")
        self.btn_nav_slicer.setCheckable(True)
        self.btn_nav_slicer.setProperty("class", "nav_btn")
        self.btn_nav_slicer.clicked.connect(lambda: self.switch_page(2))
        sidebar_layout.addWidget(self.btn_nav_slicer)

        sidebar_layout.addStretch()

        # ⚙️ 系统设置菜单
        self.btn_nav_settings = QPushButton("⚙️ 系统设置")
        self.btn_nav_settings.setCheckable(True)
        self.btn_nav_settings.setProperty("class", "nav_btn")
        self.btn_nav_settings.clicked.connect(lambda: self.switch_page(3))
        sidebar_layout.addWidget(self.btn_nav_settings)

        self.main_layout.addWidget(self.sidebar)

        # ==========================================
        # 右侧主内容区 (Stacked Widget 插槽)
        # ==========================================
        self.view_stack = QStackedWidget()

        # 🔌 插槽 0: 图片分类工作区
        self.cluster_workspace = ClusterWorkspaceUI()
        self.view_stack.addWidget(self.cluster_workspace)

        # 🔌 插槽 1: 视频分类工作区
        self.video_workspace = CyberVideoWorkspaceUI()
        self.view_stack.addWidget(self.video_workspace)

        # 🔌 插槽 2: 长视频切片与提纯工作区
        self.slicer_workspace = CyberSlicerWorkspaceUI()
        self.view_stack.addWidget(self.slicer_workspace)

        # 🔌 插槽 3: 系统设置工作区
        self.settings_workspace = CyberSettingsUI()
        self.view_stack.addWidget(self.settings_workspace)

        self.main_layout.addWidget(self.view_stack)

    def switch_page(self, index):
        """智能路由：允许任意切换，且若后台有正在运行的 AI，切回来时进度不丢失"""
        self.view_stack.setCurrentIndex(index)
        self.btn_nav_cluster.setChecked(index == 0)
        self.btn_nav_video.setChecked(index == 1)
        self.btn_nav_slicer.setChecked(index == 2)
        self.btn_nav_settings.setChecked(index == 3)

        # 强制更新目标插件的大厅历史记录列表
        current_widget = self.view_stack.widget(index)
        if index == 3:
            # 🚀 亮点：切到设置页面时，自动刷新系统参数和缓存大小
            current_widget.refresh_all_settings()
        elif hasattr(current_widget, "stack"):
            # 如果该插件的线程正忙，绝不强制将其重置回 index 0，保护其正在渲染的计算进度！
            if not (self.active_worker and self.active_worker.isRunning()):
                current_widget.stack.setCurrentIndex(0)
                if hasattr(current_widget, "load_history_list"):
                    current_widget.load_history_list()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    hub = CyberMainHub()
    hub.show()
    sys.exit(app.exec())