import os
import sys
import shutil
import json
import hashlib
from datetime import datetime
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel,
                               QPushButton, QListWidget, QTabWidget, QMessageBox,
                               QFileDialog, QListWidgetItem, QDialog, QSplitter, QFrame,
                               QStackedWidget, QInputDialog, QApplication, QSlider, QComboBox)
from PySide6.QtCore import Qt, QSize, QThread, Signal
from PySide6.QtGui import QPixmap, QIcon, QPainter, QPainterPath, QImageReader


sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from backend.plugin_cluster.clip_cluster_experiment import CyberClusterEngine
from frontend.model_manager import (MODEL_ORDER, ModelManagerDialog, installed_model_ids,
                                     is_model_installed, model_combo_label, prompt_missing_model,
                                     refresh_model_combo)
from frontend.settings_store import open_folder_if_enabled


CLUSTER_HISTORY_FILE = os.path.join(os.path.expanduser("~"), ".cyber_vault_cluster_history.json")

GLOBAL_THUMB_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cyber_vault_cache", "thumbnails")


class ProjectHistoryItem(QWidget):


    def __init__(self, name, path):
        super().__init__()
        self.setFixedHeight(84)

        self.card = QFrame(self)
        self.card.setObjectName("card")
        self.setStyleSheet("""
            ProjectHistoryItem { background-color: transparent; }
            QFrame#card { background-color: #FFFFFF; border: 1px solid #E5E6EB; border-radius: 8px; }
            QFrame#card:hover { border: 1px solid #1677FF; background-color: #F0F5FF; }
        """)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 4, 0, 4)
        main_layout.addWidget(self.card)

        layout = QHBoxLayout(self.card)
        layout.setContentsMargins(20, 10, 20, 10)

        icon_lbl = QLabel("📁")
        icon_lbl.setStyleSheet("font-size: 26px; border: none; background: transparent;")
        layout.addWidget(icon_lbl)
        layout.addSpacing(10)

        text_layout = QVBoxLayout()
        text_layout.setSpacing(4)
        text_layout.setAlignment(Qt.AlignVCenter)

        title_lbl = QLabel(name)
        title_lbl.setStyleSheet(
            "font-size: 15px; font-weight: bold; color: #1D2129; border: none; background: transparent;")
        text_layout.addWidget(title_lbl)

        path_lbl = QLabel(path)
        path_lbl.setStyleSheet("font-size: 12px; color: #86909C; border: none; background: transparent;")
        text_layout.addWidget(path_lbl)

        layout.addLayout(text_layout)
        layout.addStretch(1)


        manifest_path = os.path.join(path, "cyber_vault_manifest.json")
        preview_paths = self.get_preview_images(manifest_path)

        if preview_paths:
            thumb_layout = QHBoxLayout()
            thumb_layout.setSpacing(6)
            thumb_layout.setAlignment(Qt.AlignVCenter)

            for img_path in preview_paths:
                thumb_lbl = QLabel()
                thumb_lbl.setFixedSize(48, 44)
                thumb_lbl.setStyleSheet("border-radius: 4px; background-color: #F2F3F5; border: 1px solid #E5E6EB;")

                cached_thumb = self.get_or_create_thumbnail_file(img_path)
                pixmap = self.create_thumbnail(cached_thumb, width=48, height=44, radius=4)
                if not pixmap.isNull():
                    thumb_lbl.setPixmap(pixmap)
                thumb_layout.addWidget(thumb_lbl)

            layout.addLayout(thumb_layout)

        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)

    def get_preview_images(self, manifest_path):
        if not os.path.exists(manifest_path): return []
        try:
            with open(manifest_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                clusters = data.get("last_clusters_result", None)
                if clusters:
                    picked_paths = []
                    cluster_lists = [[p for p in paths if os.path.exists(p)] for paths in clusters.values()]
                    cluster_lists = [lst for lst in cluster_lists if lst]
                    if cluster_lists:
                        idx = 0
                        while len(picked_paths) < 4:
                            progress = False
                            for lst in cluster_lists:
                                if idx < len(lst):
                                    picked_paths.append(lst[idx])
                                    progress = True
                                    if len(picked_paths) == 4: break
                            if not progress: break
                            idx += 1
                        return picked_paths

                imported = data.get("imported_files", [])
                if imported:
                    return [p for p in imported if os.path.exists(p)][:4]
        except Exception:
            pass
        return []

    def get_or_create_thumbnail_file(self, img_path):
        os.makedirs(GLOBAL_THUMB_CACHE_DIR, exist_ok=True)
        mtime = os.path.getmtime(img_path) if os.path.exists(img_path) else 0
        hash_seed = f"{os.path.abspath(img_path)}_{mtime}".encode('utf-8')
        file_hash = hashlib.md5(hash_seed).hexdigest()
        thumb_path = os.path.join(GLOBAL_THUMB_CACHE_DIR, f"{file_hash}.jpg")

        if not os.path.exists(thumb_path):
            try:
                reader = QImageReader(img_path)
                reader.setAutoTransform(True)
                sz = reader.size()
                if sz.isValid():
                    reader.setScaledSize(sz.scaled(256, 256, Qt.KeepAspectRatio))
                img = reader.read()
                if not img.isNull():
                    img.save(thumb_path, "JPEG", 85)
                else:
                    return img_path
            except Exception:
                return img_path
        return thumb_path

    def create_thumbnail(self, img_path, width=48, height=44, radius=4):
        original = QPixmap(img_path)
        if original.isNull(): return QPixmap()

        side = min(original.width(), original.height())
        x = (original.width() - side) // 2
        y = (original.height() - side) // 2
        cropped = original.copy(x, y, side, side)
        scaled = cropped.scaled(width, height, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        rounded = QPixmap(width, height)
        rounded.fill(Qt.transparent)
        painter = QPainter(rounded)
        painter.setRenderHint(QPainter.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(0, 0, width, height, radius, radius)
        painter.setClipPath(path)
        painter.drawPixmap(0, 0, scaled)
        painter.end()
        return rounded


class ClusterWorker(QThread):

    finished_signal = Signal(object, int)
    error_signal = Signal(str)

    def __init__(self, file_paths, target_similarity, model_type):
        super().__init__()
        self.file_paths = file_paths
        self.target_similarity = target_similarity
        self.model_type = model_type

    def run(self):
        try:
            engine = CyberClusterEngine("", model_type=self.model_type)
            if not engine.extract_from_list(self.file_paths):
                self.error_signal.emit("读取图片失败，请检查文件是否被移动或损坏。")
                return

            clusters_result = engine.run_hierarchical_clustering(target_similarity=self.target_similarity)
            self.finished_signal.emit(clusters_result, len(clusters_result))
        except Exception as e:
            self.error_signal.emit(f"分组失败: {str(e)}")


class CyberWorkspaceUI(QWidget):

    request_return_home = Signal()

    def __init__(self):
        super().__init__()
        self.project_path = ""
        self.manifest_path = ""
        self.imported_files = []
        self.last_clusters_result = None
        self.init_ui()

    def init_ui(self):
        self.setStyleSheet("""
            QWidget { background-color: #F7F8FA; font-family: "Microsoft YaHei", "Segoe UI"; }
            QSplitter::handle { background-color: #E5E6EB; width: 2px; }
            QTabWidget::pane { border: 1px solid #E5E6EB; background: #FFFFFF; border-radius: 8px; }
            QTabBar::tab { background: #F2F3F5; color: #4E5969; padding: 10px 20px; margin-right: 4px; border-top-left-radius: 6px; border-top-right-radius: 6px; border: 1px solid transparent; }
            QTabBar::tab:selected { background: #FFFFFF; color: #1677FF; font-weight: bold; border-top: 3px solid #1677FF; border-left: 1px solid #E5E6EB; border-right: 1px solid #E5E6EB; border-bottom: 2px solid #FFFFFF; }
            QTabBar::tab:hover:!selected { background: #E5E6EB; }

            QScrollBar:vertical { border: none; background-color: transparent; width: 8px; margin: 0px; }
            QScrollBar::handle:vertical { background-color: #C9CDD4; min-height: 40px; border-radius: 4px; }
            QScrollBar::handle:vertical:hover { background-color: #86909C; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; border: none; background-color: transparent; }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background-color: transparent; }

            QScrollBar:horizontal { border: none; background-color: transparent; height: 8px; margin: 0px; }
            QScrollBar::handle:horizontal { background-color: #C9CDD4; min-width: 40px; border-radius: 4px; }
            QScrollBar::handle:horizontal:hover { background-color: #86909C; }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; border: none; background-color: transparent; }
            QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background-color: transparent; }
        """)

        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget()
        self.main_layout.addWidget(self.stack)


        self.page_hub = QWidget()
        hub_layout = QVBoxLayout(self.page_hub)
        hub_layout.setContentsMargins(40, 40, 40, 40)
        hub_layout.setSpacing(30)

        header_frame = QFrame()
        header_layout = QVBoxLayout(header_frame)
        header_layout.setAlignment(Qt.AlignCenter)
        main_title = QLabel("图片分类")
        main_title.setStyleSheet("font-size: 32px; font-weight: bold; color: #1D2129; background: transparent;")
        main_title.setAlignment(Qt.AlignCenter)
        header_layout.addWidget(main_title)
        sub_title = QLabel("按画风、色调和内容自动分组。")
        sub_title.setStyleSheet("font-size: 14px; color: #4E5969; background: transparent; margin-top: 10px;")
        sub_title.setAlignment(Qt.AlignCenter)
        header_layout.addWidget(sub_title)
        hub_layout.addWidget(header_frame)

        btn_layout = QHBoxLayout()
        btn_layout.setAlignment(Qt.AlignCenter)
        btn_layout.setSpacing(20)
        self.btn_new_proj = QPushButton("➕ 新建工程")
        self.btn_new_proj.setFixedSize(160, 45)
        self.btn_new_proj.setStyleSheet(
            "QPushButton { background-color: #00B42A; color: white; font-size: 15px; font-weight: bold; border-radius: 8px; border: none; } QPushButton:hover { background-color: #009A29; }")
        self.btn_new_proj.clicked.connect(self.on_click_create_project)
        btn_layout.addWidget(self.btn_new_proj)

        self.btn_open_proj = QPushButton("📂 打开工程")
        self.btn_open_proj.setFixedSize(160, 45)
        self.btn_open_proj.setStyleSheet(
            "QPushButton { background-color: #1677FF; color: white; font-size: 15px; font-weight: bold; border-radius: 8px; border: none; } QPushButton:hover { background-color: #0958D9; }")
        self.btn_open_proj.clicked.connect(self.on_click_open_project)
        btn_layout.addWidget(self.btn_open_proj)
        hub_layout.addLayout(btn_layout)

        history_layout = QVBoxLayout()
        history_title = QLabel("—— 最近打开的工程 ——")
        history_title.setStyleSheet("color: #86909C; font-size: 13px; margin-top: 30px; margin-bottom: 10px;")
        history_title.setAlignment(Qt.AlignCenter)
        history_layout.addWidget(history_title)

        self.history_list = QListWidget()
        self.history_list.setStyleSheet(
            "QListWidget { background-color: transparent; border: none; outline: none; } QListWidget::item { background-color: transparent; border: none; padding: 0px; margin-bottom: 4px; } QListWidget::item:selected { background-color: transparent; border: none; outline: none; }")
        self.history_list.itemDoubleClicked.connect(self.on_history_double_clicked)
        history_layout.addWidget(self.history_list)
        hub_layout.addLayout(history_layout)

        self.stack.addWidget(self.page_hub)


        self.page_panel = QWidget()
        panel_layout = QVBoxLayout(self.page_panel)
        panel_layout.setContentsMargins(24, 15, 24, 20)
        panel_layout.setSpacing(15)

        panel_header_layout = QHBoxLayout()
        panel_header_layout.setContentsMargins(0, 0, 0, 0)
        panel_header_layout.setSpacing(12)
        panel_header_layout.setAlignment(Qt.AlignTop)

        frame_model = QFrame()
        frame_model.setObjectName("frame_model")
        frame_model.setFixedHeight(52)
        frame_model.setStyleSheet(
            "QFrame#frame_model { background-color: #FFFFFF; border: 1px solid #E5E6EB; border-radius: 8px; }")
        model_layout = QHBoxLayout(frame_model)
        model_layout.setContentsMargins(12, 0, 12, 0)
        model_layout.setSpacing(8)
        model_layout.setAlignment(Qt.AlignVCenter)

        lbl_model_icon = QLabel("🧠 视觉引擎:")
        lbl_model_icon.setStyleSheet(
            "font-size: 13px; font-weight: bold; color: #1D2129; border: none; background: transparent;")
        model_layout.addWidget(lbl_model_icon)

        self.model_combo = QComboBox()
        self.model_combo.setFixedSize(210, 32)
        self.model_combo.setStyleSheet(
            "QComboBox { border: 1px solid #E5E6EB; border-radius: 6px; padding-left: 10px; background-color: #F7F8FA; color: #1D2129; font-weight: bold; font-size: 13px; } QComboBox:hover { border: 1px solid #1677FF; background-color: #FFFFFF; } QComboBox::drop-down { border: none; width: 24px; } QComboBox QAbstractItemView { border: 1px solid #E5E6EB; border-radius: 6px; background-color: #FFFFFF; selection-background-color: #F0F5FF; selection-color: #1677FF; }")
        for model_id in MODEL_ORDER:
            self.model_combo.addItem(model_combo_label(model_id), model_id)
        self.model_combo.currentIndexChanged.connect(self.on_model_selection_changed)
        model_layout.addWidget(self.model_combo)
        panel_header_layout.addWidget(frame_model)

        frame_info = QFrame()
        frame_info.setObjectName("frame_info")
        frame_info.setFixedHeight(52)
        frame_info.setStyleSheet(
            "QFrame#frame_info { background-color: #FFFFFF; border: 1px solid #E5E6EB; border-radius: 8px; }")
        info_layout = QVBoxLayout(frame_info)
        info_layout.setContentsMargins(15, 6, 15, 6)
        info_layout.setSpacing(2)

        self.title_lbl = QLabel("工程: -")
        self.title_lbl.setStyleSheet(
            "font-size: 13px; font-weight: bold; color: #1D2129; border: none; background: transparent;")
        self.status_lbl = QLabel("等待导入图片...")
        self.status_lbl.setStyleSheet("font-size: 11px; color: #86909C; border: none; background: transparent;")
        info_layout.addWidget(self.title_lbl)
        info_layout.addWidget(self.status_lbl)
        panel_header_layout.addWidget(frame_info)

        panel_header_layout.addStretch(1)

        frame_actions = QFrame()
        frame_actions.setObjectName("frame_actions")
        frame_actions.setFixedHeight(88)
        frame_actions.setStyleSheet(
            "QFrame#frame_actions { background-color: #FFFFFF; border: 1px solid #E5E6EB; border-radius: 8px; }")
        actions_vlayout = QVBoxLayout(frame_actions)
        actions_vlayout.setContentsMargins(12, 10, 12, 10)
        actions_vlayout.setSpacing(8)

        btn_layout = QHBoxLayout()
        btn_layout.setContentsMargins(0, 0, 0, 0)
        btn_layout.setSpacing(10)

        self.btn_import = QPushButton("📥 导入图片")
        self.btn_import.setFixedSize(110, 34)
        self.btn_import.setStyleSheet(
            "QPushButton { background-color: #00B42A; color: white; font-weight: bold; border-radius: 6px; border: none; } QPushButton:hover { background-color: #009A29; } QPushButton:disabled { background-color: #A8E5B6; }")
        self.btn_import.clicked.connect(self.import_images)
        btn_layout.addWidget(self.btn_import)

        self.btn_cluster = QPushButton("✨ 开始分组")
        self.btn_cluster.setFixedSize(130, 34)
        self.btn_cluster.setStyleSheet(
            "QPushButton { background-color: #1677FF; color: white; font-weight: bold; border-radius: 6px; border: none; } QPushButton:hover { background-color: #0958D9; } QPushButton:disabled { background-color: #94BFFF; }")
        self.btn_cluster.clicked.connect(self.run_clustering)
        btn_layout.addWidget(self.btn_cluster)

        self.btn_export = QPushButton("💾 导出结果")
        self.btn_export.setFixedSize(100, 34)
        self.btn_export.setStyleSheet(
            "QPushButton { background-color: #FF7D00; color: white; font-weight: bold; border-radius: 6px; border: none; } QPushButton:hover { background-color: #D25F00; } QPushButton:disabled { background-color: #FFC7A7; color: #FFFFFF; }")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self.export_physical_clusters)
        btn_layout.addWidget(self.btn_export)
        actions_vlayout.addLayout(btn_layout)

        slider_layout = QHBoxLayout()
        slider_layout.setContentsMargins(0, 0, 0, 0)
        slider_layout.setSpacing(8)

        slider_icon = QLabel("🎚️ 聚类颗粒度:")
        slider_icon.setStyleSheet(
            "font-size: 13px; font-weight: bold; color: #1D2129; border: none; background: transparent;")
        slider_layout.addWidget(slider_icon)

        self.similarity_slider = QSlider(Qt.Horizontal)
        self.similarity_slider.setRange(1, 100)
        self.similarity_slider.setValue(35)
        self.similarity_slider.setCursor(Qt.PointingHandCursor)
        self.similarity_slider.valueChanged.connect(self.on_slider_changed)
        slider_layout.addWidget(self.similarity_slider)

        self.slider_status_lbl = QLabel("")
        self.slider_status_lbl.setFixedWidth(80)
        self.slider_status_lbl.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        slider_layout.addWidget(self.slider_status_lbl)

        self.on_slider_changed(self.similarity_slider.value())
        actions_vlayout.addLayout(slider_layout)
        panel_header_layout.addWidget(frame_actions)
        panel_layout.addLayout(panel_header_layout)


        self.main_splitter = QSplitter(Qt.Horizontal)

        self.source_pane = QWidget()
        self.source_layout = QVBoxLayout(self.source_pane)
        self.source_layout.setContentsMargins(0, 0, 10, 0)

        source_header_layout = QHBoxLayout()
        self.source_header = QLabel("📦 全部图片 (0张)")
        self.source_header.setStyleSheet("font-size: 15px; font-weight: bold; color: #1D2129;")
        self.btn_remove_source = QPushButton("🗑️ 移出选中项")
        self.btn_remove_source.setFixedSize(100, 26)
        self.btn_remove_source.setStyleSheet(
            "QPushButton { background-color: #FFECE8; color: #F53F3F; border: 1px solid #F53F3F; border-radius: 4px; font-weight: bold; } QPushButton:hover { background-color: #F53F3F; color: #FFFFFF; }")
        self.btn_remove_source.clicked.connect(self.remove_selected_source)

        source_header_layout.addWidget(self.source_header)
        source_header_layout.addStretch()
        source_header_layout.addWidget(self.btn_remove_source)

        self.source_gallery = self.create_gallery_grid([], is_source=True)
        self.source_layout.addLayout(source_header_layout)
        self.source_layout.addWidget(self.source_gallery)

        self.cluster_pane = QWidget()
        self.cluster_layout = QVBoxLayout(self.cluster_pane)
        self.cluster_layout.setContentsMargins(10, 0, 0, 0)

        cluster_header_layout = QHBoxLayout()
        self.cluster_header = QLabel("🏷️ 分组结果")
        self.cluster_header.setStyleSheet("font-size: 15px; font-weight: bold; color: #1D2129;")
        self.btn_remove_cluster = QPushButton("🗑️ 移出选中项")
        self.btn_remove_cluster.setFixedSize(100, 26)
        self.btn_remove_cluster.setStyleSheet(
            "QPushButton { background-color: #FFECE8; color: #F53F3F; border: 1px solid #F53F3F; border-radius: 4px; font-weight: bold; } QPushButton:hover { background-color: #F53F3F; color: #FFFFFF; }")
        self.btn_remove_cluster.clicked.connect(self.remove_selected_cluster)

        cluster_header_layout.addWidget(self.cluster_header)
        cluster_header_layout.addStretch()
        cluster_header_layout.addWidget(self.btn_remove_cluster)

        self.tabs = QTabWidget()
        self.cluster_layout.addLayout(cluster_header_layout)
        self.cluster_layout.addWidget(self.tabs)

        self.main_splitter.addWidget(self.source_pane)
        self.main_splitter.addWidget(self.cluster_pane)
        self.main_splitter.setStretchFactor(0, 3)
        self.main_splitter.setStretchFactor(1, 7)

        panel_layout.addWidget(self.main_splitter, 1)
        self.stack.addWidget(self.page_panel)
        self.load_history_list()
        self._last_valid_model_id = None
        self.refresh_model_availability()

    def remove_selected_source(self):
        selected_items = self.source_gallery.selectedItems()
        self._execute_removal(selected_items)

    def remove_selected_cluster(self):
        current_tab = self.tabs.currentWidget()
        if current_tab:
            selected_items = current_tab.selectedItems()
            self._execute_removal(selected_items)

    def _execute_removal(self, selected_items):
        if not selected_items:
            QMessageBox.information(self, "提示", "请先在下方按住 Ctrl / Shift 点击选中要移除的图片。")
            return

        paths_to_remove = [item.data(Qt.UserRole) for item in selected_items]
        reply = QMessageBox.question(self, "确认移出",
                                     f"确定要从当前工程中彻底移出这 {len(paths_to_remove)} 个素材吗？\n\n(提示：这仅从软件记忆中移除，绝对不会删除您的本地原文件)",
                                     QMessageBox.Yes | QMessageBox.No)

        if reply != QMessageBox.Yes:
            return

        self.imported_files = [p for p in self.imported_files if p not in paths_to_remove]

        if self.last_clusters_result:
            new_clusters = {}
            for cid, paths in self.last_clusters_result.items():
                filtered = [p for p in paths if p not in paths_to_remove]
                if filtered:
                    new_clusters[cid] = filtered
            self.last_clusters_result = new_clusters if new_clusters else None

        self.save_project_manifest()
        self.refresh_main_gallery()

        if self.last_clusters_result:
            self.render_cluster_tabs(is_restore=True)
        else:
            self.tabs.clear()
            self.status_lbl.setText("清理完毕，等待重新分类...")

    def on_slider_changed(self, value):
        if value <= 30:
            text = f"{value}% (低敏)"
            color = "#00B42A"
        elif value <= 75:
            text = f"{value}% (标准)"
            color = "#1677FF"
        else:
            text = f"{value}% (高敏)"
            color = "#722ED1"

        self.slider_status_lbl.setText(text)
        self.slider_status_lbl.setStyleSheet(
            f"font-size: 13px; font-weight: bold; color: {color}; border: none; background: transparent;")

        self.similarity_slider.setStyleSheet(f"""
            QSlider::groove:horizontal {{
                border: none; height: 6px; background: #E5E6EB; border-radius: 3px;
            }}
            QSlider::sub-page:horizontal {{
                background: {color}; border-radius: 3px;
            }}
            QSlider::handle:horizontal {{
                background: #FFFFFF; border: 1px solid #C9CDD4; width: 14px;
                margin-top: -4px; margin-bottom: -4px; border-radius: 7px;
            }}
            QSlider::handle:horizontal:hover {{
                border: 1px solid {color};
            }}
        """)

    def get_or_create_thumbnail_file(self, img_path):
        os.makedirs(GLOBAL_THUMB_CACHE_DIR, exist_ok=True)
        mtime = os.path.getmtime(img_path) if os.path.exists(img_path) else 0
        hash_seed = f"{os.path.abspath(img_path)}_{mtime}".encode('utf-8')
        file_hash = hashlib.md5(hash_seed).hexdigest()
        thumb_path = os.path.join(GLOBAL_THUMB_CACHE_DIR, f"{file_hash}.jpg")

        if not os.path.exists(thumb_path):
            try:
                reader = QImageReader(img_path)
                reader.setAutoTransform(True)
                sz = reader.size()
                if sz.isValid():
                    reader.setScaledSize(sz.scaled(256, 256, Qt.KeepAspectRatio))
                img = reader.read()
                if not img.isNull():
                    img.save(thumb_path, "JPEG", 85)
                else:
                    return img_path
            except Exception:
                return img_path
        return thumb_path

    def create_rounded_pixmap(self, img_path, size=140, radius=8):
        original = QPixmap(img_path)
        if original.isNull(): return QPixmap()

        side = min(original.width(), original.height())
        x = (original.width() - side) // 2
        y = (original.height() - side) // 2
        cropped = original.copy(x, y, side, side)

        scaled = cropped.scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        rounded = QPixmap(size, size)
        rounded.fill(Qt.transparent)

        painter = QPainter(rounded)
        painter.setRenderHint(QPainter.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(0, 0, size, size, radius, radius)
        painter.setClipPath(path)
        painter.drawPixmap(0, 0, scaled)
        painter.end()
        return rounded

    def create_gallery_grid(self, image_paths, is_source=False):
        list_widget = QListWidget()
        list_widget.setViewMode(QListWidget.IconMode)
        list_widget.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        list_widget.verticalScrollBar().setSingleStep(40)

        list_widget.setSelectionMode(QListWidget.ExtendedSelection)

        icon_sz = 100 if is_source else 130
        list_widget.setIconSize(QSize(icon_sz, icon_sz))
        list_widget.setResizeMode(QListWidget.Adjust)
        list_widget.setSpacing(12)
        list_widget.setMovement(QListWidget.Static)
        list_widget.setWordWrap(False)

        bg_color = "#F0F2F5" if is_source else "#FFFFFF"
        list_widget.setStyleSheet(f"""
            QListWidget {{ background-color: {bg_color}; border: 1px solid #E5E6EB; border-radius: 8px; padding: 10px; outline: none; }}
            QListWidget::item {{ background-color: transparent; border-radius: 8px; padding: 4px; color: #1D2129; border: 1px solid transparent; }}
            QListWidget::item:hover {{ background-color: #F0F5FF; color: #1677FF; }}
            QListWidget::item:selected {{ background-color: #E6F4FF; border: 1px solid #1677FF; }}
        """)

        font_metrics = list_widget.fontMetrics()
        for img_path in image_paths:
            if not os.path.exists(img_path): continue

            item = QListWidgetItem()
            thumb_img_path = self.get_or_create_thumbnail_file(img_path)
            pixmap = self.create_rounded_pixmap(thumb_img_path, size=icon_sz, radius=8)

            if not pixmap.isNull():
                item.setIcon(QIcon(pixmap))

            img_name = os.path.basename(img_path)
            elided_name = font_metrics.elidedText(img_name, Qt.ElideRight, icon_sz - 4)
            item.setText(elided_name)
            item.setData(Qt.UserRole, img_path)

            item.setSizeHint(QSize(icon_sz + 8, icon_sz + 28))
            item.setTextAlignment(Qt.AlignHCenter | Qt.AlignBottom)
            item.setToolTip(f"支持按住 Ctrl 多选\n双击查看大图\n文件: {img_name}")
            list_widget.addItem(item)

            QApplication.processEvents()

        list_widget.itemDoubleClicked.connect(self.preview_image)
        return list_widget

    def load_project_pipeline(self, path):
        self.project_path = path
        self.manifest_path = os.path.join(self.project_path, "cyber_vault_manifest.json")
        self.save_history_record(path)

        self.imported_files = []
        self.last_clusters_result = None
        self.tabs.clear()

        self.title_lbl.setText(f"工程: {os.path.basename(self.project_path)}")
        self.status_lbl.setText("载入项目数据中...")

        self.load_project_manifest()
        self.stack.setCurrentIndex(1)

    def load_project_manifest(self):
        if os.path.exists(self.manifest_path):
            try:
                with open(self.manifest_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    saved_files = data.get("imported_files", [])
                    self.imported_files = [path for path in saved_files if os.path.exists(path)]

                    saved_clusters = data.get("last_clusters_result", None)
                    if saved_clusters:
                        restored_clusters = {}
                        for cid, paths in saved_clusters.items():
                            valid_paths = [p for p in paths if os.path.exists(p)]
                            if valid_paths: restored_clusters[cid] = valid_paths

                        if restored_clusters:
                            self.last_clusters_result = restored_clusters
                            self.render_cluster_tabs(is_restore=True)
                            self.btn_export.setEnabled(True)
            except Exception:
                pass
        self.refresh_main_gallery()

    def save_project_manifest(self):
        try:
            data = {"imported_files": self.imported_files, "last_clusters_result": self.last_clusters_result}
            with open(self.manifest_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=4)
        except Exception:
            pass

    def preview_image(self, item):
        img_path = item.data(Qt.UserRole)
        if not img_path or not os.path.exists(img_path): return

        dialog = QDialog(self)
        dialog.setWindowTitle(f"🖼️ 查看原图 - {os.path.basename(img_path)}")
        dialog.setMinimumSize(800, 600)
        dialog.setStyleSheet("QDialog { background-color: #FFFFFF; }")
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel()
        lbl.setAlignment(Qt.AlignCenter)
        pixmap = QPixmap(img_path)
        lbl.setPixmap(pixmap.scaled(1200, 800, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        layout.addWidget(lbl)
        dialog.exec()

    def refresh_main_gallery(self):
        new_gallery = self.create_gallery_grid(self.imported_files, is_source=True)
        if hasattr(self, 'source_gallery') and self.source_gallery:
            self.source_layout.removeWidget(self.source_gallery)
            self.source_gallery.deleteLater()

        self.source_gallery = new_gallery
        self.source_layout.addWidget(self.source_gallery)
        self.source_header.setText(f"📦 全部图片 ({len(self.imported_files)}张)")

        if not self.imported_files:
            self.status_lbl.setText("请点击右侧按钮导入需要分类的图片。")

    def import_images(self):
        file_paths, _ = QFileDialog.getOpenFileNames(
            self, "选择要导入的图片", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp)"
        )
        if not file_paths: return

        imported_count = 0
        for src_path in file_paths:
            if src_path not in self.imported_files:
                self.imported_files.append(src_path)
                imported_count += 1

        self.save_project_manifest()
        self.refresh_main_gallery()
        self.btn_export.setEnabled(False)
        self.last_clusters_result = None
        self.tabs.clear()

        self.status_lbl.setText(f"已导入 {len(self.imported_files)} 张图片，等待分类。")
        self.status_lbl.setStyleSheet("font-size: 13px; color: #1D2129;")

    def refresh_model_availability(self):
        refresh_model_combo(self.model_combo)
        installed = installed_model_ids()
        if is_model_installed(self.model_combo.currentData()):
            self._last_valid_model_id = self.model_combo.currentData()
        elif self._last_valid_model_id not in installed:
            self._last_valid_model_id = installed[0] if installed else None

    def _revert_to_installed_model(self):
        installed = installed_model_ids()
        target = self._last_valid_model_id if self._last_valid_model_id in installed else None
        if target is None:
            target = installed[0] if installed else None
        if target is None:
            return
        index = self.model_combo.findData(target)
        if index >= 0 and self.model_combo.currentIndex() != index:
            self.model_combo.blockSignals(True)
            self.model_combo.setCurrentIndex(index)
            self.model_combo.blockSignals(False)
        self._last_valid_model_id = target
        refresh_model_combo(self.model_combo)

    def on_model_selection_changed(self, index):
        model_id = self.model_combo.itemData(index)
        if model_id not in MODEL_ORDER:
            return
        if is_model_installed(model_id):
            self._last_valid_model_id = model_id
            return
        action = prompt_missing_model(self, model_id)
        if action == "download":
            ModelManagerDialog(self, focus_model=model_id).exec()
        self.refresh_model_availability()
        if not is_model_installed(model_id):
            self._revert_to_installed_model()

    def run_clustering(self):
        if not self.imported_files:
            QMessageBox.warning(self, "提示", "请先导入图片！")
            return

        selected_model = self.model_combo.currentData()
        if not is_model_installed(selected_model):
            action = prompt_missing_model(self, selected_model)
            if action == "download":
                ModelManagerDialog(self, focus_model=selected_model).exec()
                self.refresh_model_availability()
            return

        app_inst = QApplication.instance()
        main_hub = getattr(app_inst, "main_hub", None)
        if main_hub and main_hub.active_worker and main_hub.active_worker.isRunning():
            QMessageBox.warning(self, "任务进行中",
                                "后台已有任务在运行，请等待完成后再试。")
            return

        self.btn_import.setEnabled(False)
        self.btn_cluster.setEnabled(False)
        self.btn_export.setEnabled(False)
        self.model_combo.setEnabled(False)
        self.status_lbl.setText("⚙️ 引擎扫描中 (增量缓存将直接跳过推理)...")
        self.status_lbl.setStyleSheet("font-size: 13px; color: #1677FF; font-weight: bold;")

        slider_val = self.similarity_slider.value()
        sim_val = 0.60 + ((slider_val - 1) / 99.0) * 0.30
        self.worker = ClusterWorker(self.imported_files, target_similarity=sim_val, model_type=selected_model)


        if main_hub:
            main_hub.active_worker = self.worker

        self.worker.finished_signal.connect(self.on_clustering_success)
        self.worker.error_signal.connect(self.on_clustering_error)
        self.worker.start()

    def on_clustering_success(self, clusters_result, detected_k):
        self.btn_import.setEnabled(True)
        self.btn_cluster.setEnabled(True)
        self.btn_export.setEnabled(True)
        self.model_combo.setEnabled(True)
        self.last_clusters_result = clusters_result

        self.save_project_manifest()
        self.render_cluster_tabs()

    def render_cluster_tabs(self, is_restore=False):
        detected_k = len(self.last_clusters_result) if self.last_clusters_result else 0
        if is_restore:
            self.status_lbl.setText(f"✅ 分组完成，共 {detected_k} 组。")
        else:
            self.status_lbl.setText(f"✅ 分组完成，共 {detected_k} 组。")

        self.status_lbl.setStyleSheet("font-size: 13px; color: #00B42A; font-weight: bold;")
        self.tabs.clear()

        if self.last_clusters_result:
            for cluster_id, img_paths in self.last_clusters_result.items():
                gallery = self.create_gallery_grid(img_paths, is_source=False)
                tab_title = f"🏷️ 分组 {int(cluster_id) + 1} ({len(img_paths)}张)"
                self.tabs.addTab(gallery, tab_title)

    def export_physical_clusters(self):
        if not self.last_clusters_result: return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_export_dir = os.path.join(self.project_path, "导出结果", f"分类_{timestamp}")

        try:
            os.makedirs(batch_export_dir, exist_ok=True)
            total_copied = 0

            for cluster_id, img_paths in self.last_clusters_result.items():
                cluster_folder_path = os.path.join(batch_export_dir, f"分组_{int(cluster_id) + 1}")
                os.makedirs(cluster_folder_path, exist_ok=True)

                for src_path in img_paths:
                    img_name = os.path.basename(src_path)
                    dst_path = os.path.join(cluster_folder_path, img_name)
                    if os.path.exists(src_path) and src_path != dst_path:
                        shutil.copy(src_path, dst_path)
                        total_copied += 1

            QMessageBox.information(self, "导出成功",
                                    f"🎉 图片已成功分组并保存！\n\n共导出 {total_copied} 张图片。\n保存位置：{batch_export_dir}")
            open_folder_if_enabled(batch_export_dir)
        except Exception as e:
            QMessageBox.critical(self, "导出错误", f"导出文件时发生错误: {str(e)}")

    def on_clustering_error(self, error_msg):
        self.btn_import.setEnabled(True)
        self.btn_cluster.setEnabled(True)
        self.model_combo.setEnabled(True)
        self.status_lbl.setText("❌ 分析中断。")
        self.status_lbl.setStyleSheet("font-size: 13px; color: #F53F3F;")
        QMessageBox.critical(self, "发生错误", error_msg)

    def load_history_list(self):
        self.history_list.clear()
        if os.path.exists(CLUSTER_HISTORY_FILE):
            try:
                with open(CLUSTER_HISTORY_FILE, 'r', encoding='utf-8') as f:
                    history = json.load(f)
                    seen = set()
                    valid_paths = []
                    for p in history:
                        norm_p = os.path.normpath(p)
                        if norm_p not in seen and os.path.exists(norm_p):
                            seen.add(norm_p)
                            valid_paths.append(norm_p)

                    for path in valid_paths[:5]:
                        item = QListWidgetItem()
                        item.setData(Qt.UserRole, path)
                        widget = ProjectHistoryItem(os.path.basename(path), path)
                        item.setSizeHint(widget.sizeHint())
                        self.history_list.addItem(item)
                        self.history_list.setItemWidget(item, widget)
            except Exception:
                pass

    def save_history_record(self, path):
        path = os.path.normpath(path)
        history = []
        if os.path.exists(CLUSTER_HISTORY_FILE):
            try:
                with open(CLUSTER_HISTORY_FILE, 'r', encoding='utf-8') as f:
                    history = [os.path.normpath(p) for p in json.load(f)]
            except Exception:
                pass
        if path in history: history.remove(path)
        history.insert(0, path)
        with open(CLUSTER_HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(history[:5], f, ensure_ascii=False)

    def on_history_double_clicked(self, item):
        path = item.data(Qt.UserRole)
        if path and os.path.exists(path):
            self.load_project_pipeline(path)

    def on_click_create_project(self):
        target_dir = QFileDialog.getExistingDirectory(self, "选择存放项目的文件夹")
        if not target_dir: return
        proj_name, ok = QInputDialog.getText(self, "新建", "请输入项目名称:")
        if ok and proj_name:
            p = os.path.normpath(os.path.join(target_dir, proj_name))
            os.makedirs(p, exist_ok=True)
            self.load_project_pipeline(p)

    def on_click_open_project(self):
        path = QFileDialog.getExistingDirectory(self, "选择已有的项目文件夹")
        if path: self.load_project_pipeline(os.path.normpath(path))
