import os
import sys
import shutil
import json
import cv2
import hashlib
import subprocess
from datetime import datetime
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel,
                               QPushButton, QListWidget, QTabWidget, QMessageBox,
                               QFileDialog, QListWidgetItem, QSplitter, QFrame,
                               QStackedWidget, QInputDialog, QApplication, QSlider,
                               QComboBox, QDialog, QDialogButtonBox, QProgressDialog)
from PySide6.QtCore import Qt, QSize, QThread, Signal

from PySide6.QtGui import QPixmap, QIcon, QPainter, QPainterPath, QColor


sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from app_paths import app_root
from backend.plugin_video_slicer.slicer_engine import VideoSlicerEngine
from frontend.model_manager import (MODEL_ORDER, ModelManagerDialog, installed_model_ids,
                                     is_model_installed, model_combo_label, prompt_missing_model,
                                     refresh_model_combo)
from frontend.settings_store import open_folder_if_enabled

SLICER_HISTORY_FILE = os.path.join(os.path.expanduser("~"), ".cyber_vault_slicer_history.json")


def resolve_ffmpeg_executable(project_root):

    bundled = os.path.join(project_root, "tools", "ffmpeg", "ffmpeg.exe")
    if os.path.isfile(bundled):
        return bundled
    return shutil.which("ffmpeg")


class ProjectHistoryItem(QWidget):


    def __init__(self, name, path):
        super().__init__()
        self.setFixedHeight(84)
        self.project_path = path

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

        icon_lbl = QLabel("✂️")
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


        metrics = title_lbl.fontMetrics()
        elided_path = metrics.elidedText(path, Qt.ElideRight, 200)
        path_lbl = QLabel(elided_path)
        path_lbl.setToolTip(path)
        path_lbl.setStyleSheet("font-size: 12px; color: #86909C; border: none; background: transparent;")
        text_layout.addWidget(path_lbl)

        layout.addLayout(text_layout)
        layout.addStretch(1)

        manifest_path = os.path.join(path, "slicer_manifest.json")
        preview_videos = self.get_preview_videos(manifest_path)

        if preview_videos:
            thumb_layout = QHBoxLayout()
            thumb_layout.setSpacing(6)
            thumb_layout.setAlignment(Qt.AlignVCenter)

            for vid_path in preview_videos:
                thumb_lbl = QLabel()
                thumb_lbl.setFixedSize(48, 44)
                thumb_lbl.setStyleSheet("border-radius: 4px; background-color: #F2F3F5; border: 1px solid #E5E6EB;")

                cached_pic = self.get_or_create_thumbnail(vid_path, path)
                if cached_pic:
                    pixmap = self.create_thumbnail(cached_pic, width=48, height=44, radius=4)
                    if not pixmap.isNull():
                        thumb_lbl.setPixmap(pixmap)
                thumb_layout.addWidget(thumb_lbl)

            layout.addLayout(thumb_layout)

        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)

    def get_preview_videos(self, manifest_path):
        if not os.path.exists(manifest_path): return []
        try:
            with open(manifest_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                source = data.get("source_video", "")
                if source and os.path.exists(source): return [source]
        except Exception:
            pass
        return []

    def get_or_create_thumbnail(self, video_path, project_path):

        thumb_dir = os.path.join(project_path, ".thumbnails")
        os.makedirs(thumb_dir, exist_ok=True)
        mtime = os.path.getmtime(video_path) if os.path.exists(video_path) else 0
        hash_seed = f"{os.path.abspath(video_path)}_{mtime}".encode('utf-8')
        file_hash = hashlib.md5(hash_seed).hexdigest()
        thumb_path = os.path.join(thumb_dir, f"{file_hash}.jpg")

        if not os.path.exists(thumb_path):
            try:
                cap = cv2.VideoCapture(video_path)
                ret, frame = cap.read()
                cap.release()
                if ret:
                    h, w = frame.shape[:2]
                    target_w = 256
                    target_h = int(target_w * (h / w))
                    resized = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
                    is_success, buffer = cv2.imencode(".jpg", resized)
                    if is_success:
                        with open(thumb_path, "wb") as f:
                            f.write(buffer.tobytes())
                else:
                    return None
            except Exception:
                return None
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


class GroupExportCard(QFrame):


    def __init__(self, cid, group_name, count, is_core=True):
        super().__init__()
        self.cid = cid
        self.is_core = is_core
        self.checked = is_core
        self.setObjectName("export_card")
        self.init_ui(group_name, count)
        self.update_style()

    def init_ui(self, group_name, count):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(15, 8, 15, 8)
        layout.setSpacing(12)

        self.status_icon = QLabel()
        self.status_icon.setStyleSheet("font-size: 16px; font-weight: bold; border: none; background: transparent;")
        layout.addWidget(self.status_icon)

        self.info_lbl = QLabel(f"{group_name} (包含 {count} 个镜头)")
        self.info_lbl.setStyleSheet(
            "font-size: 12px; font-weight: bold; color: #1D2129; border: none; background: transparent;")
        layout.addWidget(self.info_lbl)

        layout.addStretch(1)

        self.status_text = QLabel()
        self.status_text.setStyleSheet("font-size: 11px; font-weight: bold; border: none; background: transparent;")
        layout.addWidget(self.status_text)

        self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, event):

        if event.button() == Qt.LeftButton:
            self.checked = not self.checked
            self.update_style()
        super().mousePressEvent(event)

    def update_style(self):

        if self.checked:
            self.status_icon.setText("✔️")
            self.status_icon.setStyleSheet(
                "color: #00B42A; font-size: 16px; font-weight: bold; border: none; background: transparent;")
            self.status_text.setText("[ 导出 ]")
            self.status_text.setStyleSheet(
                "color: #00B42A; font-size: 11px; font-weight: bold; border: none; background: transparent;")
            self.setStyleSheet("""
                QFrame#export_card {
                    background-color: #F0F9EB;
                    border: 2px solid #00B42A;
                    border-radius: 8px;
                }
            """)
        else:
            self.status_icon.setText("❌")
            self.status_icon.setStyleSheet(
                "color: #F53F3F; font-size: 13px; font-weight: bold; border: none; background: transparent;")
            self.status_text.setText("[ 忽略 ]")
            self.status_text.setStyleSheet(
                "color: #F53F3F; font-size: 11px; font-weight: bold; border: none; background: transparent;")
            self.setStyleSheet("""
                QFrame#export_card {
                    background-color: #FFF2F0;
                    border: 2px solid #F53F3F;
                    border-radius: 8px;
                }
            """)


class ExportSelectionDialog(QDialog):


    def __init__(self, clusters_result, parent=None):
        super().__init__(parent)
        self.clusters_result = clusters_result
        self.setWindowTitle("💾 导出选项")
        self.setMinimumWidth(450)
        self.setMinimumHeight(480)
        self.setStyleSheet("QDialog { background-color: #FFFFFF; font-family: 'Microsoft YaHei'; }")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        title_lbl = QLabel("📂 请配置需要导出的镜头分组 (点击卡片实现红绿无缝切换):")
        title_lbl.setStyleSheet("font-size: 13px; color: #1D2129; font-weight: bold;")
        layout.addWidget(title_lbl)

        self.list_widget = QListWidget()
        self.list_widget.setStyleSheet("""
            QListWidget { border: 1px solid #E5E6EB; border-radius: 6px; background-color: #F7F8FA; padding: 5px; }
            QListWidget::item { background: transparent; border: none; padding: 0px; margin-bottom: 6px; }
            QListWidget::item:selected { background: transparent; border: none; outline: none; }
        """)
        layout.addWidget(self.list_widget)

        self.cards = []
        sorted_keys = sorted([k for k in self.clusters_result.keys() if k != -1])
        if -1 in self.clusters_result:
            sorted_keys.append(-1)

        for cid in sorted_keys:
            scenes = self.clusters_result[cid]
            group_name = "废件回收站" if cid == -1 else f"主力核心 {cid + 1}"
            is_core = (cid != -1)

            card = GroupExportCard(cid, group_name, len(scenes), is_core)
            self.cards.append(card)

            item = QListWidgetItem()
            item.setSizeHint(QSize(100, 52))
            self.list_widget.addItem(item)
            self.list_widget.setItemWidget(item, card)

        btn_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btn_box.button(QDialogButtonBox.Ok).setText("确认并静默输出")
        btn_box.button(QDialogButtonBox.Cancel).setText("取消")
        btn_box.setStyleSheet("""
            QPushButton { padding: 6px 15px; border-radius: 4px; font-weight: bold; }
            QPushButton[text="确认并静默输出"] { background-color: #1677FF; color: white; border: none; }
            QPushButton[text="确认并静默输出"]:hover { background-color: #0958D9; }
            QPushButton[text="取消"] { background-color: #F2F3F5; color: #4E5969; border: none; }
        """)
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        layout.addWidget(btn_box)

    def get_selected_cids(self):
        return [card.cid for card in self.cards if card.checked]


class DetectionWorker(QThread):
    finished_signal = Signal(list)
    error_signal = Signal(str)

    def __init__(self, video_path, project_path, sensitivity=0.85, min_duration=1.0):
        super().__init__()
        self.video_path = video_path
        self.project_path = project_path
        self.sensitivity = sensitivity
        self.min_duration = min_duration

    def run(self):
        try:
            engine = VideoSlicerEngine()
            if engine.process_scene_detection(self.video_path, self.project_path, self.sensitivity, self.min_duration):
                self.finished_signal.emit(engine.scenes)
            else:
                self.error_signal.emit("视频解析失败，请检查文件是否损坏。")
        except Exception as e:
            self.error_signal.emit(f"物理切片时发生错误: {str(e)}")


class PurifyWorker(QThread):

    finished_signal = Signal(object, int)
    error_signal = Signal(str)

    def __init__(self, scenes, video_path, strict_sim, relaxed_sim, model_type):
        super().__init__()
        self.scenes = scenes
        self.video_path = video_path
        self.strict_sim = strict_sim
        self.relaxed_sim = relaxed_sim
        self.model_type = model_type

    def run(self):
        try:
            engine = VideoSlicerEngine(model_type=self.model_type)
            engine.scenes = self.scenes


            if not engine.extract_features(video_path=self.video_path):
                self.error_signal.emit("特征提取失败。")
                return

            clusters = engine.run_two_step_clustering(strict_sim=self.strict_sim, relaxed_sim=self.relaxed_sim)
            valid_groups = len([k for k in clusters.keys() if k != -1])
            self.finished_signal.emit(clusters, valid_groups)
        except Exception as e:
            self.error_signal.emit(f"提纯失败: {str(e)}")


class AutoExportWorker(QThread):

    progress_signal = Signal(int)
    finished_signal = Signal(str)
    error_signal = Signal(str)

    def __init__(self, clusters_result, selected_cids, source_video, export_dir, ffmpeg_exe):
        super().__init__()
        self.clusters_result = clusters_result
        self.selected_cids = selected_cids
        self.source_video = source_video
        self.export_dir = export_dir
        self.ffmpeg_exe = ffmpeg_exe

    def run(self):
        try:
            os.makedirs(self.export_dir, exist_ok=True)

            tasks = []
            for cid in self.selected_cids:
                if cid in self.clusters_result:
                    for scene in self.clusters_result[cid]:
                        tasks.append((cid, scene))

            total_tasks = len(tasks)
            completed_tasks = 0

            startupinfo = None
            if os.name == 'nt':
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                startupinfo.wShowWindow = 0

            for cid, scene in tasks:
                group_dir = os.path.join(self.export_dir, "Core_垃圾箱" if cid == -1 else f"Core_{cid + 1}")
                os.makedirs(group_dir, exist_ok=True)
                out_file = os.path.join(group_dir, f"clip_{scene['id']:04d}.mp4")

                cmd = [
                    self.ffmpeg_exe, "-y", "-ss", f"{scene['start_time']:.3f}",
                    "-to", f"{scene['end_time']:.3f}", "-i", self.source_video,
                    "-c:v", "libx264", "-crf", "18", "-preset", "ultrafast",
                    "-c:a", "aac", out_file
                ]

                subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    startupinfo=startupinfo,
                    check=True
                )

                completed_tasks += 1
                self.progress_signal.emit(completed_tasks)

            self.finished_signal.emit(self.export_dir)
        except Exception as e:
            self.error_signal.emit(str(e))


class CyberSlicerWorkspaceUI(QWidget):
    request_return_home = Signal()

    def __init__(self):
        super().__init__()
        self.project_path = ""
        self.manifest_path = ""
        self.source_video = ""
        self.scenes_list = []
        self.clusters_result = None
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
            QScrollBar:add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; border: none; background-color: transparent; }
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
        main_title = QLabel("视频切片")
        main_title.setStyleSheet("font-size: 32px; font-weight: bold; color: #1D2129; background: transparent;")
        main_title.setAlignment(Qt.AlignCenter)
        header_layout.addWidget(main_title)
        sub_title = QLabel("按镜头切分长视频，过滤废片，批量导出。")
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
            "QListWidget { background-color: transparent; border: none; outline: none; } QListWidget::item { background-color: transparent; border: none; padding: 0px; margin-bottom: 4px; }")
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
        frame_model.setFixedHeight(52)
        frame_model.setStyleSheet(
            "QFrame { background-color: #FFFFFF; border: 1px solid #E5E6EB; border-radius: 8px; }")
        model_layout = QHBoxLayout(frame_model)
        model_layout.setContentsMargins(12, 0, 12, 0)
        model_layout.setSpacing(10)

        lbl_model_icon = QLabel("🧠 视觉引擎:")
        lbl_model_icon.setStyleSheet("font-size: 13px; font-weight: bold; color: #1D2129; border: none;")
        model_layout.addWidget(lbl_model_icon)

        self.model_combo = QComboBox()
        self.model_combo.setFixedSize(180, 32)
        self.model_combo.setStyleSheet(
            "QComboBox { border: 1px solid #E5E6EB; border-radius: 6px; padding-left: 10px; background-color: #F7F8FA; color: #1D2129; font-weight: bold; font-size: 13px; } QComboBox:hover { border: 1px solid #1677FF; background-color: #FFFFFF; }")
        for model_id in MODEL_ORDER:
            self.model_combo.addItem(model_combo_label(model_id), model_id)
        self.model_combo.currentIndexChanged.connect(self.on_model_selection_changed)
        model_layout.addWidget(self.model_combo)

        self.btn_advanced_toggle = QPushButton("⚙️ 高级选项")
        self.btn_advanced_toggle.setFixedSize(95, 32)
        self.btn_advanced_toggle.setCheckable(True)
        self.btn_advanced_toggle.setStyleSheet("""
            QPushButton { background-color: #F2F3F5; color: #4E5969; font-weight: bold; border-radius: 6px; border: 1px solid #E5E6EB; }
            QPushButton:hover { background-color: #E5E6EB; }
            QPushButton:checked { background-color: #E6F4FF; color: #1677FF; border: 1px solid #1677FF; }
        """)
        self.btn_advanced_toggle.clicked.connect(self.toggle_advanced_settings)
        model_layout.addWidget(self.btn_advanced_toggle)
        panel_header_layout.addWidget(frame_model)

        frame_info = QFrame()
        frame_info.setFixedHeight(52)
        frame_info.setStyleSheet("QFrame { background-color: #FFFFFF; border: 1px solid #E5E6EB; border-radius: 8px; }")
        info_layout = QVBoxLayout(frame_info)
        info_layout.setContentsMargins(15, 6, 15, 6)
        info_layout.setSpacing(2)

        self.title_lbl = QLabel("工程: -")
        self.title_lbl.setStyleSheet(
            "font-size: 13px; font-weight: bold; color: #1D2129; border: none; background: transparent;")
        self.status_lbl = QLabel("等待导入长视频...")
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

        self.btn_import = QPushButton("📥 导入视频")
        self.btn_import.setFixedSize(90, 32)
        self.btn_import.setStyleSheet(
            "QPushButton { background-color: #00B42A; color: white; font-weight: bold; border-radius: 6px; border: none; } QPushButton:hover { background-color: #009A29; }")
        self.btn_import.clicked.connect(self.import_video)
        btn_layout.addWidget(self.btn_import)

        self.btn_slice = QPushButton("🔪 开始切片")
        self.btn_slice.setFixedSize(90, 32)
        self.btn_slice.setStyleSheet(
            "QPushButton { background-color: #FF7D00; color: white; font-weight: bold; border-radius: 6px; border: none; } QPushButton:hover { background-color: #D25F00; }")
        self.btn_slice.clicked.connect(self.run_slicing)
        btn_layout.addWidget(self.btn_slice)

        self.btn_purify = QPushButton("✨ 开始提纯")
        self.btn_purify.setFixedSize(110, 32)
        self.btn_purify.setStyleSheet(
            "QPushButton { background-color: #1677FF; color: white; font-weight: bold; border-radius: 6px; border: none; } QPushButton:hover { background-color: #0958D9; }")
        self.btn_purify.clicked.connect(self.run_purify)
        btn_layout.addWidget(self.btn_purify)

        self.btn_export = QPushButton("🚀 一键输出")
        self.btn_export.setFixedSize(90, 32)
        self.btn_export.setStyleSheet(
            "QPushButton { background-color: #1D2129; color: white; font-weight: bold; border-radius: 6px; border: none; } QPushButton:hover { background-color: #4E5969; }")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self.execute_auto_export)
        btn_layout.addWidget(self.btn_export)
        actions_vlayout.addLayout(btn_layout)

        slider_layout2 = QHBoxLayout()
        slider_layout2.setContentsMargins(0, 0, 0, 0)
        slider_layout2.setSpacing(8)
        slider_icon2 = QLabel("🎚️ 聚类颗粒度:")
        slider_icon2.setStyleSheet(
            "font-size: 12px; font-weight: bold; color: #1D2129; border: none; background: transparent;")
        slider_layout2.addWidget(slider_icon2)
        self.slider_purify = QSlider(Qt.Horizontal)
        self.slider_purify.setRange(1, 100)
        self.slider_purify.setValue(65)
        self.slider_purify.valueChanged.connect(self.on_slider_purify_changed)
        slider_layout2.addWidget(self.slider_purify)
        self.lbl_purify_val = QLabel("65% (标准)")
        self.lbl_purify_val.setFixedWidth(80)
        self.lbl_purify_val.setStyleSheet(
            "font-size: 12px; font-weight: bold; color: #1677FF; border: none; background: transparent;")
        slider_layout2.addWidget(self.lbl_purify_val)
        actions_vlayout.addLayout(slider_layout2)

        panel_header_layout.addWidget(frame_actions)
        panel_layout.addLayout(panel_header_layout)


        self.advanced_frame = QFrame()
        self.advanced_frame.setFixedWidth(680)
        self.advanced_frame.setFixedHeight(56)
        self.advanced_frame.setVisible(False)
        self.advanced_frame.setStyleSheet("""
            QFrame { background-color: #FFFFFF; border: 1px solid #E5E6EB; border-radius: 8px; }
            QLabel { font-size: 11px; font-weight: bold; color: #4E5969; border: none; background: transparent; }
        """)

        advanced_layout = QHBoxLayout(self.advanced_frame)
        advanced_layout.setContentsMargins(15, 0, 15, 0)
        advanced_layout.setSpacing(12)


        left_layout = QHBoxLayout()
        left_layout.setSpacing(6)
        lbl_sens = QLabel("🔪 敏感度:")
        lbl_sens.setFixedWidth(60)
        left_layout.addWidget(lbl_sens)

        self.slider_slice = QSlider(Qt.Horizontal)
        self.slider_slice.setRange(50, 99)
        self.slider_slice.setValue(85)
        self.slider_slice.valueChanged.connect(self.on_slider_slice_changed)
        left_layout.addWidget(self.slider_slice)

        self.lbl_slice_val = QLabel("85%")
        self.lbl_slice_val.setFixedWidth(35)
        self.lbl_slice_val.setStyleSheet("font-size: 11px; font-weight: bold; color: #FF7D00; border: none;")
        left_layout.addWidget(self.lbl_slice_val)
        advanced_layout.addLayout(left_layout)


        v_line = QFrame()
        v_line.setFrameShape(QFrame.VLine)
        v_line.setFrameShadow(QFrame.Sunken)
        v_line.setStyleSheet("background-color: #E5E6EB; width: 1px; max-height: 24px; border: none;")
        advanced_layout.addWidget(v_line)


        right_layout = QHBoxLayout()
        right_layout.setSpacing(6)
        lbl_dur = QLabel("⏱️ 过滤时长:")
        lbl_dur.setFixedWidth(70)
        right_layout.addWidget(lbl_dur)

        self.slider_duration = QSlider(Qt.Horizontal)
        self.slider_duration.setRange(2, 30)
        self.slider_duration.setValue(10)
        self.slider_duration.valueChanged.connect(self.on_slider_duration_changed)
        right_layout.addWidget(self.slider_duration)

        self.lbl_duration_val = QLabel("1.0s")
        self.lbl_duration_val.setFixedWidth(35)
        self.lbl_duration_val.setStyleSheet("font-size: 11px; font-weight: bold; color: #FF7D00; border: none;")
        right_layout.addWidget(self.lbl_duration_val)
        advanced_layout.addLayout(right_layout)


        self.btn_reset_advanced = QPushButton("🔄 重置")
        self.btn_reset_advanced.setFixedSize(65, 26)
        self.btn_reset_advanced.setStyleSheet("""
            QPushButton { 
                background-color: #F2F3F5; 
                color: #1D2129; 
                font-weight: bold; 
                font-size: 11px; 
                border-radius: 4px; 
                border: 1px solid #C9CDD4; 
            } 
            QPushButton:hover { 
                background-color: #E5E6EB; 
                border: 1px solid #86909C; 
            }
        """)
        self.btn_reset_advanced.clicked.connect(self.reset_advanced_defaults)
        advanced_layout.addWidget(self.btn_reset_advanced)


        adv_outer_layout = QHBoxLayout()
        adv_outer_layout.setContentsMargins(0, 0, 0, 0)
        adv_outer_layout.addWidget(self.advanced_frame)
        adv_outer_layout.addStretch(1)
        panel_layout.addLayout(adv_outer_layout)


        self.main_splitter = QSplitter(Qt.Horizontal)
        self.source_pane = QWidget()
        self.source_layout = QVBoxLayout(self.source_pane)
        self.source_layout.setContentsMargins(0, 0, 10, 0)

        source_header_layout = QHBoxLayout()
        self.source_header = QLabel("🎞️ 切片镜头 (0个)")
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
        self.cluster_header = QLabel("🏷️ 提纯结果")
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

    def update_status(self, text, tooltip=None, is_bold=False, color="#86909C"):
        metrics = self.status_lbl.fontMetrics()
        elided_text = metrics.elidedText(text, Qt.ElideRight, 350)
        self.status_lbl.setText(elided_text)
        if tooltip: self.status_lbl.setToolTip(tooltip)

        font_weight = "bold" if is_bold else "normal"
        self.status_lbl.setStyleSheet(f"font-size: 11px; color: {color}; font-weight: {font_weight}; border: none;")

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

    def toggle_advanced_settings(self, checked):
        self.advanced_frame.setVisible(checked)

    def reset_advanced_defaults(self):
        self.slider_slice.setValue(85)
        self.slider_duration.setValue(10)
        self.update_status("高级选项参数已重置为系统默认值。")

    def on_slider_slice_changed(self, value):
        self.lbl_slice_val.setText(f"{value}%")
        self.slider_slice.setStyleSheet(f"""
            QSlider::groove:horizontal {{ border: none; height: 6px; background: #E5E6EB; border-radius: 3px; }}
            QSlider::sub-page:horizontal {{ background: #FF7D00; border-radius: 3px; }}
            QSlider::handle:horizontal {{ background: #FFFFFF; border: 1px solid #C9CDD4; width: 14px; margin-top: -4px; margin-bottom: -4px; border-radius: 7px; }}
        """)

    def on_slider_duration_changed(self, value):
        val_sec = value / 10.0
        self.lbl_duration_val.setText(f"{val_sec:.1f}s")
        self.slider_duration.setStyleSheet(f"""
            QSlider::groove:horizontal {{ border: none; height: 6px; background: #E5E6EB; border-radius: 3px; }}
            QSlider::sub-page:horizontal {{ background: #FF7D00; border-radius: 3px; }}
            QSlider::handle:horizontal {{ background: #FFFFFF; border: 1px solid #C9CDD4; width: 14px; margin-top: -4px; margin-bottom: -4px; border-radius: 7px; }}
        """)

    def on_slider_purify_changed(self, value):
        if value <= 30:
            text = f"{value}% (低敏)"
            color = "#00B42A"
        elif value <= 75:
            text = f"{value}% (标准)"
            color = "#1677FF"
        else:
            text = f"{value}% (高敏)"
            color = "#722ED1"
        self.lbl_purify_val.setText(text)
        self.lbl_purify_val.setStyleSheet(f"font-size: 12px; font-weight: bold; color: {color}; border: none;")
        self.slider_purify.setStyleSheet(f"""
            QSlider::groove:horizontal {{ border: none; height: 6px; background: #E5E6EB; border-radius: 3px; }}
            QSlider::sub-page:horizontal {{ background: {color}; border-radius: 3px; }}
            QSlider::handle:horizontal {{ background: #FFFFFF; border: 1px solid #C9CDD4; width: 14px; margin-top: -4px; margin-bottom: -4px; border-radius: 7px; }}
        """)

    def create_rounded_pixmap(self, img_path, size=140, radius=8, is_dimmed=False):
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

        if is_dimmed:
            painter.setClipPath(QPainterPath())
            painter.setBrush(Qt.transparent)
            painter.fillRect(0, 0, size, size, Qt.transparent)
            overlay = QPixmap(size, size)
            overlay.fill(Qt.transparent)
            op = QPainter(overlay)
            op.setRenderHint(QPainter.Antialiasing)
            op.setClipPath(path)

            op.fillRect(0, 0, size, size, QColor(0, 0, 0, 160))
            op.end()
            painter.drawPixmap(0, 0, overlay)

        painter.end()
        return rounded

    def get_or_create_thumbnail(self, video_path, project_path):
        thumb_dir = os.path.join(project_path, ".thumbnails")
        os.makedirs(thumb_dir, exist_ok=True)
        mtime = os.path.getmtime(video_path) if os.path.exists(video_path) else 0
        hash_seed = f"{os.path.abspath(video_path)}_{mtime}".encode('utf-8')
        file_hash = hashlib.md5(hash_seed).hexdigest()
        thumb_path = os.path.join(thumb_dir, f"{file_hash}.jpg")

        if not os.path.exists(thumb_path):
            try:
                cap = cv2.VideoCapture(video_path)
                ret, frame = cap.read()
                cap.release()
                if ret:
                    h, w = frame.shape[:2]
                    target_w = 256
                    target_h = int(target_w * (h / w))
                    resized = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
                    is_success, buffer = cv2.imencode(".jpg", resized)
                    if is_success:
                        with open(thumb_path, "wb") as f:
                            f.write(buffer.tobytes())
                else:
                    return None
            except Exception:
                return None
        return thumb_path

    def create_gallery_grid(self, scenes, is_source=False):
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
        for scene in scenes:
            item = QListWidgetItem()
            is_trash = scene.get("is_trash", False)

            if scene.get("is_source_placeholder"):
                thumb_img_path = self.get_or_create_thumbnail(scene["keyframe"], self.project_path)
                display_name = f"原片: {os.path.basename(scene['keyframe'])}"
                tooltip = "这是源视频封面，点击【开始切片】。"
            else:
                thumb_img_path = scene["keyframe"]
                start_str = f"{scene['start_time']:.1f}s"
                end_str = f"{scene['end_time']:.1f}s"

                if is_trash:
                    display_name = f"🚫 纯色废片 [{start_str}-{end_str}]"
                    tooltip = f"双击查看大图\\n此镜头被判定为全黑/纯色帧转场，已物理隔离！"
                else:
                    display_name = f"镜头 {scene['id']:03d} [{start_str}-{end_str}]"
                    tooltip = f"支持按住 Ctrl 多选\\n双击使用默认播放器打开原始视频\\n时间段: {start_str} - {end_str}"

            pixmap = self.create_rounded_pixmap(thumb_img_path, size=icon_sz, radius=8, is_dimmed=is_trash)
            if not pixmap.isNull():
                item.setIcon(QIcon(pixmap))

            elided_name = font_metrics.elidedText(display_name, Qt.ElideRight, icon_sz - 4)

            item.setText(elided_name)
            item.setData(Qt.UserRole, scene)
            item.setSizeHint(QSize(icon_sz + 8, icon_sz + 28))
            item.setTextAlignment(Qt.AlignHCenter | Qt.AlignBottom)
            item.setToolTip(tooltip)
            list_widget.addItem(item)
            QApplication.processEvents()

        list_widget.itemDoubleClicked.connect(self.play_video_segment)
        return list_widget

    def play_video_segment(self, item):
        if self.source_video and os.path.exists(self.source_video):
            try:
                os.startfile(self.source_video)
            except:
                pass

    def remove_selected_source(self):
        self._execute_removal(self.source_gallery.selectedItems())

    def remove_selected_cluster(self):
        current_tab = self.tabs.currentWidget()
        if current_tab: self._execute_removal(current_tab.selectedItems())

    def _execute_removal(self, selected_items):
        if not selected_items: return
        scenes_to_remove = [item.data(Qt.UserRole)["id"] for item in selected_items]
        self.scenes_list = [s for s in self.scenes_list if s["id"] not in scenes_to_remove]
        if self.clusters_result:
            new_clusters = {}
            for cid, scenes in self.clusters_result.items():
                filtered = [s for s in scenes if s["id"] not in scenes_to_remove]
                if filtered: new_clusters[cid] = filtered
            self.clusters_result = new_clusters if new_clusters else None
        self.save_project_manifest()
        self.refresh_main_gallery()
        if self.clusters_result:
            self.render_cluster_tabs(is_restore=True)
        else:
            self.tabs.clear()

    def load_project_pipeline(self, path):
        self.project_path = path
        self.manifest_path = os.path.join(self.project_path, "slicer_manifest.json")
        self.save_history_record(path)

        self.source_video = ""
        self.scenes_list = []
        self.clusters_result = None
        self.tabs.clear()

        self.title_lbl.setText(f"工程: {os.path.basename(self.project_path)}")
        self.update_status("载入提纯工程中...")
        self.load_project_manifest()
        self.stack.setCurrentIndex(1)

    def load_project_manifest(self):
        if os.path.exists(self.manifest_path):
            try:
                with open(self.manifest_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.source_video = data.get("source_video", "")
                    self.scenes_list = data.get("scenes_list", [])
                    raw_clusters = data.get("clusters_result", None)
                    if raw_clusters:
                        self.clusters_result = {int(k): v for k, v in raw_clusters.items()}
                        self.render_cluster_tabs(is_restore=True)
                        self.btn_export.setEnabled(True)
            except Exception:
                pass
        self.refresh_main_gallery()
        if self.source_video:
            self.update_status(f"当前源: {self.source_video}", tooltip=self.source_video)

    def save_project_manifest(self):
        try:
            data = {"source_video": self.source_video, "scenes_list": self.scenes_list,
                    "clusters_result": self.clusters_result}
            with open(self.manifest_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=4)
        except Exception:
            pass

    def refresh_main_gallery(self):
        display_list = self.scenes_list
        if not self.scenes_list and self.source_video:
            display_list = [{
                "id": -999,
                "start_time": 0.0,
                "end_time": 0.0,
                "keyframe": self.source_video,
                "is_source_placeholder": True
            }]

        new_gallery = self.create_gallery_grid(display_list, is_source=True)
        if hasattr(self, 'source_gallery') and self.source_gallery:
            self.source_layout.removeWidget(self.source_gallery)
            self.source_gallery.deleteLater()

        self.source_gallery = new_gallery
        self.source_layout.addWidget(self.source_gallery)

        if not self.scenes_list and self.source_video:
            self.source_header.setText("🎞️ 待切片原片 (1个)")
        else:
            self.source_header.setText(f"🎞️ 切片镜头 ({len(self.scenes_list)}个)")

        if not self.scenes_list:
            if not self.source_video:
                self.update_status("请导入长视频进行处理。")
            else:
                self.update_status("视频已导入，请点击 [开始切片]。")

    def import_video(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择要切片的长视频", "",
                                                   "Videos (*.mp4 *.mov *.webm *.avi *.mkv)")
        if not file_path: return

        self.source_video = file_path
        self.scenes_list = []
        self.clusters_result = None

        self.save_project_manifest()
        self.refresh_main_gallery()
        self.tabs.clear()
        self.btn_export.setEnabled(False)

        self.update_status(f"已锁定源: {self.source_video}", tooltip=self.source_video, color="#1D2129")

        QMessageBox.information(
            self,
            "导入成功",
            f"已载入：{os.path.basename(self.source_video)}\n\n点击【开始切片】扫描并过滤有效镜头。"
        )

    def run_slicing(self):
        if not self.source_video or not os.path.exists(self.source_video):
            QMessageBox.warning(self, "提示", "请先导入有效的视频文件！")
            return

        app_inst = QApplication.instance()
        main_hub = getattr(app_inst, "main_hub", None)
        if main_hub and main_hub.active_worker and main_hub.active_worker.isRunning():
            QMessageBox.warning(self, "任务进行中",
                                "后台已有任务在运行，请等待完成后再试。")
            return

        self.btn_slice.setEnabled(False)
        self.update_status("🔪 极速直方图扫描中，正在剥离无用碎片...", is_bold=True, color="#FF7D00")

        sens = self.slider_slice.value() / 100.0
        min_duration = self.slider_duration.value() / 10.0

        self.detect_worker = DetectionWorker(self.source_video, self.project_path, sens, min_duration)

        if main_hub:
            main_hub.active_worker = self.detect_worker

        self.detect_worker.finished_signal.connect(self.on_slicing_success)
        self.detect_worker.error_signal.connect(self.on_process_error)
        self.detect_worker.start()

    def on_slicing_success(self, scenes):
        self.btn_slice.setEnabled(True)
        self.scenes_list = scenes
        self.save_project_manifest()
        self.refresh_main_gallery()
        self.update_status(f"✅ 切片完成！共提取 {len(scenes)} 个镜头。", is_bold=True, color="#00B42A")

    def run_purify(self):
        if not self.scenes_list:
            QMessageBox.warning(self, "提示", "请先执行 [开始切片]。")
            return

        model_type = self.model_combo.currentData()
        if not is_model_installed(model_type):
            action = prompt_missing_model(self, model_type)
            if action == "download":
                ModelManagerDialog(self, focus_model=model_type).exec()
                self.refresh_model_availability()
            return

        app_inst = QApplication.instance()
        main_hub = getattr(app_inst, "main_hub", None)
        if main_hub and main_hub.active_worker and main_hub.active_worker.isRunning():
            QMessageBox.warning(self, "任务进行中",
                                "后台已有任务在运行，请等待完成后再试。")
            return

        self.btn_purify.setEnabled(False)
        self.model_combo.setEnabled(False)
        self.update_status("✨ 正在提纯并分组...", is_bold=True, color="#1677FF")

        slider_val = self.slider_purify.value()
        strict_sim = 0.65 + ((slider_val - 1) / 99.0) * 0.30
        relaxed_sim = max(0.50, strict_sim - 0.15)
        self.purify_worker = PurifyWorker(self.scenes_list, self.source_video, strict_sim, relaxed_sim, model_type)

        if main_hub:
            main_hub.active_worker = self.purify_worker

        self.purify_worker.finished_signal.connect(self.on_purify_success)
        self.purify_worker.error_signal.connect(self.on_process_error)
        self.purify_worker.start()

    def on_purify_success(self, clusters_result, valid_groups):
        self.btn_purify.setEnabled(True)
        self.model_combo.setEnabled(True)
        self.btn_export.setEnabled(True)
        self.clusters_result = clusters_result
        self.save_project_manifest()
        self.render_cluster_tabs()

    def render_cluster_tabs(self, is_restore=False):
        valid_groups = len([k for k in self.clusters_result.keys() if k != -1])
        trash_count = len(self.clusters_result.get(-1, []))
        self.update_status(f"✅ 提纯完成！提取 {valid_groups} 个有效核心，隔离 {trash_count} 个废片。", is_bold=True,
                           color="#00B42A")
        self.tabs.clear()

        sorted_keys = sorted([k for k in self.clusters_result.keys() if k != -1])
        for cid in sorted_keys:
            scenes = self.clusters_result[cid]
            gallery = self.create_gallery_grid(scenes, is_source=False)
            self.tabs.addTab(gallery, f"🏷️ 主力核心 {cid + 1} ({len(scenes)}个)")

        if -1 in self.clusters_result:
            trash_scenes = self.clusters_result[-1]
            gallery = self.create_gallery_grid(trash_scenes, is_source=False)
            tab_idx = self.tabs.addTab(gallery, f"🗑️ 废件回收站 ({len(trash_scenes)}个)")
            self.tabs.tabBar().setTabTextColor(tab_idx, Qt.red)

    def execute_auto_export(self):

        if not self.clusters_result: return

        app_inst = QApplication.instance()
        main_hub = getattr(app_inst, "main_hub", None)
        if main_hub and main_hub.active_worker and main_hub.active_worker.isRunning():
            QMessageBox.warning(self, "任务进行中",
                                "后台已有任务在运行，请等待完成后再试。")
            return

        project_root = str(app_root())
        ffmpeg_exe = resolve_ffmpeg_executable(project_root)

        if not ffmpeg_exe:
            QMessageBox.critical(
                self, "缺少 FFmpeg 组件",
                "为实现全自动静默导出，请先安装 FFmpeg 并将其加入系统 PATH，或把 ffmpeg.exe 放到以下位置：\n\n"
                f"{os.path.join(project_root, 'tools', 'ffmpeg', 'ffmpeg.exe')}\n\n"
                "下载地址：https://ffmpeg.org/download.html"
            )
            return

        dialog = ExportSelectionDialog(self.clusters_result, self)
        if dialog.exec() != QDialog.Accepted: return

        selected_cids = dialog.get_selected_cids()
        if not selected_cids: return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        export_dir = os.path.join(self.project_path, "切片输出", f"Final_Clips_{timestamp}")
        total_clips = sum(len(self.clusters_result[cid]) for cid in selected_cids)

        self.progress_dlg = QProgressDialog("正在精准重建关键帧并输出 (libx264)...", "", 0, total_clips, self)
        self.progress_dlg.setCancelButton(None)
        self.progress_dlg.setWindowTitle("🤖 后台精密切割中")
        self.progress_dlg.setWindowModality(Qt.WindowModal)
        self.progress_dlg.setAutoClose(True)
        self.progress_dlg.show()

        self.export_worker = AutoExportWorker(
            self.clusters_result, selected_cids, self.source_video, export_dir, ffmpeg_exe
        )

        if main_hub:
            main_hub.active_worker = self.export_worker

        self.export_worker.progress_signal.connect(self.progress_dlg.setValue)
        self.export_worker.finished_signal.connect(self.on_export_finished)
        self.export_worker.error_signal.connect(self.on_process_error)

        self.export_worker.start()

    def on_export_finished(self, export_dir):
        if getattr(self, "progress_dlg", None) is not None:
            self.progress_dlg.close()
            self.progress_dlg = None
        QMessageBox.information(self, "✨ 导出完毕",
                                f"所有选择的镜头已后台全自动裁剪完成！\n成果已存放在：\n{export_dir}")
        open_folder_if_enabled(export_dir)

    def on_process_error(self, msg):
        if getattr(self, "progress_dlg", None) is not None:
            self.progress_dlg.close()
            self.progress_dlg = None
        self.btn_slice.setEnabled(True)
        self.btn_purify.setEnabled(True)
        self.model_combo.setEnabled(True)
        self.update_status(f"❌ 错误: {msg}", is_bold=True, color="#F53F3F")

    def load_history_list(self):
        self.history_list.clear()
        if os.path.exists(SLICER_HISTORY_FILE):
            try:
                with open(SLICER_HISTORY_FILE, 'r', encoding='utf-8') as f:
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
        if os.path.exists(SLICER_HISTORY_FILE):
            try:
                with open(SLICER_HISTORY_FILE, 'r', encoding='utf-8') as f:
                    history = [os.path.normpath(p) for p in json.load(f)]
            except Exception:
                pass
        if path in history: history.remove(path)
        history.insert(0, path)
        with open(SLICER_HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(history[:5], f, ensure_ascii=False)

    def on_history_double_clicked(self, item):
        path = item.data(Qt.UserRole)
        if path and os.path.exists(path):
            self.load_project_pipeline(path)

    def on_click_create_project(self):
        target_dir = QFileDialog.getExistingDirectory(self, "选择存放切片工程的文件夹")
        if not target_dir: return
        proj_name, ok = QInputDialog.getText(self, "新建切片工程", "请输入工程名称:")
        if ok and proj_name:
            p = os.path.normpath(os.path.join(target_dir, proj_name))
            os.makedirs(p, exist_ok=True)
            self.load_project_pipeline(p)

    def on_click_open_project(self):
        path = QFileDialog.getExistingDirectory(self, "选择已有的切片工程文件夹")
        if path: self.load_project_pipeline(os.path.normpath(path))
