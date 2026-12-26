import os
import sys
import shutil
import gc
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel,
                               QPushButton, QFrame, QMessageBox, QScrollArea,
                               QFileDialog, QCheckBox, QGridLayout)
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QPixmap, QIcon, QPainter, QPainterPath

from frontend.settings_store import auto_open_export_enabled, set_auto_open_export

# 计算项目绝对根目录
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))  # frontend/plugin_settings
FRONTEND_DIR = os.path.dirname(CURRENT_DIR)  # frontend
PROJECT_ROOT = os.path.dirname(FRONTEND_DIR)  # 真正的项目根目录

GLOBAL_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cyber_vault_cache")


class CyberSettingsUI(QWidget):
    """
    赛博仓 3.0 - 系统设置大厅 (SaaS 扁平化美学版)
    负责检测显卡、清理特征缓存（保全缩略图）、检测离线模型状态、配置全局偏好
    """

    def __init__(self):
        super().__init__()
        self.init_ui()
        self.refresh_all_settings()

    def init_ui(self):
        self.setStyleSheet("""
            QWidget { background-color: #F7F8FA; font-family: "Microsoft YaHei", "Segoe UI"; }
            QLabel { color: #1D2129; }
            QFrame.card_frame { background-color: #FFFFFF; border: 1px solid #E5E6EB; border-radius: 8px; }
            QPushButton.action_btn { background-color: #1677FF; color: white; font-weight: bold; border-radius: 6px; border: none; }
            QPushButton.action_btn:hover { background-color: #0958D9; }
            QPushButton.secondary_btn { background-color: #F2F3F5; color: #4E5969; font-weight: bold; border-radius: 6px; border: 1px solid #E5E6EB; }
            QPushButton.secondary_btn:hover { background-color: #E5E6EB; color: #1D2129; }
            QCheckBox { font-size: 13px; color: #4E5969; }
            QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #E5E6EB; border-radius: 3px; background: #FFFFFF; }
            QCheckBox::indicator:checked { background: #1677FF; border-color: #1677FF; image: url(check.png); }
        """)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(24, 24, 24, 24)
        main_layout.setSpacing(20)

        # 头部标题区
        header_lbl = QLabel("⚙️ 系统基础设置")
        header_lbl.setStyleSheet("font-size: 22px; font-weight: bold; color: #1D2129;")
        main_layout.addWidget(header_lbl)

        # 开启区域滑动，防止小分辨率显示器撑爆
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.NoFrame)
        scroll_area.setStyleSheet("background-color: transparent;")

        scroll_content = QWidget()
        scroll_content.setStyleSheet("background-color: transparent;")
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(0, 0, 0, 0)
        scroll_layout.setSpacing(16)

        # =====================================================================
        # 🛸 1. 算力硬件加速调度 (CUDA/CPU)
        # =====================================================================
        gpu_card = QFrame()
        gpu_card.setObjectName("gpu_card")
        gpu_card.setProperty("class", "card_frame")
        gpu_layout = QVBoxLayout(gpu_card)
        gpu_layout.setContentsMargins(20, 15, 20, 15)
        gpu_layout.setSpacing(10)

        gpu_title_layout = QHBoxLayout()
        gpu_title = QLabel("🛸 算力硬件加速调度")
        gpu_title.setStyleSheet("font-size: 15px; font-weight: bold; color: #1D2129;")
        gpu_title_layout.addWidget(gpu_title)
        gpu_title_layout.addStretch()

        self.gpu_status_lbl = QLabel("正在扫描显卡设备...")
        self.gpu_status_lbl.setStyleSheet("font-size: 12px; font-weight: bold; color: #1677FF;")
        gpu_title_layout.addWidget(self.gpu_status_lbl)
        gpu_layout.addLayout(gpu_title_layout)

        gpu_desc = QLabel(
            "检测当前系统环境是否配备可用于深度学习加速的 NVIDIA CUDA 显卡算力。模型服务会自动优先使用 CUDA，无可用显卡时回退 CPU；支持对显卡显存垃圾进行热清理。")
        gpu_desc.setWordWrap(True)
        gpu_desc.setStyleSheet("font-size: 12px; color: #86909C; line-height: 18px;")
        gpu_layout.addWidget(gpu_desc)

        gpu_btn_layout = QHBoxLayout()
        gpu_btn_layout.addStretch()
        self.btn_flush_gpu = QPushButton("🔥 显存深度自愈 (GPU Flush)")
        self.btn_flush_gpu.setFixedSize(200, 32)
        self.btn_flush_gpu.setProperty("class", "secondary_btn")
        self.btn_flush_gpu.clicked.connect(self.flush_gpu_memory)
        gpu_btn_layout.addWidget(self.btn_flush_gpu)
        gpu_layout.addLayout(gpu_btn_layout)

        scroll_layout.addWidget(gpu_card)

        # =====================================================================
        # 🧹 2. 硬盘缓存深度熔毁 (只清理 AI 特征向量缓存，完美保全画廊缩略图)
        # =====================================================================
        cache_card = QFrame()
        cache_card.setProperty("class", "card_frame")
        cache_layout = QVBoxLayout(cache_card)
        cache_layout.setContentsMargins(20, 15, 20, 15)
        cache_layout.setSpacing(10)

        cache_title_layout = QHBoxLayout()
        cache_title = QLabel("🧹 AI 神经元特征缓存占用")
        cache_title.setStyleSheet("font-size: 15px; font-weight: bold; color: #1D2129;")
        cache_title_layout.addWidget(cache_title)
        cache_title_layout.addStretch()

        self.cache_size_lbl = QLabel("正在统计特征体积...")
        self.cache_size_lbl.setStyleSheet("font-size: 12px; font-weight: bold; color: #FF7D00;")
        cache_title_layout.addWidget(self.cache_size_lbl)
        cache_layout.addLayout(cache_title_layout)

        cache_desc = QLabel(
            "系统在运行分类与提纯时生成的特征 NPY 缓存。清理能释放 C 盘空间；系统会自动保护工程内的缩略图，防止界面发生卡顿。")
        cache_desc.setWordWrap(True)
        cache_desc.setStyleSheet("font-size: 12px; color: #86909C; line-height: 18px;")
        cache_layout.addWidget(cache_desc)

        cache_btn_layout = QHBoxLayout()
        cache_btn_layout.addStretch()
        btn_clean_cache = QPushButton("🗑️ 释放特征缓存 (保留缩略图)")
        btn_clean_cache.setFixedSize(210, 32)
        btn_clean_cache.setProperty("class", "secondary_btn")
        btn_clean_cache.clicked.connect(self.clear_cache_folders)
        cache_btn_layout.addWidget(btn_clean_cache)
        cache_layout.addLayout(cache_btn_layout)

        scroll_layout.addWidget(cache_card)

        # =====================================================================
        # 🧠 3. 视觉大脑状态检测 (Model Integrity Checker)
        # =====================================================================
        model_card = QFrame()
        model_card.setProperty("class", "card_frame")
        model_layout = QVBoxLayout(model_card)
        model_layout.setContentsMargins(20, 15, 20, 15)
        model_layout.setSpacing(12)

        model_title = QLabel("🧠 视觉大模型物理指纹自检 (离线保障)")
        model_title.setStyleSheet("font-size: 15px; font-weight: bold; color: #1D2129;")
        model_layout.addWidget(model_title)

        grid_frame = QFrame()
        grid_frame.setStyleSheet("border: none; background: transparent;")
        grid_layout = QGridLayout(grid_frame)
        grid_layout.setContentsMargins(0, 0, 0, 0)
        grid_layout.setSpacing(10)

        # 模型 A：CLIP 快速版
        grid_layout.addWidget(QLabel("1. 通用视觉大模型 - 快速版 (CLIP Base)"), 0, 0)
        self.lbl_status_base = QLabel("未检测")
        self.lbl_status_base.setStyleSheet("font-weight: bold;")
        grid_layout.addWidget(self.lbl_status_base, 0, 1, Qt.AlignRight)

        # 模型 B：CLIP 满血版
        grid_layout.addWidget(QLabel("2. 通用视觉大模型 - 增强版 (CLIP Large)"), 1, 0)
        self.lbl_status_large = QLabel("未检测")
        self.lbl_status_large.setStyleSheet("font-weight: bold;")
        grid_layout.addWidget(self.lbl_status_large, 1, 1, Qt.AlignRight)

        # 模型 C：WD14
        grid_layout.addWidget(QLabel("3. 二次元角色特征细分模型 (WD14 Tagger)"), 2, 0)
        self.lbl_status_wd14 = QLabel("未检测")
        self.lbl_status_wd14.setStyleSheet("font-weight: bold;")
        grid_layout.addWidget(self.lbl_status_wd14, 2, 1, Qt.AlignRight)

        model_layout.addWidget(grid_frame)
        scroll_layout.addWidget(model_card)

        # =====================================================================
        # 📂 4. 全局输出与自动化偏好 (Global Preferences)
        # =====================================================================
        pref_card = QFrame()
        pref_card.setProperty("class", "card_frame")
        pref_layout = QVBoxLayout(pref_card)
        pref_layout.setContentsMargins(20, 15, 20, 15)
        pref_layout.setSpacing(10)

        pref_title = QLabel("📂 全局输出与自动化偏好")
        pref_title.setStyleSheet("font-size: 15px; font-weight: bold; color: #1D2129;")
        pref_layout.addWidget(pref_title)

        self.chk_auto_open = QCheckBox("🚀 成果剪切/导出完毕后，自动弹出 Windows 目标文件夹")
        self.chk_auto_open.setChecked(auto_open_export_enabled())
        self.chk_auto_open.toggled.connect(self.on_auto_open_toggled)
        pref_layout.addWidget(self.chk_auto_open)

        scroll_layout.addWidget(pref_card)

        scroll_area.setWidget(scroll_content)
        main_layout.addWidget(scroll_area, 1)

    def on_auto_open_toggled(self, checked):
        if set_auto_open_export(checked):
            return
        self.chk_auto_open.blockSignals(True)
        self.chk_auto_open.setChecked(not checked)
        self.chk_auto_open.blockSignals(False)
        QMessageBox.warning(self, "设置保存失败", "无法写入用户设置文件，自动打开文件夹选项已恢复原值。")

    def refresh_all_settings(self):
        """每次切换到系统设置面板时，自动无延迟自检所有硬件和离线脑区状态"""
        # 1. 自检 PyTorch / CUDA 加速情况
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                self.gpu_status_lbl.setText(f"🟢 GPU 加速就绪: {gpu_name}")
                self.gpu_status_lbl.setStyleSheet("font-size: 12px; font-weight: bold; color: #00B42A;")
                self.btn_flush_gpu.setEnabled(True)
            else:
                self.gpu_status_lbl.setText("⚠️ 未发现可用 CUDA 显卡 (当前工作在 CPU 降级态)")
                self.gpu_status_lbl.setStyleSheet("font-size: 12px; font-weight: bold; color: #F53F3F;")
                self.btn_flush_gpu.setEnabled(False)
        except ImportError:
            self.gpu_status_lbl.setText("❌ 缺失 PyTorch 算力底座，请检查运行环境")
            self.gpu_status_lbl.setStyleSheet("font-size: 12px; font-weight: bold; color: #F53F3F;")
            self.btn_flush_gpu.setEnabled(False)

        # 2. 统计特征缓存文件夹的大小
        self.cache_size_lbl.setText(f"💽 占用空间: {self.get_dir_size_desc(GLOBAL_CACHE_DIR)}")

        # 3. 自检三个离线大模型的状态
        self.check_offline_model_integrity()

    def get_dir_size_desc(self, path):
        """精准统计特向量缓存体积，排除缩略图防止误导用户"""
        if not os.path.exists(path):
            return "0.00 B"
        total_size = 0

        # 🟢 亮点：只计算 AI 的特征矩阵，不计算也不去清理用户的缩略图，保护排版界面不卡顿
        feat_dir = os.path.join(path, "feature_vectors")
        vid_feat_dir = os.path.join(path, "video_feature_vectors")
        slicer_feat_dir = os.path.join(path, "video_slicer_features")

        for p in [feat_dir, vid_feat_dir, slicer_feat_dir]:
            if os.path.exists(p):
                for root, dirs, files in os.walk(p):
                    for f in files:
                        fp = os.path.join(root, f)
                        if os.path.exists(fp):
                            total_size += os.path.getsize(fp)

        size_float = float(total_size)
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if size_float < 1024.0:
                return f"{size_float:.2f} {unit}"
            size_float /= 1024.0
        return f"{size_float:.2f} PB"

    def clear_cache_folders(self):
        """一键安全熔毁特征缓存，豁免并完好保留全局缩略图缓存"""
        if not os.path.exists(GLOBAL_CACHE_DIR):
            QMessageBox.information(self, "缓存清理", "您的硬盘极其干净，没有检测到任何临时特征垃圾。")
            return

        reply = QMessageBox.question(
            self, "确认熔毁",
            "确定要清空所有的 AI 智能特征缓存吗？\n\n(提示：此操作仅释放特征空间，画廊缩略图将会被100%安全保留，以防止界面在切换载入时产生卡顿！)",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            try:
                # 🟢 精准打击：只清除特征向量缓存目录，绝不动 thumbnails，实现 0 卡顿自愈
                feat_dir = os.path.join(GLOBAL_CACHE_DIR, "feature_vectors")
                vid_feat_dir = os.path.join(GLOBAL_CACHE_DIR, "video_feature_vectors")
                slicer_feat_dir = os.path.join(GLOBAL_CACHE_DIR, "video_slicer_features")

                cleaned = False
                for path in [feat_dir, vid_feat_dir, slicer_feat_dir]:
                    if os.path.exists(path):
                        shutil.rmtree(path)
                        cleaned = True

                self.refresh_all_settings()
                QMessageBox.information(self, "熔毁成功",
                                        "AI 特征缓存已安全释放！已豁免并保全缩略图，排版界面将依然保持极致流畅！")
            except Exception as e:
                QMessageBox.warning(self, "清理失败", f"部分文件可能正被其他 AI 进程占用: {e}")

    def flush_gpu_memory(self):
        """一键显存深度热熔回收"""
        try:
            import torch
            if torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()
                QMessageBox.information(self, "自愈成功", "显卡显存自愈清理完毕！闲置 CUDA 缓存已向驱动完全交还。")
            else:
                QMessageBox.information(self, "提示", "当前运行于 CPU 状态，无需清理显存。")
        except:
            pass

    def check_offline_model_integrity(self):
        """脑区离线完整性检测：校验指定存放路径是否存在核心配置文件与核心权重"""
        path_base = os.path.join(PROJECT_ROOT, "models", "clip_cache")
        has_base = os.path.exists(os.path.join(path_base, "config.json")) and (
                os.path.exists(os.path.join(path_base, "pytorch_model.bin")) or
                os.path.exists(os.path.join(path_base, "model.safetensors"))
        )
        if has_base:
            self.lbl_status_base.setText("🟢 离线可用")
            self.lbl_status_base.setStyleSheet("color: #00B42A; font-weight: bold; border: none;")
        else:
            self.lbl_status_base.setText("⚠️ 未部署")
            self.lbl_status_base.setStyleSheet("color: #FF7D00; font-weight: bold; border: none;")

        path_large = os.path.join(PROJECT_ROOT, "models", "clip_large_cache")
        has_large = os.path.exists(os.path.join(path_large, "config.json")) and (
                os.path.exists(os.path.join(path_large, "pytorch_model.bin")) or
                os.path.exists(os.path.join(path_large, "model.safetensors"))
        )
        if has_large:
            self.lbl_status_large.setText("🟢 离线可用")
            self.lbl_status_large.setStyleSheet("color: #00B42A; font-weight: bold; border: none;")
        else:
            self.lbl_status_large.setText("⚠️ 未部署")
            self.lbl_status_large.setStyleSheet("color: #FF7D00; font-weight: bold; border: none;")

        path_wd14 = os.path.join(PROJECT_ROOT, "models", "wd14_tagger_cache")
        has_wd14 = os.path.exists(os.path.join(path_wd14, "model.onnx"))
        if has_wd14:
            self.lbl_status_wd14.setText("🟢 离线可用")
            self.lbl_status_wd14.setStyleSheet("color: #00B42A; font-weight: bold; border: none;")
        else:
            self.lbl_status_wd14.setText("⚠️ 未部署")
            self.lbl_status_wd14.setStyleSheet("color: #FF7D00; font-weight: bold; border: none;")
