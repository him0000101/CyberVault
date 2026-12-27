import os
import urllib.request
from PySide6.QtCore import Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QDialog, QFrame, QHBoxLayout, QLabel,
                               QMessageBox, QProgressBar, QPushButton, QVBoxLayout)

from app_paths import model_dir, models_root
from frontend.settings_store import model_notice_dismissed, set_model_notice_dismissed


MODEL_ORDER = ("clip_base", "clip_large", "wd14")

MODEL_COMBO_LABELS = {
    "clip_base": "CLIP 基础版",
    "clip_large": "CLIP 增强版",
    "wd14": "WD14 标签版",
}

MODEL_SPECS = {
    "clip_base": {
        "name": "CLIP 基础版（ViT-B/32）",
        "size": "约 605 MB",
        "repo": "openai/clip-vit-base-patch32",
        "page": "https://huggingface.co/openai/clip-vit-base-patch32",
        "required_files": ["config.json", "preprocessor_config.json", "vocab.json", "merges.txt"],
        "weight_files": ["model.safetensors", "pytorch_model.bin"],
        "download_files": ["config.json", "preprocessor_config.json", "vocab.json", "merges.txt", "pytorch_model.bin"],
    },
    "clip_large": {
        "name": "CLIP 增强版（ViT-L/14）",
        "size": "约 1.71 GB",
        "repo": "openai/clip-vit-large-patch14",
        "page": "https://huggingface.co/openai/clip-vit-large-patch14",
        "required_files": ["config.json", "preprocessor_config.json", "vocab.json", "merges.txt"],
        "weight_files": ["model.safetensors", "pytorch_model.bin"],
        "download_files": ["config.json", "preprocessor_config.json", "vocab.json", "merges.txt", "model.safetensors"],
    },
    "wd14": {
        "name": "WD14 标签模型（SwinV2）",
        "size": "约 455 MB",
        "repo": "SmilingWolf/wd-v1-4-swinv2-tagger-v2",
        "page": "https://huggingface.co/SmilingWolf/wd-v1-4-swinv2-tagger-v2",
        "required_files": ["selected_tags.csv"],
        "weight_files": ["model.onnx"],
        "download_files": ["selected_tags.csv", "model.onnx"],
    },
}


class DownloadCancelled(Exception):
    pass


def _is_nonempty_file(path):
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def is_model_installed(model_id):
    spec = MODEL_SPECS.get(model_id)
    if not spec:
        return False
    folder = model_dir(model_id)
    if not all(_is_nonempty_file(folder / name) for name in spec["required_files"]):
        return False
    return any(_is_nonempty_file(folder / name) for name in spec["weight_files"])


def installed_model_ids():
    return [model_id for model_id in MODEL_ORDER if is_model_installed(model_id)]


def model_combo_label(model_id):
    base = MODEL_COMBO_LABELS.get(model_id, model_id)
    return base if is_model_installed(model_id) else f"{base}（未安装）"


def refresh_model_combo(combo):
    for index in range(combo.count()):
        model_id = combo.itemData(index)
        if model_id in MODEL_SPECS:
            combo.setItemText(index, model_combo_label(model_id))
            combo.setItemData(index, "已安装" if is_model_installed(model_id) else "未安装，点击下载", Qt.ItemDataRole.ToolTipRole)


def open_model_page(model_id):
    QDesktopServices.openUrl(QUrl(MODEL_SPECS[model_id]["page"]))


def open_model_directory(model_id=None):
    folder = model_dir(model_id) if model_id else models_root()
    folder.mkdir(parents=True, exist_ok=True)
    os.startfile(str(folder))


def prompt_missing_model(parent, model_id):
    spec = MODEL_SPECS[model_id]
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Information)
    box.setWindowTitle("模型未安装")
    box.setText(f"{spec['name']} 尚未安装")
    box.setInformativeText(
        f"需要下载{spec['size']}的模型文件。\n\n"
        f"可以立即在应用内下载，也可以手动从 Hugging Face 下载后放入：\n{model_dir(model_id)}\n\n"
        "下载来源：\n" + spec["page"]
    )
    box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    download_btn = box.addButton("立即下载", QMessageBox.ButtonRole.AcceptRole)
    manual_btn = box.addButton("手动下载", QMessageBox.ButtonRole.ActionRole)
    box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
    box.exec()
    clicked = box.clickedButton()
    if clicked is download_btn:
        return "download"
    if clicked is manual_btn:
        open_model_page(model_id)
        return "manual"
    return "cancel"


def show_startup_model_notice(parent):
    if model_notice_dismissed():
        return
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Information)
    box.setWindowTitle("模型下载提示")
    box.setText("本版本不附带模型文件")
    box.setInformativeText(
        "首次使用前，请先在“系统设置 → 模型管理”中下载至少一个模型：\n\n"
        "CLIP 基础版：约 605 MB\n"
        "CLIP 增强版：约 1.71 GB\n"
        "WD14 标签模型：约 455 MB\n\n"
        "需要联网下载；也可以手动从 Hugging Face 下载后放入模型的对应目录。"
    )
    chk = QCheckBox("不再提示")
    box.setCheckBox(chk)
    manage_btn = box.addButton("打开模型管理", QMessageBox.ButtonRole.AcceptRole)
    box.addButton("关闭", QMessageBox.ButtonRole.RejectRole)
    box.exec()
    if chk.isChecked():
        set_model_notice_dismissed(True)
    if box.clickedButton() is manage_btn:
        dialog = ModelManagerDialog(parent)
        dialog.exec()
    refresh = getattr(parent, "refresh_model_availability", None)
    if callable(refresh):
        refresh()


class ModelDownloadWorker(QThread):
    file_started = Signal(str, int, int)
    progress = Signal(int, int)
    finished_ok = Signal(str)
    error_signal = Signal(str)
    cancelled = Signal(str)

    def __init__(self, model_id, parent=None):
        super().__init__(parent)
        self.model_id = model_id
        self._cancel_requested = False

    def cancel(self):
        self._cancel_requested = True

    def run(self):
        spec = MODEL_SPECS[self.model_id]
        folder = model_dir(self.model_id)
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.error_signal.emit(f"无法创建模型目录：{exc}")
            return
        try:
            files = spec["download_files"]
            for index, name in enumerate(files, 1):
                if self._cancel_requested:
                    raise DownloadCancelled()
                self.file_started.emit(name, index, len(files))
                url = f"https://huggingface.co/{spec['repo']}/resolve/main/{name}"
                request = urllib.request.Request(url, headers={"User-Agent": "CyberVault/3.1"})
                part_path = folder / (name + ".part")
                target_path = folder / name
                with urllib.request.urlopen(request, timeout=60) as response, open(part_path, "wb") as handle:
                    total = int(response.headers.get("Content-Length") or 0)
                    done = 0
                    while True:
                        if self._cancel_requested:
                            raise DownloadCancelled()
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
                        done += len(chunk)
                        self.progress.emit(done, total)
                os.replace(part_path, target_path)
            if not is_model_installed(self.model_id):
                raise RuntimeError("下载结束但模型文件校验未通过")
            self.finished_ok.emit(self.model_id)
        except DownloadCancelled:
            self._cleanup_parts(spec)
            self.cancelled.emit(self.model_id)
        except Exception as exc:
            self._cleanup_parts(spec)
            self.error_signal.emit(f"{type(exc).__name__}: {exc}")

    def _cleanup_parts(self, spec):
        folder = model_dir(self.model_id)
        for name in spec["download_files"]:
            try:
                (folder / (name + ".part")).unlink(missing_ok=True)
            except OSError:
                pass


class ModelManagerDialog(QDialog):
    def __init__(self, parent=None, focus_model=None):
        super().__init__(parent)
        self.setWindowTitle("模型管理")
        self.setMinimumWidth(680)
        self.worker = None
        self._running_model = None
        self.rows = {}
        self._build_ui()
        self._refresh_status()
        if focus_model in MODEL_SPECS and not is_model_installed(focus_model):
            QTimer.singleShot(0, lambda: self.start_download(focus_model))

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(14)

        title = QLabel("模型管理")
        title.setStyleSheet("font-size: 20px; font-weight: bold; color: #1D2129;")
        layout.addWidget(title)

        intro = QLabel("本版本不附带模型文件。请按需下载到解压目录的 models 文件夹；下载需要联网。")
        intro.setWordWrap(True)
        intro.setStyleSheet("font-size: 12px; color: #4E5969;")
        layout.addWidget(intro)

        for model_id in MODEL_ORDER:
            spec = MODEL_SPECS[model_id]
            card = QFrame()
            card.setStyleSheet("QFrame { background-color: #FFFFFF; border: 1px solid #E5E6EB; border-radius: 8px; }")
            row = QHBoxLayout(card)
            row.setContentsMargins(16, 12, 16, 12)
            row.setSpacing(12)
            info = QVBoxLayout()
            info.setSpacing(3)
            name = QLabel(spec["name"])
            name.setStyleSheet("font-size: 14px; font-weight: bold; color: #1D2129; border: none;")
            meta = QLabel(f"{spec['size']}  ·  {spec['repo']}")
            meta.setStyleSheet("font-size: 11px; color: #86909C; border: none;")
            info.addWidget(name)
            info.addWidget(meta)
            row.addLayout(info, 1)

            status = QLabel("检测中")
            status.setStyleSheet("font-size: 12px; font-weight: bold; border: none;")
            row.addWidget(status)
            manual_btn = QPushButton("手动下载")
            manual_btn.setAutoDefault(False)
            manual_btn.clicked.connect(lambda _=False, m=model_id: open_model_page(m))
            row.addWidget(manual_btn)
            download_btn = QPushButton("下载")
            download_btn.setAutoDefault(False)
            download_btn.clicked.connect(lambda _=False, m=model_id: self.start_download(m))
            row.addWidget(download_btn)
            layout.addWidget(card)
            self.rows[model_id] = {"status": status, "button": download_btn, "manual": manual_btn}

        self.progress_label = QLabel("")
        self.progress_label.setStyleSheet("font-size: 12px; color: #4E5969;")
        self.progress_label.setWordWrap(True)
        layout.addWidget(self.progress_label)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)

        actions = QHBoxLayout()
        open_dir_btn = QPushButton("打开模型目录")
        open_dir_btn.clicked.connect(lambda: open_model_directory())
        actions.addWidget(open_dir_btn)
        actions.addStretch(1)
        self.cancel_btn = QPushButton("取消下载")
        self.cancel_btn.clicked.connect(self.cancel_download)
        self.cancel_btn.hide()
        actions.addWidget(self.cancel_btn)
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.reject)
        actions.addWidget(close_btn)
        layout.addLayout(actions)

        hint = QLabel(f"模型目录：{models_root()}")
        hint.setStyleSheet("font-size: 11px; color: #86909C;")
        hint.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(hint)

    def _refresh_status(self):
        busy = self.worker is not None and self.worker.isRunning()
        for model_id in MODEL_ORDER:
            spec = MODEL_SPECS[model_id]
            installed = is_model_installed(model_id)
            status = self.rows[model_id]["status"]
            button = self.rows[model_id]["button"]
            manual = self.rows[model_id]["manual"]
            if installed:
                status.setText("🟢 已安装")
                status.setStyleSheet("color: #00B42A; font-size: 12px; font-weight: bold; border: none;")
                button.setText("已安装")
                button.setEnabled(False)
            else:
                status.setText("⚠️ 未安装")
                status.setStyleSheet("color: #FF7D00; font-size: 12px; font-weight: bold; border: none;")
                button.setText("下载")
                button.setEnabled(not busy)
            manual.setEnabled(not busy)
            if not busy:
                button.setEnabled(not installed)

    def start_download(self, model_id):
        if self.worker is not None and self.worker.isRunning():
            return
        if is_model_installed(model_id):
            self._refresh_status()
            return
        self._running_model = model_id
        self.worker = ModelDownloadWorker(model_id, self)
        self.worker.file_started.connect(self._on_file_started)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_ok.connect(self._on_finished_ok)
        self.worker.error_signal.connect(self._on_error)
        self.worker.cancelled.connect(self._on_cancelled)
        self.worker.finished.connect(self._on_worker_finished)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.show()
        self.cancel_btn.setEnabled(True)
        self.cancel_btn.show()
        self._refresh_status()
        self.cancel_btn.setEnabled(True)
        self.worker.start()

    def _on_file_started(self, name, index, total):
        self.progress_label.setText(f"正在下载：{name}（{index}/{total}）")
        self.progress_bar.setValue(0)

    def _on_progress(self, done, total):
        if total > 0:
            self.progress_bar.setValue(min(100, int(done * 100 / total)))

    def _on_finished_ok(self, model_id):
        self._refresh_status()
        self.progress_label.setText(f"{MODEL_SPECS[model_id]['name']} 下载完成。")
        QMessageBox.information(self, "下载完成", f"{MODEL_SPECS[model_id]['name']} 已下载完成，现在可以在模型下拉框中使用。")

    def _on_error(self, message):
        self.progress_label.setText(f"下载失败：{message}")
        QMessageBox.warning(self, "下载失败", f"{message}\n\n可以点击“手动下载”从 Hugging Face 获取模型，或稍后重试。")

    def _on_cancelled(self, model_id):
        self.progress_label.setText("下载已取消。")

    def cancel_download(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.cancel_btn.setEnabled(False)
            self.progress_label.setText("正在取消下载……")

    def _on_worker_finished(self):
        self.worker = None
        self._running_model = None
        self.progress_bar.hide()
        self.cancel_btn.hide()
        self._refresh_status()

    def reject(self):
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(self, "正在下载", "模型正在下载，请等待完成或点击“取消下载”。")
            return
        super().reject()
