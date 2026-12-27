# CyberVault · 赛博仓 3.1

本地运行的视觉素材整理桌面工具：用 CLIP / WD14 给图片和视频自动分组，用场景检测 + 视觉特征从长视频里切出镜头并提纯出可用的素材片段。Windows 桌面应用，基于 Python + PySide6，所有推理都在本机完成，不上传素材。

> 本项目代码以 MIT 许可开源；仓库不包含模型权重。免安装 Release 包内置 FFmpeg，但不含任何模型。

## 界面预览

| 图片分类首页 | 视频切片首页 |
|---|---|
| ![图片分类首页](docs/screenshots/home-image.png) | ![视频切片首页](docs/screenshots/home-slicer.png) |

截图使用空的临时用户配置生成，只展示首页入口。

## 下载免安装版

不需要安装 Python，也不需要自己配置 FFmpeg：

1. 前往 [Releases](https://github.com/him0000101/CyberVault/releases/latest) 下载 `CyberVault-v3.1.0-windows-x64.zip`；
2. 解压到任意目录，双击 `CyberVault.exe` 启动；
3. 压缩包不包含模型。按首次启动提示打开“系统设置 → 模型管理”，根据需要在线下载或手动放置模型。

Release 包是 Windows x64 的 CPU 构建，内置 FFmpeg 9.1 essentials。双击启动（无控制台）时，运行日志写入 `%LOCALAPPDATA%\CyberVault\logs\app.log`。

## 从源码运行

如需使用 NVIDIA GPU 或自行修改代码，按下面的“环境要求”和“快速开始”从源码运行。源码方式可以选择 CPU 或 CUDA 依赖。

## 功能

| 页面 | 能做什么 | 产物 |
|---|---|---|
| **图片分类** | 导入图片，按视觉相似度自动分组；支持 CLIP 基础版（ViT-B/32）、CLIP 增强版（ViT-L/14）、WD14 标签版 | 分组后在项目目录下导出原始图片的副本 |
| **视频分类** | 导入视频，取每个视频的 3 帧融合成特征后分组 | 分组后在项目目录下导出原始视频的副本 |
| **视频切片** | 场景检测切成镜头 → 提纯聚类成“主力核心”和“废件回收站” → 选择核心分组重新编码导出 MP4 | 镜头关键帧、分组结果、截取的 MP4 片段 |
| **系统设置** | 查看 GPU / 模型安装状态、下载模型、查看并清空缓存，设置导出后是否自动打开文件夹 | `~/.cyber_vault_settings.json` |

三条工作流共用同一套原则：模型只在本机加载，素材不会离开你的电脑；每个工程用一个 JSON 清单记录进度，重新打开即可恢复。

## 环境要求（从源码运行）

- **操作系统**：Windows 10 / 11 x64（本项目只在 Windows 上开发与验证；代码里使用了 Windows 的路径和处理方式，macOS / Linux 未验证）
- **Python**：3.12.10（3.12 系列）；只使用免安装 Release 时不需要安装 Python
- **显卡**：非必需。Release 是 CPU 构建；从源码安装 CUDA 依赖时，PyTorch 会使用 CUDA；WD14 的 ONNX Runtime 会先尝试 CUDA provider，初始化失败时自动回落到 CPU
- **磁盘**：三个模型合计约 2.8 GB，另需约 2–3 GB 给 Python 虚拟环境；处理视频时还会临时保存关键帧和缓存
- **FFmpeg**：仅“切片”页的最终导出需要，配置方法见下文

Release 使用 `requirements.txt` 的 CPU 依赖构建。`requirements-cuda.txt` 是可选的 NVIDIA GPU 源码安装方案；下面的依赖表是本次源码验收所用环境（Windows + Python 3.12.10 + NVIDIA GPU）：

| 包 | 版本 |
|---|---|
| Python | 3.12.10 |
| PySide6 | 6.11.1 |
| torch / torchvision | 2.5.1+cu121 / 0.20.1+cu121 |
| transformers | 5.12.1 |
| onnxruntime-gpu | 1.27.0（本机 CUDA provider 初始化失败，回退 CPU，见下） |
| opencv-python | 4.13.0.92 |
| numpy | 2.4.6 |
| scikit-learn | 1.9.0 |
| Pillow | 12.2.0 |

> **本次实机验证说明：** PyTorch 的 CUDA 可用（本次机器为 NVIDIA GeForce RTX 4060 Laptop，PyTorch 自带 CUDA 12.1 运行时），CLIP 特征提取走 GPU。`onnxruntime-gpu==1.27.0` 的 `CUDAExecutionProvider` 因本机缺少它要求的 CUDA 13 / cuDNN 9 运行库（告警提示找不到 `cublasLt64_13.dll`）初始化失败，WD14 **自动回退到 CPU** 后正常完成推理；因此 WD14 的图片、视频、切片特征在本次验收中是 CPU 结果，不影响功能。免安装 Release 则是完整的 CPU-only 环境。

## 快速开始

### 1. 获取代码并创建虚拟环境

在 PowerShell 中进入仓库根目录后执行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

如果 PowerShell 提示不允许运行脚本，可以改用：

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. 安装依赖

**没有 NVIDIA GPU（CPU 运行）：**

```powershell
python -m pip install -r requirements.txt
```

**有 NVIDIA GPU（本次验证环境，CUDA 12.1）：**

```powershell
python -m pip install -r requirements-cuda.txt
```

`requirements-cuda.txt` 使用 PyTorch 的 cu121 轮子源，安装的是 `torch==2.5.1+cu121`、`torchvision==0.20.1+cu121` 和 `onnxruntime-gpu==1.27.0`。注意 **ONNX Runtime 的 GPU 支持有自己独立的 CUDA/cuDNN 版本要求**：`onnxruntime-gpu==1.27.0` 需要 CUDA 13 / cuDNN 9，本机没有这两套库，所以 WD14 的 CUDA provider 初始化失败后自动回退 CPU（控制台会打印 provider 告警，属预期）。如果希望 WD14 也使用 GPU，请按 [ONNX Runtime CUDA Execution Provider 文档](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)安装匹配的 CUDA/cuDNN，或改用与本机 CUDA 版本兼容的 `onnxruntime-gpu`；不追求 GPU 时直接使用 `requirements.txt` 即可。两条安装命令只能二选一，不要把 `onnxruntime` 和 `onnxruntime-gpu` 同时装进同一个环境。

### 3. 准备模型

仓库和 Release 包都**不包含**模型权重。启动应用后，在“系统设置 → 模型管理”中点击“下载”，或在模型下拉框中选中带“（未安装）”标记的模型并选择“立即下载”，即可直接从 Hugging Face 下载所需文件。应用会创建如下目录结构（未列出的文件不需要）：

```text
models/
├─ clip_cache/                  # CLIP ViT-B/32 —— 图片 / 视频“快速版”
│  ├─ config.json
│  ├─ preprocessor_config.json
│  ├─ vocab.json
│  ├─ merges.txt
│  └─ model.safetensors         # 也可以用 pytorch_model.bin
├─ clip_large_cache/            # CLIP ViT-L/14 —— 图片 / 视频“增强版”
│  ├─ config.json
│  ├─ preprocessor_config.json
│  ├─ vocab.json
│  ├─ merges.txt
│  └─ model.safetensors         # 也可以用 pytorch_model.bin
└─ wd14_tagger_cache/           # WD14 Tagger v2（SwinV2）—— “二次元角色细分”
   ├─ model.onnx
   └─ selected_tags.csv
```

| 目录 | 上游模型 | 页面 |
|---|---|---|
| `models/clip_cache` | openai/clip-vit-base-patch32 | <https://huggingface.co/openai/clip-vit-base-patch32> |
| `models/clip_large_cache` | openai/clip-vit-large-patch14 | <https://huggingface.co/openai/clip-vit-large-patch14> |
| `models/wd14_tagger_cache` | SmilingWolf/wd-v1-4-swinv2-tagger-v2 | <https://huggingface.co/SmilingWolf/wd-v1-4-swinv2-tagger-v2> |

注意：本工程缓存的“增强版”是 **CLIP ViT-L/14 @ 224**，不是 `clip-vit-large-patch14-336`；请按上表下载 `openai/clip-vit-large-patch14`。

默认模型目录是程序根目录（源码运行时是仓库根目录）下的 `models`。如果想把模型放在别处，请在启动前把环境变量 `CYBERVAULT_MODELS_DIR` 设置为模型根目录；其下仍需有 `clip_cache`、`clip_large_cache`、`wd14_tagger_cache` 三个子目录。

**方式一：在应用内下载。** “系统设置 → 模型管理”和选到未安装模型时的弹窗都提供“立即下载”。下载逐个文件进行并显示进度；取消或失败时会清理未完成的 `.part` 文件。当前不支持断点续传；需要能访问 `huggingface.co`。下载完成后，模型下拉框和设置页的状态会自动刷新。

**方式二：浏览器手动下载。** 打开上面的模型页面，进入 “Files and versions”，把表格中对应的文件下载到对应目录。放好后重新打开“模型管理”即可刷新状态。

**方式三：使用 `huggingface_hub` 的 Python API。** 这个库已随 `transformers` 安装，联网条件允许时可在仓库根目录运行（Release 用户把 `models/...` 换成解压目录下的路径）：

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="openai/clip-vit-base-patch32",
    local_dir="models/clip_cache",
    allow_patterns=["config.json", "preprocessor_config.json", "vocab.json", "merges.txt", "pytorch_model.bin"],
)
snapshot_download(
    repo_id="openai/clip-vit-large-patch14",
    local_dir="models/clip_large_cache",
    allow_patterns=["config.json", "preprocessor_config.json", "vocab.json", "merges.txt", "model.safetensors"],
)
snapshot_download(
    repo_id="SmilingWolf/wd-v1-4-swinv2-tagger-v2",
    local_dir="models/wd14_tagger_cache",
    allow_patterns=["model.onnx", "selected_tags.csv"],
)
```

如果访问 Hugging Face 有困难，可以用浏览器手动下载或使用你信任的镜像（例如设置 `HF_ENDPOINT` 环境变量），并务必核对下面的文件校验值。

**本次验证所用权重的 SHA-256：**

```text
de1e7e3f5fa864a03f816d496defd31b96ffe818c890fe71ce9893b6e25430a9  models/clip_cache/model.safetensors
a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb  models/clip_large_cache/model.safetensors
04ec04fdf7db74b4fed7f4b52f52e04dec4dbad9e4d88d2d178f334079a29fde  models/wd14_tagger_cache/model.onnx
8c8750600db36233a1b274ac88bd46289e588b338218c2e4c62bbc9f2b516368  models/wd14_tagger_cache/selected_tags.csv
```

在 PowerShell 中可用 `Get-FileHash -Algorithm SHA256 <文件路径>` 得到同样的值。模型文件合计约 2.8 GB，下载和使用时请不要把 `models/` 提交到 Git（仓库的 `.gitignore` 已忽略）。

**许可提示：**CLIP 原始项目（<https://github.com/openai/CLIP>）代码为 MIT；OpenAI CLIP 与 WD14 模型卡片上的许可/使用条件请以对应 Hugging Face 页面为准（WD14 Tagger v2 模型卡标注为 Apache-2.0）。本仓库只提供下载说明，不转授模型权重。

### 4. 准备 FFmpeg（仅在视频切片导出时需要）

免安装 Release 包已经内置 FFmpeg 9.1 essentials（`tools/ffmpeg/ffmpeg.exe` 与 `tools/ffmpeg/LICENSE`），不需要额外配置，可直接跳过本节。从源码运行时，程序按以下顺序查找 FFmpeg：

1. 程序根目录下 `tools/ffmpeg/ffmpeg.exe`（源码运行时是仓库根目录；`tools` 目录被 `.gitignore` 忽略）；
2. 系统 `PATH` 中的 `ffmpeg`。

任选一种方式即可：

- **推荐：**从 <https://ffmpeg.org/download.html> 下载 Windows 构建（如 gyan.dev / BtbN 的发行包），解压后把 `bin` 目录加入 `PATH`，重新打开终端，用 `ffmpeg -version` 确认；
- 或者把 `ffmpeg.exe` 放到 `<仓库根目录>/tools/ffmpeg/ffmpeg.exe`（`tools`、`ffmpeg` 目录需要自己创建）。

源码验收使用 FFmpeg 8.1.1 essentials build，Release 包内置 FFmpeg 9.1 essentials build，两者都包含 `libx264`。导出 MP4 要求该构建带 `libx264` 编码器；如果下载的 FFmpeg 构建带 GPL 组件（例如 `libx264`），使用/分发时还需遵守其 GPL 条款。FFmpeg 二进制不在 Git 仓库中；只有 Release ZIP 附带其二进制与许可文件。

### 5. 启动

```powershell
python main.py
```

也可以使用 `.\.venv\Scripts\python.exe main.py`。首次加载某个模型时会花一些时间；控制台会输出异常和日志，模型缺失时请按提示到“系统设置 → 模型管理”下载，或放置手动下载的模型文件后重新打开模型管理。

免安装版直接双击解压目录里的 `CyberVault.exe`。首次启动会看到“本版本不附带模型文件”的提示；勾选“不再提示”并关闭后，以后不再显示，未勾选则下次启动继续显示。程序运行日志在 `%LOCALAPPDATA%\CyberVault\logs\app.log`。

## 使用说明

### 图片分类

1. 进入“图片分类”，点击“新建工程”选择项目目录（也可以打开历史工程）。工程目录中会生成 `cyber_vault_manifest.json` 记录导入的图片与上次聚类结果。
2. 点击“导入图片”，支持 `png / jpg / jpeg / webp / bmp`。导入只记录图片路径，不会复制文件。
3. 选择模型：
   - **CLIP 基础版**：CLIP ViT-B/32，约 605 MB；
   - **CLIP 增强版**：CLIP ViT-L/14，约 1.71 GB；
   - **WD14 标签版**：WD14 Tagger v2（SwinV2），约 455 MB。它利用 9083 个标签的概率分布比较图片相似性，适合二次元素材，但不等同于专门的“角色识别模型”。
4. “聚类颗粒度”滑块范围 1–100，默认 35（对应目标余弦相似度约 0.703）。数值越大，判定为同组的标准越严格，分组越细。
5. 点击“开始分组”，完成后按分组标签页查看，可双击缩略图预览；对结果不满意可以调整模型或滑块后重新聚类。
6. 点击输出，原始图片会被复制到：

```text
<工程目录>/导出结果/分类_<时间戳>/分组_1/…
                                            /分组_2/…
```

### 视频分类

1. 进入“视频分类”，新建工程并导入视频，支持 `mp4 / mov / webm / avi`。
2. 每个视频取 **0%、25%、50%** 三个位置各一帧，以 **0.6 / 0.3 / 0.1** 的权重融合为视频特征；特征按视频路径与修改时间缓存。
3. 模型选择、颗粒度滑块与图片分类一致。视频分类看重画面风格和色彩内容，不会理解声音或完整剧情；3 帧采样对快速切换的场景可能不够准确。
4. 输出时把原始视频文件**复制**到：

```text
<工程目录>/导出结果/分类_<时间戳>/分组_N/…
```

### 视频切片与提纯

1. 进入“视频切片”，新建切片工程并导入一个长视频（支持 `mp4 / mov / webm / avi / mkv`）。
2. **切片：**按画面变化检测镜头边界，并在工程内 `.keyframes/` 保存每个镜头的关键帧、在 `.thumbnails/` 保存预览缩略图。默认“敏感度”85%（范围 50–99）、“最小镜头时长”1.0 秒（范围 0.2–3.0 秒）；这两个参数在“高级选项”里调整。纯色等低信息量镜头会被标记成废件。
3. **提纯：**对非废件镜头提取视觉特征，再做两步聚类：先形成核心群，再按“聚类颗粒度”把边缘镜头归入最接近的核心，无法归入的进入“废件回收站”。滑块范围 1–100，默认 65，越大分组越细。
4. 在结果区切换“主力核心 N / 废件回收站”标签查看分组；可以移除不想保留的项（仅影响当前工程，不会删除原始素材）。
5. 点击“一键输出”，在弹窗中勾选要导出的分组并确认。需要 **FFmpeg**；每个镜头用 `libx264`（`-crf 18 -preset ultrafast`）重新编码为 H.264 MP4，音频转成 AAC（若源视频有音轨）。这不是无损封装，会有重新编码损耗；导出期间不提供取消。
6. 导出位置：

```text
<切片工程目录>/切片输出/Final_Clips_<时间戳>/Core_1/clip_0001.mp4
                                                    Core_2/…
                                                    Core_垃圾箱/…
```

如果勾选了“废件回收站”，它的镜头会写到 `Core_垃圾箱/`，方便复查或另用。导出完成后，若设置里“导出后自动打开文件夹”开启，会调用资源管理器打开输出目录。

### 系统设置

- **算力硬件：**显示当前 PyTorch / CUDA 状态，提供释放 PyTorch GPU 缓存的按钮。程序始终自动优先 CUDA，没有“强制 GPU”开关。
- **特征缓存：**显示 `~/.cyber_vault_cache` 中三个特征目录占用的大小；点击清理只删除这些特征向量，不会删除缩略图（缩略图删了会让画廊重新解码变慢）。
- **模型管理：**显示三个模型是否已安装及各自大小；可以点击“下载”让应用从 Hugging Face 下载，“手动下载”打开对应模型页面，“打开模型目录”直接定位到默认模型目录。“模型完整性”一栏也会同步显示每个模型的安装状态。
- **模型缺失时：**启动会显示“本版本不附带模型文件”的提示；勾选“不再提示”并关闭后才会永久关闭，未勾选则下次启动继续出现。在模型下拉框中选择未安装模型时会弹出“立即下载 / 手动下载 / 取消”：取消或关闭弹窗会回到原来的已安装模型；一个已安装模型也没有时停留在当前选项，但点击开始任务仍会再次提醒，不会带着缺失模型开始。
- **导出后自动打开文件夹：**设置保存在 `~/.cyber_vault_settings.json`，默认开启；对图片分类、视频分类、切片三处导出都生效。

## 数据与缓存位置

| 位置 | 内容 |
|---|---|
| `<工程目录>/cyber_vault_manifest.json` | 图片分类工程：导入的路径与上次聚类结果 |
| `<工程目录>/video_manifest.json` | 视频分类工程 |
| `<工程目录>/slicer_manifest.json` | 切片工程：源视频、镜头列表、聚类结果 |
| `<切片工程>/.keyframes/`、`.thumbnails/` | 切片镜头关键帧和预览缩略图 |
| `%USERPROFILE%\.cyber_vault_cache/feature_vectors/` | 图片特征向量缓存（按模型分目录） |
| `%USERPROFILE%\.cyber_vault_cache/video_feature_vectors/` | 视频特征向量缓存 |
| `%USERPROFILE%\.cyber_vault_cache/video_slicer_features/` | 切片镜头特征缓存 |
| `%USERPROFILE%\.cyber_vault_cache/cluster_logs/` | 每次聚类的 txt 分析记录 |
| `%USERPROFILE%\.cyber_vault_cache/thumbnails/`、`video_thumbnails/` | 图片、视频缩略图缓存 |
| `%USERPROFILE%\.cyber_vault_settings.json` | 程序偏好（自动打开文件夹、模型提示是否不再显示） |
| `%USERPROFILE%\.cyber_vault_cluster_history.json` 等三个文件 | 图片、视频、切片工程的最近记录 |
| 程序根目录的 `models/`（可用 `CYBERVAULT_MODELS_DIR` 覆盖） | 三个模型的本地文件目录；默认在源码仓库根目录或解压后的 Release 目录 |
| `%LOCALAPPDATA%\CyberVault\logs\app.log` | 免安装版（无控制台）的运行日志 |

这些目录都可以安全删除（会丢失缓存或最近工程列表；用户自己项目目录内的清单和导出文件不会因此受影响）。

## 项目结构

```text
CyberVault/
├─ main.py                                   # 程序入口，创建 QApplication 和主窗口
├─ app_paths.py                              # 程序根目录、模型目录与环境变量覆盖
├─ backend/
│  ├─ plugin_cluster/
│  │  ├─ clip_service.py                     # 本地 CLIP Base 特征提取
│  │  ├─ clip_large_service.py               # 本地 CLIP Large 特征提取
│  │  ├─ wd14_service.py                     # ONNX WD14 Tagger 特征提取
│  │  └─ clip_cluster_experiment.py          # 图片特征缓存、层次聚类、分析报告
│  ├─ plugin_video_cluster/video_cluster_experiment.py   # 视频三帧融合与聚类
│  └─ plugin_video_slicer/slicer_engine.py   # 场景检测、关键帧、特征与两步提纯聚类
├─ frontend/
│  ├─ welcome_ui.py                          # 主窗口、侧边栏和页面切换
│  ├─ model_manager.py                       # 模型检测、应用内下载与管理弹窗
│  ├─ settings_store.py                      # 本地 JSON 偏好读写
│  ├─ plugin_cluster/workspace_ui.py         # 图片分类页面（Qt）
│  ├─ plugin_video_cluster/workspace_ui.py   # 视频分类页面（Qt）
│  ├─ plugin_video_slicer/workspace_ui.py    # 切片页面（Qt）
│  └─ plugin_settings/settings_ui.py         # 设置页面（Qt）
├─ docs/screenshots/                         # README 界面预览图
│  ├─ home-image.png
│  └─ home-slicer.png
├─ tests/                                    # 不依赖模型和图形界面的核心逻辑测试
├─ requirements.txt                          # CPU 依赖
├─ requirements-cuda.txt                     # NVIDIA 依赖（PyTorch cu121；ONNX Runtime 说明见正文）
├─ LICENSE                                   # MIT
└─ README.md
```

**核心实现：**图片与视频特征都做 L2 归一化后用 `AgglomerativeClustering(linkage='ward', metric='euclidean')` 分组，距离阈值由相似度滑块换算（`sqrt(2 * (1 - target_similarity))`）。切片提纯先对镜头特征聚类，再让边缘镜头归入最相似的核心，达不到放松阈值的归入废件。特征向量的缓存键是文件绝对路径加修改时间的 MD5；聚类 txt 报告只作分析记录，不参与结果恢复。

## 测试

```powershell
python -X utf8 -m unittest discover -s tests -v
```

测试不需要模型和图形界面，共 18 个用例，覆盖 FFmpeg 路径解析、偏好读写与“不再提示”标记、模型目录和安装状态判断、切片聚类的镜头/特征对齐逻辑（包括某一镜头特征提取失败时不串位）。

本次本地验收在隔离的临时用户目录中做了带真实模型的集成冒烟，全部通过：

- **图片**：6 张系统壁纸样本 × 3 个模型，均完成特征提取和聚类（CLIP Base 512 维、CLIP Large 768 维、WD14 9083 维）。
- **视频**：4 个临时合成的 MP4 × 3 个模型，三帧融合、缓存与聚类均通过。
- **切片**：12 秒交替画面视频检测出 6 个镜头；默认参数（滑块 65）提纯为 2 个核心组（各 3 个镜头）；用 FFmpeg 8.1.1 导出 6 个可解码的 MP4。
- **界面**：离屏构造主窗口，4 个页面均可切换；修改“导出后自动打开文件夹”后设置文件能正确写入并读回。
- **模型管理**：用本地 HTTP 服务模拟模型下载，校验了文件顺序、字节一致、进度、`.part` 清理和安装状态检测；启动提示与缺失模型提示的按钮、复选框行为通过。

### 构建免安装版（可选）

在 Windows x64、Python 3.12.10 的独立虚拟环境中安装 `requirements.txt` 与 `pyinstaller==6.22.3`，然后在仓库根目录执行：

```powershell
python -m PyInstaller --noconfirm --clean --windowed --name CyberVault main.py
```

将 FFmpeg 的 `bin\ffmpeg.exe` 放到 `dist\CyberVault\tools\ffmpeg\ffmpeg.exe`，并将 FFmpeg 自带的 `LICENSE`、`README.txt` 一并放入该目录；再把 `README.md` 和本项目 `LICENSE` 复制到 `dist\CyberVault\`。免安装版不要放入 `models\`。把 `dist\CyberVault` 重命名为 `CyberVault-v3.1.0-windows-x64` 后压缩为同名 ZIP 即为发布包。本次 Release 使用 CPU 版 `requirements.txt` 构建，不包含 CUDA 运行时、模型权重或测试素材。

## 已知限制

- 仅支持并验证了 Windows x64 桌面环境，界面为中文；提供免安装 ZIP（onedir），没有安装向导、自动更新或跨平台构建。
- 模型不随包分发；可以在应用内下载，也可以手动下载。首次加载较慢。免安装 Release 是 CPU 构建；应用内下载需要能访问 Hugging Face，暂不支持断点续传。源码验收时 ONNX Runtime 的 CUDA provider 未成功启用，WD14 实际回退在 CPU 上运行。
- 视频分类只取 3 帧（0%/25%/50%）加权平均，对长视频、镜头快速切换或声音驱动的内容分类能力有限。
- 聚类是启发式结果，分组参数没有“标准答案”，请按素材调整滑块；WD14 选项是基于标签概率的相似性，不是独立的角色识别网络。
- 切片导出会重新编码且占用额外磁盘；导出过程中**不能取消**，强行关闭程序可能留下未完成的文件夹。批量任务目前都要等前一个任务结束。
- 图片/视频分类导出是复制原文件，不做去重；缩略图和历史记录目前需要在系统设置或上述目录中手动清理。

## 许可与致谢

- 本仓库**代码**以 [MIT License](LICENSE) 发布，版权归 CyberVault contributors。
- [OpenAI CLIP](https://github.com/openai/CLIP)（原始项目代码 MIT；模型许可以 Hugging Face 模型卡为准）—— CLIP Base / Large 权重来自 `openai/clip-vit-base-patch32`、`openai/clip-vit-large-patch14`。
- [SmilingWolf WD14 Tagger v2](https://huggingface.co/SmilingWolf/wd-v1-4-swinv2-tagger-v2)（模型卡标注 Apache-2.0）—— ONNX 权重与标签文件。
- [FFmpeg](https://ffmpeg.org/) —— 视频切片导出所用的外部程序。源码仓库不含其二进制；免安装 Release 附带 FFmpeg 9.1 essentials（含 `tools/ffmpeg/LICENSE`），使用和再分发时请遵守其许可。
- 其余 Python 依赖（PySide6、PyTorch、transformers、ONNX Runtime、OpenCV、scikit-learn 等）版权归各自作者所有，请遵守其许可。

模型权重、样例素材和第三方二进制不包含在本仓库的源码许可范围内。
