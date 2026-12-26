import os
import sys
import torch
from PIL import Image

# 强行关闭 Hugging Face 烦人的本地环境与链接警告
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub")

import logging as std_logging

std_logging.getLogger("huggingface_hub").setLevel(std_logging.ERROR)

from transformers import CLIPProcessor, CLIPModel, logging

# 强行限制 transformers 的日志级别，只保留致命 Error
logging.set_verbosity_error()


class CLIPService:
    """
    赛博仓 2.0 - 纯净断网离线版视觉特征提取服务
    彻底删除了网络请求逻辑。强制指定并只从本地 models/clip_cache 读取模型权重。
    """

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.processor = None
        self.load_failed = False

    def _lazy_load(self):
        if self.model is not None:
            return

        if self.load_failed:
            raise RuntimeError("⚠️ 视觉模型加载失败，已熔断跳过。")

        # 🪐 核心修复：精准计算正确的物理沙盒路径
        # 当前文件在 backend/plugin_cluster/clip_service.py
        current_dir = os.path.dirname(os.path.abspath(__file__))  # plugin_cluster 目录
        backend_dir = os.path.dirname(current_dir)  # backend 目录
        project_root = os.path.dirname(backend_dir)  # 真正的 CyberVault 根目录

        # 模型固定放在项目根目录的 models/clip_cache 下
        local_cache_dir = os.path.join(project_root, "models", "clip_cache")

        print(f"🚀 [CLIP后端] 正在启动 100% 物理离线模式...")
        print(f"📦 [CLIP后端] 准确锁定模型存放地址: {local_cache_dir}")

        if not os.path.exists(local_cache_dir):
            os.makedirs(local_cache_dir, exist_ok=True)

        try:
            # 安全检查：确认本地是否真的放好了这 5 个必要文件
            required_files = ["config.json", "preprocessor_config.json", "vocab.json", "merges.txt"]
            missing_files = [f for f in required_files if not os.path.exists(os.path.join(local_cache_dir, f))]
            has_bin = os.path.exists(os.path.join(local_cache_dir, "pytorch_model.bin")) or \
                      os.path.exists(os.path.join(local_cache_dir, "model.safetensors"))

            if missing_files or not has_bin:
                print(f"❌ 错误: 模型文件不完整！")
                print(f"请确保您下载的 5 个文件都直接平铺放在了这里: {local_cache_dir}")
                self.load_failed = True
                raise FileNotFoundError("缺失核心离线模型文件")

            # ✨ 纯净加载：明确设定 local_files_only=True，彻底切断一切网络扫描行为
            self.model = CLIPModel.from_pretrained(local_cache_dir, local_files_only=True).to(self.device)
            self.processor = CLIPProcessor.from_pretrained(local_cache_dir, local_files_only=True)
            self.model.eval()
            print("✨ [CLIP后端] 纯离线视觉大脑激活成功！没有任何网络请求，不耗费一分流量。")

        except Exception as e:
            self.load_failed = True
            print(f"❌ [CLIP后端] 离线模型激活失败: {e}")
            raise e

    def extract_features(self, image_path):
        """提取单张图像的 512 维特征向量，并对其进行 L2 归一化"""
        if self.load_failed:
            return None

        if not os.path.exists(image_path):
            return None

        try:
            self._lazy_load()

            image = Image.open(image_path).convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)

            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)

                # =============================================================
                # 🧬 智能解包中枢 (兼容所有 transformers 版本的特殊输出对象)
                # =============================================================
                if not isinstance(image_features, torch.Tensor):
                    if hasattr(image_features, "image_embeds") and image_features.image_embeds is not None:
                        image_features = image_features.image_embeds
                    elif hasattr(image_features, "pooler_output") and image_features.pooler_output is not None:
                        image_features = image_features.pooler_output
                    elif hasattr(image_features, "last_hidden_state") and image_features.last_hidden_state is not None:
                        image_features = image_features.last_hidden_state[:, 0]
                    elif isinstance(image_features, dict):
                        image_features = image_features.get("image_embeds",
                                                            image_features.get("pooler_output",
                                                                               list(image_features.values())[0]))
                    elif isinstance(image_features, (list, tuple)):
                        image_features = image_features[0]

                # 执行 L2 归一化
                image_features /= image_features.norm(dim=-1, keepdim=True)

            return image_features.cpu().numpy().flatten()

        except Exception as e:
            if not self.load_failed:
                print(f"❌ [CLIP后端] 图片 [{os.path.basename(image_path)}] 特征提取异常: {e}")
            return None
