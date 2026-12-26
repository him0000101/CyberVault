import os
import torch
from PIL import Image
import warnings

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub")
import logging as std_logging

std_logging.getLogger("huggingface_hub").setLevel(std_logging.ERROR)
from transformers import CLIPProcessor, CLIPModel, logging

logging.set_verbosity_error()


class CLIPLargeService:
    """
    赛博仓 3.0 - OpenAI 满血版视觉大脑 (ViT-L/14)
    本地配置为 224x224 输入；相比 Base 版拥有更大的视觉主干。
    """

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.processor = None
        self.load_failed = False

    def _lazy_load(self):
        if self.model is not None: return
        if self.load_failed: raise RuntimeError("⚠️ 满血版视觉模型加载失败。")

        # 模型固定放在项目根目录的 models/clip_large_cache 下
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(current_dir))
        local_cache_dir = os.path.join(project_root, "models", "clip_large_cache")

        print(f"🚀 [满血版 CLIP] 正在启动离线模式...")

        try:
            self.model = CLIPModel.from_pretrained(local_cache_dir, local_files_only=True).to(self.device)
            self.processor = CLIPProcessor.from_pretrained(local_cache_dir, local_files_only=True)
            self.model.eval()
            print("✨ [满血版 CLIP] 1.7GB 视觉巨兽激活成功！")
        except Exception as e:
            self.load_failed = True
            print(f"❌ [满血版 CLIP] 加载失败，请检查权重文件: {e}")
            raise e

    def extract_features(self, image_path):
        if self.load_failed or not os.path.exists(image_path): return None
        try:
            self._lazy_load()
            image = Image.open(image_path).convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)

            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)

                # 智能解包
                if not isinstance(image_features, torch.Tensor):
                    if hasattr(image_features, "image_embeds"):
                        image_features = image_features.image_embeds
                    elif hasattr(image_features, "pooler_output"):
                        image_features = image_features.pooler_output
                    elif hasattr(image_features, "last_hidden_state"):
                        image_features = image_features.last_hidden_state[:, 0]
                    elif isinstance(image_features, (list, tuple)):
                        image_features = image_features[0]

                # L2 归一化，将向量压入超球面，让 Euclidean 距离等价于 Cosine 相似度
                image_features /= image_features.norm(dim=-1, keepdim=True)
            return image_features.cpu().numpy().flatten()
        except Exception as e:
            return None
