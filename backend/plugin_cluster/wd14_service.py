import os
import numpy as np
from PIL import Image
import warnings

# 拦截 ONNX 警告
warnings.filterwarnings("ignore")


class WD14Service:
    """
    赛博仓 3.0 - WD14 标签空间转换器 (基于 ONNX Runtime)
    将二次元角色/场景转换为 9000 维的实体标签概率向量，对同IP角色实现降维打击。
    """

    def __init__(self):
        self.session = None
        self.input_name = None
        self.target_size = (448, 448)  # SwinV2 默认接收尺寸
        self.load_failed = False

    def _lazy_load(self):
        if self.session is not None: return
        if self.load_failed: raise RuntimeError("⚠️ WD14 模型加载失败。")

        # 首次调用时延迟导入，防止未安装 onnxruntime 的用户直接闪退
        try:
            import onnxruntime as ort
        except ImportError:
            self.load_failed = True
            raise ImportError("❌ 找不到 onnxruntime！请在终端运行: pip install onnxruntime")

        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(current_dir))
        local_cache_dir = os.path.join(project_root, "models", "wd14_tagger_cache")
        onnx_path = os.path.join(local_cache_dir, "model.onnx")

        print(f"🚀 [WD14 Tagger] 正在唤醒 Danbooru 二次元标签引擎...")

        try:
            if not os.path.exists(onnx_path):
                raise FileNotFoundError(f"找不到 ONNX 权重文件: {onnx_path}")

            # 智能调用硬件：如果有 GPU 就用 CUDA，否则退回 CPU
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            self.session = ort.InferenceSession(onnx_path, providers=providers)

            # 获取模型入口名称和所需尺寸
            model_inputs = self.session.get_inputs()
            self.input_name = model_inputs[0].name
            shape = model_inputs[0].shape
            if isinstance(shape[1], int) and isinstance(shape[2], int):
                self.target_size = (shape[1], shape[2])

            print("✨ [WD14 Tagger] 9000维实体标签感知器激活成功！")
        except Exception as e:
            self.load_failed = True
            print(f"❌ [WD14 Tagger] 加载失败: {e}")
            raise e

    def extract_features(self, image_path):
        if self.load_failed or not os.path.exists(image_path): return None
        try:
            self._lazy_load()

            # 1. 图像预处理 (填充或拉伸至 448x448，WD14 习惯使用纯色背景)
            image = Image.open(image_path).convert("RGB")
            # 采用高质量缩放至标准尺寸
            image = image.resize(self.target_size, Image.Resampling.BICUBIC)

            # 2. 转换为 Numpy 浮点矩阵
            img_array = np.array(image, dtype=np.float32)

            # WD14 V2 (SwinV2) 要求输入 Shape 为 [1, 448, 448, 3] 的 Float32 矩阵
            # 值域默认在 0-255 之间，无需除以 255 (模型内部已融合预处理层)
            img_array = np.expand_dims(img_array, axis=0)

            # 3. 推理提取 (输出通常是形如 [1, 9083] 的概率分布)
            outputs = self.session.run(None, {self.input_name: img_array})
            tag_probs = outputs[0][0]  # 提取出一维的 9000+ 维特征

            # 4. 关键：L2 归一化。即使是标签概率，将其推到超球面上也能完美使用欧氏距离进行聚类切割
            norm_val = np.linalg.norm(tag_probs)
            if norm_val > 0:
                tag_probs = tag_probs / norm_val

            return tag_probs
        except Exception as e:
            return None
