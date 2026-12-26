import os
import numpy as np
from PIL import Image
import warnings


warnings.filterwarnings("ignore")


class WD14Service:


    def __init__(self):
        self.session = None
        self.input_name = None
        self.target_size = (448, 448)
        self.load_failed = False

    def _lazy_load(self):
        if self.session is not None: return
        if self.load_failed: raise RuntimeError("⚠️ WD14 模型加载失败。")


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


            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            self.session = ort.InferenceSession(onnx_path, providers=providers)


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


            image = Image.open(image_path).convert("RGB")

            image = image.resize(self.target_size, Image.Resampling.BICUBIC)


            img_array = np.array(image, dtype=np.float32)


            img_array = np.expand_dims(img_array, axis=0)


            outputs = self.session.run(None, {self.input_name: img_array})
            tag_probs = outputs[0][0]


            norm_val = np.linalg.norm(tag_probs)
            if norm_val > 0:
                tag_probs = tag_probs / norm_val

            return tag_probs
        except Exception as e:
            return None
