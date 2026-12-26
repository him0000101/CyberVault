import os
import json
import numpy as np
from datetime import datetime
from sklearn.cluster import AgglomerativeClustering
import hashlib

# 💾 TXT 分类报告统一写入用户缓存目录，不再散落到固定磁盘路径
TXT_OUTPUT_DIR = os.path.join(os.path.expanduser("~"), ".cyber_vault_cache", "cluster_logs")
# 🧠 全局特征向量缓存管家 (安全收拢所有零碎缓存)
GLOBAL_FEATURE_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cyber_vault_cache", "feature_vectors")


class CyberClusterEngine:
    """
    赛博仓 3.0 - 视觉特征智能分类中枢 (增量缓存闪电引擎版)
    具备全自动 MD5 增量特征提取能力，二次运行实现零运算秒聚类。
    """

    def __init__(self, assets_dir="", model_type="clip_base"):
        self.assets_dir = assets_dir
        self.target_project_dir = os.path.dirname(assets_dir) if assets_dir else ""
        self.model_type = model_type

        # 动态挂载视觉引擎
        print(f"\n⚙️ [系统枢纽] 接收到聚类指令，正在动态挂载视觉引擎: [{self.model_type}]")

        if self.model_type == "clip_base":
            from backend.plugin_cluster.clip_service import CLIPService
            self.vision_service = CLIPService()
            self.engine_name = "CLIP (快速版)"

        elif self.model_type == "clip_large":
            from backend.plugin_cluster.clip_large_service import CLIPLargeService
            self.vision_service = CLIPLargeService()
            self.engine_name = "CLIP (增强版)"

        elif self.model_type == "wd14":
            from backend.plugin_cluster.wd14_service import WD14Service
            self.vision_service = WD14Service()
            self.engine_name = "WD14 (二次元角色细分)"

        else:
            from backend.plugin_cluster.clip_service import CLIPService
            self.vision_service = CLIPService()
            self.engine_name = "CLIP (默认)"

        self.image_names = []
        self.image_paths = []
        self.features_matrix = []

    def extract_from_list(self, file_paths):
        """✨ 核心进化：基于 MD5 指纹的增量缓存提取（闪电加速）"""
        self.image_names = []
        self.image_paths = []
        self.features_matrix = []

        # 构建当前选中模型专属的缓存子沙盒
        model_cache_dir = os.path.join(GLOBAL_FEATURE_CACHE_DIR, self.model_type)
        os.makedirs(model_cache_dir, exist_ok=True)

        files_to_infer = []
        cached_features = {}

        print(f"\n🔍 [智能扫描] 正在对比本地缓存与源文件指纹 ({len(file_paths)} 张)...")

        # 🚀 阶段一：闪电比对缓存指纹
        for img_path in file_paths:
            if not os.path.exists(img_path): continue

            # 使用 绝对路径 + 修改时间 生成严格的哈希种子，防篡改
            mtime = os.path.getmtime(img_path)
            hash_seed = f"{os.path.abspath(img_path)}_{mtime}".encode('utf-8')
            file_hash = hashlib.md5(hash_seed).hexdigest()
            cache_file = os.path.join(model_cache_dir, f"{file_hash}.npy")

            self.image_names.append(os.path.basename(img_path))
            self.image_paths.append(img_path)

            if os.path.exists(cache_file):
                try:
                    feat = np.load(cache_file)
                    cached_features[img_path] = feat
                except:
                    files_to_infer.append((img_path, cache_file))
            else:
                files_to_infer.append((img_path, cache_file))

        # 🚀 阶段二：增量推理 (仅对没有缓存的"新面孔"进行深度学习运算)
        if files_to_infer:
            hit_count = len(file_paths) - len(files_to_infer)
            print(f"  🎯 缓存秒中: {hit_count} 张，需挂载 GPU 重新推理: {len(files_to_infer)} 张")

            for img_path, cache_file in files_to_infer:
                feat_vector = self.vision_service.extract_features(img_path)
                if feat_vector is not None:
                    cached_features[img_path] = feat_vector
                    # 落盘持久化！下次再扫直接秒出
                    np.save(cache_file, feat_vector)
                    print(f"  ✅ [运算并缓存] -> {os.path.basename(img_path)}")
        else:
            print(f"  ⚡ 缓存 100% 满命中！跳过推理层，准备执行闪电重聚类。")

        # 🚀 阶段三：按原始顺序无缝组装特征矩阵
        final_valid_paths = []
        final_valid_names = []
        for img_path, img_name in zip(self.image_paths, self.image_names):
            if img_path in cached_features:
                self.features_matrix.append(cached_features[img_path])
                final_valid_paths.append(img_path)
                final_valid_names.append(img_name)

        self.image_paths = final_valid_paths
        self.image_names = final_valid_names

        if not self.features_matrix:
            print("❌ 提取失败: 未能从任何图片中成功解析出特征向量")
            return False

        self.features_matrix = np.array(self.features_matrix)
        print(f"✨ 提取组装完毕！特征矩阵维度: {self.features_matrix.shape}")
        return True

    def run_hierarchical_clustering(self, target_similarity=0.70):
        """
        🧬 自适应凝聚层次聚类引擎 (Ward 算法防碎片)
        """
        num_samples = len(self.features_matrix)
        if num_samples < 2:
            return {}

        distance_threshold = np.sqrt(2 * (1.0 - target_similarity))

        cluster_model = AgglomerativeClustering(
            n_clusters=None,
            metric='euclidean',
            linkage='ward',
            distance_threshold=distance_threshold
        )

        labels = cluster_model.fit_predict(self.features_matrix)
        unique_labels = np.unique(labels)
        detected_k = len(unique_labels)

        clusters_result = {i: [] for i in range(detected_k)}
        label_mapping = {old_lbl: new_lbl for new_lbl, old_lbl in enumerate(unique_labels)}

        for img_path, label in zip(self.image_paths, labels):
            new_label = label_mapping[label]
            clusters_result[new_label].append(img_path)

        self.export_results_to_txt(clusters_result, detected_k, target_similarity)
        return clusters_result

    def export_results_to_txt(self, clusters_result, final_k, target_similarity):
        try:
            os.makedirs(TXT_OUTPUT_DIR, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            txt_filename = f"聚类记录_AutoK_{timestamp}.txt"
            txt_filepath = os.path.join(TXT_OUTPUT_DIR, txt_filename)
            with open(txt_filepath, "w", encoding="utf-8") as f:
                f.write("=================== 赛博仓 3.0 视觉自适应层次分类分析报告 ===================\n")
                f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"工作引擎: {self.engine_name}\n")
                f.write(f"处理图片总数: {len(self.image_paths)} 张\n")
                f.write(f"🌟 凝聚门槛余弦相似度: >= {target_similarity:.2f}\n")
                f.write(f"🌟 机器视觉自适应分类数: 最终判定为 {final_k} 类\n")
                f.write("=========================================================================\n\n")

                for cluster_id, img_paths in clusters_result.items():
                    f.write(f"▶️ [自然语义类别 - {cluster_id}] (共 {len(img_paths)} 张):\n")
                    f.write("-" * 65 + "\n")
                    for img_path in img_paths:
                        f.write(f"  📄 {os.path.basename(img_path)}\n")
                    f.write("\n")
        except Exception as exc:
            print(f"⚠️ [聚类报告] 图片分类报告写入失败（不影响聚类结果）: {exc}")
