import os
import cv2
import numpy as np
import tempfile
import hashlib
from datetime import datetime
from sklearn.cluster import AgglomerativeClustering

# TXT 分析报告统一写入用户缓存目录，不再散落到固定磁盘路径
TXT_OUTPUT_DIR = os.path.join(os.path.expanduser("~"), ".cyber_vault_cache", "cluster_logs")
# 🧠 视频全局特征缓存池，彻底消除重复运算
GLOBAL_FEATURE_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cyber_vault_cache", "video_feature_vectors")


class CyberVideoClusterEngine:
    """
    赛博仓 3.0 - 视频智能分类引擎 (多引擎共享 + MD5增量缓存版)
    直接调用图片模块的底层大脑进行抽帧提取，并通过加权融合为视频专属特征向量。
    """

    def __init__(self, model_type="clip_base"):
        self.model_type = model_type

        # ✨ 跨模块挂载大脑：直接复用 backend/plugin_cluster 的视觉服务，拒绝代码冗余！
        print(f"\n⚙️ [视频枢纽] 接收到聚类指令，正在动态挂载视觉引擎: [{self.model_type}]")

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

        self.video_names = []
        self.video_paths = []
        self.features_matrix = []

    def extract_from_video_list(self, file_paths):
        """✨ 基于 MD5 指纹的视频多帧融合增量缓存提取"""
        self.video_names = []
        self.video_paths = []
        self.features_matrix = []

        model_cache_dir = os.path.join(GLOBAL_FEATURE_CACHE_DIR, self.model_type)
        os.makedirs(model_cache_dir, exist_ok=True)

        files_to_infer = []
        cached_features = {}

        print(f"\n🎬 [视频解析] 正在对比本地缓存与源文件指纹 ({len(file_paths)} 个)...")

        # 🚀 阶段一：闪电比对缓存指纹
        for vid_path in file_paths:
            if not os.path.exists(vid_path): continue

            mtime = os.path.getmtime(vid_path)
            hash_seed = f"{os.path.abspath(vid_path)}_{mtime}".encode('utf-8')
            file_hash = hashlib.md5(hash_seed).hexdigest()
            cache_file = os.path.join(model_cache_dir, f"{file_hash}.npy")

            self.video_names.append(os.path.basename(vid_path))
            self.video_paths.append(vid_path)

            if os.path.exists(cache_file):
                try:
                    feat = np.load(cache_file)
                    cached_features[vid_path] = feat
                except:
                    files_to_infer.append((vid_path, cache_file))
            else:
                files_to_infer.append((vid_path, cache_file))

        # 🚀 阶段二：增量推理 (仅对没有缓存的视频进行物理抽帧与学习)
        if files_to_infer:
            hit_count = len(file_paths) - len(files_to_infer)
            print(f"  🎯 缓存秒中: {hit_count} 个，需进行深度特征提纯: {len(files_to_infer)} 个")

            weights = [0.6, 0.3, 0.1]
            percentages = [0.0, 0.25, 0.50]
            # 创建临时物理帧，确保兼容所有图片大模型接口
            temp_frame_path = os.path.join(tempfile.gettempdir(), "cyber_temp_vid_frame.jpg")

            for vid_path, cache_file in files_to_infer:
                cap = cv2.VideoCapture(vid_path)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                if total_frames <= 0:
                    cap.release()
                    continue

                frame_indices = [int(total_frames * p) for p in percentages]
                frame_indices = [min(idx, total_frames - 1) for idx in frame_indices]

                combined_feat = None
                valid_extraction = False

                # 提取这 3 帧
                for idx, weight in zip(frame_indices, weights):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ret, frame = cap.read()
                    if ret:
                        cv2.imwrite(temp_frame_path, frame)
                        # 调用共享大脑处理抽出的临时图
                        feat = self.vision_service.extract_features(temp_frame_path)
                        if feat is not None:
                            if combined_feat is None:
                                combined_feat = np.zeros_like(feat)
                            combined_feat += feat * weight
                            valid_extraction = True

                cap.release()

                if valid_extraction and combined_feat is not None:
                    # L2 归一化后落盘持久化
                    combined_feat = combined_feat / np.linalg.norm(combined_feat)
                    cached_features[vid_path] = combined_feat
                    np.save(cache_file, combined_feat)
                    print(f"  ✅ [视频降权提纯并缓存] -> {os.path.basename(vid_path)}")

            if os.path.exists(temp_frame_path):
                os.remove(temp_frame_path)
        else:
            print(f"  ⚡ 缓存 100% 满命中！跳过深度提纯层，准备执行闪电重聚类。")

        # 🚀 阶段三：按原始顺序组装
        final_valid_paths = []
        final_valid_names = []
        for vid_path, vid_name in zip(self.video_paths, self.video_names):
            if vid_path in cached_features:
                self.features_matrix.append(cached_features[vid_path])
                final_valid_paths.append(vid_path)
                final_valid_names.append(vid_name)

        self.video_paths = final_valid_paths
        self.video_names = final_valid_names

        if not self.features_matrix:
            print("❌ 提取失败: 未能从任何视频中成功解析出特征向量")
            return False

        self.features_matrix = np.array(self.features_matrix)
        print(f"✨ 提取组装完毕！特征矩阵维度: {self.features_matrix.shape}")
        return True

    def run_hierarchical_clustering(self, target_similarity=0.70):
        """🧬 视频专属自适应凝聚分类 (已同步更新为 ward 算法，极大减少孤儿碎片类别)"""
        num_samples = len(self.features_matrix)
        if num_samples < 2: return {}

        distance_threshold = np.sqrt(2 * (1.0 - target_similarity))

        cluster_model = AgglomerativeClustering(
            n_clusters=None, metric='euclidean', linkage='ward', distance_threshold=distance_threshold
        )

        labels = cluster_model.fit_predict(self.features_matrix)
        unique_labels = np.unique(labels)
        detected_k = len(unique_labels)

        clusters_result = {i: [] for i in range(detected_k)}
        label_mapping = {old_lbl: new_lbl for new_lbl, old_lbl in enumerate(unique_labels)}

        for vid_path, label in zip(self.video_paths, labels):
            new_label = label_mapping[label]
            clusters_result[new_label].append(vid_path)

        self.export_results_to_txt(clusters_result, detected_k, target_similarity)
        return clusters_result

    def export_results_to_txt(self, clusters_result, final_k, target_similarity):
        try:
            os.makedirs(TXT_OUTPUT_DIR, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            txt_filepath = os.path.join(TXT_OUTPUT_DIR, f"视频分析记录_AutoK_{timestamp}.txt")

            with open(txt_filepath, "w", encoding="utf-8") as f:
                f.write("=================== 赛博仓 3.0 视频语义自适应分类报告 ===================\n")
                f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"工作引擎: {self.engine_name}\n")
                f.write(f"处理视频总数: {len(self.video_paths)} 个\n")
                f.write(f"🌟 凝聚门槛余弦相似度: >= {target_similarity:.2f}\n")
                f.write(f"🌟 最终自适应判定: {final_k} 类\n")
                f.write("=========================================================================\n\n")

                for cluster_id, vid_paths in clusters_result.items():
                    f.write(f"▶️ [视频语义类别 - {cluster_id}] (共 {len(vid_paths)} 个):\n")
                    f.write("-" * 65 + "\n")
                    for p in vid_paths:
                        f.write(f"  🎬 {os.path.basename(p)}\n")
                    f.write("\n")
        except Exception as exc:
            print(f"⚠️ [聚类报告] 视频分类报告写入失败（不影响聚类结果）: {exc}")
