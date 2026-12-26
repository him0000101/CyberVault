import os
import cv2
import numpy as np
import hashlib
from datetime import datetime
from sklearn.cluster import AgglomerativeClustering

# 全局特征向量缓存池，彻底消除重复运算
GLOBAL_FEATURES_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cyber_vault_cache", "video_slicer_features")
os.makedirs(GLOBAL_FEATURES_CACHE_DIR, exist_ok=True)


class VideoSlicerEngine:
    """
    赛博仓 3.0 - 长视频智能切片与二次提纯引擎 (手术刀级微对齐 + 纯色硬拦截版)
    整合了 OpenCV 极速直方图帧差切片、局部手术刀逐帧微扫描对齐、时间域碎片过滤、纯色帧物理前置拦截、以及 Ward HAC 两步聚类法。
    """

    def __init__(self, model_type="clip_base"):
        self.model_type = model_type
        self.vision_service = None
        self.video_path = ""
        self.video_hash = ""
        self.scenes = []
        self.features_matrix = []
        self.feature_scenes = []

    def _init_vision_service(self):
        """延迟挂载视觉大脑，避免切片时无端占用显存"""
        if self.vision_service is not None: return
        print(f"⚙️ [提纯枢纽] 正在动态挂载视觉引擎: [{self.model_type}]")
        if self.model_type == "clip_base":
            from backend.plugin_cluster.clip_service import CLIPService
            self.vision_service = CLIPService()
        elif self.model_type == "clip_large":
            from backend.plugin_cluster.clip_large_service import CLIPLargeService
            self.vision_service = CLIPLargeService()
        elif self.model_type == "wd14":
            from backend.plugin_cluster.wd14_service import WD14Service
            self.vision_service = WD14Service()
        else:
            from backend.plugin_cluster.clip_service import CLIPService
            self.vision_service = CLIPService()

    def process_scene_detection(self, video_path, project_dir, sensitivity=0.85, min_duration=1.0):
        """
        阶段一：极速直方图帧差切片 + 局部手术刀逐帧微扫描对齐 + 时间域滤波 + 纯色探测
        :param min_duration: 最小有效镜头时长(秒)，低于此值的碎片切片将直接物理过滤
        """
        self.video_path = video_path
        mtime = os.path.getmtime(video_path)
        self.video_hash = hashlib.md5(f"{os.path.abspath(video_path)}_{mtime}".encode('utf-8')).hexdigest()

        # 将缩略图统一收纳进工程内部的隐藏文件夹，保持外部清爽
        video_keyframe_dir = os.path.join(project_dir, ".keyframes")
        os.makedirs(video_keyframe_dir, exist_ok=True)

        print(f"\n🔪 [智能切片] 启动极速扫描与短片过滤 (阈值>{min_duration}s): {os.path.basename(video_path)}")
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps == 0 or total_frames == 0: return False

        # 宏观步长：5 FPS 降采样读取
        frame_skip = max(int(fps / 5), 1)
        prev_hist = None
        current_scene_start_frame = 0
        scenes_frames = []

        curr_frame = 0
        while curr_frame < total_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, curr_frame)
            ret, frame = cap.read()
            if not ret: break

            small_frame = cv2.resize(frame, (128, 128))
            hsv = cv2.cvtColor(small_frame, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
            cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

            if prev_hist is not None:
                correlation = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)

                # 触发转场候选区：转场必然发生在 [curr_frame - frame_skip, curr_frame] 之间
                if correlation < sensitivity:
                    exact_cut_frame = curr_frame
                    window_start = max(0, curr_frame - frame_skip)

                    # 🧬 局部手术刀逐帧微扫描：寻回原点，通过无 seek 开销的顺序读取锁定相关性暴跌分界线
                    cap.set(cv2.CAP_PROP_POS_FRAMES, window_start)
                    temp_prev_hist = None
                    min_corr = 1.0
                    max_drop_frame = curr_frame

                    for f in range(window_start, curr_frame + 1):
                        t_ret, t_frame = cap.read()
                        if not t_ret: break

                        t_small = cv2.resize(t_frame, (128, 128))
                        t_hsv = cv2.cvtColor(t_small, cv2.COLOR_BGR2HSV)
                        t_hist = cv2.calcHist([t_hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
                        cv2.normalize(t_hist, t_hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

                        if temp_prev_hist is not None:
                            corr = cv2.compareHist(temp_prev_hist, t_hist, cv2.HISTCMP_CORREL)
                            if corr < min_corr:
                                min_corr = corr
                                max_drop_frame = f
                        temp_prev_hist = t_hist

                    exact_cut_frame = max_drop_frame

                    # 过滤低于最小长度的碎片镜头
                    duration = (exact_cut_frame - current_scene_start_frame) / fps
                    if duration >= min_duration:
                        scenes_frames.append((current_scene_start_frame, exact_cut_frame))
                    current_scene_start_frame = exact_cut_frame

                    # 重置视频流对比基准帧
                    cap.set(cv2.CAP_PROP_POS_FRAMES, exact_cut_frame)
                    r_ret, r_frame = cap.read()
                    if r_ret:
                        r_small = cv2.resize(r_frame, (128, 128))
                        r_hsv = cv2.cvtColor(r_small, cv2.COLOR_BGR2HSV)
                        r_hist = cv2.calcHist([r_hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
                        cv2.normalize(r_hist, r_hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
                        prev_hist = r_hist
                    else:
                        prev_hist = None

                    curr_frame = exact_cut_frame

            prev_hist = hist
            curr_frame += frame_skip

        # 结尾收尾计算
        if (total_frames - current_scene_start_frame) / fps >= min_duration:
            scenes_frames.append((current_scene_start_frame, total_frames))

        print(f"✅ 物理扫描与微对齐完毕，共提取 {len(scenes_frames)} 个镜头。正在检测并保存关键帧...")

        self.scenes = []
        for idx, (start_f, end_f) in enumerate(scenes_frames):
            mid_frame = int((start_f + end_f) / 2)
            cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame)
            ret, frame = cap.read()

            if ret:
                keyframe_path = os.path.join(video_keyframe_dir, f"scene_{idx:04d}.jpg")

                # 🧼 纯色硬拦截逻辑：计算图像标准差
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                _, stddev = cv2.meanStdDev(gray)
                # 若灰度图像素标准差低于 5.0，基本断定为纯黑转场帧或高纯度纯色干扰，直接盖戳标记
                is_trash_frame = stddev[0][0] < 5.0

                if not os.path.exists(keyframe_path):
                    # 绝对免疫 Windows 中文路径天坑的二进制流写入法
                    is_success, buffer = cv2.imencode(".jpg", frame)
                    if is_success:
                        with open(keyframe_path, "wb") as f:
                            f.write(buffer.tobytes())

                self.scenes.append({
                    "id": idx,
                    "start_time": start_f / fps,
                    "end_time": end_f / fps,
                    "keyframe": keyframe_path,
                    "is_trash": is_trash_frame
                })

        cap.release()
        return True

    def extract_features(self, video_path=None):
        """
        阶段二：为账本中的所有非纯色关键帧提取特征向量 (MD5 增量缓存)
        :param video_path: 支持直接接收前台传入的视频路径，自动解析指纹，规避作用域 NameError
        """
        if not self.scenes: return False
        self._init_vision_service()
        self.features_matrix = []

        # 🟢 自适应比对：如果在多线程中前台没有预先绑定 hash，在此处自适应直接进行指纹比对计算
        if video_path:
            self.video_path = video_path
            mtime = os.path.getmtime(video_path)
            self.video_hash = hashlib.md5(f"{os.path.abspath(video_path)}_{mtime}".encode('utf-8')).hexdigest()
        elif not self.video_hash and self.video_path:
            mtime = os.path.getmtime(self.video_path)
            self.video_hash = hashlib.md5(f"{os.path.abspath(self.video_path)}_{mtime}".encode('utf-8')).hexdigest()

        cache_dir = os.path.join(GLOBAL_FEATURES_CACHE_DIR, self.model_type, self.video_hash)
        os.makedirs(cache_dir, exist_ok=True)

        print(f"\n🧠 [语义提取] 正在分析镜头的核心语义...")

        self.feature_scenes = []
        extraction_failures = []
        for scene in self.scenes:
            # ✨ 拦截哨兵：如果是预判的纯色垃圾帧，直接跳过特征提取，完全切断其对高维向量空间的污染！
            if scene.get("is_trash", False):
                continue

            kf_path = scene["keyframe"]
            feat_cache_file = os.path.join(cache_dir, f"scene_{scene['id']:04d}.npy")

            feat = None
            if os.path.exists(feat_cache_file):
                try:
                    feat = np.load(feat_cache_file)
                except:
                    pass

            if feat is None:
                feat = self.vision_service.extract_features(kf_path)
                if feat is not None:
                    np.save(feat_cache_file, feat)

            if feat is None:
                extraction_failures.append(scene)
                print(f"  ⚠️ [语义提取] 镜头 {scene['id']:04d} 特征提取失败，将在聚类时归入废件。")
                continue

            self.features_matrix.append(feat)
            self.feature_scenes.append(scene)

        self.features_matrix = np.array(self.features_matrix)
        print(f"✨ 提取完毕，有效高维向量矩阵维度: {self.features_matrix.shape}")
        if extraction_failures:
            print(f"⚠️ [语义提取] 共 {len(extraction_failures)} 个镜头未能提取特征，未进入聚类。")
        return True

    def run_two_step_clustering(self, strict_sim=0.75, relaxed_sim=0.60, min_core_size=3):
        """
        阶段三：核心亮点【两步聚色硬拦截聚类法】
        """
        # 只有成功提取特征的镜头才和 features_matrix 的行一一对应；
        # 纯色镜头与特征提取失败的镜头都归入 -1，绝不能按位置错配到其他向量上。
        clustered_scenes = [s for s in self.feature_scenes if not s.get("is_trash", False)]
        success_ids = {id(s) for s in clustered_scenes}
        failed_scenes = [
            s for s in self.scenes
            if not s.get("is_trash", False) and id(s) not in success_ids
        ]

        if len(self.features_matrix) != len(clustered_scenes):
            raise ValueError("特征矩阵与镜头列表数量不一致，无法执行聚类。")

        clusters_result = {-1: []}
        for ts in self.scenes:
            if ts.get("is_trash", False):
                clusters_result[-1].append(ts)
        clusters_result[-1].extend(failed_scenes)
        if failed_scenes:
            print(f"⚠️ [两步提纯] {len(failed_scenes)} 个镜头特征提取失败，已归入废件。")

        if len(self.features_matrix) < 2:
            for s in clustered_scenes:
                clusters_result[-1].append(s)
            if not clusters_result[-1]: del clusters_result[-1]
            return clusters_result

        print(f"\n🧬 [两步提纯] 执行 Ward HAC 核心建核 (严苛相似度: {strict_sim:.2f})...")
        strict_dist = np.sqrt(2 * (1.0 - strict_sim))

        # 采用紧凑度极佳的 Ward 凝聚算法
        cluster_model = AgglomerativeClustering(
            n_clusters=None, metric='euclidean', linkage='ward', distance_threshold=strict_dist
        )
        initial_labels = cluster_model.fit_predict(self.features_matrix)
        unique_labels, counts = np.unique(initial_labels, return_counts=True)

        core_clusters = []
        orphan_indices = []
        for lbl, count in zip(unique_labels, counts):
            indices = np.where(initial_labels == lbl)[0]
            if count >= min_core_size:
                core_clusters.append(lbl)
            else:
                orphan_indices.extend(indices)

        print(f"  📌 初审结果: 建立 {len(core_clusters)} 个主力核心，拦截 {len(orphan_indices)} 个孤立散碎镜头。")
        print(f"🧲 [容错收编] 利用质心引力挽救边缘镜头 (宽松相似度: {relaxed_sim:.2f})...")

        final_labels = initial_labels.copy()
        if core_clusters and orphan_indices:
            centroids = {}
            for core_lbl in core_clusters:
                core_feats = self.features_matrix[initial_labels == core_lbl]
                centroid = np.mean(core_feats, axis=0)
                centroid = centroid / np.linalg.norm(centroid)  # 质心 L2 归一化
                centroids[core_lbl] = centroid

            for idx in orphan_indices:
                orphan_feat = self.features_matrix[idx]
                max_sim, best_core = -1.0, -1

                # 计算余弦夹角相似度
                for core_lbl, centroid in centroids.items():
                    sim = np.dot(orphan_feat, centroid)
                    if sim > max_sim:
                        max_sim = sim
                        best_core = core_lbl

                # 判定引力是否达标
                if max_sim >= relaxed_sim:
                    final_labels[idx] = best_core
                else:
                    final_labels[idx] = -1
        else:
            for idx in orphan_indices: final_labels[idx] = -1

        # 整理、打包最终归纳账本
        current_valid_id = 0
        mapping = {}

        for scene, label in zip(clustered_scenes, final_labels):
            if label == -1:
                clusters_result[-1].append(scene)
            else:
                if label not in mapping:
                    mapping[label] = current_valid_id
                    clusters_result[current_valid_id] = []
                    current_valid_id += 1
                clusters_result[mapping[label]].append(scene)

        if not clusters_result[-1]: del clusters_result[-1]

        valid_groups = len([k for k in clusters_result.keys() if k != -1])
        trash_count = len(clusters_result.get(-1, []))
        print(f"✅ [提纯完毕] 最终提纯出 {valid_groups} 个有效镜头组，清理纯色、离散及特征提取失败镜头 {trash_count} 个！")

        return clusters_result
