import json
import os
import shutil
import sys
import unittest
import uuid
from pathlib import Path
from unittest import mock

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEST_TMP_ROOT = ROOT / ".test_tmp"
TEST_TMP_ROOT.mkdir(mode=0o777, exist_ok=True)


class _WorkspaceTempDir:
    """工作区内、可继承沙箱写入权限的临时目录。"""

    def __init__(self):
        self.name = str(TEST_TMP_ROOT / f"t_{uuid.uuid4().hex}")
        # 不使用 tempfile：它会以 0o700 创建目录，在 Windows 上写入仅限当前用户
        # 的 ACL，使 DSH 沙箱令牌无法再写入该目录。
        os.mkdir(self.name)

    def cleanup(self):
        shutil.rmtree(self.name, ignore_errors=True)

    def __enter__(self):
        return self.name

    def __exit__(self, exc_type, exc, tb):
        self.cleanup()
        return False


def workspace_tempdir():
    """测试临时目录放在工作区内，避免受限的 Windows 系统临时目录。"""
    return _WorkspaceTempDir()


from backend.plugin_video_slicer import slicer_engine
from backend.plugin_video_slicer.slicer_engine import VideoSlicerEngine
from frontend import settings_store
from frontend.plugin_video_slicer import workspace_ui as slicer_ui


class FakeVisionService:
    """只返回预设向量的视觉服务替身，不加载任何模型。"""

    def __init__(self, values):
        self.values = values
        self.calls = 0

    def extract_features(self, image_path):
        self.calls += 1
        value = self.values.get(os.path.basename(image_path))
        return None if value is None else value.copy()


class FfmpegResolutionTests(unittest.TestCase):
    def test_bundled_copy_takes_priority(self):
        with workspace_tempdir() as tmp:
            bundled = Path(tmp) / "tools" / "ffmpeg" / "ffmpeg.exe"
            bundled.parent.mkdir(parents=True)
            bundled.touch()
            with mock.patch.object(slicer_ui.shutil, "which", return_value="C:/system/ffmpeg.exe"):
                found = slicer_ui.resolve_ffmpeg_executable(tmp)
            self.assertEqual(os.path.normcase(found), os.path.normcase(str(bundled)))

    def test_falls_back_to_path(self):
        with workspace_tempdir() as tmp:
            with mock.patch.object(slicer_ui.shutil, "which", return_value="C:/system/ffmpeg.exe") as which:
                found = slicer_ui.resolve_ffmpeg_executable(tmp)
            which.assert_called_once_with("ffmpeg")
            self.assertEqual(found, "C:/system/ffmpeg.exe")

    def test_returns_none_when_missing(self):
        with workspace_tempdir() as tmp:
            with mock.patch.object(slicer_ui.shutil, "which", return_value=None):
                self.assertIsNone(slicer_ui.resolve_ffmpeg_executable(tmp))


class SettingsStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = workspace_tempdir()
        self.addCleanup(self.tmp.cleanup)
        self.settings_file = os.path.join(self.tmp.name, "settings.json")
        patcher = mock.patch.object(settings_store, "SETTINGS_FILE", self.settings_file)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_missing_or_invalid_file_defaults_to_true(self):
        self.assertTrue(settings_store.auto_open_export_enabled())
        Path(self.settings_file).write_text("{not json", encoding="utf-8")
        self.assertTrue(settings_store.auto_open_export_enabled())

    def test_value_round_trip(self):
        self.assertTrue(settings_store.set_auto_open_export(False))
        self.assertFalse(settings_store.auto_open_export_enabled())
        with open(self.settings_file, "r", encoding="utf-8") as fh:
            self.assertIs(json.load(fh)[settings_store.AUTO_OPEN_KEY], False)
        self.assertTrue(settings_store.set_auto_open_export(True))
        self.assertTrue(settings_store.auto_open_export_enabled())

    def test_open_folder_respects_preference(self):
        export_dir = os.path.join("exports", "demo")
        with mock.patch.object(settings_store.os, "startfile", create=True) as startfile:
            settings_store.open_folder_if_enabled(export_dir)
            startfile.assert_called_once_with(export_dir)
            settings_store.set_auto_open_export(False)
            settings_store.open_folder_if_enabled(export_dir)
            startfile.assert_called_once()


class SlicerClusteringTests(unittest.TestCase):
    def test_failed_feature_is_not_reused_or_misaligned(self):
        vec_a = np.array([1.0, 0.0, 0.0])
        vec_b = np.array([0.0, 1.0, 0.0])
        values = {
            "scene_0001.jpg": vec_a,
            "scene_0002.jpg": vec_a,
            "scene_0003.jpg": vec_a,
            "scene_0005.jpg": vec_b,
            "scene_0006.jpg": vec_b,
            "scene_0007.jpg": vec_b,
            # 0000、0004 模拟模型提特征失败；0008 是纯色废件，不送模型。
            "scene_0000.jpg": None,
            "scene_0004.jpg": None,
        }
        engine = VideoSlicerEngine("clip_base")
        engine.video_hash = "test-hash"
        engine.scenes = [
            {
                "id": idx,
                "keyframe": f"scene_{idx:04d}.jpg",
                "is_trash": idx == 8,
            }
            for idx in range(9)
        ]
        fake = FakeVisionService(values)
        engine.vision_service = fake

        with workspace_tempdir() as cache_root, mock.patch.object(
            slicer_engine, "GLOBAL_FEATURES_CACHE_DIR", cache_root
        ):
            self.assertTrue(engine.extract_features())
            self.assertEqual(fake.calls, 8)
            self.assertEqual([s["id"] for s in engine.feature_scenes], [1, 2, 3, 5, 6, 7])
            self.assertEqual(engine.features_matrix.shape, (6, 3))
            np.testing.assert_allclose(engine.features_matrix[:3], np.tile(vec_a, (3, 1)))
            np.testing.assert_allclose(engine.features_matrix[3:], np.tile(vec_b, (3, 1)))

            result = engine.run_two_step_clustering(strict_sim=0.75, relaxed_sim=0.60, min_core_size=3)

        positive_groups = [group for cid, group in result.items() if cid != -1]
        self.assertEqual(sorted(sorted(s["id"] for s in group) for group in positive_groups),
                         [[1, 2, 3], [5, 6, 7]])
        self.assertEqual(sorted(s["id"] for s in result[-1]), [0, 4, 8])
        all_ids = [s["id"] for group in result.values() for s in group]
        self.assertEqual(sorted(all_ids), list(range(9)))

    def test_matrix_scene_count_mismatch_is_rejected(self):
        engine = VideoSlicerEngine("clip_base")
        engine.scenes = [{"id": 0, "is_trash": False}]
        engine.feature_scenes = [engine.scenes[0]]
        engine.features_matrix = np.zeros((2, 3))
        with self.assertRaises(ValueError):
            engine.run_two_step_clustering()


if __name__ == "__main__":
    unittest.main()
