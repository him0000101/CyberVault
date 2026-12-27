import os
import shutil
import sys
import unittest
import uuid
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEST_TMP_ROOT = ROOT / ".test_tmp"
TEST_TMP_ROOT.mkdir(mode=0o777, exist_ok=True)


class WorkspaceTempDir:
    def __init__(self):
        self.name = str(TEST_TMP_ROOT / f"m_{uuid.uuid4().hex}")
        os.mkdir(self.name)

    def __enter__(self):
        return self.name

    def __exit__(self, exc_type, exc, tb):
        shutil.rmtree(self.name, ignore_errors=True)
        return False


from app_paths import MODEL_DIRS, model_dir, models_root
from frontend import settings_store
from frontend.model_manager import (
    MODEL_ORDER,
    MODEL_SPECS,
    is_model_installed,
    installed_model_ids,
    model_combo_label,
)


class ModelPathTests(unittest.TestCase):
    def test_default_models_root_is_under_project_root(self):
        env = os.environ.copy()
        env.pop("CYBERVAULT_MODELS_DIR", None)
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(models_root(), ROOT / "models")

    def test_models_root_override_is_honored(self):
        with WorkspaceTempDir() as tmp:
            with mock.patch.dict(os.environ, {"CYBERVAULT_MODELS_DIR": tmp}):
                self.assertEqual(models_root(), Path(tmp))
                self.assertEqual(model_dir("clip_base"), Path(tmp) / "clip_cache")
                self.assertEqual(model_dir("clip_large"), Path(tmp) / "clip_large_cache")
                self.assertEqual(model_dir("wd14"), Path(tmp) / "wd14_tagger_cache")


class ModelInstallDetectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = WorkspaceTempDir()
        self.models_root = Path(self.temp.name)
        self.env = mock.patch.dict(os.environ, {"CYBERVAULT_MODELS_DIR": str(self.models_root)})
        self.env.start()
        self.addCleanup(self.temp.__exit__, None, None, None)
        self.addCleanup(self.env.stop)

    def write(self, relative, content=b"x"):
        path = self.models_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def test_no_models_installed_in_empty_directory(self):
        self.assertEqual(installed_model_ids(), [])
        self.assertFalse(is_model_installed("clip_base"))
        self.assertFalse(is_model_installed("wd14"))
        self.assertFalse(is_model_installed("not_a_model"))

    def test_clip_requires_metadata_and_weight(self):
        for name in ["config.json", "preprocessor_config.json", "vocab.json", "merges.txt"]:
            self.write(f"clip_cache/{name}", b"{}")
        self.write("clip_cache/model.safetensors", b"")
        self.assertFalse(is_model_installed("clip_base"))
        self.write("clip_cache/model.safetensors", b"weight")
        self.assertTrue(is_model_installed("clip_base"))
        self.assertEqual(installed_model_ids(), ["clip_base"])
        self.assertEqual(model_combo_label("clip_base"), "CLIP 基础版")
        self.assertEqual(model_combo_label("clip_large"), "CLIP 增强版（未安装）")

    def test_clip_accepts_pytorch_bin_weight(self):
        for name in ["config.json", "preprocessor_config.json", "vocab.json", "merges.txt"]:
            self.write(f"clip_cache/{name}", b"{}")
        self.write("clip_cache/pytorch_model.bin", b"weight")
        self.assertTrue(is_model_installed("clip_base"))

    def test_wd14_requires_tags_and_onnx(self):
        self.write("wd14_tagger_cache/selected_tags.csv", b"tag_id,name,category,count\n")
        self.assertFalse(is_model_installed("wd14"))
        self.write("wd14_tagger_cache/model.onnx", b"model")
        self.assertTrue(is_model_installed("wd14"))

    def test_specs_cover_supported_models(self):
        self.assertEqual(tuple(MODEL_ORDER), ("clip_base", "clip_large", "wd14"))
        self.assertEqual(tuple(MODEL_ORDER), tuple(MODEL_SPECS))
        self.assertEqual(tuple(MODEL_DIRS), tuple(MODEL_ORDER))


class ModelNoticeSettingsTests(unittest.TestCase):
    def setUp(self):
        self.temp = WorkspaceTempDir()
        self.patch = mock.patch.object(settings_store, "SETTINGS_FILE", str(Path(self.temp.name) / "settings.json"))
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.addCleanup(self.temp.__exit__, None, None, None)

    def test_notice_is_not_dismissed_by_default(self):
        self.assertFalse(settings_store.model_notice_dismissed())

    def test_dismissal_round_trip(self):
        self.assertTrue(settings_store.set_model_notice_dismissed(True))
        self.assertTrue(settings_store.model_notice_dismissed())
        self.assertTrue(settings_store.set_model_notice_dismissed(False))
        self.assertFalse(settings_store.model_notice_dismissed())

    def test_notice_and_auto_open_do_not_erase_each_other(self):
        self.assertTrue(settings_store.set_auto_open_export(False))
        self.assertTrue(settings_store.set_model_notice_dismissed(True))
        self.assertFalse(settings_store.auto_open_export_enabled())
        self.assertTrue(settings_store.model_notice_dismissed())
        self.assertTrue(settings_store.set_auto_open_export(True))
        self.assertTrue(settings_store.auto_open_export_enabled())
        self.assertTrue(settings_store.model_notice_dismissed())


if __name__ == "__main__":
    unittest.main()
