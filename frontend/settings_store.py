import json
import os


SETTINGS_FILE = os.path.join(os.path.expanduser("~"), ".cyber_vault_settings.json")
AUTO_OPEN_KEY = "auto_open_export"
DEFAULT_AUTO_OPEN = True
MODEL_NOTICE_KEY = "model_notice_dismissed"


def _load_settings():
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_settings(settings):
    tmp_path = f"{SETTINGS_FILE}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(settings, fh, ensure_ascii=False, indent=2)
        os.replace(tmp_path, SETTINGS_FILE)
    except OSError:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        return False
    return True


def auto_open_export_enabled():

    value = _load_settings().get(AUTO_OPEN_KEY, DEFAULT_AUTO_OPEN)
    return value if isinstance(value, bool) else DEFAULT_AUTO_OPEN


def set_auto_open_export(enabled):
    settings = _load_settings()
    settings[AUTO_OPEN_KEY] = bool(enabled)
    return _save_settings(settings)


def model_notice_dismissed():
    return _load_settings().get(MODEL_NOTICE_KEY, False) is True


def set_model_notice_dismissed(dismissed=True):
    settings = _load_settings()
    settings[MODEL_NOTICE_KEY] = bool(dismissed)
    return _save_settings(settings)


def open_folder_if_enabled(path):

    if auto_open_export_enabled():
        os.startfile(path)
