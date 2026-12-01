"""
Application Settings Service
Persists Desktop UI & runtime preferences cleanly in `configs/app_settings.json`
while keeping calibrated thresholds in `configs/config.yaml` read-only and intact.
"""

import copy
import json
from pathlib import Path
from typing import Any, Dict, Optional

from src.utils import load_config


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "configs" / "app_settings.json"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

RESOLUTION_OPTIONS = [
    ("640 x 480 (SD)", 640, 480),
    ("1280 x 720 (HD)", 1280, 720),
    ("1920 x 1080 (Full HD)", 1920, 1080),
]


class SettingsService:
    """Loads, validates, saves, and restores persistent desktop settings."""

    def __init__(
        self,
        settings_path: Optional[str | Path] = None,
        config_path: Optional[str | Path] = None,
    ):
        self.settings_path = Path(settings_path) if settings_path is not None else DEFAULT_SETTINGS_PATH
        self.config_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
        self.base_config = load_config(str(self.config_path))
        self.defaults = self._build_defaults()
        self.settings = self.load()

    def _build_defaults(self) -> Dict[str, Any]:
        inf_cfg = self.base_config.get("inference", {})
        return {
            "camera_index": int(inf_cfg.get("webcam_id", 0)),
            "camera_width": 1280,
            "camera_height": 720,
            "model_type": "fusion",
            "show_fps": True,
            "theme": "dark",
            "history_dir": str((PROJECT_ROOT / "data").resolve()),
            "min_stable_frames": max(2, int(inf_cfg.get("confirm_frames", 4))),
            "temporal_window": max(3, int(inf_cfg.get("smooth_window", 7))),
            "show_debug_overlay": False,
        }

    def load(self) -> Dict[str, Any]:
        """Loads persisted settings merged over defaults."""
        merged = copy.deepcopy(self.defaults)
        if self.settings_path.exists():
            try:
                with open(self.settings_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    merged.update(loaded)
            except Exception:
                pass
        return self._sanitize(merged)

    def _sanitize(self, data: Dict[str, Any]) -> Dict[str, Any]:
        sanitized = copy.deepcopy(self.defaults)
        sanitized.update(data)
        sanitized["camera_index"] = max(0, int(sanitized.get("camera_index", 0)))
        sanitized["camera_width"] = int(sanitized.get("camera_width", 1280))
        sanitized["camera_height"] = int(sanitized.get("camera_height", 720))
        model_type = str(sanitized.get("model_type", "fusion")).lower()
        sanitized["model_type"] = model_type if model_type in ("baseline", "fusion") else "fusion"
        sanitized["show_fps"] = bool(sanitized.get("show_fps", True))
        theme = str(sanitized.get("theme", "dark")).lower()
        sanitized["theme"] = theme if theme in ("dark", "light") else "dark"

        history_dir = str(sanitized.get("history_dir") or self.defaults["history_dir"]).strip()
        sanitized["history_dir"] = history_dir

        stable_frames = max(2, min(30, int(sanitized.get("min_stable_frames", 4))))
        sanitized["min_stable_frames"] = stable_frames
        temporal_win = max(stable_frames, min(40, int(sanitized.get("temporal_window", 7))))
        sanitized["temporal_window"] = temporal_win
        sanitized["show_debug_overlay"] = bool(sanitized.get("show_debug_overlay", False))
        return sanitized

    def get_all(self) -> Dict[str, Any]:
        return copy.deepcopy(self.settings)

    def get(self, key: str, default: Any = None) -> Any:
        return self.settings.get(key, default)

    def save(self, new_settings: Dict[str, Any]) -> Dict[str, Any]:
        """Validates and saves updated settings to JSON."""
        self.settings = self._sanitize(new_settings)
        self.settings_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.settings_path, "w", encoding="utf-8") as f:
            json.dump(self.settings, f, indent=2, ensure_ascii=False)
        return self.get_all()

    def restore_defaults(self) -> Dict[str, Any]:
        """Restores default settings and persists them."""
        return self.save(copy.deepcopy(self.defaults))

    def get_db_path(self) -> Path:
        """Returns active SQLite database file path inside configured history_dir."""
        hist_dir = Path(self.settings["history_dir"])
        if not hist_dir.is_absolute():
            hist_dir = PROJECT_ROOT / hist_dir
        return hist_dir / "fas_history.db"

    def get_calibrated_thresholds(self, model_type: str) -> Dict[str, float]:
        """Returns read-only calibrated thresholds from `configs/config.yaml`."""
        inf_cfg = self.base_config.get("inference", {})
        m_cfg = inf_cfg.get(model_type.lower(), {})
        return {
            "threshold_nominal": float(inf_cfg.get("threshold", 0.50)),
            "threshold_live": float(m_cfg.get("threshold_live", inf_cfg.get("threshold_live", 0.38))),
            "threshold_spoof": float(m_cfg.get("threshold_spoof", inf_cfg.get("threshold_spoof", 0.55))),
        }
