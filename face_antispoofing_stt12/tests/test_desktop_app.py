"""
Desktop Application Integration & Unit Test Suite
Tests SQLite History, Statistics, Settings, ModelService, AuthenticationService,
Frame Pipeline, and PySide6 MainWindow navigation & controls.
"""

import csv
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
import cv2
import numpy as np
import pytest
import torch

from src.database import DatabaseManager, HistoryRepository
from src.face_detection import DetectedFace, FaceDetector
from src.inference import InferenceState
from src.model import ResNet34Baseline, ResNet34LBPFusion
from src.services.authentication_service import AuthenticationService
from src.services.camera_worker import CameraWorker, process_frame_pipeline
from src.services.history_service import HistoryService
from src.services.model_service import ModelService
from src.services.settings_service import SettingsService
from src.services.statistics_service import StatisticsService
from src.utils import load_config


PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------------------
# 1. SQLite History & CSV Export Tests
# ------------------------------------------------------------------------------

def test_history_crud_filter_and_csv_export(tmp_path):
    db_path = tmp_path / "test_history.db"
    svc = HistoryService(db_path)

    id1 = svc.log_attempt({
        "timestamp": "2026-12-01 09:00:00",
        "predicted_result": "LIVE",
        "confidence": 0.92,
        "live_prob": 0.92,
        "spoof_prob": 0.08,
        "model_name": "ResNet34 + LBP Texture Fusion",
        "checkpoint_name": "best_fusion_model.pth",
        "authentication_status": "AUTHENTICATION SUCCESS",
        "processing_time_ms": 21.4,
        "details": {"blur_score": 85.0},
    })
    id2 = svc.log_attempt({
        "timestamp": "2026-11-30 15:30:00",
        "predicted_result": "SPOOF",
        "confidence": 0.89,
        "live_prob": 0.11,
        "spoof_prob": 0.89,
        "model_name": "ResNet34 Baseline",
        "checkpoint_name": "best_baseline_model.pth",
        "authentication_status": "AUTHENTICATION FAILED – SPOOF DETECTED",
        "processing_time_ms": 14.2,
        "details": {"blur_score": 70.0},
    })
    assert id1 > 0 and id2 > 0

    all_desc = svc.get_records(sort_desc=True)
    assert len(all_desc) == 2
    assert all_desc[0]["id"] == id1

    live_only = svc.get_records(result_filter="LIVE")
    assert len(live_only) == 1
    assert live_only[0]["predicted_result"] == "LIVE"

    spoof_only = svc.get_records(result_filter="SPOOF")
    assert len(spoof_only) == 1

    date_filtered = svc.get_records(date_prefix="2026-11-30")
    assert len(date_filtered) == 1
    assert date_filtered[0]["id"] == id2

    detail = svc.get_record_detail(id1)
    assert detail is not None
    assert detail["details"]["blur_score"] == 85.0

    csv_out = tmp_path / "exported.csv"
    exported_cnt = svc.export_csv(csv_out, records=all_desc)
    assert exported_cnt == 2
    assert csv_out.exists()

    with open(csv_out, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["predicted_result"] == "LIVE"

    deleted = svc.clear_history()
    assert deleted == 2
    assert svc.get_records() == []


# ------------------------------------------------------------------------------
# 2. Statistics & Analytics Tests
# ------------------------------------------------------------------------------

def test_statistics_aggregations_and_period_filters(tmp_path):
    svc = HistoryService(tmp_path / "stats.db")
    stats = StatisticsService(svc)

    today_str = datetime.now().strftime("%Y-%m-%d")
    old_str = (datetime.now() - timedelta(days=15)).strftime("%Y-%m-%d")

    svc.log_attempt({
        "timestamp": f"{today_str} 10:00:00",
        "predicted_result": "LIVE",
        "confidence": 0.90,
        "model_name": "Fusion",
        "authentication_status": "AUTHENTICATION SUCCESS",
        "processing_time_ms": 20.0,
    })
    svc.log_attempt({
        "timestamp": f"{today_str} 10:05:00",
        "predicted_result": "SPOOF",
        "confidence": 0.85,
        "model_name": "Fusion",
        "authentication_status": "AUTHENTICATION FAILED – SPOOF DETECTED",
        "processing_time_ms": 30.0,
    })
    svc.log_attempt({
        "timestamp": f"{old_str} 12:00:00",
        "predicted_result": "UNCERTAIN",
        "confidence": 0.52,
        "model_name": "Fusion",
        "authentication_status": "AUTHENTICATION UNCERTAIN",
        "processing_time_ms": 25.0,
    })

    s_all = stats.get_summary("all")
    assert s_all["total_checks"] == 3
    assert s_all["live_count"] == 1
    assert s_all["spoof_count"] == 1
    assert s_all["uncertain_count"] == 1
    assert s_all["auth_success_count"] == 1
    assert s_all["auth_failed_count"] == 1
    assert np.isclose(s_all["avg_latency_ms"], 25.0)

    s_today = stats.get_summary("today")
    assert s_today["total_checks"] == 2
    assert len(s_today["daily_series"]["dates"]) == 1

    s_7d = stats.get_summary("7d")
    assert s_7d["total_checks"] == 2

    s_30d = stats.get_summary("30d")
    assert s_30d["total_checks"] == 3


# ------------------------------------------------------------------------------
# 3. Settings Persistence & Restore Defaults Tests
# ------------------------------------------------------------------------------

def test_settings_save_and_restore(tmp_path):
    settings_file = tmp_path / "app_settings.json"
    svc = SettingsService(settings_path=settings_file, config_path=PROJECT_ROOT / "configs" / "config.yaml")

    assert svc.get("theme") == "dark"
    svc.save({
        "camera_index": 1,
        "camera_width": 640,
        "camera_height": 480,
        "model_type": "baseline",
        "show_fps": False,
        "theme": "light",
        "history_dir": str(tmp_path / "hist"),
        "min_stable_frames": 6,
    })

    svc_reloaded = SettingsService(settings_path=settings_file, config_path=PROJECT_ROOT / "configs" / "config.yaml")
    assert svc_reloaded.get("camera_index") == 1
    assert svc_reloaded.get("camera_width") == 640
    assert svc_reloaded.get("theme") == "light"
    assert svc_reloaded.get("min_stable_frames") == 6
    assert svc_reloaded.get("show_fps") is False

    restored = svc_reloaded.restore_defaults()
    assert restored["theme"] == "dark"
    assert restored["camera_index"] == 0


# ------------------------------------------------------------------------------
# 4. Model Service & Checkpoint Integrity Tests
# ------------------------------------------------------------------------------

def test_model_service_real_checkpoint_and_switching(tmp_path):
    cfg = load_config(str(PROJECT_ROOT / "configs" / "config.yaml"))

    # Verify real workspace checkpoint (fusion exists; baseline may be absent)
    real_svc = ModelService(cfg, project_root=PROJECT_ROOT)
    specs = real_svc.get_specs()
    fusion_ckpt = PROJECT_ROOT / "checkpoints" / "best_fusion_model.pth"
    if fusion_ckpt.exists():
        assert specs["fusion"].checkpoint_valid is True
        ok, msg = real_svc.load_model("fusion")
        assert ok is True, msg
        assert real_svc.is_loaded is True
        assert real_svc.active_model_type == "fusion"

    # Verify missing checkpoint blocks loading cleanly
    missing_root = tmp_path / "empty_proj"
    missing_root.mkdir()
    missing_svc = ModelService(cfg, project_root=missing_root)
    ok_miss, msg_miss = missing_svc.load_model("baseline")
    assert ok_miss is False
    assert missing_svc.is_loaded is False

    # Verify switching between valid Baseline & Fusion checkpoints
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    b_model = ResNet34Baseline(num_classes=2, pretrained=False)
    f_model = ResNet34LBPFusion(num_classes=2, pretrained=False)
    torch.save({"model_state_dict": b_model.state_dict()}, str(ckpt_dir / "best_baseline_model.pth"))
    torch.save({"model_state_dict": f_model.state_dict()}, str(ckpt_dir / "best_fusion_model.pth"))

    both_svc = ModelService(cfg, project_root=tmp_path)
    assert set(both_svc.get_valid_model_types()) == {"baseline", "fusion"}

    ok_b, _ = both_svc.load_model("baseline")
    assert ok_b is True and both_svc.active_model_type == "baseline"
    ok_f, _ = both_svc.load_model("fusion")
    assert ok_f is True and both_svc.active_model_type == "fusion"


# ------------------------------------------------------------------------------
# 5. Authentication Multi-Frame & Pipeline Safety Tests
# ------------------------------------------------------------------------------

def test_authentication_never_single_frame_and_resets_on_no_face():
    auth = AuthenticationService(cooldown_seconds=8.0)
    valid_face = DetectedFace(100, 100, 260, 260, confidence=0.95, is_valid=True, quality_passed=True)

    # 1. Single frame LIVE must remain PENDING (min_stable_frames=4)
    single_live = {
        "state": InferenceState.LIVE,
        "history_length": 1,
        "stable_frame_count": 1,
        "confidence": 0.91,
        "live_prob": 0.91,
        "spoof_prob": 0.09,
        "raw_live_prob": 0.91,
        "raw_spoof_prob": 0.09,
        "inference_latency_ms": 15.0,
        "checkpoint_name": "test.pth",
    }
    res1 = auth.evaluate(single_live, valid_face, min_stable_frames=4, model_display_name="Fusion")
    assert res1["auth_status"] == "AUTHENTICATION PENDING"
    assert res1["should_log"] is False

    # 2. Multi-frame LIVE grants AUTHENTICATION SUCCESS and logs once
    multi_live = dict(single_live, history_length=4, stable_frame_count=4)
    res2 = auth.evaluate(multi_live, valid_face, min_stable_frames=4, model_display_name="Fusion")
    assert res2["auth_status"] == "AUTHENTICATION SUCCESS"
    assert res2["should_log"] is True

    # Immediate next frame should not spam duplicate logs
    res3 = auth.evaluate(multi_live, valid_face, min_stable_frames=4, model_display_name="Fusion")
    assert res3["should_log"] is False

    # 3. Leaving camera resets state immediately -> never keeps LIVE
    no_face = {"state": InferenceState.NO_FACE, "history_length": 0, "stable_frame_count": 0}
    res4 = auth.evaluate(no_face, None, min_stable_frames=4, model_display_name="Fusion")
    assert res4["auth_status"] == "WAITING FOR FACE"
    assert res4["should_log"] is False

    # 4. Spoof multi-frame yields AUTHENTICATION FAILED
    multi_spoof = dict(multi_live, state=InferenceState.SPOOF, live_prob=0.10, spoof_prob=0.90, confidence=0.90)
    res5 = auth.evaluate(multi_spoof, valid_face, min_stable_frames=4, model_display_name="Fusion")
    assert "AUTHENTICATION FAILED" in res5["auth_status"]
    assert res5["should_log"] is True


def test_frame_pipeline_no_face_and_unloaded_model():
    cfg = load_config(str(PROJECT_ROOT / "configs" / "config.yaml"))
    detector = FaceDetector(backend="auto")
    auth = AuthenticationService()
    blank = np.zeros((480, 640, 3), dtype=np.uint8)

    # Without predictor -> blocked safely
    _, tel_unloaded = process_frame_pipeline(blank, detector, None, auth, "None", min_stable_frames=4)
    assert tel_unloaded["auth_status"] == "MODEL NOT LOADED"

    # With predictor on blank frame -> NO FACE, never LIVE
    fusion_ckpt = PROJECT_ROOT / "checkpoints" / "best_fusion_model.pth"
    if fusion_ckpt.exists():
        svc = ModelService(cfg, project_root=PROJECT_ROOT)
        svc.load_model("fusion")
        _, tel_blank = process_frame_pipeline(
            blank, detector, svc.predictor, auth, "ResNet34 + LBP Texture Fusion", min_stable_frames=4
        )
        assert tel_blank["state"] == InferenceState.NO_FACE
        assert tel_blank["state"] != InferenceState.LIVE
    detector.close()


# ------------------------------------------------------------------------------
# 6. PySide6 Desktop GUI Offscreen Smoke Test
# ------------------------------------------------------------------------------

def test_pyside6_main_window_offscreen(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    import src.services.settings_service as ss_mod
    import src.services.camera_worker as cw_mod

    # Isolate settings & SQLite DB to tmp_path and avoid hardware webcam probing in CI
    monkeypatch.setattr(ss_mod, "DEFAULT_SETTINGS_PATH", tmp_path / "app_settings.json")
    monkeypatch.setattr(cw_mod, "enumerate_cameras", lambda max_index=4: [(0, "Camera 0 (Mock)")])

    # Point default history dir to tmp_path via patched _build_defaults
    orig_defaults = ss_mod.SettingsService._build_defaults
    def patched_defaults(self):
        d = orig_defaults(self)
        d["history_dir"] = str(tmp_path / "hist_data")
        return d
    monkeypatch.setattr(ss_mod.SettingsService, "_build_defaults", patched_defaults)

    # Also patch enumerate_cameras imported directly in main_window
    import src.ui.main_window as mw_mod
    monkeypatch.setattr(mw_mod, "enumerate_cameras", lambda max_index=4: [(0, "Camera 0 (Mock)")])

    app = QApplication.instance() or QApplication([])
    window = mw_mod.MainWindow()

    assert window.windowTitle() == "FACE ANTI-SPOOFING SYSTEM"
    assert len(window.pages) == 7

    # Navigate across all 7 pages cleanly
    for idx, (key, _) in enumerate(mw_mod.NAV_ITEMS):
        window.navigate_to(key)
        assert window.stack.currentIndex() == idx

    # Test theme toggle (light -> dark)
    window._apply_theme("light")
    window._apply_theme("dark")

    # Verify History logging reflects in UI
    window.history_service.log_attempt({
        "timestamp": "2026-12-01 10:00:00",
        "predicted_result": "LIVE",
        "confidence": 0.94,
        "model_name": "ResNet34 + LBP Texture Fusion",
        "authentication_status": "AUTHENTICATION SUCCESS",
        "processing_time_ms": 18.5,
    })
    window._refresh_history_page()
    assert window.pages["history"].table.rowCount() == 1

    window._refresh_statistics_page()
    assert window.pages["statistics"].card_total.value_label.text() == "1"

    # Verify offline Test Video button, Model Info benchmark card, and Settings threshold copy
    live_page = window.pages["live"]
    assert hasattr(live_page, "btn_test_video")
    assert live_page.btn_test_video.isEnabled()

    minfo_page = window.pages["model_info"]
    bench = window.model_service.get_benchmark_summary()
    if bench.get("has_benchmark"):
        assert minfo_page.bench_table.rowCount() >= 8
    else:
        assert minfo_page.bench_table.rowCount() == 1

    # Verify ModelInfoPage handles missing benchmark gracefully too
    minfo_page.update_state(
        specs=window.model_service.get_specs(),
        active_model_type=window.model_service.active_model_type,
        is_loaded=window.model_service.is_loaded,
        load_error=window.model_service.load_error,
        benchmark={"has_benchmark": False, "models": {}, "dataset_summary": "Fallback"},
    )
    assert minfo_page.bench_table.item(0, 1).text() == "Not evaluated yet"

    assert "LIVE >=" in window.pages["settings"].lbl_thresholds_ro.text()

    window.close()
    app.processEvents()


def test_model_service_benchmark_and_dataset_summary(tmp_path):
    cfg = load_config(str(PROJECT_ROOT / "configs" / "config.yaml"))

    # Empty project root should fall back gracefully without crashing
    empty_svc = ModelService(cfg, project_root=tmp_path)
    empty_bench = empty_svc.get_benchmark_summary()
    assert empty_bench["has_benchmark"] is False
    assert empty_bench["models"] == {}
    assert "MSU-MFSD" in empty_bench["dataset_summary"]

    # Local project root should load real benchmark summary when results exist
    local_svc = ModelService(cfg, project_root=PROJECT_ROOT)
    local_specs = local_svc.refresh_specs()
    assert "baseline" in local_specs and "fusion" in local_specs
    local_bench = local_svc.get_benchmark_summary()
    assert "dataset_summary" in local_bench
    if (PROJECT_ROOT / "results" / "metrics_fusion_test.json").exists():
        assert local_bench["has_benchmark"] is True
        assert "fusion" in local_bench["models"]
        assert 0.0 < local_bench["models"]["fusion"]["accuracy"] <= 1.0


def test_camera_worker_offline_video_playback(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    cfg = load_config(str(PROJECT_ROOT / "configs" / "config.yaml"))

    video_path = tmp_path / "sample_test.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 120))
    if not writer.isOpened():
        video_path = tmp_path / "sample_test.avi"
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (160, 120))
    assert writer.isOpened()

    for idx in range(10):
        frame = np.full((120, 160, 3), 60 + idx * 10, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    worker = CameraWorker(cfg, video_path=str(video_path), show_fps=False)
    received_frames = []
    statuses = []
    worker.frame_ready.connect(lambda qimg, tel: received_frames.append((qimg.width(), qimg.height(), tel)))
    worker.camera_status_changed.connect(lambda code, msg: statuses.append((code, msg)))

    try:
        worker.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and len(received_frames) < 3:
            app.processEvents()
            time.sleep(0.02)
    finally:
        worker.stop()
        worker.wait(4000)
        app.processEvents()

    assert len(received_frames) >= 2
    assert any(code == "ACTIVE" and "Playing Video:" in msg for code, msg in statuses)
