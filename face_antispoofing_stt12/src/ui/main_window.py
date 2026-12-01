"""
Main Desktop Application Window
Connects Navigation Sidebar, 7 Functional Pages, Services, SQLite Persistence,
and Non-Blocking QThread Camera/AI Worker.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent, QImage
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from src.services import (
    HistoryService,
    ModelService,
    SettingsService,
    StatisticsService,
)
from src.services.camera_worker import CameraWorker, enumerate_cameras

from .about_page import AboutPage
from .dashboard_page import DashboardPage
from .history_page import HistoryPage
from .live_detection_page import LiveDetectionPage
from .model_info_page import ModelInfoPage
from .settings_page import SettingsPage
from .statistics_page import StatisticsPage
from .theme import build_stylesheet


NAV_ITEMS = [
    ("dashboard", "Dashboard"),
    ("live", "Live Detection"),
    ("history", "Authentication History"),
    ("statistics", "Statistics & Analytics"),
    ("model_info", "Model Information"),
    ("settings", "Settings"),
    ("about", "About Project"),
]


class MainWindow(QMainWindow):
    """Primary PySide6 Window for FACE ANTI-SPOOFING SYSTEM."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("FACE ANTI-SPOOFING SYSTEM")
        self.resize(1340, 840)
        self.setMinimumSize(1080, 700)

        # Initialize Core Services
        self.settings_service = SettingsService()
        self.model_service = ModelService(self.settings_service.base_config)
        self.history_service = HistoryService(self.settings_service.get_db_path())
        self.statistics_service = StatisticsService(self.history_service)

        self.camera_worker: Optional[CameraWorker] = None
        self.available_cameras: List[Tuple[int, str]] = []
        self._camera_status_text = "Stopped"

        self._build_ui()
        self._apply_theme(self.settings_service.get("theme", "dark"))

        # Load initial model and scan cameras cleanly
        self._initialize_runtime()

    def _build_ui(self) -> None:
        root_widget = QWidget()
        root_widget.setObjectName("CentralRoot")
        self.setCentralWidget(root_widget)

        main_layout = QHBoxLayout(root_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Left Navigation Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(240)
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(14, 18, 14, 16)
        sb_layout.setSpacing(8)

        brand_title = QLabel("FACE ANTI-SPOOFING")
        brand_title.setObjectName("AppBrandTitle")
        brand_sub = QLabel("Authentication System")
        brand_sub.setObjectName("AppBrandSubtitle")
        sb_layout.addWidget(brand_title)
        sb_layout.addWidget(brand_sub)
        sb_layout.addSpacing(12)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_buttons: Dict[str, QPushButton] = {}

        self.stack = QStackedWidget()

        self.pages: Dict[str, QWidget] = {
            "dashboard": DashboardPage(),
            "live": LiveDetectionPage(),
            "history": HistoryPage(),
            "statistics": StatisticsPage(),
            "model_info": ModelInfoPage(),
            "settings": SettingsPage(),
            "about": AboutPage(),
        }

        for idx, (key, label) in enumerate(NAV_ITEMS):
            btn = QPushButton(label)
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            if idx == 0:
                btn.setChecked(True)
            btn.clicked.connect(lambda _=False, k=key: self.navigate_to(k))
            self.nav_group.addButton(btn, idx)
            self.nav_buttons[key] = btn
            sb_layout.addWidget(btn)
            self.stack.addWidget(self.pages[key])

        sb_layout.addStretch()

        self.lbl_sidebar_model = QLabel("Model: -")
        self.lbl_sidebar_model.setObjectName("MutedLabel")
        self.lbl_sidebar_model.setWordWrap(True)
        sb_layout.addWidget(self.lbl_sidebar_model)

        main_layout.addWidget(sidebar)
        main_layout.addWidget(self.stack, 1)

        # Status Bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

        self._wire_signals()

    def _wire_signals(self) -> None:
        dash: DashboardPage = self.pages["dashboard"]  # type: ignore
        live: LiveDetectionPage = self.pages["live"]  # type: ignore
        hist: HistoryPage = self.pages["history"]  # type: ignore
        stats: StatisticsPage = self.pages["statistics"]  # type: ignore
        minfo: ModelInfoPage = self.pages["model_info"]  # type: ignore
        sett: SettingsPage = self.pages["settings"]  # type: ignore

        dash.navigate_requested.connect(self.navigate_to)
        dash.start_camera_requested.connect(self._quick_start_from_dashboard)

        live.start_camera_clicked.connect(self.start_camera)
        live.start_video_clicked.connect(self.start_video_file)
        live.stop_camera_clicked.connect(self.stop_camera)
        live.capture_clicked.connect(self._capture_opt_in_snapshot)
        live.reset_clicked.connect(self._reset_live_state)
        live.scan_cameras_clicked.connect(self._rescan_cameras)
        live.model_selected.connect(self.switch_model)
        live.debug_overlay_toggled.connect(self._on_debug_overlay_toggled)
        live.manual_log_clicked.connect(self._manual_log_current)

        hist.refresh_requested.connect(self._refresh_history_page)
        hist.clear_confirmed.connect(self._clear_history)
        hist.export_requested.connect(self._export_history_csv)

        stats.period_changed.connect(lambda _: self._refresh_statistics_page())

        minfo.load_model_requested.connect(self.switch_model)
        minfo.refresh_specs_requested.connect(self._refresh_model_ui)

        sett.settings_saved.connect(self._apply_new_settings)
        sett.restore_defaults_requested.connect(self._restore_default_settings)
        sett.scan_cameras_requested.connect(self._rescan_cameras)

    def _initialize_runtime(self) -> None:
        # 1. Scan cameras once at startup
        self.available_cameras = enumerate_cameras(max_index=4)

        # 2. Choose valid model checkpoint and load predictor
        requested_model = self.settings_service.get("model_type", "fusion")
        target_model = self.model_service.get_preferred_model_type(requested_model)
        if target_model is not None:
            ok, msg = self.model_service.load_model(
                target_model,
                min_stable_frames=self.settings_service.get("min_stable_frames", 4),
                temporal_window=self.settings_service.get("temporal_window", 7),
            )
            if ok:
                # Sync active valid model back if fallback happened
                if target_model != requested_model:
                    cur = self.settings_service.get_all()
                    cur["model_type"] = target_model
                    self.settings_service.save(cur)
                self.status_bar.showMessage(msg)
            else:
                self.status_bar.showMessage(msg)
        else:
            self.status_bar.showMessage("No valid model checkpoint found in checkpoints/")

        live: LiveDetectionPage = self.pages["live"]  # type: ignore
        live.set_debug_checked(bool(self.settings_service.get("show_debug_overlay", False)))

        self._sync_all_views()

    def _apply_theme(self, theme_name: str) -> None:
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(build_stylesheet(theme_name))
        for page in self.pages.values():
            if hasattr(page, "set_theme"):
                page.set_theme(theme_name)

    def navigate_to(self, key: str) -> None:
        if key not in self.pages:
            return
        for idx, (nav_k, _) in enumerate(NAV_ITEMS):
            if nav_k == key:
                self.stack.setCurrentIndex(idx)
                self.nav_buttons[nav_k].setChecked(True)
                break
        if key == "dashboard":
            self._refresh_dashboard_page()
        elif key == "history":
            self._refresh_history_page()
        elif key == "statistics":
            self._refresh_statistics_page()
        elif key == "model_info":
            self._refresh_model_ui()
        elif key == "settings":
            self._refresh_settings_page()

    def _quick_start_from_dashboard(self) -> None:
        self.navigate_to("live")
        cam_idx = int(self.settings_service.get("camera_index", 0))
        self.start_camera(cam_idx)

    def _rescan_cameras(self) -> None:
        if self.camera_worker is not None and self.camera_worker.isRunning():
            QMessageBox.information(
                self,
                "Camera Active",
                "Stop the active camera before scanning hardware camera indices.",
            )
            return
        self.available_cameras = enumerate_cameras(max_index=4)
        self._refresh_camera_lists()
        self.status_bar.showMessage(f"Found {len(self.available_cameras)} camera option(s)")

    def _refresh_camera_lists(self) -> None:
        cam_idx = int(self.settings_service.get("camera_index", 0))
        live: LiveDetectionPage = self.pages["live"]  # type: ignore
        sett: SettingsPage = self.pages["settings"]  # type: ignore
        live.populate_cameras(self.available_cameras, cam_idx)
        sett.populate(self.settings_service.get_all(), self.available_cameras, self.model_service.get_specs())

    def switch_model(self, model_type: str) -> None:
        ok, msg = self.model_service.load_model(
            model_type,
            min_stable_frames=self.settings_service.get("min_stable_frames", 4),
            temporal_window=self.settings_service.get("temporal_window", 7),
        )
        if not ok:
            QMessageBox.critical(self, "Model Loading Failed", msg)
            if self.camera_worker is not None and self.camera_worker.isRunning():
                self.camera_worker.set_predictor(None, "None")
            self._sync_all_views()
            return

        cur = self.settings_service.get_all()
        cur["model_type"] = model_type
        self.settings_service.save(cur)

        spec = self.model_service.get_active_spec()
        disp_name = spec.display_name if spec else model_type
        if self.camera_worker is not None and self.camera_worker.isRunning():
            self.camera_worker.set_predictor(self.model_service.predictor, disp_name)

        self.status_bar.showMessage(msg)
        self._sync_all_views()

    def start_camera(self, camera_index: Optional[int] = None) -> None:
        idx = int(camera_index if camera_index is not None else self.settings_service.get("camera_index", 0))
        cur = self.settings_service.get_all()
        cur["camera_index"] = idx
        self.settings_service.save(cur)
        self._start_worker(camera_index=idx, status_text=f"Connecting to Camera {idx}...")

    def start_video_file(self, video_path: str) -> None:
        if not video_path:
            return
        filename = video_path.replace("\\", "/").rsplit("/", 1)[-1]
        self._start_worker(
            video_path=video_path,
            status_text=f"Opening video: {filename}...",
        )

    def _start_worker(
        self,
        camera_index: int = 0,
        video_path: Optional[str] = None,
        status_text: str = "",
    ) -> None:
        if self.camera_worker is not None and self.camera_worker.isRunning():
            return  # Prevent duplicate active input workers

        if not self.model_service.is_loaded:
            QMessageBox.warning(
                self,
                "Model Not Loaded",
                "Cannot start inference because no valid model checkpoint is loaded.\n"
                "Check Model Information for checkpoint availability.",
            )
            return

        spec = self.model_service.get_active_spec()
        disp_name = spec.display_name if spec else "Unknown"

        worker = CameraWorker(
            config=self.settings_service.base_config,
            camera_index=int(camera_index),
            width=int(self.settings_service.get("camera_width", 1280)),
            height=int(self.settings_service.get("camera_height", 720)),
            min_stable_frames=int(self.settings_service.get("min_stable_frames", 4)),
            show_fps=bool(self.settings_service.get("show_fps", True)),
            show_debug_overlay=bool(self.settings_service.get("show_debug_overlay", False)),
            video_path=video_path,
            parent=self,
        )
        worker.set_predictor(self.model_service.predictor, disp_name)
        worker.frame_ready.connect(self._on_frame_ready)
        worker.camera_status_changed.connect(self._on_camera_status_changed)
        worker.camera_error.connect(self._on_camera_error)
        worker.finished.connect(self._on_worker_finished)

        self.camera_worker = worker
        live: LiveDetectionPage = self.pages["live"]  # type: ignore
        live.set_camera_running(True, status_text or f"Connecting to Camera {camera_index}...")
        worker.start()

    def stop_camera(self) -> None:
        if self.camera_worker is not None:
            if self.camera_worker.isRunning():
                self.camera_worker.stop()
                self.camera_worker.wait(4000)
            self.camera_worker = None
        self._camera_status_text = "Stopped"
        live: LiveDetectionPage = self.pages["live"]  # type: ignore
        live.set_camera_running(False, "Stopped")
        self._refresh_dashboard_page()

    def _on_worker_finished(self) -> None:
        live: LiveDetectionPage = self.pages["live"]  # type: ignore
        live.set_camera_running(False, self._camera_status_text)
        self.camera_worker = None

    def _on_camera_status_changed(self, code: str, message: str) -> None:
        self._camera_status_text = message
        live: LiveDetectionPage = self.pages["live"]  # type: ignore
        if code in ("ERROR", "DISCONNECTED", "STOPPED"):
            live.set_camera_running(False, message)
        else:
            live.lbl_cam_status.setText(f"Camera Status: {message}")
        self.status_bar.showMessage(message)
        self._refresh_dashboard_page()

    def _on_camera_error(self, error_msg: str) -> None:
        QMessageBox.warning(self, "Camera Error", error_msg)

    def _on_frame_ready(self, qimage: QImage, telemetry: Dict[str, Any]) -> None:
        live: LiveDetectionPage = self.pages["live"]  # type: ignore
        live.on_frame_received(qimage, telemetry)

        if telemetry.get("should_log") and telemetry.get("record_payload"):
            try:
                self.history_service.log_attempt(telemetry["record_payload"])
                self.status_bar.showMessage(
                    f"Logged to SQLite: {telemetry['record_payload']['authentication_status']}"
                )
            except Exception as exc:
                self.status_bar.showMessage(f"SQLite log error: {exc}")

    def _manual_log_current(self) -> None:
        live: LiveDetectionPage = self.pages["live"]  # type: ignore
        t = live.get_last_telemetry()
        state = t.get("state")
        if state not in ("LIVE", "SPOOF", "UNCERTAIN"):
            return
        payload = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "predicted_result": state,
            "confidence": float(t.get("confidence", 0.0)),
            "live_prob": float(t.get("live_prob", 0.0)),
            "spoof_prob": float(t.get("spoof_prob", 0.0)),
            "model_name": str(t.get("model_display_name", "Unknown")),
            "checkpoint_name": str(t.get("checkpoint_name", "")),
            "authentication_status": str(t.get("auth_status", state)),
            "processing_time_ms": float(t.get("inference_latency_ms", 0.0)),
            "details": {
                "manual_log": True,
                "raw_live_prob": t.get("raw_live_prob", 0.0),
                "raw_spoof_prob": t.get("raw_spoof_prob", 0.0),
                "blur_score": t.get("blur_score", 0.0),
                "brightness_score": t.get("brightness_score", 0.0),
            },
        }
        self.history_service.log_attempt(payload)
        self.status_bar.showMessage(f"Manually saved {state} record to SQLite history.")

    def _capture_opt_in_snapshot(self) -> None:
        if self.camera_worker is None or not self.camera_worker.isRunning():
            return
        _, ann_frame = self.camera_worker.get_latest_frames()
        if ann_frame is None:
            return

        confirm = QMessageBox.question(
            self,
            "Opt-In Snapshot Capture",
            "By default, no webcam images are saved.\n"
            "Do you explicitly authorize saving this snapshot image locally?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return

        default_name = f"fas_capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Authorized Snapshot",
            default_name,
            "PNG Images (*.png);;JPEG Images (*.jpg)",
        )
        if save_path:
            cv2.imwrite(save_path, ann_frame)
            self.status_bar.showMessage(f"Snapshot saved to {save_path}")

    def _reset_live_state(self) -> None:
        if self.camera_worker is not None and self.camera_worker.isRunning():
            self.camera_worker.request_reset()
        live: LiveDetectionPage = self.pages["live"]  # type: ignore
        live.reset_telemetry_display()
        self.status_bar.showMessage("Temporal smoothing and authentication state reset.")

    def _on_debug_overlay_toggled(self, enabled: bool) -> None:
        cur = self.settings_service.get_all()
        cur["show_debug_overlay"] = bool(enabled)
        self.settings_service.save(cur)
        if self.camera_worker is not None and self.camera_worker.isRunning():
            self.camera_worker.update_runtime_options(show_debug_overlay=enabled)

    def _refresh_dashboard_page(self) -> None:
        dash: DashboardPage = self.pages["dashboard"]  # type: ignore
        spec = self.model_service.get_active_spec()
        is_loaded = self.model_service.is_loaded
        device_str = str(self.model_service.predictor.device).upper() if self.model_service.predictor else "N/A"
        th_txt = (
            f"Live >= {1.0 - spec.thresholds['threshold_live']:.3f} "
            f"(Spoof <= {spec.thresholds['threshold_live']:.3f}) | "
            f"Spoof >= {spec.thresholds['threshold_spoof']:.3f}"
            if spec
            else "-"
        )
        dash.update_system_status(
            model_name=spec.display_name if spec else "None",
            checkpoint_name=spec.checkpoint_path.name if spec else "None",
            device=device_str,
            camera_status=self._camera_status_text,
            thresholds_text=th_txt,
            is_loaded=is_loaded,
        )
        summary = self.statistics_service.get_summary("all")
        recent = self.history_service.get_records(sort_desc=True, limit=8)
        dash.refresh_data(summary, recent)

    def _refresh_history_page(self) -> None:
        hist: HistoryPage = self.pages["history"]  # type: ignore
        filters = hist.get_query_filters()
        records = self.history_service.get_records(
            result_filter=filters["result_filter"],
            date_prefix=filters["date_prefix"],
            sort_desc=filters["sort_desc"],
        )
        hist.set_records(records)

    def _clear_history(self) -> None:
        deleted = self.history_service.clear_history()
        self._refresh_history_page()
        self._refresh_dashboard_page()
        self._refresh_statistics_page()
        self.status_bar.showMessage(f"Cleared {deleted} record(s) from SQLite history.")

    def _export_history_csv(self, csv_path: str, records: list) -> None:
        try:
            count = self.history_service.export_csv(csv_path, records=records)
            QMessageBox.information(
                self,
                "Export Complete",
                f"Exported {count} record(s) to:\n{csv_path}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Failed to export CSV: {exc}")

    def _refresh_statistics_page(self) -> None:
        stats: StatisticsPage = self.pages["statistics"]  # type: ignore
        period = stats.get_selected_period()
        summary = self.statistics_service.get_summary(period)
        stats.update_summary(summary)

    def _refresh_model_ui(self) -> None:
        specs = self.model_service.refresh_specs()
        benchmark = self.model_service.get_benchmark_summary()
        minfo: ModelInfoPage = self.pages["model_info"]  # type: ignore
        minfo.update_state(
            specs=specs,
            active_model_type=self.model_service.active_model_type,
            is_loaded=self.model_service.is_loaded,
            load_error=self.model_service.load_error,
            benchmark=benchmark,
        )
        live: LiveDetectionPage = self.pages["live"]  # type: ignore
        live.populate_models(specs, self.model_service.active_model_type)

        spec = self.model_service.get_active_spec()
        self.lbl_sidebar_model.setText(
            f"Active Model:\n{spec.display_name}" if (spec and self.model_service.is_loaded) else "Active Model:\nNOT LOADED"
        )

    def _refresh_settings_page(self) -> None:
        sett: SettingsPage = self.pages["settings"]  # type: ignore
        sett.populate(
            self.settings_service.get_all(),
            self.available_cameras,
            self.model_service.get_specs(),
        )

    def _apply_new_settings(self, new_settings: Dict[str, Any]) -> None:
        prev = self.settings_service.get_all()
        saved = self.settings_service.save(new_settings)

        # 1. Theme update
        if saved["theme"] != prev["theme"]:
            self._apply_theme(saved["theme"])

        # 2. History DB path update
        if saved["history_dir"] != prev["history_dir"]:
            self.history_service.set_db_path(self.settings_service.get_db_path())

        # 3. Model update if changed
        if saved["model_type"] != self.model_service.active_model_type:
            self.switch_model(saved["model_type"])

        # 4. Runtime camera options / restart if camera index or resolution changed while running
        if self.camera_worker is not None and self.camera_worker.isRunning():
            cam_changed = (
                saved["camera_index"] != prev["camera_index"]
                or saved["camera_width"] != prev["camera_width"]
                or saved["camera_height"] != prev["camera_height"]
            )
            if cam_changed:
                self.stop_camera()
                QTimer.singleShot(150, lambda: self.start_camera(saved["camera_index"]))
            else:
                self.camera_worker.update_runtime_options(
                    min_stable_frames=saved["min_stable_frames"],
                    show_fps=saved["show_fps"],
                )

        self._sync_all_views()
        self.status_bar.showMessage("Settings saved successfully.")
        QMessageBox.information(self, "Settings Saved", "Configuration saved and applied.")

    def _restore_default_settings(self) -> None:
        restored = self.settings_service.restore_defaults()
        target_model = self.model_service.get_preferred_model_type(restored["model_type"])
        if target_model and target_model != restored["model_type"]:
            restored["model_type"] = target_model
            self.settings_service.save(restored)
        self._apply_theme(restored["theme"])
        self.history_service.set_db_path(self.settings_service.get_db_path())
        if target_model:
            self.switch_model(target_model)
        self._sync_all_views()
        self.status_bar.showMessage("Restored default settings.")

    def _sync_all_views(self) -> None:
        self._refresh_camera_lists()
        self._refresh_model_ui()
        self._refresh_dashboard_page()
        self._refresh_history_page()
        self._refresh_statistics_page()
        self._refresh_settings_page()

    def closeEvent(self, event: QCloseEvent) -> None:
        """Ensures camera hardware and background worker threads are released cleanly on exit."""
        self.stop_camera()
        event.accept()
