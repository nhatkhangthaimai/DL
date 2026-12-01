"""
Page 6: Settings
Configurable Camera, Model, Resolution, FPS display, Theme (Dark/Light),
History directory, and Temporal validation frames, with controlled read-only calibrated thresholds.
"""

from typing import Any, Dict, List, Tuple
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from src.services.settings_service import RESOLUTION_OPTIONS
from .widgets import make_page_header


class SettingsPage(QWidget):
    """Application settings page with validation, persistence, and restore defaults."""

    settings_saved = Signal(dict)
    restore_defaults_requested = Signal()
    scan_cameras_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._specs: Dict[str, Any] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        root = QVBoxLayout(container)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(16)

        root.addWidget(
            make_page_header(
                "Settings",
                "Configure camera device, active model, resolution, UI theme, local history path, and temporal stability.",
            )
        )

        # Card 1: Camera & Inference Preferences
        gen_card = QFrame()
        gen_card.setObjectName("Card")
        form = QFormLayout(gen_card)
        form.setContentsMargins(20, 18, 20, 18)
        form.setSpacing(14)

        cam_row = QHBoxLayout()
        self.combo_camera = QComboBox()
        btn_scan = QPushButton("Scan Cameras")
        btn_scan.clicked.connect(self.scan_cameras_requested.emit)
        cam_row.addWidget(self.combo_camera, 1)
        cam_row.addWidget(btn_scan)
        form.addRow("Default Camera:", cam_row)

        self.combo_resolution = QComboBox()
        for label, w, h in RESOLUTION_OPTIONS:
            self.combo_resolution.addItem(label, (w, h))
        form.addRow("Webcam Resolution:", self.combo_resolution)

        self.combo_model = QComboBox()
        self.combo_model.currentIndexChanged.connect(self._update_threshold_display)
        form.addRow("Active AI Model:", self.combo_model)

        self.chk_show_fps = QCheckBox("Display real-time FPS counter on camera viewport")
        form.addRow("FPS Overlay:", self.chk_show_fps)

        self.combo_theme = QComboBox()
        self.combo_theme.addItem("Dark (Modern AI Dashboard)", "dark")
        self.combo_theme.addItem("Light (Clean Studio)", "light")
        form.addRow("Interface Theme:", self.combo_theme)

        dir_row = QHBoxLayout()
        self.input_history_dir = QLineEdit()
        btn_browse = QPushButton("Browse...")
        btn_browse.clicked.connect(self._browse_dir)
        dir_row.addWidget(self.input_history_dir, 1)
        dir_row.addWidget(btn_browse)
        form.addRow("History Storage Folder:", dir_row)

        self.spin_stable_frames = QSpinBox()
        self.spin_stable_frames.setRange(2, 20)
        self.spin_stable_frames.setSuffix(" frames")
        self.spin_stable_frames.setToolTip("Minimum consecutive frames required before granting Liveness Authentication")
        form.addRow("Temporal Stabilization Frames:", self.spin_stable_frames)

        root.addWidget(gen_card)

        # Card 2: Controlled Calibrated Thresholds (Read-only)
        th_card = QFrame()
        th_card.setObjectName("Card")
        th_layout = QVBoxLayout(th_card)
        th_layout.setContentsMargins(20, 16, 20, 16)
        th_layout.setSpacing(8)

        th_title = QLabel("Calibrated Decision Thresholds (Controlled / Read-Only)")
        th_title.setObjectName("SectionTitle")
        th_layout.addWidget(th_title)

        th_desc = QLabel(
            "Threshold values are calibrated on the validation split in configs/config.yaml and locked here "
            "to prevent arbitrary threshold tuning that could invalidate security guarantees."
        )
        th_desc.setObjectName("MutedLabel")
        th_desc.setWordWrap(True)
        th_layout.addWidget(th_desc)

        self.lbl_thresholds_ro = QLabel("-")
        self.lbl_thresholds_ro.setStyleSheet("font-weight: 600;")
        th_layout.addWidget(self.lbl_thresholds_ro)
        root.addWidget(th_card)

        # Action Buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_restore = QPushButton("Restore Defaults")
        self.btn_restore.clicked.connect(self._on_restore_clicked)
        self.btn_save = QPushButton("Save Settings")
        self.btn_save.setObjectName("PrimaryButton")
        self.btn_save.clicked.connect(self._on_save_clicked)
        btn_row.addWidget(self.btn_restore)
        btn_row.addWidget(self.btn_save)
        root.addLayout(btn_row)
        root.addStretch()

        scroll.setWidget(container)
        outer.addWidget(scroll)

    def populate(
        self,
        settings: Dict[str, Any],
        cameras: List[Tuple[int, str]],
        specs: Dict[str, Any],
    ) -> None:
        self._specs = specs

        self.combo_camera.blockSignals(True)
        self.combo_camera.clear()
        sel_cam = 0
        for pos, (idx, label) in enumerate(cameras):
            self.combo_camera.addItem(label, idx)
            if idx == int(settings.get("camera_index", 0)):
                sel_cam = pos
        self.combo_camera.setCurrentIndex(sel_cam)
        self.combo_camera.blockSignals(False)

        req_w = int(settings.get("camera_width", 1280))
        req_h = int(settings.get("camera_height", 720))
        res_idx = 1
        for i in range(self.combo_resolution.count()):
            if self.combo_resolution.itemData(i) == (req_w, req_h):
                res_idx = i
                break
        self.combo_resolution.setCurrentIndex(res_idx)

        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        sel_m = -1
        target_m = str(settings.get("model_type", "fusion")).lower()
        for m_type, spec in specs.items():
            label = spec.display_name + ("" if spec.checkpoint_valid else " (Checkpoint Missing)")
            self.combo_model.addItem(label, m_type)
            idx = self.combo_model.count() - 1
            item = self.combo_model.model().item(idx)
            if item is not None and not spec.checkpoint_valid:
                item.setEnabled(False)
            if m_type == target_m and spec.checkpoint_valid:
                sel_m = idx
        if sel_m >= 0:
            self.combo_model.setCurrentIndex(sel_m)
        self.combo_model.blockSignals(False)

        self.chk_show_fps.setChecked(bool(settings.get("show_fps", True)))

        theme_val = str(settings.get("theme", "dark")).lower()
        self.combo_theme.setCurrentIndex(1 if theme_val == "light" else 0)

        self.input_history_dir.setText(str(settings.get("history_dir", "data")))
        self.spin_stable_frames.setValue(int(settings.get("min_stable_frames", 4)))
        self._update_threshold_display()

    def _update_threshold_display(self) -> None:
        m_type = self.combo_model.currentData()
        if m_type and m_type in self._specs:
            th = self._specs[m_type].thresholds
            self.lbl_thresholds_ro.setText(
                f"Model: {self._specs[m_type].display_name} | "
                f"LIVE >= {1.0 - th['threshold_live']:.3f} (Spoof <= {th['threshold_live']:.3f}) | "
                f"SPOOF >= {th['threshold_spoof']:.3f} | "
                f"Nominal: {th['threshold_nominal']:.2f}"
            )
        else:
            self.lbl_thresholds_ro.setText("No valid model selected.")

    def _browse_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Select Local SQLite History Folder",
            self.input_history_dir.text().strip() or ".",
        )
        if chosen:
            self.input_history_dir.setText(chosen)

    def _on_save_clicked(self) -> None:
        res = self.combo_resolution.currentData() or (1280, 720)
        m_type = self.combo_model.currentData() or "fusion"
        payload = {
            "camera_index": int(self.combo_camera.currentData() if self.combo_camera.currentData() is not None else 0),
            "camera_width": int(res[0]),
            "camera_height": int(res[1]),
            "model_type": str(m_type),
            "show_fps": self.chk_show_fps.isChecked(),
            "theme": str(self.combo_theme.currentData() or "dark"),
            "history_dir": self.input_history_dir.text().strip() or "data",
            "min_stable_frames": int(self.spin_stable_frames.value()),
            "temporal_window": max(int(self.spin_stable_frames.value()) + 3, 7),
        }
        self.settings_saved.emit(payload)

    def _on_restore_clicked(self) -> None:
        reply = QMessageBox.question(
            self,
            "Restore Default Settings",
            "Reset all desktop preferences back to their default values?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.restore_defaults_requested.emit()
