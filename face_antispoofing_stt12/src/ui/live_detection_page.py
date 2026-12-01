"""
Page 2: Live Detection
Real-time Webcam Capture, Face Detection, Quality Gate, Anti-Spoofing Inference,
Probability Bars, and Multi-Frame Liveness Authentication Display.
"""

from typing import Any, Dict, List, Tuple
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.inference import InferenceState
from .theme import get_palette
from .widgets import CameraViewport, StatusBadge, make_key_value_row, make_page_header


class LiveDetectionPage(QWidget):
    """Main real-time inference and liveness authentication workspace."""

    start_camera_clicked = Signal(int)
    start_video_clicked = Signal(str)
    stop_camera_clicked = Signal()
    capture_clicked = Signal()
    reset_clicked = Signal()
    scan_cameras_clicked = Signal()
    model_selected = Signal(str)
    debug_overlay_toggled = Signal(bool)
    manual_log_clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._theme = "dark"
        self._camera_running = False
        self._last_telemetry: Dict[str, Any] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        root.addWidget(
            make_page_header(
                "Live Detection",
                "Real-time Face Detection, Quality Verification, Anti-Spoofing Inference, and Liveness Authentication.",
            )
        )

        # Controls Toolbar Card (2 responsive rows to prevent dropdown/checkbox overlap)
        toolbar = QFrame()
        toolbar.setObjectName("Card")
        tb_root = QVBoxLayout(toolbar)
        tb_root.setContentsMargins(14, 10, 14, 10)
        tb_root.setSpacing(8)

        row1 = QHBoxLayout()
        row1.setSpacing(10)
        row1.addWidget(QLabel("Camera:"))
        self.combo_camera = QComboBox()
        self.combo_camera.setMinimumWidth(180)
        row1.addWidget(self.combo_camera)

        self.btn_scan = QPushButton("Scan")
        self.btn_scan.setToolTip("Scan connected webcams")
        self.btn_scan.clicked.connect(self.scan_cameras_clicked.emit)
        row1.addWidget(self.btn_scan)

        row1.addSpacing(8)
        row1.addWidget(QLabel("Model:"))
        self.combo_model = QComboBox()
        self.combo_model.setMinimumWidth(260)
        self.combo_model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.combo_model.currentIndexChanged.connect(self._on_model_combo_changed)
        row1.addWidget(self.combo_model)

        row1.addStretch()
        self.chk_debug = QCheckBox("Debug HUD")
        self.chk_debug.toggled.connect(self.debug_overlay_toggled.emit)
        row1.addWidget(self.chk_debug)

        row2 = QHBoxLayout()
        row2.setSpacing(10)
        self.btn_start = QPushButton("Start Camera")
        self.btn_start.setObjectName("SuccessButton")
        self.btn_start.clicked.connect(self._emit_start)
        row2.addWidget(self.btn_start)

        self.btn_stop = QPushButton("Stop Camera")
        self.btn_stop.setObjectName("DangerButton")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_camera_clicked.emit)
        row2.addWidget(self.btn_stop)

        self.btn_test_video = QPushButton("Test Video...")
        self.btn_test_video.setToolTip("Test anti-spoofing inference on an offline video file (.mp4, .mov, .avi)")
        self.btn_test_video.clicked.connect(self._on_test_video_clicked)
        row2.addWidget(self.btn_test_video)

        self.btn_capture = QPushButton("Capture (Opt-in)")
        self.btn_capture.setEnabled(False)
        self.btn_capture.setToolTip("Save current frame only when explicitly requested by user")
        self.btn_capture.clicked.connect(self.capture_clicked.emit)
        row2.addWidget(self.btn_capture)

        self.btn_reset = QPushButton("Reset")
        self.btn_reset.setEnabled(False)
        self.btn_reset.clicked.connect(self.reset_clicked.emit)
        row2.addWidget(self.btn_reset)
        row2.addStretch()

        tb_root.addLayout(row1)
        tb_root.addLayout(row2)

        root.addWidget(toolbar)

        # Main Content Split: Camera (Left) + Telemetry & Decision Panel (Right)
        body = QHBoxLayout()
        body.setSpacing(16)

        # Left Video Container
        cam_card = QFrame()
        cam_card.setObjectName("Card")
        cam_layout = QVBoxLayout(cam_card)
        cam_layout.setContentsMargins(14, 14, 14, 14)
        cam_layout.setSpacing(10)

        cam_top = QHBoxLayout()
        self.lbl_cam_status = QLabel("Camera Status: Stopped")
        self.lbl_cam_status.setObjectName("MutedLabel")
        self.lbl_fps_res = QLabel("FPS: 0.0 | Resolution: -")
        self.lbl_fps_res.setObjectName("MutedLabel")
        cam_top.addWidget(self.lbl_cam_status)
        cam_top.addStretch()
        cam_top.addWidget(self.lbl_fps_res)
        cam_layout.addLayout(cam_top)

        self.viewport = CameraViewport()
        cam_layout.addWidget(self.viewport, 1)

        # Authentication Banner below camera
        self.auth_banner = QFrame()
        self.auth_banner.setObjectName("SubCard")
        auth_layout = QHBoxLayout(self.auth_banner)
        auth_layout.setContentsMargins(14, 10, 14, 10)
        auth_layout.setSpacing(12)

        self.badge_auth = StatusBadge("WAITING FOR FACE", "neutral")
        self.badge_auth.setMinimumWidth(290)
        self.lbl_auth_detail = QLabel(
            "Pipeline: Webcam -> Face Detection -> Quality Check -> Model -> Temporal Validation -> Decision"
        )
        self.lbl_auth_detail.setObjectName("MutedLabel")
        self.lbl_auth_detail.setWordWrap(True)

        self.btn_log_now = QPushButton("Log Result")
        self.btn_log_now.setEnabled(False)
        self.btn_log_now.setToolTip("Manually record current settled decision into SQLite history")
        self.btn_log_now.clicked.connect(self.manual_log_clicked.emit)

        auth_layout.addWidget(self.badge_auth)
        auth_layout.addWidget(self.lbl_auth_detail, 1)
        auth_layout.addWidget(self.btn_log_now)
        cam_layout.addWidget(self.auth_banner)

        body.addWidget(cam_card, 3)

        # Right Telemetry Panel
        right_col = QVBoxLayout()
        right_col.setSpacing(12)

        # 1. Liveness State & Probabilities Card
        prob_card = QFrame()
        prob_card.setObjectName("Card")
        prob_layout = QVBoxLayout(prob_card)
        prob_layout.setContentsMargins(16, 14, 16, 14)
        prob_layout.setSpacing(8)

        lbl_pred_hdr = QLabel("Liveness & Model Output")
        lbl_pred_hdr.setObjectName("SectionTitle")
        prob_layout.addWidget(lbl_pred_hdr)

        self.badge_state = StatusBadge("NO FACE", "neutral")
        prob_layout.addWidget(self.badge_state)

        # LIVE Probability Bar
        live_hdr = QHBoxLayout()
        live_hdr.addWidget(QLabel("LIVE Probability (Smoothed)"))
        live_hdr.addStretch()
        self.lbl_live_pct = QLabel("0.0%")
        self.lbl_live_pct.setStyleSheet("font-weight: 700;")
        live_hdr.addWidget(self.lbl_live_pct)
        prob_layout.addLayout(live_hdr)

        self.bar_live = QProgressBar()
        self.bar_live.setObjectName("LiveBar")
        self.bar_live.setRange(0, 100)
        self.bar_live.setValue(0)
        prob_layout.addWidget(self.bar_live)

        # SPOOF Probability Bar
        spoof_hdr = QHBoxLayout()
        spoof_hdr.addWidget(QLabel("SPOOF Probability (Smoothed)"))
        spoof_hdr.addStretch()
        self.lbl_spoof_pct = QLabel("0.0%")
        self.lbl_spoof_pct.setStyleSheet("font-weight: 700;")
        spoof_hdr.addWidget(self.lbl_spoof_pct)
        prob_layout.addLayout(spoof_hdr)

        self.bar_spoof = QProgressBar()
        self.bar_spoof.setObjectName("SpoofBar")
        self.bar_spoof.setRange(0, 100)
        self.bar_spoof.setValue(0)
        prob_layout.addWidget(self.bar_spoof)

        # Temporal Validation Bar
        stab_hdr = QHBoxLayout()
        stab_hdr.addWidget(QLabel("Temporal Validation"))
        stab_hdr.addStretch()
        self.lbl_stab_cnt = QLabel("0 / 4 frames")
        stab_hdr.addWidget(self.lbl_stab_cnt)
        prob_layout.addLayout(stab_hdr)

        self.bar_stability = QProgressBar()
        self.bar_stability.setObjectName("StabilityBar")
        self.bar_stability.setRange(0, 100)
        self.bar_stability.setValue(0)
        prob_layout.addWidget(self.bar_stability)

        prob_layout.addSpacing(4)
        self.lbl_pred_class = QLabel("NO FACE")
        self.lbl_confidence = QLabel("0.0%")
        self.lbl_raw_probs = QLabel("0.0% / 0.0%")
        self.lbl_model_used = QLabel("-")
        self.lbl_latency = QLabel("0.0 ms")
        self.lbl_thresholds = QLabel("-")

        prob_layout.addLayout(make_key_value_row("Predicted Class:", self.lbl_pred_class))
        prob_layout.addLayout(make_key_value_row("Confidence Score:", self.lbl_confidence))
        prob_layout.addLayout(make_key_value_row("Raw Softmax (L / S):", self.lbl_raw_probs))
        prob_layout.addLayout(make_key_value_row("Active Model:", self.lbl_model_used))
        prob_layout.addLayout(make_key_value_row("Inference Time:", self.lbl_latency))
        prob_layout.addLayout(make_key_value_row("Calibrated Thresholds:", self.lbl_thresholds))

        lbl_cal_note = QLabel(
            "Note: Confidence reflects uncalibrated Softmax + temporal smoothing output, "
            "not overall system accuracy."
        )
        lbl_cal_note.setObjectName("MutedLabel")
        lbl_cal_note.setWordWrap(True)
        prob_layout.addWidget(lbl_cal_note)

        right_col.addWidget(prob_card)

        # 2. Face Detection & Quality Card
        qual_card = QFrame()
        qual_card.setObjectName("Card")
        qual_layout = QVBoxLayout(qual_card)
        qual_layout.setContentsMargins(16, 14, 16, 14)
        qual_layout.setSpacing(6)

        lbl_qual_hdr = QLabel("Face Detection & Quality Gate")
        lbl_qual_hdr.setObjectName("SectionTitle")
        qual_layout.addWidget(lbl_qual_hdr)

        self.lbl_det_backend = QLabel("-")
        self.lbl_det_conf = QLabel("0.0%")
        self.lbl_face_size = QLabel("0 x 0 px")
        self.lbl_blur = QLabel("0.0")
        self.lbl_bright = QLabel("0 / 255")
        self.lbl_quality_msg = QLabel("Waiting for camera")
        self.lbl_quality_msg.setObjectName("MutedLabel")
        self.lbl_quality_msg.setWordWrap(True)

        qual_layout.addLayout(make_key_value_row("Detector Backend:", self.lbl_det_backend))
        qual_layout.addLayout(make_key_value_row("Detection Confidence:", self.lbl_det_conf))
        qual_layout.addLayout(make_key_value_row("Face BBox Size:", self.lbl_face_size))
        qual_layout.addLayout(make_key_value_row("Sharpness (Laplacian):", self.lbl_blur))
        qual_layout.addLayout(make_key_value_row("Brightness Mean:", self.lbl_bright))
        qual_layout.addWidget(self.lbl_quality_msg)

        right_col.addWidget(qual_card)
        right_col.addStretch()

        body.addLayout(right_col, 2)
        root.addLayout(body, 1)

    def _emit_start(self) -> None:
        cam_idx = self.combo_camera.currentData()
        if cam_idx is None:
            cam_idx = 0
        self.start_camera_clicked.emit(int(cam_idx))

    def _on_test_video_clicked(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video File for Liveness Testing",
            "",
            "Video Files (*.mp4 *.mov *.avi *.mkv *.webm);;All Files (*)",
        )
        if file_path:
            self.start_video_clicked.emit(file_path)

    def _on_model_combo_changed(self, idx: int) -> None:
        if idx < 0:
            return
        m_type = self.combo_model.itemData(idx)
        if m_type:
            self.model_selected.emit(str(m_type))

    def populate_cameras(self, cameras: List[Tuple[int, str]], selected_index: int) -> None:
        self.combo_camera.blockSignals(True)
        self.combo_camera.clear()
        sel_pos = 0
        for pos, (idx, label) in enumerate(cameras):
            self.combo_camera.addItem(label, idx)
            if idx == selected_index:
                sel_pos = pos
        self.combo_camera.setCurrentIndex(sel_pos)
        self.combo_camera.blockSignals(False)

    def populate_models(self, specs: Dict[str, Any], active_model_type: str | None) -> None:
        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        sel_pos = -1
        for m_type, spec in specs.items():
            label = spec.display_name
            if not spec.checkpoint_valid:
                label += " (Checkpoint Missing)"
            self.combo_model.addItem(label, m_type)
            idx = self.combo_model.count() - 1
            model_item = self.combo_model.model().item(idx)
            if model_item is not None and not spec.checkpoint_valid:
                model_item.setEnabled(False)
            if active_model_type == m_type and spec.checkpoint_valid:
                sel_pos = idx
        if sel_pos >= 0:
            self.combo_model.setCurrentIndex(sel_pos)
        self.combo_model.blockSignals(False)

    def set_camera_running(self, running: bool, status_text: str = "") -> None:
        self._camera_running = running
        self.btn_start.setEnabled(not running)
        self.btn_test_video.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        self.btn_capture.setEnabled(running)
        self.btn_reset.setEnabled(running)
        self.btn_scan.setEnabled(not running)
        self.combo_camera.setEnabled(not running)
        if status_text:
            self.lbl_cam_status.setText(f"Input Status: {status_text}")
        if not running:
            self.viewport.clear_frame()
            self.reset_telemetry_display()

    def set_debug_checked(self, enabled: bool) -> None:
        self.chk_debug.blockSignals(True)
        self.chk_debug.setChecked(enabled)
        self.chk_debug.blockSignals(False)

    def reset_telemetry_display(self) -> None:
        self.badge_state.set_status("NO FACE", "neutral", self._theme)
        self.badge_auth.set_status("WAITING FOR FACE", "neutral", self._theme)
        self.lbl_auth_detail.setText("Camera stopped or reset. No active face.")
        self.bar_live.setValue(0)
        self.bar_spoof.setValue(0)
        self.bar_stability.setValue(0)
        self.lbl_live_pct.setText("0.0%")
        self.lbl_spoof_pct.setText("0.0%")
        self.lbl_stab_cnt.setText("0 / 4 frames")
        self.lbl_pred_class.setText("NO FACE")
        self.lbl_confidence.setText("0.0%")
        self.lbl_raw_probs.setText("0.0% / 0.0%")
        self.lbl_latency.setText("0.0 ms")
        self.lbl_det_conf.setText("0.0%")
        self.lbl_face_size.setText("0 x 0 px")
        self.lbl_blur.setText("0.0")
        self.lbl_bright.setText("0 / 255")
        self.lbl_quality_msg.setText("Waiting for valid face")
        self.lbl_fps_res.setText("FPS: 0.0 | Resolution: -")
        self.btn_log_now.setEnabled(False)

    def on_frame_received(self, qimage: QImage, telemetry: Dict[str, Any]) -> None:
        self._last_telemetry = telemetry
        self.viewport.set_frame(qimage)

        fps = float(telemetry.get("fps", 0.0))
        res_str = telemetry.get("resolution", "-")
        self.lbl_fps_res.setText(f"FPS: {fps:.1f} | Resolution: {res_str}")

        state = telemetry.get("state", InferenceState.NO_FACE)
        level_map = {
            InferenceState.LIVE: "live",
            InferenceState.SPOOF: "spoof",
            InferenceState.UNCERTAIN: "uncertain",
            InferenceState.PROCESSING: "processing",
            InferenceState.FACE_DETECTED: "neutral",
            InferenceState.FACE_QUALITY_LOW: "warning",
            InferenceState.MULTIPLE_FACES: "warning",
            InferenceState.NO_FACE: "neutral",
        }
        self.badge_state.set_status(state, level_map.get(state, "neutral"), self._theme)

        auth_status = telemetry.get("auth_status", "WAITING FOR FACE")
        badge_level = telemetry.get("badge_level", "neutral")
        self.badge_auth.set_status(auth_status, badge_level, self._theme)
        self.lbl_auth_detail.setText(telemetry.get("detail_message", ""))

        live_p = float(telemetry.get("live_prob", 0.0)) * 100.0
        spoof_p = float(telemetry.get("spoof_prob", 0.0)) * 100.0
        raw_l = float(telemetry.get("raw_live_prob", 0.0)) * 100.0
        raw_s = float(telemetry.get("raw_spoof_prob", 0.0)) * 100.0
        conf = float(telemetry.get("confidence", 0.0)) * 100.0

        self.bar_live.setValue(int(round(live_p)))
        self.bar_spoof.setValue(int(round(spoof_p)))
        self.lbl_live_pct.setText(f"{live_p:.1f}%")
        self.lbl_spoof_pct.setText(f"{spoof_p:.1f}%")

        prog = int(telemetry.get("progress_frames", 0))
        req = max(1, int(telemetry.get("required_frames", 4)))
        self.bar_stability.setValue(int(min(100, round(prog / req * 100.0))))
        self.lbl_stab_cnt.setText(f"{prog} / {req} frames")

        # Never claim LIVE/SPOOF predicted class when no valid face or low quality
        if state in (InferenceState.NO_FACE, InferenceState.FACE_QUALITY_LOW, InferenceState.MULTIPLE_FACES):
            self.lbl_pred_class.setText(state)
            self.lbl_confidence.setText("N/A (No valid inference)")
        else:
            self.lbl_pred_class.setText(str(telemetry.get("label_name", state)))
            self.lbl_confidence.setText(f"{conf:.1f}%")

        self.lbl_raw_probs.setText(f"{raw_l:.1f}% / {raw_s:.1f}%")
        self.lbl_model_used.setText(str(telemetry.get("model_display_name", "-")))
        self.lbl_latency.setText(f"{float(telemetry.get('inference_latency_ms', 0.0)):.2f} ms")
        self.lbl_thresholds.setText(
            f"Live >= {telemetry.get('threshold_live', 0):.3f} | Spoof >= {telemetry.get('threshold_spoof', 0):.3f}"
        )

        self.lbl_det_backend.setText(str(telemetry.get("detector_backend", "-")).upper())
        self.lbl_det_conf.setText(f"{float(telemetry.get('detection_confidence', 0.0)) * 100:.1f}%")
        self.lbl_face_size.setText(f"{telemetry.get('face_width', 0)} x {telemetry.get('face_height', 0)} px")
        self.lbl_blur.setText(f"{float(telemetry.get('blur_score', 0.0)):.1f}")
        self.lbl_bright.setText(f"{float(telemetry.get('brightness_score', 0.0)):.0f} / 255")
        self.lbl_quality_msg.setText(str(telemetry.get("quality_reason", "")))

        self.btn_log_now.setEnabled(state in (InferenceState.LIVE, InferenceState.SPOOF, InferenceState.UNCERTAIN))

    def get_last_telemetry(self) -> Dict[str, Any]:
        return dict(self._last_telemetry)

    def set_theme(self, theme_name: str) -> None:
        self._theme = theme_name
