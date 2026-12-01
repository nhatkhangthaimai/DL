"""
Background Camera & AI Processing Worker (QThread)
Separates OpenCV video capture, Face Detection, Quality Verification,
Anti-Spoofing inference, and Liveness Authentication from the PySide6 UI thread.
"""

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from PySide6.QtCore import QMutex, QMutexLocker, QThread, Signal
from PySide6.QtGui import QImage

from src.face_detection import DetectedFace, FaceDetector, crop_face_with_margin
from src.inference import FaceAntiSpoofingPredictor, InferenceState
from src.utils import FPSCounter
from .authentication_service import AuthenticationService


STATE_BGR_COLORS = {
    InferenceState.LIVE: (60, 210, 80),           # Green
    InferenceState.SPOOF: (65, 65, 240),          # Red
    InferenceState.UNCERTAIN: (0, 200, 255),      # Amber / Yellow
    InferenceState.PROCESSING: (230, 175, 50),    # Cyan / Blue
    InferenceState.FACE_DETECTED: (185, 185, 185),# Neutral Gray
    InferenceState.FACE_QUALITY_LOW: (0, 145, 255),
    InferenceState.MULTIPLE_FACES: (0, 110, 255),
    InferenceState.NO_FACE: (140, 140, 140),
}


def enumerate_cameras(max_index: int = 4) -> List[Tuple[int, str]]:
    """
    Probes available local camera indices cleanly and releases each handle immediately.
    Always returns at least index 0 as a selectable fallback if probing finds none.
    """
    found: List[Tuple[int, str]] = []
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    for idx in range(max_index + 1):
        cap = None
        try:
            cap = cv2.VideoCapture(idx, backend)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                label = f"Camera {idx}" + (f" ({w}x{h})" if w > 0 and h > 0 else "")
                found.append((idx, label))
        except Exception:
            pass
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
    if not found:
        found.append((0, "Camera 0 (Default)"))
    return found


def process_frame_pipeline(
    frame_bgr: np.ndarray,
    detector: FaceDetector,
    predictor: Optional[FaceAntiSpoofingPredictor],
    auth_service: AuthenticationService,
    model_display_name: str,
    min_stable_frames: int,
    show_fps: bool = True,
    current_fps: float = 0.0,
    show_debug_overlay: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Executes the full real-time pipeline on one BGR frame:
    Frame -> Face Detection -> Quality Check -> Model Inference -> Authentication Decision.
    Returns (annotated_bgr_frame, telemetry_dict).
    """
    annotated = frame_bgr.copy()
    h, w = annotated.shape[:2]

    if predictor is None:
        cv2.putText(
            annotated,
            "MODEL NOT LOADED - Check Model Information",
            (20, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (60, 60, 240),
            2,
            cv2.LINE_AA,
        )
        return annotated, {
            "state": InferenceState.NO_FACE,
            "auth_status": "MODEL NOT LOADED",
            "badge_level": "danger",
            "detail_message": "No valid model checkpoint is loaded.",
            "live_prob": 0.0,
            "spoof_prob": 0.0,
            "raw_live_prob": 0.0,
            "raw_spoof_prob": 0.0,
            "confidence": 0.0,
            "label_name": "UNAVAILABLE",
            "model_type": "none",
            "model_display_name": "None",
            "checkpoint_name": "",
            "inference_latency_ms": 0.0,
            "detection_confidence": 0.0,
            "blur_score": 0.0,
            "brightness_score": 0.0,
            "face_width": 0,
            "face_height": 0,
            "landmarks_count": 0,
            "quality_passed": False,
            "quality_reason": "Model not loaded",
            "detector_backend": detector.active_backend,
            "threshold_live": 0.0,
            "threshold_spoof": 0.0,
            "history_length": 0,
            "required_frames": max(2, int(min_stable_frames)),
            "progress_frames": 0,
            "fps": current_fps,
            "resolution": f"{w}x{h}",
            "should_log": False,
            "record_payload": None,
        }

    faces = detector.detect_faces(frame_bgr, attendance_mode=True)
    valid_faces = [f for f in faces if f.is_valid]
    has_multi = detector.has_multiple_faces or len(valid_faces) > 1

    primary_face: Optional[DetectedFace] = None
    pred_res: Optional[Dict[str, Any]] = None

    if not faces or not valid_faces:
        # Draw filtered non-face warnings if detector returned invalid candidates
        for f in faces:
            if not f.is_valid:
                cv2.rectangle(annotated, (f.left, f.top), (f.right, f.bottom), (0, 165, 255), 2)
                cv2.putText(
                    annotated,
                    f"FILTERED: {f.reason[:24]}",
                    (f.left, max(f.top - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 165, 255),
                    1,
                    cv2.LINE_AA,
                )
        pred_res = predictor.handle_no_face()
        auth_res = auth_service.evaluate(pred_res, None, min_stable_frames, model_display_name)
    else:
        primary_face = valid_faces[0]
        if not getattr(primary_face, "quality_passed", True):
            pred_res = predictor.handle_face_quality_low(
                reason=primary_face.quality_reason,
                quality_metrics={
                    "blur_score": primary_face.blur_score,
                    "brightness_score": primary_face.brightness_score,
                },
            )
            expanded_box = (
                max(0, primary_face.left - int(primary_face.width * 0.15)),
                max(0, primary_face.top - int(primary_face.height * 0.15)),
                min(w, primary_face.right + int(primary_face.width * 0.15)),
                min(h, primary_face.bottom + int(primary_face.height * 0.15)),
            )
        else:
            cropped_bgr, expanded_box = crop_face_with_margin(
                frame_bgr,
                primary_face.bbox,
                margin_ratio=0.15,
                target_size=(224, 224),
            )
            if cropped_bgr is None or cropped_bgr.size == 0:
                pred_res = predictor.handle_face_quality_low("Face crop empty")
            else:
                cropped_rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
                pred_res = predictor.predict_face(
                    cropped_rgb,
                    detection_confidence=primary_face.confidence,
                    face_center=primary_face.center,
                    has_multiple_faces=has_multi,
                )

        auth_res = auth_service.evaluate(pred_res, primary_face, min_stable_frames, model_display_name)
        state = pred_res["state"]
        box_color = STATE_BGR_COLORS.get(state, (185, 185, 185))
        ex1, ey1, ex2, ey2 = expanded_box

        # Bounding box + corner brackets
        cv2.rectangle(annotated, (ex1, ey1), (ex2, ey2), box_color, 2)
        c_len = max(12, int((ex2 - ex1) * 0.16))
        for cx, cy, dx, dy in [
            (ex1, ey1, 1, 1),
            (ex2, ey1, -1, 1),
            (ex1, ey2, 1, -1),
            (ex2, ey2, -1, -1),
        ]:
            cv2.line(annotated, (cx, cy), (cx + dx * c_len, cy), box_color, 4)
            cv2.line(annotated, (cx, cy), (cx, cy + dy * c_len), box_color, 4)

        # Landmarks
        if primary_face.landmarks:
            for _, (lx, ly) in primary_face.landmarks.items():
                cv2.circle(annotated, (lx, ly), 3, (0, 235, 255), -1, cv2.LINE_AA)

        # Tag above bbox
        if state == InferenceState.LIVE:
            tag = f"LIVE {pred_res['live_prob'] * 100:.1f}%"
        elif state == InferenceState.SPOOF:
            tag = f"SPOOF {pred_res['spoof_prob'] * 100:.1f}%"
        elif state == InferenceState.PROCESSING:
            tag = f"PROCESSING ({auth_res['progress_frames']}/{auth_res['required_frames']})"
        else:
            tag = state

        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        tag_y = max(ey1 - 10, th + 12)
        cv2.rectangle(annotated, (ex1, tag_y - th - 8), (ex1 + tw + 14, tag_y + 4), box_color, -1)
        cv2.putText(
            annotated,
            tag,
            (ex1 + 7, tag_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # Optional subtle FPS / Debug overlay on video frame
    if show_fps:
        fps_text = f"{current_fps:.1f} FPS"
        cv2.rectangle(annotated, (12, 12), (124, 40), (15, 18, 24), -1)
        cv2.putText(annotated, fps_text, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 230, 180), 2, cv2.LINE_AA)

    if show_debug_overlay and pred_res is not None:
        lines = [
            f"Model: {predictor.model_type.upper()} | Det: {detector.active_backend.upper()}",
            f"State: {pred_res['state']} ({pred_res['history_length']}/{auth_res['required_frames']})",
            f"Raw L/S: {pred_res['raw_live_prob']*100:.1f}% / {pred_res['raw_spoof_prob']*100:.1f}%",
            f"Smooth L/S: {pred_res['live_prob']*100:.1f}% / {pred_res['spoof_prob']*100:.1f}%",
            f"Latency: {pred_res['inference_latency_ms']:.1f} ms",
        ]
        if primary_face:
            lines.append(f"Blur: {primary_face.blur_score:.1f} | Bright: {primary_face.brightness_score:.0f}")
        y0 = 52
        cv2.rectangle(annotated, (12, y0), (330, y0 + 22 * len(lines) + 12), (15, 18, 24), -1)
        for idx_l, line in enumerate(lines):
            cv2.putText(
                annotated,
                line,
                (20, y0 + 20 + idx_l * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (225, 230, 240),
                1,
                cv2.LINE_AA,
            )

    telemetry = {
        "state": pred_res["state"],
        "auth_status": auth_res["auth_status"],
        "badge_level": auth_res["badge_level"],
        "detail_message": auth_res["detail_message"],
        "live_prob": float(pred_res["live_prob"]),
        "spoof_prob": float(pred_res["spoof_prob"]),
        "raw_live_prob": float(pred_res["raw_live_prob"]),
        "raw_spoof_prob": float(pred_res["raw_spoof_prob"]),
        "confidence": float(pred_res["confidence"]),
        "label_name": pred_res["label_name"],
        "model_type": pred_res["model_type"],
        "model_display_name": model_display_name,
        "checkpoint_name": pred_res["checkpoint_name"],
        "inference_latency_ms": float(pred_res["inference_latency_ms"]),
        "detection_confidence": float(primary_face.confidence if primary_face else 0.0),
        "blur_score": float(primary_face.blur_score if primary_face else 0.0),
        "brightness_score": float(primary_face.brightness_score if primary_face else 0.0),
        "face_width": int(primary_face.width if primary_face else 0),
        "face_height": int(primary_face.height if primary_face else 0),
        "landmarks_count": int(len(primary_face.landmarks) if primary_face and primary_face.landmarks else 0),
        "quality_passed": bool(primary_face.quality_passed if primary_face else False),
        "quality_reason": primary_face.quality_reason if primary_face else "No face detected",
        "detector_backend": detector.active_backend,
        "threshold_live": float(pred_res["live_threshold"]),
        "threshold_spoof": float(pred_res["spoof_threshold"]),
        "history_length": int(pred_res["history_length"]),
        "required_frames": int(auth_res["required_frames"]),
        "progress_frames": int(auth_res["progress_frames"]),
        "fps": float(current_fps),
        "resolution": f"{w}x{h}",
        "should_log": bool(auth_res.get("should_log", False)),
        "record_payload": auth_res.get("record_payload"),
    }
    return annotated, telemetry


def bgr_to_qimage(frame_bgr: np.ndarray) -> QImage:
    """Converts a BGR numpy array to a thread-safe deep-copied QImage."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    return QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()


class CameraWorker(QThread):
    """Dedicated worker thread for real-time webcam capture and AI inference."""

    frame_ready = Signal(QImage, dict)
    camera_status_changed = Signal(str, str)  # (status_code, message)
    camera_error = Signal(str)

    def __init__(
        self,
        config: Dict[str, Any],
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        min_stable_frames: int = 4,
        show_fps: bool = True,
        show_debug_overlay: bool = False,
        video_path: Optional[str] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.config = config
        self.camera_index = int(camera_index)
        self.video_path = str(video_path) if video_path else None
        self.req_width = int(width)
        self.req_height = int(height)
        self.min_stable_frames = max(2, int(min_stable_frames))
        self.show_fps = bool(show_fps)
        self.show_debug_overlay = bool(show_debug_overlay)

        self._running = False
        self._mutex = QMutex()
        self._predictor: Optional[FaceAntiSpoofingPredictor] = None
        self._model_display_name: str = "None"
        self._auth_service = AuthenticationService(cooldown_seconds=8.0)
        self._latest_raw_frame: Optional[np.ndarray] = None
        self._latest_annotated_frame: Optional[np.ndarray] = None
        self._pending_reset = False

    def set_predictor(self, predictor: Optional[FaceAntiSpoofingPredictor], display_name: str) -> None:
        locker = QMutexLocker(self._mutex)
        self._predictor = predictor
        self._model_display_name = display_name
        if self._predictor is not None:
            self._predictor.reset()
        self._auth_service.reset()

    def update_runtime_options(
        self,
        min_stable_frames: Optional[int] = None,
        show_fps: Optional[bool] = None,
        show_debug_overlay: Optional[bool] = None,
    ) -> None:
        locker = QMutexLocker(self._mutex)
        if min_stable_frames is not None:
            self.min_stable_frames = max(2, int(min_stable_frames))
            if self._predictor is not None:
                self._predictor.min_stable_frames = self.min_stable_frames
                self._predictor.confirm_frames = self.min_stable_frames
        if show_fps is not None:
            self.show_fps = bool(show_fps)
        if show_debug_overlay is not None:
            self.show_debug_overlay = bool(show_debug_overlay)

    def request_reset(self) -> None:
        locker = QMutexLocker(self._mutex)
        self._pending_reset = True

    def get_latest_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        locker = QMutexLocker(self._mutex)
        raw = self._latest_raw_frame.copy() if self._latest_raw_frame is not None else None
        ann = self._latest_annotated_frame.copy() if self._latest_annotated_frame is not None else None
        return raw, ann

    def stop(self) -> None:
        self._running = False

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        if self.video_path:
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                cap.release()
                return None
            return cap

        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.camera_index, backend)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_height)
        return cap

    def run(self) -> None:
        self._running = True
        video_name = Path(self.video_path).name if self.video_path else None
        if video_name:
            self.camera_status_changed.emit("CONNECTING", f"Opening video: {video_name}...")
        else:
            self.camera_status_changed.emit("CONNECTING", f"Opening Camera {self.camera_index}...")

        cap = self._open_capture()
        if cap is None:
            self._running = False
            if self.video_path:
                msg = f"Cannot open video file: {self.video_path}"
            else:
                msg = (
                    f"Cannot open Camera {self.camera_index}. "
                    "Verify the webcam is connected and not used by another application."
                )
            self.camera_status_changed.emit("ERROR", msg)
            self.camera_error.emit(msg)
            return

        det_cfg = self.config.get("detector", {})
        detector = FaceDetector(
            backend=det_cfg.get("backend", "auto"),
            min_size=(int(det_cfg.get("min_face_size", 70)), int(det_cfg.get("min_face_size", 70))),
            min_confidence=float(det_cfg.get("min_confidence", 0.60)),
            min_blur_score=float(det_cfg.get("min_blur_score", 20.0)),
            min_brightness=float(det_cfg.get("min_brightness", 45.0)),
            max_brightness=float(det_cfg.get("max_brightness", 225.0)),
            smooth_boxes=bool(det_cfg.get("smooth_boxes", True)),
        )

        fps_counter = FPSCounter(avg_window=20)
        read_failures = 0
        had_frames = False
        video_interval_s = 0.0
        if self.video_path:
            raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            target_fps = min(60.0, max(15.0, raw_fps if raw_fps > 1.0 else 30.0))
            video_interval_s = 1.0 / target_fps
            self.camera_status_changed.emit(
                "ACTIVE",
                f"Playing Video: {video_name} ({detector.active_backend.upper()} detector)",
            )
        else:
            self.camera_status_changed.emit(
                "ACTIVE",
                f"Camera {self.camera_index} connected ({detector.active_backend.upper()} detector)",
            )

        try:
            while self._running:
                loop_t0 = time.perf_counter()
                ret, frame = cap.read()
                if not ret or frame is None or frame.size == 0:
                    if self.video_path and had_frames:
                        # Loop offline video seamlessly for continuous live evaluation
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, frame = cap.read()
                        if ret and frame is not None and frame.size > 0:
                            detector.reset()
                            with QMutexLocker(self._mutex):
                                if self._predictor is not None:
                                    self._predictor.reset()
                                self._auth_service.reset()
                        else:
                            read_failures += 1
                    else:
                        read_failures += 1

                if not ret or frame is None or frame.size == 0:
                    max_failures = 5 if self.video_path else 25
                    if read_failures >= max_failures:
                        err = (
                            f"Video playback ended unexpectedly or failed to read: {video_name}"
                            if self.video_path
                            else f"Camera {self.camera_index} disconnected or stopped delivering frames."
                        )
                        self.camera_status_changed.emit("DISCONNECTED", err)
                        self.camera_error.emit(err)
                        break
                    self.msleep(30)
                    continue

                had_frames = True
                read_failures = 0
                current_fps = fps_counter.tick()

                with QMutexLocker(self._mutex):
                    if self._pending_reset:
                        detector.reset()
                        if self._predictor is not None:
                            self._predictor.reset()
                        self._auth_service.reset()
                        self._pending_reset = False

                    predictor = self._predictor
                    model_name = self._model_display_name
                    min_stable = self.min_stable_frames
                    show_fps = self.show_fps
                    show_dbg = self.show_debug_overlay

                    annotated, telemetry = process_frame_pipeline(
                        frame_bgr=frame,
                        detector=detector,
                        predictor=predictor,
                        auth_service=self._auth_service,
                        model_display_name=model_name,
                        min_stable_frames=min_stable,
                        show_fps=show_fps,
                        current_fps=current_fps,
                        show_debug_overlay=show_dbg,
                    )
                    self._latest_raw_frame = frame.copy()
                    self._latest_annotated_frame = annotated.copy()

                qimg = bgr_to_qimage(annotated)
                self.frame_ready.emit(qimg, telemetry)
                if video_interval_s > 0.0 and self._running:
                    elapsed = time.perf_counter() - loop_t0
                    wait_ms = int((video_interval_s - elapsed) * 1000)
                    if wait_ms > 1:
                        self.msleep(wait_ms)
        finally:
            cap.release()
            detector.close()
            self._running = False
            stop_msg = "Video playback stopped" if self.video_path else "Camera stopped and released"
            self.camera_status_changed.emit("STOPPED", stop_msg)
