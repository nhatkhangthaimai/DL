"""
Liveness Authentication Decision & Event Logging Service
Implements strict multi-frame temporal validation rules and prevents
single-frame authentication or stale LIVE state persistence.
"""

import time
from datetime import datetime
from typing import Any, Dict, Optional

from src.face_detection import DetectedFace
from src.inference import InferenceState


class AuthenticationService:
    """
    Evaluates real-time inference outputs into formal Liveness Authentication decisions
    and determines when an attempt should be recorded to SQLite history.
    """

    def __init__(self, cooldown_seconds: float = 8.0):
        self.cooldown_seconds = cooldown_seconds
        self._last_logged_state: Optional[str] = None
        self._last_logged_time: float = 0.0
        self._attempt_active: bool = False

    def reset(self) -> None:
        self._last_logged_state = None
        self._last_logged_time = 0.0
        self._attempt_active = False

    def evaluate(
        self,
        pred_result: Dict[str, Any],
        face: Optional[DetectedFace],
        min_stable_frames: int,
        model_display_name: str,
    ) -> Dict[str, Any]:
        """
        Converts predictor output + face validation into an authentication decision.
        Guarantees:
        - No face / invalid face -> NO FACE, never LIVE or SPOOF
        - Low quality face -> FACE QUALITY LOW, never LIVE or SPOOF
        - Single-frame predictions cannot succeed -> requires >= max(2, min_stable_frames)
        - Liveness Authentication only (does not assert identity).
        """
        state = pred_result.get("state", InferenceState.NO_FACE)
        history_len = int(pred_result.get("history_length", 0))
        stable_cnt = int(pred_result.get("stable_frame_count", 0))
        required_frames = max(2, int(min_stable_frames))
        now = time.monotonic()

        # Reset attempt lock when subject leaves or frame is invalid/low quality/multi-face
        if (
            face is None
            or not face.is_valid
            or state in (InferenceState.NO_FACE, InferenceState.FACE_QUALITY_LOW, InferenceState.MULTIPLE_FACES)
        ):
            if state == InferenceState.NO_FACE:
                self._attempt_active = False
                self._last_logged_state = None

            if state == InferenceState.FACE_QUALITY_LOW:
                auth_status = "AUTHENTICATION PENDING (LOW FACE QUALITY)"
                badge_level = "warning"
                detail_msg = face.quality_reason if face else "Face quality insufficient"
            elif state == InferenceState.MULTIPLE_FACES:
                auth_status = "AUTHENTICATION BLOCKED (MULTIPLE FACES)"
                badge_level = "warning"
                detail_msg = "Only one face permitted in authentication frame"
            else:
                auth_status = "WAITING FOR FACE"
                badge_level = "neutral"
                detail_msg = "No valid human face detected"

            return {
                "auth_status": auth_status,
                "badge_level": badge_level,
                "detail_message": detail_msg,
                "should_log": False,
                "required_frames": required_frames,
                "progress_frames": 0,
            }

        # Enforce multi-frame rule: never authenticate on a single frame
        if state == InferenceState.LIVE and history_len >= required_frames:
            auth_status = "AUTHENTICATION SUCCESS"
            badge_level = "success"
            detail_msg = "Liveness verified across consecutive frames (Liveness only — no identity recognition)"
            should_log = self._should_log_terminal_state("LIVE", now)
        elif state == InferenceState.SPOOF and history_len >= required_frames:
            auth_status = "AUTHENTICATION FAILED – SPOOF DETECTED"
            badge_level = "danger"
            detail_msg = "Presentation attack suspected (print / replay spoof cue detected)"
            should_log = self._should_log_terminal_state("SPOOF", now)
        elif state == InferenceState.UNCERTAIN:
            auth_status = "AUTHENTICATION UNCERTAIN"
            badge_level = "warning"
            detail_msg = "Model probabilities inside uncertainty margin; adjust lighting or camera angle"
            should_log = (
                stable_cnt >= required_frames
                and self._should_log_terminal_state("UNCERTAIN", now)
            )
        else:
            auth_status = "AUTHENTICATION PENDING"
            badge_level = "processing"
            detail_msg = f"Temporal validation in progress ({min(history_len, required_frames)}/{required_frames} frames)"
            should_log = False

        record_payload = None
        if should_log:
            record_payload = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "predicted_result": state if state in ("LIVE", "SPOOF", "UNCERTAIN") else "UNCERTAIN",
                "confidence": float(pred_result.get("confidence", 0.0)),
                "live_prob": float(pred_result.get("live_prob", 0.0)),
                "spoof_prob": float(pred_result.get("spoof_prob", 0.0)),
                "model_name": model_display_name,
                "checkpoint_name": str(pred_result.get("checkpoint_name", "")),
                "authentication_status": auth_status,
                "processing_time_ms": float(pred_result.get("inference_latency_ms", 0.0)),
                "details": {
                    "raw_live_prob": float(pred_result.get("raw_live_prob", 0.0)),
                    "raw_spoof_prob": float(pred_result.get("raw_spoof_prob", 0.0)),
                    "detection_confidence": float(pred_result.get("detection_confidence", 0.0)),
                    "history_length": history_len,
                    "required_frames": required_frames,
                    "blur_score": round(float(face.blur_score), 2),
                    "brightness_score": round(float(face.brightness_score), 2),
                    "live_threshold": float(pred_result.get("live_threshold", 0.0)),
                    "spoof_threshold": float(pred_result.get("spoof_threshold", 0.0)),
                },
            }

        return {
            "auth_status": auth_status,
            "badge_level": badge_level,
            "detail_message": detail_msg,
            "should_log": should_log,
            "record_payload": record_payload,
            "required_frames": required_frames,
            "progress_frames": min(history_len, required_frames),
        }

    def _should_log_terminal_state(self, state: str, now: float) -> bool:
        if not self._attempt_active or self._last_logged_state != state:
            self._attempt_active = True
            self._last_logged_state = state
            self._last_logged_time = now
            return True
        if (now - self._last_logged_time) >= self.cooldown_seconds:
            self._last_logged_time = now
            return True
        return False
