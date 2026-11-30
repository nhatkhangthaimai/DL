"""
Face Anti-Spoofing Inference Engine
Performs real-time and offline prediction with:
- 7-State Machine (NO_FACE, SEARCHING, VERIFYING, LIVE, SPOOF, UNKNOWN, MULTIPLE_FACES)
- Dual-calibrated decision thresholds
- Multi-frame temporal smoothing (Sliding Window + Exponential Moving Average)
- Hysteresis anti-flicker transition stabilization
- Person-switch & sudden motion detection
- Privacy-safe debug logging (no biometric image dumping)

Author: Team STT 12
"""

import time
import logging
from collections import deque
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, Union, List
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .model import build_model, ResNet34LBPFusion, ResNet34Baseline
from .texture import get_lbp_extractor, LBPFeatureExtractor
from .face_detection import FaceDetector, crop_face_with_margin, DetectedFace
from .preprocessing import get_image_transforms
from .utils import load_config, get_device, load_checkpoint


class InferenceState:
    NO_FACE = "NO FACE"
    FACE_DETECTED = "FACE DETECTED"
    FACE_QUALITY_LOW = "FACE QUALITY LOW"
    PROCESSING = "PROCESSING"
    UNCERTAIN = "UNCERTAIN"
    LIVE = "LIVE"
    SPOOF = "SPOOF"
    MULTIPLE_FACES = "MULTIPLE FACES"

    # Backward compatibility aliases
    SEARCHING = "FACE DETECTED"
    VERIFYING = "PROCESSING"
    UNKNOWN = "UNCERTAIN"


class FaceAntiSpoofingPredictor:
    """
    Production-grade Inference Engine for Face Anti-Spoofing.
    Supports both ResNet34 Baseline and ResNet34 + LBP Texture Fusion.
    Implements a rigorous 7-state machine with temporal hysteresis.
    """

    def __init__(
        self,
        checkpoint_path: str,
        config: Optional[Dict[str, Any]] = None,
        config_path: str = "configs/config.yaml",
        device: Optional[str] = None,
        model_type: str = "baseline",
        temporal_window: Optional[int] = None,
        smooth_window: Optional[int] = None,
        min_stable_frames: Optional[int] = None,
        confirm_frames: Optional[int] = None,
        hysteresis_frames: Optional[int] = None,
        ema_alpha: float = 0.3,
        live_threshold: Optional[float] = None,
        threshold_live: Optional[float] = None,
        spoof_threshold: Optional[float] = None,
        threshold_spoof: Optional[float] = None,
        enable_unknown_state: bool = True,
        enable_logging: bool = True,
        **kwargs
    ):
        self.config = config or load_config(config_path)
        self.device = torch.device(device) if device else get_device(self.config.get("project", {}).get("device", "cuda"))
        self.model_type = model_type.lower()
        self.checkpoint_name = Path(checkpoint_path).name

        inf_cfg = self.config.get("inference", {})

        # Temporal smoothing hyperparameters
        w_size = temporal_window if temporal_window is not None else (smooth_window if smooth_window is not None else inf_cfg.get("temporal_window", inf_cfg.get("smooth_window", 15)))
        self.temporal_window = int(w_size)
        self.smooth_window = self.temporal_window  # Alias for backward compatibility

        m_frames = min_stable_frames if min_stable_frames is not None else (confirm_frames if confirm_frames is not None else inf_cfg.get("min_stable_frames", inf_cfg.get("confirm_frames", 10)))
        self.min_stable_frames = int(m_frames)
        self.confirm_frames = self.min_stable_frames

        self.hysteresis_frames = int(hysteresis_frames or inf_cfg.get("hysteresis_frames", max(3, self.min_stable_frames // 2)))
        self.ema_alpha = float(ema_alpha if ema_alpha is not None else inf_cfg.get("ema_alpha", 0.3))
        self.enable_unknown_state = bool(enable_unknown_state if enable_unknown_state is not None else inf_cfg.get("enable_unknown_state", True))

        # Calibrated decision thresholds
        # Support both names: live_threshold vs threshold_live, spoof_threshold vs threshold_spoof
        # Also check model-specific calibrated configs (e.g. inf_cfg['baseline'] or inf_cfg['fusion'])
        model_inf_cfg = inf_cfg.get(self.model_type, {})
        def_live = model_inf_cfg.get("threshold_live", inf_cfg.get("live_threshold", inf_cfg.get("threshold_live", 0.38)))
        def_spoof = model_inf_cfg.get("threshold_spoof", inf_cfg.get("spoof_threshold", inf_cfg.get("threshold_spoof", 0.55)))

        raw_live_th = live_threshold if live_threshold is not None else (threshold_live if threshold_live is not None else def_live)
        raw_spoof_th = spoof_threshold if spoof_threshold is not None else (threshold_spoof if threshold_spoof is not None else def_spoof)

        # Convert to upper bound on Spoof for Live decision
        if raw_live_th > 0.5:
            # e.g., 0.70 Live prob -> Spoof prob must be <= 0.30
            self.max_spoof_for_live = 1.0 - float(raw_live_th)
            self.min_live_prob = float(raw_live_th)
        else:
            self.max_spoof_for_live = float(raw_live_th)
            self.min_live_prob = 1.0 - float(raw_live_th)

        if raw_spoof_th > 0.5:
            self.min_spoof_for_spoof = float(raw_spoof_th)
        else:
            self.min_spoof_for_spoof = 1.0 - float(raw_spoof_th)

        # Aliases for backward compatibility
        self.threshold_live = self.max_spoof_for_live
        self.threshold_spoof = self.min_spoof_for_spoof

        # Nominal binary threshold (0.50) for standard metric reporting
        self.threshold = float(inf_cfg.get("threshold", 0.50))

        # Logging setup
        self.enable_logging = enable_logging
        self.logger = logging.getLogger("FASPredictor")
        self.logger.setLevel(logging.INFO)

        # 1. Initialize Feature Extractor & Preprocessor
        self.lbp_extractor = get_lbp_extractor(self.config)
        image_size = self.config.get("dataset", {}).get("image_size", 224)
        self.transform = get_image_transforms(image_size=image_size, is_train=False)

        # 2. Build and load model
        self.model = build_model(self.config, model_type=self.model_type)
        load_checkpoint(checkpoint_path, self.model, device=str(self.device))
        self.model.to(self.device)
        self.model.eval()

        # 3. State Machine & Temporal Buffers
        self.prob_history = deque(maxlen=self.temporal_window)
        self.ema_spoof_prob: Optional[float] = None
        self.current_state = InferenceState.NO_FACE
        self.candidate_state: Optional[str] = None
        self.candidate_counter: int = 0
        self.stable_frame_count: int = 0
        self.frame_counter: int = 0
        self.empty_frames: int = 0
        self.last_face_center: Optional[Tuple[int, int]] = None
        self.last_latency_ms: float = 0.0

    @torch.no_grad()
    def predict_face(
        self,
        face_rgb_224: np.ndarray,
        detection_confidence: float = 1.0,
        face_center: Optional[Tuple[int, int]] = None,
        has_multiple_faces: bool = False
    ) -> Dict[str, Any]:
        """
        Runs inference on a pre-cropped 224x224 RGB face image.
        Integrates multi-face checking, person displacement check, dual EMA/window smoothing,
        and 7-state hysteresis decision logic.
        """
        t_start = time.perf_counter()
        self.frame_counter += 1
        self.empty_frames = 0

        # Check for multiple faces condition
        if has_multiple_faces:
            self.current_state = InferenceState.MULTIPLE_FACES
            self.candidate_state = None
            self.candidate_counter = 0
            self.stable_frame_count = 0
            self.last_latency_ms = (time.perf_counter() - t_start) * 1000.0
            return self._build_result(
                raw_live=0.0,
                raw_spoof=0.0,
                smooth_live=0.0,
                smooth_spoof=0.0,
                det_conf=detection_confidence,
                state=InferenceState.MULTIPLE_FACES,
                decision="[MULTIPLE FACES] Only one person permitted at a time"
            )

        # Check for sudden person switch or huge movement displacement (>120 px)
        if face_center is not None and self.last_face_center is not None:
            dist = np.hypot(face_center[0] - self.last_face_center[0], face_center[1] - self.last_face_center[1])
            if dist > 120.0:
                # New person or abrupt movement -> reset state to FACE_DETECTED
                self.reset_smoothing()
                self.current_state = InferenceState.FACE_DETECTED
        if face_center is not None:
            self.last_face_center = face_center

        # Forward pass
        rgb_tensor = self.transform(face_rgb_224).unsqueeze(0).to(self.device)

        if self.model_type == "baseline":
            logits = self.model(rgb_tensor)
        else:
            lbp_feat = self.lbp_extractor.extract_features(face_rgb_224)
            lbp_tensor = torch.tensor(lbp_feat, dtype=torch.float32).unsqueeze(0).to(self.device)
            logits = self.model(rgb_tensor, lbp_tensor)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.last_latency_ms = (time.perf_counter() - t_start) * 1000.0

        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        raw_live_prob = float(probs[0])
        raw_spoof_prob = float(probs[1])

        # Temporal Smoothing:
        # A) Sliding Window
        self.prob_history.append(raw_spoof_prob)
        window_spoof = float(np.mean(self.prob_history))

        # B) Exponential Moving Average (EMA)
        if self.ema_spoof_prob is None:
            self.ema_spoof_prob = raw_spoof_prob
        else:
            self.ema_spoof_prob = self.ema_alpha * raw_spoof_prob + (1.0 - self.ema_alpha) * self.ema_spoof_prob

        # C) Combined Smoothed Probability (50% window + 50% EMA)
        smooth_spoof_prob = 0.5 * window_spoof + 0.5 * self.ema_spoof_prob
        smooth_live_prob = 1.0 - smooth_spoof_prob

        # Variance / Stability
        prob_std = float(np.std(self.prob_history)) if len(self.prob_history) > 1 else 0.0
        stability_score = max(0.0, 1.0 - 2.5 * prob_std)
        is_stable = (len(self.prob_history) >= min(4, self.temporal_window)) and (prob_std < 0.15)

        # -------------------------------------------------------------
        # Decision Proposal based on Dual Calibrated Thresholds
        # -------------------------------------------------------------
        if smooth_spoof_prob <= self.max_spoof_for_live:
            instant_proposal = InferenceState.LIVE
        elif smooth_spoof_prob >= self.min_spoof_for_spoof:
            instant_proposal = InferenceState.SPOOF
        else:
            instant_proposal = InferenceState.UNCERTAIN

        # -------------------------------------------------------------
        # State Machine Transitions with Hysteresis
        # -------------------------------------------------------------
        num_accumulated = len(self.prob_history)

        if num_accumulated < 2:
            # Newly acquired face
            new_state = InferenceState.FACE_DETECTED
            self.candidate_state = instant_proposal
            self.candidate_counter = 1
            self.stable_frame_count = 0
        elif num_accumulated < self.min_stable_frames or self.current_state in [
            InferenceState.NO_FACE,
            InferenceState.FACE_DETECTED,
            InferenceState.PROCESSING,
            InferenceState.MULTIPLE_FACES,
            InferenceState.FACE_QUALITY_LOW
        ]:
            # Evidence gathering stage (PROCESSING)
            if instant_proposal == self.candidate_state:
                self.candidate_counter += 1
            else:
                self.candidate_state = instant_proposal
                self.candidate_counter = 1

            if self.candidate_counter >= self.min_stable_frames:
                if instant_proposal in [InferenceState.LIVE, InferenceState.SPOOF]:
                    new_state = instant_proposal
                elif self.enable_unknown_state:
                    new_state = InferenceState.UNCERTAIN
                else:
                    new_state = InferenceState.LIVE if smooth_spoof_prob < self.threshold else InferenceState.SPOOF
            else:
                new_state = InferenceState.PROCESSING

            self.stable_frame_count = self.candidate_counter
        else:
            # Active locked state (LIVE, SPOOF, UNCERTAIN): Apply Hysteresis
            if instant_proposal != self.current_state and instant_proposal in [InferenceState.LIVE, InferenceState.SPOOF]:
                # Candidate opposed to current locked state
                if instant_proposal == self.candidate_state:
                    self.candidate_counter += 1
                else:
                    self.candidate_state = instant_proposal
                    self.candidate_counter = 1

                # Require half of min_stable_frames (e.g. 4-5 frames) to break lock
                hysteresis_needed = max(3, self.min_stable_frames // 2)
                if self.candidate_counter >= hysteresis_needed:
                    new_state = instant_proposal
                    self.candidate_counter = 0
                else:
                    new_state = self.current_state
            elif instant_proposal == InferenceState.UNCERTAIN:
                # Temporary uncertainty margin: preserve current state unless lingering
                if self.candidate_state == InferenceState.UNCERTAIN:
                    self.candidate_counter += 1
                else:
                    self.candidate_state = InferenceState.UNCERTAIN
                    self.candidate_counter = 1

                if self.candidate_counter >= self.min_stable_frames:
                    new_state = InferenceState.UNCERTAIN
                else:
                    new_state = self.current_state
            else:
                # Proposal reinforces current state
                new_state = self.current_state
                self.candidate_counter = 0

            self.stable_frame_count += 1

        self.current_state = new_state

        # Determine decision message
        if self.current_state == InferenceState.LIVE:
            decision_text = "[ACCESS GRANTED] Genuine Live Face Verified"
        elif self.current_state == InferenceState.SPOOF:
            decision_text = "[ACCESS DENIED] Spoof Attack Detected!"
        elif self.current_state == InferenceState.PROCESSING:
            decision_text = f"[PROCESSING] Analyzing face sequence ({len(self.prob_history)}/{self.min_stable_frames})... Hold still"
        elif self.current_state == InferenceState.FACE_DETECTED:
            decision_text = "[FACE DETECTED] Aligning face..."
        elif self.current_state == InferenceState.MULTIPLE_FACES:
            decision_text = "[MULTIPLE FACES] Only one person permitted at a time"
        elif self.current_state == InferenceState.FACE_QUALITY_LOW:
            decision_text = "[FACE QUALITY LOW] Image quality insufficient"
        else:
            decision_text = "[UNCERTAIN] Liveness ambiguous - Please adjust lighting or distance"

        return self._build_result(
            raw_live=raw_live_prob,
            raw_spoof=raw_spoof_prob,
            smooth_live=smooth_live_prob,
            smooth_spoof=smooth_spoof_prob,
            det_conf=detection_confidence,
            state=self.current_state,
            decision=decision_text,
            is_stable=is_stable,
            stability_score=stability_score
        )

    def _build_result(
        self,
        raw_live: float,
        raw_spoof: float,
        smooth_live: float,
        smooth_spoof: float,
        det_conf: float,
        state: str,
        decision: str,
        is_stable: bool = False,
        stability_score: float = 0.0
    ) -> Dict[str, Any]:
        """Constructs standardized prediction dictionary with full metrics."""
        # Primary binary label: 0 for LIVE, 1 for SPOOF (for benchmark compatibility)
        is_spoof = (smooth_spoof >= self.threshold)
        label = 1 if is_spoof else 0
        label_name = "SPOOF" if is_spoof else "LIVE"

        # Decision confidence
        if state == InferenceState.LIVE:
            confidence = smooth_live
        elif state == InferenceState.SPOOF:
            confidence = smooth_spoof
        else:
            confidence = max(smooth_live, smooth_spoof)

        return {
            "state": state,
            "final_decision": decision,
            "label": label,
            "label_name": label_name,
            "confidence": float(confidence),
            "detection_confidence": float(det_conf),
            "live_prob": float(smooth_live),
            "spoof_prob": float(smooth_spoof),
            "raw_live_prob": float(raw_live),
            "raw_spoof_prob": float(raw_spoof),
            "is_stable": is_stable,
            "stability_score": float(stability_score),
            "history_length": len(self.prob_history),
            "stable_frame_count": self.stable_frame_count,
            "inference_latency_ms": float(round(self.last_latency_ms, 2)),
            "model_type": self.model_type,
            "checkpoint_name": self.checkpoint_name,
            "threshold": self.threshold,
            "live_threshold": self.min_live_prob,
            "spoof_threshold": self.min_spoof_for_spoof
        }

    def handle_face_quality_low(self, reason: str, quality_metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Handles frames where a face is detected but image quality is insufficient for secure authentication
        (e.g., underexposed, blurry, too far, extreme tilt).
        Never treats low quality as SPOOF or LIVE.
        """
        self.current_state = InferenceState.FACE_QUALITY_LOW
        decision_text = f"[FACE QUALITY LOW] {reason}"
        return {
            "state": InferenceState.FACE_QUALITY_LOW,
            "final_decision": decision_text,
            "label": -1,
            "label_name": "QUALITY LOW",
            "confidence": 0.0,
            "detection_confidence": 1.0,
            "live_prob": 0.0,
            "spoof_prob": 0.0,
            "raw_live_prob": 0.0,
            "raw_spoof_prob": 0.0,
            "is_stable": False,
            "stability_score": 0.0,
            "history_length": len(self.prob_history),
            "stable_frame_count": 0,
            "inference_latency_ms": 0.0,
            "model_type": self.model_type,
            "checkpoint_name": self.checkpoint_name,
            "threshold": self.threshold,
            "live_threshold": self.min_live_prob,
            "spoof_threshold": self.min_spoof_for_spoof,
            "quality_reason": reason,
            "quality_metrics": quality_metrics or {}
        }

    def handle_no_face(self) -> Dict[str, Any]:
        """Handles frames where no face is detected."""
        self.empty_frames += 1
        if self.empty_frames >= 2:
            self.reset_smoothing()
            self.current_state = InferenceState.NO_FACE

        return {
            "state": InferenceState.NO_FACE,
            "final_decision": "[NO FACE] Please stand in front of camera",
            "label": -1,
            "label_name": "NO FACE",
            "confidence": 0.0,
            "detection_confidence": 0.0,
            "live_prob": 0.0,
            "spoof_prob": 0.0,
            "raw_live_prob": 0.0,
            "raw_spoof_prob": 0.0,
            "is_stable": False,
            "stability_score": 0.0,
            "history_length": 0,
            "stable_frame_count": 0,
            "inference_latency_ms": 0.0,
            "model_type": self.model_type,
            "checkpoint_name": self.checkpoint_name,
            "threshold": self.threshold,
            "live_threshold": self.min_live_prob,
            "spoof_threshold": self.min_spoof_for_spoof
        }

    def reset_smoothing(self):
        """Clears temporal history and counters without losing model weights."""
        self.prob_history.clear()
        self.ema_spoof_prob = None
        self.current_state = InferenceState.NO_FACE
        self.candidate_state = None
        self.candidate_counter = 0
        self.stable_frame_count = 0
        self.last_face_center = None

    def reset(self):
        """Full reset of predictor."""
        self.reset_smoothing()
        self.frame_counter = 0
        self.empty_frames = 0
