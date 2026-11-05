"""
Face Anti-Spoofing Inference Engine
Performs real-time and offline prediction with:
- Dual-calibrated decision thresholds (Live / Spoof / Uncertainty zone)
- Multi-frame temporal smoothing & window aggregation
- Hysteresis state machine (VERIFYING, LIVE, SPOOF, UNKNOWN, NO_FACE)
- Anti-flicker transition stabilization
- Privacy-safe debug logging (no biometric image dumping)

Author: Team STT 12
"""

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
from .face_detection import FaceDetector, crop_face_with_margin
from .preprocessing import get_image_transforms
from .utils import load_config, get_device, load_checkpoint


class InferenceState:
    NO_FACE = "NO_FACE"
    VERIFYING = "VERIFYING"
    LIVE = "LIVE"
    SPOOF = "SPOOF"
    UNKNOWN = "UNKNOWN"


class FaceAntiSpoofingPredictor:
    """
    Production-grade Inference Engine for Face Anti-Spoofing.
    Supports both ResNet34 Baseline and ResNet34 + LBP Texture Fusion.
    """

    def __init__(
        self,
        checkpoint_path: str,
        config: Optional[Dict[str, Any]] = None,
        config_path: str = "configs/config.yaml",
        device: Optional[str] = None,
        model_type: str = "fusion",
        smooth_window: int = 7,
        threshold_live: Optional[float] = None,
        threshold_spoof: Optional[float] = None,
        confirm_frames: int = 4,
        hysteresis_frames: int = 4,
        enable_logging: bool = True
    ):
        self.config = config or load_config(config_path)
        self.device = torch.device(device) if device else get_device(self.config.get("project", {}).get("device", "cuda"))
        self.model_type = model_type.lower()

        # Decision Thresholds
        # Calibrated on Validation Set:
        # Baseline optimal: ~0.465 -> Live threshold <= 0.38, Spoof threshold >= 0.55
        # Fusion optimal: ~0.495   -> Live threshold <= 0.40, Spoof threshold >= 0.58
        inf_cfg = self.config.get("inference", {})
        default_live_th = 0.38 if self.model_type == "baseline" else 0.40
        default_spoof_th = 0.55 if self.model_type == "baseline" else 0.58

        self.threshold = float(inf_cfg.get("threshold", 0.50))
        self.threshold_live = float(threshold_live if threshold_live is not None else inf_cfg.get("threshold_live", default_live_th))
        self.threshold_spoof = float(threshold_spoof if threshold_spoof is not None else inf_cfg.get("threshold_spoof", default_spoof_th))

        # Temporal Smoothing & State Machine Hyperparameters
        self.smooth_window = int(smooth_window or inf_cfg.get("smooth_window", 7))
        self.confirm_frames = int(confirm_frames or inf_cfg.get("confirm_frames", 4))
        self.hysteresis_frames = int(hysteresis_frames or inf_cfg.get("hysteresis_frames", 4))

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

        # 3. State Machine & Temporal History
        self.prob_history = deque(maxlen=self.smooth_window)
        self.current_state = InferenceState.NO_FACE
        self.candidate_state: Optional[str] = None
        self.candidate_counter: int = 0
        self.frame_counter: int = 0
        self.empty_frames: int = 0

    @torch.no_grad()
    def predict_face(self, face_rgb_224: np.ndarray) -> Dict[str, Any]:
        """
        Runs inference on a pre-cropped 224x224 RGB face image.
        Returns detailed prediction dictionary with smoothed probabilities and state machine output.
        """
        self.frame_counter += 1
        self.empty_frames = 0

        # Prepare RGB Tensor
        rgb_tensor = self.transform(face_rgb_224).unsqueeze(0).to(self.device)

        if self.model_type == "baseline":
            logits = self.model(rgb_tensor)
        else:
            # Extract LBP texture features
            lbp_feat = self.lbp_extractor.extract_features(face_rgb_224)
            lbp_tensor = torch.tensor(lbp_feat, dtype=torch.float32).unsqueeze(0).to(self.device)
            logits = self.model(rgb_tensor, lbp_tensor)

        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        raw_live_prob = float(probs[0])
        raw_spoof_prob = float(probs[1])

        # Temporal smoothing with moving window average
        self.prob_history.append(raw_spoof_prob)
        smooth_spoof_prob = float(np.mean(self.prob_history))
        smooth_live_prob = 1.0 - smooth_spoof_prob

        # Stability metric (low standard deviation means high stability)
        prob_std = float(np.std(self.prob_history)) if len(self.prob_history) > 1 else 0.0
        stability_score = max(0.0, 1.0 - 2.5 * prob_std)
        is_stable = (len(self.prob_history) >= min(3, self.smooth_window)) and (prob_std < 0.15)

        # Determine instantaneous frame proposal based on dual thresholds
        if smooth_spoof_prob <= self.threshold_live:
            instant_proposal = InferenceState.LIVE
        elif smooth_spoof_prob >= self.threshold_spoof:
            instant_proposal = InferenceState.SPOOF
        else:
            instant_proposal = InferenceState.UNKNOWN

        # Update State Machine with Hysteresis & Multi-frame confirmation
        if len(self.prob_history) < min(3, self.smooth_window):
            # Not enough frames accumulated yet
            new_state = InferenceState.VERIFYING
            self.candidate_state = instant_proposal
            self.candidate_counter = 1
        elif self.current_state in [InferenceState.NO_FACE, InferenceState.VERIFYING, InferenceState.UNKNOWN]:
            # Initial state lock-in: require `confirm_frames`
            if instant_proposal == self.candidate_state:
                self.candidate_counter += 1
            else:
                self.candidate_state = instant_proposal
                self.candidate_counter = 1

            if self.candidate_counter >= self.confirm_frames and instant_proposal in [InferenceState.LIVE, InferenceState.SPOOF]:
                new_state = instant_proposal
            elif instant_proposal == InferenceState.UNKNOWN:
                new_state = InferenceState.UNKNOWN
            else:
                new_state = InferenceState.VERIFYING
        else:
            # Active locked state (LIVE or SPOOF): apply hysteresis to avoid rapid flipping
            if instant_proposal != self.current_state and instant_proposal in [InferenceState.LIVE, InferenceState.SPOOF]:
                if instant_proposal == self.candidate_state:
                    self.candidate_counter += 1
                else:
                    self.candidate_state = instant_proposal
                    self.candidate_counter = 1

                # Only flip state after seeing `hysteresis_frames` consecutive opposite signals
                if self.candidate_counter >= self.hysteresis_frames:
                    new_state = instant_proposal
                    self.candidate_counter = 0
                else:
                    new_state = self.current_state
            elif instant_proposal == InferenceState.UNKNOWN:
                # Slight uncertainty: keep current state unless it lingers
                if self.candidate_state == InferenceState.UNKNOWN:
                    self.candidate_counter += 1
                else:
                    self.candidate_state = InferenceState.UNKNOWN
                    self.candidate_counter = 1

                if self.candidate_counter >= self.hysteresis_frames * 2:
                    new_state = InferenceState.UNKNOWN
                else:
                    new_state = self.current_state
            else:
                # Proposal matches current state: maintain and reset counter
                new_state = self.current_state
                self.candidate_counter = 0

        self.current_state = new_state

        # Primary binary label: 0 for LIVE, 1 for SPOOF
        # For backwards compatibility with standard test suites:
        is_spoof = (smooth_spoof_prob >= self.threshold)
        label = 1 if is_spoof else 0
        label_name = "SPOOF" if is_spoof else "LIVE"

        # Confidence metric aligned with active decision
        if self.current_state == InferenceState.LIVE:
            confidence = smooth_live_prob
        elif self.current_state == InferenceState.SPOOF:
            confidence = smooth_spoof_prob
        else:
            confidence = max(smooth_live_prob, smooth_spoof_prob)

        # Structured debug logging (Privacy-Safe: NO image data saved)
        if self.enable_logging and self.frame_counter % 10 == 0:
            self.logger.debug(
                f"[FAS-Debug] Frame={self.frame_counter} | "
                f"RawSpoof={raw_spoof_prob:.3f} | SmoothSpoof={smooth_spoof_prob:.3f} | "
                f"State={self.current_state} | Conf={confidence*100:.1f}% | Stable={is_stable}"
            )

        return {
            "state": self.current_state,
            "label": label,
            "label_name": label_name,
            "confidence": float(confidence),
            "live_prob": float(smooth_live_prob),
            "spoof_prob": float(smooth_spoof_prob),
            "raw_live_prob": float(raw_live_prob),
            "raw_spoof_prob": float(raw_spoof_prob),
            "is_stable": is_stable,
            "stability_score": float(stability_score),
            "history_length": len(self.prob_history),
            "threshold_live": self.threshold_live,
            "threshold_spoof": self.threshold_spoof,
            "threshold": self.threshold
        }

    def handle_no_face(self) -> Dict[str, Any]:
        """Handles frames where no valid face is detected."""
        self.empty_frames += 1
        if self.empty_frames >= 3:
            self.reset_smoothing()
            self.current_state = InferenceState.NO_FACE

        return {
            "state": InferenceState.NO_FACE,
            "label": -1,
            "label_name": "NO FACE",
            "confidence": 0.0,
            "live_prob": 0.0,
            "spoof_prob": 0.0,
            "raw_live_prob": 0.0,
            "raw_spoof_prob": 0.0,
            "is_stable": False,
            "stability_score": 0.0,
            "history_length": 0,
            "threshold_live": self.threshold_live,
            "threshold_spoof": self.threshold_spoof,
            "threshold": self.threshold
        }

    def reset_smoothing(self):
        """Clears temporal smoothing history (e.g., when face changes or disappears)."""
        self.prob_history.clear()
        self.current_state = InferenceState.NO_FACE
        self.candidate_state = None
        self.candidate_counter = 0

    def reset(self):
        """Full reset of predictor state."""
        self.reset_smoothing()
        self.frame_counter = 0
        self.empty_frames = 0
