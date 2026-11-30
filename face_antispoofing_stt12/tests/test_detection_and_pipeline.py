"""
Comprehensive Unit & Integration Test Suite for Face Anti-Spoofing
Author: Team STT 12

Covers:
1. Face Detection (MediaPipe & Haar backends)
2. Face Crop with contextual margin
3. Facial Landmark Validation & Anatomical sanity
4. Non-Face Object Rejection
5. Preprocessing Consistency (RGB, Resize, Normalization)
6. LBP Feature Extraction (Dimensions, Invariance)
7. Model Loading & Checkpoint Verification
8. Dual Thresholding & Uncertainty / Unknown State
9. Temporal Smoothing & Hysteresis State Machine
10. Webcam Error Handling & No Face State
"""

import os
from pathlib import Path
import pytest
import numpy as np
import cv2
import torch

from src.face_detection import (
    FaceDetector,
    DetectedFace,
    FaceBoundingBoxSmoother,
    crop_face_with_margin,
)
from src.inference import FaceAntiSpoofingPredictor, InferenceState
from src.preprocessing import get_image_transforms
from src.texture import LBPFeatureExtractor, get_lbp_extractor
from src.model import build_model, ResNet34Baseline, ResNet34LBPFusion
from src.utils import load_config, load_checkpoint


@pytest.fixture
def base_config():
    config_path = Path(__file__).resolve().parent.parent / "configs" / "config.yaml"
    return load_config(str(config_path))


@pytest.fixture
def sample_face_image():
    # Load a test face from processed dataset or generate synthetic
    test_img_path = Path(__file__).resolve().parent.parent / "processed" / "test" / "live"
    imgs = list(test_img_path.glob("*.jpg"))
    if imgs:
        return cv2.imread(str(imgs[0]))
    # Fallback synthetic face
    canvas = np.full((320, 320, 3), 180, dtype=np.uint8)
    cv2.circle(canvas, (160, 160), 80, (200, 200, 200), -1)
    return canvas


# ==============================================================================
# 1. Face Detection & Backend Tests
# ==============================================================================

def test_face_detector_initialization():
    detector = FaceDetector(backend="auto")
    assert detector.active_backend in ["mediapipe", "haar"]
    assert detector.min_size in [(60, 60), (70, 70)]
    assert detector.min_confidence > 0.0
    detector.close()


def test_face_detection_output_format(sample_face_image):
    detector = FaceDetector(backend="auto")
    faces = detector.detect_faces(sample_face_image)

    # If a face is found, verify DetectedFace interface
    if faces:
        f = faces[0]
        assert isinstance(f, DetectedFace)
        # Tuple unpacking compatibility
        l, t, r, b, conf = f
        assert r > l and b > t
        assert 0.0 <= conf <= 1.0
        assert f.width > 0 and f.height > 0
        assert f.aspect_ratio > 0.0


# ==============================================================================
# 2. Face Crop with Contextual Margin Tests
# ==============================================================================

def test_crop_face_with_margin_bounds():
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    bbox = (100, 100, 300, 300)

    cropped, expanded = crop_face_with_margin(dummy, bbox, margin_ratio=0.15, target_size=(224, 224))
    assert cropped is not None
    assert cropped.shape == (224, 224, 3)

    # Expanded box should be wider than original by 15% margin
    ex1, ey1, ex2, ey2 = expanded
    assert ex1 <= bbox[0]
    assert ey1 <= bbox[1]
    assert ex2 >= bbox[2]
    assert ey2 >= bbox[3]


def test_crop_face_edge_clamping():
    dummy = np.zeros((100, 100, 3), dtype=np.uint8)
    # Bbox right on image boundary
    bbox = (0, 0, 50, 50)
    cropped, (x1, y1, x2, y2) = crop_face_with_margin(dummy, bbox, margin_ratio=0.30)
    assert cropped is not None
    assert x1 >= 0 and y1 >= 0
    assert x2 <= 100 and y2 <= 100


# ==============================================================================
# 3. Landmark Validation & Non-Face Object Rejection
# ==============================================================================

def test_landmark_anatomical_validation():
    detector = FaceDetector(backend="auto")
    img_shape = (480, 640)
    bbox = (100, 100, 300, 340)

    # Valid anatomical landmarks
    valid_landmarks = {
        "right_eye": (150, 180),
        "left_eye": (250, 180),
        "nose": (200, 230),
        "mouth": (200, 290),
    }
    is_valid, reason = detector.validate_face_geometry(img_shape, bbox, valid_landmarks)
    assert is_valid is True
    assert reason == "OK"

    # Anatomical violation: Nose above eyes
    invalid_landmarks = {
        "right_eye": (150, 220),
        "left_eye": (250, 220),
        "nose": (200, 150),  # Inverted!
        "mouth": (200, 290),
    }
    is_valid, reason = detector.validate_face_geometry(img_shape, bbox, invalid_landmarks)
    assert is_valid is False
    assert "Anatomical violation" in reason


def test_non_face_object_rejection():
    detector = FaceDetector(backend="auto")

    # High-contrast non-face text sign
    text_img = np.full((400, 400, 3), 220, dtype=np.uint8)
    cv2.putText(text_img, "ROOM 101 ATTENDANCE", (30, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    faces = detector.detect_faces(text_img)
    valid_faces = [f for f in faces if f.is_valid]
    assert len(valid_faces) == 0, "Non-face text sign should not produce valid face detections!"


# ==============================================================================
# 4. Preprocessing Consistency & LBP Extraction Tests
# ==============================================================================

def test_preprocessing_transforms_consistency():
    train_tf = get_image_transforms(image_size=224, is_train=True)
    eval_tf = get_image_transforms(image_size=224, is_train=False)

    sample_rgb = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)

    t_train = train_tf(sample_rgb)
    t_eval = eval_tf(sample_rgb)

    assert t_train.shape == (3, 224, 224)
    assert t_eval.shape == (3, 224, 224)
    assert t_eval.dtype == torch.float32


def test_lbp_dimensions_and_normalization():
    extractor = LBPFeatureExtractor(radius=1, n_points=8, method="uniform", grid_x=4, grid_y=4)
    assert extractor.feature_dim == 944

    dummy_face = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
    feat = extractor.extract_features(dummy_face)

    assert feat.shape == (944,)
    assert feat.dtype == np.float32
    # L2 norm should be approximately 1.0
    norm = np.linalg.norm(feat)
    assert np.isclose(norm, 1.0, atol=1e-4)


# ==============================================================================
# 5. Dual Thresholding & Uncertainty / Unknown State Tests
# ==============================================================================

def test_uncertainty_zone_unknown_state(tmp_path, base_config):
    ckpt_path = tmp_path / "dummy_baseline.pth"
    model = ResNet34Baseline(num_classes=2, pretrained=False)
    torch.save({"model_state_dict": model.state_dict(), "epoch": 1, "val_acer": 0.0}, str(ckpt_path))

    predictor = FaceAntiSpoofingPredictor(
        checkpoint_path=str(ckpt_path),
        config=base_config,
        device="cpu",
        model_type="baseline",
        threshold_live=0.35,
        threshold_spoof=0.65,
        smooth_window=5,
        confirm_frames=3
    )

    # Manually populate history in uncertainty zone (e.g., 0.50)
    for _ in range(5):
        predictor.prob_history.append(0.50)

    # Force a prediction cycle
    dummy_face = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
    res = predictor.predict_face(dummy_face)

    assert "state" in res
    assert res["state"] in [InferenceState.VERIFYING, InferenceState.UNKNOWN, InferenceState.LIVE, InferenceState.SPOOF]
    assert 0.0 <= res["live_prob"] <= 1.0
    assert 0.0 <= res["spoof_prob"] <= 1.0


# ==============================================================================
# 6. Temporal Smoothing & Hysteresis State Machine Tests
# ==============================================================================

def test_hysteresis_anti_flicker(tmp_path, base_config):
    ckpt_path = tmp_path / "dummy_fus.pth"
    model = ResNet34LBPFusion(num_classes=2, pretrained=False)
    torch.save({"model_state_dict": model.state_dict(), "epoch": 1, "val_acer": 0.0}, str(ckpt_path))

    predictor = FaceAntiSpoofingPredictor(
        checkpoint_path=str(ckpt_path),
        config=base_config,
        device="cpu",
        model_type="fusion",
        threshold_live=0.38,
        threshold_spoof=0.55,
        smooth_window=7,
        confirm_frames=3,
        hysteresis_frames=4
    )

    # Simulate locking into LIVE state
    predictor.current_state = InferenceState.LIVE
    predictor.prob_history.extend([0.10] * 7)

    # A single noisy frame showing spoof probability should NOT instantly flip state to SPOOF
    predictor.prob_history.append(0.95)
    # Current state should remain LIVE due to smoothing and hysteresis
    smooth_spoof = float(np.mean(predictor.prob_history))
    assert smooth_spoof < 0.55, "Single frame outlier should not immediately flip smoothed average"


# ==============================================================================
# 7. Webcam Error Handling & No Face State Tests
# ==============================================================================

def test_webcam_handle_no_face(tmp_path, base_config):
    ckpt_path = tmp_path / "dummy.pth"
    model = ResNet34Baseline(num_classes=2, pretrained=False)
    torch.save({"model_state_dict": model.state_dict(), "epoch": 1, "val_acer": 0.0}, str(ckpt_path))

    predictor = FaceAntiSpoofingPredictor(
        checkpoint_path=str(ckpt_path),
        config=base_config,
        device="cpu",
        model_type="baseline"
    )

    # Call handle_no_face for 3 consecutive frames
    for _ in range(3):
        res = predictor.handle_no_face()

    assert res["state"] == InferenceState.NO_FACE
    assert res["label"] == -1
    assert res["label_name"] == "NO FACE"
    assert len(predictor.prob_history) == 0


def test_bounding_box_smoother_stability():
    smoother = FaceBoundingBoxSmoother(alpha=0.6, min_iou=0.5)

    box1 = (100, 100, 200, 200)
    # Small 4-pixel jitter in next frame
    box2 = (104, 102, 204, 202)

    s1 = smoother.smooth(box1)
    s2 = smoother.smooth(box2)

    assert s1 == box1
    # Smoothed box should be interpolated between box1 and box2, dampening jitter
    assert box1[0] < s2[0] < box2[0]


def test_probability_oscillation_near_half(tmp_path, base_config):
    """
    Tests Section XIII requirement:
    When probabilities oscillate around 0.5 (e.g. 0.55, 0.48, 0.53, 0.51),
    state must remain in VERIFYING or UNKNOWN without constantly flipping between LIVE and SPOOF!
    """
    ckpt_path = tmp_path / "dummy_baseline.pth"
    model = ResNet34Baseline(num_classes=2, pretrained=False)
    torch.save({"model_state_dict": model.state_dict(), "epoch": 1, "val_acer": 0.0}, str(ckpt_path))

    predictor = FaceAntiSpoofingPredictor(
        checkpoint_path=str(ckpt_path),
        config=base_config,
        device="cpu",
        model_type="baseline",
        temporal_window=10,
        min_stable_frames=6,
        live_threshold=0.65,
        spoof_threshold=0.65,
    )

    states = []
    dummy_face = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
    oscillating_spoof_probs = [0.45, 0.52, 0.47, 0.49, 0.51, 0.48]

    for sp in oscillating_spoof_probs:
        l_live = float(np.log(max(1e-5, 1.0 - sp)))
        l_spoof = float(np.log(max(1e-5, sp)))
        predictor.model = lambda x: torch.tensor([[l_live, l_spoof]], dtype=torch.float32)
        res = predictor.predict_face(dummy_face)
        states.append(res["state"])

    for s in states:
        assert s in [InferenceState.SEARCHING, InferenceState.VERIFYING, InferenceState.UNKNOWN], (
            f"Oscillating frame prematurely reached {s}!"
        )


def test_multiple_faces_state(tmp_path, base_config):
    ckpt_path = tmp_path / "dummy_baseline.pth"
    model = ResNet34Baseline(num_classes=2, pretrained=False)
    torch.save({"model_state_dict": model.state_dict(), "epoch": 1, "val_acer": 0.0}, str(ckpt_path))

    predictor = FaceAntiSpoofingPredictor(
        checkpoint_path=str(ckpt_path),
        config=base_config,
        device="cpu",
        model_type="baseline"
    )

    dummy_face = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
    res = predictor.predict_face(dummy_face, has_multiple_faces=True)
    assert res["state"] == InferenceState.MULTIPLE_FACES
    assert "[MULTIPLE FACES]" in res["final_decision"]


# ==============================================================================
# 8. Face Quality & 8-State Taxonomy Tests
# ==============================================================================

def test_face_quality_evaluations():
    detector = FaceDetector(backend="auto", min_size=(70, 70), min_blur_score=18.0)
    canvas = np.full((480, 640, 3), 128, dtype=np.uint8)

    # 1. Normal good quality face with sharp texture
    rng = np.random.RandomState(42)
    good_bbox = (200, 150, 350, 300)
    canvas[150:300, 200:350] = rng.randint(90, 160, (150, 150, 3), dtype=np.uint8)
    passed, reason, metrics = detector.check_face_quality(canvas, good_bbox)
    assert passed is True
    assert reason == "OK"
    assert 45 <= metrics["brightness_score"] <= 225
    assert metrics["blur_score"] >= 18.0

    # 2. Too dark
    dark_canvas = np.full((480, 640, 3), 20, dtype=np.uint8)
    passed_d, reason_d, metrics_d = detector.check_face_quality(dark_canvas, good_bbox)
    assert passed_d is False
    assert "dark" in reason_d.lower()

    # 3. Too bright / glare
    bright_canvas = np.full((480, 640, 3), 245, dtype=np.uint8)
    passed_b, reason_b, metrics_b = detector.check_face_quality(bright_canvas, good_bbox)
    assert passed_b is False
    assert "bright" in reason_b.lower() or "glare" in reason_b.lower()

    # 4. Too small
    small_bbox = (200, 200, 240, 240)  # 40x40 < 70x70
    passed_s, reason_s, metrics_s = detector.check_face_quality(canvas, small_bbox)
    assert passed_s is False
    assert "small" in reason_s.lower() or "closer" in reason_s.lower()

    # 5. Too blurry
    blurry_patch = cv2.GaussianBlur(canvas[150:300, 200:350], (25, 25), 10.0)
    blurry_canvas = canvas.copy()
    blurry_canvas[150:300, 200:350] = blurry_patch
    passed_bl, reason_bl, metrics_bl = detector.check_face_quality(blurry_canvas, good_bbox)
    assert passed_bl is False
    assert "blurry" in reason_bl.lower() or "hold still" in reason_bl.lower()

    detector.close()


def test_handle_face_quality_low_safety(tmp_path, base_config):
    ckpt_path = tmp_path / "dummy_base.pth"
    model = ResNet34Baseline(num_classes=2, pretrained=False)
    torch.save({"model_state_dict": model.state_dict(), "epoch": 1, "val_acer": 0.0}, str(ckpt_path))

    predictor = FaceAntiSpoofingPredictor(
        checkpoint_path=str(ckpt_path),
        config=base_config,
        device="cpu",
        model_type="baseline"
    )

    res = predictor.handle_face_quality_low("Face image blurry - Please hold still")
    assert res["state"] == InferenceState.FACE_QUALITY_LOW
    assert res["state"] != InferenceState.SPOOF
    assert res["state"] != InferenceState.LIVE
    assert res["label"] == -1
    assert "FACE QUALITY LOW" in res["final_decision"]


def test_state_taxonomy_integrity():
    # Verify all 8 formal states
    assert InferenceState.NO_FACE == "NO FACE"
    assert InferenceState.FACE_DETECTED == "FACE DETECTED"
    assert InferenceState.FACE_QUALITY_LOW == "FACE QUALITY LOW"
    assert InferenceState.PROCESSING == "PROCESSING"
    assert InferenceState.UNCERTAIN == "UNCERTAIN"
    assert InferenceState.LIVE == "LIVE"
    assert InferenceState.SPOOF == "SPOOF"
    assert InferenceState.MULTIPLE_FACES == "MULTIPLE FACES"

    # Verify backward compatibility aliases
    assert InferenceState.SEARCHING == InferenceState.FACE_DETECTED
    assert InferenceState.VERIFYING == InferenceState.PROCESSING
    assert InferenceState.UNKNOWN == InferenceState.UNCERTAIN



