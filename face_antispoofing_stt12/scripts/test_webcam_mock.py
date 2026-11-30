"""
Webcam Mock Pipeline Verification Test
Author: Team STT 12
Tests complete pipeline without requiring physical webcam hardware.
Feeds:
1. Empty frame -> NO FACE state
2. Dark / low quality frame -> FACE QUALITY LOW state
3. User genuine face -> LIVE state (with Baseline model)
"""

import sys
import numpy as np
import cv2
from pathlib import Path

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

from src.utils import load_config
from src.face_detection import FaceDetector, crop_face_with_margin
from src.inference import FaceAntiSpoofingPredictor, InferenceState


def test_mock_pipeline():
    print("=" * 65)
    print("   RUNNING MOCK WEBCAM PIPELINE VERIFICATION")
    print("=" * 65)

    config = load_config(str(root_dir / "configs" / "config.yaml"))
    detector = FaceDetector(backend="auto", min_size=(70, 70), min_blur_score=18.0)
    predictor = FaceAntiSpoofingPredictor(
        checkpoint_path=str(root_dir / "checkpoints" / "best_baseline_model.pth"),
        config=config,
        model_type="baseline",
        confirm_frames=3,
        smooth_window=5
    )

    # -------------------------------------------------------------
    # Scenario 1: Empty Frame (No person)
    # -------------------------------------------------------------
    print("\n[Scenario 1] Testing Empty Frame (No face)...")
    empty_frame = np.full((480, 640, 3), 40, dtype=np.uint8)
    faces = detector.detect_faces(empty_frame)
    assert len(faces) == 0, "Empty frame should detect zero faces"
    res1 = predictor.handle_no_face()
    assert res1["state"] == InferenceState.NO_FACE
    assert res1["label"] == -1
    print(f" -> State: {res1['state']} | Decision: {res1['final_decision']} [PASS]")

    # -------------------------------------------------------------
    # Scenario 2: Low Quality Frame (Too dark)
    # -------------------------------------------------------------
    print("\n[Scenario 2] Testing Low Quality Frame (Too dark)...")
    dark_frame = np.full((480, 640, 3), 20, dtype=np.uint8)
    # Put mock bbox
    dark_bbox = (200, 150, 350, 300)
    q_passed, q_reason, metrics = detector.check_face_quality(dark_frame, dark_bbox)
    assert q_passed is False, "Dark frame must fail quality check"
    res2 = predictor.handle_face_quality_low(q_reason, metrics)
    assert res2["state"] == InferenceState.FACE_QUALITY_LOW
    assert res2["state"] != InferenceState.SPOOF
    assert res2["state"] != InferenceState.LIVE
    print(f" -> State: {res2['state']} | Decision: {res2['final_decision']} [PASS]")

    # -------------------------------------------------------------
    # Scenario 3: Real User Face Stream (media_1795943666883_74641528.jpg)
    # -------------------------------------------------------------
    print("\n[Scenario 3] Testing Real User Face Stream with Baseline Model...")
    user_crop_path = root_dir / "results" / "diagnose_crop.jpg"
    if user_crop_path.exists():
        user_img = cv2.imread(str(user_crop_path))
        user_rgb = cv2.cvtColor(user_img, cv2.COLOR_BGR2RGB)

        predictor.reset()
        results = []
        for f_idx in range(1, 6):
            res3 = predictor.predict_face(user_rgb, detection_confidence=0.92)
            results.append(res3)
            print(f" -> Frame {f_idx:02d}: State={res3['state']} | Live={res3['live_prob']*100:.1f}% | Decision={res3['final_decision']}")

        final_res = results[-1]
        assert final_res["state"] == InferenceState.LIVE, f"User face must reach LIVE state, got {final_res['state']}"
        assert final_res["live_prob"] >= 0.70, f"Live prob must be >= 70%, got {final_res['live_prob']}"
        print(f" -> Final Verdict: {final_res['state']} with {final_res['live_prob']*100:.1f}% Live confidence [PASS]")
    else:
        print(" -> Warning: results/diagnose_crop.jpg not found, skipping real face scenario")

    detector.close()
    print("\n" + "=" * 65)
    print("   ALL MOCK WEBCAM PIPELINE SCENARIOS PASSED SUCCESSFULLY!")
    print("=" * 65)


if __name__ == "__main__":
    test_mock_pipeline()
