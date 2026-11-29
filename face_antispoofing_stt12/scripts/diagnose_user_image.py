#!/usr/bin/env python3
"""
Diagnostic script for inspecting user image false spoof prediction.
"""

import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.utils import load_config, get_device
from src.face_detection import FaceDetector, crop_face_with_margin
from src.inference import FaceAntiSpoofingPredictor

img_path = Path("C:/Users/SP-ONE/.gemini/antigravity/brain/d43ad4cb-e053-4f2d-996b-9d0a7fdb05ac/.user_uploaded/media_1795943666883_74641528.jpg")
if not img_path.exists():
    print(f"Error: {img_path} not found!")
    sys.exit(1)

img = cv2.imread(str(img_path))
H, W = img.shape[:2]
print(f"Loaded image: {W}x{H}")

config = load_config("configs/config.yaml")

# 1. Test Detectors
print("\n--- 1. Testing Face Detectors ---")
det_mp = FaceDetector(backend="mediapipe", min_size=(70, 70))
det_haar = FaceDetector(backend="haar", min_size=(70, 70))

faces_mp = det_mp.detect_faces(img, attendance_mode=True)
faces_haar = det_haar.detect_faces(img, attendance_mode=True)

print(f"MediaPipe detections: {len(faces_mp)}")
for i, f in enumerate(faces_mp):
    w_f = f.right - f.left
    h_f = f.bottom - f.top
    print(f"  MP Face {i}: ({f.left}, {f.top}, {f.right}, {f.bottom}), size={w_f}x{h_f}, conf={f.confidence:.2f}, valid={f.is_valid}, reason={f.reason}, blur={f.blur_score:.1f}")
    if f.landmarks:
        print(f"    Landmarks: {list(f.landmarks.keys())}")

print(f"Haar detections: {len(faces_haar)}")
for i, f in enumerate(faces_haar):
    w_f = f.right - f.left
    h_f = f.bottom - f.top
    print(f"  Haar Face {i}: ({f.left}, {f.top}, {f.right}, {f.bottom}), size={w_f}x{h_f}, conf={f.confidence:.2f}, valid={f.is_valid}, reason={f.reason}, blur={f.blur_score:.1f}")

# 2. Test Cropping
active_face = faces_mp[0] if faces_mp else (faces_haar[0] if faces_haar else None)
if active_face is None:
    print("No face detected!")
    sys.exit(1)

cropped_bgr, expanded_box = crop_face_with_margin(img, (active_face.left, active_face.top, active_face.right, active_face.bottom), margin_ratio=0.15, target_size=(224, 224))
cv2.imwrite("results/diagnose_crop.jpg", cropped_bgr)
print(f"\n--- 2. Crop Face with 15% margin ---")
print(f"Original bbox: ({active_face.left}, {active_face.top}, {active_face.right}, {active_face.bottom})")
print(f"Expanded bbox: {expanded_box}")
print(f"Cropped face saved to: results/diagnose_crop.jpg")

# 3. Test Baseline Model
print("\n--- 3. Testing Models on Cropped Face ---")
pred_baseline = FaceAntiSpoofingPredictor(
    checkpoint_path="checkpoints/best_baseline_model.pth",
    config=config,
    model_type="baseline"
)
cropped_rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
res_base = pred_baseline.predict_face(cropped_rgb, detection_confidence=active_face.confidence)
print(f"BASELINE MODEL PREDICTION:")
print(f"  Raw Live Prob:    {res_base['raw_live_prob']*100:.2f}%")
print(f"  Raw Spoof Prob:   {res_base['raw_spoof_prob']*100:.2f}%")
print(f"  Smoothed Live:    {res_base['live_prob']*100:.2f}%")
print(f"  Smoothed Spoof:   {res_base['spoof_prob']*100:.2f}%")
print(f"  State:            {res_base['state']}")
print(f"  Decision:         {res_base['final_decision']}")

# 4. Test Fusion Model
pred_fusion = FaceAntiSpoofingPredictor(
    checkpoint_path="checkpoints/best_fusion_model.pth",
    config=config,
    model_type="fusion"
)
res_fusion = pred_fusion.predict_face(cropped_rgb, detection_confidence=active_face.confidence)
print(f"\nFUSION MODEL PREDICTION:")
print(f"  Raw Live Prob:    {res_fusion['raw_live_prob']*100:.2f}%")
print(f"  Raw Spoof Prob:   {res_fusion['raw_spoof_prob']*100:.2f}%")
print(f"  Smoothed Live:    {res_fusion['live_prob']*100:.2f}%")
print(f"  Smoothed Spoof:   {res_fusion['spoof_prob']*100:.2f}%")
print(f"  State:            {res_fusion['state']}")
print(f"  Decision:         {res_fusion['final_decision']}")

# Also test without the screenshot's black status bar at top (in case screenshot itself includes webcam overlay)
# Note: The uploaded image is a screenshot of webcam.py!
# The person's face inside the screenshot:
print("\nNote: The uploaded image media_...jpg is a screenshot of the running webcam window.")
