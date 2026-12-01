import sys
sys.path.insert(0, ".")
import cv2
import torch
import numpy as np
import os
import yaml
from src.inference import FaceAntiSpoofingPredictor
from src.face_detection import FaceDetector, crop_face_with_margin

# Initialize baseline predictor
pred_base = FaceAntiSpoofingPredictor(
    checkpoint_path="checkpoints/best_baseline_model.pth",
    model_type="baseline"
)

# Initialize fusion predictor
pred_fuse = FaceAntiSpoofingPredictor(
    checkpoint_path="checkpoints/best_fusion_model.pth",
    model_type="fusion"
)

detector = FaceDetector(backend="mediapipe", min_confidence=0.5)

test_imgs = [
    ("Turn 8: glasses (orig)", r'C:/Users/SP-ONE/.gemini/antigravity/brain/d43ad4cb-e053-4f2d-996b-9d0a7fdb05ac/.user_uploaded/media_1796046762465_03cb81c5.jpg'),
    ("Turn 9: no glasses (orig)", r'C:/Users/SP-ONE/.gemini/antigravity/brain/d43ad4cb-e053-4f2d-996b-9d0a7fdb05ac/.user_uploaded/media_1796047067189_a6a58a46.jpg'),
    ("Turn 10-1: Baseline + glasses", r'C:/Users/SP-ONE/.gemini/antigravity/brain/d43ad4cb-e053-4f2d-996b-9d0a7fdb05ac/.user_uploaded/media_1796047543925_1f691675.jpg'),
    ("Turn 10-2: Baseline + no glasses", r'C:/Users/SP-ONE/.gemini/antigravity/brain/d43ad4cb-e053-4f2d-996b-9d0a7fdb05ac/.user_uploaded/media_1796047584571_ac8dfd71.jpg'),
    ("Turn 10-3: Baseline + glasses", r'C:/Users/SP-ONE/.gemini/antigravity/brain/d43ad4cb-e053-4f2d-996b-9d0a7fdb05ac/.user_uploaded/media_1796047594050_25836368.jpg'),
    ("Turn 10-4: Fusion + glasses", r'C:/Users/SP-ONE/.gemini/antigravity/brain/d43ad4cb-e053-4f2d-996b-9d0a7fdb05ac/.user_uploaded/media_1796047605272_50981832.jpg')
]

print(f"{'Image':<32} | {'Base Live%':<12} | {'Base Pred':<10} | {'Fuse Live%':<12} | {'Fuse Pred':<10}")
print("-" * 88)

for desc, path in test_imgs:
    img = cv2.imread(path)
    if img is None:
        continue
    h, w = img.shape[:2]
    content = img[80:h-40, :]
    faces = detector.detect_faces(content)
    if not faces:
        faces = detector.detect_faces(img)
        content = img

    if faces:
        face = faces[0]
        crop_bgr, _ = crop_face_with_margin(content, face.bbox)
        crop_224 = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        
        pred_base.reset()
        res_base = pred_base.predict_face(crop_224)
        
        pred_fuse.reset()
        res_fuse = pred_fuse.predict_face(crop_224)
        
        b_live = res_base["raw_live_prob"] * 100
        b_label = res_base["label_name"]
        f_live = res_fuse["raw_live_prob"] * 100
        f_label = res_fuse["label_name"]
        
        print(f"{desc:<32} | {b_live:>10.2f}% | {b_label:<10} | {f_live:>10.2f}% | {f_label:<10}")
    else:
        print(f"{desc:<32} | No face detected")

detector.close()
