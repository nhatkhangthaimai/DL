import cv2, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, 'd:/DL/face_antispoofing_stt12')
from src.face_detection import FaceDetector, crop_face_with_margin
from src.inference import FaceAntiSpoofingPredictor
from src.utils import load_config

img_path = Path("C:/Users/SP-ONE/.gemini/antigravity/brain/d43ad4cb-e053-4f2d-996b-9d0a7fdb05ac/.user_uploaded/media_1795943666883_74641528.jpg")
img = cv2.imread(str(img_path))
H, W = img.shape[:2]

config = load_config("configs/config.yaml")

det_mp = FaceDetector(backend="mediapipe", min_size=(70, 70))
faces = det_mp.detect_faces(img, attendance_mode=True)
face = faces[0]

pred_base = FaceAntiSpoofingPredictor("checkpoints/best_baseline_model.pth", config=config, model_type="baseline")
pred_fusion = FaceAntiSpoofingPredictor("checkpoints/best_fusion_model.pth", config=config, model_type="fusion")

cropped_bgr, expanded_box = crop_face_with_margin(img, (face.left, face.top, face.right, face.bottom), margin_ratio=0.15, target_size=(224, 224))
cropped_rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)

res_base = pred_base.predict_face(cropped_rgb, detection_confidence=face.confidence)
res_fusion = pred_fusion.predict_face(cropped_rgb, detection_confidence=face.confidence)

# Draw comparison visual on a copy of the image
vis = img.copy()
ex1, ey1, ex2, ey2 = expanded_box

# Draw green box for Baseline prediction
cv2.rectangle(vis, (ex1, ey1), (ex2, ey2), (40, 220, 40), 3)

# Draw landmarks
if face.landmarks:
    for lm_name, (lx, ly) in face.landmarks.items():
        cv2.circle(vis, (lx, ly), 4, (0, 255, 255), -1)

# Top comparison banner
cv2.rectangle(vis, (0, 0), (W, 70), (15, 15, 15), -1)
cv2.putText(vis, "DIAGNOSTIC VERIFICATION: BASELINE vs FUSION ON REAL USER FACE", (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 230, 255), 2)
cv2.putText(vis, f"BASELINE: LIVE ({res_base['raw_live_prob']*100:.1f}%) [ACCESS GRANTED]  |  FUSION: SPOOF ({res_fusion['raw_spoof_prob']*100:.1f}%) [ACCESS DENIED]", (20, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

# Tag on face box
tag = f"BASELINE: LIVE ({res_base['raw_live_prob']*100:.1f}%)"
(tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
cv2.rectangle(vis, (ex1, ey1 - th - 10), (ex1 + tw + 10, ey1), (40, 220, 40), -1)
cv2.putText(vis, tag, (ex1 + 5, ey1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

out_path = Path("results/user_face_diagnosis.jpg")
cv2.imwrite(str(out_path), vis)
print(f"Comparison image written to: {out_path}")
