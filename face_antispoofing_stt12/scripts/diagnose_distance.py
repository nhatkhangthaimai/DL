import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from src.inference import FaceAntiSpoofingPredictor
from src.utils import load_config
from src.face_detection import crop_face_with_margin

config = load_config('configs/config.yaml')
frame = cv2.imread(r'C:/Users/SP-ONE/.gemini/antigravity/brain/d43ad4cb-e053-4f2d-996b-9d0a7fdb05ac/.user_uploaded/media_1796047067189_a6a58a46.jpg')
p_base = FaceAntiSpoofingPredictor('checkpoints/best_baseline_model.pth', config=config, model_type='baseline')
p_fus = FaceAntiSpoofingPredictor('checkpoints/best_fusion_model.pth', config=config, model_type='fusion')

bbox = (312, 200, 750, 638)

print("=== DISTANCE & CONTEXT EXPANSION TEST ===")
for m in [0.0, 0.15, 0.30, 0.45, 0.60, 0.80]:
    crop_ctx, _ = crop_face_with_margin(frame, bbox, margin_ratio=m)
    rgb = cv2.cvtColor(crop_ctx, cv2.COLOR_BGR2RGB)
    p_base.reset()
    r_b = p_base.predict_face(rgb)
    p_fus.reset()
    r_f = p_fus.predict_face(rgb)
    print(f"Margin {m:.2f}: Baseline Live={r_b['raw_live_prob']*100:.1f}%, Spoof={r_b['raw_spoof_prob']*100:.1f}% | Fusion Live={r_f['raw_live_prob']*100:.1f}%, Spoof={r_f['raw_spoof_prob']*100:.1f}%")
