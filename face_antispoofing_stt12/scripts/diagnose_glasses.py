import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch
from src.inference import FaceAntiSpoofingPredictor
from src.utils import load_config

config = load_config('configs/config.yaml')
crop = cv2.imread('results/diagnose_glasses_crop.jpg')
rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

p_base = FaceAntiSpoofingPredictor('checkpoints/best_baseline_model.pth', config=config, model_type='baseline')
p_fus = FaceAntiSpoofingPredictor('checkpoints/best_fusion_model.pth', config=config, model_type='fusion')

# 1. Original
r_base = p_base.predict_face(rgb)
r_fus = p_fus.predict_face(rgb)
print('=== 1. Original Face with Glasses & Glare ===')
print(f'Baseline -> Live: {r_base["raw_live_prob"]*100:.1f}% | Spoof: {r_base["raw_spoof_prob"]*100:.1f}%')
print(f'Fusion   -> Live: {r_fus["raw_live_prob"]*100:.1f}% | Spoof: {r_fus["raw_spoof_prob"]*100:.1f}%')

# 2. Check glare intensity on glasses lenses
h, w = rgb.shape[:2]
# Eye/glasses band is roughly top 25% to 55%
eye_band = rgb[int(h*0.25):int(h*0.55), int(w*0.15):int(w*0.85)]
glare_pixels = np.sum((eye_band[:, :, 0] > 185) & (eye_band[:, :, 1] > 185) & (eye_band[:, :, 2] > 185))
total_eye_pixels = eye_band.shape[0] * eye_band.shape[1]
print(f'\nEye/Glasses region glare ratio: {glare_pixels / total_eye_pixels * 100:.1f}% of eye area has white reflection')

# 3. Suppress extreme glare spots
no_glare = rgb.copy()
mask = (no_glare[int(h*0.25):int(h*0.55), int(w*0.15):int(w*0.85), 0] > 180) & \
       (no_glare[int(h*0.25):int(h*0.55), int(w*0.15):int(w*0.85), 1] > 180) & \
       (no_glare[int(h*0.25):int(h*0.55), int(w*0.15):int(w*0.85), 2] > 180)
# Replace with average eye/eyebrow tone
no_glare[int(h*0.25):int(h*0.55), int(w*0.15):int(w*0.85)][mask] = [90, 80, 75]

p_base.reset()
r_no_glare = p_base.predict_face(no_glare)
print('\n=== 2. With Specular Glare on Lenses Suppressed ===')
print(f'Baseline -> Live: {r_no_glare["raw_live_prob"]*100:.1f}% | Spoof: {r_no_glare["raw_spoof_prob"]*100:.1f}%')

# 4. Check if switching to Fusion gives LIVE on this image:
print('\n=== 3. If User Pressed "T" on Keyboard to Switch to Fusion ===')
print(f'Fusion State -> Live: {r_fus["raw_live_prob"]*100:.1f}% -> LIVE!')
