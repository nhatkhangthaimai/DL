import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch
from src.inference import FaceAntiSpoofingPredictor
from src.utils import load_config

config = load_config('configs/config.yaml')
p_base = FaceAntiSpoofingPredictor('checkpoints/best_baseline_model.pth', config=config, model_type='baseline')
p_fus = FaceAntiSpoofingPredictor('checkpoints/best_fusion_model.pth', config=config, model_type='fusion')

crop = cv2.imread('results/diagnose_noglasses_crop.jpg')
rgb_orig = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

r_orig_b = p_base.predict_face(rgb_orig)
r_orig_f = p_fus.predict_face(rgb_orig)
print("=== 1. Original Image 3 (Cold monitor light, washed out) ===")
print(f"Baseline -> Live: {r_orig_b['raw_live_prob']*100:.1f}% | Spoof: {r_orig_b['raw_spoof_prob']*100:.1f}%")
print(f"Fusion   -> Live: {r_orig_f['raw_live_prob']*100:.1f}% | Spoof: {r_orig_f['raw_spoof_prob']*100:.1f}%")

# Test color balance
hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.float32)
# Warm hue shift and boost saturation
hsv[:, :, 0] = np.clip(hsv[:, :, 0] * 0.4 + 10, 0, 179) # shift hue from cold 82 towards warm 25-35
hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 2.2, 0, 255)       # boost washed out saturation from 50 to ~110
hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 0.90, 0, 255)      # reduce monitor overexposure glare

warmed = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
p_base.reset()
r_warm_b = p_base.predict_face(warmed)
p_fus.reset()
r_warm_f = p_fus.predict_face(warmed)

print("\n=== 2. With Natural Warm White-Balance & Skin Saturation Restored ===")
print(f"Baseline -> Live: {r_warm_b['raw_live_prob']*100:.1f}% | Spoof: {r_warm_b['raw_spoof_prob']*100:.1f}%")
print(f"Fusion   -> Live: {r_warm_f['raw_live_prob']*100:.1f}% | Spoof: {r_warm_f['raw_spoof_prob']*100:.1f}%")
