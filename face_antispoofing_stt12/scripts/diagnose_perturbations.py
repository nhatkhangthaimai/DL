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

crop = cv2.imread('results/diagnose_noglasses_crop.jpg')
rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

print("=== PERTURBATION TESTING ON IMAGE 3 ===")

# 1. Flip
r_flip = p_base.predict_face(cv2.flip(rgb, 1))
print(f"Flipped: Live={r_flip['raw_live_prob']*100:.1f}%")

# 2. Scale
for sz in [160, 180, 200, 224, 256]:
    scaled = cv2.resize(cv2.resize(rgb, (sz, sz)), (224, 224))
    p_base.reset()
    r_sz = p_base.predict_face(scaled)
    print(f"Scale {sz}x{sz}: Live={r_sz['raw_live_prob']*100:.1f}%")

# 3. Brightness
for b in [0.6, 0.75, 0.9, 1.0, 1.1, 1.25]:
    adj = np.clip(rgb.astype(np.float32) * b, 0, 255).astype(np.uint8)
    p_base.reset()
    r_b = p_base.predict_face(adj)
    print(f"Brightness x{b:.2f}: Live={r_b['raw_live_prob']*100:.1f}%")

# 4. Gamma contrast correction
for g in [0.6, 0.8, 1.0, 1.2, 1.5]:
    gamma_corr = np.clip(((rgb / 255.0) ** g) * 255.0, 0, 255).astype(np.uint8)
    p_base.reset()
    r_g = p_base.predict_face(gamma_corr)
    print(f"Gamma {g:.1f}: Live={r_g['raw_live_prob']*100:.1f}%")
