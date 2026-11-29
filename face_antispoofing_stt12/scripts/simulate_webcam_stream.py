import cv2, sys
from pathlib import Path
sys.path.insert(0, 'd:/DL/face_antispoofing_stt12')
from src.utils import load_config
from src.inference import FaceAntiSpoofingPredictor

img = cv2.imread('results/diagnose_crop.jpg')
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
config = load_config('configs/config.yaml')

# 1. Baseline Simulation
pred_base = FaceAntiSpoofingPredictor(
    checkpoint_path='checkpoints/best_baseline_model.pth',
    config=config,
    model_type='baseline'
)

print('=== Simulating Baseline on User Face across 10 frames ===')
for i in range(1, 11):
    res = pred_base.predict_face(rgb, detection_confidence=0.92)
    print(f'Frame {i:02d}: State={res["state"]}, Live={res["live_prob"]*100:.1f}%, Spoof={res["spoof_prob"]*100:.1f}%, Decision={res["final_decision"]}')

# 2. Fusion Simulation
pred_fusion = FaceAntiSpoofingPredictor(
    checkpoint_path='checkpoints/best_fusion_model.pth',
    config=config,
    model_type='fusion'
)

print('\n=== Simulating Fusion on User Face across 10 frames ===')
for i in range(1, 11):
    res = pred_fusion.predict_face(rgb, detection_confidence=0.92)
    print(f'Frame {i:02d}: State={res["state"]}, Live={res["live_prob"]*100:.1f}%, Spoof={res["spoof_prob"]*100:.1f}%, Decision={res["final_decision"]}')
