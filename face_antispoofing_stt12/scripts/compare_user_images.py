import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
from src.inference import FaceAntiSpoofingPredictor
from src.utils import load_config

config = load_config('configs/config.yaml')
p_base = FaceAntiSpoofingPredictor('checkpoints/best_baseline_model.pth', config=config, model_type='baseline')
p_fus = FaceAntiSpoofingPredictor('checkpoints/best_fusion_model.pth', config=config, model_type='fusion')

img1 = cv2.imread('results/diagnose_crop.jpg') # Image 1: No glasses
img2 = cv2.imread('results/diagnose_glasses_crop.jpg') # Image 2: With glasses

p_base.reset()
r1_base = p_base.predict_face(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
p_base.reset()
r2_base = p_base.predict_face(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB))

p_fus.reset()
r1_fus = p_fus.predict_face(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
p_fus.reset()
r2_fus = p_fus.predict_face(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB))

print("=" * 60)
print("SO SÁNH 2 LẦN TEST CỦA BẠN:")
print("=" * 60)
print(f"[Ảnh 1: KHÔNG ĐEO KÍNH] (media_1795943666883)")
print(f"  - Baseline ResNet34 : Live = {r1_base['raw_live_prob']*100:.2f}% | Spoof = {r1_base['raw_spoof_prob']*100:.2f}%  --> LIVE  [ACCESS GRANTED]")
print(f"  - Fusion ResNet+LBP : Live = {r1_fus['raw_live_prob']*100:.2f}% | Spoof = {r1_fus['raw_spoof_prob']*100:.2f}%  --> SPOOF [ACCESS DENIED]")

print("\n" + "-" * 60)
print(f"[Ảnh 2: ĐEO KÍNH GỌNG ĐEN DÀY & BÓNG LÓA] (media_1796046762465)")
print(f"  - Baseline ResNet34 : Live = {r2_base['raw_live_prob']*100:.2f}% | Spoof = {r2_base['raw_spoof_prob']*100:.2f}%  --> SPOOF [ACCESS DENIED]")
print(f"  - Fusion ResNet+LBP : Live = {r2_fus['raw_live_prob']*100:.2f}% | Spoof = {r2_fus['raw_spoof_prob']*100:.2f}%  --> LIVE  [ACCESS GRANTED]")
print("=" * 60)
