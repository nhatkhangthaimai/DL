import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from src.model import build_model
from src.inference import FaceAntiSpoofingPredictor
from src.utils import load_config, load_checkpoint
from src.preprocessing import get_image_transforms

config = load_config('configs/config.yaml')
model = build_model(config, model_type='baseline')
load_checkpoint('checkpoints/best_baseline_model.pth', model, device='cpu')
model.eval()

img3 = cv2.imread('results/diagnose_noglasses_crop.jpg')
rgb = cv2.cvtColor(img3, cv2.COLOR_BGR2RGB)
tf = get_image_transforms(224, is_train=False)
tensor = tf(rgb).unsqueeze(0)

gradients = []
activations = []

def backward_hook(module, grad_input, grad_output):
    gradients.append(grad_output[0])

def forward_hook(module, input, output):
    activations.append(output)

handle_f = model.layer4.register_forward_hook(forward_hook)
handle_b = model.layer4.register_full_backward_hook(backward_hook)

logits = model(tensor)
probs = F.softmax(logits, dim=1).detach().numpy()[0]
print(f'Logits: {logits.detach().numpy()[0]}')
print(f'Probability -> LIVE: {probs[0]*100:.2f}% | SPOOF: {probs[1]*100:.2f}%')

# Backward for Spoof class (class index 1)
model.zero_grad()
logits[0, 1].backward()

act = activations[0].detach().numpy()[0]  # [512, 7, 7]
grad = gradients[0].detach().numpy()[0]   # [512, 7, 7]
weights = np.mean(grad, axis=(1, 2))      # [512]

cam = np.zeros(act.shape[1:], dtype=np.float32)
for i, w in enumerate(weights):
    cam += w * act[i]

cam = np.maximum(cam, 0)
cam = cv2.resize(cam, (224, 224))
if np.max(cam) > 0:
    cam = cam / np.max(cam)

# Save heatmap overlay
heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
overlay = cv2.addWeighted(img3, 0.6, heatmap, 0.4, 0)
cv2.imwrite('results/gradcam_spoof_overlay.jpg', overlay)

# Find top activating regions
grid_y, grid_x = np.unravel_index(np.argmax(cam), cam.shape)
print(f'Peak Spoof activation at (Y={grid_y}, X={grid_x}) in 224x224')

# Regional distribution
print(f'Top region (Hair/Forehead/Background) mean CAM: {np.mean(cam[:75, :]):.3f}')
print(f'Mid region (Eyes/Nose) mean CAM:                 {np.mean(cam[75:150, :]):.3f}')
print(f'Bottom region (Cheeks/Mouth/Chin) mean CAM:      {np.mean(cam[150:, :]):.3f}')
print(f'Left/Right Background borders mean CAM:          {np.mean(cam[:, [0,1,2,3,4, -5,-4,-3,-2,-1]]):.3f}')

print("\n=== MARGIN SENSITIVITY TEST ===")
frame = cv2.imread(r'C:/Users/SP-ONE/.gemini/antigravity/brain/d43ad4cb-e053-4f2d-996b-9d0a7fdb05ac/.user_uploaded/media_1796047067189_a6a58a46.jpg')
from src.face_detection import crop_face_with_margin
bbox = (312, 200, 750, 638)

p_fus = FaceAntiSpoofingPredictor('checkpoints/best_fusion_model.pth', config=config, model_type='fusion')

for m in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]:
    crop_m, _ = crop_face_with_margin(frame, bbox, margin_ratio=m)
    rgb_m = cv2.cvtColor(crop_m, cv2.COLOR_BGR2RGB)
    model.eval()
    t_m = tf(rgb_m).unsqueeze(0)
    out_b = F.softmax(model(t_m), dim=1).detach().numpy()[0]
    
    p_fus.reset()
    out_f = p_fus.predict_face(rgb_m)
    print(f"Margin {m:.2f}: Baseline Live={out_b[0]*100:.1f}%, Spoof={out_b[1]*100:.1f}% | Fusion Live={out_f['raw_live_prob']*100:.1f}%, Spoof={out_f['raw_spoof_prob']*100:.1f}%")
