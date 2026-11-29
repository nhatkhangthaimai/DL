import torch, cv2, sys
from pathlib import Path
sys.path.insert(0, 'd:/DL/face_antispoofing_stt12')
from src.utils import load_config, get_device
from src.model import build_model
from src.texture import get_lbp_extractor
from torchvision import transforms

img = cv2.imread('results/diagnose_crop.jpg')
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

config = load_config('configs/config.yaml')
device = get_device('cuda')

# Test Fusion internals
fusion_model = build_model(config, model_type='fusion').to(device)
ckpt = torch.load('checkpoints/best_fusion_model.pth', map_location=device, weights_only=False)
fusion_model.load_state_dict(ckpt['model_state_dict'])
fusion_model.eval()

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
rgb_tensor = transform(rgb).unsqueeze(0).to(device)

lbp_extractor = get_lbp_extractor(config)
lbp_feat = lbp_extractor.extract_features(rgb)
lbp_tensor = torch.tensor(lbp_feat, dtype=torch.float32).unsqueeze(0).to(device)

with torch.no_grad():
    deep_feat = fusion_model.extract_deep_features(rgb_tensor)
    lbp_norm = fusion_model.texture_bn(lbp_tensor)
    fused = torch.cat([deep_feat, lbp_norm], dim=1)
    logits = fusion_model.fusion_head(fused)
    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

print('Fusion logits:', logits.cpu().numpy()[0])
print(f'Fusion probs: Live={probs[0]*100:.2f}%, Spoof={probs[1]*100:.2f}%')
print('deep_feat norm:', torch.norm(deep_feat).item())
print('lbp_norm norm:', torch.norm(lbp_norm).item())
print('lbp_feat min/max/mean:', lbp_feat.min(), lbp_feat.max(), lbp_feat.mean())

# Test Baseline internals
baseline_model = build_model(config, model_type='baseline').to(device)
ckpt_b = torch.load('checkpoints/best_baseline_model.pth', map_location=device, weights_only=False)
baseline_model.load_state_dict(ckpt_b['model_state_dict'])
baseline_model.eval()

with torch.no_grad():
    b_logits = baseline_model(rgb_tensor)
    b_probs = torch.softmax(b_logits, dim=1).cpu().numpy()[0]
print('\nBaseline logits:', b_logits.cpu().numpy()[0])
print(f'Baseline probs: Live={b_probs[0]*100:.2f}%, Spoof={b_probs[1]*100:.2f}%')
