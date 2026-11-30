import cv2
import glob
import os

files = [
    r'C:/Users/SP-ONE/.gemini/antigravity/brain/d43ad4cb-e053-4f2d-996b-9d0a7fdb05ac/.user_uploaded/media_1796046762465_03cb81c5.jpg',
    r'C:/Users/SP-ONE/.gemini/antigravity/brain/d43ad4cb-e053-4f2d-996b-9d0a7fdb05ac/.user_uploaded/media_1796047067189_a6a58a46.jpg',
    r'C:/Users/SP-ONE/.gemini/antigravity/brain/d43ad4cb-e053-4f2d-996b-9d0a7fdb05ac/.user_uploaded/media_1796047543925_1f691675.jpg',
    r'C:/Users/SP-ONE/.gemini/antigravity/brain/d43ad4cb-e053-4f2d-996b-9d0a7fdb05ac/.user_uploaded/media_1796047584571_ac8dfd71.jpg',
    r'C:/Users/SP-ONE/.gemini/antigravity/brain/d43ad4cb-e053-4f2d-996b-9d0a7fdb05ac/.user_uploaded/media_1796047594050_25836368.jpg',
    r'C:/Users/SP-ONE/.gemini/antigravity/brain/d43ad4cb-e053-4f2d-996b-9d0a7fdb05ac/.user_uploaded/media_1796047605272_50981832.jpg'
]

for p in files:
    img = cv2.imread(p)
    name = os.path.basename(p)
    print(f"=== {name} ===")
    # Let's check status bar colors and bounding box color
    # The banner is at top y in [10, 60]
    # Let's check top right text region (MODEL: BASELINE or FUSION)
    # top right is around x in [800, 1000], y in [10, 50]
    # Let's save a small summary
    print(f"Loaded successfully, shape: {img.shape}")
