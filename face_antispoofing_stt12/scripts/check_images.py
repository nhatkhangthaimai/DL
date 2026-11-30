import cv2
import glob
import os

files = glob.glob(r'C:/Users/SP-ONE/.gemini/antigravity/brain/d43ad4cb-e053-4f2d-996b-9d0a7fdb05ac/.user_uploaded/*.*')
for f in sorted(files):
    img = cv2.imread(f)
    if img is not None:
        print(f"{os.path.basename(f)}: shape={img.shape}")
