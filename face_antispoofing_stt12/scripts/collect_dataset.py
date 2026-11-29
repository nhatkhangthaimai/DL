#!/usr/bin/env python3
"""
Consented Data Collection Tool for Real-World Face Anti-Spoofing Fine-Tuning
Enforces strict user consent compliance before recording any biometric frames.
Saves cropped 224x224 normalized face samples and structured metadata.

Author: Senior Deep Learning & MLOps Engineer
"""

import os
import sys
import argparse
import time
import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd

# Path setup
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.face_detection import FaceDetector, crop_face_with_margin
from src.utils import load_config, setup_logger


def ask_user_consent(subject_id: str) -> bool:
    """Explicit CLI user consent prompt."""
    print("\n" + "=" * 70)
    print("      BIOMETRIC DATA COLLECTION CONSENT VERIFICATION")
    print("=" * 70)
    print(f"Subject Identifier: {subject_id}")
    print("Purpose: Fine-tuning Face Anti-Spoofing Deep Learning model STT 12.")
    print("Data collected: Cropped facial patches (224x224) and capture telemetry.")
    print("Storage: Local disk only (face_antispoofing_stt12/data/custom/).")
    print("Privacy: Data will NOT be uploaded, shared publicly, or published.")
    print("=" * 70)
    response = input("Do you explicitly consent to recording facial samples for this session? (type 'YES' to proceed): ").strip()
    return response.upper() == "YES"


def run_collection(
    subject_id: str,
    label_name: str,
    attack_type: str,
    condition: str,
    camera_id: str = "0",
    output_dir: str = "data/custom",
    has_consent: bool = False
):
    if not has_consent:
        if not ask_user_consent(subject_id):
            print("[!] Collection aborted: User consent was not granted.")
            return

    # Numeric label mapping: LIVE = 0, SPOOF = 1
    label_num = 0 if label_name.lower() == "live" else 1

    save_subdir = Path(root_dir) / output_dir / f"{label_name.lower()}_{attack_type}"
    save_subdir.mkdir(parents=True, exist_ok=True)
    metadata_path = Path(root_dir) / output_dir / "metadata.csv"

    # Initialize Face Detector
    config = load_config(str(Path(root_dir) / "configs/config.yaml"))
    detector = FaceDetector(
        backend="mediapipe",
        min_size=(70, 70),
        min_confidence=0.60,
        smooth_boxes=True
    )

    # Open Camera
    cam_source = int(camera_id) if camera_id.isdigit() else camera_id
    if isinstance(cam_source, int):
        cap = cv2.VideoCapture(cam_source, cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY)
        if not cap.isOpened():
            cap = cv2.VideoCapture(cam_source)
    else:
        cap = cv2.VideoCapture(cam_source)

    if not cap.isOpened():
        print(f"[!] Cannot open camera: {camera_id}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    window_name = "Consented FAS Data Collector [STT 12]"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1080, 720)

    print("\n[+] Camera ready.")
    print("Controls:")
    print("  [SPACE] or [C] : Capture 1 single face sample")
    print("  [B]           : Burst capture 10 frames (1 per 100ms)")
    print("  [Q] or [ESC]  : Finish and Exit")

    captured_count = 0
    burst_remaining = 0
    last_burst_time = 0.0

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            time.sleep(0.02)
            continue

        h, w = frame.shape[:2]
        faces = detector.detect_faces(frame, attendance_mode=True)
        primary_face = faces[0] if (faces and faces[0].is_valid) else None

        # Visual indicator
        cv2.rectangle(frame, (0, 0), (w, 50), (20, 20, 20), -1)
        header_text = (
            f"Subject: {subject_id} | Type: {label_name.upper()} ({attack_type}) | "
            f"Cond: {condition} | Saved: {captured_count}"
        )
        cv2.putText(frame, header_text, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        do_capture = False
        if burst_remaining > 0:
            now = time.time()
            if now - last_burst_time >= 0.12:
                do_capture = True
                burst_remaining -= 1
                last_burst_time = now

        if primary_face:
            ex1, ey1, ex2, ey2 = primary_face.left, primary_face.top, primary_face.right, primary_face.bottom
            blur_ok = primary_face.blur_score >= 25.0
            box_col = (0, 255, 0) if blur_ok else (0, 165, 255)

            cv2.rectangle(frame, (ex1, ey1), (ex2, ey2), box_col, 2)
            qual_text = f"Blur: {primary_face.blur_score:.1f} ({'Sharp' if blur_ok else 'Low Sharpness'})"
            cv2.putText(frame, qual_text, (ex1, max(ey1 - 10, 25)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, box_col, 2)

            if do_capture:
                # Crop with 15% margin
                cropped, _ = crop_face_with_margin(frame, (ex1, ey1, ex2, ey2), margin_ratio=0.15, target_size=(224, 224))
                if cropped is not None and cropped.size > 0:
                    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
                    filename = f"{subject_id}_{label_name}_{attack_type}_{condition}_{ts}.png"
                    file_path = save_subdir / filename
                    cv2.imwrite(str(file_path), cropped)
                    captured_count += 1

                    # Append to metadata
                    rec = {
                        "filename": filename,
                        "relative_path": str(file_path.relative_to(root_dir)).replace("\\", "/"),
                        "subject_id": subject_id,
                        "label": label_num,
                        "label_name": label_name.upper(),
                        "attack_type": attack_type,
                        "condition": condition,
                        "blur_score": round(primary_face.blur_score, 2),
                        "timestamp": datetime.datetime.now().isoformat(),
                        "user_consent": True
                    }
                    meta_df = pd.DataFrame([rec])
                    if not metadata_path.exists():
                        meta_df.to_csv(metadata_path, index=False)
                    else:
                        meta_df.to_csv(metadata_path, mode="a", header=False, index=False)

                    # Flash effect on capture
                    cv2.rectangle(frame, (0, 0), (w, h), (255, 255, 255), 6)
        else:
            cv2.putText(frame, "Align single face inside camera view", (w//2 - 160, h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 2)

        # Bottom help
        cv2.rectangle(frame, (0, h - 35), (w, h), (20, 20, 20), -1)
        cv2.putText(frame, "Press [SPACE]/[C] = 1 Shot  |  [B] = Burst 10 Shots  |  [Q] = Exit",
                    (20, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)

        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in [ord("q"), ord("Q"), 27]:
            break
        elif key in [ord(" "), ord("c"), ord("C")]:
            if primary_face:
                do_capture = True
                burst_remaining = 0
                last_burst_time = time.time()
                # Trigger single shot logic directly
                cropped, _ = crop_face_with_margin(
                    frame, (primary_face.left, primary_face.top, primary_face.right, primary_face.bottom),
                    margin_ratio=0.15, target_size=(224, 224)
                )
                if cropped is not None and cropped.size > 0:
                    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
                    filename = f"{subject_id}_{label_name}_{attack_type}_{condition}_{ts}.png"
                    file_path = save_subdir / filename
                    cv2.imwrite(str(file_path), cropped)
                    captured_count += 1

                    rec = {
                        "filename": filename,
                        "relative_path": str(file_path.relative_to(root_dir)).replace("\\", "/"),
                        "subject_id": subject_id,
                        "label": label_num,
                        "label_name": label_name.upper(),
                        "attack_type": attack_type,
                        "condition": condition,
                        "blur_score": round(primary_face.blur_score, 2),
                        "timestamp": datetime.datetime.now().isoformat(),
                        "user_consent": True
                    }
                    meta_df = pd.DataFrame([rec])
                    if not metadata_path.exists():
                        meta_df.to_csv(metadata_path, index=False)
                    else:
                        meta_df.to_csv(metadata_path, mode="a", header=False, index=False)
                    print(f"[+] Saved sample #{captured_count}: {filename}")
        elif key in [ord("b"), ord("B")]:
            if primary_face and burst_remaining == 0:
                burst_remaining = 10
                last_burst_time = time.time()
                print("[*] Initiating burst capture of 10 frames...")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[+] Session ended. Total captured: {captured_count} samples.")
    if metadata_path.exists():
        print(f"[+] Metadata updated at: {metadata_path}")


def main():
    parser = argparse.ArgumentParser(description="Consented FAS Data Collector")
    parser.add_argument("--subject", type=str, default="client_custom_01", help="Subject identifier")
    parser.add_argument("--label", type=str, choices=["live", "spoof"], default="live", help="Sample category")
    parser.add_argument("--attack-type", type=str, default="genuine",
                        choices=["genuine", "phone_screen", "printed_photo", "laptop_replay"],
                        help="Attack type if spoof, or 'genuine' if live")
    parser.add_argument("--condition", type=str, default="normal_light_no_glasses",
                        help="Capture condition: e.g. normal_light_glasses, low_light, close_up")
    parser.add_argument("--camera", type=str, default="0", help="Webcam index or IP stream URL")
    parser.add_argument("--output-dir", type=str, default="data/custom", help="Output directory")
    parser.add_argument("--consent", action="store_true", help="Acknowledge informed consent via CLI flag")
    args = parser.parse_args()

    # Align attack_type if live
    if args.label == "live" and args.attack_type != "genuine":
        args.attack_type = "genuine"
    elif args.label == "spoof" and args.attack_type == "genuine":
        args.attack_type = "phone_screen"

    run_collection(
        subject_id=args.subject,
        label_name=args.label,
        attack_type=args.attack_type,
        condition=args.condition,
        camera_id=args.camera,
        output_dir=args.output_dir,
        has_consent=args.consent
    )


if __name__ == "__main__":
    main()

