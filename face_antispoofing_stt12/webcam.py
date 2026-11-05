#!/usr/bin/env python3
"""
Real-time Face Anti-Spoofing Webcam Demo for Access Control & Attendance Systems
Author: Team STT 12 - Face Anti-Spoofing

Enhanced with:
- MediaPipe Face Detector with continuous confidence & 6 facial landmarks
- Robust non-face object filtering
- Dual-threshold calibrated inference & Hysteresis State Machine
- States: [ACCESS GRANTED - LIVE], [ACCESS DENIED - SPOOF], [VERIFYING], [UNKNOWN], [NO FACE]
- Anti-flicker temporal probability smoothing & bounding box stabilization
"""

import sys
import argparse
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.inference import FaceAntiSpoofingPredictor, InferenceState
from src.face_detection import FaceDetector, crop_face_with_margin, DetectedFace
from src.utils import load_config, setup_logger, FPSCounter


def run_webcam(
    checkpoint_path: Optional[str] = None,
    config_path: str = "configs/config.yaml",
    camera_id: int = 0,
    model_type: str = "baseline",
    detector_backend: str = "auto",
    attendance_mode: bool = True
):
    logger = setup_logger("WebcamDemo", "logs/webcam.log")
    config = load_config(config_path)

    # Determine default checkpoint based on model_type if not specified
    if checkpoint_path is None:
        if model_type == "baseline":
            checkpoint_path = config.get("paths", {}).get("baseline_model_path", "checkpoints/best_baseline_model.pth")
        else:
            checkpoint_path = config.get("paths", {}).get("fusion_model_path", "checkpoints/best_fusion_model.pth")

    logger.info("=" * 65)
    logger.info("   LAUNCHING REALTIME FACE ANTI-SPOOFING WEBCAM DEMO")
    logger.info(f"   Model: {model_type.upper()} | Checkpoint: {checkpoint_path}")
    logger.info(f"   Detector: {detector_backend.upper()} | Attendance Mode: {attendance_mode}")
    logger.info("=" * 65)

    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        logger.error(
            f"Checkpoint not found at '{checkpoint_path}'.\n"
            f"Available checkpoints in 'checkpoints/' directory:\n"
            f"  - checkpoints/best_baseline_model.pth\n"
            f"  - checkpoints/best_fusion_model.pth"
        )
        sys.exit(1)

    # Initialize Face Detector
    det_cfg = config.get("detector", {})
    backend_to_use = detector_backend if detector_backend != "auto" else det_cfg.get("backend", "mediapipe")
    min_conf = float(det_cfg.get("min_confidence", 0.60))
    min_face_sz = int(det_cfg.get("min_face_size", 70))
    smooth_boxes = bool(det_cfg.get("smooth_boxes", True))

    detector = FaceDetector(
        backend=backend_to_use,
        min_size=(min_face_sz, min_face_sz),
        min_confidence=min_conf,
        smooth_boxes=smooth_boxes
    )
    logger.info(f"[+] Face Detector initialized with active backend: '{detector.active_backend}'")

    # Initialize FAS Predictor
    predictor = FaceAntiSpoofingPredictor(
        checkpoint_path=str(ckpt_file),
        config=config,
        model_type=model_type,
        smooth_window=config.get("inference", {}).get("smooth_window", 7),
        confirm_frames=config.get("inference", {}).get("confirm_frames", 4),
        hysteresis_frames=config.get("inference", {}).get("hysteresis_frames", 4)
    )
    logger.info(f"[+] FAS Predictor loaded on device '{predictor.device}'. "
                f"Dual Thresholds: Live<={predictor.threshold_live:.2f}, Spoof>={predictor.threshold_spoof:.2f}")

    # Open Camera with error recovery
    cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY)
    if not cap.isOpened():
        # Fallback without CAP_DSHOW
        cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        logger.error(f"Cannot open camera index {camera_id}. Check if webcam is connected or in use by another app.")
        sys.exit(1)

    # Configure resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    fps_counter = FPSCounter()
    window_name = "Face Anti-Spoofing Authentication System [STT 12]"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1080, 720)

    logger.info("[+] Camera initialized. Controls: 'Q'/'ESC' to Exit, 'R' to Reset State, 'T' to Toggle Model.")

    consecutive_read_failures = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            consecutive_read_failures += 1
            if consecutive_read_failures > 30:
                logger.error("Persistent failure reading from webcam. Terminating.")
                break
            time.sleep(0.03)
            continue

        consecutive_read_failures = 0
        current_fps = fps_counter.tick()
        h, w = frame.shape[:2]

        # 1. Detect faces with geometric & landmark validation
        faces = detector.detect_faces(frame, attendance_mode=attendance_mode)

        if not faces:
            # Handle No Face state
            res = predictor.handle_no_face()

            # Status Banner: No Face
            cv2.rectangle(frame, (0, 0), (w, 58), (20, 20, 20), -1)
            cv2.putText(
                frame,
                "STATUS: [NO FACE DETECTED] - Please stand in front of camera",
                (20, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (180, 180, 180),
                2,
                cv2.LINE_AA
            )
        else:
            # Process faces (attendance mode focuses on primary face)
            for idx, face in enumerate(faces):
                if not face.is_valid:
                    # Non-face object detected and rejected by geometric/landmark filter
                    ex1, ey1, ex2, ey2 = face.left, face.top, face.right, face.bottom
                    cv2.rectangle(frame, (ex1, ey1), (ex2, ey2), (0, 165, 255), 2)
                    warning_tag = f"FILTERED: {face.reason[:24]}"
                    cv2.putText(frame, warning_tag, (ex1, max(ey1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
                    continue

                # Crop face with 15% contextual boundary margin
                cropped_face_bgr, expanded_box = crop_face_with_margin(
                    frame, (face.left, face.top, face.right, face.bottom), margin_ratio=0.15, target_size=(224, 224)
                )

                if cropped_face_bgr is None or cropped_face_bgr.size == 0:
                    continue

                # Convert to RGB for Deep Learning inference
                cropped_face_rgb = cv2.cvtColor(cropped_face_bgr, cv2.COLOR_BGR2RGB)

                # 2. FAS Inference through Hysteresis State Machine
                res = predictor.predict_face(cropped_face_rgb)
                state = res["state"]
                live_prob = res["live_prob"]
                spoof_prob = res["spoof_prob"]
                conf_pct = res["confidence"] * 100.0

                # 3. Visual Styling based on State
                if state == InferenceState.LIVE:
                    box_color = (40, 220, 40)      # Neon Green (BGR)
                    status_text = "[ACCESS GRANTED] Genuine Live Face Verified"
                    status_color = (40, 220, 40)
                    tag_title = f"LIVE ({live_prob*100:.1f}%)"
                elif state == InferenceState.SPOOF:
                    box_color = (30, 30, 240)      # Crimson Red (BGR)
                    status_text = "[ACCESS DENIED] Spoof Attack Detected!"
                    status_color = (30, 30, 240)
                    tag_title = f"SPOOF ({spoof_prob*100:.1f}%)"
                elif state == InferenceState.VERIFYING:
                    box_color = (230, 180, 40)     # Sky Cyan / Light Blue (BGR)
                    status_text = f"[VERIFYING] Analyzing Face ({res['history_length']}/{predictor.smooth_window})... Hold Still"
                    status_color = (230, 180, 40)
                    tag_title = f"VERIFYING ({conf_pct:.0f}%)"
                else:  # UNKNOWN
                    box_color = (0, 165, 255)      # Amber / Orange (BGR)
                    status_text = "[UNKNOWN] Liveness Ambiguous - Please adjust lighting or distance"
                    status_color = (0, 165, 255)
                    tag_title = f"UNKNOWN ({conf_pct:.0f}%)"

                ex1, ey1, ex2, ey2 = expanded_box

                # Draw high-tech corner accents
                cv2.rectangle(frame, (ex1, ey1), (ex2, ey2), box_color, 2)
                corner_len = max(10, int((ex2 - ex1) * 0.16))
                # Top-left
                cv2.line(frame, (ex1, ey1), (ex1 + corner_len, ey1), box_color, 4)
                cv2.line(frame, (ex1, ey1), (ex1, ey1 + corner_len), box_color, 4)
                # Top-right
                cv2.line(frame, (ex2, ey1), (ex2 - corner_len, ey1), box_color, 4)
                cv2.line(frame, (ex2, ey1), (ex2, ey1 + corner_len), box_color, 4)
                # Bottom-left
                cv2.line(frame, (ex1, ey2), (ex1 + corner_len, ey2), box_color, 4)
                cv2.line(frame, (ex1, ey2), (ex1, ey2 - corner_len), box_color, 4)
                # Bottom-right
                cv2.line(frame, (ex2, ey2), (ex2 - corner_len, ey2), box_color, 4)
                cv2.line(frame, (ex2, ey2), (ex2, ey2 - corner_len), box_color, 4)

                # Draw facial landmark points if available
                if face.landmarks:
                    for lm_name, (lx, ly) in face.landmarks.items():
                        cv2.circle(frame, (lx, ly), 3, (0, 255, 255), -1, cv2.LINE_AA)

                # Primary face label tag
                (tw, th), _ = cv2.getTextSize(tag_title, cv2.FONT_HERSHEY_SIMPLEX, 0.70, 2)
                tag_y = max(ey1 - 10, th + 12)
                cv2.rectangle(frame, (ex1, tag_y - th - 8), (ex1 + tw + 14, tag_y + 4), box_color, -1)
                cv2.putText(
                    frame,
                    tag_title,
                    (ex1 + 7, tag_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.70,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                # Attendance Gate Top Banner (for primary face)
                if idx == 0:
                    cv2.rectangle(frame, (0, 0), (w, 58), (15, 15, 15), -1)
                    cv2.putText(
                        frame,
                        f"STATUS: {status_text}",
                        (20, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.68,
                        status_color,
                        2,
                        cv2.LINE_AA
                    )
                    cv2.putText(
                        frame,
                        f"Live Prob: {live_prob*100:.1f}% | Spoof Prob: {spoof_prob*100:.1f}% | Stability: {res['stability_score']*100:.0f}%",
                        (20, 48),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (210, 210, 210),
                        1,
                        cv2.LINE_AA
                    )

        # Bottom HUD: FPS, Architecture, Controls
        cv2.rectangle(frame, (0, h - 48), (w, h), (15, 15, 15), -1)
        hud_text = (
            f"FPS: {current_fps:.1f} | Model: {model_type.upper()} | "
            f"Detector: {detector.active_backend.upper()} | "
            f"Keys: [Q]=Exit  [R]=Reset State  [T]=Switch Model"
        )
        cv2.putText(
            frame,
            hud_text,
            (20, h - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (210, 210, 210),
            1,
            cv2.LINE_AA
        )

        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in [ord("q"), ord("Q"), 27]:  # 27 = ESC
            break
        elif key in [ord("r"), ord("R")]:
            predictor.reset()
            detector.reset()
            logger.info("[*] State machine and temporal filters reset.")
        elif key in [ord("t"), ord("T")]:
            # Toggle between baseline and fusion model
            new_model = "fusion" if model_type == "baseline" else "baseline"
            new_ckpt = config.get("paths", {}).get(f"{new_model}_model_path", f"checkpoints/best_{new_model}_model.pth")
            if Path(new_ckpt).exists():
                model_type = new_model
                checkpoint_path = new_ckpt
                predictor = FaceAntiSpoofingPredictor(
                    checkpoint_path=str(new_ckpt),
                    config=config,
                    model_type=model_type,
                    smooth_window=config.get("inference", {}).get("smooth_window", 7)
                )
                logger.info(f"[*] Switched to model: {model_type.upper()} ({new_ckpt})")
            else:
                logger.warning(f"Cannot switch: Checkpoint {new_ckpt} not found!")

    cap.release()
    cv2.destroyAllWindows()
    logger.info("[+] Webcam demo terminated cleanly.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time Face Anti-Spoofing Webcam Demo")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint path")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Config file path")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device ID (default: 0)")
    parser.add_argument("--model", type=str, default="baseline", choices=["fusion", "baseline"], help="Model type (default: baseline)")
    parser.add_argument("--detector", type=str, default="auto", choices=["auto", "mediapipe", "haar"], help="Face detector backend")
    parser.add_argument("--multi-face", action="store_true", help="Disable single-person attendance constraint to detect multiple faces")
    args = parser.parse_args()

    run_webcam(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        camera_id=args.camera,
        model_type=args.model,
        detector_backend=args.detector,
        attendance_mode=not args.multi_face
    )
