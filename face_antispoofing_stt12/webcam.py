#!/usr/bin/env python3
"""
Real-time Face Anti-Spoofing Webcam Demo for Access Control & Attendance Systems
Author: Team STT 12 - Face Anti-Spoofing

Enhanced with:
- MediaPipe BlazeFace Detector with continuous confidence & 6 facial landmarks
- Anatomical landmark geometry & Laplacian blur verification
- Dual-threshold calibrated inference & 7-state Hysteresis State Machine
- States: [LIVE], [SPOOF], [VERIFYING], [UNKNOWN], [SEARCHING], [MULTIPLE_FACES], [NO FACE]
- Anti-flicker temporal probability smoothing & bounding box stabilization
- Deep Debug HUD overlay (Toggle with 'D' key)
"""

import sys
import argparse
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from src.inference import FaceAntiSpoofingPredictor, InferenceState
from src.face_detection import FaceDetector, crop_face_with_margin, DetectedFace
from src.utils import load_config, setup_logger, FPSCounter


def draw_debug_hud(
    frame: np.ndarray,
    res: dict,
    face: Optional[DetectedFace],
    current_fps: float,
    model_type: str,
    checkpoint_name: str,
    detector_backend: str,
    threshold_live: float,
    threshold_spoof: float,
    expanded_box: Optional[Tuple[int, int, int, int]] = None
):
    """Renders a semi-transparent Deep Debug telemetry overlay."""
    h, w = frame.shape[:2]
    hud_w = 370
    hud_h = 285
    x1 = max(10, w - hud_w - 20)
    y1 = 65
    x2 = x1 + hud_w
    y2 = y1 + hud_h

    # Create semi-transparent background panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (18, 18, 22), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 90, 100), 1)

    # Header
    cv2.putText(frame, "=== FAS DEEP DEBUG TELEMETRY ===", (x1 + 14, y1 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 230, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, "Press 'D' to toggle HUD", (x1 + 215, y1 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1, cv2.LINE_AA)
    cv2.line(frame, (x1 + 10, y1 + 30), (x2 - 10, y1 + 30), (60, 60, 70), 1)

    # Telemetry Rows
    det_conf = (face.confidence * 100.0) if face else 0.0
    num_lms = len(face.landmarks) if (face and face.landmarks) else 0
    blur_score = face.blur_score if face else 0.0
    blur_tag = "Sharp" if blur_score >= 20.0 else "Blurry"
    bright_score = getattr(face, "brightness_score", 128.0) if face else 0.0
    latency_ms = res.get("inference_latency_ms", 0.0)
    stable_cnt = res.get("stable_frame_count", 0)
    state_str = str(res.get("state", "UNCERTAIN"))

    bbox_str = f"({expanded_box[0]}, {expanded_box[1]}, {expanded_box[2]-expanded_box[0]}, {expanded_box[3]-expanded_box[1]})" if expanded_box else "N/A"

    lines = [
        ("Model / Checkpoint:", f"{model_type.upper()} ({checkpoint_name[:18]})", (255, 255, 255)),
        ("Detector / Conf:", f"{detector_backend.upper()} | {det_conf:.1f}%", (220, 220, 220)),
        ("BBox (x,y,w,h):", bbox_str, (200, 200, 200)),
        ("Facial Landmarks:", f"{num_lms}/6 points ({'OK' if num_lms >= 4 else 'N/A'})", (220, 220, 220)),
        ("Lighting / Brightness:", f"{bright_score:.0f}/255 ({'OK' if 45 <= bright_score <= 225 else 'Low Quality'})", (100, 255, 100) if 45 <= bright_score <= 225 else (50, 150, 255)),
        ("Laplacian Blur:", f"{blur_score:.1f} ({blur_tag})", (100, 255, 100) if blur_score >= 20 else (50, 150, 255)),
        ("Raw Live / Spoof:", f"{res.get('raw_live_prob', 0)*100:.1f}% / {res.get('raw_spoof_prob', 0)*100:.1f}%", (255, 215, 0)),
        ("Smooth Live / Spoof:", f"{res.get('live_prob', 0)*100:.1f}% / {res.get('spoof_prob', 0)*100:.1f}%", (0, 255, 255)),
        ("Dual Thresholds:", f"Live<={threshold_live:.2f} | Spoof>={threshold_spoof:.2f}", (180, 180, 240)),
        ("State / Stable Cnt:", f"{state_str} ({stable_cnt} frames)", (0, 255, 0) if state_str == "LIVE" else ((0, 0, 255) if state_str == "SPOOF" else (0, 215, 255))),
        ("Performance / FPS:", f"{latency_ms:.2f} ms | {current_fps:.1f} FPS", (220, 255, 220)),
    ]

    curr_y = y1 + 50
    for label, val, color in lines:
        cv2.putText(frame, label, (x1 + 14, curr_y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1, cv2.LINE_AA)
        cv2.putText(frame, val, (x1 + 165, curr_y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
        curr_y += 22


def run_webcam(
    checkpoint_path: Optional[str] = None,
    config_path: str = "configs/config.yaml",
    camera_id: int = 0,
    model_type: str = "baseline",
    detector_backend: str = "auto",
    attendance_mode: bool = True,
    show_debug_hud: bool = False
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

    # Open Camera with error recovery (supports USB camera ID 0, 1..., IP stream URL, or Video File path)
    cam_source = camera_id
    is_video_file = False
    if isinstance(camera_id, str):
        if camera_id.isdigit():
            cam_source = int(camera_id)
        elif camera_id.startswith(("http://", "https://", "rtsp://")):
            cam_source = camera_id
        else:
            cam_source = camera_id
            is_video_file = True

    if isinstance(cam_source, int):
        cap = cv2.VideoCapture(cam_source, cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY)
        if not cap.isOpened():
            cap = cv2.VideoCapture(cam_source)
    else:
        if is_video_file:
            logger.info(f"[*] Opening offline video file: {cam_source}")
        else:
            logger.info(f"[*] Opening network camera stream: {cam_source}")
        cap = cv2.VideoCapture(cam_source)

    if not cap.isOpened():
        logger.error(f"Cannot open camera source '{camera_id}'. Check if camera is connected, URL is reachable, or file path exists.")
        sys.exit(1)

    # Configure resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    fps_counter = FPSCounter()
    window_name = "Face Anti-Spoofing Authentication System [STT 12]"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1080, 720)

    logger.info("[+] Camera initialized. Controls: [Q]=Exit, [R]=Reset, [T]=Switch Model, [D]=Toggle Debug HUD")

    consecutive_read_failures = 0
    debug_mode = show_debug_hud
    toast_message = f"ACTIVE MODEL: {model_type.upper()}"
    toast_timer = time.time() + 3.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                if is_video_file:
                    # Video file reached end -> Loop back to beginning for continuous testing
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    time.sleep(0.02)
                    ret, frame = cap.read()
                if not ret or frame is None or frame.size == 0:
                    consecutive_read_failures += 1
                    if consecutive_read_failures > 30:
                        logger.error("Persistent failure reading from video source. Terminating.")
                        break
                    time.sleep(0.03)
                    continue

            consecutive_read_failures = 0
            current_fps = fps_counter.tick()
            h, w = frame.shape[:2]

            # 1. Detect faces with geometric & landmark validation
            faces = detector.detect_faces(frame, attendance_mode=attendance_mode)
            valid_faces = [f for f in faces if f.is_valid]
            has_multi = detector.has_multiple_faces or (len(valid_faces) > 1 and attendance_mode)

            last_res = None
            last_primary_face = None
            last_expanded_box = None

            if not faces:
                # Handle No Face state
                last_res = predictor.handle_no_face()

                # Status Banner: No Face
                cv2.rectangle(frame, (0, 0), (w, 58), (20, 20, 20), -1)
                cv2.putText(
                    frame,
                    "STATUS: [NO FACE] - Please stand in front of camera",
                    (20, 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (180, 180, 180),
                    2,
                    cv2.LINE_AA
                )
                # Model badge on top right
                model_badge = f"MODEL: {model_type.upper()}"
                badge_color = (0, 230, 255) if model_type == "baseline" else (255, 140, 0)
                (bw, bh), _ = cv2.getTextSize(model_badge, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
                cv2.putText(frame, model_badge, (w - bw - 20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.62, badge_color, 2, cv2.LINE_AA)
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

                    # Check Face Quality before submitting to Anti-Spoofing Model
                    if not getattr(face, "quality_passed", True):
                        res = predictor.handle_face_quality_low(
                            reason=face.quality_reason,
                            quality_metrics={"blur_score": face.blur_score, "brightness_score": getattr(face, "brightness_score", 128.0)}
                        )
                        state = res["state"]
                        live_prob = 0.0
                        spoof_prob = 0.0
                        conf_pct = 0.0
                        box_color = (0, 140, 255)       # Quality Low: Vibrant Orange
                        status_text = res["final_decision"]
                        status_color = (0, 140, 255)
                        tag_title = "QUALITY LOW"

                        # Expand box for visual representation
                        expanded_box = (
                            max(0, face.left - int(face.width * 0.15)),
                            max(0, face.top - int(face.height * 0.15)),
                            min(w, face.right + int(face.width * 0.15)),
                            min(h, face.bottom + int(face.height * 0.15)),
                        )
                        if idx == 0:
                            last_res = res
                            last_primary_face = face
                            last_expanded_box = expanded_box
                    else:
                        # Crop face with 15% contextual boundary margin preserving 1:1 aspect ratio
                        cropped_face_bgr, expanded_box = crop_face_with_margin(
                            frame, (face.left, face.top, face.right, face.bottom), margin_ratio=0.15, target_size=(224, 224)
                        )

                        if cropped_face_bgr is None or cropped_face_bgr.size == 0:
                            continue

                        # Convert to RGB for Deep Learning inference
                        cropped_face_rgb = cv2.cvtColor(cropped_face_bgr, cv2.COLOR_BGR2RGB)
                        face_center = (int((face.left + face.right) / 2), int((face.top + face.bottom) / 2))

                        # 2. FAS Inference through Hysteresis State Machine
                        res = predictor.predict_face(
                            cropped_face_rgb,
                            detection_confidence=face.confidence,
                            face_center=face_center,
                            has_multiple_faces=has_multi
                        )
                        state = res["state"]
                        live_prob = res["live_prob"]
                        spoof_prob = res["spoof_prob"]
                        conf_pct = res["confidence"] * 100.0

                        if idx == 0:
                            last_res = res
                            last_primary_face = face
                            last_expanded_box = expanded_box

                        # 3. Visual Styling based on 8 States
                        if state == InferenceState.LIVE:
                            box_color = (40, 220, 40)        # Neon Green (BGR)
                            status_text = "[ACCESS GRANTED] Genuine Live Face Verified"
                            status_color = (40, 220, 40)
                            tag_title = f"LIVE ({live_prob*100:.1f}%)"
                        elif state == InferenceState.SPOOF:
                            box_color = (30, 30, 240)        # Crimson Red (BGR)
                            status_text = "[ACCESS DENIED] Spoof Attack Detected!"
                            status_color = (30, 30, 240)
                            tag_title = f"SPOOF ({spoof_prob*100:.1f}%)"
                        elif state == InferenceState.UNCERTAIN:
                            box_color = (0, 215, 255)       # Amber Yellow (BGR)
                            status_text = "[UNCERTAIN] Liveness Ambiguous - Please adjust lighting or distance"
                            status_color = (0, 215, 255)
                            tag_title = f"UNCERTAIN ({conf_pct:.0f}%)"
                        elif state == InferenceState.PROCESSING:
                            box_color = (230, 180, 40)       # Sky Cyan / Light Blue (BGR)
                            status_text = f"[PROCESSING] Analyzing Face ({res['history_length']}/{predictor.smooth_window})... Hold Still"
                            status_color = (230, 180, 40)
                            tag_title = f"PROCESSING ({conf_pct:.0f}%)"
                        elif state == InferenceState.FACE_DETECTED:
                            box_color = (180, 180, 180)      # Gray / Neutral
                            status_text = "[FACE DETECTED] Aligning face..."
                            status_color = (180, 180, 180)
                            tag_title = "FACE DETECTED"
                        elif state == InferenceState.MULTIPLE_FACES:
                            box_color = (0, 100, 255)       # Deep Orange (BGR)
                            status_text = "[ACCESS BLOCKED] MULTIPLE FACES DETECTED - 1 Person Only!"
                            status_color = (0, 100, 255)
                            tag_title = "MULTIPLE FACES"
                        elif state == InferenceState.FACE_QUALITY_LOW:
                            box_color = (0, 140, 255)       # Quality Low: Vibrant Orange
                            status_text = res["final_decision"]
                            status_color = (0, 140, 255)
                            tag_title = "QUALITY LOW"
                        else:  # Fallback
                            box_color = (0, 215, 255)
                            status_text = "[UNCERTAIN] Please hold still"
                            status_color = (0, 215, 255)
                            tag_title = "UNCERTAIN"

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
                        if state == InferenceState.FACE_QUALITY_LOW:
                            cv2.putText(
                                frame,
                                f"Quality: Blur={face.blur_score:.1f} | Brightness={getattr(face, 'brightness_score', 128.0):.0f}/255 | Action: {face.quality_reason}",
                                (20, 48),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.50,
                                (0, 200, 255),
                                1,
                                cv2.LINE_AA
                            )
                        elif state == InferenceState.MULTIPLE_FACES:
                            cv2.putText(
                                frame,
                                "Security Rule: Single-person authentication policy active",
                                (20, 48),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.52,
                                (180, 180, 240),
                                1,
                                cv2.LINE_AA
                            )
                        else:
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

                        # Model badge on top right
                        model_badge = f"MODEL: {model_type.upper()}"
                        badge_color = (0, 230, 255) if model_type == "baseline" else (255, 140, 0)
                        (bw, bh), _ = cv2.getTextSize(model_badge, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
                        cv2.putText(frame, model_badge, (w - bw - 20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.62, badge_color, 2, cv2.LINE_AA)
                    cv2.putText(frame, model_badge, (w - bw - 20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.62, badge_color, 2, cv2.LINE_AA)

            # On-screen Toast Notification (e.g. Model Switch)
            if time.time() < toast_timer:
                overlay_t = frame.copy()
                toast_w, toast_h = 460, 46
                tx1 = w // 2 - toast_w // 2
                ty1 = 70
                cv2.rectangle(overlay_t, (tx1, ty1), (tx1 + toast_w, ty1 + toast_h), (20, 20, 25), -1)
                cv2.addWeighted(overlay_t, 0.85, frame, 0.15, 0, frame)
                t_border_col = (0, 230, 255) if "BASELINE" in toast_message else (255, 140, 0)
                cv2.rectangle(frame, (tx1, ty1), (tx1 + toast_w, ty1 + toast_h), t_border_col, 2)
                cv2.putText(frame, toast_message, (tx1 + 18, ty1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (255, 255, 255), 2, cv2.LINE_AA)

            # Deep Debug HUD Overlay
            if debug_mode and last_res is not None:
                draw_debug_hud(
                    frame=frame,
                    res=last_res,
                    face=last_primary_face,
                    current_fps=current_fps,
                    model_type=model_type,
                    checkpoint_name=Path(checkpoint_path).name,
                    detector_backend=detector.active_backend,
                    threshold_live=predictor.threshold_live,
                    threshold_spoof=predictor.threshold_spoof,
                    expanded_box=last_expanded_box
                )

            # Bottom HUD: FPS, Architecture, Controls
            cv2.rectangle(frame, (0, h - 48), (w, h), (15, 15, 15), -1)
            hud_text = (
                f"FPS: {current_fps:.1f} | Model: {model_type.upper()} | "
                f"Detector: {detector.active_backend.upper()} | "
                f"Keys: [Q]=Exit  [R]=Reset  [T]=Switch Model  [D]=Toggle Debug HUD"
            )
            cv2.putText(
                frame,
                hud_text,
                (20, h - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (210, 210, 210),
                1,
                cv2.LINE_AA
            )

            cv2.imshow(window_name, frame)
            wait_delay = 33 if is_video_file else 1
            key = cv2.waitKey(wait_delay) & 0xFF
            if key in [ord("q"), ord("Q"), 27]:  # 27 = ESC
                break
            elif key in [ord("d"), ord("D")]:
                debug_mode = not debug_mode
                logger.info(f"[*] Deep Debug HUD {'ENABLED' if debug_mode else 'DISABLED'}")
            elif key in [ord("r"), ord("R")]:
                predictor.reset()
                detector.reset()
                toast_message = "STATE RESET COMPLETED"
                toast_timer = time.time() + 1.5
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
                    toast_message = f"SWITCHED TO: {model_type.upper()} MODEL"
                    toast_timer = time.time() + 2.5
                    logger.info(f"[*] Switched to model: {model_type.upper()} ({new_ckpt})")
                else:
                    logger.warning(f"Cannot switch: Checkpoint {new_ckpt} not found!")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        logger.info("[+] Webcam demo terminated cleanly and camera resources released.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time Face Anti-Spoofing Webcam Demo")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint path")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Config file path")
    parser.add_argument("--camera", type=str, default="0", help="Webcam device ID (0, 1) or IP stream URL (e.g. http://192.168.1.50:8080/video)")
    parser.add_argument("--model", type=str, default="baseline", choices=["fusion", "baseline"], help="Model type (default: baseline)")
    parser.add_argument("--detector", type=str, default="auto", choices=["auto", "mediapipe", "haar"], help="Face detector backend")
    parser.add_argument("--multi-face", action="store_true", help="Disable single-person attendance constraint to detect multiple faces")
    parser.add_argument("--debug", action="store_true", help="Start with Deep Debug HUD visible")
    args = parser.parse_args()

    run_webcam(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        camera_id=args.camera,
        model_type=args.model,
        detector_backend=args.detector,
        attendance_mode=not args.multi_face,
        show_debug_hud=args.debug
    )
