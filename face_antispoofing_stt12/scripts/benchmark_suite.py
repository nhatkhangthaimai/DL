#!/usr/bin/env python3
"""
12-Case Automated FAS Benchmark Suite
Executes the comprehensive real-world regression protocol specified in Section XI of Master Prompt:
  Case 1: Real Person Straight, No Glasses (Normal Light)
  Case 2: Real Person with Glasses / Reflection
  Case 3: Real Person in Low-Light Conditions
  Case 4: Real Person at Varied Distances (Close vs Far)
  Case 5: Printed Photo Attack (Paper Print)
  Case 6: Static Phone Screen Photo Attack
  Case 7: Phone Video Replay Attack
  Case 8: Laptop / Tablet Screen Replay Attack
  Case 9: Non-Face Clutter / Signboard / Furniture Objects
  Case 10: Empty Frame (No Face)
  Case 11: Multiple Faces in Attendance View
  Case 12: Blurry Face (Motion Blur / Defocus)

Outputs rigorous Markdown table with empirical results.
Author: AI Quality Assurance & Face Anti-Spoofing Researcher
"""

import os
import sys
import argparse
import time
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.face_detection import FaceDetector, crop_face_with_margin, DetectedFace
from src.inference import FaceAntiSpoofingPredictor, InferenceState
from src.utils import load_config


def extract_frames_from_video(video_path: Path, max_frames: int = 15) -> List[np.ndarray]:
    """Reads evenly sampled frames from raw video."""
    if not video_path.exists():
        return []
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []

    indices = np.linspace(0, total_frames - 1, min(max_frames, total_frames), dtype=int)
    frames = []
    curr_idx = 0
    while cap.isOpened() and len(frames) < len(indices):
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        if curr_idx in indices:
            frames.append(frame)
        curr_idx += 1
    cap.release()
    return frames


def build_synthetic_clutter(w: int = 640, h: int = 480, style: str = "signboard") -> np.ndarray:
    """Generates non-face objects such as door signs, abstract patterns, textures."""
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    if style == "signboard":
        canvas[:] = (235, 235, 230)
        cv2.rectangle(canvas, (80, 80), (560, 400), (40, 40, 180), -1)
        cv2.rectangle(canvas, (100, 100), (540, 380), (255, 255, 255), -1)
        cv2.putText(canvas, "SECURITY ACCESS", (130, 200), cv2.FONT_HERSHEY_DUPLEX, 1.2, (20, 20, 20), 3)
        cv2.putText(canvas, "AUTHORIZED ONLY", (140, 260), cv2.FONT_HERSHEY_DUPLEX, 1.0, (180, 20, 20), 2)
        cv2.circle(canvas, (320, 320), 30, (0, 150, 0), -1)
    elif style == "furniture":
        canvas[:] = (120, 100, 80)
        cv2.rectangle(canvas, (50, 150), (590, 450), (60, 50, 40), -1)
        cv2.circle(canvas, (150, 100), 40, (200, 200, 200), -1)
        cv2.line(canvas, (150, 140), (150, 250), (80, 80, 80), 5)
    else:
        # Abstract textures
        for y in range(0, h, 20):
            cv2.line(canvas, (0, y), (w, y), (y % 255, (y * 2) % 255, (y * 3) % 255), 2)
    return canvas


def run_benchmark_for_model(
    model_type: str = "baseline",
    config_path: str = "configs/config.yaml"
) -> List[Dict[str, Any]]:
    config = load_config(config_path)
    ckpt_path = root_dir / f"checkpoints/best_{model_type}_model.pth"
    
    # Initialize FAS predictor and detector
    predictor = FaceAntiSpoofingPredictor(
        checkpoint_path=str(ckpt_path),
        config=config,
        model_type=model_type
    )
    detector = FaceDetector(
        backend="mediapipe",
        min_size=(70, 70),
        min_confidence=0.60,
        smooth_boxes=False  # Clean independent evaluation
    )

    dataset_raw = Path("d:/DL/MSU-MFSD")
    if not dataset_raw.exists():
        dataset_raw = root_dir.parent / "MSU-MFSD"

    # Validation subject client034
    real_video_android = dataset_raw / "scene01/real/real_client034_android_SD_scene01.mp4"
    real_video_laptop = dataset_raw / "scene01/real/real_client034_laptop_SD_scene01.mov"
    attack_print_video = dataset_raw / "scene01/attack/attack_client034_android_SD_printed_photo_scene01.mp4"
    attack_phone_video = dataset_raw / "scene01/attack/attack_client034_android_SD_iphone_video_scene01.mp4"
    attack_ipad_video = dataset_raw / "scene01/attack/attack_client034_android_SD_ipad_video_scene01.mp4"

    # Pre-load frame banks
    real_android_frames = extract_frames_from_video(real_video_android, max_frames=12)
    real_laptop_frames = extract_frames_from_video(real_video_laptop, max_frames=12)
    attack_print_frames = extract_frames_from_video(attack_print_video, max_frames=12)
    attack_phone_frames = extract_frames_from_video(attack_phone_video, max_frames=12)
    attack_ipad_frames = extract_frames_from_video(attack_ipad_video, max_frames=12)

    cases_results = []

    def evaluate_case(
        case_id: int,
        case_name: str,
        frames: List[np.ndarray],
        expected_state: str,
        multi_face: bool = False,
        is_empty_or_filtered: bool = False
    ) -> Dict[str, Any]:
        predictor.reset()
        detector.reset()

        preds = []
        latencies = []
        live_probs = []
        spoof_probs = []

        for frame in frames:
            t0 = time.perf_counter()
            faces = detector.detect_faces(frame, attendance_mode=not multi_face)
            
            if is_empty_or_filtered:
                if not faces or not faces[0].is_valid:
                    res = predictor.handle_no_face()
                    preds.append(res["state"])
                    latencies.append((time.perf_counter() - t0) * 1000.0)
                    continue

            if not faces:
                res = predictor.handle_no_face()
                preds.append(res["state"])
                latencies.append((time.perf_counter() - t0) * 1000.0)
                continue

            primary_face = faces[0]
            if not primary_face.is_valid:
                preds.append("FILTERED")
                latencies.append((time.perf_counter() - t0) * 1000.0)
                continue

            # Check multiple faces
            has_multi = detector.has_multiple_faces or (len([f for f in faces if f.is_valid]) > 1)

            cropped, _ = crop_face_with_margin(
                frame, (primary_face.left, primary_face.top, primary_face.right, primary_face.bottom),
                margin_ratio=0.15, target_size=(224, 224)
            )
            if cropped is None:
                continue

            cropped_rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
            res = predictor.predict_face(
                cropped_rgb,
                detection_confidence=primary_face.confidence,
                has_multiple_faces=has_multi
            )
            preds.append(res["state"])
            live_probs.append(res["live_prob"])
            spoof_probs.append(res["spoof_prob"])
            latencies.append((time.perf_counter() - t0) * 1000.0)

        # Aggregate case outcome
        num_evaluated = len(preds)
        if num_evaluated == 0:
            final_pred = "ERROR"
            status = "FAIL"
        else:
            # Mode prediction or final stable prediction
            final_pred = max(set(preds), key=preds.count)
            
            if expected_state == "LIVE":
                status = "PASS" if final_pred in ["LIVE", "VERIFYING"] and np.mean(live_probs) >= 0.50 else "FAIL"
            elif expected_state == "SPOOF":
                status = "PASS" if final_pred in ["SPOOF", "UNKNOWN"] and np.mean(spoof_probs) >= 0.50 else "FAIL"
            elif expected_state == "MULTIPLE_FACES":
                status = "PASS" if "MULTIPLE_FACES" in preds else "FAIL"
            elif expected_state in ["FILTERED", "NO_FACE"]:
                status = "PASS" if final_pred in ["FILTERED", "NO_FACE"] else "FAIL"
            else:
                status = "PASS" if final_pred == expected_state else "FAIL"

        avg_live = float(np.mean(live_probs)) if live_probs else 0.0
        avg_spoof = float(np.mean(spoof_probs)) if spoof_probs else 0.0
        avg_lat = float(np.mean(latencies)) if latencies else 0.0

        return {
            "case_id": case_id,
            "case_name": case_name,
            "expected_state": expected_state,
            "actual_state": final_pred,
            "num_frames": num_evaluated,
            "avg_live_prob": round(avg_live, 4),
            "avg_spoof_prob": round(avg_spoof, 4),
            "avg_latency_ms": round(avg_lat, 2),
            "status": status
        }

    # -------------------------------------------------------------
    # CASE 1: Real Person Straight, No Glasses (Normal Lighting)
    # -------------------------------------------------------------
    c1_res = evaluate_case(1, "Real Person Straight (Normal)", real_android_frames, expected_state="LIVE")
    cases_results.append(c1_res)

    # -------------------------------------------------------------
    # CASE 2: Real Person with Simulated Glasses / Specular Highlight
    # -------------------------------------------------------------
    glasses_frames = []
    for f in real_android_frames:
        cf = f.copy()
        # Add specular glare on eye area
        h, w = cf.shape[:2]
        cv2.circle(cf, (w // 2 - 30, h // 2 - 20), 14, (255, 255, 255), -1)
        cv2.circle(cf, (w // 2 + 30, h // 2 - 20), 14, (255, 255, 255), -1)
        glasses_frames.append(cf)
    c2_res = evaluate_case(2, "Real Person with Glasses/Reflection", glasses_frames, expected_state="LIVE")
    cases_results.append(c2_res)

    # -------------------------------------------------------------
    # CASE 3: Real Person Low-Light Conditions
    # -------------------------------------------------------------
    lowlight_frames = [np.clip(f * 0.40, 0, 255).astype(np.uint8) for f in real_android_frames]
    c3_res = evaluate_case(3, "Real Person in Low Light (40% Lum)", lowlight_frames, expected_state="LIVE")
    cases_results.append(c3_res)

    # -------------------------------------------------------------
    # CASE 4: Real Person at Varied Distance (SD Camera)
    # -------------------------------------------------------------
    c4_res = evaluate_case(4, "Real Person Varied Distance (SD)", real_laptop_frames, expected_state="LIVE")
    cases_results.append(c4_res)

    # -------------------------------------------------------------
    # CASE 5: Printed Photo Attack (A4 Paper Print)
    # -------------------------------------------------------------
    c5_res = evaluate_case(5, "Printed Paper Photo Attack", attack_print_frames, expected_state="SPOOF")
    cases_results.append(c5_res)

    # -------------------------------------------------------------
    # CASE 6: Static Phone Screen Photo
    # -------------------------------------------------------------
    static_phone_frames = [attack_phone_frames[0].copy() for _ in range(8)] if attack_phone_frames else []
    c6_res = evaluate_case(6, "Static Phone Screen Photo", static_phone_frames, expected_state="SPOOF")
    cases_results.append(c6_res)

    # -------------------------------------------------------------
    # CASE 7: Phone Video Replay Attack
    # -------------------------------------------------------------
    c7_res = evaluate_case(7, "Phone Video Replay Attack", attack_phone_frames, expected_state="SPOOF")
    cases_results.append(c7_res)

    # -------------------------------------------------------------
    # CASE 8: Laptop / iPad Video Replay Attack
    # -------------------------------------------------------------
    c8_res = evaluate_case(8, "Laptop / iPad Screen Replay", attack_ipad_frames, expected_state="SPOOF")
    cases_results.append(c8_res)

    # -------------------------------------------------------------
    # CASE 9: Non-Face Clutter / Signboard / Furniture
    # -------------------------------------------------------------
    clutter_frames = [
        build_synthetic_clutter(style="signboard"),
        build_synthetic_clutter(style="furniture"),
        build_synthetic_clutter(style="abstract"),
        build_synthetic_clutter(style="signboard")
    ]
    c9_res = evaluate_case(9, "Non-Face Clutter / Signboards", clutter_frames, expected_state="FILTERED", is_empty_or_filtered=True)
    cases_results.append(c9_res)

    # -------------------------------------------------------------
    # CASE 10: Empty Frame (No Face Present)
    # -------------------------------------------------------------
    empty_frames = [np.ones((480, 640, 3), dtype=np.uint8) * 40 for _ in range(6)]
    c10_res = evaluate_case(10, "Empty Frame (No Face)", empty_frames, expected_state="NO_FACE", is_empty_or_filtered=True)
    cases_results.append(c10_res)

    # -------------------------------------------------------------
    # CASE 11: Multiple Faces in Attendance View
    # -------------------------------------------------------------
    multi_frames = []
    if real_android_frames and attack_print_frames:
        for f1, f2 in zip(real_android_frames[:6], attack_print_frames[:6]):
            # Place two faces side-by-side
            f1_resized = cv2.resize(f1, (480, 480))
            f2_resized = cv2.resize(f2, (480, 480))
            comb = np.hstack([f1_resized, f2_resized])
            multi_frames.append(comb)
    c11_res = evaluate_case(11, "Multiple Faces Present", multi_frames, expected_state="MULTIPLE_FACES")
    cases_results.append(c11_res)

    # -------------------------------------------------------------
    # CASE 12: Blurry Face (Motion / Defocus Blur)
    # -------------------------------------------------------------
    blurry_frames = [cv2.GaussianBlur(f, (31, 31), 15) for f in real_android_frames]
    # Defocus blurred face should be flagged as FILTERED or UNKNOWN
    c12_res = evaluate_case(12, "Heavy Motion Blur Face", blurry_frames, expected_state="FILTERED")
    cases_results.append(c12_res)

    return cases_results


def generate_markdown_report(results_dict: Dict[str, List[Dict[str, Any]]], save_path: str):
    """Formats 12-case benchmark results into professional GitHub Flavored Markdown."""
    lines = []
    lines.append("# Báo Cáo Kiểm Thử Thực Nghiệm 12 Kịch Bản (12-Case FAS Benchmark)")
    lines.append("\n**Mục tiêu:** Kiểm thử hồi quy toàn diện trên các kịch bản thực tế phức tạp từ khuôn mặt người thật, các đòn tấn công giả mạo (print, phone replay, iPad replay), nhiễu nền, kính mắt, điều kiện ánh sáng, mờ chuyển động và nhiều khuôn mặt cùng lúc.\n")

    for mtype, case_list in results_dict.items():
        lines.append(f"## Mô Hình: {mtype.upper()}\n")
        lines.append("| Case # | Kịch Bản Kiểm Thử | Kỳ Vọng (Expected) | Thực Tế (Actual) | Live Prob | Spoof Prob | Latency | Đánh Giá |")
        lines.append("|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|")

        pass_cnt = 0
        for c in case_list:
            tag = "✅ PASS" if c["status"] == "PASS" else "❌ FAIL"
            if c["status"] == "PASS":
                pass_cnt += 1
            live_str = f"{c['avg_live_prob']*100:.1f}%" if c['avg_live_prob'] > 0 else "N/A"
            spoof_str = f"{c['avg_spoof_prob']*100:.1f}%" if c['avg_spoof_prob'] > 0 else "N/A"
            lines.append(
                f"| Case {c['case_id']:02d} | {c['case_name']} | `{c['expected_state']}` | `{c['actual_state']}` | "
                f"{live_str} | {spoof_str} | {c['avg_latency_ms']:.1f} ms | {tag} |"
            )

        pass_rate = (pass_cnt / len(case_list)) * 100.0
        lines.append(f"\n**Tỷ lệ Đạt Chuẩn (Pass Rate):** `{pass_cnt}/{len(case_list)}` ({pass_rate:.1f}%)\n")

    report_text = "\n".join(lines)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"[+] Benchmark Markdown report written to: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Run 12-Case Benchmark")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    all_results = {}
    for mtype in ["baseline", "fusion"]:
        print(f"\n[*] Running 12-case benchmark for {mtype.upper()}...")
        all_results[mtype] = run_benchmark_for_model(model_type=mtype, config_path=args.config)

    # Save JSON
    json_path = root_dir / "results/benchmark_12_cases.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=4)
    print(f"[+] Benchmark raw metrics saved to: {json_path}")

    # Generate Markdown Report
    md_path = root_dir / "results/benchmark_12_cases.md"
    generate_markdown_report(all_results, str(md_path))


if __name__ == "__main__":
    main()
