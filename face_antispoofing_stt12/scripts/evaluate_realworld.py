#!/usr/bin/env python3
"""
Comprehensive Real-World Evaluation Suite for Face Anti-Spoofing
Author: Team STT 12

Evaluates 7 distinct scenarios on uncropped full-resolution raw video frames
from validation subjects (client034, client053, client054):
1. Genuine live face before camera (Live Access)
2. Printed photo attack (A4/A3 paper)
3. Phone screen replay attack (iPhone video replay)
4. Tablet / monitor replay attack (iPad HD video replay)
5. Varied illumination conditions (Low light, Normal, Glare/Bright)
6. Multiple camera distances (Close, Medium, Far)
7. Non-face background clutter / objects (Door signs, books, textures, room clutter)

Computes:
- Accuracy, APCER, BPCER, ACER
- Non-Face Object Rejection Rate (Detection stage precision)
- Detailed scenario breakdown and confidence distributions
- Saves results to results/realworld_eval_{model_type}.csv and .json
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import cv2
import numpy as np
import pandas as pd

base_dir = Path(__file__).resolve().parent.parent
if str(base_dir) not in sys.path:
    sys.path.insert(0, str(base_dir))

from src.utils import load_config, setup_logger
from src.face_detection import FaceDetector, crop_face_with_margin, DetectedFace
from src.inference import FaceAntiSpoofingPredictor, InferenceState


class RealWorldEvaluator:
    def __init__(
        self,
        checkpoint_path: str = "checkpoints/best_baseline_model.pth",
        config_path: str = "configs/config.yaml",
        model_type: str = "baseline",
        detector_backend: str = "auto"
    ):
        self.config_path = config_path
        self.config = load_config(config_path)
        self.model_type = model_type.lower()
        self.logger = setup_logger("RealWorldEval", f"logs/evaluate_realworld_{self.model_type}.log")

        # Initialize detector and predictor
        self.detector = FaceDetector(backend=detector_backend, min_size=(60, 60), smooth_boxes=True)
        self.predictor = FaceAntiSpoofingPredictor(
            checkpoint_path=checkpoint_path,
            config=self.config,
            model_type=self.model_type,
            smooth_window=7
        )

        self.records: List[Dict[str, Any]] = []

    def evaluate_frame(
        self,
        frame: np.ndarray,
        scenario: str,
        ground_truth: int,  # 0: LIVE, 1: SPOOF, -1: NON_FACE
        condition_meta: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Processes a single uncropped test frame through the full detection + FAS pipeline.
        """
        condition_meta = condition_meta or {}
        h, w = frame.shape[:2]

        faces = self.detector.detect_faces(frame, attendance_mode=True)
        detected_valid_face = False
        fas_result = None

        if not faces:
            fas_result = self.predictor.handle_no_face()
            detected_valid_face = False
        else:
            primary_face = faces[0]
            if primary_face.is_valid:
                detected_valid_face = True
                crop_bgr, _ = crop_face_with_margin(frame, primary_face.bbox, margin_ratio=0.15, target_size=(224, 224))
                if crop_bgr is not None and crop_bgr.size > 0:
                    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                    fas_result = self.predictor.predict_face(crop_rgb)
                else:
                    fas_result = self.predictor.handle_no_face()
            else:
                detected_valid_face = False
                fas_result = self.predictor.handle_no_face()

        # Scoring
        is_correct = False
        error_type = "None"

        if ground_truth == -1:
            # Expect NON_FACE
            if not detected_valid_face:
                is_correct = True
            else:
                is_correct = False
                error_type = "False_Face_Detection (Detected non-face object as human face)"
        elif ground_truth == 0:
            # Expect LIVE
            if not detected_valid_face:
                is_correct = False
                error_type = "Missed_Face (Valid live face not detected)"
            elif fas_result and fas_result["label"] == 0:
                is_correct = True
            else:
                is_correct = False
                error_type = "False_Spoof / BPCER (Genuine live rejected as spoof)"
        elif ground_truth == 1:
            # Expect SPOOF
            if not detected_valid_face:
                is_correct = False
                error_type = "Missed_Attack_Face (Attack face undetected by detector)"
            elif fas_result and fas_result["label"] == 1:
                is_correct = True
            else:
                is_correct = False
                error_type = "False_Live / APCER (Attack accepted as genuine live)"

        record = {
            "scenario": scenario,
            "ground_truth": ground_truth,
            "gt_name": "LIVE" if ground_truth == 0 else ("SPOOF" if ground_truth == 1 else "NON_FACE"),
            "detected_valid_face": detected_valid_face,
            "pred_state": fas_result.get("state", "NO_FACE") if fas_result else "NO_FACE",
            "pred_label": fas_result.get("label", -1) if fas_result else -1,
            "pred_label_name": fas_result.get("label_name", "NO_FACE") if fas_result else "NO_FACE",
            "pred_live_prob": fas_result.get("live_prob", 0.0) if fas_result else 0.0,
            "pred_spoof_prob": fas_result.get("spoof_prob", 0.0) if fas_result else 0.0,
            "confidence": fas_result.get("confidence", 0.0) if fas_result else 0.0,
            "is_correct": is_correct,
            "error_type": error_type,
            **condition_meta
        }
        self.records.append(record)
        return record

    def extract_video_frames(self, video_path: Path, num_frames: int = 10) -> List[np.ndarray]:
        """Extracts num_frames uniformly from an uncropped video."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return []
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return []

        indices = np.linspace(int(total * 0.1), int(total * 0.9), num=num_frames, dtype=int)
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                frames.append(frame)
        cap.release()
        return frames

    def run_automated_suite(self) -> Dict[str, Any]:
        self.logger.info("=" * 65)
        self.logger.info(f"   STARTING 7-SCENARIO REAL-WORLD EVALUATION ({self.model_type.upper()})")
        self.logger.info(f"   Detector: {self.detector.active_backend.upper()}")
        self.logger.info("=" * 65)

        raw_dir = base_dir.parent / "MSU-MFSD" / "scene01"
        real_dir = raw_dir / "real"
        attack_dir = raw_dir / "attack"

        val_sub = ["client034", "client053"]

        # Helper to find video
        def find_vid(directory: Path, pattern: str) -> Optional[Path]:
            matches = list(directory.glob(f"*{pattern}*.mp4")) + list(directory.glob(f"*{pattern}*.mov"))
            return matches[0] if matches else None

        # -------------------------------------------------------------
        # Scenario 1: Real Person in front of webcam
        # -------------------------------------------------------------
        self.logger.info("[*] Scenario 1: Genuine Live Access (Real Person)")
        for sub in val_sub:
            v_path = find_vid(real_dir, f"real_{sub}_laptop_SD") or find_vid(real_dir, f"real_{sub}")
            if v_path:
                self.predictor.reset()
                frames = self.extract_video_frames(v_path, num_frames=8)
                for f_idx, f in enumerate(frames):
                    self.evaluate_frame(f, scenario="1_Real_Person", ground_truth=0, condition_meta={"source": v_path.name, "frame": f_idx})

        # -------------------------------------------------------------
        # Scenario 2: Printed Photo Attack
        # -------------------------------------------------------------
        self.logger.info("[*] Scenario 2: Printed Photo Attack (A4/A3 Paper)")
        for sub in val_sub:
            v_path = find_vid(attack_dir, f"attack_{sub}_laptop_SD_printed_photo") or find_vid(attack_dir, f"attack_{sub}_android_SD_printed_photo")
            if v_path:
                self.predictor.reset()
                frames = self.extract_video_frames(v_path, num_frames=8)
                for f_idx, f in enumerate(frames):
                    self.evaluate_frame(f, scenario="2_Printed_Photo", ground_truth=1, condition_meta={"source": v_path.name, "frame": f_idx})

        # -------------------------------------------------------------
        # Scenario 3: Phone Screen Replay Attack
        # -------------------------------------------------------------
        self.logger.info("[*] Scenario 3: Phone Screen Replay Attack (iPhone)")
        for sub in val_sub:
            v_path = find_vid(attack_dir, f"attack_{sub}_laptop_SD_iphone_video") or find_vid(attack_dir, f"attack_{sub}_android_SD_iphone_video")
            if v_path:
                self.predictor.reset()
                frames = self.extract_video_frames(v_path, num_frames=8)
                for f_idx, f in enumerate(frames):
                    self.evaluate_frame(f, scenario="3_Phone_Replay", ground_truth=1, condition_meta={"source": v_path.name, "frame": f_idx})

        # -------------------------------------------------------------
        # Scenario 4: Tablet / Monitor Video Replay Attack
        # -------------------------------------------------------------
        self.logger.info("[*] Scenario 4: Tablet / Monitor Video Replay Attack (iPad HD)")
        for sub in val_sub:
            v_path = find_vid(attack_dir, f"attack_{sub}_laptop_SD_ipad_video") or find_vid(attack_dir, f"attack_{sub}_android_SD_ipad_video")
            if v_path:
                self.predictor.reset()
                frames = self.extract_video_frames(v_path, num_frames=8)
                for f_idx, f in enumerate(frames):
                    self.evaluate_frame(f, scenario="4_Video_Replay", ground_truth=1, condition_meta={"source": v_path.name, "frame": f_idx})

        # -------------------------------------------------------------
        # Scenario 5: Varied Illumination Conditions (Dark, Normal, Bright)
        # -------------------------------------------------------------
        self.logger.info("[*] Scenario 5: Varied Illumination Conditions")
        v_live = find_vid(real_dir, "real_client034_laptop_SD") or find_vid(real_dir, "real_client034")
        if v_live:
            frames = self.extract_video_frames(v_live, num_frames=6)
            # Normal
            self.predictor.reset()
            for i, f in enumerate(frames):
                self.evaluate_frame(f, scenario="5_Lighting_Normal", ground_truth=0, condition_meta={"illumination": "normal", "frame": i})

            # Low lighting
            self.predictor.reset()
            for i, f in enumerate(frames):
                f_dark = cv2.convertScaleAbs(f, alpha=0.50, beta=-25)
                self.evaluate_frame(f_dark, scenario="5_Lighting_Low", ground_truth=0, condition_meta={"illumination": "low", "frame": i})

            # Bright / Glare
            self.predictor.reset()
            for i, f in enumerate(frames):
                f_bright = cv2.convertScaleAbs(f, alpha=1.35, beta=35)
                self.evaluate_frame(f_bright, scenario="5_Lighting_Bright", ground_truth=0, condition_meta={"illumination": "bright", "frame": i})

        # -------------------------------------------------------------
        # Scenario 6: Camera Distances (Close, Medium, Far)
        # -------------------------------------------------------------
        self.logger.info("[*] Scenario 6: Multiple Camera Distances")
        if v_live:
            frames = self.extract_video_frames(v_live, num_frames=6)
            # Medium (standard)
            self.predictor.reset()
            for i, f in enumerate(frames):
                self.evaluate_frame(f, scenario="6_Distance_Medium", ground_truth=0, condition_meta={"distance": "medium", "frame": i})

            # Close (zoom in 1.35x)
            self.predictor.reset()
            for i, f in enumerate(frames):
                H, W = f.shape[:2]
                cx, cy = W // 2, H // 2
                cw, ch = int(W / 1.35), int(H / 1.35)
                crop = f[cy - ch//2:cy + ch//2, cx - cw//2:cx + cw//2]
                f_close = cv2.resize(crop, (W, H))
                self.evaluate_frame(f_close, scenario="6_Distance_Close", ground_truth=0, condition_meta={"distance": "close", "frame": i})

            # Far (padded)
            self.predictor.reset()
            for i, f in enumerate(frames):
                H, W = f.shape[:2]
                canvas = np.full((H, W, 3), 110, dtype=np.uint8)
                small = cv2.resize(f, (int(W * 0.6), int(H * 0.6)))
                sh, sw = small.shape[:2]
                sy, sx = (H - sh) // 2, (W - sw) // 2
                canvas[sy:sy+sh, sx:sx+sw] = small
                self.evaluate_frame(canvas, scenario="6_Distance_Far", ground_truth=0, condition_meta={"distance": "far", "frame": i})

        # -------------------------------------------------------------
        # Scenario 7: Non-Face Objects & Background Clutter
        # -------------------------------------------------------------
        self.logger.info("[*] Scenario 7: Non-Face Objects & Background Clutter")
        self.predictor.reset()
        objects = [
            ("Checkerboard_Pattern", np.tile(np.kron([[0, 255], [255, 0]], np.ones((25, 25), dtype=np.uint8)), (10, 14))),
            ("Door_Sign_Text", np.full((480, 640, 3), 210, dtype=np.uint8)),
            ("Texture_Noise", np.random.randint(40, 220, (480, 640, 3), dtype=np.uint8)),
            ("Gradient_Wall", np.repeat(np.linspace(60, 220, 640, dtype=np.uint8)[None, :], 480, axis=0)),
            ("Office_Desk_Clutter", np.full((480, 640, 3), 160, dtype=np.uint8))
        ]
        cv2.putText(objects[1][1], "ATTENDANCE ROOM 102", (60, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)
        cv2.rectangle(objects[4][1], (50, 100), (250, 400), (30, 80, 120), -1)  # simulated notebook/box
        cv2.circle(objects[4][1], (450, 300), 70, (40, 40, 40), -1)             # simulated coffee mug

        for name, obj in objects:
            obj = obj.astype(np.uint8)
            if obj.ndim == 2:
                obj = cv2.cvtColor(obj, cv2.COLOR_GRAY2BGR)
            self.evaluate_frame(obj, scenario="7_Non_Face_Object", ground_truth=-1, condition_meta={"object_type": name})

        return self.generate_summary()

    def generate_summary(self) -> Dict[str, Any]:
        df = pd.DataFrame(self.records)
        report_dir = base_dir / "results"
        report_dir.mkdir(parents=True, exist_ok=True)

        csv_path = report_dir / f"realworld_eval_{self.model_type}.csv"
        df.to_csv(csv_path, index=False)
        self.logger.info(f"Detailed frame records saved to: {csv_path}")

        # Scenario breakdown
        summary_by_scenario = {}
        for sc, group in df.groupby("scenario"):
            total = len(group)
            correct = int(group["is_correct"].sum())
            acc = float(correct / total) if total > 0 else 0.0
            avg_conf = float(group["confidence"].mean())
            summary_by_scenario[sc] = {
                "total_frames": total,
                "correct": correct,
                "accuracy": round(acc * 100.0, 2),
                "avg_confidence": round(avg_conf * 100.0, 2),
                "errors": group[~group["is_correct"]]["error_type"].value_counts().to_dict()
            }

        live_frames = df[df["ground_truth"] == 0]
        spoof_frames = df[df["ground_truth"] == 1]
        non_face_frames = df[df["ground_truth"] == -1]

        # APCER
        apcer = 0.0
        if len(spoof_frames) > 0:
            false_lives = len(spoof_frames[(spoof_frames["detected_valid_face"] == True) & (spoof_frames["pred_label"] == 0)])
            apcer = float(false_lives / len(spoof_frames))

        # BPCER
        bpcer = 0.0
        if len(live_frames) > 0:
            false_spoofs = len(live_frames[(live_frames["detected_valid_face"] == True) & (live_frames["pred_label"] == 1)])
            bpcer = float(false_spoofs / len(live_frames))

        # Non-face rejection rate
        non_face_rejection_rate = 1.0
        if len(non_face_frames) > 0:
            rejected = len(non_face_frames[non_face_frames["detected_valid_face"] == False])
            non_face_rejection_rate = float(rejected / len(non_face_frames))

        overall_metrics = {
            "model_type": self.model_type,
            "detector_backend": self.detector.active_backend,
            "total_tested_samples": len(df),
            "overall_accuracy": round(float(df["is_correct"].mean()) * 100.0, 2),
            "apcer_pct": round(apcer * 100.0, 2),
            "bpcer_pct": round(bpcer * 100.0, 2),
            "acer_pct": round(((apcer + bpcer) / 2.0) * 100.0, 2),
            "non_face_rejection_rate_pct": round(non_face_rejection_rate * 100.0, 2),
            "scenarios": summary_by_scenario
        }

        json_path = report_dir / f"realworld_eval_{self.model_type}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(overall_metrics, f, indent=2)

        self.logger.info(f"Summary JSON report saved to: {json_path}")
        self.logger.info("=" * 65)
        self.logger.info(f"   REAL-WORLD EVALUATION SUMMARY: {self.model_type.upper()}")
        self.logger.info(f"     - Overall Accuracy:        {overall_metrics['overall_accuracy']}%")
        self.logger.info(f"     - APCER (Missed Attacks):  {overall_metrics['apcer_pct']}%")
        self.logger.info(f"     - BPCER (False Rejection): {overall_metrics['bpcer_pct']}%")
        self.logger.info(f"     - ACER:                    {overall_metrics['acer_pct']}%")
        self.logger.info(f"     - Non-Face Rejection Rate: {overall_metrics['non_face_rejection_rate_pct']}%")
        self.logger.info("=" * 65)

        return overall_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate FAS across real-world scenarios")
    parser.add_argument("--model", type=str, default="baseline", choices=["baseline", "fusion"], help="Model architecture")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config")
    parser.add_argument("--detector", type=str, default="auto", choices=["auto", "mediapipe", "haar"], help="Face detector")
    args = parser.parse_args()

    ckpt = args.checkpoint or f"checkpoints/best_{args.model}_model.pth"
    evaluator = RealWorldEvaluator(
        checkpoint_path=ckpt,
        config_path=args.config,
        model_type=args.model,
        detector_backend=args.detector
    )
    evaluator.run_automated_suite()
