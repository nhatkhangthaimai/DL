#!/usr/bin/env python3
"""
Combined Multi-Domain Dataset Preparation Pipeline (MSU-MFSD + LCC-FASD)
Re-extracts MSU-MFSD at config frames_per_video (12) and merges subject-disjoint,
class-balanced, 224x224 face-aligned crops from LCC-FASD into processed/metadata.csv.

Author: Team STT 12
"""

import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from prepare_dataset import prepare_dataset
from src.face_detection import FaceDetector, crop_face_with_margin
from src.utils import load_config, set_seed, setup_logger


def _parse_lcc_filename(stem: str) -> Tuple[str, Optional[str]]:
    """Parses '(device_prefix, zero_padded_subject_id)' from LCC-FASD filenames."""
    match = re.search(r"^(.*)_id(\d+)_s\d+_\d+$", stem)
    if not match:
        return "unknown", None
    prefix, sid = match.group(1), match.group(2).zfill(3)
    return prefix, f"lcc_{sid}"


def _uniform_sample_clip_dict(
    clip_map: Dict[Tuple[str, str], List[dict]],
    target_total: int,
    seed: int = 42,
) -> List[dict]:
    """
    Stratified uniform sampling across (subject_id, device_prefix) clips
    so every subject and spoof/capture device is proportionally represented.
    """
    all_items = [item for items in clip_map.values() for item in items]
    if target_total <= 0 or len(all_items) <= target_total:
        return all_items

    rng = np.random.default_rng(seed)
    clips = [sorted(v, key=lambda x: x["path"].name) for v in clip_map.values()]
    num_clips = len(clips)

    # First pass: determine proportional per-clip allocation (at least 1 per clip if budget allows)
    selected: List[dict] = []
    if target_total >= num_clips:
        selected_indices = defaultdict(set)
        base_per_clip = max(1, target_total // num_clips)
        for c_idx, frames in enumerate(clips):
            k = min(len(frames), base_per_clip)
            chosen = np.linspace(0, len(frames) - 1, num=k, dtype=int)
            for i in chosen:
                selected_indices[c_idx].add(int(i))
                selected.append(frames[int(i)])

        # Top up remaining quota round-robin across clips that still have unused frames
        if len(selected) < target_total:
            pool = []
            for c_idx, frames in enumerate(clips):
                for f_i, item in enumerate(frames):
                    if f_i not in selected_indices[c_idx]:
                        pool.append((c_idx, f_i, item))
            rng.shuffle(pool)
            needed = target_total - len(selected)
            for _, _, item in pool[:needed]:
                selected.append(item)
    else:
        chosen_clips = rng.choice(num_clips, size=target_total, replace=False)
        for c_idx in chosen_clips:
            frames = clips[int(c_idx)]
            selected.append(frames[len(frames) // 2])

    return selected


def _split_lcc_subjects(records: List[dict], val_ratio: float = 0.15, seed: int = 42):
    """
    Partitions LCC-FASD subjects strictly with ZERO overlap between train and val,
    stratified by whether a subject has real samples so both splits stay balanced.
    """
    rng = np.random.default_rng(seed)
    subj_has_real: Dict[str, bool] = defaultdict(bool)
    for r in records:
        if r["label"] == 0:
            subj_has_real[r["subject_id"]] = True
        else:
            subj_has_real.setdefault(r["subject_id"], False)

    real_subjs = sorted([s for s, has_r in subj_has_real.items() if has_r])
    spoof_only_subjs = sorted([s for s, has_r in subj_has_real.items() if not has_r])

    rng.shuffle(real_subjs)
    rng.shuffle(spoof_only_subjs)

    n_val_real = max(3, int(round(len(real_subjs) * val_ratio)))
    n_val_spoof_only = int(round(len(spoof_only_subjs) * val_ratio))

    val_subjects = set(real_subjs[:n_val_real] + spoof_only_subjs[:n_val_spoof_only])
    train_subjects = set(real_subjs[n_val_real:] + spoof_only_subjs[n_val_spoof_only:])

    assert len(train_subjects.intersection(val_subjects)) == 0
    return train_subjects, val_subjects


def _align_and_save_lcc_crop(
    src_path: Path,
    dest_path: Path,
    detector: FaceDetector,
    margin_ratio: float = 0.15,
    image_size: int = 224,
) -> Optional[Tuple[int, int, int, int, bool]]:
    """
    Reads an LCC-FASD image, detects face for exact margin alignment matching webcam
    inference (no temporal box smoothing across independent images), saves RGB JPEG 224x224.
    Returns (x1, y1, x2, y2, detected_flag) or None if corrupted.
    """
    bgr = cv2.imread(str(src_path))
    if bgr is None or bgr.size == 0:
        return None

    h, w = bgr.shape[:2]
    if min(h, w) < 80:
        return None

    faces = detector.detect_faces(bgr, attendance_mode=False)
    detected = False
    if faces:
        # Pick largest face if multiple
        best_face = max(faces, key=lambda f: f.width * f.height)
        bbox = (best_face.left, best_face.top, best_face.right, best_face.bottom)
        cropped_bgr, final_bbox = crop_face_with_margin(
            bgr, bbox, margin_ratio=margin_ratio, target_size=(image_size, image_size)
        )
        detected = True
    else:
        cropped_bgr = None
        final_bbox = (0, 0, w, h)

    if cropped_bgr is None or cropped_bgr.size == 0:
        # Graceful centered 90% square crop fallback
        side = int(min(h, w) * 0.90)
        cx, cy = w // 2, h // 2
        x1, y1 = max(0, cx - side // 2), max(0, cy - side // 2)
        x2, y2 = min(w, x1 + side), min(h, y1 + side)
        cropped_bgr = cv2.resize(bgr[y1:y2, x1:x2], (image_size, image_size), interpolation=cv2.INTER_AREA)
        final_bbox = (x1, y1, x2, y2)

    cropped_rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(cropped_rgb).save(dest_path, quality=95)
    return final_bbox[0], final_bbox[1], final_bbox[2], final_bbox[3], detected


def prepare_combined_dataset(config_path: str = "configs/config.yaml", spoof_ratio: float = 2.2):
    config = load_config(config_path)
    seed = config.get("project", {}).get("seed", 42)
    set_seed(seed)
    logger = setup_logger("PrepareCombined", "logs/prepare_combined.log")

    processed_dir = (root_dir / config.get("paths", {}).get("processed_dir", "processed")).resolve()
    lcc_dir_cfg = config.get("paths", {}).get("lcc_fasd_dir", "../LCC_FASD")
    lcc_root = (root_dir / lcc_dir_cfg).resolve()

    if not lcc_root.exists():
        logger.error(f"LCC_FASD directory not found at {lcc_root}")
        sys.exit(1)

    image_size = int(config.get("dataset", {}).get("image_size", 224))
    margin_ratio = float(config.get("dataset", {}).get("margin_ratio", 0.15))
    msu_frames = int(config.get("dataset", {}).get("frames_per_video", 12))

    # 1. Clean processed directory cleanly before regenerating combined set
    if processed_dir.exists():
        logger.info(f"[*] Cleaning old processed files in {processed_dir}...")
        for sub in ["train", "val", "test"]:
            sub_path = processed_dir / sub
            if sub_path.exists():
                shutil.rmtree(sub_path)

    # 2. Step A: Prepare MSU-MFSD cleanly (using configured frames_per_video = 12)
    logger.info("=" * 65)
    logger.info(f"  STEP 1: PREPROCESSING MSU-MFSD ({msu_frames} frames/video)")
    logger.info("=" * 65)
    msu_df = prepare_dataset(config_path=config_path, sample_frames=msu_frames)
    msu_df["subject_id"] = msu_df["subject_id"].astype(str).apply(lambda s: f"msu_{s.zfill(3)}")
    msu_df["dataset_source"] = "msu_mfsd"

    # 3. Step B: Scan & partition LCC-FASD (training + development) strictly subject-disjoint
    logger.info("=" * 65)
    logger.info("  STEP 2: SCANNING & BALANCING LCC-FASD (SUBJECT-DISJOINT)")
    logger.info("=" * 65)
    train_dev_records = []
    for folder_name in ["LCC_FASD_training", "LCC_FASD_development"]:
        for cls_name, label in [("real", 0), ("spoof", 1)]:
            cls_dir = lcc_root / folder_name / cls_name
            if not cls_dir.exists():
                continue
            for img_path in sorted(cls_dir.glob("*.*")):
                if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                    continue
                prefix, sid = _parse_lcc_filename(img_path.stem)
                if sid is None:
                    continue
                train_dev_records.append({
                    "path": img_path,
                    "prefix": prefix,
                    "subject_id": sid,
                    "label": label,
                    "label_name": "LIVE" if label == 0 else "SPOOF",
                    "orig_split": folder_name,
                })

    train_subjs, val_subjs = _split_lcc_subjects(train_dev_records, val_ratio=0.15, seed=seed)
    logger.info(f"LCC-FASD Subject Split: {len(train_subjs)} train subjects, {len(val_subjs)} val subjects (Zero overlap)")

    selected_lcc = []
    for split_name, split_subjs in [("train", train_subjs), ("val", val_subjs)]:
        sub_recs = [r for r in train_dev_records if r["subject_id"] in split_subjs]
        real_recs = [r for r in sub_recs if r["label"] == 0]
        spoof_clips = defaultdict(list)
        for r in sub_recs:
            if r["label"] == 1:
                spoof_clips[(r["subject_id"], r["prefix"])].append(r)

        target_spoof = int(round(len(real_recs) * spoof_ratio))
        sampled_spoof = _uniform_sample_clip_dict(spoof_clips, target_total=target_spoof, seed=seed)
        for r in real_recs + sampled_spoof:
            r_copy = dict(r)
            r_copy["split"] = split_name
            selected_lcc.append(r_copy)

        logger.info(
            f"  LCC '{split_name}': {len(real_recs)} real + {len(sampled_spoof)} spoof "
            f"(sampled from {sum(len(v) for v in spoof_clips.values())} across {len(spoof_clips)} clips)"
        )

    # Scan LCC-FASD_evaluation strictly for Test split
    eval_real_dir = lcc_root / "LCC_FASD_evaluation" / "real"
    eval_spoof_dir = lcc_root / "LCC_FASD_evaluation" / "spoof"
    eval_real = sorted([p for p in eval_real_dir.glob("*.*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    eval_spoof = sorted([p for p in eval_spoof_dir.glob("*.*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])

    rng = np.random.default_rng(seed)
    target_eval_spoof = min(len(eval_spoof), len(eval_real) * 3)
    eval_spoof_idx = np.linspace(0, len(eval_spoof) - 1, num=target_eval_spoof, dtype=int)
    chosen_eval_spoof = [eval_spoof[int(i)] for i in eval_spoof_idx]

    for idx, p in enumerate(eval_real):
        selected_lcc.append({
            "path": p,
            "prefix": "LCC_EVAL",
            "subject_id": f"lcc_eval_real_{idx:04d}",
            "label": 0,
            "label_name": "LIVE",
            "split": "test",
        })
    for idx, p in enumerate(chosen_eval_spoof):
        selected_lcc.append({
            "path": p,
            "prefix": "LCC_EVAL_SPOOF",
            "subject_id": f"lcc_eval_spoof_{idx:04d}",
            "label": 1,
            "label_name": "SPOOF",
            "split": "test",
        })

    logger.info(f"  LCC 'test' : {len(eval_real)} real + {len(chosen_eval_spoof)} spoof")

    # 4. Step C: Align faces & save LCC-FASD crops with smooth_boxes=False (stateless static images)
    logger.info("=" * 65)
    logger.info("  STEP 3: ALIGNING & CROPPING LCC-FASD FACES (224x224, MARGIN=0.15)")
    logger.info("=" * 65)
    detector = FaceDetector(backend="mediapipe", min_confidence=0.45, smooth_boxes=False)
    lcc_metadata = []
    detected_ok = 0
    fallback_cnt = 0
    skipped_cnt = 0

    try:
        for i, item in enumerate(tqdm(selected_lcc, desc="Processing LCC-FASD")):
            split_name = item["split"]
            cls_folder = "live" if item["label"] == 0 else "spoof"
            dest_dir = processed_dir / split_name / cls_folder
            dest_dir.mkdir(parents=True, exist_ok=True)

            out_name = f"lcc_{split_name}_{i:05d}_{item['path'].stem}.jpg"
            dest_path = dest_dir / out_name

            res = _align_and_save_lcc_crop(
                src_path=item["path"],
                dest_path=dest_path,
                detector=detector,
                margin_ratio=margin_ratio,
                image_size=image_size,
            )
            if res is None:
                skipped_cnt += 1
                continue

            x1, y1, x2, y2, det_ok = res
            if det_ok:
                detected_ok += 1
            else:
                fallback_cnt += 1

            prefix = item["prefix"]
            attack_type = "none" if item["label"] == 0 else f"replay_{prefix}"
            device_name = prefix.split("_")[0] if prefix else "webcam"

            lcc_metadata.append({
                "image_path": str(dest_path.relative_to(root_dir)).replace("\\", "/"),
                "absolute_path": str(dest_path).replace("\\", "/"),
                "video_name": f"lcc_{item['subject_id']}_{prefix}",
                "video_file": item["path"].name,
                "subject_id": item["subject_id"],
                "label": item["label"],
                "label_name": item["label_name"],
                "split": split_name,
                "device": device_name,
                "attack_type": attack_type,
                "resolution": "cropped_224",
                "frame_idx": i,
                "bbox_x1": x1,
                "bbox_y1": y1,
                "bbox_x2": x2,
                "bbox_y2": y2,
                "dataset_source": "lcc_fasd",
            })
    finally:
        detector.close()

    lcc_df = pd.DataFrame(lcc_metadata)
    combined_df = pd.concat([msu_df, lcc_df], ignore_index=True)

    # Zero-leakage sanity check
    tr_s = set(combined_df[combined_df["split"] == "train"]["subject_id"].unique())
    va_s = set(combined_df[combined_df["split"] == "val"]["subject_id"].unique())
    te_s = set(combined_df[combined_df["split"] == "test"]["subject_id"].unique())
    assert len(tr_s & va_s) == 0, f"Train/Val subject leakage: {tr_s & va_s}"
    assert len(tr_s & te_s) == 0, f"Train/Test subject leakage: {tr_s & te_s}"
    assert len(va_s & te_s) == 0, f"Val/Test subject leakage: {va_s & te_s}"

    csv_path = processed_dir / "metadata.csv"
    combined_df.to_csv(csv_path, index=False)

    logger.info("=" * 65)
    logger.info("  COMBINED DATASET SUMMARY (MSU-MFSD + LCC-FASD)")
    logger.info("=" * 65)
    logger.info(f"LCC-FASD Face Alignments: {detected_ok} MediaPipe | {fallback_cnt} Fallback | {skipped_cnt} Skipped (<80px)")
    logger.info(f"Saved combined metadata ({len(combined_df)} total images) -> {csv_path}")
    for s in ["train", "val", "test"]:
        sdf = combined_df[combined_df["split"] == s]
        n_live = int((sdf["label"] == 0).sum())
        n_spoof = int((sdf["label"] == 1).sum())
        n_msu = int((sdf["dataset_source"] == "msu_mfsd").sum())
        n_lcc = int((sdf["dataset_source"] == "lcc_fasd").sum())
        logger.info(
            f"  Split '{s:<5}': {len(sdf):<5} imgs "
            f"(LIVE={n_live}, SPOOF={n_spoof} | MSU={n_msu}, LCC={n_lcc} | Subjects={sdf['subject_id'].nunique()})"
        )
    logger.info("=" * 65)
    return combined_df


if __name__ == "__main__":
    prepare_combined_dataset()
