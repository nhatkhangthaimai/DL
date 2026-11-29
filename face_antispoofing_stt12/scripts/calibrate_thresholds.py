#!/usr/bin/env python3
"""
Threshold Calibration Tool for Face Anti-Spoofing
Strictly uses the VALIDATION split to determine:
- Equal Error Rate (EER) threshold
- Minimum ACER threshold
- Dual thresholds (T_live, T_spoof) for the 7-state uncertainty band
Author: Senior CV & FAS Specialist
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Dict, Any, Tuple

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ensure root directory is on sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.utils import load_config, get_device, setup_logger, load_checkpoint
from src.dataset import create_dataloaders
from src.model import build_model
from src.metrics import compute_fas_metrics, compute_video_level_metrics
from evaluate import evaluate_dataset


def calibrate_model_thresholds(
    model: torch.nn.Module,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    model_type: str = "baseline",
    target_apcer: float = 0.03,
    target_bpcer: float = 0.05
) -> Dict[str, Any]:
    """
    Evaluates validation set and computes calibrated single and dual thresholds.
    """
    print(f"\n[*] Evaluating validation set for {model_type.upper()}...")
    val_df = evaluate_dataset(model, val_loader, device=device, model_type=model_type)
    
    y_true = val_df["label"].values.astype(int)
    y_prob = val_df["pred_prob"].values.astype(float)  # Spoof probability
    
    thresholds = np.linspace(0.01, 0.99, 197)
    apcers = []
    bpcers = []
    acers = []
    accuracies = []
    
    for th in thresholds:
        preds = (y_prob >= th).astype(int)
        m = compute_fas_metrics(y_true, preds)
        apcers.append(m["apcer"])
        bpcers.append(m["bpcer"])
        acers.append(m["acer"])
        accuracies.append(m["accuracy"])
        
    apcers = np.array(apcers)
    bpcers = np.array(bpcers)
    acers = np.array(acers)
    accuracies = np.array(accuracies)
    
    # 1. Minimum ACER threshold
    best_acer_idx = int(np.argmin(acers))
    best_th_acer = float(thresholds[best_acer_idx])
    min_acer = float(acers[best_acer_idx])
    
    # 2. Equal Error Rate (EER)
    diff = np.abs(apcers - bpcers)
    eer_idx = int(np.argmin(diff))
    eer_threshold = float(thresholds[eer_idx])
    eer_val = float((apcers[eer_idx] + bpcers[eer_idx]) / 2.0)
    
    # 3. Dual Thresholds for 7-state uncertainty band:
    # T_live: If P_spoof <= T_live, we classify as LIVE.
    # To be conservative against spoof attacks, APCER should be very low (e.g. <= target_apcer).
    # When threshold is low, fewer spoofs pass as live (APCER is low).
    valid_live_indices = np.where(apcers <= target_apcer)[0]
    if len(valid_live_indices) > 0:
        # Highest threshold that still keeps APCER <= target_apcer
        t_live_idx = valid_live_indices[-1]
        t_live = float(thresholds[t_live_idx])
    else:
        # Fallback to threshold that minimizes APCER
        t_live_idx = int(np.argmin(apcers))
        t_live = float(thresholds[t_live_idx])
        
    # T_spoof: If P_spoof >= T_spoof, we classify as SPOOF.
    # To avoid falsely rejecting real users, BPCER should be low (e.g. <= target_bpcer).
    # Higher threshold means fewer real people falsely flagged as spoof (BPCER is low).
    valid_spoof_indices = np.where(bpcers <= target_bpcer)[0]
    if len(valid_spoof_indices) > 0:
        # Lowest threshold that achieves BPCER <= target_bpcer
        t_spoof_idx = valid_spoof_indices[0]
        t_spoof = float(thresholds[t_spoof_idx])
    else:
        # Fallback to threshold that minimizes BPCER
        t_spoof_idx = int(np.argmin(bpcers))
        t_spoof = float(thresholds[t_spoof_idx])
        
    # Ensure logical order: T_live must be <= T_spoof
    if t_live > t_spoof:
        # Separate by at least a small uncertainty gap around EER
        t_live = max(0.20, eer_threshold - 0.08)
        t_spoof = min(0.80, eer_threshold + 0.08)

    # Compute overall FAS metrics at standard 0.5, EER threshold, and dual thresholds
    m_default = compute_fas_metrics(y_true, (y_prob >= 0.5).astype(int), y_prob)
    m_eer = compute_fas_metrics(y_true, (y_prob >= eer_threshold).astype(int), y_prob)
    
    # Calculate uncertainty zone percentage on validation
    in_uncertainty = ((y_prob > t_live) & (y_prob < t_spoof)).mean() * 100.0
    
    results = {
        "model_type": model_type,
        "num_val_frames": len(val_df),
        "num_live_frames": int((y_true == 0).sum()),
        "num_spoof_frames": int((y_true == 1).sum()),
        "auc": float(m_default.get("auc", 0.0)),
        "eer": eer_val,
        "eer_threshold": eer_threshold,
        "optimal_acer_threshold": best_th_acer,
        "min_acer": min_acer,
        "default_metrics_at_0_5": {
            "accuracy": m_default["accuracy"],
            "apcer": m_default["apcer"],
            "bpcer": m_default["bpcer"],
            "acer": m_default["acer"],
            "f1_score": m_default["f1_score"]
        },
        "calibrated_dual_thresholds": {
            "t_live": round(t_live, 3),
            "t_spoof": round(t_spoof, 3),
            "uncertainty_range": [round(t_live, 3), round(t_spoof, 3)],
            "val_uncertainty_percentage": round(in_uncertainty, 2),
            "apcer_at_t_live": float(apcers[np.argmin(np.abs(thresholds - t_live))]),
            "bpcer_at_t_spoof": float(bpcers[np.argmin(np.abs(thresholds - t_spoof))])
        },
        "curve_data": {
            "thresholds": thresholds.tolist(),
            "apcers": apcers.tolist(),
            "bpcers": bpcers.tolist(),
            "acers": acers.tolist(),
            "accuracies": accuracies.tolist()
        }
    }
    
    return results


def plot_calibration_curves(all_results: Dict[str, Dict], save_path: str):
    """
    Plots APCER, BPCER, ACER tradeoff curves and dual threshold zones.
    """
    fig, axes = plt.subplots(1, len(all_results), figsize=(7 * len(all_results), 5), squeeze=False)
    
    for i, (model_name, res) in enumerate(all_results.items()):
        ax = axes[0, i]
        cdata = res["curve_data"]
        th = np.array(cdata["thresholds"])
        apcer = np.array(cdata["apcers"]) * 100.0
        bpcer = np.array(cdata["bpcers"]) * 100.0
        acer = np.array(cdata["acers"]) * 100.0
        
        t_live = res["calibrated_dual_thresholds"]["t_live"]
        t_spoof = res["calibrated_dual_thresholds"]["t_spoof"]
        t_eer = res["eer_threshold"]
        
        ax.plot(th, apcer, label="APCER (Attack Presentation Error)", color="#e74c3c", lw=2)
        ax.plot(th, bpcer, label="BPCER (Bona Fide Presentation Error)", color="#3498db", lw=2)
        ax.plot(th, acer, label="ACER (Average Classification Error)", color="#2ecc71", lw=2, linestyle="--")
        
        # Highlight uncertainty band
        ax.axvspan(t_live, t_spoof, color="#f39c12", alpha=0.18, label=f"Uncertainty Band [{t_live:.2f}, {t_spoof:.2f}]")
        ax.axvline(t_eer, color="#9b59b6", linestyle=":", lw=2, label=f"EER ({t_eer:.2f}, {res['eer']*100:.1f}%)")
        ax.axvline(t_live, color="#27ae60", linestyle="-.", lw=1.5, label=f"T_live = {t_live:.2f}")
        ax.axvline(t_spoof, color="#c0392b", linestyle="-.", lw=1.5, label=f"T_spoof = {t_spoof:.2f}")
        
        ax.set_title(f"{model_name.upper()} Threshold Calibration (Val Set)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Spoof Decision Threshold", fontsize=11)
        ax.set_ylabel("Error Rate (%)", fontsize=11)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, max(40.0, np.max(acer[:int(len(acer)*0.8)]))])
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper center", fontsize=8.5, framealpha=0.9)
        
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[+] Calibration plot saved to: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Calibrate Face Anti-Spoofing Thresholds on Validation Set")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to configuration yaml")
    parser.add_argument("--model", type=str, default="both", choices=["baseline", "fusion", "both"], help="Model architecture")
    parser.add_argument("--target-apcer", type=float, default=0.03, help="Target APCER for T_live (default: 0.03 = 3%)")
    parser.add_argument("--target-bpcer", type=float, default=0.05, help="Target BPCER for T_spoof (default: 0.05 = 5%)")
    args = parser.parse_args()

    config = load_config(args.config)
    device = get_device(config.get("project", {}).get("device", "cuda"))
    
    metadata_csv = root_dir / config.get("paths", {}).get("processed_dir", "processed") / "metadata.csv"
    if not metadata_csv.exists():
        print(f"[!] Metadata file not found at {metadata_csv}")
        sys.exit(1)
        
    # Create dataloaders
    _, val_loader, _, _ = create_dataloaders(str(metadata_csv), config)
    
    models_to_test = ["baseline", "fusion"] if args.model == "both" else [args.model]
    all_results = {}
    
    for mtype in models_to_test:
        ckpt_path = root_dir / f"checkpoints/best_{mtype}_model.pth"
        if not ckpt_path.exists():
            print(f"[!] Checkpoint not found: {ckpt_path}")
            continue
            
        model = build_model(config, model_type=mtype).to(device)
        load_checkpoint(str(ckpt_path), model, device=str(device))
        
        res = calibrate_model_thresholds(
            model=model,
            val_loader=val_loader,
            device=device,
            model_type=mtype,
            target_apcer=args.target_apcer,
            target_bpcer=args.target_bpcer
        )
        all_results[mtype] = res
        
        print("\n" + "=" * 65)
        print(f"  CALIBRATION REPORT: {mtype.upper()}")
        print("=" * 65)
        print(f"  Validation Frames:     {res['num_val_frames']} ({res['num_live_frames']} Live, {res['num_spoof_frames']} Spoof)")
        print(f"  ROC AUC:               {res['auc']:.4f}")
        print(f"  EER Threshold:         {res['eer_threshold']:.4f} (EER = {res['eer']*100:.2f}%)")
        print(f"  Min ACER Threshold:    {res['optimal_acer_threshold']:.4f} (ACER = {res['min_acer']*100:.2f}%)")
        print(f"  Calibrated Dual Thresholds:")
        print(f"    - T_live:            {res['calibrated_dual_thresholds']['t_live']:.3f} (APCER: {res['calibrated_dual_thresholds']['apcer_at_t_live']*100:.2f}%)")
        print(f"    - T_spoof:           {res['calibrated_dual_thresholds']['t_spoof']:.3f} (BPCER: {res['calibrated_dual_thresholds']['bpcer_at_t_spoof']*100:.2f}%)")
        print(f"    - Uncertainty Band:  [{res['calibrated_dual_thresholds']['t_live']:.3f}, {res['calibrated_dual_thresholds']['t_spoof']:.3f}]")
        print(f"    - Val Frames in Band:{res['calibrated_dual_thresholds']['val_uncertainty_percentage']:.2f}%")
        print("=" * 65)

    # Save results JSON (excluding huge arrays for clarity)
    summary_results = {}
    for k, v in all_results.items():
        summary_results[k] = {ik: iv for ik, iv in v.items() if ik != "curve_data"}
        
    out_json = root_dir / "results/threshold_calibration.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(summary_results, f, indent=4)
    print(f"\n[+] Calibration metrics saved to: {out_json}")
    
    # Plot curves
    out_png = root_dir / "results/threshold_calibration_val.png"
    plot_calibration_curves(all_results, str(out_png))


if __name__ == "__main__":
    main()

