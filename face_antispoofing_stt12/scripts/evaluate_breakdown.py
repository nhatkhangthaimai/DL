#!/usr/bin/env python3
"""
Breaks down test evaluation metrics across dataset_source (MSU-MFSD vs LCC-FASD)
and attack types using predictions CSV and processed metadata.
"""

import sys
from pathlib import Path
import pandas as pd

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.metrics import compute_fas_metrics


def print_breakdown(model_type: str = "fusion", threshold: float = 0.5):
    meta_df = pd.read_csv(root_dir / "processed" / "metadata.csv")[["image_path", "dataset_source", "attack_type"]]
    pred_path = root_dir / "results" / f"predictions_{model_type}_test.csv"
    if not pred_path.exists():
        print(f"Missing predictions file: {pred_path}")
        return

    pred_df = pd.read_csv(pred_path)
    merged = pred_df.merge(meta_df, on="image_path", how="left", suffixes=("", "_meta"))

    print(f"\n=== TEST METRICS BREAKDOWN: {model_type.upper()} (th={threshold:.3f}) ===")
    for source_name, grp in merged.groupby("dataset_source"):
        y_true = grp["label"].values
        y_prob = grp["pred_prob"].values
        y_pred = (y_prob >= threshold).astype(int)
        m = compute_fas_metrics(y_true, y_pred, y_prob)
        print(
            f"  [{source_name:<8}] N={len(grp):<4} | Acc={m['accuracy']*100:.2f}% | "
            f"APCER={m['apcer']*100:.2f}% | BPCER={m['bpcer']*100:.2f}% | "
            f"ACER={m['acer']*100:.2f}% | AUC={m.get('auc', 0.0):.4f}"
        )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="fusion", choices=["fusion", "baseline"])
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    print_breakdown(args.model, args.threshold)
