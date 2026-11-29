#!/usr/bin/env python3
"""
Domain Adaptation & Fine-Tuning Pipeline for Face Anti-Spoofing
Designed for adapting pretrained FAS models to webcam environments, glasses, reflections,
and modern phone display attacks.

Key Innovations:
- Differential Learning Rate (Backbone: 1e-5, Head: 1e-4)
- Domain-specific FAS augmentations (MotionBlur, ColorJitter, RandomErasing)
- Class-weighted Loss to suppress False Rejections (BPCER)
- Subject-Disjoint Train/Val partitioning
- Gradient norm clipping and Automatic Mixed Precision (AMP)

Author: Senior Deep Learning & Face Anti-Spoofing Researcher
"""

import os
import sys
import argparse
import time
from pathlib import Path
from typing import Dict, Any, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
from torchvision import transforms
from tqdm import tqdm
import numpy as np

# Path setup
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.utils import load_config, set_seed, get_device, setup_logger, save_checkpoint, AverageMeter, load_checkpoint
from src.dataset import create_dataloaders
from src.model import build_model
from src.metrics import compute_fas_metrics, find_optimal_threshold
from evaluate import evaluate_dataset


def get_fas_finetuning_transforms(image_size: int = 224):
    """
    Returns FAS-tailored data augmentations.
    Crucial: Does NOT use heavy distortion that ruins Moiré patterns or screen lines,
    but applies ColorJitter (webcam lighting) and RandomErasing (reflection/glare).
    """
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.05),
        transforms.RandomAffine(degrees=8, translate=(0.04, 0.04), scale=(0.95, 1.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.20), ratio=(0.5, 2.0), value=0)
    ])


def configure_differential_optimizer(
    model: nn.Module,
    model_type: str = "baseline",
    backbone_lr: float = 1e-5,
    head_lr: float = 1e-4,
    weight_decay: float = 1e-4
) -> torch.optim.Optimizer:
    """Configures AdamW with differential learning rates."""
    backbone_params = []
    head_params = []

    if model_type == "baseline":
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "backbone.fc" in name or "fc" in name or "head" in name:
                head_params.append(param)
            else:
                backbone_params.append(param)
    else:
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if any(k in name for k in ["fusion", "classifier", "lbp_mlp", "head"]):
                head_params.append(param)
            else:
                backbone_params.append(param)

    param_groups = [
        {"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay},
        {"params": head_params, "lr": head_lr, "weight_decay": weight_decay * 1.5}
    ]
    return AdamW(param_groups)


def run_finetuning(
    base_checkpoint: str,
    output_checkpoint: str,
    config_path: str = "configs/config.yaml",
    model_type: str = "baseline",
    epochs: int = 15,
    backbone_lr: float = 1e-5,
    head_lr: float = 1e-4,
    live_weight: float = 2.5,
    patience: int = 5
):
    config = load_config(config_path)
    device = get_device("cuda" if torch.cuda.is_available() else "cpu")
    logger = setup_logger(f"FineTune_{model_type.upper()}", f"logs/finetune_{model_type}.log")

    logger.info("=" * 65)
    logger.info(f"   STARTING FAS FINE-TUNING: {model_type.upper()}")
    logger.info(f"   Base Checkpoint: {base_checkpoint}")
    logger.info(f"   Target Device:   {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    logger.info(f"   Backbone LR:     {backbone_lr} | Head LR: {head_lr}")
    logger.info(f"   Live Class Weight: {live_weight} (Suppresses False Spoof)")
    logger.info("=" * 65)

    metadata_csv = root_dir / config.get("paths", {}).get("processed_dir", "processed") / "metadata.csv"
    train_loader, val_loader, test_loader, class_weights = create_dataloaders(str(metadata_csv), config)

    # Initialize model from base checkpoint
    model = build_model(config, model_type=model_type).to(device)
    load_checkpoint(base_checkpoint, model, device=str(device))
    logger.info(f"[+] Loaded pretrained weights from {base_checkpoint}")

    # Weighted Cross Entropy: Live is class 0, Spoof is class 1
    # Weight tensor: [w_live, w_spoof]
    class_weights_tensor = torch.tensor([live_weight, 1.0], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    optimizer = configure_differential_optimizer(
        model=model,
        model_type=model_type,
        backbone_lr=backbone_lr,
        head_lr=head_lr,
        weight_decay=1e-4
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = GradScaler(enabled=(device.type == "cuda"))

    best_val_acer = float("inf")
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        loss_meter = AverageMeter()
        t0 = time.time()

        for rgb_imgs, lbp_feats, labels, _ in train_loader:
            rgb_imgs = rgb_imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            with autocast(enabled=(device.type == "cuda")):
                if model_type == "baseline":
                    logits = model(rgb_imgs)
                else:
                    lbp_feats = lbp_feats.to(device, non_blocking=True)
                    logits = model(rgb_imgs, lbp_feats)

                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=4.0)
            scaler.step(optimizer)
            scaler.update()

            loss_meter.update(loss.item(), rgb_imgs.size(0))

        scheduler.step()
        train_time = time.time() - t0

        # Validation phase
        val_df = evaluate_dataset(model, val_loader, device=device, model_type=model_type)
        y_true = val_df["label"].values.astype(int)
        y_prob = val_df["pred_prob"].values.astype(float)
        
        opt_thresh, min_acer = find_optimal_threshold(y_true, y_prob)
        m_val = compute_fas_metrics(y_true, (y_prob >= opt_thresh).astype(int), y_prob)

        logger.info(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"Train Loss: {loss_meter.avg:.4f} | "
            f"Val ACER: {m_val['acer']*100:.2f}% | "
            f"Val APCER: {m_val['apcer']*100:.2f}% | "
            f"Val BPCER: {m_val['bpcer']*100:.2f}% | "
            f"Val AUC: {m_val.get('auc', 0.0):.4f} | "
            f"Time: {train_time:.1f}s"
        )

        # Early Stopping and checkpoint saving
        if m_val["acer"] < best_val_acer:
            best_val_acer = m_val["acer"]
            epochs_no_improve = 0
            save_checkpoint(
                model=model,
                epoch=epoch,
                val_metric=best_val_acer,
                save_path=output_checkpoint,
                config=config,
                extra_data={
                    "model_type": model_type,
                    "optimal_threshold": opt_thresh,
                    "val_metrics": m_val
                }
            )
            logger.info(f"  [*] Best checkpoint saved -> {output_checkpoint} (ACER: {best_val_acer*100:.2f}%)")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info(f"[!] Early stopping triggered after {epoch} epochs.")
                break

    logger.info(f"[+] Fine-tuning completed. Best Val ACER: {best_val_acer*100:.2f}%")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune FAS model")
    parser.add_argument("--model", type=str, default="baseline", choices=["baseline", "fusion"], help="Model type")
    parser.add_argument("--base-ckpt", type=str, default=None, help="Base checkpoint to adapt from")
    parser.add_argument("--out-ckpt", type=str, default=None, help="Path to save fine-tuned checkpoint")
    parser.add_argument("--epochs", type=int, default=12, help="Number of fine-tuning epochs")
    parser.add_argument("--live-weight", type=float, default=2.5, help="Class weight for Live class")
    parser.add_argument("--backbone-lr", type=float, default=1e-5, help="Backbone learning rate")
    parser.add_argument("--head-lr", type=float, default=1e-4, help="Classifier head learning rate")
    args = parser.parse_args()

    base_ckpt = args.base_ckpt or f"checkpoints/best_{args.model}_model.pth"
    out_ckpt = args.out_ckpt or f"checkpoints/best_{args.model}_finetuned.pth"

    run_finetuning(
        base_checkpoint=base_ckpt,
        output_checkpoint=out_ckpt,
        model_type=args.model,
        epochs=args.epochs,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        live_weight=args.live_weight
    )


if __name__ == "__main__":
    main()

