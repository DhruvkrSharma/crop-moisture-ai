"""
Training pipeline for multi-task crop classification and moisture estimation.
Includes training loop, validation, metrics logging, and model checkpointing.
"""

import os
import time
import json
import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report)
from tqdm import tqdm

from src.model import MultiTaskNet, MultiTaskLoss, build_model
from src.data_loader import create_data_loaders
from src.utils import load_config


class Trainer:
    """Training manager for the multi-task crop-moisture model."""

    def __init__(self, config=None, device=None):
        self.config = config or load_config()
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.history = {"train_loss": [], "val_loss": [],
                        "val_accuracy": [], "val_f1": [],
                        "val_rmse": [], "lr": []}
        self.best_val_loss = float("inf")
        self.patience_counter = 0

    def train(self, dataset_type="synthetic", save_dir="models"):
        """Full training pipeline."""
        os.makedirs(save_dir, exist_ok=True)
        cfg = self.config

        print(f"{'='*60}")
        print(f"  Crop Type & Moisture Analysis - Training")
        print(f"  Device: {self.device}")
        print(f"  Backbone: {cfg['model']['backbone']}")
        print(f"  Classes: {cfg['model']['num_classes']}")
        print(f"{'='*60}\n")

        # Data
        print("Loading data...")
        train_loader, val_loader, num_classes, in_channels = \
            create_data_loaders(cfg, dataset_type)
        print(f"  Train batches: {len(train_loader)}")
        print(f"  Val batches:   {len(val_loader)}")
        print(f"  Input channels: {in_channels}\n")

        # Model
        model = MultiTaskNet(
            backbone_name=cfg["model"]["backbone"],
            num_classes=num_classes,
            in_channels=in_channels,
            pretrained=cfg["model"]["pretrained"],
            dropout=cfg["model"]["dropout"],
        ).to(self.device)

        total_params = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Total params:     {total_params:,}")
        print(f"  Trainable params: {trainable:,}\n")

        # Loss & Optimizer
        criterion = MultiTaskLoss(alpha=cfg["training"]["loss_alpha"],
                                  num_classes=num_classes)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["training"]["learning_rate"],
            weight_decay=cfg["training"]["weight_decay"],
        )

        scheduler = ReduceLROnPlateau(
            optimizer, mode="min",
            patience=cfg["training"]["scheduler_patience"],
            factor=cfg["training"]["scheduler_factor"],
        )

        # Mixed precision
        use_amp = cfg["training"]["use_amp"] and self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda") if use_amp else None

        # Training loop
        epochs = cfg["training"]["epochs"]
        for epoch in range(1, epochs + 1):
            t0 = time.time()

            # Train
            train_loss = self._train_epoch(
                model, train_loader, criterion, optimizer, scaler, use_amp)

            # Validate
            val_metrics = self._validate(model, val_loader, criterion)

            # Scheduler
            scheduler.step(val_metrics["val_loss"])
            current_lr = optimizer.param_groups[0]["lr"]

            # Log
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_metrics["val_loss"])
            self.history["val_accuracy"].append(val_metrics["accuracy"])
            self.history["val_f1"].append(val_metrics["f1"])
            self.history["val_rmse"].append(val_metrics["rmse"])
            self.history["lr"].append(current_lr)

            elapsed = time.time() - t0
            print(f"Epoch {epoch:3d}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_metrics['val_loss']:.4f} | "
                  f"Acc: {val_metrics['accuracy']:.3f} | "
                  f"F1: {val_metrics['f1']:.3f} | "
                  f"RMSE: {val_metrics['rmse']:.4f} | "
                  f"LR: {current_lr:.2e} | "
                  f"Time: {elapsed:.1f}s")

            # Checkpoint
            if val_metrics["val_loss"] < self.best_val_loss:
                self.best_val_loss = val_metrics["val_loss"]
                self.patience_counter = 0
                self._save_checkpoint(model, optimizer, epoch, save_dir)
                print(f"  >> Saved best model (val_loss={self.best_val_loss:.4f})")
            else:
                self.patience_counter += 1

            # Early stopping
            if self.patience_counter >= cfg["training"]["early_stop_patience"]:
                print(f"\nEarly stopping at epoch {epoch}")
                break

        # Save final history
        self._save_history(save_dir)
        print(f"\nTraining complete. Best val loss: {self.best_val_loss:.4f}")
        return model, self.history

    def _train_epoch(self, model, loader, criterion, optimizer, scaler, use_amp):
        model.train()
        total_loss = 0.0

        for imgs, crops, moisture in tqdm(loader, desc="Training", leave=False):
            imgs = imgs.to(self.device)
            crops = crops.to(self.device)
            moisture = moisture.to(self.device)

            optimizer.zero_grad()

            if use_amp:
                with torch.amp.autocast("cuda"):
                    logits, pred_moist = model(imgs)
                    loss, _, _ = criterion(logits, crops, pred_moist, moisture)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits, pred_moist = model(imgs)
                loss, _, _ = criterion(logits, crops, pred_moist, moisture)
                loss.backward()
                optimizer.step()

            total_loss += loss.item()

        return total_loss / len(loader)

    @torch.no_grad()
    def _validate(self, model, loader, criterion):
        model.eval()
        total_loss = 0.0
        all_preds, all_targets = [], []
        all_moist_preds, all_moist_targets = [], []

        for imgs, crops, moisture in loader:
            imgs = imgs.to(self.device)
            crops = crops.to(self.device)
            moisture = moisture.to(self.device)

            logits, pred_moist = model(imgs)
            loss, _, _ = criterion(logits, crops, pred_moist, moisture)
            total_loss += loss.item()

            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(crops.cpu().numpy())
            all_moist_preds.extend(pred_moist.cpu().numpy())
            all_moist_targets.extend(moisture.cpu().numpy())

        accuracy = accuracy_score(all_targets, all_preds)
        f1 = f1_score(all_targets, all_preds, average="weighted", zero_division=0)
        rmse = np.sqrt(np.mean((np.array(all_moist_preds) - np.array(all_moist_targets))**2))

        return {"val_loss": total_loss / len(loader),
                "accuracy": accuracy, "f1": f1, "rmse": rmse}

    def _save_checkpoint(self, model, optimizer, epoch, save_dir):
        path = os.path.join(save_dir, "best_model.pth")
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": self.best_val_loss,
            "config": self.config,
        }, path)

    def _save_history(self, save_dir):
        path = os.path.join(save_dir, "training_history.json")
        # Convert numpy types to native Python for JSON serialization
        serializable = {}
        for key, values in self.history.items():
            serializable[key] = [float(v) for v in values]
        with open(path, "w") as f:
            json.dump(serializable, f, indent=2)


def main():
    """Entry point for training."""
    import argparse
    parser = argparse.ArgumentParser(description="Train Crop-Moisture Model")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="synthetic",
                        choices=["synthetic", "eurosat", "sentinel"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--save-dir", type=str, default="models")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.epochs:
        config["training"]["epochs"] = args.epochs
    if args.batch_size:
        config["training"]["batch_size"] = args.batch_size
    if args.lr:
        config["training"]["learning_rate"] = args.lr
    if args.backbone:
        config["model"]["backbone"] = args.backbone

    trainer = Trainer(config=config)
    trainer.train(dataset_type=args.dataset, save_dir=args.save_dir)


if __name__ == "__main__":
    main()
