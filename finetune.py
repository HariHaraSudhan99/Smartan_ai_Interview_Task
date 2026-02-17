import os
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import decord
from decord import VideoReader
decord.bridge.set_bridge("torch")

from pytorchvideo.models.hub import x3d_xs, x3d_s, x3d_m, x3d_l

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns


# -----------------------
# Config
# -----------------------
DATA_ROOT   = "Datasets_split"
MODEL_SIZE  = "s"     # "xs" | "s" | "m" | "l"
NUM_CLASSES = None    # auto-inferred from train folders
NUM_FRAMES  = 25
SAMPLE_RATE = 4
SIZE        = 224

BATCH_SIZE  = 8
EPOCHS      = 5
LR          = 2e-4
WEIGHT_DECAY= 0.05
SEED        = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(SEED)
torch.manual_seed(SEED)


# -----------------------
# Dataset
# -----------------------
class FolderVideoDataset(Dataset):
    """
    root/split/class_name/*.mp4
    Returns:
      x: float tensor [C, T, H, W]
      y: long
    """
    def __init__(self, root: str, split: str, num_frames=16, sample_rate=4, size=224):
        self.root = Path(root) / split
        self.num_frames = num_frames
        self.sample_rate = sample_rate
        self.size = size

        classes = sorted([d.name for d in self.root.iterdir() if d.is_dir()])
        if not classes:
            raise ValueError(f"No class folders found under: {self.root}")

        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.samples = []
        for c in classes:
            for p in (self.root / c).iterdir():
                if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}:
                    self.samples.append((str(p), self.class_to_idx[c]))

        if not self.samples:
            raise ValueError(f"No video files found under: {self.root}")

    def __len__(self):
        return len(self.samples)

    def _center_crop_square(self, x):
        # x: [T, C, H, W]
        _, _, h, w = x.shape
        short = min(h, w)
        top = (h - short) // 2
        left = (w - short) // 2
        return x[:, :, top:top+short, left:left+short]

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        vr = VideoReader(path)
        total = len(vr)

        span = self.num_frames * self.sample_rate
        if total > span:
            start = random.randint(0, total - span)
        else:
            start = 0

        frame_ids = [min(start + i * self.sample_rate, total - 1) for i in range(self.num_frames)]
        frames = vr.get_batch(frame_ids)  # [T,H,W,C] uint8 torch
        frames = frames.permute(0, 3, 1, 2).float() / 255.0  # [T,C,H,W]

        frames = self._center_crop_square(frames)
        frames = F.interpolate(frames, size=(self.size, self.size), mode="bilinear", align_corners=False)

        x = frames.permute(1, 0, 2, 3).contiguous()  # [C,T,H,W]
        y = torch.tensor(label, dtype=torch.long)
        return x, y


def collate_fn(batch):
    xs, ys = zip(*batch)
    x = torch.stack(xs, dim=0)  # [B,C,T,H,W]
    y = torch.stack(ys, dim=0)
    return x, y


# -----------------------
# Model (PyTorchVideo)
# -----------------------
def load_x3d(num_classes: int, model_size: str = "s", pretrained: bool = True):
    if model_size == "xs":
        model = x3d_xs(pretrained=pretrained)
    elif model_size == "s":
        model = x3d_s(pretrained=pretrained)
    elif model_size == "m":
        model = x3d_m(pretrained=pretrained)
    elif model_size == "l":
        model = x3d_l(pretrained=pretrained)
    else:
        raise ValueError("MODEL_SIZE must be one of: xs, s, m, l")

    # Replace the classifier head safely
    # In PyTorchVideo X3D, classifier is typically at model.blocks[-1].proj
    # We'll handle a couple of common variants.
    replaced = False
    if hasattr(model, "blocks") and len(model.blocks) > 0:
        last = model.blocks[-1]
        if hasattr(last, "proj") and isinstance(last.proj, nn.Linear):
            in_features = last.proj.in_features
            last.proj = nn.Linear(in_features, num_classes)
            replaced = True

    if not replaced:
        # fallback: search for last Linear and replace it
        linear_layers = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
        if not linear_layers:
            raise RuntimeError("Could not find a Linear layer to replace for classification head.")
        name, layer = linear_layers[-1]
        in_features = layer.in_features
        # set via attribute path
        parent = model
        parts = name.split(".")
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], nn.Linear(in_features, num_classes))

    return model


# -----------------------
# Train / Eval
# -----------------------
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total, correct = 0, 0
    running_loss = 0.0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = loss_fn(logits, y)

        running_loss += loss.item() * x.size(0)
        pred = logits.argmax(dim=-1)
        correct += (pred == y).sum().item()
        total += x.size(0)

    return running_loss / max(1, total), correct / max(1, total)


def get_projection_head(model):
    """
    Extract the projection head from X3D model.
    In PyTorchVideo X3D, the projection head is at model.blocks[-1].proj
    """
    if hasattr(model, "blocks") and len(model.blocks) > 0:
        last_block = model.blocks[-1]
        if hasattr(last_block, "proj") and isinstance(last_block.proj, nn.Linear):
            return last_block.proj
    return None


def freeze_all_except_projection_head(model):
    """Freeze all layers except the projection head."""
    for name, param in model.named_parameters():
        param.requires_grad = False
    
    # Unfreeze projection head
    proj_head = get_projection_head(model)
    if proj_head is not None:
        for param in proj_head.parameters():
            param.requires_grad = True
    print("✅ Frozen all layers except projection head")


def unfreeze_all_layers(model):
    """Unfreeze all layers."""
    for param in model.parameters():
        param.requires_grad = True
    print("✅ Unfrozen all layers")


def build_new_projection_head(model, num_classes):
    """Build a new projection head with two linear layers and replace the old one."""
    if hasattr(model, "blocks") and len(model.blocks) > 0:
        last_block = model.blocks[-1]
        if hasattr(last_block, "proj") and isinstance(last_block.proj, nn.Linear):
            in_features = last_block.proj.in_features
            # Freeze all other layers
            for param in model.parameters():
                param.requires_grad = False
            # Create new projection head with two linear layers
            last_block.proj = nn.Sequential(
                nn.Linear(in_features, 2048),
                nn.ReLU(),
                nn.Linear(2048, num_classes)
            )
            print(f"✅ Built new projection head: {in_features} -> 2048 -> {num_classes}")


def plot_metrics(metrics_dict, config_name, output_dir="results"):
    """Plot Loss vs Epoch and Accuracy vs Epoch."""
    os.makedirs(output_dir, exist_ok=True)
    
    epochs = list(range(1, len(metrics_dict["train_loss"]) + 1))
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    axes[0].plot(epochs, metrics_dict["train_loss"], 'b-o', label="Train Loss", linewidth=2)
    axes[0].plot(epochs, metrics_dict["val_loss"], 'g-s', label="Val Loss", linewidth=2)
    axes[0].plot(epochs, metrics_dict["test_loss"], 'r-^', label="Test Loss", linewidth=2)
    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Loss", fontsize=12)
    axes[0].set_title(f"Loss vs Epoch - {config_name}", fontsize=14, fontweight="bold")
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(epochs, metrics_dict["train_acc"], 'b-o', label="Train Accuracy", linewidth=2)
    axes[1].plot(epochs, metrics_dict["val_acc"], 'g-s', label="Val Accuracy", linewidth=2)
    axes[1].plot(epochs, metrics_dict["test_acc"], 'r-^', label="Test Accuracy", linewidth=2)
    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Accuracy", fontsize=12)
    axes[1].set_title(f"Accuracy vs Epoch - {config_name}", fontsize=14, fontweight="bold")
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{config_name}_metrics.png", dpi=300, bbox_inches="tight")
    print(f"📊 Saved plot: {output_dir}/{config_name}_metrics.png")
    plt.close()


def get_predictions_and_labels(model, loader, device):
    """Get predictions and true labels for a dataset."""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            preds = logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    
    return np.array(all_preds), np.array(all_labels)


def plot_confusion_matrix(y_true, y_pred, class_names, config_name, output_dir="results"):
    """Plot and save confusion matrix."""
    os.makedirs(output_dir, exist_ok=True)
    
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'}, ax=ax)
    ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax.set_title(f'Confusion Matrix - {config_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{config_name}_confusion_matrix.png", dpi=300, bbox_inches="tight")
    print(f"📊 Saved confusion matrix: {output_dir}/{config_name}_confusion_matrix.png")
    plt.close()


def print_classification_report(model, test_loader, device, class_names, config_name, output_dir="results"):
    """Print classification report and plot confusion matrix for test data."""
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"📋 CLASSIFICATION REPORT - {config_name}")
    print(f"{'='*70}")
    
    y_pred, y_true = get_predictions_and_labels(model, test_loader, device)
    
    # Print classification report
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report)
    
    # Save report to file
    report_path = f"{output_dir}/{config_name}_classification_report.txt"
    with open(report_path, 'w') as f:
        f.write(f"Classification Report - {config_name}\n")
        f.write(f"{'='*70}\n\n")
        f.write(report)
    print(f"📄 Saved report: {report_path}")
    
    # Plot confusion matrix
    plot_confusion_matrix(y_true, y_pred, class_names, config_name, output_dir)
    
    return y_pred, y_true


def train_all_layers_unfrozen(model, train_loader, val_loader, test_loader, 
                              num_epochs, lr, weight_decay, device):
    """
    Training function 1: All layers unfrozen.
    """
    print("\n" + "="*70)
    print("🔓 TRAINING CONFIG 1: ALL LAYERS UNFROZEN")
    print("="*70)
    
    unfreeze_all_layers(model)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs * len(train_loader))
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))
    
    metrics = {
        "train_loss": [], "val_loss": [], "test_loss": [],
        "train_acc": [], "val_acc": [], "test_acc": []
    }
    
    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        total, correct = 0, 0
        
        for step, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)
            
            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                logits = model(x)
                loss = loss_fn(logits, y)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            
            running_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=-1)
            correct += (pred == y).sum().item()
            total += x.size(0)
            
            if step % 20 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {running_loss/total:.4f}")
        
        train_loss = running_loss / total
        train_acc = correct / total
        val_loss, val_acc = evaluate(model, val_loader, device)
        test_loss, test_acc = evaluate(model, test_loader, device)
        
        metrics["train_loss"].append(train_loss)
        metrics["train_acc"].append(train_acc)
        metrics["val_loss"].append(val_loss)
        metrics["val_acc"].append(val_acc)
        metrics["test_loss"].append(test_loss)
        metrics["test_acc"].append(test_acc)
        
        print(f"[Epoch {epoch:3d}] Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
              f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")
    
    plot_metrics(metrics, "Config1_AllLayers_Unfrozen")
    return model, metrics


def train_all_except_projection_head_frozen(model, train_loader, val_loader, test_loader, 
                                             num_epochs, lr, weight_decay, device):
    """
    Training function 2: All layers except projection head frozen.
    """
    print("\n" + "="*70)
    print("❄️  TRAINING CONFIG 2: ALL LAYERS EXCEPT PROJECTION HEAD FROZEN")
    print("="*70)
    
    freeze_all_except_projection_head(model)
    
    # Only optimize projection head parameters
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], 
        lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs * len(train_loader))
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))
    
    metrics = {
        "train_loss": [], "val_loss": [], "test_loss": [],
        "train_acc": [], "val_acc": [], "test_acc": []
    }
    
    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        total, correct = 0, 0
        
        for step, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)
            
            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                logits = model(x)
                loss = loss_fn(logits, y)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            
            running_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=-1)
            correct += (pred == y).sum().item()
            total += x.size(0)
            
            if step % 20 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {running_loss/total:.4f}")
        
        train_loss = running_loss / total
        train_acc = correct / total
        val_loss, val_acc = evaluate(model, val_loader, device)
        test_loss, test_acc = evaluate(model, test_loader, device)
        
        metrics["train_loss"].append(train_loss)
        metrics["train_acc"].append(train_acc)
        metrics["val_loss"].append(val_loss)
        metrics["val_acc"].append(val_acc)
        metrics["test_loss"].append(test_loss)
        metrics["test_acc"].append(test_acc)
        
        print(f"[Epoch {epoch:3d}] Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
              f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")
    
    plot_metrics(metrics, "Config2_ProjHead_Only")
    return model, metrics


def train_with_new_projection_head(model, train_loader, val_loader, test_loader, 
                                    num_epochs, lr, weight_decay, device, num_classes):
    """
    Training function 3: New projection head built.
    """
    print("\n" + "="*70)
    print("🆕 TRAINING CONFIG 3: NEW PROJECTION HEAD BUILT")
    print("="*70)
    
    build_new_projection_head(model, num_classes)
    
    # Only optimize projection head parameters
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], 
        lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs * len(train_loader))
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))
    
    metrics = {
        "train_loss": [], "val_loss": [], "test_loss": [],
        "train_acc": [], "val_acc": [], "test_acc": []
    }
    
    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        total, correct = 0, 0
        
        for step, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)
            
            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                logits = model(x)
                loss = loss_fn(logits, y)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            
            running_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=-1)
            correct += (pred == y).sum().item()
            total += x.size(0)
            
            if step % 20 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {running_loss/total:.4f}")
        
        train_loss = running_loss / total
        train_acc = correct / total
        val_loss, val_acc = evaluate(model, val_loader, device)
        test_loss, test_acc = evaluate(model, test_loader, device)
        
        metrics["train_loss"].append(train_loss)
        metrics["train_acc"].append(train_acc)
        metrics["val_loss"].append(val_loss)
        metrics["val_acc"].append(val_acc)
        metrics["test_loss"].append(test_loss)
        metrics["test_acc"].append(test_acc)
        
        print(f"[Epoch {epoch:3d}] Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
              f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")
    
    plot_metrics(metrics, "Config3_NewProjHead")
    return model, metrics


def main():
    train_ds = FolderVideoDataset(DATA_ROOT, "train", NUM_FRAMES, SAMPLE_RATE, SIZE)
    val_ds   = FolderVideoDataset(DATA_ROOT, "val",   NUM_FRAMES, SAMPLE_RATE, SIZE)
    test_ds  = FolderVideoDataset(DATA_ROOT, "test",  NUM_FRAMES, SAMPLE_RATE, SIZE)

    num_classes = len(train_ds.class_to_idx)
    print("Classes:", train_ds.class_to_idx)
    print("Device:", DEVICE)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=4, pin_memory=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=4, pin_memory=True, collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=4, pin_memory=True, collate_fn=collate_fn
    )

    """
    # ========== CONFIG 1: ALL LAYERS UNFROZEN ==========
    print("\n" + "#"*70)
    print("# CONFIGURATION 1: ALL LAYERS UNFROZEN")
    print("#"*70)
    model_1 = load_x3d(num_classes=num_classes, model_size=MODEL_SIZE, pretrained=True).to(DEVICE)
    print("\n========== X3D MODEL (string) ==========\n")
    print(model_1)
    print("\n========================================\n")
    
    proj_head = get_projection_head(model_1)
    print(f"\n✓ Projection Head Found: {proj_head}")
    print(f"  Location: model.blocks[-1].proj")
    print(f"  Type: {type(proj_head)}\n")
    
    model_1, metrics_1 = train_all_layers_unfrozen(
        model_1, train_loader, val_loader, test_loader,
        num_epochs=EPOCHS, lr=LR, weight_decay=WEIGHT_DECAY, device=DEVICE
    )
    """
    # ========== CONFIG 2: ALL EXCEPT PROJECTION HEAD FROZEN ==========
    print("\n" + "#"*70)
    print("# CONFIGURATION 2: ALL LAYERS EXCEPT PROJECTION HEAD FROZEN")
    print("#"*70)
    model_2 = load_x3d(num_classes=num_classes, model_size=MODEL_SIZE, pretrained=True).to(DEVICE)
    model_2, metrics_2 = train_all_except_projection_head_frozen(
        model_2, train_loader, val_loader, test_loader,
        num_epochs=EPOCHS, lr=LR, weight_decay=WEIGHT_DECAY, device=DEVICE
    )
    """
    # ========== CONFIG 3: NEW PROJECTION HEAD ==========
    print("\n" + "#"*70)
    print("# CONFIGURATION 3: NEW PROJECTION HEAD BUILT")
    print("#"*70)
    model_3 = load_x3d(num_classes=num_classes, model_size=MODEL_SIZE, pretrained=True).to(DEVICE)
    model_3, metrics_3 = train_with_new_projection_head(
        model_3, train_loader, val_loader, test_loader,
        num_epochs=EPOCHS, lr=LR, weight_decay=WEIGHT_DECAY, device=DEVICE, 
        num_classes=num_classes
    )
    """
    # ========== SAVE RESULTS ==========
    os.makedirs("x3d_pytorchvideo_finetuned", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    
    # Get class names for classification report
    class_names = list(train_ds.class_to_idx.keys())
    
    # ========== CLASSIFICATION REPORTS AND CONFUSION MATRICES ==========
    print("\n" + "#"*70)
    print("# GENERATING CLASSIFICATION REPORTS AND CONFUSION MATRICES")
    print("#"*70)
    
    # pred_1, true_1 = print_classification_report(model_1, test_loader, DEVICE, class_names, 
    #                                              "Config1_AllLayers_Unfrozen")
    pred_2, true_2 = print_classification_report(model_2, test_loader, DEVICE, class_names, 
                                                  "Config2_ProjHead_Only")
    # pred_3, true_3 = print_classification_report(model_3, test_loader, DEVICE, class_names, 
    #                                              "Config3_NewProjHead")
    
    # Save all models
    """
    torch.save(
        {
            "state_dict": model_1.state_dict(),
            "class_to_idx": train_ds.class_to_idx,
            "model_size": MODEL_SIZE,
            "num_frames": NUM_FRAMES,
            "sample_rate": SAMPLE_RATE,
            "size": SIZE,
            "config": "All layers unfrozen",
            "metrics": metrics_1,
        },
        "x3d_pytorchvideo_finetuned/model_config1_all_unfrozen.pt",
    )
    print("✅ Saved: x3d_pytorchvideo_finetuned/model_config1_all_unfrozen.pt")
    """
    
    torch.save(
        {
            "state_dict": model_2.state_dict(),
            "class_to_idx": train_ds.class_to_idx,
            "model_size": MODEL_SIZE,
            "num_frames": NUM_FRAMES,
            "sample_rate": SAMPLE_RATE,
            "size": SIZE,
            "config": "All except projection head frozen",
            "metrics": metrics_2,
        },
        "x3d_pytorchvideo_finetuned/model_config2_proj_head_only.pt",
    )
    print("✅ Saved: x3d_pytorchvideo_finetuned/model_config2_proj_head_only.pt")
    
    """
    torch.save(
        {
            "state_dict": model_3.state_dict(),
            "class_to_idx": train_ds.class_to_idx,
            "model_size": MODEL_SIZE,
            "num_frames": NUM_FRAMES,
            "sample_rate": SAMPLE_RATE,
            "size": SIZE,
            "config": "New projection head",
            "metrics": metrics_3,
        },
        "x3d_pytorchvideo_finetuned/model_config3_new_proj_head.pt",
    )
    print("✅ Saved: x3d_pytorchvideo_finetuned/model_config3_new_proj_head.pt")
    """
    # ========== SUMMARY ==========
    print("\n" + "="*70)
    print("🎉 TRAINING COMPLETE!")
    print("="*70)
    print("\n📊 Results Summary:")
    """
    print(f"\nConfig 1 (All Unfrozen):")
    print(f"  Final Val Loss: {metrics_1['val_loss'][-1]:.4f}, Val Acc: {metrics_1['val_acc'][-1]:.4f}")
    print(f"  Final Test Loss: {metrics_1['test_loss'][-1]:.4f}, Test Acc: {metrics_1['test_acc'][-1]:.4f}")
    """
    print(f"\nConfig 2 (Projection Head Only):")
    print(f"  Final Val Loss: {metrics_2['val_loss'][-1]:.4f}, Val Acc: {metrics_2['val_acc'][-1]:.4f}")
    print(f"  Final Test Loss: {metrics_2['test_loss'][-1]:.4f}, Test Acc: {metrics_2['test_acc'][-1]:.4f}")
    
    """
    print(f"\nConfig 3 (New Projection Head):")
    print(f"  Final Val Loss: {metrics_3['val_loss'][-1]:.4f}, Val Acc: {metrics_3['val_acc'][-1]:.4f}")
    print(f"  Final Test Loss: {metrics_3['test_loss'][-1]:.4f}, Test Acc: {metrics_3['test_acc'][-1]:.4f}")
    """
    print("\n📈 Generated Files:")
    print("\nMetrics Plots:")
    #print("   - results/Config1_AllLayers_Unfrozen_metrics.png")
    print("   - results/Config2_ProjHead_Only_metrics.png")
    #print("   - results/Config3_NewProjHead_metrics.png")
    
    print("\nConfusion Matrices:")
    #print("   - results/Config1_AllLayers_Unfrozen_confusion_matrix.png")
    print("   - results/Config2_ProjHead_Only_confusion_matrix.png")
    #print("   - results/Config3_NewProjHead_confusion_matrix.png")
    
    print("\nClassification Reports:")
    #print("   - results/Config1_AllLayers_Unfrozen_classification_report.txt")
    print("   - results/Config2_ProjHead_Only_classification_report.txt")
    #print("   - results/Config3_NewProjHead_classification_report.txt")
    
    print("\nSaved Models:")
    #print("   - x3d_pytorchvideo_finetuned/model_config1_all_unfrozen.pt")
    print("   - x3d_pytorchvideo_finetuned/model_config2_proj_head_only.pt")
    #print("   - x3d_pytorchvideo_finetuned/model_config3_new_proj_head.pt")


if __name__ == "__main__":
    main()