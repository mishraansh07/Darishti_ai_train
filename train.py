import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from sklearn.metrics import classification_report
from PIL import Image

# Configuration
NUM_CLASSES = 112
EPOCHS = 10
SAVE_DIR = "/kaggle/working/checkpoints"
os.makedirs(SAVE_DIR, exist_ok=True)

# Auto-detect dataset location
DATA_DIR_OPTIONS = [
    "/root/.cache/kagglehub/datasets/anshmishra777/darishtiaiv1/versions/1/Drishti_AI_Balanced",
    "/kaggle/input/darishtiaiv1-01/Drishti_AI_Balanced"
]

DATA_DIR = None
for path in DATA_DIR_OPTIONS:
    if os.path.exists(path):
        DATA_DIR = path
        print(f"Using dataset path: {DATA_DIR}")
        break

if DATA_DIR is None:
    raise FileNotFoundError("Dataset not found in expected locations. Please check your Kaggle input path.")

EARLY_STOPPING_PATIENCE = 3
UNFREEZE_AFTER = 3
SEED = 42

# Set random seeds for reproducibility
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Data augmentation and normalization
train_tfms = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(8),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_tfms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Count images in each split
def count_images_in_split(split_path):
    total = 0
    class_dirs = [d for d in os.listdir(split_path) if os.path.isdir(os.path.join(split_path, d))]
    for class_dir in tqdm(class_dirs, desc=f"Counting images in {os.path.basename(split_path)}"):
        class_path = os.path.join(split_path, class_dir)
        total += len(os.listdir(class_path))
    return total, len(class_dirs)

# Verify dataset structure
for split in ["train", "validation", "test"]:
    path = os.path.join(DATA_DIR, split)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing folder: {path}")
    else:
        total_images, num_classes = count_images_in_split(path)
        print(f"{split.capitalize()} set: {num_classes} classes, {total_images} images total")

# Load datasets
print("\nInitializing datasets...")

start = time.time()
train_ds = ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_tfms)
print(f"Train dataset loaded: {len(train_ds)} images | Time: {time.time() - start:.2f}s")

start = time.time()
val_ds = ImageFolder(os.path.join(DATA_DIR, "validation"), transform=val_tfms)
print(f"Validation dataset loaded: {len(val_ds)} images | Time: {time.time() - start:.2f}s")

start = time.time()
test_ds = ImageFolder(os.path.join(DATA_DIR, "test"), transform=val_tfms)
print(f"Test dataset loaded: {len(test_ds)} images | Time: {time.time() - start:.2f}s")

# Setup device and data loaders
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 24
num_workers = min(4, os.cpu_count() // 2)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=num_workers, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers, pin_memory=True)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers, pin_memory=True)

# Initialize model with pretrained weights
model = models.efficientnet_v2_s(weights="IMAGENET1K_V1")
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, NUM_CLASSES)

# Freeze all layers except classifier
for name, param in model.named_parameters():
    if "classifier" not in name:
        param.requires_grad = False

model = model.to(device)

# Setup training components
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=2e-4, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
scaler = GradScaler()

# Resume from checkpoint if exists
start_epoch = 0
best_val_acc = 0
resume_path = os.path.join(SAVE_DIR, "latest_checkpoint.pth")

if os.path.exists(resume_path):
    checkpoint = torch.load(resume_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    start_epoch = checkpoint["epoch"]
    best_val_acc = checkpoint["best_val_acc"]
    print(f"Resumed from epoch {start_epoch} | Best Val Acc: {best_val_acc:.2f}%")

# Training function
def train_one_epoch(epoch):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for i, (imgs, labels) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1} Train")):
        try:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type=str(device)):
                outputs = model(imgs.float())
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        except OSError as e:
            print(f"Error loading image in batch {i}: {e}")
            continue
    return total_loss / len(train_ds), 100 * correct / total

# Evaluation function
def evaluate(loader, name="Val"):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    preds_all, labels_all = [], []
    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc=f"{name} Eval"):
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(1)
            preds_all.extend(preds.cpu().numpy())
            labels_all.extend(labels.cpu().numpy())
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return total_loss / len(loader.dataset), 100 * correct / total, np.array(preds_all), np.array(labels_all)

# Training loop with early stopping
patience = 0
for epoch in range(start_epoch, EPOCHS):
    # Unfreeze top layers after specified epoch
    if epoch == UNFREEZE_AFTER:
        print("Unfreezing top layers for fine-tuning...")
        for name, param in model.named_parameters():
            if any(f"features.{i}" in name for i in [6,7,8,9]):
                param.requires_grad = True
        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-5)

    train_loss, train_acc = train_one_epoch(epoch)
    val_loss, val_acc, _, _ = evaluate(val_loader, name="Val")
    scheduler.step()

    print(f"Epoch {epoch+1}/{EPOCHS} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

    # Save best model and check early stopping
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_model.pth"))
        patience = 0
        print("Best model updated.")
    else:
        patience += 1
        if patience >= EARLY_STOPPING_PATIENCE:
            print("Early stopping triggered.")
            break

    # Save checkpoint
    torch.save({
        "epoch": epoch + 1,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "best_val_acc": best_val_acc
    }, resume_path)
    print(f"Checkpoint saved (epoch {epoch+1}).")

# Final test evaluation
print("Evaluating on test set...")
model.load_state_dict(torch.load(os.path.join(SAVE_DIR, "best_model.pth")))
test_loss, test_acc, test_preds, test_labels = evaluate(test_loader, name="Test")

print(f"Test Accuracy: {test_acc:.2f}% | Test Loss: {test_loss:.4f}")
print(classification_report(test_labels, test_preds, target_names=train_ds.classes))