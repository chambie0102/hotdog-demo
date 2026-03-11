#!/usr/bin/env python3
"""Hot Dog or Not Hot Dog - Binary Classifier Training Script"""

import argparse
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms, models
from torchvision.datasets import Food101
from torch.optim.lr_scheduler import CosineAnnealingLR

# Optional W&B
try:
    import wandb
    HAS_WANDB = bool(os.environ.get("WANDB_API_KEY"))
except ImportError:
    HAS_WANDB = False


class HotDogDataset(Dataset):
    """Wraps Food101 into binary: hot_dog=1, everything else=0"""

    def __init__(self, food101_dataset, hot_dog_idx, negative_indices, max_negatives_per_class=100):
        self.samples = []
        self.transform = food101_dataset.transform

        # Collect hot dog samples (positive)
        hot_dog_samples = [
            (food101_dataset[i][0], 1)
            for i in range(len(food101_dataset))
            if food101_dataset._labels[i] == hot_dog_idx
        ]
        self.samples.extend(hot_dog_samples)
        print(f"  Hot dog samples: {len(hot_dog_samples)}")

        # Collect negative samples (other foods)
        neg_count = 0
        for i in range(len(food101_dataset)):
            if food101_dataset._labels[i] in negative_indices:
                self.samples.append((food101_dataset[i][0], 0))
                neg_count += 1
                if neg_count >= len(hot_dog_samples):  # Balance classes
                    break
        print(f"  Not-hot-dog samples: {neg_count}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def build_datasets(data_dir="/data"):
    """Build train/val datasets from Food101"""
    print("\n📦 Downloading Food-101 dataset...")

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_food = Food101(root=data_dir, split="train", transform=train_transform, download=True)
    val_food = Food101(root=data_dir, split="test", transform=val_transform, download=True)

    # Find hot_dog class index
    classes = train_food.classes
    hot_dog_idx = classes.index("hot_dog")
    print(f"  Hot dog class index: {hot_dog_idx}")

    # Pick 10 negative classes (other foods)
    negative_classes = ["pizza", "hamburger", "french_fries", "sushi", "tacos",
                        "ice_cream", "steak", "donuts", "fried_rice", "Caesar_salad"]
    # Map to actual class names (Food101 uses underscores)
    neg_indices = []
    for cls in negative_classes:
        # Try exact match or close match
        for i, c in enumerate(classes):
            if c.lower().replace(" ", "_") == cls.lower().replace(" ", "_"):
                neg_indices.append(i)
                break

    print(f"  Using {len(neg_indices)} negative food classes")

    # Build binary datasets
    print("\n🔨 Building binary dataset (hot dog vs not hot dog)...")

    # Simpler approach: iterate and collect indices
    train_pos, train_neg = [], []
    for i in range(len(train_food)):
        label = train_food._labels[i]
        if label == hot_dog_idx:
            train_pos.append(i)
        elif label in neg_indices:
            train_neg.append(i)

    val_pos, val_neg = [], []
    for i in range(len(val_food)):
        label = val_food._labels[i]
        if label == hot_dog_idx:
            val_pos.append(i)
        elif label in neg_indices:
            val_neg.append(i)

    # Balance: use all hot dogs + same number of negatives
    import random
    random.seed(42)
    train_neg = random.sample(train_neg, min(len(train_neg), len(train_pos)))
    val_neg = random.sample(val_neg, min(len(val_neg), len(val_pos)))

    print(f"  Train: {len(train_pos)} hot dogs + {len(train_neg)} not hot dogs")
    print(f"  Val:   {len(val_pos)} hot dogs + {len(val_neg)} not hot dogs")

    return train_food, val_food, hot_dog_idx, neg_indices, \
           train_pos, train_neg, val_pos, val_neg


class BinaryFoodDataset(Dataset):
    """Efficient binary dataset using indices"""
    def __init__(self, food_dataset, pos_indices, neg_indices, hot_dog_idx):
        self.food_dataset = food_dataset
        self.indices = [(i, 1) for i in pos_indices] + [(i, 0) for i in neg_indices]
        import random
        random.shuffle(self.indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        food_idx, label = self.indices[idx]
        image, _ = self.food_dataset[food_idx]
        return image, label


def train(args):
    print("=" * 60)
    print("🌭 HOT DOG OR NOT HOT DOG — Training")
    print("=" * 60)
    print(f"  Batch size: {args.batch_size}")
    print(f"  Epochs:     {args.epochs}")
    print(f"  LR:         {args.lr}")

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print(f"  GPU:        {torch.cuda.get_device_name(0)}")
        print(f"  VRAM:       {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
    else:
        print("  ⚠️  No GPU detected, using CPU")

    # W&B
    if HAS_WANDB:
        wandb.init(project="chamber-demo", name="hotdog-classifier",
                   config=vars(args))
        print("  W&B:        ✅ Logging enabled")
    else:
        print("  W&B:        ❌ Not configured")

    # Data
    train_food, val_food, hot_dog_idx, neg_indices, \
        train_pos, train_neg, val_pos, val_neg = build_datasets()

    train_dataset = BinaryFoodDataset(train_food, train_pos, train_neg, hot_dog_idx)
    val_dataset = BinaryFoodDataset(val_food, val_pos, val_neg, hot_dog_idx)

    num_workers = min(4, os.cpu_count() or 1)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=num_workers, pin_memory=True)

    print(f"\n  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")

    # Model: MobileNetV3-Small with binary head
    print("\n🏗️  Building MobileNetV3-Small (pretrained)...")
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    model = model.to(device)

    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = 0.0
    os.makedirs("/output", exist_ok=True)

    print("\n🚀 Starting training...\n")

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        # Train
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            train_correct += predicted.eq(labels).sum().item()
            train_total += labels.size(0)

        # Validate
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                val_correct += predicted.eq(labels).sum().item()
                val_total += labels.size(0)

        scheduler.step()

        # Metrics
        train_acc = 100.0 * train_correct / train_total
        val_acc = 100.0 * val_correct / val_total
        avg_train_loss = train_loss / train_total
        avg_val_loss = val_loss / val_total
        elapsed = time.time() - epoch_start

        print(f"Epoch {epoch:2d}/{args.epochs} | "
              f"Train Loss: {avg_train_loss:.4f} Acc: {train_acc:.1f}% | "
              f"Val Loss: {avg_val_loss:.4f} Acc: {val_acc:.1f}% | "
              f"Time: {elapsed:.1f}s")

        if HAS_WANDB:
            wandb.log({
                "epoch": epoch,
                "train_loss": avg_train_loss,
                "train_acc": train_acc,
                "val_loss": avg_val_loss,
                "val_acc": val_acc,
                "lr": scheduler.get_last_lr()[0],
            })

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "val_acc": val_acc,
                "epoch": epoch,
                "classes": ["not_hot_dog", "hot_dog"],
            }, "/output/hotdog_model.pth")
            print(f"  💾 New best model saved! ({val_acc:.1f}%)")

    print("\n" + "=" * 60)
    print("🎉 TRAINING COMPLETE!")
    print(f"   Best validation accuracy: {best_val_acc:.1f}%")
    print("   Model saved to: /output/hotdog_model.pth")
    print("=" * 60)

    if HAS_WANDB:
        wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hot Dog or Not Hot Dog Trainer")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    args = parser.parse_args()
    train(args)
