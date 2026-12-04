
"""Custom CNN and manual PyTorch training loop."""

import argparse
import json
import random
from pathlib import Path

import torch
import numpy as np

from torch import nn
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter

from dataset import COCEDataset


# Reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Custom CNN architecture
class SmallCNN(nn.Module):

    def __init__(self, num_classes=2):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d(1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# Main training function
def main(epochs=8):

    set_seed(42)

    # Dataset
    ds = COCEDataset(
    annotation_file="data/grounding_dino/annotations_grounding_dino.json",
    image_dir="data/scraped_images_150",
    augment=True
)

    n_val = max(1, int(0.2 * len(ds)))
    n_train = len(ds) - n_val

    generator = torch.Generator().manual_seed(42)

    train_ds, val_ds = random_split(
        ds,
        [n_train, n_val],
        generator=generator
    )

    # Device selection
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training device:", device)
    print("Total samples:", len(ds))
    print("Training samples:", len(train_ds))
    print("Validation samples:", len(val_ds))

    # DataLoaders
    train_dl = DataLoader(
        train_ds,
        batch_size=4,
        shuffle=True
    )

    val_dl = DataLoader(
        val_ds,
        batch_size=4,
        shuffle=False
    )

    # Model
    model = SmallCNN(
        num_classes=len(ds.cat_to_idx)
    ).to(device)

    # Optimizer and loss
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    criterion = nn.CrossEntropyLoss()

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=2
    )

    # TensorBoard
    writer = SummaryWriter("runs/augle_demo")

    # Training configuration
    best_loss = float("inf")
    patience = 3
    stale = 0

    history = []

    Path("checkpoints").mkdir(exist_ok=True)

    # Training loop
    for epoch in range(epochs):

        model.train()
        train_total = 0

        for x, y in train_dl:

            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            outputs = model(x)
            loss = criterion(outputs, y)

            loss.backward()
            optimizer.step()

            train_total += loss.item() * len(y)

        train_loss = train_total / len(train_ds)

        # Validation
        model.eval()

        val_total = 0
        correct = 0

        with torch.no_grad():

            for x, y in val_dl:

                x = x.to(device)
                y = y.to(device)

                outputs = model(x)

                loss = criterion(outputs, y)

                val_total += loss.item() * len(y)

                predictions = outputs.argmax(dim=1)

                correct += (predictions == y).sum().item()

        val_loss = val_total / len(val_ds)
        val_accuracy = correct / len(val_ds)

        # Scheduler update
        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        # Save metrics
        epoch_metrics = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "validation_loss": round(val_loss, 4),
            "validation_accuracy": round(val_accuracy, 4),
            "learning_rate": current_lr
        }

        history.append(epoch_metrics)

        # TensorBoard scalar logging
        writer.add_scalar(
            "loss/train", train_loss, epoch
        )

        writer.add_scalar(
            "loss/validation", val_loss, epoch
        )

        writer.add_scalar(
            "accuracy/validation", val_accuracy, epoch
        )

        writer.add_scalar(
            "learning_rate", current_lr, epoch
        )

        # Log augmented sample images at each epoch
        sample_images, _ = next(iter(train_dl))

        writer.add_images(
            "augmented_training_samples",
            sample_images[:4],
            epoch
        )

        # Console output
        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f} | "
            f"Validation Accuracy: {val_accuracy:.3f} | "
            f"LR: {current_lr:.6f}"
        )

        # Best model checkpoint
        if val_loss < best_loss:

            best_loss = val_loss
            stale = 0

            torch.save(
                model.state_dict(),
                "model.pt"
            )

            torch.save(
                model.state_dict(),
                "checkpoints/best_model.pt"
            )

            print("Best model checkpoint saved.")

        else:

            stale += 1

            if stale >= patience:

                print("Early stopping triggered.")
                break

    # Save training metrics
    with open("metrics.json", "w") as f:

        json.dump(
            history,
            f,
            indent=4
        )

    writer.close()

    print("\nTraining completed successfully!")
    print("Model saved: model.pt")
    print("Metrics saved: metrics.json")
    print("TensorBoard logs: runs/augle_demo")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=8
    )

    args = parser.parse_args()

    main(args.epochs)
