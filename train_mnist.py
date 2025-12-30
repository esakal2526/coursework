
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from models.cnn_mnist import MNISTCNN


# -----------------------------
# Reproducibility
# -----------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------------
# Gaussian noise augmentation
# -----------------------------
class AddGaussianNoise:
    def __init__(self, mean=0.0, std=0.1):
            self.mean = mean
            self.std = std

    def __call__(self, tensor):
            return tensor + torch.randn_like(tensor) * self.std + self.mean


# -----------------------------
# Select subset: <=50 images per class
# -----------------------------
def select_few_shot(dataset, classes, max_per_class=200):
    class_counts = {c: 0 for c in classes}
    indices = []

    for idx, (_, label) in enumerate(dataset):
        if label in classes and class_counts[label] < max_per_class:
            indices.append(idx)
            class_counts[label] += 1

        if all(class_counts[c] >= max_per_class for c in classes):
            break

    return Subset(dataset, indices)


# -----------------------------
# Training / evaluation
# -----------------------------
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    return correct / total


def main():
    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Select 5 classes ----
    selected_classes = [0, 1, 2, 3, 4]
# ---- Transforms ----
    train_transform = transforms.Compose([
        transforms.RandomCrop(28, padding=2),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        AddGaussianNoise(0.0, 0.15),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor()
    ])

    # ---- Datasets ----
    train_full = datasets.MNIST(
        root="data",
        train=True,
        download=True,
        transform=train_transform
    )

    test_full = datasets.MNIST(
        root="data",
        train=False,
        download=True,
        transform=test_transform
    )

    train_set = select_few_shot(train_full, selected_classes, max_per_class=50)
    test_set = select_few_shot(test_full, selected_classes, max_per_class=50)

    train_loader = DataLoader(train_set, batch_size=256, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False)

    # ---- Model ----
    model = MNISTCNN(num_classes=5).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # ---- Training loop ----
    epochs = 100
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_acc = evaluate(model, train_loader, device)
        test_acc = evaluate(model, test_loader, device)

        print(
            f"Epoch [{epoch:03d}/{epochs}] "
            f"Loss: {total_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Test Acc: {test_acc:.3f}"
        )

    # ---- Save model ----
    os.makedirs("models/weights", exist_ok=True)
    torch.save(model.state_dict(), "models/weights/mnist_cnn.pth")
    print("Model saved as mnist_cnn.pth")


if __name__ == "main":
    main()
