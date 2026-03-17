import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import os
import numpy as np
from sklearn.model_selection import train_test_split

# 1. Fly-LeNet (LeNet-5 for Braille)


class FlyLeNet(nn.Module):
    def __init__(self, num_classes=26):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5, padding=2)   # 32x32 -> 32x32
        self.pool = nn.MaxPool2d(2, 2)               # 32x32 -> 16x16
        self.conv2 = nn.Conv2d(6, 16, 5)             # 16x16 -> 12x12
        self.fc1 = nn.Linear(16 * 6 * 6, 120)        # 12x12 -> pool -> 6x6
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))     # -> 16x16
        x = self.pool(torch.relu(self.conv2(x)))     # -> 6x6
        x = x.view(x.size(0), -1)                    # flatten (batch, 16*6*6)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

# 2. Dataset class


class BrailleDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('L')  # grayscale
        label = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, label

# 3. Main training


def main():
    # Paths (update after downloading Kaggle dataset)
    dataset_path = r"Braille Dataset\Braille Dataset"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load data from flat folder (all images in one directory)
    image_paths, labels = [], []
    class_to_idx = {}
    idx_to_class = {}

    print("Using dataset path:", dataset_path)
    all_files = [f for f in os.listdir(
        dataset_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    print("Total image files found:", len(all_files))

    for file_name in sorted(all_files):
        # Example filename: a1.JPG10dim.jpg -> first letter is the class
        class_letter = file_name[0].lower()
        if not ('a' <= class_letter <= 'z'):
            continue  # skip anything weird

        if class_letter not in class_to_idx:
            class_idx = len(class_to_idx)
            class_to_idx[class_letter] = class_idx
            idx_to_class[class_idx] = class_letter
        else:
            class_idx = class_to_idx[class_letter]

        image_paths.append(os.path.join(dataset_path, file_name))
        labels.append(class_idx)

    print("Classes found:", class_to_idx)
    print("Total samples:", len(image_paths))

    # Split
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels, test_size=0.2, stratify=labels
    )

    # Transforms
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_ds = BrailleDataset(train_paths, train_labels, transform)
    val_ds = BrailleDataset(val_paths, val_labels, transform)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    # Model + training
    model = FlyLeNet(num_classes=len(class_to_idx)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(100):  # Fly-LeNet used similar epochs
        # Train
        model.train()
        train_loss = 0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, lbls)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Validate
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                outputs = model(imgs)
                _, predicted = torch.max(outputs, 1)
                total += lbls.size(0)
                correct += (predicted == lbls).sum().item()

        print(f"Epoch {epoch+1}: Loss={train_loss/len(train_loader):.4f}, "
              f"Acc={100.*correct/total:.2f}%")

    # Save model
    torch.save(model.state_dict(), "fly_lenet_braille.pth")
    print("Saved fly_lenet_braille.pth")
    print("Class mapping:", idx_to_class)


if __name__ == "__main__":
    main()
dataset_path = r"Braille Dataset\Braille Dataset"
