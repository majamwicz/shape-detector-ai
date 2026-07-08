import torch
import pandas as pd
import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class ShapeDataset(Dataset):
    """Dataset for shape counting with 6 shape types: squares, circles, up, right, down, left."""

    def __init__(self, csv_file, img_dir, transform=None):
        self.annotations = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        img_id = self.annotations.iloc[index, 0]
        img_path = os.path.join(self.img_dir, img_id)
        image = Image.open(img_path).convert("L")

        labels = self.annotations.iloc[index, 1:].values.astype('float32')
        labels_tensor = torch.tensor(labels)

        if self.transform:
            image = self.transform(image)

        return image, labels_tensor


def get_data(csv_path, img_dir, batch_size=32):
    """Create training and validation dataloaders with 80/20 split."""

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    dataset = ShapeDataset(csv_file=csv_path, img_dir=img_dir,
                           transform=transform)

    train_set, val_set = torch.utils.data.random_split(dataset, [8000, 2000])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


if __name__ == "__main__":
    try:
        tl, vl = get_data(
            "/Users/Pycharm/proj/shape-detector-ai/data/labels.csv", "./data")
        img, lbl = next(iter(tl))
        print(f"✅ Success! Image shape: {img.shape}, Labels: {lbl[0]}")
    except Exception as e:
        print(f"❌ Error: {e}")
