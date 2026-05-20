from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

DEFUNGI_CLASSES = ["H1", "H2", "H3", "H5", "H6"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class DeFungiDataset(Dataset):
    """Custom PyTorch Dataset for the DeFungi image classification dataset.

    See https://archive.ics.uci.edu/dataset/773/defungi

    The dataset is organized in folders by label:

        root_dir/
        ├── H1/
        ├── H2/
        ├── H3/
        ├── H5/
        └── H6/
    """

    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform

        self.class_to_idx = {name: idx for idx, name in enumerate(DEFUNGI_CLASSES)}

        self.samples = []
        for class_name in DEFUNGI_CLASSES:
            class_dir = self.root_dir / class_name
            if not class_dir.is_dir():
                continue
            label = self.class_to_idx[class_name]
            for path in sorted(class_dir.iterdir()):
                if path.suffix.lower() in IMAGE_EXTENSIONS:
                    self.samples.append((path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = torch.tensor(label, dtype=torch.long)
        return image, label
