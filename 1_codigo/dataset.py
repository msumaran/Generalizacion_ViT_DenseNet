import os
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedKFold
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms


def get_transforms(image_size: int, train: bool = True) -> transforms.Compose:
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    if train:
        return transforms.Compose([
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2,
                                   saturation=0.2, hue=0.1),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


class FishDataset(Dataset):
    """
    Expects root_dir with one sub-folder per class:
        root_dir/
          fresh/       *.jpg
          mid_fresh/   *.jpg
          not_fresh/   *.jpg
    """
    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}

    def __init__(self, root_dir: str, transform=None,
                 class_names: Optional[List[str]] = None):
        self.root_dir  = root_dir
        self.transform = transform
        self.classes   = (class_names if class_names
                          else sorted(d for d in os.listdir(root_dir)
                                      if os.path.isdir(os.path.join(root_dir, d))))
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples, self.labels = self._load_samples()

    def _load_samples(self) -> Tuple[List[str], List[int]]:
        samples, labels = [], []
        for cls in self.classes:
            cls_dir = os.path.join(self.root_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            idx = self.class_to_idx[cls]
            for fname in sorted(os.listdir(cls_dir)):
                if os.path.splitext(fname)[1].lower() in self.EXTENSIONS:
                    samples.append(os.path.join(cls_dir, fname))
                    labels.append(idx)
        return samples, labels

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        img = Image.open(self.samples[index]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[index]


class _SubsetWithTransform(Dataset):
    """Wraps Subset and applies its own transform (avoids shared-state bug)."""
    def __init__(self, parent: FishDataset, indices: np.ndarray, transform):
        self._parent    = parent
        self._indices   = indices
        self._transform = transform

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, i: int):
        real_idx = self._indices[i]
        img = Image.open(self._parent.samples[real_idx]).convert("RGB")
        if self._transform:
            img = self._transform(img)
        return img, self._parent.labels[real_idx]


def get_cv_loaders(root_dir: str, n_folds: int, batch_size: int,
                   num_workers: int, image_size: int,
                   class_names: Optional[List[str]] = None,
                   seed: int = 42):
    """
    Yields (fold_idx, train_loader, val_loader) for each fold.
    Stratified K-Fold — preserves class distribution.
    """
    base = FishDataset(root_dir, transform=None, class_names=class_names)
    labels = np.array(base.labels)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    train_tf = get_transforms(image_size, train=True)
    val_tf   = get_transforms(image_size, train=False)

    folds = []
    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        tr_ds = _SubsetWithTransform(base, tr_idx, train_tf)
        va_ds = _SubsetWithTransform(base, va_idx, val_tf)
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=True)
        va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False,
                               num_workers=num_workers, pin_memory=True)
        folds.append((fold_idx, tr_loader, va_loader))

    return folds


def get_full_loader(root_dir: str, batch_size: int, num_workers: int,
                    image_size: int, train: bool = False,
                    class_names: Optional[List[str]] = None) -> DataLoader:
    tf = get_transforms(image_size, train=train)
    ds = FishDataset(root_dir, transform=tf, class_names=class_names)
    return DataLoader(ds, batch_size=batch_size, shuffle=train,
                      num_workers=num_workers, pin_memory=True)
