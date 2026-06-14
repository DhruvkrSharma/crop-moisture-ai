"""
Dataset classes and data loading utilities for satellite imagery.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image
import json
import random
from src.utils import normalize_bands, compute_ndvi, resize_image, load_config


class SentinelDataset(Dataset):
    """PyTorch Dataset for Sentinel-2 satellite imagery."""

    def __init__(self, image_paths, labels, transform=None,
                 image_size=224, num_bands=4, compute_indices=True):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.image_size = image_size
        self.num_bands = num_bands
        self.compute_indices = compute_indices

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        if isinstance(img_path, np.ndarray):
            image = img_path.copy()
        elif str(img_path).endswith(('.tif', '.tiff')):
            image = self._load_geotiff(img_path)
        elif str(img_path).endswith('.npy'):
            image = np.load(img_path)
        else:
            image = self._load_rgb_image(img_path)

        if image.ndim == 2:
            image = image[np.newaxis, ...]
        elif image.ndim == 3 and image.shape[2] in [3, 4]:
            image = image.transpose(2, 0, 1)

        if image.shape[1] != self.image_size or image.shape[2] != self.image_size:
            image = resize_image(image, self.image_size)

        image = normalize_bands(image, method="minmax")

        if self.compute_indices and image.shape[0] >= 4:
            ndvi = compute_ndvi(image[3], image[0])
            image = np.concatenate([image, ndvi[np.newaxis, ...]], axis=0)

        image_tensor = torch.from_numpy(image).float()
        if self.transform:
            image_tensor = self.transform(image_tensor)

        crop_class = torch.tensor(label["crop_class"], dtype=torch.long)
        moisture = torch.tensor(label["moisture"], dtype=torch.float32)
        return image_tensor, crop_class, moisture

    def _load_geotiff(self, path):
        try:
            import rasterio
            with rasterio.open(path) as src:
                return src.read().astype(np.float32)
        except ImportError:
            return self._load_rgb_image(path)

    def _load_rgb_image(self, path):
        img = Image.open(path).convert("RGB")
        img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        return np.array(img, dtype=np.float32).transpose(2, 0, 1)


class SyntheticSatelliteDataset(Dataset):
    """Generate synthetic satellite-like data for development and testing."""

    CROP_SPECTRAL_PROFILES = {
        0: {"r": 0.3, "g": 0.5, "b": 0.2, "nir": 0.8},
        1: {"r": 0.2, "g": 0.6, "b": 0.15, "nir": 0.85},
        2: {"r": 0.35, "g": 0.55, "b": 0.25, "nir": 0.75},
        3: {"r": 0.25, "g": 0.7, "b": 0.2, "nir": 0.9},
        4: {"r": 0.4, "g": 0.4, "b": 0.35, "nir": 0.6},
        5: {"r": 0.28, "g": 0.58, "b": 0.22, "nir": 0.82},
        6: {"r": 0.5, "g": 0.6, "b": 0.1, "nir": 0.7},
        7: {"r": 0.35, "g": 0.4, "b": 0.3, "nir": 0.55},
        8: {"r": 0.4, "g": 0.45, "b": 0.3, "nir": 0.65},
        9: {"r": 0.32, "g": 0.48, "b": 0.22, "nir": 0.78},
        10: {"r": 0.38, "g": 0.5, "b": 0.28, "nir": 0.72},
        11: {"r": 0.3, "g": 0.52, "b": 0.2, "nir": 0.76},
        12: {"r": 0.45, "g": 0.35, "b": 0.35, "nir": 0.5},
    }

    def __init__(self, num_samples=1000, image_size=224,
                 num_classes=13, num_bands=4, seed=42):
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_classes = num_classes
        self.num_bands = num_bands
        np.random.seed(seed)
        self.data = self._generate_data()

    def _generate_data(self):
        data = []
        for i in range(self.num_samples):
            crop_class = np.random.randint(0, self.num_classes)
            profile = self.CROP_SPECTRAL_PROFILES[crop_class]
            image = np.zeros((self.num_bands, self.image_size, self.image_size),
                             dtype=np.float32)
            base_texture = self._generate_field_texture(self.image_size)
            bands = ["r", "g", "b", "nir"][:self.num_bands]
            for b, band_name in enumerate(bands):
                base_val = profile[band_name]
                noise = np.random.normal(0, 0.05,
                                         (self.image_size, self.image_size))
                image[b] = np.clip(base_val * base_texture + noise, 0, 1).astype(np.float32)

            if self.num_bands >= 4:
                moisture = np.clip(0.3 + 0.5 * image[3].mean() + np.random.normal(0, 0.1), 0, 1)
            else:
                moisture = np.clip(0.3 + 0.4 * image[1].mean() + np.random.normal(0, 0.1), 0, 1)

            data.append({"image": image, "crop_class": crop_class, "moisture": float(moisture)})
        return data

    def _generate_field_texture(self, size):
        x = np.linspace(0, 4 * np.pi, size)
        y = np.linspace(0, 4 * np.pi, size)
        xx, yy = np.meshgrid(x, y)
        texture = (0.5 + 0.2 * np.sin(xx * np.random.uniform(0.5, 2))
                   + 0.15 * np.cos(yy * np.random.uniform(0.5, 2))
                   + 0.1 * np.sin((xx + yy) * np.random.uniform(0.3, 1.5))
                   + np.random.normal(0, 0.05, (size, size)))
        return np.clip(texture, 0.2, 1.0).astype(np.float32)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        sample = self.data[idx]
        image = torch.from_numpy(sample["image"]).float()
        crop_class = torch.tensor(sample["crop_class"], dtype=torch.long)
        moisture = torch.tensor(sample["moisture"], dtype=torch.float32)
        return image, crop_class, moisture


def create_data_loaders(config=None, dataset_type="synthetic"):
    """Create train and validation data loaders."""
    if config is None:
        config = load_config()

    image_size = config["data"]["image_size"]
    batch_size = config["training"]["batch_size"]
    num_workers = config["data"].get("num_workers", 4)
    num_classes = config["model"]["num_classes"]
    num_bands = config["data"]["num_bands"]

    if dataset_type == "synthetic":
        full_dataset = SyntheticSatelliteDataset(
            num_samples=2000, image_size=image_size,
            num_classes=num_classes, num_bands=num_bands,
        )
        train_size = int(config["data"]["train_split"] * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(42)
        )
        in_channels = num_bands
    else:
        raise ValueError(f"Unsupported dataset type: {dataset_type}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers,
                              pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=num_workers,
                            pin_memory=True)
    return train_loader, val_loader, num_classes, in_channels


def save_sample_data(output_dir, num_samples=100):
    """Save synthetic sample data to disk."""
    os.makedirs(output_dir, exist_ok=True)
    dataset = SyntheticSatelliteDataset(num_samples=num_samples)
    labels = []
    for i, sample in enumerate(dataset.data):
        img_path = os.path.join(output_dir, f"sample_{i:04d}.npy")
        np.save(img_path, sample["image"])
        labels.append({"image_path": f"sample_{i:04d}.npy",
                        "crop_class": sample["crop_class"],
                        "moisture": sample["moisture"]})
    with open(os.path.join(output_dir, "labels.json"), "w") as f:
        json.dump(labels, f, indent=2)
    print(f"Saved {num_samples} samples to {output_dir}")
