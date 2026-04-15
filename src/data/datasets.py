from __future__ import annotations

import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T


class ArtworkDataset(Dataset):
    def __init__(self, data_dir: Path, csv_path: Path, transform=None):
        self.data_dir = Path(data_dir)
        self.csv_path = Path(csv_path)
        self.transform = transform or T.ToTensor()
        self.samples: list[tuple[Path, int]] = []
        self.artist_to_idx: dict[str, int] = {}
        self.idx_to_artist: dict[int, str] = {}

        with self.csv_path.open(newline="", encoding="utf-8") as csvfile:
            for row in csv.DictReader(csvfile):
                image_id = row["id"]
                artist = row["artist"]
                if artist not in self.artist_to_idx:
                    idx = len(self.artist_to_idx)
                    self.artist_to_idx[artist] = idx
                    self.idx_to_artist[idx] = artist
                y = self.artist_to_idx[artist]
                path = self.data_dir / image_id
                if not path.suffix:
                    path = path.with_suffix(".jpg")
                if not path.exists():
                    continue
                self.samples.append((path, y))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, y = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(y, dtype=torch.long)


class ArtworkTestDataset(Dataset):
    def __init__(self, data_dir: Path, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform or T.ToTensor()
        self.samples: list[tuple[Path, str]] = []

        for path in sorted(self.data_dir.iterdir()):
            if not path.exists() or not path.is_file():
                continue
            self.samples.append((path, path.stem))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, image_id = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, image_id


class ContrastivePairDataset(Dataset):
    def __init__(self, base_dataset: ArtworkDataset, transform):
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.base_dataset.samples)

    def __getitem__(self, idx: int):
        image_path, _ = self.base_dataset.samples[idx]
        image = Image.open(image_path).convert("RGB")
        q = self.transform(image)
        k = self.transform(image)
        return q, k

