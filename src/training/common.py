from __future__ import annotations

import csv
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.distributions import Beta
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from torchvision.transforms.v2 import CutMix, InterpolationMode
from tqdm import tqdm

from src.data.datasets import ArtworkDataset, ArtworkTestDataset
from src.losses.focal_cosine import FocalCosineLoss
from src.models.convnext_v2 import ConvNeXtBackbone, ConvNeXtForClassification


class CropStackTransform:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, crops):
        return torch.stack([self.transform(crop) for crop in crops])


def _pair(values):
    return tuple(values)


def get_aug_params(profile: str):
    if profile == "weak":
        return {
            "scale": (0.8, 1.0),
            "ratio": (5 / 6, 6 / 5),
            "rotation": 5,
            "brightness": 0.1,
            "contrast": 0.1,
            "saturation": 0.1,
            "hue": 0.01,
            "grayscale_prob": 0.0,
            "cutmix_prob": 0.0,
            "cutmix_alpha": 1.0,
            "random_apply_prob": 0.8,
        }
    if profile == "medium":
        return {
            "scale": (0.6, 1.0),
            "ratio": (4 / 6, 6 / 4),
            "rotation": 10,
            "brightness": 0.2,
            "contrast": 0.2,
            "saturation": 0.2,
            "hue": 0.05,
            "grayscale_prob": 0.1,
            "cutmix_prob": 0.2,
            "cutmix_alpha": 1.0,
            "random_apply_prob": 0.8,
        }
    if profile == "strong":
        return {
            "scale": (0.4, 1.0),
            "ratio": (3 / 6, 6 / 3),
            "rotation": 15,
            "brightness": 0.3,
            "contrast": 0.3,
            "saturation": 0.3,
            "hue": 0.1,
            "grayscale_prob": 0.2,
            "cutmix_prob": 0.5,
            "cutmix_alpha": 1.0,
            "random_apply_prob": 0.8,
        }
    raise ValueError(f"Unknown profile: {profile}")


def get_moco_transform(image_size: int):
    return T.Compose([
        T.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        T.RandomGrayscale(p=0.2),
        T.RandomApply([T.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0))], p=0.5),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def make_transform(train_cfg: dict, multicrop_tta: bool, num_crops: int):
    base_train_tf = T.Compose([
        T.RandomResizedCrop(train_cfg["image_size"], scale=_pair(train_cfg["scale"]), ratio=_pair(train_cfg["ratio"])),
        T.RandomHorizontalFlip(),
        T.RandomRotation(train_cfg["rotation"]),
        T.RandomApply([
            T.ColorJitter(
                brightness=train_cfg["brightness"],
                contrast=train_cfg["contrast"],
                saturation=train_cfg["saturation"],
                hue=train_cfg["hue"],
            )
        ], p=train_cfg["random_apply_prob"]),
        T.RandomGrayscale(p=train_cfg["grayscale_prob"]),
        T.ToTensor(),
    ])

    pretrain_norm = T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    train_tf = T.Compose([base_train_tf, pretrain_norm])

    if multicrop_tta:
        resize = T.Resize(train_cfg["image_size"] + 32, interpolation=InterpolationMode.BILINEAR)
        to_tensor_and_norm = T.Compose([T.ToTensor(), pretrain_norm])
        crop_tf = T.FiveCrop(train_cfg["image_size"]) if num_crops == 5 else T.TenCrop(train_cfg["image_size"])
        val_tf = T.Compose([resize, crop_tf, CropStackTransform(to_tensor_and_norm)])
    else:
        base_val_tf = T.Compose([
            T.Resize(train_cfg["image_size"] + 32, interpolation=InterpolationMode.BILINEAR),
            T.CenterCrop(train_cfg["image_size"]),
            T.ToTensor(),
        ])
        val_tf = T.Compose([base_val_tf, pretrain_norm])
    return train_tf, val_tf


def make_transform_fixres(train_cfg: dict, multicrop_tta: bool, num_crops: int):
    base_train_tf = T.Compose([
        T.RandomResizedCrop(train_cfg["image_size"], scale=_pair(train_cfg["scale"]), ratio=_pair(train_cfg["ratio"])),
        T.RandomHorizontalFlip(),
        T.RandomRotation(train_cfg["rotation"]),
        T.RandomApply([
            T.ColorJitter(
                brightness=train_cfg["brightness"],
                contrast=train_cfg["contrast"],
                saturation=train_cfg["saturation"],
                hue=train_cfg["hue"],
            )
        ], p=train_cfg["random_apply_prob"]),
        T.RandomGrayscale(p=train_cfg["grayscale_prob"]),
        T.ToTensor(),
    ])
    pretrain_norm = T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    train_tf = T.Compose([base_train_tf, pretrain_norm])
    fixres_size = int(train_cfg["image_size"] * 1.15)

    if multicrop_tta:
        resize = T.Resize(fixres_size, interpolation=InterpolationMode.BILINEAR)
        to_tensor_and_norm = T.Compose([T.ToTensor(), pretrain_norm])
        crop_tf = T.FiveCrop(fixres_size) if num_crops == 5 else T.TenCrop(fixres_size)
        val_tf = T.Compose([resize, crop_tf, CropStackTransform(to_tensor_and_norm)])
    else:
        base_val_tf = T.Compose([
            T.Resize(fixres_size, interpolation=InterpolationMode.BILINEAR),
            T.CenterCrop(fixres_size),
            T.ToTensor(),
        ])
        val_tf = T.Compose([base_val_tf, pretrain_norm])
    return train_tf, val_tf


def macro_f1(cm):
    tp = cm.diag()
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    precision = tp / (tp + fp).clamp(min=1)
    recall = tp / (tp + fn).clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
    return f1.mean().item()


def stratified_k_fold(dataset, k: int, shuffle: bool = True, seed: int = 0):
    indices = [[] for _ in range(50)]
    for i, (_, y) in enumerate(dataset.samples):
        indices[y].append(i)

    rng = random.Random(seed)
    fold_indices = [[[], []] for _ in range(k)]
    class_splits = []
    for idxs in indices:
        if shuffle:
            rng.shuffle(idxs)
        class_splits.append([idxs[i::k] for i in range(k)])

    for i in range(k):
        for j in range(50):
            val_part = class_splits[j][i]
            train_part = [idx for chunk in (class_splits[j][:i] + class_splits[j][i + 1:]) for idx in chunk]
            fold_indices[i][0].extend(train_part)
            fold_indices[i][1].extend(val_part)
    return fold_indices


def get_class_count(dataset):
    if isinstance(dataset, Subset):
        samples = [dataset.dataset.samples[i] for i in dataset.indices]
    else:
        samples = dataset.samples
    labels = [0 for _ in range(50)]
    for _, y in samples:
        labels[y] += 1
    return labels


def class_balanced_term(dataset, beta: float):
    label_counts = get_class_count(dataset)
    weights = []
    for label_count in label_counts:
        weight = 0 if label_count == 0 else (1 - beta) / (1 - beta ** label_count)
        weights.append(weight)
    return weights


def build_classifier(model_cfg: dict, encoder_checkpoint: str | None = None):
    backbone = ConvNeXtBackbone(
        drop_path_prob=model_cfg["drop_path_prob"],
        depths=model_cfg["depths"],
        dims=model_cfg["dims"],
    )
    if encoder_checkpoint:
        backbone.load_state_dict(torch.load(encoder_checkpoint, map_location="cpu"))
    return ConvNeXtForClassification(backbone, num_classes=model_cfg["num_classes"])


def build_loss(loss_cfg: dict, loss_weights, device):
    if loss_cfg["name"] == "focal_cosine":
        return FocalCosineLoss(
            weight=torch.tensor(loss_weights, dtype=torch.float, device=device),
            label_smoothing=loss_cfg["label_smoothing"],
            gamma=loss_cfg["gamma"],
        )
    return nn.CrossEntropyLoss(
        weight=torch.tensor(loss_weights, dtype=torch.float, device=device),
        label_smoothing=loss_cfg.get("label_smoothing", 0.0),
    )


def build_optimizer(model, train_cfg: dict, pretrained: bool):
    if pretrained:
        return optim.AdamW([
            {"params": model.encoder.backbone.parameters(), "lr": train_cfg["learning_rate"] * train_cfg["backbone_lr_ratio"]},
            {"params": model.fc.parameters(), "lr": train_cfg["learning_rate"]},
        ], weight_decay=train_cfg["weight_decay"])
    return optim.AdamW(model.parameters(), lr=train_cfg["learning_rate"], weight_decay=train_cfg["weight_decay"])


def build_scheduler(optimizer, train_cfg: dict):
    linear_warmup = LinearLR(
        optimizer,
        start_factor=train_cfg["linear_warmup_start_factor"],
        total_iters=train_cfg["warmup_epochs"],
    )
    cosine_decay = CosineAnnealingLR(
        optimizer,
        T_max=train_cfg["epochs"] - train_cfg["warmup_epochs"],
        eta_min=train_cfg["cosine_min_lr"],
    )
    return SequentialLR(optimizer, schedulers=[linear_warmup, cosine_decay], milestones=[train_cfg["warmup_epochs"]])


def train_epoch(train_cfg: dict, dataloader, model, loss_fn, optimizer, scaler, device):
    model.train()
    cutmix = CutMix(alpha=float(train_cfg["cutmix_alpha"]), num_classes=50)
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    train_acc, train_loss = 0.0, 0.0
    cm = torch.zeros((50, 50), dtype=torch.long)

    for x, y in tqdm(dataloader, desc="Training"):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        y_ori = y
        if random.random() < train_cfg["cutmix_prob"]:
            x, y = cutmix(x, y)

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=torch.cuda.is_available(), device_type="cuda"):
            scores = model(x)
            loss = loss_fn(scores, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            train_loss += loss.item()
            preds = scores.argmax(1)
            train_acc += (preds == y_ori).sum().item()
            for t, p in zip(y_ori.view(-1), preds.view(-1)):
                cm[t.item(), p.item()] += 1

    return train_acc / size, train_loss / num_batches, macro_f1(cm.float())


def validation_epoch(dataloader, model, loss_fn, device):
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    val_acc, val_loss = 0.0, 0.0
    cm = torch.zeros((50, 50), dtype=torch.long)

    with torch.no_grad():
        for x, y in dataloader:
            y = y.to(device)
            if x.dim() == 5:
                batch, ncrop, channels, height, width = x.size()
                x = x.view(-1, channels, height, width).to(device)
                scores = model(x).view(batch, ncrop, -1).mean(1)
            else:
                x = x.to(device)
                scores = model(x)

            val_loss += loss_fn(scores, y).item()
            preds = scores.argmax(1)
            val_acc += (preds == y).sum().item()
            for t, p in zip(y.view(-1), preds.view(-1)):
                cm[t.item(), p.item()] += 1

    return val_acc / size, val_loss / num_batches, macro_f1(cm.float())


def test_loop(dataloader, model, device):
    model.eval()
    results = {}
    with torch.no_grad():
        for x, image_ids in dataloader:
            if x.dim() == 5:
                batch, ncrop, channels, height, width = x.size()
                x = x.view(-1, channels, height, width).to(device)
                scores = model(x).view(batch, ncrop, -1).mean(1)
            else:
                x = x.to(device)
                scores = model(x)
            for image_id, pred in zip(image_ids, scores.argmax(1)):
                results[image_id] = int(pred)
    return results


def test_loop_ensemble(dataloader1, dataloader2, model1, model2, device):
    model1.eval()
    model2.eval()
    results = {}

    with torch.no_grad():
        for (x1, ids1), (x2, ids2) in zip(dataloader1, dataloader2):
            if x1.dim() == 5:
                batch, ncrop, channels, height, width = x1.size()
                x1 = x1.view(-1, channels, height, width).to(device)
                scores1 = model1(x1).view(batch, ncrop, -1).mean(1)
            else:
                scores1 = model1(x1.to(device))

            if x2.dim() == 5:
                batch, ncrop, channels, height, width = x2.size()
                x2 = x2.view(-1, channels, height, width).to(device)
                scores2 = model2(x2).view(batch, ncrop, -1).mean(1)
            else:
                scores2 = model2(x2.to(device))

            scores = scores1 + scores2
            for image_id, pred in zip(ids1, scores.argmax(1)):
                results[image_id] = int(pred)
    return results


def save_submission(id_pred_dict: dict, idx_to_artist: dict, test_csv: Path, out_csv: Path):
    with open(test_csv, newline="", encoding="utf-8") as fin, open(out_csv, "w", newline="", encoding="utf-8") as fout:
        reader = csv.DictReader(fin)
        writer = csv.writer(fout)
        writer.writerow(["id", "artist"])
        for row in reader:
            image_id = row["id"]
            writer.writerow([image_id, idx_to_artist[id_pred_dict[image_id]]])


def build_test_loader(test_dir: Path, transform, batch_size: int, num_workers: int):
    dataset = ArtworkTestDataset(test_dir, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)


def get_single_infer_transform(image_size: int, multicrop_tta: bool, num_crops: int):
    pretrain_norm = T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    fixres_size = int(image_size * 1.15)
    if multicrop_tta:
        resize = T.Resize(fixres_size + 32, interpolation=InterpolationMode.BILINEAR)
        to_tensor_and_norm = T.Compose([T.ToTensor(), pretrain_norm])
        crop_tf = T.FiveCrop(fixres_size) if num_crops == 5 else T.TenCrop(fixres_size)
        return T.Compose([resize, crop_tf, CropStackTransform(to_tensor_and_norm)])
    base_val_tf = T.Compose([
        T.Resize(fixres_size + 32, interpolation=InterpolationMode.BILINEAR),
        T.CenterCrop(fixres_size),
        T.ToTensor(),
    ])
    return T.Compose([base_val_tf, pretrain_norm])


def mixup_cutmix_labels(alpha: float, y: torch.Tensor, num_classes: int = 50):
    beta = Beta(alpha, alpha)
    lam = beta.sample().item()
    indices = torch.randperm(y.size(0), device=y.device)
    y_a = torch.nn.functional.one_hot(y, num_classes=num_classes).float()
    y_b = torch.nn.functional.one_hot(y[indices], num_classes=num_classes).float()
    return lam * y_a + (1 - lam) * y_b, indices

