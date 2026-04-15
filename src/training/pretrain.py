from __future__ import annotations

from pathlib import Path

import hydra
import torch
import wandb
from omegaconf import DictConfig
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.datasets import ArtworkDataset, ContrastivePairDataset
from src.models.ssl.byol import BYOLModel, byol_loss
from src.models.ssl.moco import MoCoModel
from src.models.ssl.simclr import SimCLRModel, nt_xent_loss
from src.training.common import get_moco_transform
from src.utils.config import device_from_config, init_wandb, to_container


def _build_loader(data_cfg: dict, train_cfg: dict):
    base_dataset = ArtworkDataset(Path(data_cfg["pretrain_dir"]), Path(data_cfg["train_csv"]), transform=None)
    transform = get_moco_transform(train_cfg["image_size"])
    dataset = ContrastivePairDataset(base_dataset=base_dataset, transform=transform)
    return DataLoader(
        dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg["num_workers"],
        pin_memory=True,
        persistent_workers=train_cfg["num_workers"] > 0,
        drop_last=True,
    )


def _save_checkpoint(model, ssl_name: str, checkpoint_dir: Path, epoch: int):
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if ssl_name == "moco_v2":
        torch.save(model.encoder_q.state_dict(), checkpoint_dir / f"encoder_{epoch}e.pth")
    else:
        encoder = model.encoder if hasattr(model, "encoder") else model.online_encoder
        torch.save(encoder.state_dict(), checkpoint_dir / f"encoder_{epoch}e.pth")


def train_moco(cfg: dict, device: torch.device):
    loader = _build_loader(cfg["data"], cfg["train"])
    model = MoCoModel(
        drop_path_prob=cfg["model"]["drop_path_prob"],
        dim=cfg["ssl"]["projection_dim"],
        queue_size=cfg["ssl"]["queue_size"],
        momentum=cfg["ssl"]["moco_m"],
        temperature=cfg["ssl"]["temperature"],
        depths=cfg["model"]["depths"],
        dims=cfg["model"]["dims"],
    ).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["learning_rate"], weight_decay=cfg["train"]["weight_decay"])
    scheduler = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=1e-3, total_iters=cfg["train"]["warmup_epochs"]),
            CosineAnnealingLR(optimizer, T_max=cfg["train"]["epochs"] - cfg["train"]["warmup_epochs"], eta_min=1e-6),
        ],
        milestones=[cfg["train"]["warmup_epochs"]],
    )
    scaler = GradScaler(enabled=torch.cuda.is_available())

    checkpoint_dir = Path(cfg["paths"]["checkpoint_dir"])
    for epoch in range(1, cfg["train"]["epochs"] + 1):
        total_loss = 0.0
        total_acc = 0.0
        num_batches = 0
        model.train()

        for step, (img_q, img_k) in enumerate(tqdm(loader, desc="MoCo pretrain")):
            img_q = img_q.to(device, non_blocking=True)
            img_k = img_k.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=torch.cuda.is_available(), device_type="cuda"):
                logits, labels = model(img_q, img_k)
                loss = criterion(logits, labels)

            total_loss += loss.item()
            total_acc += (logits.argmax(dim=1) == labels).float().mean().item()
            num_batches += 1

            loss = loss / cfg["train"]["grad_accum_steps"]
            scaler.scale(loss).backward()
            if (step + 1) % cfg["train"]["grad_accum_steps"] == 0 or (step + 1) == len(loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        wandb.log({"train_loss": total_loss / max(1, num_batches), "train_acc1": total_acc / max(1, num_batches), "epoch": epoch})
        if epoch in cfg["train"]["checkpoints"]:
            _save_checkpoint(model, cfg["ssl"]["name"], checkpoint_dir, epoch)
        scheduler.step()


def train_simclr(cfg: dict, device: torch.device):
    loader = _build_loader(cfg["data"], cfg["train"])
    model = SimCLRModel(
        drop_path_prob=cfg["model"]["drop_path_prob"],
        projection_dim=cfg["ssl"]["projection_dim"],
        depths=cfg["model"]["depths"],
        dims=cfg["model"]["dims"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["learning_rate"], weight_decay=cfg["train"]["weight_decay"])
    scheduler = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=1e-3, total_iters=cfg["train"]["warmup_epochs"]),
            CosineAnnealingLR(optimizer, T_max=cfg["train"]["epochs"] - cfg["train"]["warmup_epochs"], eta_min=1e-6),
        ],
        milestones=[cfg["train"]["warmup_epochs"]],
    )
    scaler = GradScaler(enabled=torch.cuda.is_available())
    checkpoint_dir = Path(cfg["paths"]["checkpoint_dir"])

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        total_loss = 0.0
        model.train()
        for view1, view2 in tqdm(loader, desc="SimCLR pretrain"):
            view1 = view1.to(device, non_blocking=True)
            view2 = view2.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=torch.cuda.is_available(), device_type="cuda"):
                z1 = model(view1)
                z2 = model(view2)
                loss = nt_xent_loss(z1, z2, cfg["ssl"]["temperature"])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
        wandb.log({"train_loss": total_loss / max(1, len(loader)), "epoch": epoch})
        if epoch in cfg["train"]["checkpoints"]:
            _save_checkpoint(model, cfg["ssl"]["name"], checkpoint_dir, epoch)
        scheduler.step()


def train_byol(cfg: dict, device: torch.device):
    loader = _build_loader(cfg["data"], cfg["train"])
    model = BYOLModel(
        drop_path_prob=cfg["model"]["drop_path_prob"],
        projection_dim=cfg["ssl"]["projection_dim"],
        ema_momentum=cfg["ssl"]["ema_momentum"],
        depths=cfg["model"]["depths"],
        dims=cfg["model"]["dims"],
    ).to(device)
    optimizer = torch.optim.AdamW(
        list(model.online_encoder.parameters()) + list(model.online_projector.parameters()) + list(model.online_predictor.parameters()),
        lr=cfg["train"]["learning_rate"],
        weight_decay=cfg["train"]["weight_decay"],
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=1e-3, total_iters=cfg["train"]["warmup_epochs"]),
            CosineAnnealingLR(optimizer, T_max=cfg["train"]["epochs"] - cfg["train"]["warmup_epochs"], eta_min=1e-6),
        ],
        milestones=[cfg["train"]["warmup_epochs"]],
    )
    scaler = GradScaler(enabled=torch.cuda.is_available())
    checkpoint_dir = Path(cfg["paths"]["checkpoint_dir"])

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        total_loss = 0.0
        model.train()
        for view1, view2 in tqdm(loader, desc="BYOL pretrain"):
            view1 = view1.to(device, non_blocking=True)
            view2 = view2.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=torch.cuda.is_available(), device_type="cuda"):
                pred1, pred2, target1, target2 = model(view1, view2)
                loss = byol_loss(pred1, pred2, target1, target2)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            model.update_target()
            total_loss += loss.item()
        wandb.log({"train_loss": total_loss / max(1, len(loader)), "epoch": epoch})
        if epoch in cfg["train"]["checkpoints"]:
            _save_checkpoint(model, cfg["ssl"]["name"], checkpoint_dir, epoch)
        scheduler.step()


@hydra.main(version_base=None, config_path="../../config", config_name="pretrain")
def main(config: DictConfig):
    cfg = to_container(config)
    device = device_from_config()
    init_wandb(cfg["wandb"], cfg)

    if cfg["ssl"]["name"] == "moco_v2":
        train_moco(cfg, device)
    elif cfg["ssl"]["name"] == "simclr":
        train_simclr(cfg, device)
    elif cfg["ssl"]["name"] == "byol":
        train_byol(cfg, device)
    else:
        raise ValueError(f"Unsupported ssl name: {cfg['ssl']['name']}")

    wandb.finish()


if __name__ == "__main__":
    main()

