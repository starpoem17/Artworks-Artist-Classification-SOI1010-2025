from __future__ import annotations

import os
from pathlib import Path

import torch
import wandb
from omegaconf import DictConfig, OmegaConf


def to_container(config: DictConfig) -> dict:
    return OmegaConf.to_container(config, resolve=True)


def device_from_config() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_parent(path: str | Path):
    Path(path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def init_wandb(section: dict, full_config: dict):
    if os.environ.get("WANDB_MODE") != "offline":
        wandb.login()
    return wandb.init(
        project=section["project"],
        entity=section.get("entity"),
        name=section["name"],
        tags=section.get("tags"),
        config=full_config,
    )
