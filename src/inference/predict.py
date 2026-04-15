from __future__ import annotations

from pathlib import Path

import hydra
import torch
import wandb
from omegaconf import DictConfig

from src.data.datasets import ArtworkDataset
from src.training.common import (
    build_classifier,
    build_test_loader,
    get_single_infer_transform,
    save_submission,
    test_loop,
    test_loop_ensemble,
)
from src.utils.config import device_from_config, ensure_parent, init_wandb, to_container


def run_single(cfg: dict, device: torch.device):
    model = build_classifier(cfg["model"], encoder_checkpoint=None)
    model.load_state_dict(torch.load(cfg["paths"]["model_checkpoint"], map_location="cpu"))
    model.to(device)
    model.eval()

    transform = get_single_infer_transform(
        image_size=cfg["infer"]["image_size"],
        multicrop_tta=cfg["infer"]["multicrop_tta"],
        num_crops=cfg["infer"]["num_crops"],
    )
    loader = build_test_loader(Path(cfg["data"]["test_dir"]), transform, cfg["infer"]["batch_size"], cfg["infer"]["num_workers"])
    full_train_dataset = ArtworkDataset(Path(cfg["data"]["train_dir"]), Path(cfg["data"]["train_csv"]))
    id_pred_dict = test_loop(loader, model, device)
    ensure_parent(cfg["paths"]["submission_path"])
    save_submission(id_pred_dict, full_train_dataset.idx_to_artist, Path(cfg["data"]["test_csv"]), Path(cfg["paths"]["submission_path"]))


def run_ensemble(cfg: dict, device: torch.device):
    model1 = build_classifier(cfg["model"], encoder_checkpoint=None)
    model1.load_state_dict(torch.load(cfg["paths"]["model_checkpoint"], map_location="cpu"))
    model1.to(device).eval()

    secondary_model_cfg = cfg["ensemble"]["secondary_model"]
    model2 = build_classifier(secondary_model_cfg, encoder_checkpoint=None)
    model2.load_state_dict(torch.load(cfg["ensemble"]["model_checkpoint"], map_location="cpu"))
    model2.to(device).eval()

    transform1 = get_single_infer_transform(cfg["infer"]["image_size"], cfg["infer"]["multicrop_tta"], cfg["infer"]["num_crops"])
    transform2 = get_single_infer_transform(cfg["ensemble"]["image_size"], cfg["ensemble"]["multicrop_tta"], cfg["ensemble"]["num_crops"])
    loader1 = build_test_loader(Path(cfg["data"]["test_dir"]), transform1, cfg["infer"]["batch_size"], cfg["infer"]["num_workers"])
    loader2 = build_test_loader(Path(cfg["data"]["test_dir"]), transform2, cfg["ensemble"]["batch_size"], cfg["ensemble"]["num_workers"])

    full_train_dataset = ArtworkDataset(Path(cfg["data"]["train_dir"]), Path(cfg["data"]["train_csv"]))
    id_pred_dict = test_loop_ensemble(loader1, loader2, model1, model2, device)
    ensure_parent(cfg["paths"]["submission_path"])
    save_submission(id_pred_dict, full_train_dataset.idx_to_artist, Path(cfg["data"]["test_csv"]), Path(cfg["paths"]["submission_path"]))


@hydra.main(version_base=None, config_path="../../config", config_name="predict")
def main(config: DictConfig):
    cfg = to_container(config)
    device = device_from_config()
    init_wandb(cfg["wandb"], cfg)

    if cfg["experiment"]["operation"] == "single":
        run_single(cfg, device)
    elif cfg["experiment"]["operation"] == "ensemble":
        run_ensemble(cfg, device)
    else:
        raise ValueError(f"Unsupported predict operation: {cfg['experiment']['operation']}")

    wandb.finish()


if __name__ == "__main__":
    main()

