from __future__ import annotations

from pathlib import Path

import hydra
import torch
import wandb
from omegaconf import DictConfig
from torch.amp import GradScaler
from torch.utils.data import DataLoader, Subset

from src.data.datasets import ArtworkDataset
from src.training.common import (
    build_classifier,
    build_loss,
    build_optimizer,
    build_scheduler,
    class_balanced_term,
    get_aug_params,
    make_transform,
    make_transform_fixres,
    stratified_k_fold,
    train_epoch,
    validation_epoch,
)
from src.utils.config import device_from_config, init_wandb, to_container


def _dataset_pair(data_cfg: dict):
    return ArtworkDataset(Path(data_cfg["train_dir"]), Path(data_cfg["train_csv"])), ArtworkDataset(Path(data_cfg["train_dir"]), Path(data_cfg["train_csv"]))


def run_train_loss_check(cfg: dict, device: torch.device):
    train_dataset = ArtworkDataset(Path(cfg["data"]["train_dir"]), Path(cfg["data"]["train_csv"]))
    train_transform, _ = make_transform(cfg["train"], multicrop_tta=False, num_crops=5)
    train_dataset.transform = train_transform

    trainloader = DataLoader(
        train_dataset,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=True,
        persistent_workers=cfg["train"]["num_workers"] > 0,
    )
    loss_weights = class_balanced_term(train_dataset, cfg["loss"]["beta"])
    encoder_checkpoint = cfg["paths"].get("encoder_checkpoint") if cfg["model"]["pretrained"] else None
    model = build_classifier(cfg["model"], encoder_checkpoint=encoder_checkpoint).to(device)
    loss_fn = build_loss(cfg["loss"], loss_weights, device)
    optimizer = build_optimizer(model, cfg["train"], pretrained=cfg["model"]["pretrained"])
    scaler = GradScaler(enabled=torch.cuda.is_available())

    for epoch in range(cfg["train"]["epochs"]):
        train_acc, train_loss, train_f1 = train_epoch(cfg["train"], trainloader, model, loss_fn, optimizer, scaler, device)
        wandb.log({"train_acc": train_acc, "train_loss": train_loss, "train_f1": train_f1, "epoch": epoch + 1})


def run_cv(cfg: dict, device: torch.device):
    aug_params = get_aug_params(cfg["train"]["aug_profile"])
    cfg["train"].update(aug_params)
    ori_train_dataset, ori_val_dataset = _dataset_pair(cfg["data"])
    fold_indices = stratified_k_fold(ori_train_dataset, k=cfg["train"]["k"], shuffle=True, seed=cfg["train"]["seed"])
    train_transform, val_transform = make_transform(cfg["train"], cfg["infer"]["multicrop_tta"], cfg["infer"]["num_crops"])

    avg_train_acc = avg_train_f1 = avg_val_acc = avg_val_f1 = 0.0
    for fold in range(cfg["train"]["k"]):
        train_dataset = Subset(ori_train_dataset, fold_indices[fold][0])
        val_dataset = Subset(ori_val_dataset, fold_indices[fold][1])
        train_dataset.dataset.transform = train_transform
        val_dataset.dataset.transform = val_transform

        trainloader = DataLoader(train_dataset, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=cfg["train"]["num_workers"], pin_memory=True, persistent_workers=cfg["train"]["num_workers"] > 0)
        valloader = DataLoader(val_dataset, batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

        loss_weights = class_balanced_term(train_dataset.dataset, cfg["loss"]["beta"])
        encoder_checkpoint = cfg["paths"].get("encoder_checkpoint") if cfg["model"]["pretrained"] else None
        model = build_classifier(cfg["model"], encoder_checkpoint=encoder_checkpoint).to(device)
        train_loss_fn = build_loss(cfg["loss"], loss_weights, device)
        val_loss_fn = build_loss({**cfg["loss"], "label_smoothing": 0.0}, loss_weights, device)
        optimizer = build_optimizer(model, cfg["train"], pretrained=cfg["model"]["pretrained"])
        scheduler = build_scheduler(optimizer, cfg["train"])
        scaler = GradScaler(enabled=torch.cuda.is_available())

        best_train_acc = best_train_f1 = best_val_f1 = 0.0
        best_val_acc = -1.0
        best_epoch = 0
        for epoch in range(1, cfg["train"]["epochs"] + 1):
            train_acc, train_loss, train_f1 = train_epoch(cfg["train"], trainloader, model, train_loss_fn, optimizer, scaler, device)
            val_acc, val_loss, val_f1 = validation_epoch(valloader, model, val_loss_fn, device)
            scheduler.step()
            wandb.log({
                f"fold {fold + 1}/train_acc": train_acc,
                f"fold {fold + 1}/train_loss": train_loss,
                f"fold {fold + 1}/train_f1": train_f1,
                f"fold {fold + 1}/val_acc": val_acc,
                f"fold {fold + 1}/val_loss": val_loss,
                f"fold {fold + 1}/val_f1": val_f1,
                "epoch": epoch,
            })
            if val_acc > best_val_acc:
                best_train_acc, best_train_f1 = train_acc, train_f1
                best_val_acc, best_val_f1 = val_acc, val_f1
                best_epoch = epoch

        wandb.log({
            "best/best_train_acc": best_train_acc,
            "best/best_train_f1": best_train_f1,
            "best/best_val_acc": best_val_acc,
            "best/best_val_f1": best_val_f1,
            "best/best_epoch": best_epoch,
        })
        avg_train_acc += best_train_acc / cfg["train"]["k"]
        avg_train_f1 += best_train_f1 / cfg["train"]["k"]
        avg_val_acc += best_val_acc / cfg["train"]["k"]
        avg_val_f1 += best_val_f1 / cfg["train"]["k"]

    wandb.log({
        "avg/avg_train_acc": avg_train_acc,
        "avg/avg_train_f1": avg_train_f1,
        "avg/avg_val_acc": avg_val_acc,
        "avg/avg_val_f1": avg_val_f1,
    })


def run_cv_early_stopping(cfg: dict, device: torch.device):
    ori_train_dataset, ori_val_dataset = _dataset_pair(cfg["data"])
    fold_indices = stratified_k_fold(ori_train_dataset, k=cfg["train"]["k"], shuffle=True, seed=cfg["train"]["seed"])
    train_transform, val_transform = make_transform_fixres(cfg["train"], cfg["infer"]["multicrop_tta"], cfg["infer"]["num_crops"])

    for fold in range(cfg["train"]["k"]):
        train_dataset = Subset(ori_train_dataset, fold_indices[fold][0])
        val_dataset = Subset(ori_val_dataset, fold_indices[fold][1])
        train_dataset.dataset.transform = train_transform
        val_dataset.dataset.transform = val_transform

        trainloader = DataLoader(train_dataset, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=cfg["train"]["num_workers"], pin_memory=True, persistent_workers=cfg["train"]["num_workers"] > 0)
        valloader = DataLoader(val_dataset, batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

        loss_weights = class_balanced_term(train_dataset, cfg["loss"]["beta"])
        encoder_checkpoint = cfg["paths"].get("encoder_checkpoint") if cfg["model"]["pretrained"] else None
        model = build_classifier(cfg["model"], encoder_checkpoint=encoder_checkpoint).to(device)
        train_loss_fn = build_loss(cfg["loss"], loss_weights, device)
        val_loss_fn = build_loss({**cfg["loss"], "label_smoothing": 0.0}, loss_weights, device)
        optimizer = build_optimizer(model, cfg["train"], pretrained=cfg["model"]["pretrained"])
        scheduler = build_scheduler(optimizer, cfg["train"])
        scaler = GradScaler(enabled=torch.cuda.is_available())

        best_metrics = {"best_train_acc": 0.0, "best_train_loss": 0.0, "best_train_f1": 0.0, "best_val_acc": 0.0, "best_val_loss": 0.0, "best_val_f1": float("-inf"), "best_epoch": 0}
        epochs_no_improve = 0

        for epoch in range(cfg["train"]["epochs"]):
            train_acc, train_loss, train_f1 = train_epoch(cfg["train"], trainloader, model, train_loss_fn, optimizer, scaler, device)
            val_acc, val_loss, val_f1 = validation_epoch(valloader, model, val_loss_fn, device)
            scheduler.step()

            wandb.log({
                f"Fold {fold + 1} train_acc": train_acc,
                f"Fold {fold + 1} train_f1": train_f1,
                f"Fold {fold + 1} train_loss": train_loss,
                f"Fold {fold + 1} val_acc": val_acc,
                f"Fold {fold + 1} val_f1": val_f1,
                f"Fold {fold + 1} val_loss": val_loss,
                "epoch": epoch + 1,
            })
            if val_f1 > best_metrics["best_val_f1"]:
                best_metrics.update({
                    "best_train_acc": train_acc,
                    "best_train_loss": train_loss,
                    "best_train_f1": train_f1,
                    "best_val_acc": val_acc,
                    "best_val_loss": val_loss,
                    "best_val_f1": val_f1,
                    "best_epoch": epoch,
                })
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= cfg["train"]["patience"]:
                    break

        wandb.log(best_metrics)


def run_final_train(cfg: dict, device: torch.device):
    train_dataset = ArtworkDataset(Path(cfg["data"]["train_dir"]), Path(cfg["data"]["train_csv"]))
    train_transform, _ = make_transform_fixres(cfg["train"], multicrop_tta=False, num_crops=5)
    train_dataset.transform = train_transform
    trainloader = DataLoader(train_dataset, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=cfg["train"]["num_workers"], pin_memory=True, persistent_workers=cfg["train"]["num_workers"] > 0)

    loss_weights = class_balanced_term(train_dataset, cfg["loss"]["beta"])
    encoder_checkpoint = cfg["paths"].get("encoder_checkpoint") if cfg["model"]["pretrained"] else None
    model = build_classifier(cfg["model"], encoder_checkpoint=encoder_checkpoint).to(device)
    loss_fn = build_loss(cfg["loss"], loss_weights, device)
    optimizer = build_optimizer(model, cfg["train"], pretrained=cfg["model"]["pretrained"])
    scheduler = build_scheduler(optimizer, cfg["train"])
    scaler = GradScaler(enabled=torch.cuda.is_available())
    checkpoint_dir = Path(cfg["paths"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        train_acc, train_loss, train_f1 = train_epoch(cfg["train"], trainloader, model, loss_fn, optimizer, scaler, device)
        scheduler.step()
        wandb.log({"train_acc": train_acc, "train_loss": train_loss, "train_f1": train_f1, "epoch": epoch})
        if epoch in cfg["train"]["checkpoints"]:
            torch.save(model.state_dict(), checkpoint_dir / f"model_{epoch}e.pt")


@hydra.main(version_base=None, config_path="../../config", config_name="finetune")
def main(config: DictConfig):
    cfg = to_container(config)
    device = device_from_config()
    init_wandb(cfg["wandb"], cfg)

    operation = cfg["experiment"]["operation"]
    if operation == "train_loss_check":
        run_train_loss_check(cfg, device)
    elif operation == "cv":
        run_cv(cfg, device)
    elif operation == "cv_early_stopping":
        run_cv_early_stopping(cfg, device)
    elif operation == "final_train":
        run_final_train(cfg, device)
    else:
        raise ValueError(f"Unsupported finetune operation: {operation}")

    wandb.finish()


if __name__ == "__main__":
    main()

