"""Training entry for heterogeneous federated KD on ASD 3D volumes.

Default behavior matches the original experiment setting:
- 5-fold cross validation;
- 4 clients/centers;
- heterogeneous 3D ResNet-10 clients with base channels 64/62/60/58;
- local warm-up controlled by ``kd_start_epoch``;
- multi-dimensional similarity-preserving KD over batch, spatial and atlas/ROI spaces.

Most experiment hyperparameters that were previously hard-coded in ``train()`` are
now exposed as command-line arguments. Run ``python train_kd.py --help`` for the
full list.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
import warnings
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils import data
from torch.utils.tensorboard import SummaryWriter

from config import cfg
from dataset import ASDDataset
from resnet_kd import generate_model

try:
    from colorama import Fore, init as colorama_init
except ImportError:  # pragma: no cover - only used on systems without colorama
    class Fore:  # type: ignore[no-redef]
        YELLOW = ""
        MAGENTA = ""

    def colorama_init(*args, **kwargs) -> None:  # type: ignore[no-redef]
        return None

try:
    from torch_scatter import scatter_mean
except ImportError:  # pragma: no cover - checked at runtime only when atlas KD is used
    scatter_mean = None


warnings.filterwarnings("ignore")
warnings.filterwarnings(
    "ignore",
    message="Leaking Caffe2 thread-pool after fork",
    category=UserWarning,
)
colorama_init(autoreset=True)


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------


def cfg_get(key: str, default):
    """Read from project ``cfg`` while staying compatible with dict-like config."""
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    try:
        return cfg[key]
    except Exception:
        return default


def format_elapsed(start_time: float, end_time: float) -> tuple[int, int, int]:
    seconds = int(end_time - start_time)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return hours, minutes, seconds


def set_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_int_list(value: str) -> list[int]:
    if value is None or value == "":
        return []
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_kd_layers(value: str) -> list[list[int]]:
    """Parse ``batch|spatial|atlas`` KD layer groups.

    Example: ``0,1,2,3|2,3|0,1,2,3``.
    """
    groups = [parse_int_list(group) for group in value.split("|")]
    if len(groups) != 3:
        raise argparse.ArgumentTypeError(
            "--kd-layers must have three groups: batch_layers|spatial_layers|atlas_layers"
        )
    return groups


def parse_kd_types(value: str) -> list[str]:
    kd_types = [item.strip() for item in value.split(",") if item.strip()]
    valid = {"batch", "spatial", "atlas"}
    invalid = sorted(set(kd_types) - valid)
    if invalid:
        raise argparse.ArgumentTypeError(f"Unsupported KD type(s): {invalid}. Valid: {sorted(valid)}")
    return kd_types


def binary_metrics(labels: Sequence[float], probs: Sequence[float], threshold: float = 0.5) -> dict[str, float | np.ndarray]:
    """Compute binary classification metrics with a fixed threshold."""
    label_arr = np.asarray(labels).astype(int)
    prob_arr = np.asarray(probs)
    pred_arr = (prob_arr >= threshold).astype(int)

    try:
        auc = roc_auc_score(label_arr, prob_arr)
    except ValueError:
        auc = float("nan")

    return {
        "threshold": threshold,
        "auc": auc,
        "acc": accuracy_score(label_arr, pred_arr),
        "f1": f1_score(label_arr, pred_arr, zero_division=0),
        "precision": precision_score(label_arr, pred_arr, zero_division=0),
        "recall": recall_score(label_arr, pred_arr, zero_division=0),
        "specificity": recall_score(label_arr, pred_arr, pos_label=0, zero_division=0),
        "pred": prob_arr,
        "label": label_arr,
    }


def is_better_auc(new_auc: float, old_auc: float) -> bool:
    if math.isnan(new_auc):
        return False
    if math.isnan(old_auc):
        return True
    return new_auc > old_auc


# -----------------------------------------------------------------------------
# Similarity-preserving KD losses
# -----------------------------------------------------------------------------


def l2_normalize(x: torch.Tensor, dim: int, eps: float = 1e-7) -> torch.Tensor:
    return x / (torch.norm(x, p=2, dim=dim, keepdim=True) + eps)


def batch_similarity(feature_map: torch.Tensor) -> torch.Tensor:
    """Batch-wise sample similarity.

    Args:
        feature_map: Tensor with shape ``(B, C, H, W, D)``.

    Returns:
        Similarity matrix with shape ``(B, B)``.
    """
    flat = feature_map.flatten(start_dim=1)
    norm_flat = l2_normalize(flat, dim=1)
    sim = torch.mm(norm_flat, flat.transpose(0, 1))
    sim = l2_normalize(sim, dim=1) * math.sqrt(sim.shape[0])
    return sim


def spatial_similarity(feature_map: torch.Tensor) -> torch.Tensor:
    """Spatial-location similarity over all voxels in a feature map."""
    flat = feature_map.view(feature_map.size(0), feature_map.size(1), -1)
    flat = flat.permute(2, 0, 1).contiguous().view(flat.size(2), -1)
    norm_flat = l2_normalize(flat, dim=1)
    sim = torch.mm(norm_flat, flat.transpose(0, 1))
    sim = l2_normalize(sim, dim=1) * math.sqrt(sim.shape[0])
    return sim


def roi_similarity(feature_map: torch.Tensor, atlas: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """ROI-level similarity using atlas points sampled from the feature map."""
    if scatter_mean is None:
        raise ImportError("torch_scatter is required when 'atlas' is included in --kd-types.")

    atlas_point, atlas_index = atlas
    atlas_point_features = F.grid_sample(
        feature_map,
        atlas_point,
        padding_mode="border",
        align_corners=True,
        mode="bilinear",
    ).squeeze(2).squeeze(2)  # (B, C, 1, 1, N) -> (B, C, N)
    atlas_point_features = atlas_point_features.permute(0, 2, 1).contiguous()  # (B, N, C)

    roi_feature = scatter_mean(atlas_point_features, atlas_index, dim=1)  # (B, ROI, C)
    roi_feature = roi_feature.transpose(0, 1).contiguous().view(roi_feature.size(1), -1)

    norm_roi = l2_normalize(roi_feature, dim=1)
    sim = torch.mm(norm_roi, roi_feature.transpose(0, 1))
    sim = l2_normalize(sim, dim=1) * math.sqrt(sim.shape[0])
    return sim


def weighted_layer_loss(
    source_fms: Sequence[torch.Tensor],
    target_fms: Sequence[torch.Tensor],
    layers: Sequence[int],
    criterion_kd: nn.Module,
    similarity_fn,
    loss_weight: float = 1.0,
) -> torch.Tensor:
    """Average similarity loss across selected ResNet feature-map layers."""
    if not layers:
        return source_fms[0].new_tensor(0.0)

    # Equal weights preserve the original implementation while making the
    # weighting logic explicit and easy to replace later.
    layer_weights = [1.0 / len(layers)] * len(layers)
    loss = source_fms[0].new_tensor(0.0)
    for layer_weight, layer_idx in zip(layer_weights, layers):
        loss = loss + layer_weight * criterion_kd(
            similarity_fn(source_fms[layer_idx]),
            similarity_fn(target_fms[layer_idx]),
        )
    return loss_weight * loss


def similarity_preserving_loss(
    atlas: tuple[torch.Tensor, torch.Tensor] | None,
    source_fms: Sequence[torch.Tensor],
    target_fms: Sequence[torch.Tensor],
    layers: Sequence[Sequence[int]],
    kd_types: Sequence[str],
    criterion_kd: nn.Module,
) -> torch.Tensor:
    """Multi-dimensional KD loss over batch, spatial and atlas/ROI spaces."""
    batch_layers, spatial_layers, atlas_layers = layers
    loss = source_fms[0].new_tensor(0.0)

    if "batch" in kd_types:
        loss = loss + weighted_layer_loss(
            source_fms,
            target_fms,
            batch_layers,
            criterion_kd,
            batch_similarity,
        )

    if "spatial" in kd_types:
        # Keep the 0.1 spatial scale from the original code to avoid changing the
        # relative contribution of spatial KD.
        loss = loss + weighted_layer_loss(
            source_fms,
            target_fms,
            spatial_layers,
            criterion_kd,
            spatial_similarity,
            loss_weight=0.1,
        )

    if "atlas" in kd_types:
        if atlas is None:
            raise ValueError("Atlas KD was requested, but atlas is None.")
        batch_size = source_fms[0].shape[0]
        atlas_point, atlas_index = atlas
        batch_atlas = (
            atlas_point.repeat(batch_size, 1, 1, 1, 1),
            atlas_index.repeat(batch_size, 1),
        )
        loss = loss + weighted_layer_loss(
            source_fms,
            target_fms,
            atlas_layers,
            criterion_kd,
            lambda fm: roi_similarity(fm, batch_atlas),
        )

    return loss


# -----------------------------------------------------------------------------
# Data/model initialization
# -----------------------------------------------------------------------------


def load_atlas(atlas_path: str | os.PathLike, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Load and normalize atlas coordinates for ``grid_sample``."""
    import SimpleITK as sitk

    atlas_img = sitk.ReadImage(str(atlas_path))
    atlas_volume = sitk.GetArrayFromImage(atlas_img)
    atlas_points = np.argwhere(atlas_volume != 0)
    atlas_index = atlas_volume[atlas_points[:, 0], atlas_points[:, 1], atlas_points[:, 2]]
    _, atlas_index = np.unique(atlas_index, return_inverse=True)

    # Match the original normalization convention: coordinate / volume_shape * 2 - 1.
    volume_shape = np.asarray(atlas_volume.shape, dtype=np.float32)
    atlas_points = atlas_points.astype(np.float32) / volume_shape
    atlas_points = atlas_points * 2.0 - 1.0
    atlas_points = atlas_points[None, None, None, ...]  # (1, 1, 1, N, 3)

    atlas_points_tensor = torch.as_tensor(atlas_points, dtype=torch.float32, device=device)
    atlas_index_tensor = torch.as_tensor(atlas_index[None, ...], dtype=torch.long, device=device)
    return atlas_points_tensor, atlas_index_tensor


def build_dataloader(
    dataset: ASDDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    device: torch.device,
) -> data.DataLoader:
    return data.DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=device.type == "cuda",
        drop_last=False,
        num_workers=num_workers,
    )


def initialization_kd_train(cfg_dict: dict, device: torch.device):
    """Build dataloaders for each split and center."""
    with open(cfg_dict["data_splits"], "r") as f:
        data_splits = json.load(f)

    spatial_size = (cfg_dict["spatial_size"],) * 3
    splits = []
    for fold_idx in range(cfg_dict["num_folds"]):
        nodes = []
        global_test_data_list = []
        split_name = f"split_{fold_idx + 1}"

        for client_idx in range(cfg_dict["num_clients"]):
            center = f"center_{client_idx + 1}"
            split_data = data_splits[center][split_name]
            train_data_list = split_data["train"]
            test_data_list = split_data["test"]
            global_test_data_list += test_data_list

            train_dataset = ASDDataset(train_data_list, spatial_size=spatial_size, data_aug=True)
            test_dataset = ASDDataset(test_data_list, spatial_size=spatial_size, data_aug=False)
            train_loader = build_dataloader(
                train_dataset,
                cfg_dict["batch_size"],
                shuffle=True,
                num_workers=cfg_dict["num_workers_train"],
                device=device,
            )
            test_loader = build_dataloader(
                test_dataset,
                cfg_dict["batch_size"],
                shuffle=False,
                num_workers=cfg_dict["num_workers_test"],
                device=device,
            )
            nodes.append([center, train_loader, len(train_dataset), test_loader, len(test_dataset)])

        global_test_dataset = ASDDataset(global_test_data_list, spatial_size=spatial_size, data_aug=False)
        global_test_loader = build_dataloader(
            global_test_dataset,
            cfg_dict["batch_size"],
            shuffle=False,
            num_workers=cfg_dict["num_workers_test"],
            device=device,
        )
        splits.append([nodes, global_test_loader, len(global_test_dataset)])

    train_record = []
    for round_idx in range(cfg_dict["commu_times"]):
        if cfg_dict["shuffle_train_record"]:
            order = list(range(cfg_dict["num_clients"]))
            random.shuffle(order)
        else:
            # Deterministic rotation used by the original code: [0,1,2,3], [1,2,3,0], ...
            order = [(client_idx + round_idx) % cfg_dict["num_clients"] for client_idx in range(cfg_dict["num_clients"])]
        train_record.append(order)

    return splits, train_record


def create_client_model(center: str, cfg_dict: dict, device: torch.device, model_diff: bool) -> nn.Module:
    center_idx = int(center.split("_")[-1]) - 1
    if model_diff:
        channel = cfg_dict["client_channels"][center_idx]
    else:
        channel = cfg_dict["base_channel"]

    model = generate_model(
        model_depth=cfg_dict["model_depth"],
        channel=channel,
        n_input_channels=cfg_dict["input_channels"],
        n_classes=cfg_dict["n_classes"],
        conv1_t_size=cfg_dict["conv1_t_size"],
        no_max_pool=cfg_dict["no_max_pool"],
        dropout=cfg_dict["dropout"],
    )
    return model.to(device)


def exchange_local_models(nodes, train_record, commu_t: int, node_id: int):
    new_node_id = train_record[commu_t][node_id]
    return new_node_id, nodes[new_node_id][0], nodes[new_node_id][1]


def select_student_models(nodes, train_record, commu_t: int, node_id: int):
    new_node_id = train_record[commu_t][node_id]
    return (
        nodes[new_node_id][0],  # target center name
        nodes[new_node_id][1],  # target train loader
        nodes[new_node_id][3],  # target test loader
        nodes[new_node_id][5],  # target model
        nodes[new_node_id][6],  # target optimizer
        nodes[new_node_id][7],  # target scheduler
    )


# -----------------------------------------------------------------------------
# Train/eval loops
# -----------------------------------------------------------------------------


def set_fc_requires_grad(model: nn.Module, requires_grad: bool) -> None:
    for param in model.fc.parameters():
        param.requires_grad = requires_grad


def train_model(
    model: nn.Module,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LRScheduler,
    data_loader: data.DataLoader,
    epoch_num: int,
    start_epoch: int,
    total_epoch_num: int,
    start_time: float,
    scaler: GradScaler,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float, float, float, float]:
    """Standard supervised local training for one client model."""
    set_fc_requires_grad(model, True)
    model.train()

    train_loss = 0.0
    train_loss_num = 0
    last_metrics = {"auc": float("nan"), "f1": 0.0, "acc": 0.0}

    for epoch_id in range(epoch_num):
        epoch_loss = 0.0
        epoch_loss_num = 0
        probabilities, labels = [], []

        for batch in data_loader:
            image = batch["input"].float().to(device, non_blocking=True)
            label = batch["label"].float().to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=use_amp):
                pred, _ = model(image)
                loss = criterion(pred, label)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            epoch_loss_num += 1
            probabilities.extend(torch.sigmoid(pred).squeeze(1).detach().cpu().numpy())
            labels.extend(label.squeeze(1).detach().cpu().numpy())

        train_loss += epoch_loss
        train_loss_num += epoch_loss_num
        epoch_loss = epoch_loss / max(epoch_loss_num, 1)
        metrics = binary_metrics(labels, probabilities)
        last_metrics = metrics
        lr = scheduler.get_last_lr()[0]
        h, m, s = format_elapsed(start_time, time.time())
        true_epoch_id = start_epoch + epoch_id + 1
        print(
            " Epoch:[{}/{}] | Time:{:0>2}:{:0>2}:{:0>2} | Loss:{:.5f} | "
            "AUC:{:.4f} | F1:{:.4f} | ACC:{:.4f} | LR:{:.6f}".format(
                true_epoch_id,
                total_epoch_num,
                h,
                m,
                s,
                epoch_loss,
                metrics["auc"],
                metrics["f1"],
                metrics["acc"],
                lr,
            )
        )

    train_loss = train_loss / max(train_loss_num, 1)
    return train_loss, last_metrics["auc"], last_metrics["f1"], last_metrics["acc"], scheduler.get_last_lr()[0]


def eval_model(model: nn.Module, dataloader: data.DataLoader, device: torch.device) -> dict[str, float | np.ndarray]:
    model.eval()
    probabilities, labels = [], []
    start_time = time.time()

    with torch.no_grad():
        for batch in dataloader:
            image = batch["input"].float().to(device, non_blocking=True)
            label = batch["label"].float().to(device, non_blocking=True)
            pred, _ = model(image)
            probabilities.extend(torch.sigmoid(pred).squeeze(1).detach().cpu().numpy())
            labels.extend(label.squeeze(1).detach().cpu().numpy())

    metrics = binary_metrics(labels, probabilities)
    h, m, s = format_elapsed(start_time, time.time())
    print(
        " Time:{:0>2}:{:0>2}:{:0>2}| Threshold:{:.2f}, AUC:{:.5f}, ACC:{:.5f}, "
        "Sensitivity:{:.5f}, Specificity:{:.5f}, F1:{:.5f}, Pre:{:.5f}".format(
            h,
            m,
            s,
            metrics["threshold"],
            metrics["auc"],
            metrics["acc"],
            metrics["recall"],
            metrics["specificity"],
            metrics["f1"],
            metrics["precision"],
        )
    )

    # Keep original key names used by the logging/checkpoint code.
    return {
        "threshold": metrics["threshold"],
        "val_acc": metrics["acc"],
        "val_f1": metrics["f1"],
        "val_precision": metrics["precision"],
        "val_recall": metrics["recall"],
        "val_specificity": metrics["specificity"],
        "val_auc": metrics["auc"],
        "pred": metrics["pred"],
        "label": metrics["label"],
    }


def kd_train_model(
    atlas: tuple[torch.Tensor, torch.Tensor] | None,
    target_model: nn.Module,
    source_model: nn.Module,
    criterion: nn.Module,
    criterion_kd: nn.Module,
    target_optimizer: optim.Optimizer,
    source_optimizer: optim.Optimizer,
    data_loader: data.DataLoader,
    epoch_num: int,
    start_epoch: int,
    total_epoch_num: int,
    start_time: float,
    scaler: GradScaler,
    split: int,
    device: torch.device,
    use_amp: bool,
    cfg_dict: dict,
) -> tuple[float, float, float, float]:
    """One KD segment between a source model and a target model.

    Source and target are both optimized, but the source classifier head is frozen
    during this cross-client KD step, following the original implementation. The
    target classifier head is explicitly re-enabled to avoid stale ``requires_grad``
    state from previous source roles.
    """
    set_fc_requires_grad(target_model, True)
    set_fc_requires_grad(source_model, False)
    target_model.train()
    source_model.train()

    total_loss = 0.0
    target_loss = 0.0
    source_loss = 0.0
    kd_loss = 0.0
    total_loss_num = 0

    for epoch_id in range(epoch_num):
        epoch_total_loss = 0.0
        target_epoch_loss = 0.0
        source_epoch_loss = 0.0
        kd_epoch_loss = 0.0
        epoch_loss_num = 0
        target_probs, source_probs, labels = [], [], []

        for batch in data_loader:
            image = batch["input"].float().to(device, non_blocking=True)
            label = batch["label"].float().to(device, non_blocking=True)

            target_optimizer.zero_grad(set_to_none=True)
            source_optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=use_amp):
                target_pred, target_fms = target_model(image)
                source_pred, source_fms = source_model(image)
                target_batch_loss = criterion(target_pred, label)
                source_batch_loss = criterion(source_pred, label)
                kd_batch_loss = cfg_dict["kd_weight"] * similarity_preserving_loss(
                    atlas,
                    source_fms,
                    target_fms,
                    cfg_dict["kd_layers"],
                    cfg_dict["kd_types"],
                    criterion_kd,
                )
                combined_loss = target_batch_loss + source_batch_loss + kd_batch_loss

            scaler.scale(combined_loss).backward()
            scaler.step(target_optimizer)
            scaler.step(source_optimizer)
            scaler.update()

            target_epoch_loss += target_batch_loss.item()
            source_epoch_loss += source_batch_loss.item()
            kd_epoch_loss += kd_batch_loss.item()
            epoch_total_loss += combined_loss.item()
            epoch_loss_num += 1

            target_probs.extend(torch.sigmoid(target_pred).squeeze(1).detach().cpu().numpy())
            source_probs.extend(torch.sigmoid(source_pred).squeeze(1).detach().cpu().numpy())
            labels.extend(label.squeeze(1).detach().cpu().numpy())

        total_loss += epoch_total_loss
        target_loss += target_epoch_loss
        source_loss += source_epoch_loss
        kd_loss += kd_epoch_loss
        total_loss_num += epoch_loss_num

        target_epoch_loss /= max(epoch_loss_num, 1)
        source_epoch_loss /= max(epoch_loss_num, 1)
        kd_epoch_loss /= max(epoch_loss_num, 1)
        target_metrics = binary_metrics(labels, target_probs)
        source_metrics = binary_metrics(labels, source_probs)
        h, m, s = format_elapsed(start_time, time.time())
        true_epoch_id = start_epoch + epoch_id + 1
        print(
            "Split:{}-Epoch:[{}/{}] | Time:{:0>2}:{:0>2}:{:0>2} | "
            "T_Loss:{:.5f}, S_Loss:{:.5f}, KD_Loss:{:.5f} | T_AUC:{:.4f}, S_AUC:{:.4f}".format(
                split,
                true_epoch_id,
                total_epoch_num,
                h,
                m,
                s,
                target_epoch_loss,
                source_epoch_loss,
                kd_epoch_loss,
                target_metrics["auc"],
                source_metrics["auc"],
            )
        )

    # Restore the source head for future local/target roles.
    set_fc_requires_grad(source_model, True)

    return (
        total_loss / max(total_loss_num, 1),
        target_loss / max(total_loss_num, 1),
        source_loss / max(total_loss_num, 1),
        kd_loss / max(total_loss_num, 1),
    )


def update_best_record(
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LRScheduler,
    result: dict,
    record: dict,
    mode: str,
    commu_t: int,
) -> None:
    current_auc = record[mode].get("auc", float("nan"))
    if "stateDict" not in record[mode] or is_better_auc(result["val_auc"], current_auc):
        record[mode].update(
            {
                "auc": result["val_auc"],
                "commu_round": commu_t + 1,
                "stateDict": copy.deepcopy(model.state_dict()),
                "optimizer": copy.deepcopy(optimizer.state_dict()),
                "scheduler": copy.deepcopy(scheduler.state_dict()),
                "pred": result["pred"],
                "label": result["label"],
                "threshold": result["threshold"],
                "accuracy": result["val_acc"],
                "f1": result["val_f1"],
                "precision": result["val_precision"],
                "recall": result["val_recall"],
                "specificity": result["val_specificity"],
            }
        )


def eval_local_global(
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LRScheduler,
    local_test: data.DataLoader,
    global_test: data.DataLoader,
    record: dict,
    commu_t: int,
    device: torch.device,
) -> dict:
    print(Fore.YELLOW + "Local Test...")
    local_result = eval_model(model, local_test, device)
    print("-" * 128)
    update_best_record(model, optimizer, scheduler, local_result, record, "local", commu_t)

    print(Fore.YELLOW + "Global Test...")
    global_result = eval_model(model, global_test, device)
    print("-" * 128)
    update_best_record(model, optimizer, scheduler, global_result, record, "global", commu_t)
    return global_result


def write_log(writer: SummaryWriter, split: str, center: str, result: dict, commu_t: int) -> None:
    writer.add_scalar(f"{split}/{center}/val_auc", scalar_value=result["val_auc"], global_step=commu_t + 1)
    writer.add_scalar(f"{split}/{center}/val_threshold", scalar_value=result["threshold"], global_step=commu_t + 1)
    writer.add_scalar(f"{split}/{center}/val_acc", scalar_value=result["val_acc"], global_step=commu_t + 1)
    writer.add_scalar(f"{split}/{center}/val_f1", scalar_value=result["val_f1"], global_step=commu_t + 1)
    writer.add_scalar(f"{split}/{center}/val_precision", scalar_value=result["val_precision"], global_step=commu_t + 1)
    writer.add_scalar(f"{split}/{center}/val_recall", scalar_value=result["val_recall"], global_step=commu_t + 1)
    writer.add_scalar(f"{split}/{center}/val_specificity", scalar_value=result["val_specificity"], global_step=commu_t + 1)


def print_center_result(center_idx: int, center_result: dict) -> None:
    print(
        "Center_{}: Threshold:{:.2f}, AUC:{:.5f}, ACC:{:.5f}, Sensitivity:{:.5f}, "
        "Specificity:{:.5f}, F1:{:.5f}, Pre:{:.5f}".format(
            center_idx + 1,
            center_result["threshold"],
            center_result["auc"],
            center_result["accuracy"],
            center_result["recall"],
            center_result["specificity"],
            center_result["f1"],
            center_result["precision"],
        )
    )


def strip_heavy_states(save_models: dict) -> dict:
    """Remove model/optimizer tensors before final metric aggregation."""
    stripped = copy.deepcopy(save_models)
    for split_results in stripped.values():
        for center_results in split_results.values():
            for mode in ("local", "global"):
                center_results[mode].pop("stateDict", None)
                center_results[mode].pop("optimizer", None)
                center_results[mode].pop("scheduler", None)
    return stripped


def print_final_result(save_models: dict, mode: str, num_folds: int, num_clients: int) -> None:
    print(f"Result for {mode} test")
    global_auc = np.zeros((num_folds, num_clients), dtype=np.float32)

    for client_idx in range(num_clients):
        center_name = f"center_{client_idx + 1}"
        auc_list, acc_list, f1_list = [], [], []
        precision_list, recall_list, specificity_list = [], [], []
        all_pred, all_label = [], []

        for fold_idx in range(num_folds):
            split = f"split_{fold_idx + 1}"
            result = save_models[split][center_name][mode]
            auc_list.append(result["auc"])
            acc_list.append(result["accuracy"])
            f1_list.append(result["f1"])
            precision_list.append(result["precision"])
            recall_list.append(result["recall"])
            specificity_list.append(result["specificity"])
            all_pred.extend(list(result["pred"]))
            all_label.extend(list(result["label"]))
            global_auc[fold_idx, client_idx] = result["auc"]

        auc_array = np.asarray(auc_list)
        acc_array = np.asarray(acc_list)
        f1_array = np.asarray(f1_list)
        precision_array = np.asarray(precision_list)
        recall_array = np.asarray(recall_list)
        specificity_array = np.asarray(specificity_list)

        mean_auc, std_auc = np.nanmean(auc_array), np.nanstd(auc_array, ddof=1)
        mean_acc, std_acc = np.nanmean(acc_array), np.nanstd(acc_array, ddof=1)
        mean_f1, std_f1 = np.nanmean(f1_array), np.nanstd(f1_array, ddof=1)
        mean_precision, std_precision = np.nanmean(precision_array), np.nanstd(precision_array, ddof=1)
        mean_recall, std_recall = np.nanmean(recall_array), np.nanstd(recall_array, ddof=1)
        mean_specificity, std_specificity = np.nanmean(specificity_array), np.nanstd(specificity_array, ddof=1)

        print(
            "{} Mean/Std: AUC={:.5f}/{:.5f} | ACC={:.5f}/{:.5f} | F1={:.5f}/{:.5f} | "
            "Precision={:.5f}/{:.5f} | Recall={:.5f}/{:.5f} | Specificity={:.5f}/{:.5f}".format(
                center_name,
                mean_auc,
                std_auc,
                mean_acc,
                std_acc,
                mean_f1,
                std_f1,
                mean_precision,
                std_precision,
                mean_recall,
                std_recall,
                mean_specificity,
                std_specificity,
            )
        )

        try:
            all_auc = roc_auc_score(np.asarray(all_label), np.asarray(all_pred))
        except ValueError:
            all_auc = float("nan")
        print("best auc:" + ",".join(f"{auc:.5f}" for auc in auc_list))
        print(f"{center_name} Global AUC={all_auc:.5f}")
        print("-" * 64)

    mean_fold_auc = np.nanmean(global_auc, axis=1)
    print("Global Mean/Std: AUC={:.5f}/{:.5f}".format(np.nanmean(mean_fold_auc), np.nanstd(mean_fold_auc, ddof=1)))


# -----------------------------------------------------------------------------
# Main KD pipeline
# -----------------------------------------------------------------------------


def kd_train(
    cfg_dict: dict,
    checkpoint_path: Path,
    writer: SummaryWriter,
    model_diff: bool = True,
) -> None:
    print("Start KD training ...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg_dict["amp"] and device.type == "cuda")

    splits, train_record = initialization_kd_train(cfg_dict, device)
    criterion = nn.BCEWithLogitsLoss(reduction="mean").to(device)
    criterion_kd = nn.MSELoss().to(device)

    atlas = None
    if "atlas" in cfg_dict["kd_types"]:
        atlas = load_atlas(cfg_dict["atlas_path"], device)

    save_models: dict = {}
    start_time = time.time()

    for split_i, (nodes, global_dl_test, _test_num) in enumerate(splits):
        split = f"split_{split_i + 1}"
        print("\n")
        print(f"Start local training on {split}... ")
        print(
            "Dataset number: train={}; test={} \n".format(
                "/".join(str(node[2]) for node in nodes),
                "/".join(str(node[4]) for node in nodes),
            )
        )

        save_models[split] = {}
        for node in nodes:
            center = node[0]
            save_models[split][center] = {
                "local": {"auc": float("nan")},
                "global": {"auc": float("nan")},
            }

            local_model = create_client_model(center, cfg_dict, device, model_diff=model_diff)
            optimizer = optim.Adam(local_model.parameters(), lr=cfg_dict["lr"], betas=(0.9, 0.999))
            scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _epoch: 1.0)
            node.extend([local_model, optimizer, scheduler])

        scaler = GradScaler(enabled=use_amp)
        validation_interval = cfg_dict["validation_interval"]

        for commu_t in range(cfg_dict["commu_times"]):
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"Training Round: ({commu_t + 1:d}/{cfg_dict['commu_times']:d})")
            print("=" * 128)
            commu_loss = 0.0

            for node_id, node in enumerate(nodes):
                (
                    source_center,
                    source_dl_train,
                    _source_train_num,
                    source_dl_test,
                    _source_test_num,
                    source_model,
                    source_optimizer,
                    source_scheduler,
                ) = node

                if commu_t + 1 >= cfg_dict["kd_start_epoch"]:
                    assigned_node_id = train_record[commu_t][node_id]
                    if nodes[assigned_node_id][0] == source_center:
                        print(f"Local Training on {source_center} dataset")
                        result = None
                        for local_start in range(0, cfg_dict["epoch_per_commu"], validation_interval):
                            chunk_epochs = min(validation_interval, cfg_dict["epoch_per_commu"] - local_start)
                            train_loss_iter, *_ = train_model(
                                source_model,
                                criterion,
                                source_optimizer,
                                source_scheduler,
                                source_dl_train,
                                chunk_epochs,
                                local_start,
                                cfg_dict["epoch_per_commu"],
                                start_time,
                                scaler,
                                device,
                                use_amp,
                            )
                            commu_loss += train_loss_iter
                            print("-" * 128)
                            print(
                                Fore.YELLOW
                                + "Validation begins ({0:d}/{1:d}) on {2:s} model".format(
                                    commu_t + 1,
                                    cfg_dict["commu_times"],
                                    source_center,
                                )
                            )
                            result = eval_local_global(
                                source_model,
                                source_optimizer,
                                source_scheduler,
                                source_dl_test,
                                global_dl_test,
                                save_models[split][source_center],
                                commu_t,
                                device,
                            )
                        if result is not None:
                            write_log(writer, split, source_center, result, commu_t)
                    else:
                        (
                            target_center,
                            target_dl_train,
                            target_dl_test,
                            target_model,
                            target_optimizer,
                            _target_scheduler,
                        ) = select_student_models(nodes, train_record, commu_t, node_id)
                        print(f"KD Training on {target_center} dataset | Source={source_center}, Target={target_center}")

                        for local_start in range(0, cfg_dict["epoch_per_commu"], validation_interval):
                            chunk_epochs = min(validation_interval, cfg_dict["epoch_per_commu"] - local_start)
                            train_loss, _target_loss, _source_loss, _kd_loss = kd_train_model(
                                atlas,
                                target_model,
                                source_model,
                                criterion,
                                criterion_kd,
                                target_optimizer,
                                source_optimizer,
                                target_dl_train,
                                chunk_epochs,
                                local_start,
                                cfg_dict["epoch_per_commu"],
                                start_time,
                                scaler,
                                split_i + 1,
                                device,
                                use_amp,
                                cfg_dict,
                            )
                            commu_loss += train_loss

                            print("-" * 128)
                            print(
                                Fore.YELLOW
                                + "Validation begins ({0:d}/{1:d}) on {2:s} model".format(
                                    commu_t + 1,
                                    cfg_dict["commu_times"],
                                    source_center,
                                )
                            )
                            source_result = eval_local_global(
                                source_model,
                                source_optimizer,
                                source_scheduler,
                                source_dl_test,
                                global_dl_test,
                                save_models[split][source_center],
                                commu_t,
                                device,
                            )
                            if local_start + chunk_epochs >= cfg_dict["epoch_per_commu"]:
                                write_log(writer, split, source_center, source_result, commu_t)

                            print(
                                Fore.YELLOW
                                + "Validation begins ({0:d}/{1:d}) on {2:s} model".format(
                                    commu_t + 1,
                                    cfg_dict["commu_times"],
                                    target_center,
                                )
                            )
                            target_result = eval_local_global(
                                target_model,
                                target_optimizer,
                                nodes[train_record[commu_t][node_id]][7],
                                target_dl_test,
                                global_dl_test,
                                save_models[split][target_center],
                                commu_t,
                                device,
                            )
                            if local_start + chunk_epochs >= cfg_dict["epoch_per_commu"]:
                                write_log(writer, split, target_center, target_result, commu_t)
                else:
                    _node_id, current_center, dl_train = exchange_local_models(nodes, train_record, commu_t, node_id)
                    print(f"Cross Training {source_center} model on {current_center} dataset")
                    train_loss_iter, *_ = train_model(
                        source_model,
                        criterion,
                        source_optimizer,
                        source_scheduler,
                        dl_train,
                        cfg_dict["epoch_per_commu"],
                        0,
                        cfg_dict["epoch_per_commu"],
                        start_time,
                        scaler,
                        device,
                        use_amp,
                    )
                    commu_loss += train_loss_iter
                    print("-" * 128)
                    print(
                        Fore.YELLOW
                        + "Validation begins ({0:d}/{1:d}) on {2:s} model".format(
                            commu_t + 1,
                            cfg_dict["commu_times"],
                            source_center,
                        )
                    )
                    eval_local_global(
                        source_model,
                        source_optimizer,
                        source_scheduler,
                        source_dl_test,
                        global_dl_test,
                        save_models[split][source_center],
                        commu_t,
                        device,
                    )

                print("\n")
                writer.add_scalar(f"{split}/commu_loss", scalar_value=commu_loss, global_step=commu_t + 1)

            for node in nodes:
                scheduler = node[-1]
                lr = scheduler.get_last_lr()[0]
                scheduler.step()
                print(f"Update lr:{lr:.5f}")

        torch.save(save_models, checkpoint_path / f"model_{split_i + 1}.pt")
        h, m, s = format_elapsed(start_time, time.time())
        print(Fore.MAGENTA + f" {split.capitalize()} Training Completed! Time: {h:0>2}:{m:0>2}:{s:0>2}\n")

        print(Fore.MAGENTA + " Local Test Result...")
        for client_idx in range(cfg_dict["num_clients"]):
            center_name = f"center_{client_idx + 1}"
            print_center_result(client_idx, save_models[split][center_name]["local"])
            print("-" * 64)

        print(Fore.MAGENTA + " Global Test Result...")
        for client_idx in range(cfg_dict["num_clients"]):
            center_name = f"center_{client_idx + 1}"
            print_center_result(client_idx, save_models[split][center_name]["global"])
            print("-" * 64)

        # Release full tensor states for the completed split. Metrics are loaded
        # again from disk at the end for final aggregation.
        del save_models[split]

    reloaded_models = {}
    for fold_idx in range(cfg_dict["num_folds"]):
        split = f"split_{fold_idx + 1}"
        checkpoint = torch.load(checkpoint_path / f"model_{fold_idx + 1}.pt", map_location="cpu")
        reloaded_models[split] = checkpoint[split]

    metric_summary = strip_heavy_states(reloaded_models)
    torch.save(metric_summary, checkpoint_path / "summary_metrics.pt")

    print("\n")
    print_final_result(metric_summary, mode="local", num_folds=cfg_dict["num_folds"], num_clients=cfg_dict["num_clients"])
    print("-" * 128)
    print_final_result(metric_summary, mode="global", num_folds=cfg_dict["num_folds"], num_clients=cfg_dict["num_clients"])

    h, m, s = format_elapsed(start_time, time.time())
    print(Fore.MAGENTA + f"{cfg_dict['num_folds']}-Cross Training Completed! Time: {h:0>2}:{m:0>2}:{s:0>2}\n")
    print("-" * 64)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Heterogeneous federated KD training for ASD 3D data.")

    # Paths and runtime.
    parser.add_argument("--store-dir", default="checkpoint/model_hetero/", help="Directory for checkpoints and TensorBoard logs.")
    parser.add_argument("--data-splits", default="data_splits_geo_location.json", help="JSON file containing center-wise cross-validation splits.")
    parser.add_argument("--atlas-path", default="./atlas/aal_roi_atlas_resampled.nii.gz", help="Atlas path used by atlas/ROI KD.")
    parser.add_argument("--gpu", default=cfg_get("gpu", "0"), help="CUDA_VISIBLE_DEVICES value.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed. Disabled when omitted.")

    # Data and cross-validation.
    parser.add_argument("--num-folds", type=int, default=5, help="Number of cross-validation folds.")
    parser.add_argument("--num-clients", type=int, default=4, help="Number of FL clients/centers.")
    parser.add_argument("--spatial-size", type=int, default=cfg_get("spatial_size", 48), help="Cubic spatial size after resizing, e.g. 48 -> (48,48,48).")
    parser.add_argument("--batch-size", type=int, default=8, help="Mini-batch size.")
    parser.add_argument("--num-workers-train", type=int, default=4, help="DataLoader workers for training.")
    parser.add_argument("--num-workers-test", type=int, default=2, help="DataLoader workers for validation/testing.")

    # Federated communication and validation schedule.
    parser.add_argument("--commu-times", type=int, default=40, help="Number of communication rounds.")
    parser.add_argument("--epoch-per-commu", type=int, default=20, help="Local epochs per communication round.")
    parser.add_argument("--validation-interval", type=int, default=5, help="Validate every N local/KD epochs within one communication round.")
    parser.add_argument("--kd-start-epoch", type=int, default=0, help="Communication round index from which KD is enabled. Before this, cross/local training is used.")
    parser.add_argument("--shuffle-train-record", action="store_true", help="Randomly permute client assignments each round instead of deterministic rotation.")

    # KD configuration.
    parser.add_argument("--kd-weight", type=float, default=1.0, help="Weight of the similarity-preserving KD loss.")
    parser.add_argument("--kd-types", type=parse_kd_types, default=parse_kd_types("atlas,spatial,batch"), help="Comma-separated KD types: batch,spatial,atlas.")
    parser.add_argument("--kd-layers", type=parse_kd_layers, default=parse_kd_layers("0,1,2,3|2,3|0,1,2,3"), help="Layer groups as batch|spatial|atlas, e.g. '0,1,2,3|2,3|0,1,2,3'.")

    # Model and optimizer.
    parser.add_argument("--lr", type=float, default=cfg_get("lr", 1e-4), help="Adam learning rate.")
    parser.add_argument("--model-depth", type=int, default=10, help="3D ResNet depth.")
    parser.add_argument("--base-channel", type=int, default=64, help="Base channel width for homogeneous models.")
    parser.add_argument("--client-channels", type=parse_int_list, default=parse_int_list("64,62,60,58"), help="Comma-separated client channel widths for heterogeneous models.")
    parser.add_argument("--input-channels", type=int, default=4, help="Number of input channels.")
    parser.add_argument("--n-classes", type=int, default=1, help="Number of output logits.")
    parser.add_argument("--conv1-t-size", type=int, default=5, help="First 3D convolution kernel size.")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout probability before the classifier.")
    parser.set_defaults(model_diff=True, no_max_pool=True, amp=True)
    parser.add_argument("--same-model", dest="model_diff", action="store_false", help="Use the same channel width for all clients.")
    parser.add_argument("--use-max-pool", dest="no_max_pool", action="store_false", help="Enable the initial max-pooling layer.")
    parser.add_argument("--no-amp", dest="amp", action="store_false", help="Disable automatic mixed precision.")

    return parser


def args_to_cfg(args: argparse.Namespace) -> dict:
    if args.model_diff and len(args.client_channels) != args.num_clients:
        raise ValueError("--client-channels length must equal --num-clients when heterogeneous models are used.")
    if args.validation_interval <= 0:
        raise ValueError("--validation-interval must be positive.")

    cfg_dict = {
        "store_dir": args.store_dir,
        "data_splits": args.data_splits,
        "atlas_path": args.atlas_path,
        "batch_size": args.batch_size,
        "commu_times": args.commu_times,
        "epoch_per_commu": args.epoch_per_commu,
        "validation_interval": args.validation_interval,
        "kd_weight": args.kd_weight,
        "kd_layers": args.kd_layers,
        "kd_types": args.kd_types,
        "kd_start_epoch": args.kd_start_epoch,
        "lr": args.lr,
        "spatial_size": args.spatial_size,
        "num_folds": args.num_folds,
        "num_clients": args.num_clients,
        "num_workers_train": args.num_workers_train,
        "num_workers_test": args.num_workers_test,
        "model_depth": args.model_depth,
        "base_channel": args.base_channel,
        "client_channels": args.client_channels,
        "input_channels": args.input_channels,
        "n_classes": args.n_classes,
        "conv1_t_size": args.conv1_t_size,
        "no_max_pool": args.no_max_pool,
        "dropout": args.dropout,
        "amp": args.amp,
        "shuffle_train_record": args.shuffle_train_record,
    }

    # Keep the imported project config synchronized for code that may still inspect cfg.
    for key, value in cfg_dict.items():
        cfg[key] = value
    cfg["gpu"] = args.gpu
    return cfg_dict


def train(args: argparse.Namespace | None = None) -> None:
    if args is None:
        args = build_arg_parser().parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    set_seed(args.seed)

    train_start_time = time.localtime()
    print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S', train_start_time)}\n")

    cfg_dict = args_to_cfg(args)
    store_dir = Path(cfg_dict["store_dir"])
    checkpoint_path = store_dir / "checkpoint"
    log_path = store_dir / "log"
    checkpoint_path.mkdir(parents=True, exist_ok=True)
    log_path.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(str(log_path))
    try:
        kd_train(cfg_dict, checkpoint_path, writer, model_diff=args.model_diff)
    finally:
        writer.close()


if __name__ == "__main__":
    train()
