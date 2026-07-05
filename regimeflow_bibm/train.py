import argparse
import configparser
import gc
import os
import random
import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))
torch.set_num_interop_threads(int(os.environ.get("TORCH_INTEROP_THREADS", "1")))

try:
    from .dataset import LABEL_DICT, WsiPathDataset, feature_collate, load_feature_file, path_collate, to_device
    from .models import MedMorphRouterMIL
except ImportError:
    from dataset import LABEL_DICT, WsiPathDataset, feature_collate, load_feature_file, path_collate, to_device
    from models import MedMorphRouterMIL


@dataclass
class Args:
    task: str
    seed: int
    split_seed: int
    stage: str
    results_dir: str
    data_root_dir: str
    conch_dir: str
    labels_dir: str
    max_epochs: int
    batch_size: int
    lr: float
    optimizer: str
    weight_decay: float
    scheduler: str
    dropout: float
    weighted_sample: bool
    weighted_loss: bool
    roi_dropout: bool
    roi_dropout_ratio: float
    feature_dropout: float
    load_in_workers: bool
    train_num_workers: int
    eval_num_workers: int
    prefetch_factor: int
    pin_memory: bool
    save_metric: str
    top_k_checkpoints: int
    patience: int
    min_epochs: int
    patch_dim: int
    num_classes: int
    use_conch: bool
    require_conch: bool
    backbone: str
    evidence_mode: str
    asset_mode: str
    scale_strategy: str
    summary: str
    evidence_temp: float
    text_weight: float
    residual_weight: float
    eta_max: float
    residual_clamp: float
    null_strength: float
    topq: float
    aux_residual_weight: float
    visual_need_power: float
    visual_need_floor: float
    error_aux_weight: float
    cf_aux_weight: float
    lowrank_k: int
    spike_ratio: float
    router_mode: str
    gate_sparsity_weight: float
    easy_case_power: float
    hardcase_floor: float
    domain_context: str
    domain_gate_bias: float
    artifact_mode: str
    diagnostics: bool
    diagnostic_interval: int
    diagnostic_max_slides: int
    track_val_predictions: bool
    track_val_predictions_interval: int
    save_convergence_trace: bool
    save_test_diagnostics: bool
    convergence_window: int
    train_split: str
    val_split: str
    test_split: str


def get_bool(cf, section, key, fallback=False):
    return cf.getboolean(section, key, fallback=fallback)


def env_value(*names):
    for name in names:
        value = os.environ.get(name)
        if value is not None and value != "":
            return value
    return None


def env_bool(names, fallback: bool) -> bool:
    value = env_value(*names)
    if value is None:
        return fallback
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def env_int(names, fallback: int) -> int:
    value = env_value(*names)
    if value is None:
        return fallback
    return max(0, int(value))


def env_float(names, fallback: float) -> float:
    value = env_value(*names)
    if value is None:
        return fallback
    return float(value)


def apply_artifact_mode(args: Args) -> Args:
    mode = (args.artifact_mode or "minimal").strip().lower()
    args.artifact_mode = mode
    if mode in {"minimal", "fast", "lean"}:
        args.diagnostics = False
        args.diagnostic_interval = 0
        args.diagnostic_max_slides = 0
        args.track_val_predictions = False
        args.track_val_predictions_interval = 0
        args.save_convergence_trace = False
        args.save_test_diagnostics = False
    return args


def apply_runtime_overrides(args: Args) -> Args:
    args.lr = env_float(("MEDMORPH_LR", "MEDEVIDENCE_LR", "MEDMIL_LR", "LR"), args.lr)
    args.weight_decay = env_float(
        ("MEDMORPH_WEIGHT_DECAY", "MEDEVIDENCE_WEIGHT_DECAY", "MEDMIL_WEIGHT_DECAY", "WEIGHT_DECAY"),
        args.weight_decay,
    )
    args.max_epochs = max(
        1,
        env_int(("MEDMORPH_MAX_EPOCHS", "MEDEVIDENCE_MAX_EPOCHS", "MEDMIL_MAX_EPOCHS", "MAX_EPOCHS"), args.max_epochs),
    )
    args.patience = max(
        1,
        env_int(("MEDMORPH_PATIENCE", "MEDEVIDENCE_PATIENCE", "MEDMIL_PATIENCE", "PATIENCE"), args.patience),
    )
    args.min_epochs = env_int(("MEDMORPH_MIN_EPOCHS", "MEDEVIDENCE_MIN_EPOCHS", "MEDMIL_MIN_EPOCHS", "MIN_EPOCHS"), args.min_epochs)
    args.train_num_workers = env_int(("MEDMORPH_TRAIN_NUM_WORKERS", "MEDEVIDENCE_TRAIN_NUM_WORKERS", "MEDMIL_TRAIN_NUM_WORKERS", "TRAIN_NUM_WORKERS"), args.train_num_workers)
    args.eval_num_workers = env_int(("MEDMORPH_EVAL_NUM_WORKERS", "MEDEVIDENCE_EVAL_NUM_WORKERS", "MEDMIL_EVAL_NUM_WORKERS", "EVAL_NUM_WORKERS"), args.eval_num_workers)
    args.prefetch_factor = env_int(("MEDMORPH_PREFETCH_FACTOR", "MEDEVIDENCE_PREFETCH_FACTOR", "MEDMIL_PREFETCH_FACTOR", "PREFETCH_FACTOR"), args.prefetch_factor)
    artifact_mode = env_value("MEDMORPH_ARTIFACT_MODE", "MEDEVIDENCE_ARTIFACT_MODE", "MEDMIL_ARTIFACT_MODE")
    if artifact_mode is not None:
        args.artifact_mode = artifact_mode
    args = apply_artifact_mode(args)
    args.diagnostics = env_bool(("MEDMORPH_DIAGNOSTICS", "MEDEVIDENCE_DIAGNOSTICS", "MEDMIL_DIAGNOSTICS"), args.diagnostics)
    args.track_val_predictions = env_bool(
        ("MEDMORPH_TRACK_VAL_PREDICTIONS", "MEDEVIDENCE_TRACK_VAL_PREDICTIONS", "MEDMIL_TRACK_VAL_PREDICTIONS"),
        args.track_val_predictions,
    )
    args.save_convergence_trace = env_bool(
        ("MEDMORPH_SAVE_CONVERGENCE_TRACE", "MEDEVIDENCE_SAVE_CONVERGENCE_TRACE", "MEDMIL_SAVE_CONVERGENCE_TRACE"),
        args.save_convergence_trace,
    )
    args.save_test_diagnostics = env_bool(
        ("MEDMORPH_SAVE_TEST_DIAGNOSTICS", "MEDEVIDENCE_SAVE_TEST_DIAGNOSTICS", "MEDMIL_SAVE_TEST_DIAGNOSTICS"),
        args.save_test_diagnostics,
    )
    args.top_k_checkpoints = max(
        1,
        env_int(("MEDMORPH_TOP_K_CHECKPOINTS", "MEDEVIDENCE_TOP_K_CHECKPOINTS", "MEDMIL_TOP_K_CHECKPOINTS"), args.top_k_checkpoints),
    )
    return args


def parse_config(path: str, fold: int) -> Args:
    cf = configparser.ConfigParser()
    cf.read(path, encoding="utf-8")
    section = cf.sections()[0]
    labels_dir = cf.get(section, "labels_dir")
    args = Args(
        task=section,
        seed=cf.getint(section, "seed", fallback=42),
        split_seed=cf.getint(section, "split_seed", fallback=42),
        stage=cf.get(section, "stage", fallback="train-test"),
        results_dir=cf.get(section, "results_dir"),
        data_root_dir=cf.get(section, "data_root_dir"),
        conch_dir=cf.get(section, "conch_dir", fallback=""),
        labels_dir=labels_dir,
        max_epochs=cf.getint(section, "max_epochs", fallback=50),
        batch_size=cf.getint(section, "batch_size", fallback=1),
        lr=cf.getfloat(section, "lr", fallback=2e-5),
        optimizer=cf.get(section, "optimizer", fallback="adamw"),
        weight_decay=cf.getfloat(section, "weight_decay", fallback=1e-3),
        scheduler=cf.get(section, "scheduler", fallback="cosine"),
        dropout=cf.getfloat(section, "dropout", fallback=0.25),
        weighted_sample=get_bool(cf, section, "weighted_sample", True),
        weighted_loss=get_bool(cf, section, "weighted_loss", False),
        roi_dropout=get_bool(cf, section, "roi_dropout", True),
        roi_dropout_ratio=cf.getfloat(section, "roi_dropout_ratio", fallback=0.8),
        feature_dropout=cf.getfloat(section, "feature_dropout", fallback=0.0),
        load_in_workers=get_bool(cf, section, "load_in_workers", True),
        train_num_workers=cf.getint(section, "train_num_workers", fallback=8),
        eval_num_workers=cf.getint(section, "eval_num_workers", fallback=2),
        prefetch_factor=cf.getint(section, "prefetch_factor", fallback=2),
        pin_memory=get_bool(cf, section, "pin_memory", True),
        save_metric=cf.get(section, "save_metric", fallback="auc"),
        top_k_checkpoints=cf.getint(section, "top_k_checkpoints", fallback=3),
        patience=cf.getint(section, "patience", fallback=10),
        min_epochs=cf.getint(section, "min_epochs", fallback=3),
        patch_dim=cf.getint(section, "patch_dim", fallback=512),
        num_classes=cf.getint(section, "num_classes", fallback=2),
        use_conch=get_bool(cf, section, "use_conch", True),
        require_conch=get_bool(cf, section, "require_conch", False),
        backbone=cf.get(section, "backbone", fallback="abmil"),
        evidence_mode=cf.get(section, "evidence_mode", fallback=cf.get(section, "asset_mode", fallback="kalman_need")),
        asset_mode=cf.get(section, "asset_mode", fallback=cf.get(section, "semantic_mode", fallback="asset_v05")),
        scale_strategy=cf.get(section, "scale_strategy", fallback="scale_concat"),
        summary=cf.get(section, "summary", fallback="mean"),
        evidence_temp=cf.getfloat(section, "evidence_temp", fallback=0.25),
        text_weight=cf.getfloat(section, "text_weight", fallback=0.20),
        residual_weight=cf.getfloat(section, "residual_weight", fallback=0.10),
        eta_max=cf.getfloat(section, "eta_max", fallback=0.50),
        residual_clamp=cf.getfloat(section, "residual_clamp", fallback=1.00),
        null_strength=cf.getfloat(section, "null_strength", fallback=0.00),
        topq=cf.getfloat(section, "topq", fallback=0.05),
        aux_residual_weight=cf.getfloat(section, "aux_residual_weight", fallback=0.01),
        visual_need_power=cf.getfloat(section, "visual_need_power", fallback=1.0),
        visual_need_floor=cf.getfloat(section, "visual_need_floor", fallback=0.0),
        error_aux_weight=cf.getfloat(section, "error_aux_weight", fallback=0.0),
        cf_aux_weight=cf.getfloat(section, "cf_aux_weight", fallback=0.0),
        lowrank_k=cf.getint(section, "lowrank_k", fallback=4),
        spike_ratio=cf.getfloat(section, "spike_ratio", fallback=0.03),
        router_mode=cf.get(section, "router_mode", fallback=cf.get(section, "evidence_mode", fallback="morphoroute_lite")),
        gate_sparsity_weight=cf.getfloat(section, "gate_sparsity_weight", fallback=0.0005),
        easy_case_power=cf.getfloat(section, "easy_case_power", fallback=1.0),
        hardcase_floor=cf.getfloat(section, "hardcase_floor", fallback=0.05),
        domain_context=cf.get(section, "domain_context", fallback=""),
        domain_gate_bias=cf.getfloat(section, "domain_gate_bias", fallback=1.0),
        artifact_mode=cf.get(section, "artifact_mode", fallback="minimal"),
        diagnostics=get_bool(cf, section, "diagnostics", True),
        diagnostic_interval=cf.getint(section, "diagnostic_interval", fallback=1),
        diagnostic_max_slides=cf.getint(section, "diagnostic_max_slides", fallback=12),
        track_val_predictions=get_bool(cf, section, "track_val_predictions", True),
        track_val_predictions_interval=cf.getint(section, "track_val_predictions_interval", fallback=1),
        save_convergence_trace=get_bool(cf, section, "save_convergence_trace", True),
        save_test_diagnostics=get_bool(cf, section, "save_test_diagnostics", True),
        convergence_window=cf.getint(section, "convergence_window", fallback=5),
        train_split=os.path.join(labels_dir, f"fold{fold}_train.npy"),
        val_split=os.path.join(labels_dir, f"fold{fold}_val.npy"),
        test_split=os.path.join(labels_dir, f"fold{fold}_test.npy"),
    )
    return apply_runtime_overrides(args)


def seed_everything(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _feature_dropout(patch, rate):
    if rate <= 0.0:
        return patch
    rate = min(max(float(rate), 0.0), 0.95)
    shape = [1] * patch.ndim
    shape[-1] = patch.shape[-1]
    keep = (torch.rand(shape, device=patch.device, dtype=patch.dtype) > rate).to(patch.dtype)
    return patch * keep / max(1.0 - rate, 1e-6)


def _sample_count(n, max_inst, ratio):
    return min(max(1, int(ratio * n)), max_inst)


def _parent_row_index(parent_idx, group_size, device=None):
    idx = torch.as_tensor(parent_idx, dtype=torch.long, device=device)
    offsets = torch.arange(group_size, dtype=torch.long, device=device)
    return (idx[:, None] * group_size + offsets[None, :]).reshape(-1)


def sample_instances(features, max_inst=400, ratio=0.8, feature_dropout=0.0):
    if isinstance(features, dict):
        patch = features["patch"]
        features = dict(features)
        coords = features.get("coords")
        if patch.ndim == 2 and patch.shape[0] >= 85 and patch.shape[0] % 85 == 0:
            parent_n = patch.shape[0] // 85
            if parent_n >= 16:
                idx = random.sample(range(parent_n), _sample_count(parent_n, max_inst, ratio))
                row_idx = _parent_row_index(idx, 85, device=patch.device if patch.is_cuda else None)
                features["patch"] = patch[row_idx]
                if coords is not None and hasattr(coords, "shape"):
                    if coords.shape[0] == parent_n:
                        features["coords"] = coords[idx]
                    elif coords.shape[0] == parent_n * 85:
                        features["coords"] = coords[row_idx]
        else:
            n = patch.shape[0]
            if n >= 16:
                idx = random.sample(range(n), _sample_count(n, max_inst, ratio))
                features["patch"] = patch[idx]
                if coords is not None and hasattr(coords, "shape"):
                    if coords.shape[0] == n:
                        features["coords"] = coords[idx]
                    elif patch.ndim == 3 and coords.shape[0] == n * patch.shape[1]:
                        features["coords"] = coords.view(n, patch.shape[1], -1)[idx]
        features["patch"] = _feature_dropout(features["patch"], feature_dropout)
        return features
    n = features.shape[0]
    if n < 16:
        return _feature_dropout(features, feature_dropout)
    if features.ndim == 2 and features.shape[0] >= 85 and features.shape[0] % 85 == 0:
        parent_n = features.shape[0] // 85
        idx = random.sample(range(parent_n), _sample_count(parent_n, max_inst, ratio))
        row_idx = _parent_row_index(idx, 85, device=features.device if features.is_cuda else None)
        return _feature_dropout(features[row_idx], feature_dropout)
    idx = random.sample(range(n), _sample_count(n, max_inst, ratio))
    return _feature_dropout(features[idx], feature_dropout)


def attach_coords(features, coords):
    if coords is None:
        return features
    if isinstance(features, dict):
        out = dict(features)
    else:
        out = {"patch": features}
    out["coords"] = coords
    return out


def first_coords(coords):
    if coords is None:
        return None
    if isinstance(coords, (list, tuple)):
        return coords[0] if coords else None
    return coords


def first_feature(features):
    if isinstance(features, (list, tuple)):
        return features[0] if features else features
    return features


def normalize_meta(meta):
    if isinstance(meta, (list, tuple)) and meta:
        meta = meta[0]
    if isinstance(meta, dict):
        return {
            "slide_id": str(meta.get("slide_id", "")),
            "sample_type": str(meta.get("sample_type", "")),
            "has_conch": meta.get("has_conch", ""),
        }
    return {"slide_id": str(meta), "sample_type": "", "has_conch": ""}


def split_meta(meta):
    info = normalize_meta(meta)
    return info["slide_id"], info["sample_type"]


def make_model(args: Args, device):
    model = MedMorphRouterMIL(
        patch_dim=args.patch_dim,
        num_classes=args.num_classes,
        backbone=args.backbone,
        evidence_mode=args.evidence_mode,
        asset_mode=args.asset_mode,
        scale_strategy=args.scale_strategy,
        summary=args.summary,
        dropout=args.dropout,
        evidence_temp=args.evidence_temp,
        text_weight=args.text_weight,
        residual_weight=args.residual_weight,
        eta_max=args.eta_max,
        residual_clamp=args.residual_clamp,
        null_strength=args.null_strength,
        topq=args.topq,
        aux_residual_weight=args.aux_residual_weight,
        visual_need_power=args.visual_need_power,
        visual_need_floor=args.visual_need_floor,
        error_aux_weight=args.error_aux_weight,
        cf_aux_weight=args.cf_aux_weight,
        lowrank_k=args.lowrank_k,
        spike_ratio=args.spike_ratio,
        router_mode=args.router_mode,
        gate_sparsity_weight=args.gate_sparsity_weight,
        easy_case_power=args.easy_case_power,
        hardcase_floor=args.hardcase_floor,
        domain_context=args.domain_context,
        domain_gate_bias=args.domain_gate_bias,
    )
    return model.to(device)


def make_optimizer(args: Args, model):
    name = args.optimizer.lower()
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    return torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)


def make_scheduler(args: Args, optimizer):
    if args.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    if args.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_epochs)
    return None


def expected_calibration_error(trues, probs_pos, n_bins=10) -> float:
    if len(probs_pos) == 0:
        return float("nan")
    trues = np.asarray(trues, dtype=float)
    probs_pos = np.asarray(probs_pos, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs_pos >= lo) & (probs_pos <= hi if i == n_bins - 1 else probs_pos < hi)
        if not np.any(mask):
            continue
        ece += float(mask.mean()) * abs(float(probs_pos[mask].mean()) - float(trues[mask].mean()))
    return ece


def compute_metrics(trues, preds, probs) -> Dict[str, float]:
    trues = np.asarray(trues)
    preds = np.asarray(preds)
    probs = np.asarray(probs)
    probs_pos = probs[:, 1] if len(probs) else np.asarray([])
    cm = confusion_matrix(trues, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    try:
        auc = roc_auc_score(trues, probs_pos)
    except Exception:
        auc = float("nan")
    try:
        auprc = average_precision_score(trues, probs_pos)
    except Exception:
        auprc = float("nan")
    correct = preds == trues
    confidence = np.maximum(probs_pos, 1.0 - probs_pos) if len(probs_pos) else np.asarray([])
    prob_pos_true = probs_pos[trues == 1] if len(probs_pos) else np.asarray([])
    prob_pos_neg = probs_pos[trues == 0] if len(probs_pos) else np.asarray([])
    pos_prob_mean = float(prob_pos_true.mean()) if len(prob_pos_true) else float("nan")
    neg_prob_mean = float(prob_pos_neg.mean()) if len(prob_pos_neg) else float("nan")
    return {
        "acc": accuracy_score(trues, preds),
        "auc": auc,
        "auprc": auprc,
        "bal_acc": 0.5 * ((tp / (tp + fn) if (tp + fn) else 0.0) + (tn / (tn + fp) if (tn + fp) else 0.0)),
        "mcc": matthews_corrcoef(trues, preds) if len(np.unique(trues)) > 1 and len(np.unique(preds)) > 1 else 0.0,
        "prec": precision_score(trues, preds, zero_division=0),
        "recall": recall_score(trues, preds, zero_division=0),
        "f1": f1_score(trues, preds, zero_division=0),
        "sens": tp / (tp + fn) if (tp + fn) else 0.0,
        "spec": tn / (tn + fp) if (tn + fp) else 0.0,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "prob_pos_mean": float(probs_pos.mean()) if len(probs_pos) else float("nan"),
        "prob_pos_std": float(probs_pos.std()) if len(probs_pos) else float("nan"),
        "pos_prob_mean": pos_prob_mean,
        "neg_prob_mean": neg_prob_mean,
        "prob_gap": pos_prob_mean - neg_prob_mean if np.isfinite(pos_prob_mean) and np.isfinite(neg_prob_mean) else float("nan"),
        "prob_margin_mean": float(np.abs(probs_pos - 0.5).mean() * 2.0) if len(probs_pos) else float("nan"),
        "confidence_mean": float(confidence.mean()) if len(confidence) else float("nan"),
        "confidence_correct_mean": float(confidence[correct].mean()) if len(confidence) and np.any(correct) else float("nan"),
        "confidence_wrong_mean": float(confidence[~correct].mean()) if len(confidence) and np.any(~correct) else float("nan"),
        "pred_pos_rate": float(preds.mean()) if len(preds) else float("nan"),
        "true_pos_rate": float(trues.mean()) if len(trues) else float("nan"),
        "pos_rate_gap": float(preds.mean() - trues.mean()) if len(preds) else float("nan"),
        "brier": float(np.mean((probs_pos - trues) ** 2)) if len(probs_pos) else float("nan"),
        "ece10": expected_calibration_error(trues, probs_pos, n_bins=10),
    }


def current_lr(optimizer):
    return optimizer.param_groups[0]["lr"] if optimizer.param_groups else float("nan")


def grad_norm(model):
    total = 0.0
    for p in model.parameters():
        if p.grad is None:
            continue
        total += float(p.grad.detach().data.norm(2).cpu()) ** 2
    return total ** 0.5


def _param_component(name):
    if name.startswith(("attention", "visual_fusion", "visual_classifier")):
        return "visual"
    if name.startswith(("sem_mlp", "delta_head", "v2_")):
        return "semantic_delta"
    if name.startswith(("gate_head", "temp_head", "kan_gate")):
        return "semantic_gate"
    if name.startswith(("scan_proj", "scan_gru", "scan_out")):
        return "scan"
    if name.startswith(("lowrank_basis", "lowrank_router")):
        return "lowrank"
    return "other"


def grad_norm_by_component(model):
    totals = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        comp = _param_component(name)
        totals[comp] = totals.get(comp, 0.0) + float(p.grad.detach().data.norm(2).cpu()) ** 2
    return {f"grad_{comp}": value ** 0.5 for comp, value in totals.items()}


def param_norm(model):
    total = 0.0
    for p in model.parameters():
        total += float(p.detach().data.norm(2).cpu()) ** 2
    return total ** 0.5


def loader_kwargs(num_workers, pin_memory=True, prefetch_factor=2):
    kwargs = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = prefetch_factor
    return kwargs


def train_epoch(args, model, loader, optimizer, loss_fn, device):
    model.train()
    losses, grad_norms, hits, total = [], [], 0, 0
    component_grad_rows = []
    for batch in tqdm(loader, desc="train", leave=False):
        optimizer.zero_grad()
        batch_loss = torch.tensor(0.0, device=device)
        batch_preds = []
        if args.load_in_workers:
            feature_items, coord_items, labels, _ = batch
        else:
            feat_paths, conch_paths, labels, _ = batch
            loaded_items = [
                load_feature_file(feat_path, conch_paths[i] if args.use_conch and conch_paths[i] else None)
                for i, feat_path in enumerate(feat_paths)
            ]
            feature_items = [item[0] for item in loaded_items]
            coord_items = [item[1] for item in loaded_items]
        batch_size_actual = len(feature_items)

        for i, features in enumerate(feature_items):
            coords = coord_items[i] if coord_items is not None else None
            features = attach_coords(features, coords)
            if args.roi_dropout:
                features = sample_instances(features, ratio=args.roi_dropout_ratio, feature_dropout=args.feature_dropout)
            features = to_device(features, device)
            label = labels[i : i + 1].to(device)
            logits, aux = model(features, label, inst_level=False)
            batch_loss = batch_loss + loss_fn(logits, label) + aux
            batch_preds.append(logits.argmax(dim=1).detach().cpu())
        loss = batch_loss / max(1, batch_size_actual)
        loss.backward()
        grad_norms.append(grad_norm(model))
        component_grad_rows.append(grad_norm_by_component(model))
        optimizer.step()
        pred = torch.cat(batch_preds)
        hits += int((pred == labels).sum().item())
        total += int(labels.numel())
        losses.append(float(loss.detach().cpu()))
    torch.cuda.empty_cache()
    gc.collect()
    out = {
        "loss": float(np.mean(losses)),
        "acc": hits / max(1, total),
        "grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
        "param_norm": param_norm(model),
        "lr": current_lr(optimizer),
    }
    if component_grad_rows:
        grad_keys = sorted({key for row in component_grad_rows for key in row})
        for key in grad_keys:
            out[key] = float(np.mean([row.get(key, 0.0) for row in component_grad_rows]))
    return out


def evaluate(args, model, loader, loss_fn, device, desc="val", return_diagnostics=False):
    model.eval()
    losses, preds, trues, probs, slide_ids, sample_types, has_conch_values = [], [], [], [], [], [], []
    diag_rows = []
    with torch.no_grad():
        for features, coords, label, sid in tqdm(loader, desc=desc, leave=False):
            features = first_feature(features)
            features = attach_coords(features, first_coords(coords))
            features = to_device(features, device)
            label = label.to(device) if isinstance(label, torch.Tensor) else torch.tensor([label], device=device)
            if label.ndim == 0:
                label = label.unsqueeze(0)
            logits, _ = model(features, label, inst_level=False)
            prob = torch.softmax(logits, dim=1)
            losses.append(float(loss_fn(logits, label).detach().cpu()))
            preds.append(int(logits.argmax(1).item()))
            trues.append(int(label.item()))
            probs.append(prob.detach().cpu().numpy()[0])
            meta_info = normalize_meta(sid)
            slide_id, sample_type = meta_info["slide_id"], meta_info["sample_type"]
            slide_ids.append(slide_id)
            sample_types.append(sample_type)
            has_conch_values.append(meta_info.get("has_conch", ""))
            if return_diagnostics:
                row = flatten_diagnostics(model.last_diagnostics)
                row.update({
                    "slide_id": slide_id,
                    "sample_type": sample_type,
                    "has_conch": meta_info.get("has_conch", ""),
                    "true": int(label.item()),
                    "pred": int(logits.argmax(1).item()),
                    "prob_pos": float(prob[0, 1].detach().cpu()),
                    "loss": float(loss_fn(logits, label).detach().cpu()),
                })
                diag_rows.append(row)
    metrics = compute_metrics(trues, preds, np.asarray(probs))
    metrics["loss"] = float(np.mean(losses)) if losses else float("nan")
    if return_diagnostics:
        return metrics, preds, trues, np.asarray(probs), slide_ids, sample_types, has_conch_values, diag_rows
    return metrics, preds, trues, np.asarray(probs), slide_ids, sample_types, has_conch_values


def flatten_diagnostics(diag, prefix=""):
    rows = {}
    if not isinstance(diag, dict):
        return rows
    for key, value in diag.items():
        name = f"{prefix}{key}" if not prefix else f"{prefix}.{key}"
        if isinstance(value, dict):
            rows.update(flatten_diagnostics(value, name))
        elif isinstance(value, (int, float, np.integer, np.floating)):
            rows[name] = float(value)
    return rows


def append_csv(path, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    if os.path.exists(path):
        df.to_csv(path, mode="a", index=False, header=False)
    else:
        df.to_csv(path, index=False)


def save_epoch_predictions(save_dir, fold, epoch, split, preds, trues, probs, slide_ids, sample_types=None, has_conch_values=None):
    if probs is None or len(probs) == 0:
        return
    rows = []
    sample_types = sample_types or [""] * len(slide_ids)
    has_conch_values = has_conch_values or [""] * len(slide_ids)
    for sid, sample_type, has_conch, true, pred, prob in zip(slide_ids, sample_types, has_conch_values, trues, preds, probs):
        p = float(np.clip(prob[1], 1e-6, 1.0 - 1e-6))
        true_i = int(true)
        rows.append({
            "fold": fold,
            "epoch": epoch,
            "split": split,
            "slide_id": sid,
            "sample_type": sample_type,
            "has_conch": has_conch,
            "true": true_i,
            "pred": int(pred),
            "prob_pos": p,
            "prob_margin": abs(p - 0.5) * 2.0,
            "slide_bce": float(-(true_i * np.log(p) + (1 - true_i) * np.log(1.0 - p))),
        })
    append_csv(os.path.join(save_dir, f"fold{fold}_{split}_epoch_predictions.csv"), rows)


def convergence_row(fold, epoch, train_m, val_m, diag_m, history_rows, best_value, wait, improved, save_metric, window=5):
    prev = history_rows[-1] if history_rows else {}
    cur_metric = val_m.get(save_metric, float("nan"))
    prev_metric = prev.get(f"val_{save_metric}", float("nan"))
    prev_train_loss = prev.get("train_loss", float("nan"))
    prev_val_loss = prev.get("val_loss", float("nan"))
    row = {
        "fold": fold,
        "epoch": epoch,
        "save_metric": save_metric,
        "current_metric": cur_metric,
        "best_selected_metric": best_value,
        "improved_selected_metric": float(bool(improved)),
        "plateau_epochs": wait,
        "train_loss": train_m.get("loss", float("nan")),
        "val_loss": val_m.get("loss", float("nan")),
        "train_acc": train_m.get("acc", float("nan")),
        "val_acc": val_m.get("acc", float("nan")),
        "val_auc": val_m.get("auc", float("nan")),
        "val_brier": val_m.get("brier", float("nan")),
        "val_prob_pos_mean": val_m.get("prob_pos_mean", float("nan")),
        "val_prob_pos_std": val_m.get("prob_pos_std", float("nan")),
        "val_pred_pos_rate": val_m.get("pred_pos_rate", float("nan")),
        "lr": train_m.get("lr", float("nan")),
        "grad_norm": train_m.get("grad_norm", float("nan")),
        "param_norm": train_m.get("param_norm", float("nan")),
    }
    row["train_loss_delta"] = prev_train_loss - row["train_loss"] if np.isfinite(prev_train_loss) else float("nan")
    row["val_loss_delta"] = prev_val_loss - row["val_loss"] if np.isfinite(prev_val_loss) else float("nan")
    row["val_metric_delta"] = cur_metric - prev_metric if np.isfinite(prev_metric) else float("nan")
    row["generalization_loss_gap"] = row["val_loss"] - row["train_loss"]
    row["generalization_acc_gap"] = row["train_acc"] - row["val_acc"]
    row["grad_to_param_ratio"] = row["grad_norm"] / max(row["param_norm"], 1e-12) if np.isfinite(row["param_norm"]) else float("nan")
    recent = history_rows[-max(1, int(window)):] + [{
        "train_loss": row["train_loss"],
        "val_loss": row["val_loss"],
        f"val_{save_metric}": cur_metric,
    }]
    recent_metrics = [x.get(f"val_{save_metric}", float("nan")) for x in recent]
    recent_train_losses = [x.get("train_loss", float("nan")) for x in recent]
    recent_val_losses = [x.get("val_loss", float("nan")) for x in recent]
    recent_metrics = [x for x in recent_metrics if np.isfinite(x)]
    recent_train_losses = [x for x in recent_train_losses if np.isfinite(x)]
    recent_val_losses = [x for x in recent_val_losses if np.isfinite(x)]
    row["recent_metric_span"] = float(max(recent_metrics) - min(recent_metrics)) if recent_metrics else float("nan")
    row["recent_train_loss_drop"] = float(recent_train_losses[0] - recent_train_losses[-1]) if len(recent_train_losses) >= 2 else float("nan")
    row["recent_val_loss_drop"] = float(recent_val_losses[0] - recent_val_losses[-1]) if len(recent_val_losses) >= 2 else float("nan")
    row["plateau_risk"] = float(
        wait >= max(2, int(window) // 2)
        and np.isfinite(row["recent_metric_span"])
        and row["recent_metric_span"] < 0.005
    )
    row["overfit_risk"] = float(
        np.isfinite(row["recent_train_loss_drop"])
        and np.isfinite(row["recent_val_loss_drop"])
        and row["recent_train_loss_drop"] > 0.01
        and row["recent_val_loss_drop"] < 0.0
    )
    for key, value in train_m.items():
        if key.startswith("grad_") and key != "grad_norm":
            row[f"train_{key}"] = value
    keep_diag = [
        "diag_semantic.q_slide_mean",
        "diag_semantic.final_gate_mean",
        "diag_semantic.need_gate_mean",
        "diag_semantic.visual_uncertainty_mean",
        "diag_semantic.effective_delta_abs_mean_mean",
        "diag_semantic.anchor_reliability_mean_mean",
        "diag_semantic.semantic_quality_mean",
        "diag_semantic.event_quality_mean",
        "diag_semantic.semantic_margin_mean",
        "diag_semantic.scale_sign_consistency_mean",
        "diag_semantic.event_spike_mean",
        "diag_semantic.easy_protection_mean",
        "diag_semantic.mean_null_mass_mean",
        "diag_semantic.wavelet_abs_mean",
        "diag_semantic.prototype_top_mean",
        "diag_semantic.lowrank_score_mean",
        "diag_semantic.scan_abs_mean",
    ]
    for key in keep_diag:
        if key in diag_m:
            row[key] = diag_m[key]
    return row


def collect_diagnostics(args, model, loader, loss_fn, device, save_dir, fold, epoch, split="val"):
    if not args.diagnostics:
        return {}
    if args.diagnostic_interval <= 0 or epoch % args.diagnostic_interval != 0:
        return {}

    model.eval()
    rows = []
    with torch.no_grad():
        for idx, (features, coords, label, sid) in enumerate(loader):
            if idx >= args.diagnostic_max_slides:
                break
            features = first_feature(features)
            features = attach_coords(features, first_coords(coords))
            features = to_device(features, device)
            label = label.to(device) if isinstance(label, torch.Tensor) else torch.tensor([label], device=device)
            if label.ndim == 0:
                label = label.unsqueeze(0)
            logits, _ = model(features, label, inst_level=False)
            prob = torch.softmax(logits, dim=1)
            row = {
                "fold": fold,
                "epoch": epoch,
                "split": split,
                "slide_id": normalize_meta(sid)["slide_id"],
                "sample_type": normalize_meta(sid)["sample_type"],
                "has_conch": normalize_meta(sid).get("has_conch", ""),
                "true": int(label.item()),
                "pred": int(logits.argmax(1).item()),
                "prob_pos": float(prob[0, 1].detach().cpu()),
                "loss": float(loss_fn(logits, label).detach().cpu()),
            }
            row.update(flatten_diagnostics(model.last_diagnostics))
            rows.append(row)

    if not rows:
        return {}

    detail_path = os.path.join(save_dir, f"fold{fold}_diagnostic_slides.csv")
    detail_df = pd.DataFrame(rows)
    if os.path.exists(detail_path):
        detail_df.to_csv(detail_path, mode="a", index=False, header=False)
    else:
        detail_df.to_csv(detail_path, index=False)

    numeric = detail_df.select_dtypes(include=[np.number])
    summary = {f"diag_{col}_mean": float(numeric[col].mean()) for col in numeric.columns if col not in ("fold", "epoch")}
    summary.update({f"diag_{col}_std": float(numeric[col].std(ddof=0)) for col in numeric.columns if col not in ("fold", "epoch")})
    summary["diag_num_slides"] = len(detail_df)
    summary_row = {"fold": fold, "epoch": epoch, "split": split, **summary}
    append_csv(os.path.join(save_dir, f"fold{fold}_diagnostic_summary.csv"), [summary_row])
    return summary


def sort_ckpts(items, metric, higher):
    def value(x):
        v = x[metric]
        if isinstance(v, float) and np.isnan(v):
            return -float("inf") if higher else float("inf")
        return v

    return sorted(items, key=value, reverse=higher)


def update_topk(save_dir, fold, topk, metric, higher, epoch, model, value, items):
    if epoch < 0:
        return items
    should_save = len(items) < topk
    if not should_save:
        worst = items[-1][metric]
        should_save = value > worst if higher else value < worst
    if not should_save:
        return items
    ckpt = os.path.join(save_dir, f"fold{fold}_epoch{epoch}_{metric}{value:.4f}.pth")
    torch.save(model.state_dict(), ckpt)
    items.append({"epoch": epoch, metric: value, "checkpoint": os.path.basename(ckpt), "path": ckpt})
    items = sort_ckpts(items, metric, higher)
    while len(items) > topk:
        removed = items.pop()
        if os.path.exists(removed["path"]):
            os.remove(removed["path"])
    pd.DataFrame([{k: v for k, v in x.items() if k != "path"} for x in items]).to_csv(
        os.path.join(save_dir, f"fold{fold}_top{topk}_checkpoints.csv"), index=False
    )
    return items


def load_splits(args):
    train_ids, train_labels = np.load(args.train_split, allow_pickle=True)
    val_ids, val_labels = np.load(args.val_split, allow_pickle=True)
    test_ids, test_labels = np.load(args.test_split, allow_pickle=True)
    return (train_ids, train_labels), (val_ids, val_labels), (test_ids, test_labels)


def dataset_loading_audit(dataset, split: str):
    rows = []
    for item in getattr(dataset, "rows", []):
        if len(item) == 6:
            _sid, label, _feat_path, _conch_path, sample_type, has_conch = item
        else:
            _sid, label, _feat_path, _conch_path, sample_type = item
            has_conch = False
        rows.append({
            "split": split,
            "sample_type": sample_type or "Unknown",
            "label": int(label),
            "has_conch": int(bool(has_conch)),
        })
    if not rows:
        return []
    df = pd.DataFrame(rows)
    grouped = (
        df.groupby(["split", "sample_type", "label", "has_conch"], dropna=False)
        .size()
        .reset_index(name="n_slides")
        .sort_values(["split", "sample_type", "label", "has_conch"])
    )
    return grouped.to_dict("records")


def add_subgroup_metrics(test_m, slide_df):
    if "sample_type" not in slide_df.columns:
        return test_m
    out = dict(test_m)
    subgroup_aucs = {}
    for sample_type, group in slide_df.groupby("sample_type", dropna=False):
        sample_type = str(sample_type or "Unknown")
        if group.empty:
            continue
        probs = np.stack([1.0 - group["prob"].to_numpy(float), group["prob"].to_numpy(float)], axis=1)
        metrics = compute_metrics(group["true"].to_numpy(int), group["pred"].to_numpy(int), probs)
        clean = "".join(ch if ch.isalnum() else "_" for ch in sample_type)
        for key, value in metrics.items():
            out[f"{clean}_{key}"] = value
        subgroup_aucs[clean] = metrics.get("auc", float("nan"))
    for a in ("FFPE", "Frozen", "Other", "Frozen_Other"):
        for b in ("Other", "Frozen", "Frozen_Other"):
            if a in subgroup_aucs and b in subgroup_aucs and a != b:
                va, vb = subgroup_aucs[a], subgroup_aucs[b]
                if np.isfinite(va) and np.isfinite(vb):
                    out[f"prep_auc_gap_abs_{a}_vs_{b}"] = abs(va - vb)
    if "FFPE" in subgroup_aucs:
        non_ffpe = [v for k, v in subgroup_aucs.items() if k != "FFPE" and np.isfinite(v)]
        if non_ffpe and np.isfinite(subgroup_aucs["FFPE"]):
            out["prep_auc_gap_abs_FFPE_vs_nonFFPE"] = abs(subgroup_aucs["FFPE"] - float(np.mean(non_ffpe)))
    return out


def run_fold(config_path: str, fold: int, device, rerun_completed: bool = False):
    if not rerun_completed:
        existing_metrics = completed_fold_metrics(config_path, fold)
        if existing_metrics is not None:
            print(f"skip completed fold={fold}: found fold{fold}_test_metrics.csv")
            return existing_metrics

    args = parse_config(config_path, fold)
    seed_everything(args.seed + fold)
    (train_ids, train_labels), (val_ids, val_labels), (test_ids, test_labels) = load_splits(args)

    train_set = WsiPathDataset(
        train_ids,
        train_labels,
        args.data_root_dir,
        args.conch_dir,
        fold,
        "train",
        args.use_conch,
        require_conch=args.require_conch,
        return_paths=not args.load_in_workers,
    )
    val_set = WsiPathDataset(
        val_ids,
        val_labels,
        args.data_root_dir,
        args.conch_dir,
        fold,
        "val",
        args.use_conch,
        require_conch=args.require_conch,
    )
    test_set = WsiPathDataset(
        test_ids,
        test_labels,
        args.data_root_dir,
        args.conch_dir,
        fold,
        "test",
        args.use_conch,
        require_conch=args.require_conch,
    )

    train_y = [train_set.get_label(i) for i in range(len(train_set))]
    pos = sum(train_y)
    neg = len(train_y) - pos
    if args.weighted_sample and pos > 0 and neg > 0:
        weights = [1.0 / pos if y == 1 else 1.0 / neg for y in train_y]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        train_loader = DataLoader(
            train_set,
            batch_size=args.batch_size,
            sampler=sampler,
            collate_fn=feature_collate if args.load_in_workers else path_collate,
            **loader_kwargs(args.train_num_workers, args.pin_memory, args.prefetch_factor),
        )
    else:
        train_loader = DataLoader(
            train_set,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=feature_collate if args.load_in_workers else path_collate,
            **loader_kwargs(args.train_num_workers, args.pin_memory, args.prefetch_factor),
        )
    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        collate_fn=feature_collate,
        **loader_kwargs(args.eval_num_workers, args.pin_memory, args.prefetch_factor),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=1,
        shuffle=False,
        collate_fn=feature_collate,
        **loader_kwargs(args.eval_num_workers, args.pin_memory, args.prefetch_factor),
    )

    model = make_model(args, device)
    if args.weighted_loss and pos > 0 and neg > 0:
        w = torch.tensor([1.0 / neg, 1.0 / pos], device=device)
        loss_fn = nn.CrossEntropyLoss(weight=w / w.sum())
    else:
        loss_fn = nn.CrossEntropyLoss()
    optimizer = make_optimizer(args, model)
    scheduler = make_scheduler(args, optimizer)

    save_dir = os.path.join(args.results_dir, args.task, f"fold{fold}")
    os.makedirs(save_dir, exist_ok=True)
    pd.Series(vars(args)).to_json(os.path.join(save_dir, "args.json"), indent=2)
    loading_audit = []
    loading_audit.extend(dataset_loading_audit(train_set, "train"))
    loading_audit.extend(dataset_loading_audit(val_set, "val"))
    loading_audit.extend(dataset_loading_audit(test_set, "test"))
    if loading_audit:
        pd.DataFrame(loading_audit).to_csv(os.path.join(save_dir, f"fold{fold}_data_loading_audit.csv"), index=False)

    higher = args.save_metric != "loss"
    best = -float("inf") if higher else float("inf")
    wait = 0
    top_items: List[Dict] = []
    rows = []
    history_path = os.path.join(save_dir, f"fold{fold}_history.csv")

    if args.stage in ("train", "train-test"):
        for epoch in range(args.max_epochs):
            train_m = train_epoch(args, model, train_loader, optimizer, loss_fn, device)
            val_m, val_preds, val_trues, val_prob, val_slide_ids, val_sample_types, val_has_conch = evaluate(
                args, model, val_loader, loss_fn, device, desc="val"
            )
            if args.track_val_predictions and args.track_val_predictions_interval > 0 and epoch % args.track_val_predictions_interval == 0:
                save_epoch_predictions(
                    save_dir,
                    fold,
                    epoch,
                    "val",
                    val_preds,
                    val_trues,
                    val_prob,
                    val_slide_ids,
                    val_sample_types,
                    val_has_conch,
                )
            diag_m = collect_diagnostics(args, model, val_loader, loss_fn, device, save_dir, fold, epoch, split="val")
            cur = val_m[args.save_metric]
            history_row = {
                "epoch": epoch,
                **{f"train_{k}": v for k, v in train_m.items()},
                **{f"val_{k}": v for k, v in val_m.items()},
                **diag_m,
            }
            print(
                f"fold={fold} epoch={epoch} train_loss={train_m['loss']:.4f} "
                f"val_{args.save_metric}={cur:.4f} val_auc={val_m['auc']:.4f}"
            )
            improved = False
            if epoch >= args.min_epochs:
                top_items = update_topk(save_dir, fold, args.top_k_checkpoints, args.save_metric, higher, epoch, model, cur, top_items)
                improved = cur > best if higher else cur < best
                if improved:
                    best = cur
                    wait = 0
                else:
                    wait += 1
                if wait >= args.patience:
                    print(f"early stop at epoch {epoch}")
                    if args.save_convergence_trace:
                        conv = convergence_row(
                            fold, epoch, train_m, val_m, diag_m, rows, best, wait, improved, args.save_metric, args.convergence_window
                        )
                        append_csv(os.path.join(save_dir, f"fold{fold}_convergence_trace.csv"), [conv])
                    rows.append(history_row)
                    pd.DataFrame(rows).to_csv(history_path, index=False)
                    break
            if args.save_convergence_trace:
                conv = convergence_row(
                    fold, epoch, train_m, val_m, diag_m, rows, best, wait, improved, args.save_metric, args.convergence_window
                )
                append_csv(os.path.join(save_dir, f"fold{fold}_convergence_trace.csv"), [conv])
            rows.append(history_row)
            pd.DataFrame(rows).to_csv(history_path, index=False)
            if scheduler:
                scheduler.step(val_m["loss"]) if args.scheduler == "plateau" else scheduler.step()
        pd.DataFrame(rows).to_csv(history_path, index=False)

    manifest = os.path.join(save_dir, f"fold{fold}_top{args.top_k_checkpoints}_checkpoints.csv")
    if os.path.exists(manifest):
        ckpt_df = pd.read_csv(manifest)
        ckpt_path = os.path.join(save_dir, ckpt_df.iloc[0]["checkpoint"])
    else:
        ckpts = sorted([x for x in os.listdir(save_dir) if x.endswith(".pth")])
        if not ckpts:
            raise FileNotFoundError(f"No checkpoint found in {save_dir}")
        ckpt_path = os.path.join(save_dir, ckpts[-1])

    if args.stage in ("test", "train-test"):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        eval_out = evaluate(args, model, test_loader, loss_fn, device, desc="test", return_diagnostics=args.save_test_diagnostics)
        if args.save_test_diagnostics:
            test_m, preds, trues, prob, slide_ids, sample_types, has_conch_values, diag_rows = eval_out
        else:
            test_m, preds, trues, prob, slide_ids, sample_types, has_conch_values = eval_out
            diag_rows = []
        prob_pos = prob[:, 1]
        slide_df = pd.DataFrame({
            "slide_id": slide_ids,
            "sample_type": sample_types,
            "has_conch": has_conch_values,
            "true": trues,
            "prob": prob_pos,
            "pred": preds,
            "correct": (np.asarray(preds) == np.asarray(trues)).astype(int),
            "prob_margin": np.abs(prob_pos - 0.5) * 2.0,
            "slide_brier": (prob_pos - np.asarray(trues)) ** 2,
        })
        if diag_rows:
            diag_df = pd.DataFrame(diag_rows)
            merge_cols = ["slide_id", "sample_type", "true", "pred"] if "sample_type" in diag_df.columns else ["slide_id", "true", "pred"]
            slide_df = slide_df.merge(diag_df, on=merge_cols, how="left", suffixes=("", "_diag"))
        test_m = add_subgroup_metrics(test_m, slide_df)
        pd.DataFrame([{f"test_{k}": v for k, v in test_m.items()}]).to_csv(os.path.join(save_dir, f"fold{fold}_test_metrics.csv"), index=False)
        slide_df.to_csv(os.path.join(save_dir, f"fold{fold}_test_slides.csv"), index=False)
        return test_m
    return {}


def completed_fold_metrics(config_path: str, fold: int):
    args = parse_config(config_path, fold)
    save_dir = os.path.join(args.results_dir, args.task, f"fold{fold}")
    metrics_path = os.path.join(save_dir, f"fold{fold}_test_metrics.csv")
    if not os.path.exists(metrics_path):
        return None
    df = pd.read_csv(metrics_path)
    if df.empty:
        return None
    row = df.iloc[0].to_dict()
    metrics = {}
    for key, value in row.items():
        metrics[key[5:] if key.startswith("test_") else key] = value
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--folds", default="0,1,2,3,4", help="comma-separated folds or 'all'")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rerun-completed-folds", action="store_true", help="Retrain folds even if fold*_test_metrics.csv already exists.")
    args = parser.parse_args()
    folds = list(range(5)) if args.folds == "all" else [int(x) for x in args.folds.split(",") if x.strip()]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    all_rows = []
    for fold in folds:
        metrics = run_fold(args.config, fold, device, rerun_completed=args.rerun_completed_folds)
        if metrics:
            all_rows.append({"fold": fold, **metrics})
    if all_rows:
        first_args = parse_config(args.config, folds[0])
        out = os.path.join(first_args.results_dir, first_args.task, "summary.csv")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        pd.DataFrame(all_rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
