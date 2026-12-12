from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, fbeta_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from .model import (GraphBranch, IntegrationModel, LevelTrendDilatedTCN, LocalizationResidualMLP,
                   ResidualPNABackbone, degree_histogram)
from .data import DatasetBundle, load_inputs
from .features import monte_carlo_diffusion

def set_seed(seed: int) -> None:
    """尽可能固定 Python、NumPy和 PyTorch随机性。"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except (AttributeError, RuntimeError):
        pass


def positive_weight(labels: np.ndarray, train_idx: np.ndarray) -> float:
    train_labels = labels[train_idx]
    positives = float(train_labels.sum())
    negatives = float(len(train_labels) - positives)
    if positives == 0:
        raise ValueError("训练集没有正样本。")
    return negatives / positives


def select_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    mode: str = "max_f1",
    beta: float = 1.0,
) -> Tuple[float, float]:
    """根据验证集选择阈值。

    mode:
      - ``max_f1``: 最大 F1（默认，协议主口径）
      - ``fbeta``: 最大 F-beta（beta<1 更偏 Precision，可压 Recall）
      - ``max_f1_precision_ge_recall``: 在 Precision≥Recall 约束下最大 F1；
        若无可行阈值则回退到 max_f1
    """
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    best_threshold, best_score = 0.5, -1.0
    constrained_best = (-1.0, -1.0)  # (f1, threshold) under P>=R
    for threshold in np.arange(0.05, 0.951, 0.01):
        pred = (probabilities >= threshold).astype(np.int64)
        prec = precision_score(y_true, pred, zero_division=0)
        rec = recall_score(y_true, pred, zero_division=0)
        if mode == "fbeta":
            score = fbeta_score(y_true, pred, beta=beta, zero_division=0)
        else:
            score = f1_score(y_true, pred, zero_division=0)
        if score > best_score:
            best_threshold, best_score = float(threshold), float(score)
        if mode == "max_f1_precision_ge_recall" and prec >= rec and score > constrained_best[0]:
            constrained_best = (float(score), float(threshold))
    if mode == "max_f1_precision_ge_recall" and constrained_best[0] >= 0:
        return constrained_best[1], constrained_best[0]
    return best_threshold, best_score


def classification_metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> Dict[str, float]:
    predictions = (probabilities >= threshold).astype(np.int64)
    metrics = {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1": f1_score(y_true, predictions, zero_division=0),
        "AUC": roc_auc_score(y_true, probabilities),
        "AUPR": average_precision_score(y_true, probabilities),
    }
    if not all(np.isfinite(value) for value in metrics.values()):
        raise FloatingPointError("评价指标出现非有限值。")
    return {key: float(value) for key, value in metrics.items()}

def clone_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def batched_probabilities(
    model: nn.Module, x: torch.Tensor, device: torch.device, batch_size: int = 256
) -> np.ndarray:
    model.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            logits = model(x[start:start + batch_size].to(device))
            parts.append(torch.sigmoid(logits).cpu())
    result = torch.cat(parts).numpy().reshape(-1)
    if not np.isfinite(result).all():
        raise FloatingPointError("表格分支概率出现非有限值")
    return result


def train_tabular(
    model: nn.Module,
    x: torch.Tensor,
    labels: np.ndarray,
    split: Tuple[np.ndarray, np.ndarray, np.ndarray],
    device: torch.device,
    seed: int,
    epochs: int,
    patience: int,
) -> Tuple[nn.Module, np.ndarray, Dict[str, float]]:
    train_idx, val_idx, _ = split
    set_seed(seed)
    model = model.to(device)
    loader = DataLoader(
        TensorDataset(x[train_idx], torch.tensor(labels[train_idx], dtype=torch.float32)),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([positive_weight(labels, train_idx)], device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_auc, best_state, stale, epochs_ran = -np.inf, None, 0, 0
    for epoch in range(epochs):
        epochs_ran = epoch + 1
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x.to(device)), batch_y.view(-1, 1).to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("表格分支loss出现非有限值")
            loss.backward()
            optimizer.step()
        probabilities = batched_probabilities(model, x, device)
        val_auc = roc_auc_score(labels[val_idx], probabilities[val_idx])
        if val_auc > best_auc + 1e-8:
            best_auc, best_state, stale = float(val_auc), clone_state(model), 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("表格分支未产生验证检查点")
    model.load_state_dict(best_state)
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(x), 256):
            _, embedding = model(
                x[start:start + 256].to(device), return_features=True
            )
            chunks.append(embedding.cpu())
    embeddings = torch.cat(chunks).numpy().astype(np.float32)
    return model, embeddings, {"val_auc": best_auc, "epochs_ran": epochs_ran}


def graph_probabilities(
    model: nn.Module, x: torch.Tensor, edge_index: torch.Tensor
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        result = torch.sigmoid(model(x, edge_index)).cpu().numpy().reshape(-1)
    if not np.isfinite(result).all():
        raise FloatingPointError("图分支概率出现非有限值")
    return result


def train_graph(
    raw_features: np.ndarray,
    data: DatasetBundle,
    device: torch.device,
    seed: int,
    epochs: int,
    patience: int,
) -> Tuple[nn.Module, np.ndarray, Dict[str, float], Dict[str, float]]:
    train_idx, val_idx, _ = data.split
    scaler = StandardScaler().fit(raw_features[train_idx])
    scaled = scaler.transform(raw_features).astype(np.float32)
    x = torch.tensor(scaled, dtype=torch.float32, device=device)
    edge_index = torch.tensor(data.edge_index, dtype=torch.long, device=device)
    set_seed(seed)
    histogram = degree_histogram(data.edge_index, len(data.labels))
    backbone = ResidualPNABackbone(raw_features.shape[1], histogram, dropout=0.2)
    model = GraphBranch(backbone).to(device)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([positive_weight(data.labels, train_idx)], device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_t = torch.tensor(train_idx, dtype=torch.long, device=device)
    labels_t = torch.tensor(data.labels, dtype=torch.float32, device=device).view(-1, 1)
    best_auc, best_state, stale, epochs_ran = -np.inf, None, 0, 0
    for epoch in range(epochs):
        epochs_ran = epoch + 1
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(x, edge_index)[train_t], labels_t[train_t])
        if not torch.isfinite(loss):
            raise FloatingPointError("图分支loss出现非有限值")
        loss.backward()
        optimizer.step()
        probabilities = graph_probabilities(model, x, edge_index)
        val_auc = roc_auc_score(data.labels[val_idx], probabilities[val_idx])
        if val_auc > best_auc + 1e-8:
            best_auc, best_state, stale = float(val_auc), clone_state(model), 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("图分支未产生验证检查点")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        embedding = model.backbone(x, edge_index).cpu().numpy().astype(np.float32)
    scaler_diag = {
        "train_scaled_abs_mean_max": float(np.abs(scaled[train_idx].mean(axis=0)).max()),
        "scaler_fit_node_count": int(len(train_idx)),
    }
    return model, embedding, {"val_auc": best_auc, "epochs_ran": epochs_ran}, scaler_diag


def fusion_probabilities(
    model: nn.Module, features: torch.Tensor, device: torch.device
) -> np.ndarray:
    model.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(features), 256):
            parts.append(torch.sigmoid(model(features[start:start + 256].to(device))).cpu())
    result = torch.cat(parts).numpy().reshape(-1)
    if not np.isfinite(result).all():
        raise FloatingPointError("融合概率出现非有限值")
    return result


def train_fusion(
    raw_features: np.ndarray,
    labels: np.ndarray,
    split: Tuple[np.ndarray, np.ndarray, np.ndarray],
    device: torch.device,
    seed: int,
    epochs: int,
    patience: int,
) -> Tuple[nn.Module, np.ndarray, Dict[str, float], Dict[str, float]]:
    train_idx, val_idx, test_idx = split
    scaler = StandardScaler().fit(raw_features[train_idx])
    scaled = scaler.transform(raw_features).astype(np.float32)
    features = torch.tensor(scaled, dtype=torch.float32)
    set_seed(seed)
    hidden = [128, 128, 256, 256, 512, 512, 1024, 1024, 512, 512, 256, 256, 128, 128]
    model = IntegrationModel(hidden, raw_features.shape[1], 0.5).to(device)
    loader = DataLoader(
        TensorDataset(features[train_idx], torch.tensor(labels[train_idx], dtype=torch.float32)),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([positive_weight(labels, train_idx)], device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    best_auc, best_state, stale, epochs_ran = -np.inf, None, 0, 0
    for epoch in range(epochs):
        epochs_ran = epoch + 1
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x.to(device)), batch_y.view(-1, 1).to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("融合loss出现非有限值")
            loss.backward()
            optimizer.step()
        probabilities = fusion_probabilities(model, features, device)
        val_auc = roc_auc_score(labels[val_idx], probabilities[val_idx])
        if val_auc > best_auc + 1e-8:
            best_auc, best_state, stale = float(val_auc), clone_state(model), 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("融合层未产生验证检查点")
    model.load_state_dict(best_state)
    probabilities = fusion_probabilities(model, features, device)
    threshold, validation_f1 = select_threshold(labels[val_idx], probabilities[val_idx])
    metrics = classification_metrics(labels[test_idx], probabilities[test_idx], threshold)
    metrics.update({
        "threshold": threshold,
        "validation_threshold_f1": validation_f1,
        "fusion_val_auc": best_auc,
        "epochs_ran": epochs_ran,
    })
    scaler_diag = {
        "train_scaled_abs_mean_max": float(np.abs(scaled[train_idx].mean(axis=0)).max()),
        "scaler_fit_node_count": int(len(train_idx)),
    }
    return model, probabilities, metrics, scaler_diag

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--network", choices=["DIP", "Krogan", "BioGRID"], required=True)
    parser.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--seed", type=int, choices=range(42, 47), required=True)
    parser.add_argument("--data", default="inputs")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    cfg = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text(encoding="utf-8"))
    device = torch.device(args.device)
    data = load_inputs(args.data, args.network, args.fold, cfg["split_seed"], cfg["validation_split_seeds"])
    set_seed(args.seed)
    gene_model, loc_model = LevelTrendDilatedTCN(), LocalizationResidualMLP()
    train_args = (data.labels, data.split, device, args.seed, cfg["branch_epochs"], cfg["patience"])
    _, ge, _ = train_tabular(gene_model, torch.tensor(data.gene), *train_args)
    _, loc, _ = train_tabular(loc_model, torch.tensor(data.localization), *train_args)
    src, dst = data.edge_index
    n = len(data.labels)
    returns = monte_carlo_diffusion(n, src, dst, cfg["walk_steps"], cfg["walkers"], cfg["walk_seed"])
    degree = np.bincount(src, minlength=n).astype(np.float32)[:, None]
    features = np.concatenate((degree, returns), axis=1)
    _, graph, _, _ = train_graph(features, data, device, args.seed, cfg["branch_epochs"], cfg["patience"])
    fused = np.concatenate([ge, loc, graph], axis=1)
    _, _, metrics, _ = train_fusion(fused, data.labels, data.split, device, args.seed, cfg["fusion_epochs"], cfg["patience"])
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
