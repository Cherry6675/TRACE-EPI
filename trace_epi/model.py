import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from torch_geometric.nn import PNAConv

def degree_histogram(edge_index: np.ndarray, node_count: int) -> torch.Tensor:
    incoming = np.bincount(edge_index[1], minlength=node_count)
    return torch.bincount(torch.tensor(incoming, dtype=torch.long))


class ResidualPNABackbone(nn.Module):
    """两层、64隐藏维、128输出的轻量PNA拓扑编码器。"""

    def __init__(self, input_dim: int, degree_hist: torch.Tensor, dropout: float = 0.2):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, 64)
        kwargs = dict(
            in_channels=64,
            out_channels=64,
            aggregators=["mean", "min", "max", "std"],
            scalers=["identity", "amplification", "attenuation"],
            deg=degree_hist,
            towers=1,
            pre_layers=1,
            post_layers=1,
            divide_input=False,
        )
        self.conv1 = PNAConv(**kwargs)
        self.conv2 = PNAConv(**kwargs)
        self.norm1 = nn.LayerNorm(64)
        self.norm2 = nn.LayerNorm(64)
        self.output_projection = nn.Linear(64, 128)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.input_projection(x))
        update = self.dropout(F.gelu(self.conv1(h, edge_index)))
        h = self.norm1(h + update)
        update = self.dropout(F.gelu(self.conv2(h, edge_index)))
        h = self.norm2(h + update)
        return self.output_projection(h)


class DilatedTemporalBlock(nn.Module):
    """保持时间长度不变的轻量扩张残差卷积块。"""

    def __init__(self, channels: int, dilation: int, dropout: float):
        super().__init__()
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size=3, padding=dilation, dilation=dilation
        )
        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size=3, padding=dilation, dilation=dilation
        )
        self.norm1 = nn.GroupNorm(4, channels)
        self.norm2 = nn.GroupNorm(4, channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = self.dropout(F.gelu(self.norm1(self.conv1(x))))
        update = self.dropout(self.norm2(self.conv2(update)))
        return F.gelu(x + update)


class LevelTrendDilatedTCN(nn.Module):
    """以扩张卷积建模短、中、长期表达模式，不使用任何循环层或注意力。"""

    def __init__(self, channels: int = 32, output_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, channels, kernel_size=3, padding=1),
            nn.GroupNorm(4, channels),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            DilatedTemporalBlock(channels, dilation=1, dropout=dropout),
            DilatedTemporalBlock(channels, dilation=2, dropout=dropout),
            DilatedTemporalBlock(channels, dilation=4, dropout=dropout),
        ])
        self.projection = nn.Sequential(
            nn.Linear(channels * 2, output_dim),
            nn.LayerNorm(output_dim),
        )
        self.classifier = nn.Linear(output_dim, 1)

    @staticmethod
    def level_trend(x: torch.Tensor) -> torch.Tensor:
        difference = torch.zeros_like(x)
        difference[:, 1:] = x[:, 1:] - x[:, :-1]
        return torch.stack([x, difference], dim=1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.stem(self.level_trend(x))
        for block in self.blocks:
            hidden = block(hidden)
        pooled = torch.cat([hidden.mean(dim=2), hidden.amax(dim=2)], dim=1)
        return self.projection(pooled)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.encode(x)
        logits = self.classifier(features)
        return (logits, features) if return_features else logits


class LocalizationResidualMLP(nn.Module):
    """删除伪单token注意力，仅保留一次透明的残差非线性校准。"""

    def __init__(self, label_count: int = 1024, output_dim: int = 256, dropout: float = 0.25):
        super().__init__()
        self.input_projection = nn.Sequential(
            nn.Linear(label_count, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
        )
        self.refinement = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
        )
        self.output_norm = nn.LayerNorm(output_dim)
        self.classifier = nn.Sequential(
            nn.Linear(output_dim, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1)
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        base = self.input_projection(x)
        return self.output_norm(base + self.refinement(base))

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.encode(x)
        logits = self.classifier(features)
        return (logits, features) if return_features else logits


class IntegrationModel(nn.Module):
    def __init__(self, hidden_layers, input_size, dropout_rate):
        super().__init__()
        layers = []
        layers.append(nn.Linear(input_size, hidden_layers[0]))
        layers.append(nn.ReLU())
        layers.append(nn.BatchNorm1d(hidden_layers[0]))
        layers.append(nn.Dropout(dropout_rate))
        for i in range(1, len(hidden_layers)):
            layers.append(nn.Linear(hidden_layers[i - 1], hidden_layers[i]))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_layers[i]))
            layers.append(nn.Dropout(dropout_rate))
        layers.append(nn.Linear(hidden_layers[-1], 1))
        self.model = nn.Sequential(*layers)
        for layer in self.model:
            if isinstance(layer, nn.Linear):
                init.xavier_uniform_(layer.weight)

    def forward(self, x):
        return self.model(x)


class GraphBranch(nn.Module):
    """为GCN/PNA统一增加相同的轻量分类头。"""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1)
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.backbone(x, edge_index))
