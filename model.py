"""DGCNN segmentation backbone shared by every reduction method.

Follows the segmentation design of Wang et al. (2019): three EdgeConv layers,
a global feature from max pooling, and a point-wise classifier. Widths are
reduced to fit a 4 GB laptop GPU.

dynamic_graph=True  (default): the kNN graph is rebuilt in feature space at
                               every EdgeConv layer (original DGCNN).
dynamic_graph=False (ablation A1): the graph is built once from input xyz
                               and reused by all layers.
In both cases layer 1 uses the xyz graph.
"""

import torch
import torch.nn as nn


def knn_indices(x, k):
    """x: [B, C, M] -> indices [B, M, k] of the k nearest neighbours."""
    inner = -2.0 * torch.matmul(x.transpose(2, 1), x)
    norm = torch.sum(x * x, dim=1, keepdim=True)
    negative_distance = -norm - inner - norm.transpose(2, 1)
    return negative_distance.topk(k=k, dim=-1).indices


def edge_features(x, indices):
    """x: [B, C, M], indices [B, M, k] -> [B, 2C, M, k]."""
    b, c, m = x.shape
    k = indices.shape[-1]
    offset = torch.arange(b, device=x.device).view(-1, 1, 1) * m
    flat = (indices + offset).reshape(-1)
    points = x.transpose(2, 1).contiguous()
    neighbours = points.reshape(b * m, c)[flat].view(b, m, k, c)
    centres = points.view(b, m, 1, c).expand(-1, -1, k, -1)
    return torch.cat((neighbours - centres, centres), dim=3).permute(0, 3, 1, 2).contiguous()


def edge_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(0.2),
    )


class DGCNNSeg(nn.Module):
    def __init__(self, number_of_classes=19, in_channels=4, k=16,
                 width=64, embedding=512, dynamic_graph=True, dropout=0.5):
        super().__init__()
        self.k = k
        self.dynamic_graph = dynamic_graph
        self.conv1 = edge_conv(2 * in_channels, width)
        self.conv2 = edge_conv(2 * width, width)
        self.conv3 = edge_conv(2 * width, width)
        self.embed = nn.Sequential(
            nn.Conv1d(3 * width, embedding, kernel_size=1, bias=False),
            nn.BatchNorm1d(embedding),
            nn.LeakyReLU(0.2),
        )
        self.head = nn.Sequential(
            nn.Conv1d(3 * width + embedding, 256, kernel_size=1, bias=False),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Conv1d(256, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Conv1d(128, number_of_classes, kernel_size=1),
        )

    def forward(self, x):
        """x: [B, C, M] (first 3 channels are normalised xyz) -> logits [B, 19, M]."""
        m = x.shape[2]
        # Layer 1 always uses the spatial (xyz) graph, so A1 differs from the
        # dynamic model only in layers 2 and 3.
        fixed = knn_indices(x[:, :3], self.k)

        idx = fixed
        x1 = self.conv1(edge_features(x, idx)).max(dim=-1).values
        idx = knn_indices(x1, self.k) if self.dynamic_graph else fixed
        x2 = self.conv2(edge_features(x1, idx)).max(dim=-1).values
        idx = knn_indices(x2, self.k) if self.dynamic_graph else fixed
        x3 = self.conv3(edge_features(x2, idx)).max(dim=-1).values

        local = torch.cat((x1, x2, x3), dim=1)
        global_feature = self.embed(local).max(dim=-1, keepdim=True).values
        return self.head(torch.cat((local, global_feature.expand(-1, -1, m)), dim=1))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
