"""Plain KAN baseline (no attention / no knowledge base).

"""
import torch.nn as nn

from .kan_layer import KANLinear


class KANBaseline(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=256, grid_size=12, spline_order=3, dropout=0.3):
        super().__init__()
        self.kan1 = KANLinear(input_dim, hidden_dim, grid_size=grid_size, spline_order=spline_order)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.kan2 = KANLinear(hidden_dim, hidden_dim, grid_size=grid_size, spline_order=spline_order)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = KANLinear(hidden_dim, output_dim, grid_size=grid_size, spline_order=spline_order)

    def forward(self, x):
        x = self.kan1(x)
        x = self.bn1(x)
        x = self.dropout(x)
        x = self.kan2(x)
        x = self.bn2(x)
        x = self.dropout(x)
        return self.classifier(x)
