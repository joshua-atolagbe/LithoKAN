"""Knowledge Attention KAN ("LithoKAN").

Multi-scale KANLinear feature extraction -> self-attention -> cross-attention
against a learnable "knowledge base" of lithology prototypes -> FFN -> KAN
classifier head, with temperature-scaled logits.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .kan_layer import KANLinear


class AttentionBlock(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (Batch, Seq, Feature); for tabular well-log rows Seq == 1
        attn_output, _ = self.self_attn(x, x, x)
        x = x + self.dropout(attn_output)
        x = self.norm(x)
        return x


class KnowledgeCrossAttention(nn.Module):
    """Cross-attends input features against a learnable bank of
    "geological prototype" embeddings (the knowledge base)."""

    def __init__(self, d_model, nhead, num_knowledge_slots=32, dropout=0.1):
        super().__init__()
        self.knowledge_base = nn.Parameter(torch.randn(1, num_knowledge_slots, d_model))
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch_size = x.size(0)
        k_base = self.knowledge_base.expand(batch_size, -1, -1)
        attn_output, _ = self.cross_attn(query=x, key=k_base, value=k_base)
        x = x + self.dropout(attn_output)
        x = self.norm(x)
        return x


class ImprovedKnowledgeAttentionKAN(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        grid_size=10,
        spline_order=3,
        num_heads=4,
        knowledge_slots=20,
        dropout=0.3,
    ):
        super().__init__()

        # 1. Multi-scale feature extraction (two KANLinear layers, different grid resolutions)
        self.feature_extractors = nn.ModuleList(
            [
                KANLinear(input_dim, hidden_dim, grid_size=grid_size, spline_order=spline_order),
                KANLinear(input_dim, hidden_dim, grid_size=grid_size * 2, spline_order=spline_order),
            ]
        )
        self.fusion = nn.Linear(hidden_dim * 2, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)

        # 2. Self-attention with residual
        self.self_attention = AttentionBlock(hidden_dim, num_heads, dropout=dropout)

        # 3. Cross-attention against the knowledge base
        self.knowledge_attention = KnowledgeCrossAttention(
            hidden_dim, num_heads, num_knowledge_slots=knowledge_slots, dropout=dropout
        )

        # 4. Feed-forward block
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )
        self.bn2 = nn.BatchNorm1d(hidden_dim)

        # 5. Classifier head + temperature scaling
        self.classifier = KANLinear(hidden_dim, output_dim, grid_size=grid_size, spline_order=spline_order)
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        features = [extractor(x) for extractor in self.feature_extractors]
        x = torch.cat(features, dim=1)
        x = self.fusion(x)
        x = self.bn1(x)
        x = F.gelu(x)
        x = self.dropout(x)

        x = x.unsqueeze(1)                     # (B, 1, H) - attention expects a sequence dim
        x_att = self.self_attention(x)
        x_know = self.knowledge_attention(x_att)
        x = x_know.squeeze(1)

        residual = x
        x = self.ffn(x)
        x = self.bn2(x + residual)

        logits = self.classifier(x)
        return logits / self.temperature
