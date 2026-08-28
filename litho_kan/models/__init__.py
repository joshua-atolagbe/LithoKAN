"""Neural network architectures (pure `nn.Module`s, no training logic).

`KANLinear` is the shared B-spline layer; `KANBaseline` and
`ImprovedKnowledgeAttentionKAN` ("LithoKAN") both build on it, and
`MLPBaseline` is the non-KAN control.
"""
from .kan_layer import KANLinear
from .mlp_model import MLPBaseline
from .kan_baseline import KANBaseline
from .attention_kan import (
    AttentionBlock,
    KnowledgeCrossAttention,
    ImprovedKnowledgeAttentionKAN,
)

__all__ = [
    "KANLinear",
    "MLPBaseline",
    "KANBaseline",
    "AttentionBlock",
    "KnowledgeCrossAttention",
    "ImprovedKnowledgeAttentionKAN",
]
