"""Concrete classifier wrappers: MLP, plain KAN, and LithoKAN (Attention-KAN).

Each just wires up `build_model()`; all training/eval logic lives in
BaseTorchClassifierWrapper.
"""
from .base_wrapper import BaseTorchClassifierWrapper
from ..models.mlp_model import MLPBaseline
from ..models.kan_baseline import KANBaseline
from ..models.attention_kan import ImprovedKnowledgeAttentionKAN


class MLPClassifierWrapper(BaseTorchClassifierWrapper):
    label_smoothing = 0.0
    grad_clip_norm = None  # original MLP wrapper had no clipping

    def build_model(self):
        return MLPBaseline(self.input_dim, self.output_dim, hidden_dim=self.hidden_dim, dropout=0.3)


class KANClassifierWrapper(BaseTorchClassifierWrapper):
    """Plain KAN baseline (no attention)."""

    def __init__(self, *args, grid_size=12, spline_order=3, **kwargs):
        super().__init__(*args, **kwargs)
        self.grid_size = grid_size
        self.spline_order = spline_order

    def build_model(self):
        return KANBaseline(
            self.input_dim,
            self.output_dim,
            hidden_dim=self.hidden_dim,
            grid_size=self.grid_size,
            spline_order=self.spline_order,
            dropout=0.3,
        )

    def _init_kwargs(self):
        kwargs = super()._init_kwargs()
        kwargs.update(grid_size=self.grid_size, spline_order=self.spline_order)
        return kwargs


class LithoKANClassifierWrapper(BaseTorchClassifierWrapper):
    """Attention-KAN with a learnable knowledge base ("LithoKAN")."""

    label_smoothing = 0.1

    def __init__(
        self,
        *args,
        grid_size=12,
        spline_order=3,
        num_heads=None,
        knowledge_slots=48,
        dropout=0.3,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.dropout = dropout
        self.knowledge_slots = knowledge_slots
        # ensure hidden_dim divisible by num_heads, matching the original notebook's rule
        self.num_heads = num_heads if num_heads is not None else (8 if self.hidden_dim % 8 == 0 else 4)

    def build_model(self):
        return ImprovedKnowledgeAttentionKAN(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            output_dim=self.output_dim,
            grid_size=self.grid_size,
            spline_order=self.spline_order,
            num_heads=self.num_heads,
            knowledge_slots=self.knowledge_slots,
            dropout=self.dropout,
        )

    def _init_kwargs(self):
        kwargs = super()._init_kwargs()
        kwargs.update(
            grid_size=self.grid_size,
            spline_order=self.spline_order,
            num_heads=self.num_heads,
            knowledge_slots=self.knowledge_slots,
            dropout=self.dropout,
        )
        return kwargs


# Backwards-compatible aliases matching original notebook's class names
ImprovedKANClassifierWrapper = LithoKANClassifierWrapper
