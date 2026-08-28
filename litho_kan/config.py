"""Central configuration for all experiments.

Keeping every hyperparameter in one dataclass means the CLI, notebooks,
and the ablation runner (MLP vs KAN vs LithoKAN, with/without
resampling, with/without augmentation) all read from the same place.
"""
from dataclasses import dataclass, field
from typing import Optional
import torch


@dataclass
class ExperimentConfig:
    # --- Data ---
    data_path: str = "data/train.csv"
    penalty_matrix_path: str = "data/penalty_matrix.npy"
    sep: str = ";"                 # FORCE 2020 train.csv is semicolon-delimited
    output_dim: int = 12
    n_neighbors: int = 3           # window size for augment_features

    # --- Training / CV ---
    n_splits: int = 5
    seed: int = 42
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    # --- Shared model hyperparameters ---
    hidden_dim: int = 256
    epochs: int = 150
    lr: float = 5e-4
    batch_size: int = 512
    patience: int = 20
    dropout: float = 0.3

    # --- KAN / LithoKAN specific ---
    grid_size: int = 12
    spline_order: int = 3
    num_heads: int = 8
    knowledge_slots: int = 48

    # --- Output ---
    output_dir: str = "outputs"
    results_csv: str = "results_table.csv"

    def num_heads_for(self, hidden_dim: Optional[int] = None) -> int:
        """Pick a head count that evenly divides hidden_dim (matches
        the original notebook's `8 if hidden_dim % 8 == 0 else 4` rule)."""
        hd = hidden_dim if hidden_dim is not None else self.hidden_dim
        return 8 if hd % 8 == 0 else 4
