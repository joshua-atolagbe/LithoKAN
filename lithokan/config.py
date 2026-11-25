"""Experiment configuration.

Every knob that can change a reported number lives here, so a run is fully
described by its saved `config.json`. Configs are nested dataclasses that can
be built from JSON files and overridden with dotted keys
(e.g. ``model.memory=off``), which is how the ablation suites are defined.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any, Dict, List, Optional, Tuple

ALL_FEATURE_GROUPS = ("raw", "missing", "location", "strat", "pernorm", "petro", "rolling", "deriv")


@dataclass
class DataConfig:
    data_dir: str = "data"
    cache_dir: str = "cache"
    # "official": train.csv wells -> train/val; leaderboard + hidden wells are blind tests.
    # "cv5":      all 118 labelled wells, GroupKFold(5) by well; `fold` selects the test fold.
    protocol: str = "official"
    fold: int = 0
    n_val_wells: int = 10
    split_seed: int = 42
    feature_groups: Tuple[str, ...] = ALL_FEATURE_GROUPS
    max_interp_gap_m: float = 1.5      # linear interpolation inside a well only across gaps <= this
    segment_gap_m: float = 1.0         # a depth step larger than this starts a new continuous segment
    rolling_window: int = 7            # samples (~1.07 m at 0.1524 m sampling), never crosses a segment
    clip_quantiles: Tuple[float, float] = (0.005, 0.995)   # learned on training wells only
    window_k: int = 3                  # tokens = 2k+1 depth samples centred on the target depth
    context_k: int = 0                 # extra sparse context tokens on each side (0 = dense window only)
    context_stride: int = 8            # spacing (samples) of the sparse context tokens


@dataclass
class ModelConfig:
    # lithokan | mlp | kan | tcn | bigru | xgboost
    name: str = "lithokan"
    d_model: int = 128
    # Per-depth token encoder for lithokan: dual | coarse | fine | matched | mlp
    encoder: str = "dual"
    grid_coarse: int = 12
    grid_fine: int = 24
    spline_order: int = 3
    input_grid_range: Tuple[float, float] = (-1.0, 1.0)    # inputs are mapped into this range
    hidden_grid_range: Tuple[float, float] = (-3.0, 3.0)   # KAN layers fed by LayerNorm outputs
    scale_noise: float = 0.1
    scale_base: float = 1.0
    scale_spline: float = 1.0
    memory: str = "learned"            # learned | frozen | ffn | off
    memory_slots: int = 48
    num_heads: int = 4
    depth_encoding: bool = True        # relative-depth encoding of the window tokens
    readout: str = "center_mean"       # center | center_mean
    n_blocks: int = 1
    dropout: float = 0.1
    cat_emb_dim: int = 8
    hidden_layers: int = 3             # MLP / KAN / TCN depth
    xgb_trials: int = 12               # random-search budget for XGBoost (selected on validation wells)
    xgb_params: Dict[str, Any] = field(default_factory=dict)   # fixed params -> skips the search


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 2048
    lr: float = 1e-3
    weight_decay: float = 1e-2
    warmup_epochs: float = 1.0
    patience: int = 6
    grad_clip: float = 1.0
    label_smoothing: float = 0.0
    select_metric: str = "macro_f1"    # checkpoint selection on validation wells
    epoch_samples: Optional[int] = None  # default: number of real training windows (fixed budget across policies)
    # --- class-balancing policy (training rows only) ---
    undersample_frac: float = 1.0      # fraction of the majority class (shale) kept
    sampler: str = "natural"           # natural | class_aware
    sampler_alpha: float = 0.5         # class_aware: p(class) ~ n_c ** alpha
    smote: bool = False
    smote_k: int = 3
    smote_within_well: bool = False    # restrict SMOTE neighbours to the same well
    loss_weight: str = "none"          # none | balanced | sqrt
    calibrate: bool = True             # post-hoc temperature on validation wells
    eval_batch_size: int = 8192
    ema_decay: float = 0.0             # >0: evaluate/keep an exponential moving average of the weights
    log_dropout: float = 0.0           # train-time: P(a whole log is blanked to "missing" in a window)
    refit: bool = False               # after selection, retrain on train+val wells for the selected epochs/rounds
    compile: bool = True               # torch.compile the training forward (same for every neural model)


@dataclass
class RunConfig:
    name: str = "lithokan"
    suite: str = "default"
    seed: int = 42
    out_dir: str = "runs"
    device: str = "cuda"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RunConfig":
        return _from_dict(cls, d)

    @classmethod
    def from_json(cls, path: str) -> "RunConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def with_overrides(self, overrides: Dict[str, Any]) -> "RunConfig":
        d = self.to_dict()
        for key, value in overrides.items():
            set_dotted(d, key, value)
        return RunConfig.from_dict(d)

    @property
    def run_dir(self) -> str:
        return f"{self.out_dir}/{self.suite}/{self.name}/seed{self.seed}"


_RETIRED = {"self_attn", "flat_branch", "memory_aux"}


def _from_dict(cls, d):
    kwargs = {}
    for f in fields(cls):
        if f.name not in d:
            continue
        v = d[f.name]
        default = f.default_factory() if callable(f.default_factory) else f.default  # type: ignore[misc]
        if is_dataclass(default):
            v = _from_dict(type(default), v)
        elif isinstance(default, tuple) and isinstance(v, list):
            v = tuple(v)
        kwargs[f.name] = v
    # options of earlier experimental LithoKAN variants: ignored in old run configs unless switched on
    if d.get("name") == "lithokan" and any(d.get(k) for k in _RETIRED):
        raise KeyError(f"Run config uses a retired LithoKAN option: {sorted(k for k in _RETIRED if d.get(k))}")
    unknown = set(d) - {f.name for f in fields(cls)} - _RETIRED
    if unknown:
        raise KeyError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**kwargs)


def set_dotted(d: Dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    cur = d
    for p in parts[:-1]:
        if p not in cur:
            raise KeyError(f"Unknown config section '{p}' in '{key}'")
        cur = cur[p]
    if parts[-1] not in cur:
        raise KeyError(f"Unknown config key '{key}'")
    cur[parts[-1]] = value


def parse_override(s: str) -> Tuple[str, Any]:
    """'model.memory_slots=32' -> ('model.memory_slots', 32). Values are parsed as JSON when possible."""
    key, _, raw = s.partition("=")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    return key.strip(), value


def stable_hash(obj: Any, n: int = 12) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:n]


def deep_copy(cfg: RunConfig) -> RunConfig:
    return copy.deepcopy(cfg)
