"""Regression tests for the issues raised in review (run: pytest -q tests)."""
import numpy as np
import pandas as pd
import pytest
import torch

from lithokan.config import DataConfig, ModelConfig
from lithokan.data.preprocess import Preprocessor, bounded_interpolate, segment_ids, _segment_slices
from lithokan.data.windows import build_windows
from lithokan.evaluate.metrics import confusion, metrics_from_confusion, softmax
from lithokan.models import KANLinear, build_model
from lithokan.train.calibrate import fit_temperature


def _batch(B=6, W=7, F=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = torch.ones(B, W, dtype=torch.bool)
    mask[0, :2] = False
    return {"x": torch.rand(B, W, F, generator=g) * 2 - 1, "cat": torch.zeros(B, W, 0, dtype=torch.long),
            "mask": mask, "rel": torch.linspace(-0.46, 0.46, W).expand(B, W).clone(), "center": W // 2}


@pytest.mark.parametrize("name", ["lithokan", "mlp", "kan", "tcn", "bigru"])
def test_prediction_independent_of_batch(name):
    """A sample's eval-mode prediction must not change when unrelated samples share its batch."""
    torch.manual_seed(0)
    m = build_model(ModelConfig(name=name, d_model=32, num_heads=4, memory_slots=8), 10, [], 7).eval()
    b = _batch()
    full = m(b)
    single = torch.cat([m({k: (v[i:i + 1] if torch.is_tensor(v) else v) for k, v in b.items()}) for i in range(6)])
    assert torch.allclose(full, single, atol=1e-5)


def test_memory_cross_attention_shapes():
    """Every depth token attends over the memory slots, and the weights are a distribution."""
    torch.manual_seed(0)
    m = build_model(ModelConfig(d_model=32, num_heads=4, memory_slots=8), 10, [], 7).eval()
    blk = m.blocks[0]
    blk.record = True
    m(_batch())
    w = blk.last_mem_attn
    assert w.shape == (6, 7, 8)
    assert torch.allclose(w.sum(-1), torch.ones(6, 7), atol=1e-5)
    assert not torch.allclose(w, torch.full_like(w, 1 / 8))


def test_retired_options_are_rejected():
    from lithokan.config import RunConfig
    d = RunConfig().to_dict()
    d["model"]["self_attn"] = False             # old run configs still load
    RunConfig.from_dict(d)
    d["model"]["self_attn"] = True
    with pytest.raises(KeyError):
        RunConfig.from_dict(d)


def test_centre_prediction_uses_neighbours():
    torch.manual_seed(0)
    m = build_model(ModelConfig(d_model=32, num_heads=4, memory_slots=8), 10, [], 7).eval()
    b = _batch()
    b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
    b2["x"][:, 0] += 0.5
    assert not torch.allclose(m(b), m(b2))


def test_windows_never_cross_wells_or_gaps():
    well = np.array(["A"] * 5 + ["B"] * 5)
    depth = np.array([0, .15, .3, 5.0, 5.15, 0, .15, .3, .45, .6])   # gap in well A
    seg = segment_ids(well, depth, 1.0)
    assert list(seg) == [0, 0, 0, 1, 1, 2, 2, 2, 2, 2]
    w = build_windows(seg, depth, 2)
    for i in range(10):
        real = w.idx[i][w.mask[i]]
        assert (seg[real] == seg[i]).all()
        assert (w.idx[i][~w.mask[i]] == 10).all()
    assert np.allclose(w.rel[1], [0, -0.15, 0, 0.15, 0])


def test_bounded_interpolation():
    d = np.arange(12) * 0.1524
    v = np.array([1, np.nan, 3, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 5.0])
    out = bounded_interpolate(v, d, _segment_slices(np.zeros(12, int)), max_gap_m=1.0)
    assert out[1] == pytest.approx(2.0)
    assert np.isnan(out[3:11]).all()                # long gap stays missing


def test_preprocessor_uses_training_rows_only():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"GR": np.r_[rng.normal(50, 10, 1000), rng.normal(500, 10, 1000)], "SEG": 0})
    train = np.r_[np.ones(1000, bool), np.zeros(1000, bool)]
    pre = Preprocessor(["raw"], (0.01, 0.99))
    pre.columns = ["GR"]
    pre.fit(df, train)
    assert pre.hi[0] < 100                          # test rows (GR~500) did not move the fit
    X = pre.to_grid(df[["GR"]].to_numpy(np.float64))
    assert X.min() >= -1 and X.max() <= 1           # test values clipped into the spline domain
    pre2 = Preprocessor(["raw"], (0.01, 0.99))
    pre2.columns = ["GR"]
    pre2.fit(df, ~train)
    assert pre2.lo[0] > 400


def test_temperature_preserves_argmax_and_is_fitted():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 12, 5000)
    logits = rng.normal(size=(5000, 12)) * 3
    logits[np.arange(5000), y] += 2.0
    T = fit_temperature(logits, y)
    assert T > 1.0                                  # over-confident logits -> T > 1
    assert (softmax(logits, T).argmax(1) == logits.argmax(1)).all()


def test_kan_domain_tracking_and_shapes():
    layer = KANLinear(3, 4, grid_size=5, grid_range=(-1, 1))
    layer.track_domain = True
    x = torch.tensor([[0.0, 2.0, -0.5], [0.5, 0.1, -3.0]])
    assert layer(x.unsqueeze(0)).shape == (1, 2, 4)
    assert torch.allclose(layer.outside_fraction(), torch.tensor([0.0, 0.5, 0.5], dtype=torch.float64))
    assert layer.spline_weight.shape == (4, 3, 5 + 3)     # G + k coefficients per edge


def test_metric_definitions():
    y = np.array([0, 0, 1, 1, 2])
    p = np.array([0, 1, 1, 1, 0])
    m = metrics_from_confusion(confusion(y, p), np.ones((12, 12)) - np.eye(12))
    assert m["accuracy"] == pytest.approx(0.6)
    # F1: class0 = 0.5, class1 = 0.8, class2 = 0  -> macro over present classes
    assert m["macro_f1"] == pytest.approx((0.5 + 0.8 + 0.0) / 3)
    assert m["penalty"] == pytest.approx(-0.4)
