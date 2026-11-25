# LithoKAN revised pipeline — exact protocol

This document states every step that can affect a reported number, in the
order it is executed. Code references are to the `lithokan/` package. The
submitted implementation is preserved in git history (commit `c1c45a4`).

## 0. Data and classes

| set | file(s) | wells | rows | labels |
|---|---|---|---|---|
| train | `train.csv` | 98 | 1,170,511 | yes |
| leaderboard (public test) | `leaderboard_test_features.csv` + `leaderboard_test_target.csv` | 10 | 136,786 | yes |
| hidden (blind test used for the final FORCE ranking) | `hidden_test.csv` | 10 | 122,397 | yes |

No well appears in more than one set. All 12 FORCE classes are used with the
original codes; nothing is merged. The index order (`lithokan/data/schema.py`)
is the one of the official starter notebook and of the official penalty matrix:

| idx | code | class | idx | code | class |
|---|---|---|---|---|---|
| 0 | 30000 | Sandstone | 6 | 70032 | Chalk |
| 1 | 65030 | Sandstone/Shale | 7 | 88000 | Halite |
| 2 | 65000 | Shale | 8 | 86000 | Anhydrite |
| 3 | 80000 | Marl | 9 | 99000 | Tuff |
| 4 | 74000 | Dolomite | 10 | 90000 | Coal |
| 5 | 70000 | Limestone | 11 | 93000 | Basement |

The penalty matrix `data/penalty_matrix.npy` is byte-identical to the official
FORCE 2020 matrix (verified against the competition repository); it was not
designed by us. The FORCE penalty score is `-mean_i A[y_i, ŷ_i]` (0 = perfect).

## 1. Split manifest (first step of every experiment)

`lithokan/data/splits.py`. Protocols:

* **official** (main results): the 98 `train.csv` wells are split into
  training wells and 10 validation wells; the 10 leaderboard + 10 hidden wells
  are blind tests, evaluated once with the frozen model. This is exactly the
  FORCE 2020 competition setting, so hidden-set penalties are directly comparable
  with the official leaderboard (winner: −0.4690).
* **cv5**: all 118 labelled wells, `GroupKFold(5)` by well; inside each fold 10
  validation wells are drawn from the development wells.

Validation wells are chosen deterministically (`split_seed = 42`): wells that
contain a class present in ≤ 6 development wells (halite, anhydrite, basement)
are ineligible, no class may lose > 25 % of its wells, and among random
candidates the set covering most classes is kept. The manifest (well lists +
hash) is saved with every run (`runs/.../manifest.json`). Partitions are
asserted to be well-disjoint.

## 2. Per-well, label-free features (`build_well_features`)

Computed for each well from that well's own logs only, so they are identical
whatever partition the well falls in:

1. Logs used: CALI, BS, RHOB, GR, NPHI, PEF, DTC, SP, DRHO, RMED, RDEP
   (RMED/RDEP as log10). Logs with > 70 % missing or inconsistent availability
   (SGR, DTS, DCAL, RMIC, RXO, ROPA, MUDWEIGHT, RSHA, ROP) are not used.
2. **Continuous segments**: a depth step > 1.0 m starts a new segment
   (nominal sampling 0.1524 m; 108 such gaps in `train.csv`).
3. **Bounded interpolation**: linear in depth, inside a segment, only for gaps
   whose bounding samples are ≤ 1.5 m apart. Longer gaps stay missing.
4. **Missingness indicators** for every log (after step 3).
5. X/Y location forward/back-filled within the well; Z interpolated in depth.
6. Per-well normalisation: `GR_WN = (GR − P5_well)/(P95_well − P5_well)`
   (V_clay-type index), `SP_WN = SP − median_well(SP)`.
7. Petrophysical indices: `ND_SEP = NPHI − (2.65 − RHOB)/1.65`,
   `CALI_BS = CALI − BS`, `UMA = PEF·RHOB`, `RD_RM = log10 RDEP − log10 RMED`.
8. Rolling mean / std (7 samples, centred) of GR, RHOB, NPHI, log RDEP, DTC, PEF
   **within segments**.
9. Depth derivatives `d(log)/dz` per metre (true depth spacing,
   `np.gradient`) **within segments**.
10. GROUP and FORMATION as categorical strings.

Feature groups (for ablations): `raw`, `missing`, `location`, `strat`,
`pernorm`, `petro`, `rolling`, `deriv` (`FEATURE_GROUP_COLUMNS`).

## 3. Statistics fitted on TRAINING rows only (`Preprocessor`)

* per-feature clipping bounds = 0.5 % / 99.5 % quantiles of the training rows;
* the linear map of `[lo, hi]` onto the KAN grid range `[−1, 1]`;
* fill value for remaining missing values = training median (after clipping);
* categorical vocabularies (unseen / missing → index 0).

Validation and test rows are transformed with these frozen statistics; values
outside the training range are clipped, so **every KAN input lies inside the
spline domain** (checked: 0 % outside for the encoder layers on blind wells).
The fitted statistics are saved with every run (`preprocessor.json`).
The winsorisation of the submitted code was removed: `scipy.mstats.winsorize`
treats NaN as a large value and replaced all 306,264 missing SP samples (and
126,824 real ones) with a clipped value.

## 4. Windows

`lithokan/data/windows.py`. For each target depth, tokens at offsets
`−k..k` (default k = 3 → W = 7, ±0.46 m) are taken **within the same segment**;
positions beyond a well edge or a gap are padding (masked, never borrowed from
another well or segment). Each window keeps the centre row id, the source row
ids of every token, the padding mask and the relative depth (m) of each token.
Windows are index arrays into the GPU feature matrix, so they are never
materialised and a sample's prediction never depends on other batch members
(unit-tested).

## 5. Class balancing (training windows only)

`lithokan/data/balance.py`. Every policy draws the same number of training
items per epoch (= number of real training windows), so all policies get the
same optimisation budget.

| policy | definition |
|---|---|
| none (reference) | natural frequencies, unweighted cross-entropy |
| U | keep a random 75 % of shale windows (fixed per seed) |
| S (SMOTE) | top every class up to the majority count; a synthetic window = `x_i + λ(x_j − x_i)` for two complete windows of the same class, one λ ~ U(0,1) for all tokens; neighbours = k = 3 nearest in the flattened scaled window space; groups with < 2 members are duplicated (random-oversampling fallback, counted in `metrics.json → sampler.smote_fallback_rows`) |
| S within-well | as S, neighbours restricted to the same well |
| W | class weights `w_c = 1/(C·p_c)` w.r.t. the class distribution actually seen after resampling (sklearn "balanced" rule) |
| class-aware | real windows drawn with `p(c) ∝ n_c^0.5` |
| USW (submitted) | U + S + W + label smoothing 0.1 |

## 6. Model (LithoKAN, revised)

`lithokan/models/lithokan.py`. B = batch, W = 7 tokens, F = 49 numeric
features + 2 × 8-d tanh-bounded embeddings (GROUP, FORMATION) = 65.

| stage | operation | shape |
|---|---|---|
| input | per-depth features (padded tokens zeroed) | [B, 7, 65] |
| token encoder | KAN_G=12(65→64) ‖ KAN_G=24(65→64), shared over depths | [B, 7, 128] |
| fusion | Linear(128,128) → LayerNorm → GELU → Dropout | [B, 7, 128] |
| depth encoding | + Linear(sin/cos of relative depth, periods 0.25–8 m) | [B, 7, 128] |
| block × 2: memory cross-attention | queries [B, 7, 128]; keys/values = memory [48, 128]; 4 heads; pre-LN, residual | [B, 7, 128] |
| block × 2: FFN | pre-LN, 128→256→128, residual | [B, 7, 128] |
| readout | LayerNorm; centre token ‖ masked mean over tokens | [B, 256] |
| head | Dropout → KAN_G=12(256→12) | [B, 12] |

LithoKAN has no self-attention: the depth tokens exchange information only
through the shared memory and the centre ‖ mean readout. Every token attends
over the memory slots (unit-tested). The first version of the code passed one
flattened vector, i.e. a single token, so its attention weight was identically
1 and the block reduced to a linear map; that implementation is preserved in
git history (commit `c1c45a4`).

**KAN layer** (`lithokan/models/kan_layer.py`):
`φ_{o,i}(x) = w^b_{o,i}·SiLU(x) + w^s_{o,i}·Σ_{m=1}^{G+k} c_{o,i,m} B_m(x)`,
cubic B-splines (k = 3) on a fixed uniform grid of G intervals over
`[a, b]` extended by k knots on each side (G + 2k + 1 knots, G + k coefficients
per edge). `w^b` = `base_weight`, `w^s` = `spline_scaler`, `c` = `spline_weight`.
Init: c fitted by least squares to uniform noise of amplitude 0.1/G; w^b, w^s
Kaiming-uniform. The grid is never updated (no grid extension), so coefficients
are never re-initialised and inference uses the training grid. Input-layer
range [−1, 1] (guaranteed by §3); layers fed by LayerNorm use [−3, 3]. Outside
the range all B-splines vanish and only the SiLU branch acts; the fraction of
such inputs is logged per layer (`kan_outside_grid` in `metrics.json`).

Ablation switches: `model.encoder ∈ {dual, coarse, fine, matched, mlp}`
(`matched` = one grid G = 18 with exactly the dual encoder's parameter count;
`mlp` = MLP with ≈ the same parameter count),
`model.memory ∈ {learned, frozen, ffn, off}` (`ffn` = residual FFN with ≈ the
cross-attention's parameters). Removing a module removes only its residual
sub-layer; LayerNorm, residual FFN, readout and head stay identical.

## 7. Training (identical for every neural model)

AdamW (β = 0.9, 0.999, weight decay on ≥ 2-D weights only), lr 1e-3,
1 epoch linear warm-up then cosine decay to 2 % of lr, batch 2048, gradient
clipping at norm 1, no label smoothing unless stated, `torch.compile`d
forward. One epoch = one pass over the training-window budget. After each epoch
the model is evaluated on the **validation wells**; the checkpoint with the
highest validation macro-F1 is kept; early stopping after `patience` epochs
without improvement. No test well is ever used for training, selection or
calibration. Seed: 42 for every run. Uncertainty is quantified across wells (cluster bootstrap, paired well-level tests), not across training seeds.

XGBoost: same features (flattened 7-token window + mask + centre GROUP/FORMATION
codes) and same balancing policy (the per-epoch draw is materialised);
xgboost library-default hyperparameters (max_depth 6, learning rate 0.3,
subsample 1, colsample_bytree 1, min_child_weight 1, λ 1, γ 0, hist, 256 bins);
the number of boosting rounds is early-stopped (50 rounds) on validation
mlogloss. As for the neural baselines, no per-model hyperparameter search was
run; only LithoKAN's configuration was selected (24 configurations, validation
macro-F1) and its training recipe was reused for every neural baseline.

## 8. Post-hoc calibration

After training, a single positive temperature T is fitted by minimising NLL
on the validation wells (natural class frequencies) with the model frozen
(`lithokan/train/calibrate.py`). T preserves the argmax, so accuracy, F1 and
penalty are unchanged. NLL, multiclass Brier score and top-label ECE
(15 equal-width bins on [0, 1]) are reported on the blind wells before and
after scaling, with reliability diagrams. The submitted trainable in-model
temperature was removed.

## 9. Metrics and statistics

`lithokan/evaluate/metrics.py`, `stats.py`.

* accuracy; **macro-F1** = unweighted mean of per-class F1 over the classes
  present in the evaluated set (absent classes excluded; their false positives
  still count against the present classes' precision); **weighted-F1** =
  support-weighted F1; balanced accuracy; official FORCE penalty.
* Per-class precision, recall, F1, support and number of contributing wells;
  raw-count and row-normalised confusion matrices.
* Uncertainty: well-level cluster bootstrap (2000 resamples of the 20 blind
  wells; point estimate pools the seeds).
* Model comparisons: paired cluster bootstrap of the difference (same wells
  resampled for both models) and a Wilcoxon signed-rank test on per-well
  values.
* Penalty-matrix sensitivity: every off-diagonal coefficient perturbed by
  U(0.8, 1.2), 1000 draws; probability that each model keeps its rank.
* Every run saves per-depth logits (`preds.parquet`: partition, row id, well,
  depth, label, 12 logits), the config, manifest, preprocessing statistics,
  learning curve and timing (parameters, s/epoch, peak GPU memory, eager-mode
  inference throughput and single-window latency). All tables and figures are
  regenerated from these files by `scripts/report.py`.

## 10. Reproduce

```bash
pytest -q tests                                   # regression tests
python scripts/make_final_suites.py                           # configs/suites/*.json from configs/selected.json
python scripts/run_suite.py configs/suites/main.json         # LithoKAN + baselines
python scripts/run_suite.py configs/suites/ablation_e.json   # one-change-at-a-time ablation
python scripts/run_suite.py configs/suites/inputs.json       # window / feature ablations
python scripts/run_suite.py configs/suites/balancing.json    # 2^3 factorial + variants
python scripts/run_suite.py configs/suites/sensitivity.json  # slots, window, heads, grid
python scripts/run_suite.py configs/suites/cv5.json          # well-grouped 5-fold check, six models
python scripts/report.py                                     # tables + figures -> results/
python scripts/plot_perclass_cv118.py                        # per-class accuracy over 118 wells
python scripts/interpret.py --run runs/main/E_dual_mem/seed42
```

## 11. Model-selection record

1. Training recipe (regularisation, EMA, epochs, depth = 2 blocks, d = 128,
   window k = 3) was selected among 30 LithoKAN configurations by validation
   macro-F1 (ties ≤ 0.002 broken by validation penalty), seed 42. The chosen
   settings are fixed in `configs/selected.json`; the tuning suites themselves
   are not part of this repository.
2. The same recipe was reused, without separate tuning, for MLP, KAN, TCN,
   BiGRU; XGBoost used the library's hyperparameters.
3. An earlier variant with an additional self-attention stage between the
   depth samples added parameters and computation without a clear gain, so it
   was not retained. LithoKAN is the dual-grid KAN encoder with latent-memory
   cross-attention (run name `E_dual_mem`); the self-attention variant was
   removed from the code.
