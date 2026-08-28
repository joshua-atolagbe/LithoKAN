# LithoKAN: A Two-Stage Attention Kolmogorov–Arnold Network for Class-Imbalanced Basin-Scale Lithofacies Prediction

## Model Architecture

<img src='figures/arc.png'>

## What's inside

```
litho_kan/
├── config.py            ExperimentConfig - every hyperparameter in one place
├── utils.py             seed_everything
├── inference.py         Load a saved checkpoint + run it on new/hidden data, map back to submission format
│
├── models/              Pure nn.Module architectures
│   ├── kan_layer.py     KANLinear (B-spline KAN layer) 
│   ├── kan_baseline.py  KANBaseline - plain stacked-KAN model 
│   ├── attention_kan.py ImprovedKnowledgeAttentionKAN ("LithoKAN"): multi-scale KAN
│   │                    features -> self-attention -> knowledge cross-attention -> KAN head
│   └── mlp_model.py     MLPBaseline (4-layer MLP)
│
├── data/                Getting data ready to train on
│   ├── load.py          CSV loading, penalty-matrix loading, optional auto-download
│   ├── features.py      Winsorizing, VCLAY, ratio features, neighborhood+gradient augmentation
│   └── resampling.py    Undersample-majority + SMOTE imbalance handling
│
├── train/               Fitting models and running the ablation grid
│   ├── base_wrapper.py  Shared sklearn-style fit/predict/predict_proba training loop
│   ├── wrappers.py      MLPClassifierWrapper / KANClassifierWrapper / LithoKANClassifierWrapper
│   └── experiment.py    MODEL_REGISTRY + run_full_comparison() ablation runner
│
└── evaluate/            Scoring and interpretability
    ├── metrics.py       Accuracy/Precision/Recall/F1, FORCE 2020 penalty score, confusion matrix plot
    └── spline_viz.py    Plot the learned B-spline activations inside a trained KANLinear layer

scripts/
├── run_experiment.py         
├── train_final_model.py      
└── evaluate_hidden_test.py   Load that checkpoint, predict on hidden_test.csv, report metrics
```

## Setup

```bash
cd lithoKAN
python -m venv .venv && source .venv/bin/activate     # optional but recommended
pip install -r requirements.txt
pip install -e .                                       # makes `import litho_kan` work anywhere
```

## Data

Get the FORCE 2020 lithofacies data from:
https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition/tree/master/lithology_competition/data

Download `train.zip`, unzip it, and place the files here:

```
data/train.csv
data/hidden_test.csv         # for the "evaluate on hidden test" step below
data/penalty_matrix.npy      
```

`train.csv` is semicolon-delimited (`--sep ";"`, the default).

`scripts/run_experiment.py` will *attempt* to auto-download `train.csv`
if it's missing, but GitHub's raw-file layout for this repo isn't
guaranteed stable, so if that fails, download manually as above.


## Training and Evaluation 


```bash
# 1. Train your chosen config {in this case, Resampling + Augmentation} on train.csv and save a checkpoint
python scripts/train_final_model.py --data data/train.csv \
    --model LithoKAN --resampling Res --augmentation Aug \
    --out outputs/lithoKAN_final.pt

# 2. Evaluate that checkpoint on the hidden test set
python scripts/evaluate_hidden_test.py \
    --model-path outputs/lithoKAN_final.pt \
    --hidden-test data/hidden_test.csv \
    --out outputs/hidden_test_predictions.csv
```
