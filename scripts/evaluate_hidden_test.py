#!/usr/bin/env python
"""Evaluate a saved model on the FORCE 2020 hidden test set.

Loads a checkpoint saved by `train_final_model.py`, re-runs the exact same
feature pipeline (reading the `.meta.json` sidecar next to the checkpoint
for the augmentation settings used at train time), predicts, and:
  - if the hidden test file has the true 'FORCE_2020_LITHOFACIES_LITHOLOGY'
    column (e.g. the labeled hidden test released after the competition),
    prints accuracy / F1 / penalty score
  - always writes a submission-format CSV (WELL, DEPTH_MD, predicted
    lithology code) plus a full-probabilities CSV

Example
-------
python scripts/evaluate_hidden_test.py \\
    --model-path outputs/lithoKAN_final.pt \\
    --hidden-test data/hidden_test.csv \\
    --out outputs/hidden_test_predictions.csv
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from litho_kan.data import load_raw_data, load_penalty_matrix
from litho_kan.inference import load_wrapper, predict_on_dataframe, predictions_to_submission
from litho_kan.evaluate import evaluate_preds


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-path", required=True, help="Checkpoint saved by train_final_model.py")
    p.add_argument("--hidden-test", required=True, help="Path to hidden_test.csv")
    p.add_argument("--sep", default=None, help="Overrides the sep recorded in the .meta.json sidecar")
    p.add_argument("--use-augmentation", choices=["yes", "no"], default=None,
                    help="Overrides the setting recorded in the .meta.json sidecar")
    p.add_argument("--n-neighbors", type=int, default=None,
                    help="Overrides the setting recorded in the .meta.json sidecar")
    p.add_argument("--penalty-matrix", default="data/penalty_matrix.npy")
    p.add_argument("--out", default="outputs/hidden_test_predictions.csv")
    p.add_argument("--device", default=None)
    return p.parse_args()


def main():
    args = parse_args()

    # Read back the feature-pipeline settings recorded at training time,
    # so the hidden-test features line up with what the model expects.
    meta_path = args.model_path + ".meta.json"
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    else:
        print(f"Warning: no metadata file found at '{meta_path}'. Falling back to CLI args / defaults; "
              f"if these don't match how the model was trained, predictions will be wrong or will fail "
              f"on a feature-count mismatch.")

    sep = args.sep or meta.get("sep", ";")
    use_augmentation = (
        (args.use_augmentation == "yes") if args.use_augmentation is not None
        else meta.get("use_augmentation", True)
    )
    n_neighbors = args.n_neighbors if args.n_neighbors is not None else meta.get("n_neighbors", 3)

    print(f"Loading model from '{args.model_path}' ...")
    wrapper = load_wrapper(args.model_path, device=args.device)

    print(f"Loading hidden test set from '{args.hidden_test}' ...")
    df = load_raw_data(args.hidden_test, sep=sep, try_download=False)

    preds, probs, X, y_true = predict_on_dataframe(
        wrapper, df, use_augmentation=use_augmentation, n_neighbors=n_neighbors
    )

    if y_true is not None:
        print("\n============== HIDDEN TEST METRICS ==============")
        penalty_matrix = load_penalty_matrix(args.penalty_matrix)
        evaluate_preds(y_true, preds, penalty_matrix=penalty_matrix)
    else:
        print("\nNo 'FORCE_2020_LITHOFACIES_LITHOLOGY' column found in the hidden test file "
              "(this is expected for a blind leaderboard submission file) - skipping metrics, "
              "writing predictions only.")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    submission = predictions_to_submission(df, preds)
    submission.to_csv(args.out, index=False, sep=";")
    print(f"\nSaved predictions to '{args.out}'")

    probs_path = os.path.splitext(args.out)[0] + "_probabilities.csv"
    prob_df = pd.DataFrame(probs, columns=[f"class_{i}" for i in range(probs.shape[1])])
    prob_df.insert(0, "DEPTH_MD", df["DEPTH_MD"].values)
    prob_df.insert(0, "WELL", df["WELL"].values)
    prob_df.to_csv(probs_path, index=False)
    print(f"Saved per-class probabilities to '{probs_path}'")


if __name__ == "__main__":
    main()
