#!/usr/bin/env python
"""Generate the final experiment suites from configs/selected.json.

* main:        LithoKAN and the MLP, KAN, TCN, BiGRU and XGBoost baselines (blind-well comparison)
* ablation_e:  one-change-at-a-time ablation of LithoKAN
* inputs / balancing / sensitivity: input, class-balancing and hyperparameter ablations
* cv5:         well-grouped five-fold cross-validation over all 118 wells
Seed 42 only (user decision); uncertainty from well-level bootstrap.

python scripts/make_final_suites.py
"""
import json
import os

SEEDS = [42]
# xgboost library defaults (no search); only the number of rounds is early-stopped on validation wells
XGB_DEFAULT = {"max_depth": 6, "learning_rate": 0.3, "subsample": 1.0, "colsample_bytree": 1.0,
               "min_child_weight": 1.0, "reg_lambda": 1.0, "gamma": 0.0}
BUDGET = {"train.epochs": 12, "train.patience": 4}   # same budget as the tuning runs
FULL = ["raw", "missing", "location", "strat", "pernorm", "petro", "rolling", "deriv"]


def without(*groups):
    return [g for g in FULL if g not in groups]


def main():
    sel = json.load(open("configs/selected.json"))
    lk = dict(sel["LithoKAN"]["overrides"])
    lk_train = {k: v for k, v in lk.items() if k.startswith("train.") or k in ("data.window_k", "model.dropout")}
    lk_arch = {k: v for k, v in lk.items() if k.startswith("model.") and k not in ("model.name", "model.dropout")}
    k_ctx = lk["data.window_k"]

    # Controlled comparison: every neural baseline uses LithoKAN's validation-selected
    # inputs, window and training recipe (no separate tuning). XGBoost has no such
    # recipe, so it gets the same inputs/window and the library-default hyperparameters.
    main_runs = {
        "MLP": {**lk_train, "model.name": "mlp"},
        "KAN": {**lk_train, "model.name": "kan"},
        "TCN": {**lk_train, "model.name": "tcn"},
        "BiGRU": {**lk_train, "model.name": "bigru"},
        "XGBoost": {"model.name": "xgboost", "data.window_k": k_ctx, "model.xgb_params": XGB_DEFAULT},
    }
    # LithoKAN (run name E_dual_mem): dual-grid KAN encoder + latent-memory cross-attention.
    full = {**lk_train, **lk_arch, "model.name": "lithokan", "model.encoder": "dual", "model.memory": "learned"}
    main_runs["E_dual_mem"] = full
    main_runs["C_dual"] = {**full, "model.memory": "off"}      # LithoKAN without the memory (ablation row E1)

    def suite(name, runs, ref=None):
        d = {"suite": name, "seeds": SEEDS, "base": dict(BUDGET), "runs": runs}
        if isinstance(ref, list):
            d["reference_from"] = ref
        elif ref:
            d["reference_from"] = {"name": ref, "suite": "main", "run": "E_dual_mem"}
        json.dump(d, open(f"configs/suites/{name}.json", "w"), indent=2)
        print(f"{name}: {len(runs)} configs x {len(SEEDS)} seeds")

    suite("main", main_runs)
    # One-change-at-a-time ablation of LithoKAN; E and E1 are linked from the main suite.
    suite("ablation_e", {
        "E2_coarse_mem": {**full, "model.encoder": "coarse"},
        "E3_fine_mem": {**full, "model.encoder": "fine"},
        "E4_matched_mem": {**full, "model.encoder": "matched"},
        "E5_mlp_enc_mem": {**full, "model.encoder": "mlp"},
        "E6_mem_to_ffn": {**full, "model.memory": "ffn"},
        "E7_frozen_mem": {**full, "model.memory": "frozen"},
    }, ref=[{"name": "E_LithoKAN", "suite": "main", "run": "E_dual_mem"},
            {"name": "E1_no_memory", "suite": "main", "run": "C_dual"}])
    suite("inputs", {
        "LithoKAN_center_only": {**full, "data.window_k": 0},
        "KAN_center_only": {**lk_train, "model.name": "kan", "data.window_k": 0},
        "MLP_center_only": {**lk_train, "model.name": "mlp", "data.window_k": 0},
        "XGBoost_center_only": {"model.name": "xgboost", "data.window_k": 0, "model.xgb_params": XGB_DEFAULT},
        "LithoKAN_raw_logs": {**full, "data.feature_groups": ["raw", "missing"]},
        "LithoKAN_raw_loc_strat": {**full, "data.feature_groups": ["raw", "missing", "location", "strat"]},
        "LithoKAN_no_deriv": {**full, "data.feature_groups": without("deriv")},
        "LithoKAN_no_rolling": {**full, "data.feature_groups": without("rolling")},
        "LithoKAN_no_petro": {**full, "data.feature_groups": without("petro", "pernorm")},
        "LithoKAN_no_strat": {**full, "data.feature_groups": without("strat")},
        "LithoKAN_no_location": {**full, "data.feature_groups": without("location")},
        "LithoKAN_no_logdrop": {**full, "train.log_dropout": 0.0},
        "LithoKAN_no_ema": {**full, "train.ema_decay": 0.0},
    }, ref="LithoKAN_full")
    suite("balancing", {
        "U": {**full, "train.undersample_frac": 0.75},
        "S": {**full, "train.smote": True},
        "W": {**full, "train.loss_weight": "balanced"},
        "US": {**full, "train.undersample_frac": 0.75, "train.smote": True},
        "UW": {**full, "train.undersample_frac": 0.75, "train.loss_weight": "balanced"},
        "SW": {**full, "train.smote": True, "train.loss_weight": "balanced"},
        "USW_submitted": {**full, "train.undersample_frac": 0.75, "train.smote": True,
                          "train.loss_weight": "balanced", "train.label_smoothing": 0.1},
        "W_sqrt": {**full, "train.loss_weight": "sqrt"},
        "class_aware": {**full, "train.sampler": "class_aware", "train.sampler_alpha": 0.5},
        "S_within_well": {**full, "train.smote": True, "train.smote_within_well": True},
        "S_k1": {**full, "train.smote": True, "train.smote_k": 1},
        "S_k5": {**full, "train.smote": True, "train.smote_k": 5},
    }, ref="none")
    sens = {f"slots_{m}": {**full, "model.memory_slots": m} for m in [12, 16, 32, 64]}
    sens.update({f"window_{2 * k + 1}": {**full, "data.window_k": k} for k in [1, 3, 7, 15] if k != k_ctx})
    sens.update({f"heads_{h}": {**full, "model.num_heads": h} for h in [2, 4, 8] if h != full.get("model.num_heads", 4)})
    sens.update({"grid_6_12": {**full, "model.grid_coarse": 6, "model.grid_fine": 12},
                 "grid_24_48": {**full, "model.grid_coarse": 24, "model.grid_fine": 48}})
    suite("sensitivity", sens, ref="selected")
    cv = {}
    for f in range(5):
        for m, ov in [("LithoKAN", full), ("MLP", main_runs["MLP"]), ("KAN", main_runs["KAN"]),
                      ("TCN", main_runs["TCN"]), ("BiGRU", main_runs["BiGRU"]), ("XGBoost", main_runs["XGBoost"])]:
            cv[f"{m}_fold{f}"] = {**ov, "data.protocol": "cv5", "data.fold": f}
    json.dump({"suite": "cv5", "seeds": [42], "base": dict(BUDGET), "runs": cv}, open("configs/suites/cv5.json", "w"), indent=1)
    print(f"cv5: {len(cv)} configs")


if __name__ == "__main__":
    main()
