"""
-------------
Visualize the learned B-spline activation functions inside a trained
KANLinear layer, and print an interpretability summary.

"""
import numpy as np
import matplotlib.pyplot as plt


def plot_layer_splines(kan_layer, feature_names=None, output_names=None,
                        max_inputs=12, max_outputs=6, title=None):
    """Grid of learned spline curves for a KANLinear layer.
    Rows = output units, Cols = input features (both capped for readability).
    """
    n_in = min(kan_layer.in_features, max_inputs)
    n_out = min(kan_layer.out_features, max_outputs)

    fig, axes = plt.subplots(n_out, n_in, figsize=(2.2 * n_in, 2.0 * n_out), squeeze=False)
    for o in range(n_out):
        for i in range(n_in):
            x, y = kan_layer.evaluate_spline_curve(i, o)
            ax = axes[o][i]
            ax.plot(x, y, lw=1.5)
            ax.axhline(0, color='gray', lw=0.5, ls='--')
            ax.set_xticks([]); ax.set_yticks([])
            if o == 0:
                label = feature_names[i] if feature_names else f"x{i}"
                ax.set_title(label, fontsize=8)
            if i == 0:
                olabel = output_names[o] if output_names else f"y{o}"
                ax.set_ylabel(olabel, fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def feature_importance_from_splines(kan_layer, feature_names=None):
    """A simple, model-native importance score: the total variance of each
    input's learned spline curves across all output units. A feature whose
    curves are flat for every output contributes ~0 variance and is
    effectively unused by this layer -- this is a direct, non-approximated
    read of what the layer learned (contrast with permutation importance,
    which is a post-hoc probe)."""
    n_in = kan_layer.in_features
    n_out = kan_layer.out_features
    scores = np.zeros(n_in)
    for i in range(n_in):
        var_sum = 0.0
        for o in range(n_out):
            _, y = kan_layer.evaluate_spline_curve(i, o)
            var_sum += np.var(y)
        scores[i] = var_sum
    names = feature_names if feature_names else [f"x{i}" for i in range(n_in)]
    order = np.argsort(scores)[::-1]
    return [(names[i], float(scores[i])) for i in order]


def print_interpretation_report(kan_layer, feature_names=None, top_k=10):
    ranked = feature_importance_from_splines(kan_layer, feature_names)
    print("Spline-based feature importance (higher = more learned curve variance):")
    for name, score in ranked[:top_k]:
        bar = "#" * max(1, int(40 * score / (ranked[0][1] + 1e-9)))
        print(f"  {name:>20s} | {bar} {score:.4f}")
    flat = [n for n, s in ranked if s < 1e-4]
    if flat:
        print(f"\n{len(flat)} feature(s) have essentially flat splines "
              f"(learned to be unused by this layer): {flat[:10]}"
              f"{' ...' if len(flat) > 10 else ''}")
