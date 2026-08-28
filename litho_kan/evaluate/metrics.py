import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def penalty_score(y_true, y_pred, A: np.ndarray) -> float:
    """Official FORCE 2020 penalty score: mean of -A[true, pred] over all rows."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    S = 0.0
    for i in range(y_true.shape[0]):
        if y_true[i] < A.shape[0] and y_pred[i] < A.shape[1]:
            S -= A[y_true[i], y_pred[i]]
    return S / y_true.shape[0]


def evaluate_preds(y_true, y_pred, penalty_matrix: np.ndarray = None) -> dict:
    """Print and return accuracy / precision / recall / F1 (+ penalty score if given)."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1: {metrics['f1']:.4f}")

    if penalty_matrix is not None:
        try:
            y_true_arr = y_true.values if hasattr(y_true, "values") else y_true
            metrics["penalty"] = penalty_score(y_true_arr, y_pred, penalty_matrix)
            print(f"Penalty Score: {metrics['penalty']:.4f}")
        except Exception as exc:  # noqa: BLE001
            print(f"Could not compute penalty score: {exc}")

    return metrics


def plot_conf_mat(y_true, y_pred, save_path: str = None):
    """Row-normalized confusion matrix heatmap."""
    conf_mat = confusion_matrix(y_true, y_pred)
    cmn = conf_mat / conf_mat.sum(axis=1)[:, np.newaxis]

    fig, ax = plt.subplots(figsize=(15, 10))
    sns.heatmap(cmn, fmt=".2%", annot=True, ax=ax)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")

    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom + 0.5, top - 0.5)

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    return fig
