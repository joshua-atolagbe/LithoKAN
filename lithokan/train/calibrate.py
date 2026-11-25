"""Post-hoc temperature scaling (Guo et al., 2017).

Fitted AFTER training with the classifier frozen, on validation wells only
(natural class frequencies), by minimising NLL over log T. A positive scalar
T preserves the argmax, so accuracy / F1 / penalty are unchanged; only the
confidence changes. Calibration is then evaluated on the blind test wells.
"""
import numpy as np
import torch


def fit_temperature(logits: np.ndarray, y: np.ndarray, max_iter: int = 200) -> float:
    z = torch.as_tensor(logits, dtype=torch.float64)
    t = torch.as_tensor(y, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(z / log_t.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())
