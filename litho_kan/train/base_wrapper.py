"""Shared scikit-learn-style training wrapper.

"""
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler


class BaseTorchClassifierWrapper:
    #: subclasses may override to disable gradient clipping / label smoothing etc.
    grad_clip_norm: Optional[float] = 1.0
    label_smoothing: float = 0.0

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 256,
        epochs: int = 150,
        lr: float = 5e-4,
        batch_size: int = 512,
        device: Optional[str] = None,
        patience: int = 20,
        class_weights: Optional[Sequence[float]] = None,
        weight_decay: float = 1e-3,
        verbose_every: int = 10,
    ):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.patience = patience
        self.class_weights = class_weights
        self.weight_decay = weight_decay
        self.verbose_every = verbose_every

        self.scaler = RobustScaler(quantile_range=(5, 95))
        self.model: Optional[nn.Module] = None
        self.best_model_state = None
        self.classes_ = np.arange(output_dim)

    # --- subclasses implement this ---
    def build_model(self) -> nn.Module:
        raise NotImplementedError

    def _model_name(self) -> str:
        return self.__class__.__name__

    # --- subclasses may extend this to persist extra architecture hyperparams
    # (e.g. grid_size/spline_order for KAN, knowledge_slots for LithoKAN) ---
    def _init_kwargs(self) -> dict:
        return dict(
            input_dim=self.input_dim,
            output_dim=self.output_dim,
            hidden_dim=self.hidden_dim,
        )

    def save(self, path: str) -> None:
        """Save the trained model weights + fitted scaler + architecture
        hyperparams needed to reconstruct this wrapper via `.load(...)`."""
        if self.model is None:
            raise RuntimeError("Nothing to save - call .fit(X, y) first.")
        payload = {
            "class_name": self.__class__.__name__,
            "init_kwargs": self._init_kwargs(),
            "state_dict": self.model.state_dict(),
            "scaler": self.scaler,
        }
        torch.save(payload, path)
        print(f"Saved {self._model_name()} checkpoint to '{path}'")

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "BaseTorchClassifierWrapper":
        """Reconstruct a fitted wrapper (model + scaler) from a checkpoint
        saved by `.save(...)`. Call `cls` = the same wrapper class used to
        train it (e.g. `LithoKANClassifierWrapper.load(...)`), or use
        `litho_kan.inference.load_wrapper(path)` to auto-detect the class."""
        payload = torch.load(path, map_location=device or "cpu", weights_only=False)
        init_kwargs = dict(payload["init_kwargs"])
        if device:
            init_kwargs["device"] = device
        wrapper = cls(**init_kwargs)
        wrapper.scaler = payload["scaler"]
        wrapper.model = wrapper.build_model().to(wrapper.device)
        wrapper.model.load_state_dict(payload["state_dict"])
        wrapper.model.eval()
        return wrapper

    def fit(self, X, y):
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)

        X_tensor = torch.FloatTensor(X_scaled)
        y_tensor = torch.LongTensor(np.asarray(y))

        self.model = self.build_model().to(self.device)

        if self.class_weights is not None:
            weights = torch.FloatTensor(self.class_weights).to(self.device)
            criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=self.label_smoothing)
        else:
            criterion = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay, betas=(0.9, 0.999)
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2, eta_min=1e-6
        )

        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True, pin_memory=True, num_workers=0
        )

        best_loss = float("inf")
        patience_counter = 0

        print(f"Training {self._model_name()} on {self.device}...")

        for epoch in range(self.epochs):
            self.model.train()
            total_loss, correct, total = 0.0, 0, 0

            for batch_X, batch_y in loader:
                batch_X = batch_X.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)

                optimizer.zero_grad()
                output = self.model(batch_X)
                loss = criterion(output, batch_y)
                loss.backward()

                if self.grad_clip_norm is not None:
                    nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip_norm)

                optimizer.step()

                total_loss += loss.item()
                _, predicted = torch.max(output, 1)
                correct += (predicted == batch_y).sum().item()
                total += batch_y.size(0)

            avg_loss = total_loss / len(loader)
            train_acc = correct / total
            scheduler.step()

            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
                self.best_model_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                patience_counter += 1

            if (epoch + 1) % self.verbose_every == 0:
                lr_now = optimizer.param_groups[0]["lr"]
                print(
                    f"Epoch {epoch + 1}/{self.epochs}, Loss: {avg_loss:.4f}, "
                    f"Train Acc: {train_acc:.4f}, LR: {lr_now:.6f}"
                )

            if patience_counter >= self.patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)

        if "cuda" in self.device:
            torch.cuda.empty_cache()

        return self

    def predict(self, X):
        self.model.eval()
        X_scaled = self.scaler.transform(X)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)
        predictions = []

        with torch.no_grad():
            for i in range(0, len(X_scaled), self.batch_size):
                batch = X_scaled[i : i + self.batch_size]
                X_tensor = torch.FloatTensor(batch).to(self.device)
                outputs = self.model(X_tensor)
                _, predicted = torch.max(outputs, 1)
                predictions.append(predicted.cpu())

        return torch.cat(predictions).numpy()

    def predict_proba(self, X):
        self.model.eval()
        X_scaled = self.scaler.transform(X)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)
        probs_list = []

        with torch.no_grad():
            for i in range(0, len(X_scaled), self.batch_size):
                batch = X_scaled[i : i + self.batch_size]
                X_tensor = torch.FloatTensor(batch).to(self.device)
                outputs = self.model(X_tensor)
                probs = torch.softmax(outputs, dim=1)
                probs_list.append(probs.cpu())

        return torch.cat(probs_list).numpy()
