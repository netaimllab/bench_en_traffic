from __future__ import annotations

import copy
import random
from typing import Any, Sequence

import numpy as np


class TorchMLPClassifier:
    """Small sklearn-like tabular MLP with deterministic early stopping."""

    def __init__(
        self,
        *,
        hidden_dims: Sequence[int] = (256, 128),
        dropout: float = 0.2,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 2048,
        max_epochs: int = 30,
        patience: int = 5,
        device: str = "auto",
        deterministic: bool = True,
        random_state: int = 42,
    ) -> None:
        self.hidden_dims = tuple(int(value) for value in hidden_dims)
        self.dropout = float(dropout)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.device = str(device)
        self.deterministic = bool(deterministic)
        self.random_state = int(random_state)
        self.network_: Any | None = None
        self._network_state: dict[str, Any] | None = None

    def _torch(self):
        import torch

        return torch

    def _resolve_device(self) -> str:
        torch = self._torch()
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("MLP configuration requires CUDA, but CUDA is unavailable")
        return self.device

    def _new_network(self):
        torch = self._torch()
        layers: list[Any] = []
        width = int(self.n_features_in_)
        for hidden in self.hidden_dims:
            layers.extend(
                [
                    torch.nn.Linear(width, hidden),
                    torch.nn.ReLU(),
                    torch.nn.Dropout(self.dropout),
                ]
            )
            width = hidden
        layers.append(torch.nn.Linear(width, len(self.classes_)))
        return torch.nn.Sequential(*layers)

    def _ensure_network(self, device: str | None = None):
        if self.network_ is None:
            self.network_ = self._new_network()
            if self._network_state is None:
                raise RuntimeError("MLP has no fitted network state")
            self.network_.load_state_dict(self._network_state)
        target_device = device or self._resolve_device()
        self.network_.to(target_device)
        return self.network_

    def _encode_labels(self, labels: np.ndarray) -> np.ndarray:
        mapping = {label: index for index, label in enumerate(self.classes_)}
        try:
            return np.asarray([mapping[label] for label in labels], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"Unknown label passed to fitted MLP: {exc.args[0]!r}") from exc

    def fit(self, x: np.ndarray, y: np.ndarray):
        return self.fit_with_validation(x, y, None, None)

    def fit_with_validation(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_val: np.ndarray | None,
        y_val: np.ndarray | None,
    ):
        torch = self._torch()
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.n_features_in_ = int(x.shape[1])
        y_encoded = self._encode_labels(y)

        if x_val is None or y_val is None or len(x_val) == 0:
            rng = np.random.default_rng(self.random_state)
            order = rng.permutation(len(x))
            n_val = max(1, int(round(0.1 * len(x))))
            val_indices, train_indices = order[:n_val], order[n_val:]
            x_train, y_train = x[train_indices], y_encoded[train_indices]
            x_valid, y_valid = x[val_indices], y_encoded[val_indices]
        else:
            x_train, y_train = x, y_encoded
            y_val_array = np.asarray(y_val)
            known_validation = np.isin(y_val_array, self.classes_)
            if not np.any(known_validation):
                raise ValueError("MLP validation set has no labels observed in training")
            x_valid = np.asarray(x_val, dtype=np.float32)[known_validation]
            y_valid = self._encode_labels(y_val_array[known_validation])

        random.seed(self.random_state)
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)
        if self.deterministic:
            torch.use_deterministic_algorithms(True)
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.deterministic = True

        device = self._resolve_device()
        self.device_used_ = device
        self.network_ = self._new_network().to(device)

        counts = np.bincount(y_train, minlength=len(self.classes_)).astype(float)
        class_weights = len(y_train) / np.maximum(counts * len(self.classes_), 1.0)
        criterion = torch.nn.CrossEntropyLoss(
            weight=torch.as_tensor(class_weights, dtype=torch.float32, device=device)
        )
        optimizer = torch.optim.AdamW(
            self.network_.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        generator = torch.Generator()
        generator.manual_seed(self.random_state)
        dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(x_train),
            torch.from_numpy(y_train),
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
            pin_memory=device.startswith("cuda"),
        )
        x_valid_tensor = torch.as_tensor(x_valid, dtype=torch.float32, device=device)
        y_valid_tensor = torch.as_tensor(y_valid, dtype=torch.long, device=device)

        best_loss = float("inf")
        best_state: dict[str, Any] | None = None
        epochs_without_improvement = 0
        self.training_history_ = []
        for epoch in range(self.max_epochs):
            self.network_.train()
            running_loss = 0.0
            n_seen = 0
            for x_batch, y_batch in loader:
                x_batch = x_batch.to(device, non_blocking=True)
                y_batch = y_batch.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = self.network_(x_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.detach().cpu()) * len(x_batch)
                n_seen += len(x_batch)

            self.network_.eval()
            with torch.no_grad():
                val_loss = float(criterion(self.network_(x_valid_tensor), y_valid_tensor).cpu())
            train_loss = running_loss / max(n_seen, 1)
            self.training_history_.append(
                {"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss}
            )
            if val_loss < best_loss - 1e-6:
                best_loss = val_loss
                best_state = copy.deepcopy(self.network_.state_dict())
                self.best_epoch_ = epoch + 1
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    break

        if best_state is None:
            raise RuntimeError("MLP training did not produce a valid checkpoint")
        self.network_.load_state_dict(best_state)
        self.epochs_trained_ = len(self.training_history_)
        self.best_val_loss_ = best_loss
        self._network_state = {
            key: value.detach().cpu().clone() for key, value in best_state.items()
        }
        return self

    def torch_logits(self, tensor):
        network = self._ensure_network(str(tensor.device))
        network.eval()
        return network(tensor)

    def predict_class_indices(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(x), axis=1)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        torch = self._torch()
        device = self._resolve_device()
        network = self._ensure_network(device)
        network.eval()
        x = np.asarray(x, dtype=np.float32)
        outputs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(x), self.batch_size):
                batch = torch.as_tensor(
                    x[start : start + self.batch_size],
                    dtype=torch.float32,
                    device=device,
                )
                outputs.append(torch.softmax(network(batch), dim=1).cpu().numpy())
        return np.vstack(outputs) if outputs else np.empty((0, len(self.classes_)))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_class_indices(x)]

    def score(self, x: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(x) == np.asarray(y)))

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        if self.network_ is not None:
            state["_network_state"] = {
                key: value.detach().cpu().clone()
                for key, value in self.network_.state_dict().items()
            }
        state["network_"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
