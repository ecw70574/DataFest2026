"""
Multi-Layer Perceptron (MLP) — PyTorch
Configurable architecture, supports classification & regression.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
import numpy as np


# ─────────────────────────────────────────────
# 1. MODEL
# ─────────────────────────────────────────────

class MLP(nn.Module):
    """
    Flexible MLP with configurable hidden layers, activation, dropout, and batch norm.

    Args:
        input_dim   : number of input features
        hidden_dims : list of hidden layer sizes, e.g. [128, 64, 32]
        output_dim  : number of output units (1 for binary/regression, C for multiclass)
        activation  : 'relu' | 'leaky_relu' | 'tanh' | 'gelu'
        dropout     : dropout probability (0 = disabled)
        batch_norm  : whether to add BatchNorm after each hidden layer
        task        : 'binary' | 'multiclass' | 'regression'
    """

    ACTIVATIONS = {
        "relu":       nn.ReLU,
        "leaky_relu": nn.LeakyReLU,
        "tanh":       nn.Tanh,
        "gelu":       nn.GELU,
    }

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        output_dim: int = 1,
        activation: str = "relu",
        dropout: float = 0.3,
        batch_norm: bool = True,
        task: str = "binary",
    ):
        super().__init__()
        self.task = task
        act_fn = self.ACTIVATIONS[activation]

        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            if batch_norm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(act_fn())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h

        layers.append(nn.Linear(in_dim, output_dim))

        # Output activation baked in for convenience
        if task == "binary":
            layers.append(nn.Sigmoid())
        elif task == "multiclass":
            pass  # use CrossEntropyLoss, which expects raw logits
        # regression: no activation

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────
# 2. TRAINER
# ─────────────────────────────────────────────

class Trainer:
    def __init__(self, model: MLP, lr: float = 1e-3, weight_decay: float = 1e-4):
        self.model = model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        if model.task == "binary":
            self.criterion = nn.BCELoss()
        elif model.task == "multiclass":
            self.criterion = nn.CrossEntropyLoss()
        else:
            self.criterion = nn.MSELoss()

        self.optimizer = optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, patience=5, factor=0.5, verbose=False
        )

    def _step(self, loader: DataLoader, train: bool) -> float:
        self.model.train(train)
        total_loss = 0.0
        with torch.set_grad_enabled(train):
            for X_batch, y_batch in loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                preds = self.model(X_batch)

                if self.model.task == "binary":
                    loss = self.criterion(preds.squeeze(), y_batch.float())
                elif self.model.task == "multiclass":
                    loss = self.criterion(preds, y_batch.long())
                else:
                    loss = self.criterion(preds.squeeze(), y_batch.float())

                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                total_loss += loss.item() * X_batch.size(0)
        return total_loss / len(loader.dataset)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 50,
        verbose: bool = True,
    ) -> dict:
        history = {"train_loss": [], "val_loss": []}
        for epoch in range(1, epochs + 1):
            train_loss = self._step(train_loader, train=True)
            val_loss   = self._step(val_loader,   train=False)
            self.scheduler.step(val_loss)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            if verbose and (epoch % 10 == 0 or epoch == 1):
                print(f"Epoch {epoch:3d}/{epochs} | train={train_loss:.4f}  val={val_loss:.4f}")
        return history

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict:
        self.model.eval()
        all_preds, all_labels = [], []
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(self.device)
            preds = self.model(X_batch).cpu()
            all_preds.append(preds)
            all_labels.append(y_batch)
        preds  = torch.cat(all_preds)
        labels = torch.cat(all_labels)

        metrics = {}
        if self.model.task == "binary":
            predicted = (preds.squeeze() > 0.5).float()
            metrics["accuracy"] = (predicted == labels).float().mean().item()
        elif self.model.task == "multiclass":
            predicted = preds.argmax(dim=1)
            metrics["accuracy"] = (predicted == labels).float().mean().item()
        else:
            metrics["mse"] = nn.MSELoss()(preds.squeeze(), labels.float()).item()
        return metrics


# ─────────────────────────────────────────────
# 3. DEMO (binary classification)
# ─────────────────────────────────────────────

def make_loaders(X, y, val_frac=0.2, batch_size=64):
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)
    dataset = TensorDataset(X_t, y_t)
    n_val   = int(len(dataset) * val_frac)
    train_ds, val_ds = random_split(dataset, [len(dataset) - n_val, n_val])
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds,   batch_size=batch_size),
    )


if __name__ == "__main__":
    # Synthetic dataset
    X, y = make_classification(
        n_samples=2000, n_features=20, n_informative=10,
        n_classes=2, random_state=42,
    )
    X = StandardScaler().fit_transform(X)

    train_loader, val_loader = make_loaders(X, y)

    model = MLP(
        input_dim=20,
        hidden_dims=[128, 64, 32],
        output_dim=1,
        activation="relu",
        dropout=0.3,
        batch_norm=True,
        task="binary",
    )
    print(model)
    print(f"\nParameters: {sum(p.numel() for p in model.parameters()):,}\n")

    trainer = Trainer(model, lr=1e-3, weight_decay=1e-4)
    trainer.fit(train_loader, val_loader, epochs=50)

    metrics = trainer.evaluate(val_loader)
    print(f"\nVal metrics: {metrics}")
