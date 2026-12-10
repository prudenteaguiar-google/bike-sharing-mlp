"""
Reference LSTM (exp19), in PyTorch.

The only network of this work that uses a machine learning library: it is an
external reference, like the models of Xin (2026), and a standard
implementation avoids doubts about implementation errors. The MLP stays in
the author's own NumPy code.

Input: X with shape (samples, window, inputs) -- the sequence of hours that
end at the predicted hour, assembled by the clock in 03_train_network.clock_windows.
Each step is the same input vector that the MLP receives for that hour.

    h_t = LSTM(x_1 .. x_window)       (1 layer, n_hidden units)
    y   = sigmoid(W h_window + b)     (same output and same target [0.1; 0.9] as the MLP)

Training in standard LSTM practice: Adam, mean squared error, mini-batches
shuffled at every epoch. The rate and the batch come from the parameter file;
the momentum does not apply (Adam has its own moments, with the PyTorch
defaults).

Reproducibility: the seed fixes the initialization (torch.manual_seed) and the
order of the batches (numpy). The number of threads is fixed (LSTM_THREADS,
default 3), because changing the number of threads can change the order of the
sums.
"""

import os

import numpy as np
import torch

torch.set_num_threads(int(os.environ.get("LSTM_THREADS", "3")))


class LSTMNetwork:

    def __init__(self, n_in: int, n_hidden: int, n_out: int, seed: int):
        torch.manual_seed(seed)
        self.seed = seed
        self.lstm = torch.nn.LSTM(n_in, n_hidden, batch_first=True)
        self.output = torch.nn.Linear(n_hidden, n_out)
        self.parameters = list(self.lstm.parameters()) + list(self.output.parameters())

    def _forward_tensor(self, X: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(X)
        return torch.sigmoid(self.output(h[:, -1]))

    def forward(self, X: np.ndarray) -> tuple[None, np.ndarray]:
        """(None, output) -- same interface as the MLP."""
        outputs = []
        with torch.no_grad():
            for i in range(0, len(X), 4096):
                outputs.append(self._forward_tensor(torch.from_numpy(np.ascontiguousarray(X[i:i + 4096]))).numpy())
        return None, np.vstack(outputs).astype(float)

    def error(self, X: np.ndarray, Y: np.ndarray) -> float:
        return float(((self.forward(X)[1] - Y) ** 2).mean())

    def _epoch(self, opt, X: torch.Tensor, Y: torch.Tensor, batch: int,
               rng: np.random.Generator) -> float:
        total, n = 0.0, len(X)
        order = torch.from_numpy(rng.permutation(n))
        for i in range(0, n, batch):
            b = order[i:i + batch]
            loss = ((self._forward_tensor(X[b]) - Y[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        return total / n

    def train(self, X: np.ndarray, Y: np.ndarray, epochs: int, rate: float,
              momentum: float, batch: int, min_error: float) -> tuple[list, bool]:
        """'epochs' fixed epochs; returns (training error curve, stopped by the minimum error)."""
        Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        Yt = torch.from_numpy(np.ascontiguousarray(Y, dtype=np.float32))
        opt = torch.optim.Adam(self.parameters, lr=rate)
        rng = np.random.default_rng(self.seed)
        curve = []
        for _ in range(epochs):
            curve.append(self._epoch(opt, Xt, Yt, batch, rng))
            if curve[-1] < min_error:
                return curve, True
        return curve, False

    def train_with_stopping(self, X: np.ndarray, Y: np.ndarray, X_mon: np.ndarray,
                            Y_mon: np.ndarray, epochs: int, rate: float, batch: int,
                            patience: int) -> tuple[list, int, bool]:
        """Trains with (X, Y) and monitors (X_mon, Y_mon) at every epoch.

        Returns (monitor curve, best epoch, stopped before the maximum). The final
        weights are those of the best epoch, as in the 'weights' mode of exp11.
        """
        Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        Yt = torch.from_numpy(np.ascontiguousarray(Y, dtype=np.float32))
        opt = torch.optim.Adam(self.parameters, lr=rate)
        rng = np.random.default_rng(self.seed)
        curve, best, best_error, saved = [], 0, np.inf, None
        for ep in range(1, epochs + 1):
            self._epoch(opt, Xt, Yt, batch, rng)
            curve.append(self.error(X_mon, Y_mon))
            if curve[-1] < best_error:
                best, best_error = ep, curve[-1]
                saved = [p.detach().clone() for p in self.parameters]
            elif ep - best >= patience:
                break
        with torch.no_grad():
            for p, g in zip(self.parameters, saved):
                p.copy_(g)
        return curve, best, len(curve) < epochs

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters)
