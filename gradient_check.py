"""
Test of the backpropagation of the two-hidden-layer MLP (mlp.MLP2, exp13).

Compares the gradient computed by backpropagation with the numerical gradient
(central differences) of the squared error, on all the weights. With momentum 0
and rate 1, the update made by backpropagate is exactly -gradient.
Relative error below 1e-5 on all the weights = correct backprop.

Usage:  python gradient_check.py
"""

import copy

import numpy as np

from mlp import MLP2

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(20, 5)), rng.uniform(0.1, 0.9, size=(20, 1))
network = MLP2(5, 4, 3, 1, 7)

r = copy.deepcopy(network)
r.backpropagate(X, Y, 1.0, 0.0)
worst = 0.0
for name in MLP2.WEIGHTS:
    analytic = getattr(network, name) - getattr(r, name)
    P = getattr(network, name)
    num = np.zeros_like(P)
    for i in np.ndindex(P.shape):
        orig = P[i]
        P[i] = orig + 1e-6
        e1 = network.squared_error(X, Y)
        P[i] = orig - 1e-6
        e2 = network.squared_error(X, Y)
        P[i] = orig
        num[i] = (e1 - e2) / 2e-6
    rel = np.abs(analytic - num).max() / (np.abs(num).max() + 1e-12)
    worst = max(worst, rel)
    print(f"{name}: maximum relative error {rel:.2e}")
print("OK" if worst < 1e-5 else "FAILED")
