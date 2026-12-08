"""Physics-Informed Neural Network for the 1D heat equation.

PDE:      u_t = alpha * u_xx,   x in [0, 1], t in [0, 1]
Initial:  u(x, 0) = sin(pi * x)
Boundary: u(0, t) = u(1, t) = 0

Exact solution: u(x, t) = sin(pi * x) * exp(-alpha * pi^2 * t)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class PINN(nn.Module):
    """A small tanh MLP mapping (x, t) -> u."""

    def __init__(self, width: int = 64, depth: int = 4) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = 2
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, width))
            layers.append(nn.Tanh())
            in_dim = width
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # Normalise inputs from [0, 1] to [-1, 1] for better conditioning.
        z = torch.cat([x * 2.0 - 1.0, t * 2.0 - 1.0], dim=1)
        return self.net(z)


def exact_solution(x: torch.Tensor, t: torch.Tensor, alpha: float) -> torch.Tensor:
    return torch.sin(math.pi * x) * torch.exp(-alpha * math.pi**2 * t)


def predict_grid(
    model: PINN,
    alpha: float,
    nx: int = 96,
    nt: int = 80,
) -> dict:
    """Evaluate the PINN and the exact solution on a regular grid.

    Grids are returned transposed to ``[nt][nx]`` (rows = time, columns = space)
    so the frontend can paint a heatmap row by row.
    """
    model.eval()
    with torch.no_grad():
        xs = torch.linspace(0.0, 1.0, nx)
        ts = torch.linspace(0.0, 1.0, nt)
        grid_x, grid_t = torch.meshgrid(xs, ts, indexing="ij")
        u = model(grid_x.reshape(-1, 1), grid_t.reshape(-1, 1)).reshape(nx, nt)
        u = u.T.contiguous()  # [nt, nx]

        true_x, true_t = torch.meshgrid(xs, ts, indexing="ij")
        u_true = exact_solution(true_x, true_t, alpha).reshape(nx, nt).T.contiguous()

        diff = u - u_true
        denom = torch.linalg.vector_norm(u_true).item()
        rel_l2 = torch.linalg.vector_norm(diff).item() / (denom if denom > 0 else 1.0)
        max_abs = diff.abs().max().item()

    return {
        "x": xs.tolist(),
        "t": ts.tolist(),
        "u": u.tolist(),
        "true": u_true.tolist(),
        "metrics": {"rel_l2": rel_l2, "max_abs": max_abs},
    }
