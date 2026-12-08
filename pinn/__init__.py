"""PINN in Action — package root."""

from .model import PINN, exact_solution, predict_grid
from .trainer import Job

__all__ = ["PINN", "exact_solution", "predict_grid", "Job"]
