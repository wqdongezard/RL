from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from evox.core import Problem

from src.core.problem import ConstrainedProblem


@dataclass
class TensorEvaluation:
    objective: torch.Tensor
    violation: torch.Tensor
    normalized_violation: torch.Tensor
    feasible: torch.Tensor


class TorchProblemAdapter:
    """Evaluate legacy scalar constrained problems through an EvoX boundary.

    The current benchmark catalogue is defined with NumPy scalar callables.
    This adapter preserves its formulas exactly while presenting batched tensor
    inputs and device-local outputs to the evolutionary kernel.
    """

    def __init__(self, problem: ConstrainedProblem) -> None:
        self.problem = problem

    def evaluate(self, population: torch.Tensor) -> TensorEvaluation:
        if population.ndim != 2 or population.shape[1] != self.problem.dim:
            raise ValueError(f"Expected population shape [n, {self.problem.dim}], got {tuple(population.shape)}")

        device = population.device
        dtype = population.dtype
        values = population.detach().to(device="cpu", dtype=torch.float64).numpy()
        evaluations = [self.problem.evaluate(row) for row in values]
        normalized = [self.problem.normalized_violation(row) for row in values]
        return TensorEvaluation(
            objective=torch.tensor([item.objective for item in evaluations], device=device, dtype=dtype),
            violation=torch.tensor([item.violation for item in evaluations], device=device, dtype=dtype),
            normalized_violation=torch.tensor(normalized, device=device, dtype=dtype),
            feasible=torch.tensor([item.feasible for item in evaluations], device=device, dtype=torch.bool),
        )


class EvoXConstrainedProblem(Problem):
    """EvoX `Problem` facade returning objective and constraint violation."""

    def __init__(self, problem: ConstrainedProblem) -> None:
        super().__init__()
        self.adapter = TorchProblemAdapter(problem)

    def evaluate(self, population: torch.Tensor) -> torch.Tensor:
        result = self.adapter.evaluate(population)
        return torch.stack((result.objective, result.violation), dim=1)
