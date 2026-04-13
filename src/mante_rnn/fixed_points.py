from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import ManteConfig
from .model import ManteRNN


@dataclass
class FixedPointResult:
    states: torch.Tensor
    outputs: torch.Tensor
    eigenvalues: torch.Tensor


@torch.no_grad()
def approximate_fixed_points(
    model: ManteRNN,
    config: ManteConfig,
    context: int,
    num_seeds: int = 8,
    relax_steps: int = 400,
) -> torch.Tensor:

    device = torch.device(config.device)
    sensory_free = torch.zeros(num_seeds, config.input_size, device=device)
    if context == 0:
        sensory_free[:, 2] = 1.0
    else:
        sensory_free[:, 3] = 1.0

    x = torch.randn(num_seeds, config.hidden_size, device=device) * 0.5
    model.eval()
    for _ in range(relax_steps):
        x, _, _ = model.step(x, sensory_free)
    return x


def jacobian_at_state(model: ManteRNN, config: ManteConfig, state: torch.Tensor, context: int) -> torch.Tensor:
    state = state.detach().clone().reshape(1, -1).requires_grad_(True)
    u = torch.zeros(1, config.input_size, device=state.device)
    if context == 0:
        u[:, 2] = 1.0
    else:
        u[:, 3] = 1.0

    def step_fn(current_state: torch.Tensor) -> torch.Tensor:
        next_state, _, _ = model.step(current_state, u)
        return next_state.squeeze(0)

    jacobian = torch.autograd.functional.jacobian(step_fn, state.squeeze(0))
    if not isinstance(jacobian, torch.Tensor):
        raise TypeError("Jacobian computation returned a non-tensor value")
    return jacobian


def analyze_fixed_points(
    model: ManteRNN,
    config: ManteConfig,
    context: int,
    num_seeds: int = 8,
) -> FixedPointResult:
    states = approximate_fixed_points(model=model, config=config, context=context, num_seeds=num_seeds)
    outputs = torch.tanh(states) @ model.w_out + model.out_bias
    jacobian = jacobian_at_state(model, config, states[:1], context)
    eigenvalues = torch.linalg.eigvals(jacobian)
    return FixedPointResult(
        states=states.detach(),
        outputs=outputs.squeeze(-1).detach(),
        eigenvalues=eigenvalues.detach(),
    )
