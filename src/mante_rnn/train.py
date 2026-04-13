from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.adam import Adam

from .config import LuoHybridConfig, ManteConfig
from .model import LuoHybridModel, ManteRNN
from .task import Batch, VisualSwitchBatch, generate_batch, generate_visual_switch_batch, make_psychometric_grid


@dataclass
class TrainHistory:
    losses: list[float]
    accuracies: list[float]


@dataclass
class HybridTrainHistory:
    total_loss: list[float]
    choice_loss: list[float]
    feature_loss: list[float]
    luo_loss: list[float]
    eeg_loss: list[float]
    accuracies: list[float]
    switch_accuracies: list[float]
    repeat_accuracies: list[float]


def masked_mse(predictions: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    squared_error = (predictions - targets) ** 2
    return (squared_error * mask).sum() / mask.sum().clamp_min(1.0)


@torch.no_grad()
def final_choice_accuracy(logits: torch.Tensor, batch: Batch, decision_index: int) -> float:
    predictions = torch.sign(logits[decision_index, :, 0])
    predictions[predictions == 0.0] = 1.0
    return (predictions == batch.target_choice).float().mean().item()


def train_model(
    config: ManteConfig,
    steps: int = 600,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
) -> tuple[ManteRNN, TrainHistory]:
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    model = ManteRNN(config).to(config.device)
    optimizer = Adam(model.parameters(), lr=learning_rate)
    history = TrainHistory(losses=[], accuracies=[])
    generator = np.random.default_rng(config.seed)

    for step in range(steps):
        model.train()
        batch = generate_batch(config=config, batch_size=batch_size, generator=generator)
        _, _, logits = model(batch.inputs)
        loss = masked_mse(logits, batch.targets, batch.mask)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step % 25 == 0 or step == steps - 1:
            model.eval()
            eval_batch = generate_batch(config=config, batch_size=batch_size, generator=generator)
            _, _, eval_logits = model(eval_batch.inputs)
            accuracy = final_choice_accuracy(eval_logits, eval_batch, config.decision_index)
            history.losses.append(loss.item())
            history.accuracies.append(accuracy)

    return model, history


@torch.no_grad()
def evaluate_accuracy(model: ManteRNN, config: ManteConfig, batch: Batch | None = None) -> float:
    model.eval()
    if batch is None:
        batch = make_psychometric_grid(config=config, repeats_per_condition=8)
    _, _, logits = model(batch.inputs)
    return final_choice_accuracy(logits, batch, config.decision_index)


def masked_bce_with_logits(predictions: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    losses = F.binary_cross_entropy_with_logits(predictions, targets, reduction="none")
    return (losses * mask).sum() / mask.sum().clamp_min(1.0)


def compute_choice_targets(target_choice: torch.Tensor) -> torch.Tensor:
    return ((target_choice + 1.0) / 2.0).unsqueeze(-1)


def _safe_group_time_mean(values: torch.Tensor, group_mask: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
    weights = active_mask * group_mask[None, :]
    denom = weights.sum().clamp_min(1.0)
    return (values * weights).sum() / denom


def compute_feature_supervision_loss(batch: VisualSwitchBatch, outputs: dict[str, torch.Tensor]) -> torch.Tensor:
    stim_mask = batch.stim_on_mask
    targets = batch.feature_signs[None, :, :].expand_as(outputs["evidence_raw"])
    predictions = torch.tanh(outputs["evidence_raw"])
    loss = F.smooth_l1_loss(predictions, targets, reduction="none")
    return (loss * stim_mask).sum() / stim_mask.sum().clamp_min(1.0)


def compute_luo_loss(
    model: LuoHybridModel,
    batch: VisualSwitchBatch,
    outputs: dict[str, torch.Tensor],
    config: LuoHybridConfig,
) -> torch.Tensor:
    task_selector = F.one_hot(batch.task_id, num_classes=config.num_feature_dims).float()
    relevant_gate = (outputs["gate"] * task_selector[None, :, :]).sum(dim=-1)
    relevant_raw = (outputs["evidence_raw"].abs() * task_selector[None, :, :]).sum(dim=-1)
    relevant_gated = (outputs["evidence_gated"].abs() * task_selector[None, :, :]).sum(dim=-1)
    relevant_trace = (batch.frame_feature_trace * task_selector[None, :, :]).sum(dim=-1)
    target_kernel = relevant_trace * batch.target_choice[None, :]
    active_mask = batch.stim_on_mask[:, :, 0]
    switch_mask = batch.is_switch.float()
    repeat_mask = 1.0 - switch_mask

    early_start = batch.stim_on_index
    early_end = min(batch.total_steps, batch.stim_on_index + config.early_window_steps)
    late_start = min(batch.total_steps, batch.stim_on_index + config.late_window_start_steps)
    late_end = min(batch.total_steps, batch.stim_on_index + config.late_window_end_steps)

    early_gate = relevant_gate[early_start:early_end]
    late_gate = relevant_gate[late_start:late_end]
    early_raw = relevant_raw[early_start:early_end]
    early_gated = relevant_gated[early_start:early_end]
    early_target_kernel = target_kernel[early_start:early_end]
    late_target_kernel = target_kernel[late_start:late_end]
    early_active = active_mask[early_start:early_end]
    late_active = active_mask[late_start:late_end]

    if switch_mask.sum() < 1 or repeat_mask.sum() < 1:
        return outputs["logits"].new_zeros(())

    per_task_losses = []
    for current_task in range(config.num_tasks):
        task_mask = (batch.task_id == current_task).float()
        task_switch = switch_mask * task_mask
        task_repeat = repeat_mask * task_mask
        if task_switch.sum() < 1 or task_repeat.sum() < 1:
            continue

        early_switch_gate = _safe_group_time_mean(early_gate, task_switch, early_active)
        early_repeat_gate = _safe_group_time_mean(early_gate, task_repeat, early_active)
        late_switch_gate = _safe_group_time_mean(late_gate, task_switch, late_active)
        early_switch_raw = _safe_group_time_mean(early_raw, task_switch, early_active)
        early_switch_gated = _safe_group_time_mean(early_gated, task_switch, early_active)
        early_repeat_kernel = _safe_group_time_mean(early_target_kernel, task_repeat, early_active)
        early_switch_kernel = _safe_group_time_mean(early_target_kernel, task_switch, early_active)
        late_repeat_kernel = _safe_group_time_mean(late_target_kernel, task_repeat, late_active)
        late_switch_kernel = _safe_group_time_mean(late_target_kernel, task_switch, late_active)

        gate_drop_loss = F.relu(config.switch_gate_margin - (early_repeat_gate - early_switch_gate))
        recovery_loss = F.relu(config.recovery_margin - (late_switch_gate - early_switch_gate))
        evidence_drop_loss = F.relu(config.evidence_drop_margin - (early_switch_raw - early_switch_gated))
        early_kernel_gap = early_repeat_kernel - early_switch_kernel
        late_kernel_gap = late_repeat_kernel - late_switch_kernel
        kernel_gap_loss = F.relu(config.target_kernel_margin - early_kernel_gap)
        kernel_recovery_loss = F.relu(config.target_kernel_recovery_margin - (early_kernel_gap - late_kernel_gap))
        per_task_losses.append(
            gate_drop_loss
            + recovery_loss
            + evidence_drop_loss
            + kernel_gap_loss
            + kernel_recovery_loss
        )

    if not per_task_losses:
        task_loss = outputs["logits"].new_zeros(())
    else:
        task_loss = torch.stack(per_task_losses).mean()

    pair_ids = torch.arange(config.num_tasks * config.num_tasks, device=outputs["logits"].device)
    prev_ids = torch.div(pair_ids, config.num_tasks, rounding_mode='floor')
    curr_ids = pair_ids % config.num_tasks
    alpha_values = model.gate.recovery_alpha(prev_ids, curr_ids)

    mixing = torch.tensor(config.feature_basis_mixing, dtype=alpha_values.dtype, device=alpha_values.device)
    norm = torch.norm(mixing, dim=1, keepdim=True).clamp_min(1e-6)
    normalized = mixing / norm
    overlap = torch.abs(normalized @ normalized.T)
    overlap = overlap - torch.diag_embed(torch.diagonal(overlap))
    offdiag_mask = (prev_ids != curr_ids).float()
    target_alpha = config.gate_alpha_max - overlap.reshape(-1) * (config.gate_alpha_max - config.gate_alpha_min)
    overlap_loss = ((alpha_values - target_alpha) ** 2 * offdiag_mask).sum() / offdiag_mask.sum().clamp_min(1.0)
    return task_loss + config.pair_alpha_overlap_weight * overlap_loss


def compute_eeg_loss(batch: VisualSwitchBatch, outputs: dict[str, torch.Tensor]) -> torch.Tensor:
    eeg_pred = outputs.get("eeg_pred")
    if eeg_pred is None or batch.eeg_target is None or batch.eeg_mask is None:
        return outputs["logits"].new_zeros(())
    errors = (eeg_pred - batch.eeg_target) ** 2
    return (errors * batch.eeg_mask).sum() / batch.eeg_mask.sum().clamp_min(1.0)


@torch.no_grad()
def final_visual_choice_accuracy(outputs: dict[str, torch.Tensor], batch: VisualSwitchBatch) -> float:
    decision_logits = (outputs["logits"] * batch.decision_mask).sum(dim=0).squeeze(-1)
    predictions = (torch.sigmoid(decision_logits) > 0.5).float()
    targets = ((batch.target_choice + 1.0) / 2.0).float()
    return (predictions == targets).float().mean().item()


@torch.no_grad()
def final_visual_choice_breakdown(outputs: dict[str, torch.Tensor], batch: VisualSwitchBatch) -> dict[str, float]:
    decision_logits = (outputs["logits"] * batch.decision_mask).sum(dim=0).squeeze(-1)
    predictions = (torch.sigmoid(decision_logits) > 0.5).float()
    targets = ((batch.target_choice + 1.0) / 2.0).float()
    correct = (predictions == targets).float()
    switch_mask = batch.is_switch.float()
    repeat_mask = 1.0 - switch_mask
    switch_acc = float((correct * switch_mask).sum().item() / max(1.0, switch_mask.sum().item()))
    repeat_acc = float((correct * repeat_mask).sum().item() / max(1.0, repeat_mask.sum().item()))
    return {
        "overall": float(correct.mean().item()),
        "switch": switch_acc,
        "repeat": repeat_acc,
    }


def train_visual_switch_model(
    config: LuoHybridConfig,
    steps: int = 200,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
) -> tuple[LuoHybridModel, HybridTrainHistory]:
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    model = LuoHybridModel(config).to(config.device)
    optimizer = Adam(model.parameters(), lr=learning_rate)
    history = HybridTrainHistory(
        total_loss=[],
        choice_loss=[],
        feature_loss=[],
        luo_loss=[],
        eeg_loss=[],
        accuracies=[],
        switch_accuracies=[],
        repeat_accuracies=[],
    )
    generator = np.random.default_rng(config.seed)

    for step in range(steps):
        model.train()
        batch = generate_visual_switch_batch(config=config, batch_size=batch_size, generator=generator)
        outputs = model(batch)

        choice_targets = torch.zeros_like(outputs["logits"])
        choice_targets.scatter_(0, batch.decision_index.view(1, -1, 1).expand(1, batch_size, 1), compute_choice_targets(batch.target_choice).unsqueeze(0))
        choice_loss = masked_bce_with_logits(outputs["logits"], choice_targets, batch.decision_mask)
        feature_loss = compute_feature_supervision_loss(batch, outputs)
        luo_loss = compute_luo_loss(model, batch, outputs, config)
        eeg_loss = compute_eeg_loss(batch, outputs)

        total_loss = (
            config.decision_loss_weight * choice_loss
            + config.feature_loss_weight * feature_loss
            + config.luo_loss_weight * luo_loss
            + config.eeg_loss_weight * eeg_loss
        )

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step % config.eval_every == 0 or step == steps - 1:
            model.eval()
            eval_batch = generate_visual_switch_batch(config=config, batch_size=batch_size, generator=generator)
            eval_outputs = model(eval_batch)
            breakdown = final_visual_choice_breakdown(eval_outputs, eval_batch)
            history.total_loss.append(float(total_loss.item()))
            history.choice_loss.append(float(choice_loss.item()))
            history.feature_loss.append(float(feature_loss.item()))
            history.luo_loss.append(float(luo_loss.item()))
            history.eeg_loss.append(float(eeg_loss.item()))
            history.accuracies.append(breakdown["overall"])
            history.switch_accuracies.append(breakdown["switch"])
            history.repeat_accuracies.append(breakdown["repeat"])

    return model, history


@torch.no_grad()
def evaluate_visual_switch_accuracy(
    model: LuoHybridModel,
    config: LuoHybridConfig,
    batch: VisualSwitchBatch | None = None,
) -> float:
    model.eval()
    if batch is None:
        batch = generate_visual_switch_batch(config=config, batch_size=32)
    outputs = model(batch)
    return final_visual_choice_accuracy(outputs, batch)
