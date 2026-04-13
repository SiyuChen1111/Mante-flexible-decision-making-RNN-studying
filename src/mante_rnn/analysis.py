from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .config import LuoHybridConfig, ManteConfig
from .model import LuoHybridModel, ManteRNN
from .task import Batch, VisualSwitchBatch, generate_visual_switch_batch, make_psychometric_grid


@dataclass
class AxisBundle:
    names: list[str]
    axes: torch.Tensor


def _sorted_signed_levels(values: np.ndarray) -> np.ndarray:
    return np.array(sorted(set(np.round(values, 6))), dtype=np.float32)


def build_task_axes(model: ManteRNN) -> AxisBundle:

    with torch.no_grad():
        choice = model.w_out[:, 0]
        color = model.w_in[:, 0]
        motion = model.w_in[:, 1]
        context = model.w_in[:, 3] - model.w_in[:, 2]
        stacked = torch.stack([choice, motion, color, context], dim=1)
        q, _ = torch.linalg.qr(stacked)
    return AxisBundle(names=["choice", "motion", "color", "context"], axes=q.T)


@torch.no_grad()
def collect_trajectories(model: ManteRNN, batch: Batch) -> torch.Tensor:
    xs, _, _ = model(batch.inputs)
    return xs


@torch.no_grad()
def project_trajectories(xs: torch.Tensor, axis_bundle: AxisBundle) -> torch.Tensor:
    return torch.einsum("tbh,ah->tba", xs, axis_bundle.axes)


@torch.no_grad()
def psychometric_summary(model: ManteRNN, config: ManteConfig, repeats_per_condition: int = 32) -> dict[str, np.ndarray]:
    batch = make_psychometric_grid(config=config, repeats_per_condition=repeats_per_condition)
    _, _, logits = model(batch.inputs)
    choices = torch.sign(logits[config.decision_index, :, 0]).cpu().numpy()
    choices[choices == 0.0] = 1.0

    motion = batch.motion_coherence.cpu().numpy()
    color = batch.color_coherence.cpu().numpy()
    context = batch.context.cpu().numpy()

    signed = _sorted_signed_levels(motion)
    out: dict[str, np.ndarray] = {"signed_levels": signed}
    for ctx_name, ctx_value in (("color_context", 0), ("motion_context", 1)):
        ctx_mask = context == ctx_value
        motion_curve = []
        color_curve = []
        for level in signed:
            motion_mask = ctx_mask & (np.isclose(motion, level))
            color_mask = ctx_mask & (np.isclose(color, level))
            motion_curve.append((choices[motion_mask] > 0).mean())
            color_curve.append((choices[color_mask] > 0).mean())
        out[f"{ctx_name}_motion_curve"] = np.asarray(motion_curve)
        out[f"{ctx_name}_color_curve"] = np.asarray(color_curve)
    return out


@torch.no_grad()
def mean_condition_projections(
    model: ManteRNN, config: ManteConfig, repeats_per_condition: int = 16
) -> dict[str, torch.Tensor | list[str]]:
    batch = make_psychometric_grid(config=config, repeats_per_condition=repeats_per_condition)
    axes = build_task_axes(model)
    projections = project_trajectories(collect_trajectories(model, batch), axes)
    motion = batch.motion_coherence.cpu().numpy()
    color = batch.color_coherence.cpu().numpy()
    context = batch.context.cpu().numpy()
    signed = _sorted_signed_levels(motion)
    summary: dict[str, torch.Tensor | list[str]] = {}
    summary["signed_levels"] = torch.from_numpy(signed)
    summary["axis_names"] = axes.names
    for ctx_name, ctx_value in (("color", 0), ("motion", 1)):
        ctx_mask = batch.context == ctx_value
        ctx_np_mask = context == ctx_value
        summary[f"{ctx_name}_mean"] = projections[:, ctx_mask].mean(dim=1)
        relevant = color if ctx_name == "color" else motion
        by_level = []
        for level in signed:
            level_mask = ctx_np_mask & np.isclose(relevant, level)
            by_level.append(projections[:, level_mask].mean(dim=1))
        summary[f"{ctx_name}_by_coherence"] = torch.stack(by_level, dim=0)
    summary["axes"] = axes.axes
    return summary


@torch.no_grad()
def collect_visual_switch_outputs(model: LuoHybridModel, batch: VisualSwitchBatch) -> dict[str, torch.Tensor]:
    return model(batch)


@torch.no_grad()
def summarize_gate_dynamics(outputs: dict[str, torch.Tensor], batch: VisualSwitchBatch) -> dict[str, np.ndarray | float]:
    task_selector = F.one_hot(batch.task_id, num_classes=batch.feature_signs.shape[-1]).float()
    relevant_gate = (outputs["gate"] * task_selector[None, :, :]).sum(dim=-1)
    switch_mask = batch.is_switch
    repeat_mask = ~switch_mask

    def masked_curve(group_mask: torch.Tensor) -> np.ndarray:
        if int(group_mask.sum().item()) == 0:
            return np.zeros(batch.total_steps, dtype=np.float32)
        weights = batch.stim_on_mask[:, :, 0] * group_mask.float()[None, :]
        curve = (relevant_gate * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return curve.cpu().numpy()

    stim_on_index = batch.stim_on_index
    early_window = slice(stim_on_index, min(batch.total_steps, stim_on_index + 10))
    late_window = slice(stim_on_index + 20, min(batch.total_steps, stim_on_index + 40))
    switch_curve = masked_curve(switch_mask)
    repeat_curve = masked_curve(repeat_mask)
    return {
        "switch_gate": switch_curve,
        "repeat_gate": repeat_curve,
        "early_gap": float(np.mean(repeat_curve[early_window]) - np.mean(switch_curve[early_window])),
        "late_gap": float(np.mean(repeat_curve[late_window]) - np.mean(switch_curve[late_window])),
    }


@torch.no_grad()
def summarize_temporal_weighting(outputs: dict[str, torch.Tensor], batch: VisualSwitchBatch) -> dict[str, np.ndarray | float]:
    task_selector = F.one_hot(batch.task_id, num_classes=batch.feature_signs.shape[-1]).float()
    latent = (batch.frame_feature_trace * task_selector[None, :, :]).sum(dim=-1)
    raw = (outputs["evidence_raw"] * task_selector[None, :, :]).sum(dim=-1)
    gated = (outputs["evidence_gated"] * task_selector[None, :, :]).sum(dim=-1)
    target_choice = batch.target_choice[None, :]
    decision_logits = (outputs["logits"] * batch.decision_mask).sum(dim=0).squeeze(-1)
    predicted_choice = torch.where(torch.sigmoid(decision_logits) > 0.5, 1.0, -1.0)[None, :]
    correct_mask = (predicted_choice.squeeze(0) == batch.target_choice).float()

    target_kernel = latent * target_choice
    chosen_kernel = latent * predicted_choice
    switch_mask = batch.is_switch
    repeat_mask = ~switch_mask

    def masked_curve(values: torch.Tensor, group_mask: torch.Tensor) -> np.ndarray:
        if int(group_mask.sum().item()) == 0:
            return np.zeros(batch.total_steps, dtype=np.float32)
        weights = batch.stim_on_mask[:, :, 0] * group_mask.float()[None, :]
        curve = (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return curve.cpu().numpy()

    stim_on_index = batch.stim_on_index
    early_window = slice(stim_on_index, min(batch.total_steps, stim_on_index + 10))
    late_window = slice(stim_on_index + 20, min(batch.total_steps, stim_on_index + 40))

    switch_latent = masked_curve(latent, switch_mask)
    repeat_latent = masked_curve(latent, repeat_mask)
    switch_raw = masked_curve(raw, switch_mask)
    repeat_raw = masked_curve(raw, repeat_mask)
    switch_gated = masked_curve(gated, switch_mask)
    repeat_gated = masked_curve(gated, repeat_mask)
    switch_target_kernel = masked_curve(target_kernel, switch_mask)
    repeat_target_kernel = masked_curve(target_kernel, repeat_mask)
    switch_chosen_kernel = masked_curve(chosen_kernel, switch_mask)
    repeat_chosen_kernel = masked_curve(chosen_kernel, repeat_mask)

    def masked_curve_with_trial_mask(values: torch.Tensor, group_mask: torch.Tensor, extra_mask: torch.Tensor) -> np.ndarray:
        combined_mask = group_mask.float() * extra_mask
        if float(combined_mask.sum().item()) < 1.0:
            return np.zeros(batch.total_steps, dtype=np.float32)
        weights = batch.stim_on_mask[:, :, 0] * combined_mask[None, :]
        curve = (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return curve.cpu().numpy()

    switch_correct_kernel = masked_curve_with_trial_mask(target_kernel, switch_mask, correct_mask)
    repeat_correct_kernel = masked_curve_with_trial_mask(target_kernel, repeat_mask, correct_mask)

    return {
        "switch_latent": switch_latent,
        "repeat_latent": repeat_latent,
        "switch_raw": switch_raw,
        "repeat_raw": repeat_raw,
        "switch_gated": switch_gated,
        "repeat_gated": repeat_gated,
        "switch_target_kernel": switch_target_kernel,
        "repeat_target_kernel": repeat_target_kernel,
        "switch_chosen_kernel": switch_chosen_kernel,
        "repeat_chosen_kernel": repeat_chosen_kernel,
        "switch_correct_kernel": switch_correct_kernel,
        "repeat_correct_kernel": repeat_correct_kernel,
        "early_switch_drop": float(np.mean(switch_raw[early_window]) - np.mean(switch_gated[early_window])),
        "early_repeat_drop": float(np.mean(repeat_raw[early_window]) - np.mean(repeat_gated[early_window])),
        "late_switch_drop": float(np.mean(switch_raw[late_window]) - np.mean(switch_gated[late_window])),
        "late_repeat_drop": float(np.mean(repeat_raw[late_window]) - np.mean(repeat_gated[late_window])),
        "early_target_kernel_gap": float(np.mean(repeat_target_kernel[early_window]) - np.mean(switch_target_kernel[early_window])),
        "late_target_kernel_gap": float(np.mean(repeat_target_kernel[late_window]) - np.mean(switch_target_kernel[late_window])),
    }


@torch.no_grad()
def matched_switch_cost_summary(
    model: LuoHybridModel,
    config: LuoHybridConfig,
    repeats_per_pair: int = 32,
) -> dict[str, np.ndarray | list[str]]:
    pair_accuracy = switch_cost_matrix(model, config, repeats_per_pair=repeats_per_pair)
    repeat_accuracy = np.diag(pair_accuracy)
    matched_cost = repeat_accuracy[None, :] - pair_accuracy
    return {
        "task_names": list(config.task_names),
        "pair_accuracy": pair_accuracy,
        "repeat_accuracy": repeat_accuracy,
        "matched_cost": matched_cost,
        "mean_switch_cost_by_current": matched_cost.mean(axis=0),
    }


@torch.no_grad()
def switch_cost_matrix(
    model: LuoHybridModel,
    config: LuoHybridConfig,
    repeats_per_pair: int = 16,
) -> np.ndarray:
    matrix = np.zeros((config.num_tasks, config.num_tasks), dtype=np.float32)
    generator = np.random.default_rng(config.seed)

    for prev_task in range(config.num_tasks):
        for task in range(config.num_tasks):
            batch = generate_visual_switch_batch(
                config=config,
                batch_size=repeats_per_pair,
                generator=generator,
                prev_task_id=np.full(repeats_per_pair, prev_task, dtype=np.int64),
                task_id=np.full(repeats_per_pair, task, dtype=np.int64),
            )
            outputs = model(batch)
            decision_logits = (outputs["logits"] * batch.decision_mask).sum(dim=0).squeeze(-1)
            predictions = (torch.sigmoid(decision_logits) > 0.5).float()
            targets = ((batch.target_choice + 1.0) / 2.0).float()
            matrix[prev_task, task] = (predictions == targets).float().mean().item()
    return matrix


@torch.no_grad()
def eeg_alignment_summary(outputs: dict[str, torch.Tensor], batch: VisualSwitchBatch) -> dict[str, float]:
    eeg_pred = outputs.get("eeg_pred")
    if eeg_pred is None or batch.eeg_target is None or batch.eeg_mask is None:
        return {"mse": float("nan"), "correlation": float("nan")}

    masked_pred = (eeg_pred * batch.eeg_mask).reshape(-1)
    masked_target = (batch.eeg_target * batch.eeg_mask).reshape(-1)
    mse = torch.mean((masked_pred - masked_target) ** 2).item()
    pred_np = masked_pred.cpu().numpy()
    target_np = masked_target.cpu().numpy()
    if np.std(pred_np) < 1e-6 or np.std(target_np) < 1e-6:
        correlation = float("nan")
    else:
        correlation = float(np.corrcoef(pred_np, target_np)[0, 1])
    return {"mse": mse, "correlation": correlation}
