from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .config import LuoHybridConfig, ManteConfig


@dataclass
class Batch:
    inputs: torch.Tensor
    targets: torch.Tensor
    mask: torch.Tensor
    motion_coherence: torch.Tensor
    color_coherence: torch.Tensor
    context: torch.Tensor
    target_choice: torch.Tensor


@dataclass
class VisualSwitchBatch:
    frames: torch.Tensor
    cue: torch.Tensor
    cue_mask: torch.Tensor
    targets: torch.Tensor
    decision_mask: torch.Tensor
    target_choice: torch.Tensor
    task_id: torch.Tensor
    prev_task_id: torch.Tensor
    is_switch: torch.Tensor
    feature_strengths: torch.Tensor
    feature_signs: torch.Tensor
    frame_feature_trace: torch.Tensor
    stim_on_mask: torch.Tensor
    stim_off_index: torch.Tensor
    decision_index: torch.Tensor
    cue_on_index: int
    stim_on_index: int
    total_steps: int
    eeg_target: torch.Tensor | None = None
    eeg_mask: torch.Tensor | None = None


def _sample_signed_coherences(
    batch_size: int,
    max_coherence: float,
    generator: np.random.Generator,
) -> np.ndarray:
    magnitudes = generator.uniform(0.0, max_coherence, size=batch_size)
    signs = generator.choice(np.array([-1.0, 1.0]), size=batch_size)
    return magnitudes * signs


def generate_batch(
    config: ManteConfig,
    batch_size: int,
    generator: np.random.Generator | None = None,
    motion_coherences: np.ndarray | None = None,
    color_coherences: np.ndarray | None = None,
    contexts: np.ndarray | None = None,
) -> Batch:

    if generator is None:
        generator = np.random.default_rng(config.seed)

    if motion_coherences is None:
        motion_coherences = _sample_signed_coherences(batch_size, config.training_coherence_max, generator)
    if color_coherences is None:
        color_coherences = _sample_signed_coherences(batch_size, config.training_coherence_max, generator)
    if contexts is None:
        contexts = generator.integers(0, 2, size=batch_size)

    total_steps = config.total_steps
    stim_steps = config.stim_steps
    inputs = np.zeros((total_steps, batch_size, config.input_size), dtype=np.float32)

    color_noise = generator.normal(0.0, config.input_noise_std, size=(stim_steps, batch_size))
    motion_noise = generator.normal(0.0, config.input_noise_std, size=(stim_steps, batch_size))
    inputs[:stim_steps, :, 0] = color_coherences[None, :] + color_noise
    inputs[:stim_steps, :, 1] = motion_coherences[None, :] + motion_noise

    is_color_context = contexts == 0
    is_motion_context = contexts == 1
    inputs[:, is_color_context, 2] = 1.0
    inputs[:, is_motion_context, 3] = 1.0

    target_choice = np.where(is_motion_context, np.sign(motion_coherences), np.sign(color_coherences)).astype(np.float32)
    target_choice[target_choice == 0.0] = 1.0

    targets = np.zeros((total_steps, batch_size, 1), dtype=np.float32)
    mask = np.zeros_like(targets)
    targets[config.onset_index, :, 0] = 0.0
    mask[config.onset_index, :, 0] = 1.0
    targets[config.decision_index, :, 0] = target_choice
    mask[config.decision_index, :, 0] = 1.0

    return Batch(
        inputs=torch.tensor(inputs, dtype=torch.float32, device=config.device),
        targets=torch.tensor(targets, dtype=torch.float32, device=config.device),
        mask=torch.tensor(mask, dtype=torch.float32, device=config.device),
        motion_coherence=torch.tensor(motion_coherences, dtype=torch.float32, device=config.device),
        color_coherence=torch.tensor(color_coherences, dtype=torch.float32, device=config.device),
        context=torch.tensor(contexts, dtype=torch.long, device=config.device),
        target_choice=torch.tensor(target_choice, dtype=torch.float32, device=config.device),
    )


def make_psychometric_grid(
    config: ManteConfig,
    repeats_per_condition: int = 64,
    generator: np.random.Generator | None = None,
) -> Batch:

    if generator is None:
        generator = np.random.default_rng(config.seed)

    mags = np.array(config.psychometric_coherences, dtype=np.float32)
    signed = np.concatenate([-mags[::-1], mags])
    motions = []
    colors = []
    contexts = []
    for context in (0, 1):
        for motion in signed:
            for color in signed:
                for _ in range(repeats_per_condition):
                    motions.append(motion)
                    colors.append(color)
                    contexts.append(context)

    return generate_batch(
        config=config,
        batch_size=len(motions),
        generator=generator,
        motion_coherences=np.asarray(motions, dtype=np.float32),
        color_coherences=np.asarray(colors, dtype=np.float32),
        contexts=np.asarray(contexts, dtype=np.int64),
    )


def sample_task_transition(
    config: LuoHybridConfig,
    batch_size: int,
    generator: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prev_task_id = generator.integers(0, config.num_tasks, size=batch_size, dtype=np.int64)
    task_id = prev_task_id.copy()
    switch_mask = generator.random(batch_size) < config.switch_probability
    if np.any(switch_mask):
        offsets = generator.integers(1, config.num_tasks, size=int(switch_mask.sum()), dtype=np.int64)
        task_id[switch_mask] = (prev_task_id[switch_mask] + offsets) % config.num_tasks
    is_switch = (task_id != prev_task_id).astype(np.int64)
    return prev_task_id, task_id, is_switch


def sample_feature_strengths(
    config: LuoHybridConfig,
    batch_size: int,
    generator: np.random.Generator,
) -> np.ndarray:
    magnitudes = generator.uniform(0.2, config.training_strength_max, size=(batch_size, config.num_feature_dims))
    signs = generator.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(batch_size, config.num_feature_dims))
    return (magnitudes * signs).astype(np.float32)


def choose_target_choice(task_id: np.ndarray, feature_signs: np.ndarray) -> np.ndarray:
    choices = feature_signs[np.arange(task_id.shape[0]), task_id].astype(np.float32)
    choices[choices == 0.0] = 1.0
    return choices


def sample_trial_timing(
    config: LuoHybridConfig,
    batch_size: int,
    generator: np.random.Generator,
) -> tuple[int, int, np.ndarray, np.ndarray, int]:
    cue_on_index = 0
    stim_on_index = config.stim_on_index
    if config.use_fixed_duration:
        duration_choices = np.array([int(ms / config.dt_ms) for ms in config.fixed_duration_choices], dtype=np.int64)
        stim_durations = generator.choice(duration_choices, size=batch_size).astype(np.int64)
    else:
        stim_durations = np.full(batch_size, config.stim_steps, dtype=np.int64)

    stim_off_index = stim_on_index + stim_durations
    decision_index = stim_off_index + config.post_steps - 1
    total_steps = int(decision_index.max() + 1)
    return cue_on_index, stim_on_index, stim_off_index, decision_index, total_steps


def build_cue_tensor(
    config: LuoHybridConfig,
    batch_size: int,
    total_steps: int,
    task_id: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    cue = np.zeros((total_steps, batch_size, config.num_tasks), dtype=np.float32)
    cue_mask = np.zeros((total_steps, batch_size, 1), dtype=np.float32)
    cue[: config.stim_on_index, np.arange(batch_size), task_id] = 1.0
    cue_mask[: config.stim_on_index, :, 0] = 1.0
    if config.cue_tail_steps > 0:
        for step in range(config.cue_tail_steps):
            t = config.stim_on_index + step
            if t >= total_steps:
                break
            scale = 1.0 - (step + 1) / (config.cue_tail_steps + 1)
            cue[t, np.arange(batch_size), task_id] = scale
            cue_mask[t, :, 0] = scale
    return cue, cue_mask


def _make_face_templates(config: LuoHybridConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    grid = np.linspace(-1.0, 1.0, config.image_size, dtype=np.float32)
    x, y = np.meshgrid(grid, grid, indexing="xy")
    face_mask = np.exp(-((x / 0.72) ** 2 + (y / 0.9) ** 2)).astype(np.float32)
    base = np.repeat((0.18 * face_mask)[None, :, :], config.image_channels, axis=0)
    shared_bases = [
        x * face_mask,
        (-y) * face_mask,
        ((x + y) / np.sqrt(2.0)) * face_mask,
        (1.0 - np.sqrt(np.clip(x**2 + (y + 0.15) ** 2, 0.0, None))) * face_mask,
    ]

    feature_patterns: list[np.ndarray] = []
    for feature_idx in range(config.num_feature_dims):
        mixing = np.asarray(config.feature_basis_mixing[feature_idx], dtype=np.float32)
        if mixing.shape[0] != config.shared_basis_count:
            raise ValueError("feature_basis_mixing must match shared_basis_count")
        spatial_pattern = np.zeros_like(face_mask)
        for basis_weight, basis in zip(mixing, shared_bases):
            spatial_pattern += basis_weight * basis

        if config.image_channels >= 3:
            channel_profile = np.asarray(config.feature_channel_profiles[feature_idx], dtype=np.float32)
            if channel_profile.shape[0] != config.image_channels:
                raise ValueError("feature_channel_profiles must match image_channels")
        else:
            channel_profile = np.ones((config.image_channels,), dtype=np.float32)

        pattern = channel_profile[:, None, None] * spatial_pattern[None, :, :]
        feature_patterns.append(pattern.astype(np.float32))

    identity, expression, color = feature_patterns
    return base.astype(np.float32), identity, expression, color


def render_face_sequence(
    config: LuoHybridConfig,
    feature_strengths: np.ndarray,
    stim_on_index: int,
    stim_off_index: np.ndarray,
    total_steps: int,
    generator: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    batch_size = feature_strengths.shape[0]
    frames = np.zeros(
        (total_steps, batch_size, config.image_channels, config.image_size, config.image_size),
        dtype=np.float32,
    )
    stim_on_mask = np.zeros((total_steps, batch_size, 1), dtype=np.float32)
    frame_feature_trace = np.zeros((total_steps, batch_size, config.num_feature_dims), dtype=np.float32)
    base, identity_pattern, expression_pattern, color_pattern = _make_face_templates(config)
    feature_scales = np.asarray(config.feature_scales, dtype=np.float32)

    for t in range(stim_on_index, total_steps):
        active = t < stim_off_index
        if not np.any(active):
            continue

        noisy_features = np.clip(
            feature_strengths + generator.normal(0.0, config.frame_noise_std, size=feature_strengths.shape),
            -config.training_strength_max,
            config.training_strength_max,
        ).astype(np.float32)
        scaled_features = noisy_features * feature_scales[None, :]

        rendered = (
            base[None, :, :, :]
            + scaled_features[:, 0, None, None, None] * identity_pattern[None, :, :, :]
            + scaled_features[:, 1, None, None, None] * expression_pattern[None, :, :, :]
            + scaled_features[:, 2, None, None, None] * color_pattern[None, :, :, :]
        )
        rendered += generator.normal(0.0, config.pixel_noise_std, size=rendered.shape).astype(np.float32)
        rendered = np.clip(rendered, 0.0, 1.0)

        frames[t, active] = rendered[active]
        stim_on_mask[t, active, 0] = 1.0
        frame_feature_trace[t, active] = noisy_features[active]

    return frames, stim_on_mask, frame_feature_trace


def build_targets(
    config: LuoHybridConfig,
    target_choice: np.ndarray,
    decision_index: np.ndarray,
    total_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    batch_size = target_choice.shape[0]
    targets = np.zeros((total_steps, batch_size, 1), dtype=np.float32)
    decision_mask = np.zeros_like(targets)
    for batch_idx, idx in enumerate(decision_index.tolist()):
        targets[idx, batch_idx, 0] = target_choice[batch_idx]
        decision_mask[idx, batch_idx, 0] = 1.0
    return targets, decision_mask


def attach_eeg_targets_if_available(
    config: LuoHybridConfig,
    cue: np.ndarray,
    feature_strengths: np.ndarray,
    task_id: np.ndarray,
    is_switch: np.ndarray,
    stim_on_mask: np.ndarray,
    stim_on_index: int,
    total_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    eeg_target = np.zeros((total_steps, feature_strengths.shape[0], config.eeg_dim), dtype=np.float32)
    eeg_mask = np.ones_like(eeg_target, dtype=np.float32)

    task_projection = np.linspace(-0.6, 0.6, config.num_tasks, dtype=np.float32)
    task_signal = task_projection[task_id][None, :]
    eeg_target[:, :, 0] = cue.sum(axis=-1) * task_signal

    time_axis = np.arange(total_steps, dtype=np.float32)[:, None]
    transient = np.exp(-np.maximum(0.0, time_axis - float(stim_on_index)) / 6.0).astype(np.float32)
    eeg_target[:, :, 1] = transient * is_switch[None, :]

    relevant_strength = feature_strengths[np.arange(task_id.shape[0]), task_id]
    eeg_target[:, :, 2] = stim_on_mask[:, :, 0] * relevant_strength[None, :]

    if config.eeg_dim > 3:
        for idx in range(3, config.eeg_dim):
            eeg_target[:, :, idx] = 0.25 * eeg_target[:, :, idx % 3]

    return eeg_target, eeg_mask


def generate_visual_switch_batch(
    config: LuoHybridConfig,
    batch_size: int,
    generator: np.random.Generator | None = None,
    prev_task_id: np.ndarray | None = None,
    task_id: np.ndarray | None = None,
    feature_strengths: np.ndarray | None = None,
) -> VisualSwitchBatch:
    if generator is None:
        generator = np.random.default_rng(config.seed)

    if prev_task_id is None or task_id is None:
        prev_task_id, task_id, is_switch = sample_task_transition(config, batch_size, generator)
    else:
        prev_task_id = np.asarray(prev_task_id, dtype=np.int64)
        task_id = np.asarray(task_id, dtype=np.int64)
        is_switch = (task_id != prev_task_id).astype(np.int64)

    if feature_strengths is None:
        feature_strengths = sample_feature_strengths(config, batch_size, generator)
    else:
        feature_strengths = np.asarray(feature_strengths, dtype=np.float32)

    feature_signs = np.sign(feature_strengths).astype(np.float32)
    feature_signs[feature_signs == 0.0] = 1.0
    target_choice = choose_target_choice(task_id, feature_signs)

    cue_on_index, stim_on_index, stim_off_index, decision_index, total_steps = sample_trial_timing(
        config, batch_size, generator
    )
    cue, cue_mask = build_cue_tensor(config, batch_size, total_steps, task_id)
    frames, stim_on_mask, frame_feature_trace = render_face_sequence(
        config=config,
        feature_strengths=feature_strengths,
        stim_on_index=stim_on_index,
        stim_off_index=stim_off_index,
        total_steps=total_steps,
        generator=generator,
    )
    targets, decision_mask = build_targets(config, target_choice, decision_index, total_steps)

    eeg_target = None
    eeg_mask = None
    if config.include_eeg_target or config.use_eeg_loss:
        eeg_target, eeg_mask = attach_eeg_targets_if_available(
            config=config,
            cue=cue,
            feature_strengths=feature_strengths,
            task_id=task_id,
            is_switch=is_switch,
            stim_on_mask=stim_on_mask,
            stim_on_index=stim_on_index,
            total_steps=total_steps,
        )

    def to_tensor(array: np.ndarray, *, dtype: torch.dtype) -> torch.Tensor:
        return torch.tensor(array, dtype=dtype, device=config.device)

    return VisualSwitchBatch(
        frames=to_tensor(frames, dtype=torch.float32),
        cue=to_tensor(cue, dtype=torch.float32),
        cue_mask=to_tensor(cue_mask, dtype=torch.float32),
        targets=to_tensor(targets, dtype=torch.float32),
        decision_mask=to_tensor(decision_mask, dtype=torch.float32),
        target_choice=to_tensor(target_choice, dtype=torch.float32),
        task_id=to_tensor(task_id, dtype=torch.long),
        prev_task_id=to_tensor(prev_task_id, dtype=torch.long),
        is_switch=to_tensor(is_switch, dtype=torch.bool),
        feature_strengths=to_tensor(feature_strengths, dtype=torch.float32),
        feature_signs=to_tensor(feature_signs, dtype=torch.float32),
        frame_feature_trace=to_tensor(frame_feature_trace, dtype=torch.float32),
        stim_on_mask=to_tensor(stim_on_mask, dtype=torch.float32),
        stim_off_index=to_tensor(stim_off_index, dtype=torch.long),
        decision_index=to_tensor(decision_index, dtype=torch.long),
        cue_on_index=cue_on_index,
        stim_on_index=stim_on_index,
        total_steps=total_steps,
        eeg_target=None if eeg_target is None else to_tensor(eeg_target, dtype=torch.float32),
        eeg_mask=None if eeg_mask is None else to_tensor(eeg_mask, dtype=torch.float32),
    )
