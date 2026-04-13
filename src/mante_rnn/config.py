from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ManteConfig:
    dt_ms: float = 1.0
    tau_ms: float = 10.0
    stim_ms: int = 750
    post_ms: int = 200
    hidden_size: int = 100
    input_size: int = 4
    output_size: int = 1
    input_noise_std: float = 1.0
    recurrent_noise_std: float = 0.1
    input_weight_std: float = 0.5
    training_coherence_max: float = 0.1875
    psychometric_coherences: tuple[float, float, float] = (0.009, 0.036, 0.15)
    device: str = "cpu"
    seed: int = 7

    @property
    def alpha(self) -> float:
        return self.dt_ms / self.tau_ms

    @property
    def total_steps(self) -> int:
        return self.stim_ms + self.post_ms

    @property
    def stim_steps(self) -> int:
        return self.stim_ms

    @property
    def onset_index(self) -> int:
        return 0

    @property
    def decision_index(self) -> int:
        return self.total_steps - 1


@dataclass
class LuoHybridConfig:
    dt_ms: float = 10.0
    tau_ms: float = 20.0
    cue_ms: int = 300
    cue_tail_ms: int = 0
    stim_ms: int = 600
    post_ms: int = 200
    fixed_duration_choices: tuple[int, ...] = (320, 430, 540, 640)
    use_fixed_duration: bool = False

    task_names: tuple[str, ...] = ("identity", "expression", "color")
    num_feature_dims: int = 3
    switch_probability: float = 0.35
    training_strength_max: float = 1.0
    frame_noise_std: float = 0.08
    pixel_noise_std: float = 0.03
    irrelevant_feature_leak: float = 0.05
    feature_scales: tuple[float, ...] = (1.0, 1.0, 0.45)
    shared_basis_count: int = 4
    feature_basis_mixing: tuple[tuple[float, ...], ...] = (
        (1.0, 0.20, 0.35, 0.10),
        (0.20, 1.0, 0.35, -0.10),
        (0.55, 0.55, 0.55, 0.20),
    )
    feature_channel_profiles: tuple[tuple[float, ...], ...] = (
        (1.0, 1.0, 1.0),
        (1.0, 1.0, 1.0),
        (1.0, -1.0, 0.0),
    )

    image_channels: int = 3
    image_size: int = 24
    cnn_dim: int = 64

    hidden_size: int = 128
    gate_dim: int = 32
    output_size: int = 1
    recurrent_noise_std: float = 0.04

    gate_alpha: float = 0.18
    gate_alpha_min: float = 0.10
    gate_alpha_max: float = 0.28
    gate_init_repeat: float = 0.95
    gate_init_switch: float = 0.45

    decision_loss_weight: float = 1.0
    feature_loss_weight: float = 0.2
    luo_loss_weight: float = 0.25
    eeg_loss_weight: float = 0.05
    use_eeg_loss: bool = False
    include_eeg_target: bool = False
    eeg_dim: int = 3

    eval_every: int = 20
    early_window_ms: int = 120
    late_window_start_ms: int = 220
    late_window_end_ms: int = 420
    switch_gate_margin: float = 0.12
    recovery_margin: float = 0.08
    evidence_drop_margin: float = 0.05
    target_kernel_margin: float = 0.04
    target_kernel_recovery_margin: float = 0.005
    pair_alpha_overlap_weight: float = 0.03

    device: str = "cpu"
    seed: int = 7

    @property
    def num_tasks(self) -> int:
        return len(self.task_names)

    @property
    def alpha(self) -> float:
        return self.dt_ms / self.tau_ms

    @property
    def cue_steps(self) -> int:
        return int(self.cue_ms / self.dt_ms)

    @property
    def stim_steps(self) -> int:
        return int(self.stim_ms / self.dt_ms)

    @property
    def post_steps(self) -> int:
        return int(self.post_ms / self.dt_ms)

    @property
    def max_stim_steps(self) -> int:
        if self.use_fixed_duration:
            return max(int(ms / self.dt_ms) for ms in self.fixed_duration_choices)
        return self.stim_steps

    @property
    def total_steps(self) -> int:
        return self.cue_steps + self.max_stim_steps + self.post_steps

    @property
    def stim_on_index(self) -> int:
        return self.cue_steps

    @property
    def cue_tail_steps(self) -> int:
        return int(self.cue_tail_ms / self.dt_ms)

    @property
    def early_window_steps(self) -> int:
        return max(1, int(self.early_window_ms / self.dt_ms))

    @property
    def late_window_start_steps(self) -> int:
        return int(self.late_window_start_ms / self.dt_ms)

    @property
    def late_window_end_steps(self) -> int:
        return int(self.late_window_end_ms / self.dt_ms)
