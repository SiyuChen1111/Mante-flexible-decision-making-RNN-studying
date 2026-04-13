from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .config import LuoHybridConfig, ManteConfig
from .task import VisualSwitchBatch


class ManteRNN(nn.Module):
    def __init__(self, config: ManteConfig):
        super().__init__()
        self.config = config
        hidden = config.hidden_size
        inp = config.input_size

        self.w_rec = nn.Parameter(torch.empty(hidden, hidden))
        self.w_in = nn.Parameter(torch.empty(hidden, inp))
        self.bias = nn.Parameter(torch.zeros(hidden))
        self.w_out = nn.Parameter(torch.zeros(hidden, config.output_size))
        self.out_bias = nn.Parameter(torch.zeros(config.output_size))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        std_rec = 1.0 / math.sqrt(self.config.hidden_size)
        nn.init.normal_(self.w_rec, mean=0.0, std=std_rec)
        nn.init.normal_(self.w_in, mean=0.0, std=self.config.input_weight_std)
        nn.init.zeros_(self.bias)
        nn.init.zeros_(self.w_out)
        nn.init.zeros_(self.out_bias)

    def initial_state(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        return torch.zeros(batch_size, self.config.hidden_size, device=device)

    def step(self, x: torch.Tensor, u_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r = torch.tanh(x)
        dx = -x + r @ self.w_rec.T + u_t @ self.w_in.T + self.bias
        if self.training and self.config.recurrent_noise_std > 0.0:
            dx = dx + torch.randn_like(dx) * self.config.recurrent_noise_std
        x_next = x + self.config.alpha * dx
        r_next = torch.tanh(x_next)
        z_t = r_next @ self.w_out + self.out_bias
        return x_next, r_next, z_t

    def forward(self, inputs: torch.Tensor, initial_state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        time_steps, batch_size, _ = inputs.shape
        if initial_state is None:
            x = self.initial_state(batch_size=batch_size, device=inputs.device)
        else:
            x = initial_state

        xs = []
        rs = []
        zs = []
        for t in range(time_steps):
            x, r, z = self.step(x, inputs[t])
            xs.append(x)
            rs.append(r)
            zs.append(z)
        return torch.stack(xs, dim=0), torch.stack(rs, dim=0), torch.stack(zs, dim=0)


class CNNEncoder(nn.Module):
    def __init__(self, config: LuoHybridConfig):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(config.image_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Linear(64, config.cnn_dim)

    def forward(self, frames_t: torch.Tensor) -> torch.Tensor:
        features = self.conv(frames_t).flatten(1)
        return self.proj(features)


class FeatureEvidenceHead(nn.Module):
    def __init__(self, config: LuoHybridConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.cnn_dim, config.cnn_dim),
            nn.ReLU(),
            nn.Linear(config.cnn_dim, config.num_feature_dims),
        )

    def forward(self, z_t: torch.Tensor) -> torch.Tensor:
        return self.net(z_t)


class AdaptiveEvidenceGate(nn.Module):
    def __init__(self, config: LuoHybridConfig):
        super().__init__()
        self.config = config
        pair_count = config.num_tasks * config.num_tasks
        self.task_embed = nn.Embedding(config.num_tasks, config.gate_dim)
        self.pair_embed = nn.Embedding(pair_count, config.gate_dim)
        self.pair_alpha_embed = nn.Embedding(pair_count, 1)
        self.z_proj = nn.Linear(config.cnn_dim, config.gate_dim)
        self.h_proj = nn.Linear(config.hidden_size, config.gate_dim)
        self.out_proj = nn.Linear(config.gate_dim, config.num_feature_dims)
        nn.init.zeros_(self.pair_alpha_embed.weight)

    def pair_index(self, prev_task_id: torch.Tensor, task_id: torch.Tensor) -> torch.Tensor:
        return prev_task_id * self.config.num_tasks + task_id

    def initial_gate(
        self,
        task_id: torch.Tensor,
        prev_task_id: torch.Tensor,
        is_switch: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = task_id.shape[0]
        repeat_base = torch.full(
            (batch_size, self.config.num_feature_dims),
            self.config.gate_init_repeat,
            device=task_id.device,
        )
        switch_base = torch.full_like(repeat_base, self.config.gate_init_switch)
        return torch.where(is_switch[:, None], switch_base, repeat_base)

    def forward(
        self,
        z_t: torch.Tensor,
        h_prev: torch.Tensor,
        g_prev: torch.Tensor,
        task_id: torch.Tensor,
        prev_task_id: torch.Tensor,
    ) -> torch.Tensor:
        pair_id = self.pair_index(prev_task_id, task_id)
        latent = (
            self.task_embed(task_id)
            + self.pair_embed(pair_id)
            + self.z_proj(z_t)
            + self.h_proj(h_prev)
        )
        g_star = torch.sigmoid(self.out_proj(torch.tanh(latent)))
        alpha = self.recovery_alpha(prev_task_id, task_id)
        return g_prev + alpha[:, None] * (g_star - g_prev)

    def recovery_alpha(self, prev_task_id: torch.Tensor, task_id: torch.Tensor) -> torch.Tensor:
        pair_id = self.pair_index(prev_task_id, task_id)
        alpha_span = self.config.gate_alpha_max - self.config.gate_alpha_min
        alpha_weight = torch.sigmoid(self.pair_alpha_embed(pair_id)).squeeze(-1)
        return self.config.gate_alpha_min + alpha_span * alpha_weight


class DecisionRNN(nn.Module):
    def __init__(self, config: LuoHybridConfig):
        super().__init__()
        self.config = config
        input_dim = config.num_feature_dims + config.num_tasks
        self.w_in = nn.Linear(input_dim, config.hidden_size, bias=False)
        self.w_rec = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(config.hidden_size))

    def initial_state(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        return torch.zeros(batch_size, self.config.hidden_size, device=device)

    def step(self, h_prev: torch.Tensor, rnn_input_t: torch.Tensor) -> torch.Tensor:
        r_prev = torch.tanh(h_prev)
        dh = -h_prev + self.w_in(rnn_input_t) + self.w_rec(r_prev) + self.bias
        if self.training and self.config.recurrent_noise_std > 0.0:
            dh = dh + torch.randn_like(dh) * self.config.recurrent_noise_std
        return h_prev + self.config.alpha * dh


class EEGHead(nn.Module):
    def __init__(self, config: LuoHybridConfig):
        super().__init__()
        in_dim = config.hidden_size + 2 * config.num_feature_dims
        self.net = nn.Sequential(
            nn.Linear(in_dim, config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.hidden_size, config.eeg_dim),
        )

    def forward(self, h_t: torch.Tensor, g_t: torch.Tensor, e_t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([h_t, g_t, e_t], dim=-1))


class LuoHybridModel(nn.Module):
    def __init__(self, config: LuoHybridConfig):
        super().__init__()
        self.config = config
        self.encoder = CNNEncoder(config)
        self.evidence_head = FeatureEvidenceHead(config)
        self.gate = AdaptiveEvidenceGate(config)
        self.rnn = DecisionRNN(config)
        self.readout = nn.Linear(config.hidden_size, config.output_size)
        self.eeg_head = EEGHead(config) if (config.use_eeg_loss or config.include_eeg_target) else None

    def forward(self, batch: VisualSwitchBatch) -> dict[str, torch.Tensor]:
        frames = batch.frames
        cue = batch.cue
        time_steps, batch_size = frames.shape[0], frames.shape[1]

        h_t = self.rnn.initial_state(batch_size=batch_size, device=frames.device)
        g_t = self.gate.initial_gate(batch.task_id, batch.prev_task_id, batch.is_switch)
        task_selector = F.one_hot(batch.task_id, num_classes=self.config.num_feature_dims).float()
        leakage = self.config.irrelevant_feature_leak
        selector = task_selector + leakage * (1.0 - task_selector)

        logits_seq = []
        hidden_seq = []
        raw_evidence_seq = []
        gate_seq = []
        gated_evidence_seq = []
        eeg_seq = []

        for t in range(time_steps):
            z_t = self.encoder(frames[t])
            s_t = self.evidence_head(z_t)
            g_t = self.gate(
                z_t=z_t,
                h_prev=h_t,
                g_prev=g_t,
                task_id=batch.task_id,
                prev_task_id=batch.prev_task_id,
            )
            e_t = g_t * s_t * selector
            rnn_input_t = torch.cat([e_t, cue[t]], dim=-1)
            h_t = self.rnn.step(h_t, rnn_input_t)
            y_t = self.readout(torch.tanh(h_t))

            logits_seq.append(y_t)
            hidden_seq.append(h_t)
            raw_evidence_seq.append(s_t)
            gate_seq.append(g_t)
            gated_evidence_seq.append(e_t)
            if self.eeg_head is not None:
                eeg_seq.append(self.eeg_head(h_t, g_t, e_t))

        outputs: dict[str, torch.Tensor] = {
            "logits": torch.stack(logits_seq, dim=0),
            "hidden": torch.stack(hidden_seq, dim=0),
            "evidence_raw": torch.stack(raw_evidence_seq, dim=0),
            "gate": torch.stack(gate_seq, dim=0),
            "evidence_gated": torch.stack(gated_evidence_seq, dim=0),
        }
        if self.eeg_head is not None:
            outputs["eeg_pred"] = torch.stack(eeg_seq, dim=0)
        return outputs
