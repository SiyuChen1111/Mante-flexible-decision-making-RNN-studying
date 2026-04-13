# Luo-Motivated Flexible Decision-Making ANN Study

This repository is organized around a **Luo-style research question** about flexible task switching in perceptual decision-making:

> How far can an ANN move beyond cue-sufficient context switching and reproduce a more Luo-like pattern of **early switch-related underweighting**, **gradual recovery after stimulus onset**, and **pair-dependent switch costs**?

To study that question in a runnable form, the repo currently contains **two complementary paths**:

1. a **practical PyTorch reproduction** of the context-dependent selective-integration RNN from **Mante et al. (2013)**, used as the baseline computational scaffold;
2. a **stronger Luo-oriented synthetic ANN simulation** built around a CNN encoder, adaptive evidence gate, recurrent decision module, transient cueing, matched switch-cost diagnostics, and choice-aligned temporal-kernel summaries.

This README is therefore **Luo-motivation-first**, but the implementation remains **methodologically grounded in the Mante baseline**.

---

## What this repository contains

### Track A — Baseline Mante reproduction

The baseline path reproduces the main computational ingredients of:

- Mante et al., *Context-dependent computation by recurrent dynamics in prefrontal cortex*, Nature (2013)
- the supplementary methods PDF in `ref/`

What is reproduced in the baseline path:

- the task structure: noisy motion + color evidence, with both signals always present
- the core network structure: **100-unit tanh rate RNN**, **4 inputs**, **1 scalar readout**, **1 ms** discretization, **tau = 10 ms**
- the practical timing constants: **750 ms stimulus** and **200 ms post-stimulus**
- supervised choice readout at the **end of the post-stimulus period**, so the model must carry the decision beyond stimulus offset
- qualitative model-side analyses for:
  - psychometric behavior
  - low-dimensional task-axis trajectories
  - approximate context-conditioned fixed/slow points

### Track B — Luo-oriented synthetic ANN simulation

The Luo-oriented path is **not framed as an exact paper reproduction**. Instead, it is a synthetic ANN platform for testing Luo-style switching hypotheses inside a controllable, notebook-friendly model.

What is implemented in the Luo-oriented path:

- a **synthetic visual task-switching dataset** with three task dimensions: `identity`, `expression`, and `color`
- **rendered face-like image sequences** with framewise latent traces stored for analysis
- a **CNN encoder** for image frames
- a **feature evidence head** that maps image representations into task-relevant candidate evidence
- an **adaptive evidence gate** that is conditioned on:
  - current task
  - previous task
  - current stimulus representation
  - recurrent decision state
- a **recurrent decision module** that integrates gated evidence over time
- **transient cueing** rather than a permanently active task cue
- **shared latent visual bases** in the synthetic renderer so task dimensions have partially overlapping sensory structure
- **pair-dependent gate recovery rates** so different task transitions can recover at different speeds
- Luo-oriented diagnostics including:
  - relevant gate dynamics
  - choice-aligned temporal kernels
  - matched switch-cost summaries (`repeat - transition`)
  - optional EEG-alignment hooks (synthetic/auxiliary only)

In short: the Luo path is an ANN simulation environment for testing whether a model can show **more Luo-like switching dynamics than a cue-sufficient baseline**.

---

## What is implemented vs. what is not claimed

### Implemented

- a baseline Mante-style rate RNN reproduction
- a separate Luo-oriented hybrid ANN path with stronger switch-related diagnostics
- reusable Python package code under `src/mante_rnn/`
- two runnable notebooks:
  - one baseline Mante notebook
  - one stronger Luo-oriented hybrid notebook

### Not claimed

- **not** a full experimental reproduction of Luo et al. (2025)
- **not** a reproduction of human psychophysics or neural recordings from the Luo paper
- **not** a real EEG dataset pipeline (the current EEG-related hooks are optional synthetic auxiliaries)
- **not** a claim that the current hybrid notebook already matches all Luo findings quantitatively

The correct interpretation is:

> The repo contains a **Mante baseline** plus a **Luo-motivated ANN simulation path** for studying whether stronger switch-related bottlenecks can emerge in a runnable model.

---

## Repository structure

- `src/mante_rnn/`
  - `config.py` — `ManteConfig` and `LuoHybridConfig`
  - `task.py` — baseline scalar task generation and Luo-style synthetic visual switch generation
  - `model.py` — `ManteRNN` and `LuoHybridModel`
  - `train.py` — training/evaluation loops for both paths
  - `analysis.py` — baseline and Luo-oriented analysis helpers
  - `fixed_points.py` — approximate fixed-point / slow-point utilities for the baseline path
- `notebooks/mante_rnn_reproduction.ipynb` — baseline Mante reproduction notebook
- `notebooks/luo_hybrid_pipeline.ipynb` — stronger Luo-oriented synthetic ANN notebook
- `ref/` — reference PDFs

---

## Key notebooks

### 1. `notebooks/mante_rnn_reproduction.ipynb`

Use this notebook if you want to inspect the **baseline Mante-style model**:

- motion/color context-dependent task
- rate RNN training with Adam
- psychometric behavior
- low-dimensional trajectory visualizations
- approximate fixed-point / Jacobian-style analysis

### 2. `notebooks/luo_hybrid_pipeline.ipynb`

Use this notebook if you want to inspect the **Luo-oriented ANN simulation path**:

- transient task cue
- synthetic visual switching across `identity / expression / color`
- switch vs repeat behavior
- relevant gate dynamics
- choice-aligned temporal kernels
- matched switch-cost heatmaps

This second notebook is the current best entry point if your research interest is specifically:

- residual switch cost
- early post-stimulus underweighting
- gradual recovery of effective evidence use
- task-pair-dependent switching difficulty

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Run the notebooks

### Baseline Mante notebook

```bash
jupyter notebook notebooks/mante_rnn_reproduction.ipynb
```

### Luo-oriented hybrid notebook

```bash
jupyter notebook notebooks/luo_hybrid_pipeline.ipynb
```

---

## Quick smoke tests

### Baseline Mante path

```bash
PYTHONPATH=src python -c "from mante_rnn.config import ManteConfig; from mante_rnn.train import train_model, evaluate_accuracy; cfg=ManteConfig(); model, history = train_model(cfg, steps=10, batch_size=16); print(history.losses[-1], evaluate_accuracy(model, cfg))"
```

### Luo-oriented hybrid path

```bash
PYTHONPATH=src python -c "from mante_rnn.config import LuoHybridConfig; from mante_rnn.train import train_visual_switch_model, evaluate_visual_switch_accuracy; cfg=LuoHybridConfig(); model, history = train_visual_switch_model(cfg, steps=10, batch_size=8); print(history.total_loss[-1], evaluate_visual_switch_accuracy(model, cfg))"
```

---

## Why the repo is organized this way

The baseline Mante model is useful because it provides a clean reference for **cue-conditioned context-dependent computation**. The Luo-oriented notebook then asks a harder question:

> What has to change in an ANN before it starts to behave less like a cue-sufficient switcher and more like a system with **stimulus-triggered readout retuning**?

That is why the repo now includes both:

- a baseline reproduction track
- a Luo-question-driven extension track

---

## Notes

This repo aims for a **clear, runnable, research-oriented platform**, not a claim of exact historical or experimental reimplementation. The Mante path is the more direct reproduction target; the Luo path is the more exploratory ANN simulation path.
