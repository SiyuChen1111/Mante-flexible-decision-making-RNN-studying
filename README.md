# Mante Flexible Decision-Making RNN Study

This repository contains a **practical PyTorch reproduction** of the context-dependent selective integration RNN from:

- Mante et al., *Context-dependent computation by recurrent dynamics in prefrontal cortex*, Nature (2013)
- the supplementary methods PDF in `ref/`

## What is reproduced

- the task structure: noisy motion + color evidence, with both signals always present
- the core network structure: **100-unit tanh rate RNN**, **4 inputs**, **1 scalar readout**, **1 ms** discretization, **tau = 10 ms**
- the paper's practical timing constants: **750 ms stimulus** and **200 ms post-stimulus**
- supervised choice readout at the **end of the post-stimulus period**, so the model must carry the decision beyond stimulus offset
- qualitative analyses for:
  - psychometric behavior
  - low-dimensional task-axis trajectories
  - approximate context-conditioned fixed/slow points

## Intentional deviations from the paper

- The original paper trained the RNN with **Hessian-free optimization**. This reproduction instead uses **PyTorch + Adam** so the model is easy to run locally.
- The paper compares the model to **monkey PFC recordings**. This repo does **not** reproduce those neural recordings; it only reproduces the **synthetic task, model, and model-side qualitative analyses**.
- The paper's targeted dimensionality reduction and fixed-point search are approximated with practical, documented utilities for a runnable notebook.
- Low-dimensional task axes are built from model weights for interpretability, rather than reproducing the paper's full activity-derived dimensionality reduction pipeline.
- Fixed-point analysis is a context-conditioned relaxation heuristic with Jacobian analysis on recovered states, not a full reproduction of the paper's optimization-based fixed-point census.

## Structure

- `src/mante_rnn/` - model, task generation, training, analysis, fixed-point utilities
- `notebooks/mante_rnn_reproduction.ipynb` - end-to-end notebook
- `ref/` - original paper PDFs

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the notebook

```bash
jupyter notebook notebooks/mante_rnn_reproduction.ipynb
```

## Quick smoke test

```bash
PYTHONPATH=src python -c "from mante_rnn.config import ManteConfig; from mante_rnn.train import train_model, evaluate_accuracy; cfg=ManteConfig(); model, history = train_model(cfg, steps=10, batch_size=16); print(history.losses[-1], evaluate_accuracy(model, cfg))"
```

## Notes

This repo aims for a **clear runnable reproduction**, not a claim of exact historical reimplementation.
