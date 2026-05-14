# CALM: Calibration for Large Models via Bilevel Optimization

This repository contains the official implementation of

> **Beyond Post-Hoc Temperature Scaling: Bilevel Optimization for LLM Calibration**
> Under review at COLM 2026.
> [`docs/paper.pdf`](docs/paper.pdf)

CALM is a training-time calibration framework for aligned large language models.
It formulates calibration-oriented loss design as a bilevel optimization problem
in which (i) the lower level fine-tunes the model under a parametric loss and
(ii) the upper level selects temperature-like loss hyperparameters on held-out
inputs to **maximize predictive entropy**. To make this practical at LLM scale,
CALM uses a first-order approximation inspired by [BOME (Liu et al., 2022)](https://arxiv.org/abs/2209.08709)
that avoids second-order derivatives and Hessian inversion.

Across four aligned models (Llama-3.1-Tulu-8B, Vicuna-7B, OLMo-2-7B, Mistral-7B)
CALM achieves the strongest accuracy–calibration trade-off in the **out-of-domain**
setting, where post-hoc temperature scaling fails to generalize.

---

## Repository layout

```
calm/
├── src/calm/             # Python package: bilevel engine, model wrapper, helpers
│   ├── engine.py
│   ├── model.py          # Logit_2level wrapper (additive shifts + class-wise temperature)
│   └── misc.py
├── train/                # One self-contained script per (method × setting)
│   ├── train_calm_ood.py            # CALM, OOD (Alpaca → MCQA)
│   ├── train_calm_id.py             # CALM, ID  (MCQA  → MCQA)
│   ├── train_iterate_ood.py         # Iterate baseline, OOD
│   ├── train_iterate_id.py          # Iterate baseline, ID
│   ├── train_regularization_ood.py  # Entropy-regularization baseline, OOD
│   ├── train_regularization_id.py   # Entropy-regularization baseline, ID
│   └── train_label_smoothing_id.py  # Label-smoothing baseline (ID only)
├── eval/                 # Inference, calibration metrics, plots
│   ├── inference_mcqa.py
│   ├── temperature_scaling.py       # post-hoc TS, in-domain
│   ├── temperature_scaling_ood.py   # post-hoc TS, out-of-domain
│   ├── ece.py            # confidence ECE
│   ├── cwece.py          # class-wise ECE
│   ├── calibration.py
│   └── plot_reliability.py          # classwise reliability diagrams
├── scripts/              # Convenience shell wrappers
│   ├── train_calm_ood.sh
│   ├── train_calm_id.sh
│   ├── train_baselines.sh
│   ├── eval_mcqa.sh
│   ├── eval_lm_harness.sh
│   ├── temperature_scaling.sh
│   ├── download_mcqa.py
│   └── download_mmlu.sh
├── configs/              # Best hyperparameters from Tables 5–7 of the paper
│   ├── calm_ood.yaml
│   ├── calm_id.yaml
│   └── baselines.yaml
├── docs/paper.pdf
├── requirements.txt
├── LICENSE               # MIT
└── README.md
```

---

## Installation

```bash
git clone https://anonymous.4open.science/r/calm-XXXX
cd calm
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Hardware: experiments in the paper use a single **NVIDIA A100 (40 GB)** GPU.
CALM peak memory is ~38 GB; baselines require ~20 GB.

---

## Data

- **MCQA** (4-way multiple choice; aggregates MMLU, MedMCQA, OpenBookQA,
  ARC-Challenge): hosted on Hugging Face at
  [`aaronwzl/mcqa_calibration_dataset`](https://huggingface.co/datasets/aaronwzl/mcqa_calibration_dataset).
- **Alpaca** (52,002 instruction-response pairs): used for OOD training.

```bash
python scripts/download_mcqa.py   # downloads MCQA into data/
bash   scripts/download_mmlu.sh   # optional, raw MMLU for analyses
```

---

## Reproducing the paper

The default hyperparameters in `configs/` reproduce Tables 1–3.

### Table 1 — OOD calibration (primary evaluation)

```bash
# Train CALM
bash scripts/train_calm_ood.sh vicuna       # or llama / mistral / olmo

# Evaluate on MCQA
bash scripts/eval_mcqa.sh checkpoints/calm_ood/vicuna_llr_0.001_ulr_1e-5 \
                          lmsys/vicuna-7b-v1.5

# Baselines
bash scripts/train_baselines.sh iterate         ood vicuna
bash scripts/train_baselines.sh regularization  ood vicuna
bash scripts/temperature_scaling.sh ood lmsys/vicuna-7b-v1.5
```

### Table 2 — ID calibration

```bash
bash scripts/train_calm_id.sh vicuna
bash scripts/train_baselines.sh iterate         id vicuna
bash scripts/train_baselines.sh regularization  id vicuna
bash scripts/train_baselines.sh label_smoothing id vicuna
bash scripts/temperature_scaling.sh id lmsys/vicuna-7b-v1.5
```

### Table 3 — Language ability retention

```bash
# Five benchmarks: HellaSwag, ARC-Easy, ARC-Challenge, WinoGrande, PIQA
bash scripts/eval_lm_harness.sh checkpoints/calm_ood/vicuna_llr_0.001_ulr_1e-5 \
                                results/lm_eval/calm_ood_vicuna
```

### Reliability diagrams (Figures 1, 2, 3)

```bash
python eval/plot_reliability.py \
  --inference_dir checkpoints/calm_ood/vicuna_llr_0.001_ulr_1e-5/inference \
  --output figures/calm_ood_vicuna.pdf
```

---

## Method summary

The bilevel formulation (Eq. 8 in the paper) is

```
min_{α, θ}   L_ent^{S_V}(α, θ)              ← entropy on held-out inputs (upper)
   subject to   θ ∈ argmin_{θ'} L_tr^{S_T}(θ'; α)   ← cross-entropy (lower)
```

where `α = (l, τ)` are class-wise additive logit shifts and class-dependent
temperatures (`Logit_2level` in `src/calm/model.py`). Standard hypergradient
estimation requires Hessian-inverse terms that are infeasible at LLM scale,
so CALM uses a **first-order surrogate** built from `T = 20` inner gradient
steps (Algorithm 1, Appendix A of the paper).

| Component                        | File                            |
|----------------------------------|---------------------------------|
| Inner / outer training loop      | `src/calm/engine.py`            |
| Logit-2level wrapper for `α`     | `src/calm/model.py`             |
| Distributed / fp16 helpers       | `src/calm/misc.py`              |
| OOD entry point                  | `train/train_calm_ood.py`       |
| ID  entry point                  | `train/train_calm_id.py`        |

---

## Citation

```bibtex
@inproceedings{calm2026,
  title     = {Beyond Post-Hoc Temperature Scaling: Bilevel Optimization for LLM Calibration},
  author    = {Anonymous Authors},
  booktitle = {Conference on Language Modeling (COLM)},
  year      = {2026},
  note      = {Under review.}
}
```

---

## Acknowledgements

The first-order bilevel scheme is inspired by **BOME**
([Liu et al., 2022](https://arxiv.org/abs/2209.08709)). MCQA aggregates
MMLU, MedMCQA, OpenBookQA, and ARC-Challenge. Language-ability retention
uses [`lm-evaluation-harness`](https://github.com/EleutherAI/lm-evaluation-harness).

## License

MIT — see [`LICENSE`](LICENSE).
