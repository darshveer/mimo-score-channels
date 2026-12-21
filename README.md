# Score-Based Generative Models for Pilot-Starved RIS-Assisted Massive MIMO Channel Estimation

This repository implements score-based diffusion channel estimation for 28 GHz Reconfigurable Intelligent Surface (RIS)-assisted massive MIMO systems ($N_t = 64$, $N_r = 16$, $M = 38$ pilots, $\alpha = M/N_t = 0.594$), extending the original Arvinte & Tamir MIMO score-based channel estimation framework with:

- **Unitary 2D-DFT Beamspace Score Prior** (`NCSNv2Deepest`, 400 epochs, 5.89M params): compacts ~86.7% of indoor SimRIS channel energy into 22/1,024 angular bins (2.15%) and uses the exact closed-form Parseval-Wirtinger gradient without autograd through FFTs.
- **Cusp-Free Circular Complex Likelihood**: replaces the real-valued $\sigma_n^2/2 + \sigma_t^2$ denominator with the exact circular complex Gaussian variance $\sigma_n^2 + \sigma_t^2$, removing a +6 dB noisy gradient gain error and eliminating the non-monotonic low-SNR cusp across $-5$ to $0$ dB.
- **In-Loop ISTA-Langevin Soft-Thresholding**: embeds complex proximal shrinkage (`prox_{\lambda \alpha_t \|\cdot\|_1}`) inside every Annealed Langevin Dynamics (ALD) step to suppress inactive-bin Brownian noise accumulation.
- **Comprehensive Benchmarks**: classical (`LS`, `LMMSE`), compressed sensing (`OMP`, `SOMP`, `MMV-SBL` Oracle & Fair-EM), spatial vs. beamspace vs. dual-domain fusion, non-ideal hardware perturbations (phase jitter & diffuse scattering), zero-shot OOD outdoor UMi generalization, $N_{\mathrm{RIS}} \in [16, 400]$ scaling, multi-slot Hadamard sounding, and RTX 4060 latency profiling.

A persistent knowledge graph of this repository is checked in under [`graphify-out/`](graphify-out/) (`GRAPH_REPORT.md`, `graph.json`, `graph.html`).

## Setup

This project targets Python `3.11` (see `pyproject.toml`). Experiments were evaluated with PyTorch `2.3.1+cu118` on an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM).

### Option 1: Using `pip`

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### Option 2: Using `uv`

```bash
uv venv
uv sync
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate
```

## Datasets & Trained Checkpoints

Large binary files (`*.mat`, `*.pt`, `*.zip`) are excluded via `.gitignore`:

- **CDL Channels** (original Arvinte & Tamir notebooks): download from the [UTexas Box dataset link](https://utexas.box.com/s/f7g7yqdw5w0fea0b59aym3xsvbvw1uch) and place `CDL-{A,B,C,D}_Nt64_Nr16_ULA0.50_seed{1234,4321}.mat` inside `data/`.
- **SimRIS Datasets** (placed in repo root, generated via the sibling `RIS-Sim/` MATLAB SimRIS v2.0 project):
  - `RIS_Channels.mat` — 10,000 indoor office channels ($N_{\mathrm{RIS}} = 64$)
  - `RIS_Channels_OOD_UMi.mat` — 4,000 outdoor UMi channels ($N_{\mathrm{RIS}} = 256$, zero-shot OOD)
  - `RIS_Channels_NRIS_Sweep.mat` — $N_{\mathrm{RIS}} \in \{16, 36, 64, 100, 144, 256, 400\}$ scaling sweep
- **Model Checkpoints** (expected under `models/`):
  - `models/score/RIS-Beamspace/final_model.pt` (400-ep 2D-DFT beamspace NCSNv2)
  - `models/score/RIS-Total/final_model.pt` (400-ep spatial NCSNv2)
  - `models/score_sde/CDL-C/final_model.pt` (400-ep continuous VE-SDE NCSN++)

## Key Verified Results

Clean indoor NMSE (`agg_db`, $N_{\mathrm{test}} = 10$, $\alpha = 0.594$), sourced from `dual_domain_evaluation/ieee_paper_suite_results.json`:

| Method | -10 dB | -5 dB | 0 dB | 5 dB | 10 dB | 15 dB | 20 dB | 25 dB | 30 dB |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Least Squares (ML) | +21.60 | +16.59 | +11.80 | +7.03 | +2.69 | -0.69 | -2.81 | -3.65 | -3.98 |
| Linear MMSE | +6.92 | +5.67 | +4.88 | +3.38 | +0.97 | -1.69 | -3.99 | -5.15 | -5.66 |
| OMP ($K=6$) | +17.78 | +12.62 | +7.80 | +3.02 | -1.17 | -5.22 | -8.10 | -9.53 | -10.21 |
| SOMP ($K=6$) | +13.68 | +8.52 | +3.88 | -0.45 | -4.41 | -6.92 | -8.33 | -8.81 | -8.74 |
| MMV-SBL Fair (EM) | +8.07 | +3.67 | -0.17 | -2.93 | -5.68 | -8.57 | -10.57 | -12.19 | -13.09 |
| MMV-SBL Oracle ($\sigma_n^2$) | +4.84 | +0.83 | -1.59 | -3.90 | -6.32 | -8.94 | -10.97 | -12.60 | -13.31 |
| Spatial NCSNv2 (Cusp-Free) | +5.88 | +4.61 | +2.34 | -2.22 | -6.17 | -8.83 | -11.28 | -12.92 | -14.53 |
| Beamspace (Old Low-SNR Cusp) | -0.61 | -0.52 | -0.33 | -2.66 | -6.84 | -10.09 | -12.90 | -15.13 | -16.44 |
| **Pure Beamspace (Ours)** | **-0.38** | **-1.21** | **-2.59** | **-4.57** | -6.73 | -9.93 | -12.79 | -15.02 | -16.35 |
| **Dual-Domain Fused (Ours)** | **-0.38** | **-1.21** | **-2.59** | -4.41 | **-7.69** | **-10.28** | **-13.27** | **-15.40** | **-17.28** |

### RTX 4060 Inference Latency

- **Classical / CS:** LS `0.44 ms`, SOMP `3.33 ms`, OMP `3.90 ms`, LMMSE `7.26 ms`, MMV-SBL Oracle `472.4 ms`, MMV-SBL Fair-EM `549.4 ms`.
- **Spatial NCSNv2 ALD (6,933 NFE):** `223.73 s` ($B=1$) | `2.01 s/ch` ($B=180$).
- **Pure Beamspace NCSNv2 (6,933 NFE):** `265.04 s` ($B=1$) | `2.17 s/ch` ($B=340$) — ~1.9× faster than Dual-Domain Fused (`520.76 s` / `4.05 s/ch`).
- **NCSN++ VE-SDE (6,933 NFE):** `183.25 s` ($B=1$) | `1.06 s/ch` ($B=180$).

For full trade-off analysis and non-ideal hardware perturbation results, see [`dual_domain_evaluation/FINDINGS_AND_MODEL_VERDICT.md`](dual_domain_evaluation/FINDINGS_AND_MODEL_VERDICT.md).

## Running the Main Scripts

```powershell
# Full IEEE paper benchmark suite + RTX 4060 latency profiling
python notebooks/eval_ieee_paper_suite.py

# Fixed 20 dB SNR sweep across N_RIS = 16..400 (requires RIS_Channels_NRIS_Sweep.mat)
python notebooks/eval_nris_sweep.py

# Regenerate all publication figures (400 DPI PNGs in paper_figures/)
python paper_figures/fig1_architecture_gen.py
python paper_figures/generate_ieee_figures.py

# Train the 400-epoch 2D-DFT beamspace score prior
python notebooks/train_beamspace_to_epoch400.py
```

## Repository Structure

```text
mimo-score-channels/
├── README.md                                  # Project overview, setup, results, and guide
├── RESEARCH_FINDINGS_AND_EXPERIMENTS.md       # Historical Sept–Oct 2026 research log & derivations
├── pyproject.toml / requirements.txt / uv.lock
├── ncsnv2/                                    # NCSNv2 score network architecture, losses, configs
├── src/score_based_channels/                  # Core models, loaders, samplers, classical/CS baselines
├── notebooks/
│   ├── NCSNv2_no_SDE_workflow_RIS.ipynb       # RIS-assisted NCSNv2 notebook workflow
│   ├── NCSNv2_no_SDE_workflow.ipynb           # Original CDL NCSNv2 workflow
│   ├── NCSNpp_SDE_workflow.ipynb              # Continuous VE-SDE NCSN++ workflow (AdaGroupNorm)
│   ├── eval_ieee_paper_suite.py               # Master GPU benchmark & latency profiler
│   ├── eval_nris_sweep.py                     # N_RIS in [16..400] scaling sweep
│   ├── eval_multi_slot_ris.py                 # 2-slot Hadamard RIS sounding benchmark
│   ├── fix_ls_and_ood_umi.py                  # LS & OOD UMi evaluation helper
│   ├── investigate_kink.py                    # Circular complex likelihood cusp root-cause script
│   ├── run_kink_free_benchmark.py             # Cusp-free clean SNR benchmark
│   ├── eval_kink_free_perturbations.py        # Cusp-free phase jitter & diffuse scattering tests
│   ├── train_beamspace_to_epoch400.py         # 400-epoch beamspace NCSNv2 training script
│   ├── train_beamspace_score.py               # Initial 60-epoch beamspace training script
│   ├── resume_train_beamspace.py              # Extended beamspace training script
│   ├── benchmark_sampling_schemes.py          # ALD vs DPS vs PnP sampling benchmark
│   ├── notebook_outputs/                      # Saved CDL-C workflow outputs & plots
│   ├── results/                               # Saved CDL-C inference figures
│   └── *.py                                   # Additional exploratory & ablation scripts
├── notebook_outputs/ncsnv2_ris/               # RIS training curves, CS & scenario evaluation plots/JSONs
├── results/score/train-RIS-Total_test-RIS-Total/
├── dual_domain_evaluation/
│   ├── FINDINGS_AND_MODEL_VERDICT.md          # Authoritative cusp-free evaluation & verdict
│   ├── ieee_paper_suite_results.json          # Master benchmark & latency JSON
│   ├── nris_sweep_results.json                # N_RIS sweep JSON
│   ├── kink_free_*.json / *.png               # Cusp-free clean & perturbation results/figures
│   └── benchmark_results_full.json / *.png    # Earlier dual-domain comparison artifacts
├── paper_figures/                             # IEEE figure generators & 400 DPI PNGs (fig1–fig7)
├── test_cs_baselines.py / test_sbl_lasso.py / run_cs_full_snr_sweep.py  # Standalone CS baseline scripts
└── graphify-out/                              # Committed knowledge graph (graph.json, GRAPH_REPORT.md, graph.html)
```

## Knowledge Graph (`graphify-out/`)

The codebase structure, module relationships, and community hubs are mapped with [graphify](https://github.com/safishamsi/graphify) under `graphify-out/`:

- `graphify-out/GRAPH_REPORT.md` — summary of communities, god nodes, surprising connections, and suggested questions.
- `graphify-out/graph.json` — full queryable graph (NetworkX / `graphify query`).
- `graphify-out/graph.html` — interactive browser visualization.

Local cache and scratch files (`graphify-out/cache/`, `graphify-out/.graphify_*`) are excluded in `.gitignore`.

## Paper and Citation

This codebase builds on the work of Arvinte and Tamir:

### arXiv preprint

Marius Arvinte and Jonathan I. Tamir, *MIMO Channel Estimation using Score-Based Generative Models*, arXiv:2204.07122, 2022.

- [arXiv abstract page](https://arxiv.org/abs/2204.07122)

### IEEE journal version

Marius Arvinte and Jonathan I. Tamir, *MIMO Channel Estimation Using Score-Based Generative Models*, *IEEE Transactions on Wireless Communications*, vol. 22, no. 6, pp. 3698-3713, June 2023. DOI: `10.1109/TWC.2022.3220784`.

- [IEEE Xplore page](https://ieeexplore.ieee.org/document/9957135)
- [IEEE stamp PDF link](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=9957135)

### BibTeX

```bibtex
@article{arvinte2023mimo,
  author = {Arvinte, Marius and Tamir, Jonathan I.},
  title = {MIMO Channel Estimation Using Score-Based Generative Models},
  journal = {IEEE Transactions on Wireless Communications},
  volume = {22},
  number = {6},
  pages = {3698--3713},
  year = {2023},
  doi = {10.1109/TWC.2022.3220784}
}

@misc{arvinte2022mimo,
  author = {Arvinte, Marius and Tamir, Jonathan I.},
  title = {MIMO Channel Estimation using Score-Based Generative Models},
  year = {2022},
  eprint = {2204.07122},
  archivePrefix = {arXiv},
  primaryClass = {eess.SP},
  url = {https://arxiv.org/abs/2204.07122}
}
```
