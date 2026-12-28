# Shifted Gram-Space Newton–Schulz for Marchenko–Pastur Born–Infeld Matrix Optimization (`MP-BI-Muon`)

**Author:** Peyton Randolph Barrett (`p@eftc.us`) — *Independent Theoretical Physics Research*

## Overview
This repository accompanies **Paper XVI**: *Shifted Gram-Space Newton–Schulz for Marchenko–Pastur Born–Infeld Matrix Optimization: Matrix-Free Spectral Wiener Damping, Mixed-Precision Stability, and Phase-Scheduled Transformer Benchmarks*.

Building on recent 2025–2026 advances in spectral matrix optimization—including **Muon** (Jordan *et al.* 2024), **Polar Express** (Amsel *et al.* 2025), **Gram Newton–Schulz** (Zhang, Amsel, Chen & Dao 2026), **Tikhonov-damped polar updates** (*MuonTikh*, Shulgin *et al.* 2026; *Phases of Muon*, Paquette *et al.* 2026), **shifted-Gram spectral targeting** (Goyal & Ramkumar 2026), **dynamic spectral shaping** (*DynMuon*, Wu *et al.* 2026; *FREON*, Shumaylov *et al.* 2026), and **Marchenko–Pastur bulk-edge calibration** (*BulkBoost*, Chaitanya *et al.* 2026)—this work presents **Phase-Scheduled `MP-BI-Muon`**, a unified, zero-SVD synthesis computing the smooth Tikhonov/Born–Infeld filter
$$\Phi_{\mathrm{BI}}(B; c_t) = B\left(B^\top B + c_t^2 I_n\right)^{-1/2} = U\,\mathrm{diag}\!\left(\frac{\sigma_i}{\sqrt{\sigma_i^2 + c_t^2}}\right)V^\top$$
using a single scalar diagonal shift $+c_t^2 I_n$ inside Gram-space Newton–Schulz (`SG-NS`) with a zero-GEMM guaranteed spectral bound, a 4-point Remez minimax odd-quintic schedule, Hopper/Blackwell mixed-precision (`bf16` rectangular GEMMs + `fp32` Gram accumulation), a single-scalar online Nesterov Marchenko–Pastur bulk-edge estimator (no split-minibatch passes), and a $\sin^4$ two-phase cooldown ramp.

## Repository Structure
- `src/shifted_gram_ns.py`: Matrix-free `SG-NS` solver (`fp64`, `fp32`, `pure_bf16`, `mixed_bf16_fp32`), Theorem 1 spectral bound, exact 4-point Remez minimax quintic schedule, and FLOP/wall-clock speed audit.
- `src/mp_bi_muon_numpy.py`: NumPy `MPBIMuonOptimizer` + baselines (`AdamW`, `Muon (Rect NS5)`, `BulkBoost (SVD)`, `Immediate MP-BI`).
- `src/snrbimuon_torch.py`: Standalone, GPU-ready drop-in PyTorch `MPBIMuon(torch.optim.Optimizer)` class with mixed `bf16`/`fp32` Gram execution and auxiliary AdamW routing.
- `src/benchmarks_models.py`: Verified 2-layer MLP, 2-layer Pre-RMSNorm Causal Transformer LM (exact analytical backprop verified to `8.96e-07`), and high-variance REINFORCE RL contextual bandit.
- `scripts/run_all_tests.py`: Full **36/36** verification and 3-seed benchmark suite exporting JSON outputs to `results/`.
- `scripts/generate_figures.py`: Pure-Python vector PDF generator producing all 4 manuscript figures directly from `results/*.json`.
- `paper/`: LaTeX source (`main.tex`, `references.bib`), 4 vector PDF figures (`fig1`–`fig4`), and compiled PDF (`Paper16_Shifted_Gram_Born_Infeld_Muon_Optimizer.pdf`).

## Key Verified Results (`36/36 PASS`)
- **Exactness & Hardware Precision (`512x128`, $\kappa = 10^4$):** `SG-NS(5)` hits `9.62e-15` in `fp64` (`8.91e-04` in 3 steps at `c=0.10`), and mixed `bf16`/`fp32` eliminates naive `bf16` underflow (`1.45e+11 -> 1.40e-01` at `c=0.003`, $4\times$ more accurate than standard Muon NS(5)).
- **Speed (`4:1` FFN shapes):** `1.93×` faster than 5-step rectangular Muon (`2.19×–2.86×` faster than exact SVD) on `1024x256` and `2048x512`.
- **PyTorch Equivalence:** Drop-in `MPBIMuon` matches NumPy reference to `3.06e-15` (2D weights) and `9.64e-17` (1D aux AdamW).
- **Ill-Conditioned MLP ($\kappa_X^2 = 10^4$):** Beats both Muon and AdamW in low noise (`0.00113` vs. `0.00126` Muon, `0.00178` AdamW) and cures Muon's high-noise failure (`0.01679` vs. `0.02022` Muon, `0.01772` AdamW).
- **2-Layer Causal Transformer LM (Clean Pretrain, 3 seeds):** `0.6477` val loss (`PPL 1.91`) vs. `0.6671` Muon, `0.6675` BulkBoost (SVD), `0.6792` AdamW.
- **High-Variance Policy-Gradient RL:** `0.7911` (`86.2%` oracle gain) at $\alpha_{\mathrm{MP}}=0.5$ vs. `0.7894` Muon, `0.7873` AdamW, `0.7801` BulkBoost.

## Reproducing All Results & Figures
```bash
python3 scripts/run_all_tests.py
python3 scripts/generate_figures.py
```
