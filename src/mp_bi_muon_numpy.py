#!/usr/bin/env python3
"""
Phase-Scheduled Marchenko-Pastur Born-Infeld Muon (MP-BI-Muon) & Baselines
==========================================================================
Implements:
  - AdamW (Loshchilov & Hutter 2019)
  - Muon (5-step rectangular Newton-Schulz, Jordan 2024)
  - BulkBoost (noise-calibrated two-band SVD spectral shaping, Chaitanya et al. 2026)
  - Immediate MP-BI-Muon (ablation: w(t) = 1 from step 2)
  - Phase-Scheduled MP-BI-Muon (flagship: smooth w(t)^2 = sin^4(pi/2 * min(1, t/(w_frac*T)))
    transitioning from early pure-Muon feature discovery to late Marchenko-Pastur
    Wiener-Born-Infeld spectral damping via matrix-free Shifted Gram NS).
"""

import math
import numpy as np

from shifted_gram_ns import shifted_gram_ns, standard_rect_muon_ns


def exact_nesterov_mp_prefactor(beta: float) -> float:
    """
    Theorem 2 (Exact Nesterov Innovation -> Marchenko-Pastur Edge Conversion):
      For M_t = beta M_{t-1} + (1-beta) G_t and B_t = (1-beta) G_t + beta M_t
                                                    = (1-beta^2) G_t + beta^2 M_{t-1}:
      1. Under stationary i.i.d. per-entry noise variance tau^2:
           Var(M_{t-1,ij}) = [(1-beta)/(1+beta)] tau^2
           E[||G_t - M_{t-1}||_F^2] = m n [2/(1+beta)] tau^2
      2. Independent noise variance of Nesterov buffer B_t:
           Var(B_{t,ij}) = [(1-beta^2)^2 + beta^4 (1-beta)/(1+beta)] tau^2
                         = gamma_Nest(beta) * tau^2
      3. Marchenko-Pastur bulk upper edge of B_t noise matrix (m x n):
           sigma_MP = sqrt(Var(B_{t,ij})) * (sqrt(m) + sqrt(n))
                    = kappa_Nest(beta) * sqrt(||Delta_t||_F^2 / (m n)) * (sqrt(m) + sqrt(n))
         where kappa_Nest(beta) = sqrt(gamma_Nest(beta) * (1 + beta) / 2).
    """
    gamma_nest = (1.0 - beta * beta) ** 2 + (beta ** 4) * (1.0 - beta) / (1.0 + beta)
    return math.sqrt(gamma_nest * 0.5 * (1.0 + beta))


class MPBIMuonOptimizer:
    def __init__(
        self,
        params,
        kind: str = "mp_bi_scheduled",
        lr: float = 1e-2,
        aux_lr: float = 3e-3,
        wd: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.999,
        alpha_mp: float = 2.0,
        total_steps: int = 300,
        warmup_frac: float = 0.8,
        ns_steps: int = 4,
        sgns_mode: str = "fp64",
        bulk_gain: float = 0.4,
        spectral_mask=None,
    ):
        self.params = params
        self.kind = kind
        self.lr = lr
        self.aux_lr = aux_lr
        self.wd = wd
        self.beta1 = beta1
        self.beta2 = beta2
        self.alpha_mp = alpha_mp
        self.total_steps = max(int(total_steps), 1)
        self.warmup_frac = float(warmup_frac)
        self.ns_steps = int(ns_steps)
        self.sgns_mode = sgns_mode
        self.bulk_gain = bulk_gain
        self.spectral_mask = spectral_mask
        self.kappa_nest = exact_nesterov_mp_prefactor(beta1)

        self.t = 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.noise_v = [0.0 for _ in params]
        self.last_c_over_s = []

    def _phase_weight(self) -> float:
        if self.kind == "mp_bi_immediate" or self.warmup_frac <= 0.0:
            return 1.0
        u = min(1.0, self.t / max(1.0, self.warmup_frac * self.total_steps))
        s = math.sin(0.5 * math.pi * u)
        return (s * s) ** 2  # sin^4: flat ~0 during early feature discovery, smooth rise to 1 late

    def step(self, grads):
        self.t += 1
        w_phase = self._phase_weight()
        c_ratios = []

        for i, (p, g) in enumerate(zip(self.params, grads)):
            if self.wd > 0.0 and p.ndim >= 2:
                p *= (1.0 - self.lr * self.wd)

            is_mat = (
                bool(self.spectral_mask[i])
                if self.spectral_mask is not None
                else (p.ndim == 2 and min(p.shape) >= 8)
            )
            if self.kind == "adamw" or not is_mat:
                self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
                self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g * g)
                mh = self.m[i] / (1.0 - self.beta1 ** self.t)
                vh = self.v[i] / (1.0 - self.beta2 ** self.t)
                eff_lr = self.lr if self.kind == "adamw" else self.aux_lr
                p -= eff_lr * mh / (np.sqrt(vh) + 1e-8)
                continue

            prev_m = self.m[i] / (1.0 - self.beta1 ** (self.t - 1)) if self.t > 1 else None
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            mh = self.m[i] / (1.0 - self.beta1 ** self.t)
            B = (1.0 - self.beta1) * g + self.beta1 * mh
            m_dim, n_dim = max(p.shape), min(p.shape)
            rms_scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))

            # Online Marchenko-Pastur noise edge (initialized cleanly at t == 2)
            sigma_mp = 0.0
            if prev_m is not None:
                diff = g - prev_m
                inst_sq = float(np.sum(diff * diff)) / (m_dim * n_dim)
                if self.t == 2:
                    self.noise_v[i] = inst_sq
                else:
                    # Huber-like 4x cap prevents single gradient spikes from inflating noise_v
                    capped = min(inst_sq, 4.0 * max(self.noise_v[i], 1e-16))
                    self.noise_v[i] = 0.95 * self.noise_v[i] + 0.05 * capped
                sigma_mp = (
                    self.kappa_nest
                    * math.sqrt(max(self.noise_v[i], 1e-20))
                    * (math.sqrt(m_dim) + math.sqrt(n_dim))
                )

            if self.kind == "muon_ns":
                upd = standard_rect_muon_ns(B, steps=5) * rms_scale
            elif self.kind == "bulkboost":
                # Noise-calibrated two-band BulkBoost baseline (Chaitanya et al. 2026)
                U, s, Vt = np.linalg.svd(B, full_matrices=False)
                edge = max(self.alpha_mp * sigma_mp, 1e-6)
                w = np.where(s >= edge, 1.0, self.bulk_gain)
                upd = (U * w[None, :]) @ Vt * rms_scale
            elif self.kind in ("mp_bi_immediate", "mp_bi_scheduled"):
                c_mp = max(w_phase * self.alpha_mp * sigma_mp, 1e-6)
                b_norm = float(np.linalg.norm(B)) + 1e-12
                c_ratios.append(c_mp / b_norm)
                upd = shifted_gram_ns(B, c_mp, steps=self.ns_steps, mode=self.sgns_mode) * rms_scale
            else:
                raise ValueError(f"Unknown optimizer kind: {self.kind}")
            p -= self.lr * upd

        self.last_c_over_s = c_ratios
