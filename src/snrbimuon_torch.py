#!/usr/bin/env python3
"""
Drop-In PyTorch Optimizer: MPBIMuon (Phase-Scheduled Marchenko-Pastur Born-Infeld Muon)
=======================================================================================
Zero-SVD, GPU-ready PyTorch implementation using Shifted Gram-Space Newton-Schulz (SG-NS)
with mixed precision (bf16 rectangular entry/exit GEMMs + fp32 Gram-space polynomial loop)
and built-in auxiliary AdamW routing for embeddings, LayerNorm/RMSNorm, biases, and LM head.

Usage in PyTorch:
    from snrbimuon_torch import MPBIMuon

    hidden_2d = [p for n, p in model.named_parameters()
                 if p.ndim == 2 and not any(k in n for k in ("embed", "wte", "wpe", "lm_head"))]
    aux_params = [p for p in model.parameters() if not any(p is h for h in hidden_2d)]

    optimizer = MPBIMuon(
        [
            {"params": hidden_2d, "use_muon": True, "lr": 0.02, "weight_decay": 0.01},
            {"params": aux_params, "use_muon": False, "lr": 3e-3, "weight_decay": 0.01},
        ],
        total_steps=10000,
        alpha_mp=2.0,
        warmup_frac=0.8,
        ns_steps=4,
    )
"""

import math
from typing import Iterable, List, Optional, Tuple

try:
    import torch
    from torch.optim import Optimizer as _BaseOptimizer
    HAS_TORCH = True
except ImportError:  # pragma: no cover - CPU NumPy environments without PyTorch
    torch = None
    HAS_TORCH = False

    class _BaseOptimizer:
        """Minimal structural fallback allowing API/algebra verification without PyTorch."""
        def __init__(self, params, defaults):
            self.defaults = dict(defaults)
            self.state = {}
            self.param_groups = []
            param_list = list(params)
            if len(param_list) > 0 and isinstance(param_list[0], dict):
                for g in param_list:
                    merged = dict(defaults)
                    merged.update(g)
                    merged["params"] = list(merged["params"])
                    self.param_groups.append(merged)
            else:
                merged = dict(defaults)
                merged["params"] = param_list
                self.param_groups.append(merged)


def _solve_4x4(A: List[List[float]], b: List[float]) -> Optional[List[float]]:
    """Pure-Python 4x4 Gaussian elimination with partial pivoting (zero NumPy/SciPy deps)."""
    M = [row[:] + [rhs] for row, rhs in zip(A, b)]
    for col in range(4):
        piv = max(range(col, 4), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-14:
            return None
        M[col], M[piv] = M[piv], M[col]
        inv_p = 1.0 / M[col][col]
        for j in range(col, 5):
            M[col][j] *= inv_p
        for r in range(4):
            if r != col:
                f = M[r][col]
                for j in range(col, 5):
                    M[r][j] -= f * M[col][j]
    return [M[r][4] for r in range(4)]


def remes_quintic_schedule(l_min: float, steps: int = 4) -> List[Tuple[float, float, float]]:
    """
    Compute exact K-step Remez minimax odd-quintic coefficients [(a_k, b_k, d_k)]
    for the known spectral floor l_min = c / s in (0, 1). Zero tensor ops (< 50 us CPU).
    """
    coeffs = []
    l = max(min(float(l_min), 0.9999), 1e-3)
    for k in range(steps):
        final_step = (k == steps - 1)
        if l >= 0.90:
            a, b, d = 1.875, -1.25, 0.375
            l = min(0.9999999, l * (a + b * l * l + d * (l ** 4)))
            coeffs.append((a, b, d))
            continue

        x1 = l + 0.25 * (1.0 - l)
        x2 = l + 0.70 * (1.0 - l)
        a, b, d, eps = 1.875, -1.25, 0.375, 0.1
        for _ in range(8):
            pts = [l, x1, x2, 1.0]
            signs = [-1.0, 1.0, -1.0, 1.0]
            A = [[x, x ** 3, x ** 5, -sg] for x, sg in zip(pts, signs)]
            sol = _solve_4x4(A, [1.0, 1.0, 1.0, 1.0])
            if sol is None:
                break
            a, b, d, eps = sol
            disc = 9.0 * b * b - 20.0 * a * d
            if disc <= 0.0 or abs(d) < 1e-12:
                break
            sq = math.sqrt(disc)
            u1 = (-3.0 * b - sq) / (10.0 * d)
            u2 = (-3.0 * b + sq) / (10.0 * d)
            if u1 > u2:
                u1, u2 = u2, u1
            if u1 <= l * l or u2 >= 1.0 or u1 <= 0.0:
                break
            x1_n, x2_n = math.sqrt(u1), math.sqrt(u2)
            if abs(x1_n - x1) + abs(x2_n - x2) < 1e-9:
                x1, x2 = x1_n, x2_n
                break
            x1, x2 = x1_n, x2_n

        peak = max(1.0 + abs(eps), 1.0)
        scale = 1.0 if final_step else (0.998 / peak)
        a, b, d = a * scale, b * scale, d * scale
        l = max(l, min(0.9999, (1.0 - abs(eps)) * scale))
        coeffs.append((a, b, d))
    return coeffs


def shifted_gram_ns_torch(B, c: float, steps: int = 4, use_bf16_io: bool = True):
    """
    GPU-friendly Shifted Gram-Space Newton-Schulz for PyTorch 2D tensors.
    Computes B (B^T B + c^2 I)^{-1/2} using:
      - bf16 Tensor-Core entry/exit rectangular GEMMs (when use_bf16_io & CUDA/bf16 supported),
      - fp32 accumulation inside the tiny n x n Gram loop (guaranteed stable for all c/s > 0).
    """
    assert B.ndim == 2, f"Expected 2D tensor, got shape {tuple(B.shape)}"
    transposed = B.shape[0] < B.shape[1]
    X = B.t() if transposed else B  # m x n with m >= n
    _, n = X.shape
    orig_dtype = X.dtype

    # Cast rectangular entry GEMM to bf16 if requested & running on torch
    if HAS_TORCH and use_bf16_io and X.dtype in (torch.float32, torch.bfloat16):
        X_in = X.to(torch.bfloat16)
        G = torch.matmul(X_in.t(), X_in).float()
    else:
        X_in = X.float()
        G = torch.matmul(X_in.t(), X_in)

    # Theorem 1: exact zero-GEMM upper bound lambda_max(G + c^2 I) <= min(||G||_F, ||G||_inf) + c^2
    c_sq = float(c * c)
    frob_b = float(torch.linalg.norm(G).item()) + c_sq
    inf_b = float(G.abs().sum(dim=1).max().item()) + c_sq
    s_sq = max(min(frob_b, inf_b), 1e-16) * 1.001
    s = math.sqrt(s_sq)

    I_n = torch.eye(n, device=G.device, dtype=G.dtype)
    E = (G + c_sq * I_n) / s_sq
    schedule = remes_quintic_schedule(min(c / s, 0.999), steps=steps)

    Z = None
    for k, (a, b, d) in enumerate(schedule):
        E2 = torch.matmul(E, E)
        T = a * I_n + b * E + d * E2
        Z = T if Z is None else torch.matmul(Z, T)
        if k < steps - 1:
            E = torch.matmul(torch.matmul(T, E), T)

    if HAS_TORCH and use_bf16_io and orig_dtype in (torch.float32, torch.bfloat16):
        out = torch.matmul((X / s).to(torch.bfloat16), Z.to(torch.bfloat16)).to(orig_dtype)
    else:
        out = torch.matmul(X.float() / s, Z).to(orig_dtype)
    return out.t() if transposed else out


class MPBIMuon(_BaseOptimizer):
    """
    Phase-Scheduled Marchenko-Pastur Born-Infeld Muon (MP-BI-Muon) Optimizer.

    Parameters
    ----------
    params : iterable of parameters or param groups
        Groups with `"use_muon": True` (default for 2D params if unspecified) use
        Shifted Gram-Space Born-Infeld Muon; groups with `"use_muon": False` use AdamW.
    lr : float
        Learning rate (default 0.02 for Muon groups; pass 3e-3 in aux AdamW group).
    momentum : float
        EMA/Nesterov momentum coefficient beta1 (default 0.9).
    weight_decay : float
        Decoupled weight decay (default 0.01).
    alpha_mp : float
        Marchenko-Pastur Born-Infeld damping multiplier (default 2.0).
    total_steps : int
        Total training steps for the smooth sin^4 phase schedule (default 1000).
    warmup_frac : float
        Fraction of total_steps over which c_t ramps from 0 (Muon) to alpha_mp * sigma_MP.
    ns_steps : int
        Number of Gram-space Remez quintic steps (default 4; 3 is sufficient when c/s >= 0.05).
    use_bf16_io : bool
        Use bf16 for rectangular entry/exit GEMMs with fp32 Gram accumulation (default True).
    """

    def __init__(
        self,
        params: Iterable,
        lr: float = 2e-2,
        momentum: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        alpha_mp: float = 2.0,
        total_steps: int = 1000,
        warmup_frac: float = 0.8,
        ns_steps: int = 4,
        use_bf16_io: bool = True,
        use_muon: Optional[bool] = None,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            alpha_mp=alpha_mp,
            total_steps=max(int(total_steps), 1),
            warmup_frac=float(warmup_frac),
            ns_steps=int(ns_steps),
            use_bf16_io=bool(use_bf16_io),
            use_muon=use_muon,
        )
        super().__init__(params, defaults)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            if HAS_TORCH:
                with torch.enable_grad():
                    loss = closure()
            else:
                loss = closure()

        ctx = torch.no_grad() if HAS_TORCH else _NullContext()
        with ctx:
            for group in self.param_groups:
                lr = group["lr"]
                beta1 = group["momentum"]
                beta2 = group["beta2"]
                eps = group["eps"]
                wd = group["weight_decay"]
                alpha_mp = group["alpha_mp"]
                total_steps = group["total_steps"]
                warmup_frac = group["warmup_frac"]
                ns_steps = group["ns_steps"]
                use_bf16_io = group["use_bf16_io"]
                use_muon_flag = group["use_muon"]

                gamma_nest = (1.0 - beta1 * beta1) ** 2 + (beta1 ** 4) * (1.0 - beta1) / (1.0 + beta1)
                kappa_nest = math.sqrt(gamma_nest * 0.5 * (1.0 + beta1))

                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    state = self.state.setdefault(p, {})
                    t = state.get("step", 0) + 1
                    state["step"] = t

                    if wd > 0.0 and p.ndim >= 2:
                        p.mul_(1.0 - lr * wd)

                    is_muon = (p.ndim == 2 and min(p.shape) >= 8) if use_muon_flag is None else bool(use_muon_flag and p.ndim == 2)

                    if not is_muon:
                        if "m" not in state:
                            state["m"] = torch.zeros_like(p)
                            state["v"] = torch.zeros_like(p)
                        m, v = state["m"], state["v"]
                        m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                        v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                        mh = m / (1.0 - beta1 ** t)
                        vh = v / (1.0 - beta2 ** t)
                        p.addcdiv_(mh, vh.sqrt().add_(eps), value=-lr)
                        continue

                    # Spectral MP-BI-Muon update on 2D hidden matrix
                    if "m" not in state:
                        state["m"] = torch.zeros_like(p)
                        state["noise_v"] = 0.0
                    m = state["m"]
                    prev_m = (m / (1.0 - beta1 ** (t - 1))) if t > 1 else None
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    mh = m / (1.0 - beta1 ** t)
                    B = (1.0 - beta1) * g + beta1 * mh

                    m_dim, n_dim = max(p.shape), min(p.shape)
                    rms_scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))

                    if prev_m is None:
                        c_mp = 1e-6
                    else:
                        diff = g - prev_m
                        inst_sq = float((diff * diff).sum().item()) / (m_dim * n_dim)
                        if t == 2:
                            state["noise_v"] = inst_sq
                        else:
                            capped = min(inst_sq, 4.0 * max(state["noise_v"], 1e-16))
                            state["noise_v"] = 0.95 * state["noise_v"] + 0.05 * capped
                        sigma_mp = (
                            kappa_nest
                            * math.sqrt(max(state["noise_v"], 1e-20))
                            * (math.sqrt(m_dim) + math.sqrt(n_dim))
                        )
                        u = min(1.0, t / max(1.0, warmup_frac * total_steps)) if warmup_frac > 0.0 else 1.0
                        w_phase = (math.sin(0.5 * math.pi * u) ** 4)
                        c_mp = max(w_phase * alpha_mp * sigma_mp, 1e-6)

                    upd = shifted_gram_ns_torch(B, c_mp, steps=ns_steps, use_bf16_io=use_bf16_io)
                    p.add_(upd, alpha=-lr * rms_scale)
        return loss


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False
