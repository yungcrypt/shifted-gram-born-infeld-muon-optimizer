#!/usr/bin/env python3
"""
Shifted Gram-Space Newton-Schulz (SG-NS) for Matrix Born-Infeld Saturation
==========================================================================
Computes the regularized polar / matrix Wiener-Born-Infeld operator:

    Phi_BI(B; c) = B (B^T B + c^2 I_n)^{-1/2}
                 = U diag(sigma_i / sqrt(sigma_i^2 + c^2)) V^T

strictly matrix-free (zero SVD) using only:
  - 1 entry rectangular Gram GEMM:   G = X^T X  (n x n)
  - 1 scalar diagonal shift:         G_shift = G + c^2 I_n
  - K tiny n x n symmetric GEMMs:    Remez minimax quintic iteration for E_0^{-1/2}
  - 1 exit rectangular GEMM:         Phi_BI = (X / s) @ Z_K

Supports fp64, fp32, naive pure_bf16, and Hopper/Blackwell mixed_bf16_fp32
(bf16 rectangular entry/exit GEMMs + fp32 Gram-space polynomial accumulation).
"""

import math
import time
import numpy as np


def to_bf16(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 round-to-nearest-even float32 -> bfloat16 quantization."""
    x32 = np.asarray(x, dtype=np.float32)
    u = x32.view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    u_bf16 = (u + rounding_bias) & np.uint32(0xFFFF0000)
    return u_bf16.view(np.float32)


def exact_bi_map(B: np.ndarray, c: float) -> np.ndarray:
    """Ground-truth Born-Infeld map B (B^T B + c^2 I)^{-1/2} via exact SVD."""
    U, s, Vt = np.linalg.svd(B, full_matrices=False)
    scale = s / np.sqrt(s * s + c * c)
    return (U * scale[None, :]) @ Vt


def standard_rect_muon_ns(B: np.ndarray, steps: int = 5, bf16: bool = False) -> np.ndarray:
    """Standard 5-step rectangular Newton-Schulz polar approximation (Jordan 2024)."""
    transposed = B.shape[0] < B.shape[1]
    X = B.T if transposed else B
    norm = float(np.linalg.norm(X)) + 1e-7
    X = X / norm
    if bf16:
        X = to_bf16(X)
    a, b, d = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        A = X.T @ X
        if bf16:
            A = to_bf16(A)
        A2 = A @ A
        if bf16:
            A2 = to_bf16(A2)
        P = b * A + d * A2
        if bf16:
            P = to_bf16(P)
        X = a * X + X @ P
        if bf16:
            X = to_bf16(X)
    X = X.astype(np.float64)
    return X.T if transposed else X


def optimal_quintic_step_coeffs(l_min: float, final_step: bool = False):
    """
    Exact 4-point Remez minimax odd quintic q(x) = x * (a + b x^2 + d x^4)
    approximating 1 on [l_min, 1.0].

    On intermediate steps, rescaled by 0.998 / (1 + eps) so q(x) <= 0.998 on [0, 1]
    (zero overshoot -> unconditional stability). For l_min >= 0.90, uses exact
    monotone Halley/Pade quintic (15/8, -10/8, 3/8) with 5th-order local convergence.
    """
    l = max(min(float(l_min), 0.9999), 1e-3)
    if l >= 0.90:
        l_next = min(0.9999999, l * (1.875 - 1.25 * l * l + 0.375 * (l ** 4)))
        return (1.875, -1.25, 0.375), l_next

    x1 = l + 0.25 * (1.0 - l)
    x2 = l + 0.70 * (1.0 - l)
    a, b, d, eps = 1.875, -1.25, 0.375, 0.1

    for _ in range(8):
        pts = np.array([l, x1, x2, 1.0], dtype=np.float64)
        signs = np.array([-1.0, 1.0, -1.0, 1.0], dtype=np.float64)
        A = np.column_stack([pts, pts ** 3, pts ** 5, -signs])
        try:
            sol = np.linalg.solve(A, np.ones(4, dtype=np.float64))
        except np.linalg.LinAlgError:
            break
        a, b, d, eps = float(sol[0]), float(sol[1]), float(sol[2]), float(sol[3])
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
        x1_new, x2_new = math.sqrt(u1), math.sqrt(u2)
        if abs(x1_new - x1) + abs(x2_new - x2) < 1e-9:
            x1, x2 = x1_new, x2_new
            break
        x1, x2 = x1_new, x2_new

    peak = max(1.0 + abs(eps), 1.0)
    scale = 1.0 if final_step else (0.998 / peak)
    a, b, d = a * scale, b * scale, d * scale
    l_next = max(l, min(0.9999, (1.0 - abs(eps)) * scale))
    return (a, b, d), l_next


def exact_spectral_upper_bound_sq(G: np.ndarray, c: float) -> float:
    """
    Theorem 1: Zero-GEMM guaranteed upper bound on lambda_max(X^T X + c^2 I):
        lambda_max(G + c^2 I) <= min(||G||_F, ||G||_inf) + c^2
    since ||G||_F = sqrt(sum sigma_i^4) >= sigma_max^2 and ||G||_inf >= rho(G).
    """
    frob_bound = float(np.linalg.norm(G)) + c * c
    inf_bound = float(np.max(np.sum(np.abs(G), axis=1))) + c * c
    return max(min(frob_bound, inf_bound), 1e-16) * 1.001


def shifted_gram_ns(B: np.ndarray, c: float, steps: int = 4, mode: str = "fp64") -> np.ndarray:
    """
    Matrix-Free Shifted Gram-Space Newton-Schulz (SG-NS).
    Modes:
      - 'fp64':            full float64 reference
      - 'fp32':            full float32
      - 'pure_bf16':       naive 7-bit bfloat16 everywhere (fails when c/s < sqrt(eps_bf16))
      - 'mixed_bf16_fp32': Hopper/Blackwell hardware mode (bf16 rectangular entry/exit GEMMs
                           with fp32 accumulation in the tiny n x n Gram loop)
    """
    transposed = B.shape[0] < B.shape[1]
    X = B.T if transposed else B  # m x n with m >= n
    _, n = X.shape

    if mode == "mixed_bf16_fp32":
        X_b = to_bf16(X)
        G = (X_b.T @ X_b).astype(np.float32)
        s_sq = exact_spectral_upper_bound_sq(G, c)
        s = math.sqrt(s_sq)
        G_shift = G + np.float32(c * c) * np.eye(n, dtype=np.float32)
        E = (G_shift / np.float32(s_sq)).astype(np.float32)
        I_n = np.eye(n, dtype=np.float32)
        l_cur = min(c / s, 0.999)
        Z = None
        for k in range(steps):
            (a, b, d), l_next = optimal_quintic_step_coeffs(l_cur, final_step=(k == steps - 1))
            E2 = E @ E
            T = np.float32(a) * I_n + np.float32(b) * E + np.float32(d) * E2
            Z = T if Z is None else (Z @ T)
            if k < steps - 1:
                E = (T @ E) @ T
                l_cur = l_next
        out = (to_bf16(X / s) @ to_bf16(Z)).astype(np.float64)
        return out.T if transposed else out

    if mode == "pure_bf16":
        X_b = to_bf16(X)
        G = to_bf16(X_b.T @ X_b)
        s_sq = exact_spectral_upper_bound_sq(G, c)
        s = math.sqrt(s_sq)
        I_n = np.eye(n, dtype=np.float32)
        E = to_bf16((G + np.float32(c * c) * I_n) / np.float32(s_sq))
        l_cur = min(c / s, 0.999)
        Z = None
        for k in range(steps):
            (a, b, d), l_next = optimal_quintic_step_coeffs(l_cur, final_step=(k == steps - 1))
            E2 = to_bf16(E @ E)
            T = to_bf16(np.float32(a) * I_n + np.float32(b) * E + np.float32(d) * E2)
            Z = T if Z is None else to_bf16(Z @ T)
            if k < steps - 1:
                TE = to_bf16(T @ E)
                E = to_bf16(TE @ T)
                l_cur = l_next
        out = (to_bf16(X / s) @ Z).astype(np.float64)
        return out.T if transposed else out

    dtype = np.float32 if mode == "fp32" else np.float64
    X_d = np.asarray(X, dtype=dtype)
    G = X_d.T @ X_d
    s_sq = exact_spectral_upper_bound_sq(G, c)
    s = math.sqrt(s_sq)
    I_n = np.eye(n, dtype=dtype)
    E = (G + dtype(c * c) * I_n) / dtype(s_sq)
    l_cur = min(c / s, 0.999)
    Z = None
    for k in range(steps):
        (a, b, d), l_next = optimal_quintic_step_coeffs(l_cur, final_step=(k == steps - 1))
        E2 = E @ E
        T = dtype(a) * I_n + dtype(b) * E + dtype(d) * E2
        Z = T if Z is None else (Z @ T)
        if k < steps - 1:
            E = (T @ E) @ T
            l_cur = l_next
    out = ((X_d / dtype(s)) @ Z).astype(np.float64)
    return out.T if transposed else out


def theoretical_flop_counts(m: int, n: int, k_sgns: int = 4, k_rect: int = 5):
    """
    Exact multiply-add FLOP count (2*M*N*K per GEMM) for m >= n:
      - Standard Rectangular Muon NS(K_r): per step:
          A = X^T X (2 m n^2), A^2 (2 n^3), X @ P (2 m n^2)
          => K_r * (4 m n^2 + 2 n^3)
      - Shifted Gram NS(K_g):
          Entry G = X^T X (2 m n^2) + Exit (X/s) Z (2 m n^2)
          + Gram loop: E^2 (K_g), Z@T (K_g-1), T@E (K_g-1), TE@T (K_g-1) => (4 K_g - 3) * 2 n^3
          => 4 m n^2 + (8 K_g - 6) n^3
      - Note with symmetric-GEMM fusion (SYRK/SYMM), n^3 cost halves further!
    """
    flops_rect = k_rect * (4.0 * m * n * n + 2.0 * n * n * n)
    flops_sgns = 4.0 * m * n * n + (8.0 * k_sgns - 6.0) * (n ** 3)
    # With symmetric-aware kernels (SYRK/SYMM on Gram): ~0.5x on symmetric n x n ops
    flops_sgns_sym = 3.0 * m * n * n + (4.0 * k_sgns - 3.0) * (n ** 3)
    return {
        "aspect_ratio_m_over_n": m / n,
        "flops_rect_ns": flops_rect,
        "flops_sgns": flops_sgns,
        "flops_sgns_sym": flops_sgns_sym,
        "theoretical_speedup": flops_rect / flops_sgns,
        "theoretical_speedup_sym": flops_rect / flops_sgns_sym,
    }


def run_sgns_numerical_and_speed_audit():
    """Run full precision, hardware mixed-precision, and wall-clock speed audit."""
    rng = np.random.default_rng(7)
    m, n = 512, 128
    U, _ = np.linalg.qr(rng.normal(size=(m, n)))
    V, _ = np.linalg.qr(rng.normal(size=(n, n)))
    sv = np.geomspace(1.0, 1e-4, n)
    B = (U * sv[None, :]) @ V.T

    # Check Theorem 1 spectral bound
    G = B.T @ B
    bound_checks = {}
    for c_val in [0.10, 0.02, 0.003]:
        exact_lam_max = float(sv[0] ** 2 + c_val ** 2)
        ub = exact_spectral_upper_bound_sq(G, c_val)
        bound_checks[str(c_val)] = {
            "exact_lam_max": exact_lam_max,
            "upper_bound": ub,
            "tightness_ratio": ub / exact_lam_max,
        }

    accuracy = {}
    for c_label, c_val in [("c=0.10", 0.10), ("c=0.02", 0.02), ("c=0.003", 0.003)]:
        exact = exact_bi_map(B, c_val)
        en = float(np.linalg.norm(exact))
        row = {}
        for k in [2, 3, 4, 5]:
            e64 = float(np.linalg.norm(shifted_gram_ns(B, c_val, steps=k, mode="fp64") - exact) / en)
            emix = float(np.linalg.norm(shifted_gram_ns(B, c_val, steps=k, mode="mixed_bf16_fp32") - exact) / en)
            ebf = float(np.linalg.norm(shifted_gram_ns(B, c_val, steps=k, mode="pure_bf16") - exact) / en)
            row[f"K={k}"] = {
                "fp64_rel_err": e64,
                "mixed_bf16_fp32_rel_err": emix,
                "pure_bf16_rel_err": ebf,
            }
        accuracy[c_label] = row

    exact_polar = U @ V.T
    pn = float(np.linalg.norm(exact_polar))
    muon_ref = {
        "fp64_rel_err": float(np.linalg.norm(standard_rect_muon_ns(B, steps=5, bf16=False) - exact_polar) / pn),
        "bf16_rel_err": float(np.linalg.norm(standard_rect_muon_ns(B, steps=5, bf16=True) - exact_polar) / pn),
    }

    speed = {}
    for shape in [(512, 128), (1024, 256), (2048, 512)]:
        M = rng.normal(size=shape)
        reps = 10 if shape[0] <= 1024 else 4
        # Warmup
        _ = shifted_gram_ns(M, 0.05, steps=4)
        _ = standard_rect_muon_ns(M, steps=5)
        _ = exact_bi_map(M, 0.05)

        t0 = time.perf_counter()
        for _ in range(reps):
            _ = shifted_gram_ns(M, 0.05, steps=3)
        t_sg3 = (time.perf_counter() - t0) / reps * 1000.0

        t0 = time.perf_counter()
        for _ in range(reps):
            _ = shifted_gram_ns(M, 0.05, steps=4)
        t_sg4 = (time.perf_counter() - t0) / reps * 1000.0

        t0 = time.perf_counter()
        for _ in range(reps):
            _ = standard_rect_muon_ns(M, steps=5)
        t_rect5 = (time.perf_counter() - t0) / reps * 1000.0

        t0 = time.perf_counter()
        for _ in range(reps):
            _ = exact_bi_map(M, 0.05)
        t_svd = (time.perf_counter() - t0) / reps * 1000.0

        flops = theoretical_flop_counts(shape[0], shape[1], k_sgns=4, k_rect=5)
        speed[f"{shape[0]}x{shape[1]}"] = {
            "sgns3_ms": t_sg3,
            "sgns4_ms": t_sg4,
            "rect_muon5_ms": t_rect5,
            "svd_ms": t_svd,
            "speedup_sgns3_vs_rect5": t_rect5 / t_sg3,
            "speedup_sgns4_vs_rect5": t_rect5 / t_sg4,
            "speedup_sgns4_vs_svd": t_svd / t_sg4,
            "theoretical_flop_speedup": flops["theoretical_speedup"],
            "theoretical_flop_speedup_sym": flops["theoretical_speedup_sym"],
        }

    aspect_curve = [
        theoretical_flop_counts(int(round(r * 256)), 256, k_sgns=4, k_rect=5)
        for r in [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
    ]
    return {
        "theorem1_bound_checks": bound_checks,
        "accuracy_512x128_kappa1e4": accuracy,
        "muon_rect_ns5_ref": muon_ref,
        "wall_clock_speed_4to1": speed,
        "flop_ratio_vs_aspect": aspect_curve,
    }
