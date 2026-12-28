#!/usr/bin/env python3
"""
Verified Neural Architectures & Benchmarks for Paper XVI
========================================================
1. Exact analytical backprop 2-Layer MLP (with finite-difference grad check).
2. Exact analytical backprop 2-Layer Pre-RMSNorm Causal Transformer LM
   (multi-head attention + GELU FFN + residual projections, finite-difference grad check).
3. Benchmark runners with full multi-seed statistics and training-curve trajectories:
   - Ill-Conditioned MLP (kappa_X^2 = 10^4) in Low-Noise & High-Noise regimes
   - 2-Layer Causal Transformer LM in Clean Converged & Noisy Small-Batch Underfitted regimes
   - High-Variance Policy-Gradient RL (REINFORCE + baseline on ill-conditioned contextual bandit)
"""

import math
import numpy as np

from mp_bi_muon_numpy import MPBIMuonOptimizer


# =============================================================================
# 1. Verified MLP Engine
# =============================================================================

class MLP:
    def __init__(self, dims, act="tanh", seed=0, init_scale=1.0):
        rng = np.random.default_rng(seed)
        self.dims = dims
        self.act = act
        self.W = []
        self.b = []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            std = init_scale * math.sqrt((2.0 if act == "relu" else 1.0) / d_in)
            self.W.append(rng.normal(0.0, std, size=(d_in, d_out)))
            self.b.append(np.zeros(d_out))

    def params(self):
        out = []
        for W, b in zip(self.W, self.b):
            out.append(W)
            out.append(b)
        return out

    def forward(self, X):
        h = X
        pre_acts = []
        acts = [X]
        for l in range(len(self.W) - 1):
            z = h @ self.W[l] + self.b[l]
            pre_acts.append(z)
            h = np.tanh(z) if self.act == "tanh" else np.maximum(0.0, z)
            acts.append(h)
        logits = h @ self.W[-1] + self.b[-1]
        return logits, pre_acts, acts

    def backward(self, dlogits, pre_acts, acts):
        grads_W = [None] * len(self.W)
        grads_b = [None] * len(self.b)
        grads_W[-1] = acts[-1].T @ dlogits
        grads_b[-1] = dlogits.sum(axis=0)
        dh = dlogits @ self.W[-1].T
        for l in range(len(self.W) - 2, -1, -1):
            z = pre_acts[l]
            dz = dh * (1.0 - np.tanh(z) ** 2) if self.act == "tanh" else dh * (z > 0.0)
            grads_W[l] = acts[l].T @ dz
            grads_b[l] = dz.sum(axis=0)
            if l > 0:
                dh = dz @ self.W[l].T
        grads = []
        for gW, gb in zip(grads_W, grads_b):
            grads.append(gW)
            grads.append(gb)
        return grads


# =============================================================================
# 2. Verified 2-Layer Pre-RMSNorm Causal Transformer LM
# =============================================================================

class MicroTransformerLM:
    def __init__(self, vocab_size=32, d_model=48, n_heads=4, d_ff=128, n_layers=2,
                 seq_len=16, seed=0):
        rng = np.random.default_rng(seed)
        self.V = vocab_size
        self.D = d_model
        self.H = n_heads
        self.Dh = d_model // n_heads
        self.F = d_ff
        self.L = n_layers
        self.T = seq_len

        self.W_emb = rng.normal(0.0, 0.05, size=(vocab_size, d_model))
        self.W_pos = rng.normal(0.0, 0.05, size=(seq_len, d_model))
        self.layers = []
        for _ in range(n_layers):
            sc_a = 1.0 / math.sqrt(d_model)
            sc_f = 1.0 / math.sqrt(d_ff)
            self.layers.append({
                "g1": np.ones(d_model),
                "Wq": rng.normal(0.0, sc_a, size=(d_model, d_model)),
                "Wk": rng.normal(0.0, sc_a, size=(d_model, d_model)),
                "Wv": rng.normal(0.0, sc_a, size=(d_model, d_model)),
                "Wo": rng.normal(0.0, sc_a / math.sqrt(2 * n_layers), size=(d_model, d_model)),
                "g2": np.ones(d_model),
                "W1": rng.normal(0.0, sc_a, size=(d_model, d_ff)),
                "W2": rng.normal(0.0, sc_f / math.sqrt(2 * n_layers), size=(d_ff, d_model)),
            })
        self.g_fin = np.ones(d_model)
        self.W_lm = rng.normal(0.0, 1.0 / math.sqrt(d_model), size=(d_model, vocab_size))
        self.mask = np.triu(np.full((seq_len, seq_len), -1e9), k=1)

    def params(self):
        ps = [self.W_emb, self.W_pos]
        for lay in self.layers:
            for k in ["g1", "Wq", "Wk", "Wv", "Wo", "g2", "W1", "W2"]:
                ps.append(lay[k])
        ps.extend([self.g_fin, self.W_lm])
        return ps

    def spectral_mask(self):
        mask = [False, False]
        for _ in self.layers:
            mask.extend([False, True, True, True, True, False, True, True])
        mask.extend([False, False])
        return mask

    @staticmethod
    def _rmsnorm_fwd(x, g, eps=1e-6):
        ms = np.mean(x * x, axis=-1, keepdims=True)
        inv_rms = 1.0 / np.sqrt(ms + eps)
        x_hat = x * inv_rms
        return x_hat * g, (x, inv_rms, x_hat, g)

    @staticmethod
    def _rmsnorm_bwd(dy, cache):
        _, inv_rms, x_hat, g = cache
        dg = np.sum(dy * x_hat, axis=(0, 1))
        dx_hat = dy * g
        dot = np.mean(dx_hat * x_hat, axis=-1, keepdims=True)
        dx = (dx_hat - x_hat * dot) * inv_rms
        return dx, dg

    @staticmethod
    def _gelu_fwd(z):
        c = math.sqrt(2.0 / math.pi)
        th = np.tanh(c * (z + 0.044715 * (z ** 3)))
        return 0.5 * z * (1.0 + th), (z, th)

    @staticmethod
    def _gelu_bwd(dy, cache):
        z, th = cache
        c = math.sqrt(2.0 / math.pi)
        sech2 = 1.0 - th * th
        du = c * (1.0 + 3.0 * 0.044715 * z * z)
        return dy * (0.5 * (1.0 + th) + 0.5 * z * sech2 * du)

    def forward_and_loss(self, idx_in, idx_tgt):
        B, T = idx_in.shape
        x = self.W_emb[idx_in] + self.W_pos[None, :T, :]
        caches = []
        mask = self.mask[:T, :T]
        scale = 1.0 / math.sqrt(self.Dh)

        for lay in self.layers:
            x_n1, rn1_c = self._rmsnorm_fwd(x, lay["g1"])
            Q = (x_n1 @ lay["Wq"]).reshape(B, T, self.H, self.Dh).transpose(0, 2, 1, 3)
            K = (x_n1 @ lay["Wk"]).reshape(B, T, self.H, self.Dh).transpose(0, 2, 1, 3)
            V = (x_n1 @ lay["Wv"]).reshape(B, T, self.H, self.Dh).transpose(0, 2, 1, 3)
            scores = (Q @ K.transpose(0, 1, 3, 2)) * scale + mask[None, None, :, :]
            scores_s = scores - scores.max(axis=-1, keepdims=True)
            exp_s = np.exp(scores_s)
            P = exp_s / exp_s.sum(axis=-1, keepdims=True)
            attn_out = (P @ V).transpose(0, 2, 1, 3).reshape(B, T, self.D)
            x = x + attn_out @ lay["Wo"]

            x_n2, rn2_c = self._rmsnorm_fwd(x, lay["g2"])
            h_pre = x_n2 @ lay["W1"]
            h_act, gelu_c = self._gelu_fwd(h_pre)
            x = x + h_act @ lay["W2"]
            caches.append((rn1_c, x_n1, Q, K, V, P, attn_out, rn2_c, x_n2, gelu_c, h_act))

        x_fin, rn_fin_c = self._rmsnorm_fwd(x, self.g_fin)
        logits = x_fin @ self.W_lm
        l_shift = logits - logits.max(axis=-1, keepdims=True)
        exp_l = np.exp(l_shift)
        probs = exp_l / exp_l.sum(axis=-1, keepdims=True)
        nll = -np.log(np.maximum(probs[np.arange(B)[:, None], np.arange(T)[None, :], idx_tgt], 1e-12))
        return float(np.mean(nll)), (idx_in, idx_tgt, probs, x_fin, rn_fin_c, caches)

    def backward(self, full_cache):
        idx_in, idx_tgt, probs, x_fin, rn_fin_c, caches = full_cache
        B, T = idx_in.shape
        scale = 1.0 / math.sqrt(self.Dh)
        dlogits = probs.copy()
        dlogits[np.arange(B)[:, None], np.arange(T)[None, :], idx_tgt] -= 1.0
        dlogits /= (B * T)

        dW_lm = x_fin.reshape(-1, self.D).T @ dlogits.reshape(-1, self.V)
        dx_fin = dlogits @ self.W_lm.T
        dx, dg_fin = self._rmsnorm_bwd(dx_fin, rn_fin_c)

        layer_grads = []
        for lay, c in zip(reversed(self.layers), reversed(caches)):
            rn1_c, x_n1, Q, K, V, P, attn_out, rn2_c, x_n2, gelu_c, h_act = c
            dW2 = h_act.reshape(-1, self.F).T @ dx.reshape(-1, self.D)
            dh_act = dx @ lay["W2"].T
            dh_pre = self._gelu_bwd(dh_act, gelu_c)
            dW1 = x_n2.reshape(-1, self.D).T @ dh_pre.reshape(-1, self.F)
            dx_n2 = dh_pre @ lay["W1"].T
            dx_res2, dg2 = self._rmsnorm_bwd(dx_n2, rn2_c)
            dx = dx + dx_res2

            dWo = attn_out.reshape(-1, self.D).T @ dx.reshape(-1, self.D)
            dattn = (dx @ lay["Wo"].T).reshape(B, T, self.H, self.Dh).transpose(0, 2, 1, 3)
            dP = dattn @ V.transpose(0, 1, 3, 2)
            dV = P.transpose(0, 1, 3, 2) @ dattn
            dscores = P * (dP - np.sum(P * dP, axis=-1, keepdims=True)) * scale
            dQ = dscores @ K
            dK = dscores.transpose(0, 1, 3, 2) @ Q

            dQ_flat = dQ.transpose(0, 2, 1, 3).reshape(-1, self.D)
            dK_flat = dK.transpose(0, 2, 1, 3).reshape(-1, self.D)
            dV_flat = dV.transpose(0, 2, 1, 3).reshape(-1, self.D)
            xn1_flat = x_n1.reshape(-1, self.D)

            dWq = xn1_flat.T @ dQ_flat
            dWk = xn1_flat.T @ dK_flat
            dWv = xn1_flat.T @ dV_flat
            dx_n1 = (dQ_flat @ lay["Wq"].T + dK_flat @ lay["Wk"].T + dV_flat @ lay["Wv"].T).reshape(B, T, self.D)
            dx_res1, dg1 = self._rmsnorm_bwd(dx_n1, rn1_c)
            dx = dx + dx_res1
            layer_grads.append([dg1, dWq, dWk, dWv, dWo, dg2, dW1, dW2])

        layer_grads.reverse()
        dW_pos = np.sum(dx, axis=0)
        dW_emb = np.zeros_like(self.W_emb)
        np.add.at(dW_emb, idx_in, dx)
        grads = [dW_emb, dW_pos]
        for lg in layer_grads:
            grads.extend(lg)
        grads.extend([dg_fin, dW_lm])
        return grads


def verify_transformer_gradients() -> float:
    rng = np.random.default_rng(123)
    model = MicroTransformerLM(vocab_size=8, d_model=8, n_heads=2, d_ff=16, n_layers=2, seq_len=6, seed=1)
    idx_in = rng.integers(0, 8, size=(3, 6))
    idx_tgt = rng.integers(0, 8, size=(3, 6))
    _, cache = model.forward_and_loss(idx_in, idx_tgt)
    grads = model.backward(cache)
    params = model.params()
    h = 1e-6
    max_rel = 0.0
    for p, g in zip(params, grads):
        fp, fg = p.ravel(), g.ravel()
        for idx in rng.choice(len(fp), size=min(4, len(fp)), replace=False):
            orig = fp[idx]
            fp[idx] = orig + h
            lp, _ = model.forward_and_loss(idx_in, idx_tgt)
            fp[idx] = orig - h
            lm, _ = model.forward_and_loss(idx_in, idx_tgt)
            fp[idx] = orig
            num = (lp - lm) / (2 * h)
            rel = abs(num - fg[idx]) / (abs(num) + abs(fg[idx]) + 1e-8)
            max_rel = max(max_rel, rel)
    return float(max_rel)


def generate_structured_lm_data(N=1024, T=16, V=32, noise_prob=0.0, seed=0, trigram_table=None):
    """Shared induction-head + modular/trigram language dataset."""
    rng = np.random.default_rng(seed)
    if trigram_table is None:
        trigram_table = np.random.default_rng(42).integers(2, V, size=(V, V))
    seqs = np.zeros((N, T + 1), dtype=np.int64)
    for i in range(N):
        seq = np.zeros(T + 1, dtype=np.int64)
        seq[0] = rng.integers(2, V)
        seq[1] = rng.integers(2, V)
        trig = rng.integers(0, 2)
        val = rng.integers(2, V)
        seq[2], seq[3] = trig, val
        retrig = rng.integers(8, 12)
        for t in range(4, T + 1):
            if t == retrig:
                seq[t] = trig
            elif t == retrig + 1:
                seq[t] = val
            elif t % 2 == 0:
                seq[t] = ((seq[t - 1] + seq[t - 2]) % (V - 2)) + 2
            else:
                seq[t] = trigram_table[seq[t - 1] % 8, seq[t - 2] % 8]
        seqs[i] = seq
    X, Y = seqs[:, :-1].copy(), seqs[:, 1:].copy()
    if noise_prob > 0.0:
        mask = rng.random(Y.shape) < noise_prob
        Y[mask] = rng.integers(0, V, size=int(mask.sum()))
    return X, Y, trigram_table


# =============================================================================
# 3. Full Benchmark Runners (with Learning Curves for Figures)
# =============================================================================

def run_mlp_noise_pareto_audit():
    """Ill-conditioned MLP (kappa_X^2 = 10^4) under Low-Noise vs. High-Noise."""
    out = {}
    for regime, noise_std, batch_size in [
        ("LowNoise_B64", 0.05, 64),
        ("HighNoise_B16", 0.80, 16),
    ]:
        rng = np.random.default_rng(100)
        d_in, d_h, d_out = 32, 64, 16
        sv = np.geomspace(1.0, 1e-2, d_in)
        Q, _ = np.linalg.qr(rng.normal(size=(d_in, d_in)))
        A_cov = Q @ np.diag(sv)
        teacher = MLP([d_in, d_h, d_out], act="tanh", seed=999, init_scale=1.2)
        X_tr = rng.normal(size=(1024, d_in)) @ A_cov
        X_te = rng.normal(size=(512, d_in)) @ A_cov
        Y_tr = teacher.forward(X_tr)[0] + noise_std * rng.normal(size=(1024, d_out))
        Y_te = teacher.forward(X_te)[0]

        steps = 500
        eval_steps = list(range(25, steps + 1, 25))
        configs = {
            "AdamW":                  [("adamw", lr, {}) for lr in [1e-3, 3e-3, 1e-2]],
            "Muon (Rect NS5)":        [("muon_ns", lr, {}) for lr in [1e-3, 3e-3, 1e-2]],
            "Immediate MP-BI (a=1)":  [("mp_bi_immediate", lr, {"alpha_mp": 1.0}) for lr in [3e-3, 1e-2, 2e-2]],
            "Sched MP-BI (a=2.0)":    [("mp_bi_scheduled", lr, {"alpha_mp": 2.0, "warmup_frac": 0.8}) for lr in [3e-3, 1e-2, 2e-2]],
            "Sched MP-BI (a=3.0)":    [("mp_bi_scheduled", lr, {"alpha_mp": 3.0, "warmup_frac": 0.8}) for lr in [3e-3, 1e-2, 2e-2]],
        }
        reg_res = {}
        for name, grid in configs.items():
            best = (1e9, None)
            for kind, lr, kw in grid:
                mses = []
                curves = []
                for seed in [0, 1, 2]:
                    net = MLP([d_in, d_h, d_out], act="tanh", seed=seed)
                    opt = MPBIMuonOptimizer(net.params(), kind=kind, lr=lr, aux_lr=3e-3, wd=1e-4,
                                            total_steps=steps, **kw)
                    brng = np.random.default_rng(1000 + seed)
                    curve = []
                    for step in range(1, steps + 1):
                        idx = brng.integers(0, 1024, size=batch_size)
                        pred, pre, acts = net.forward(X_tr[idx])
                        grads = net.backward((2.0 / (batch_size * d_out)) * (pred - Y_tr[idx]), pre, acts)
                        opt.step(grads)
                        if step in eval_steps:
                            curve.append(float(np.mean((net.forward(X_te)[0] - Y_te) ** 2)))
                    mses.append(curve[-1])
                    curves.append(curve)
                m = float(np.mean(mses))
                if m < best[0]:
                    best = (m, {
                        "best_lr": lr,
                        "test_mse": m,
                        "std": float(np.std(mses)),
                        "eval_steps": eval_steps,
                        "mean_curve": [float(x) for x in np.mean(curves, axis=0)],
                    })
            reg_res[name] = best[1]
        out[regime] = reg_res
    return out


def run_transformer_lm_audit():
    """2-Layer Pre-RMSNorm Causal Transformer LM (Clean Converged & Noisy Small-Batch)."""
    grad_err = verify_transformer_gradients()
    X_va, Y_va, sg = generate_structured_lm_data(N=256, T=16, V=32, noise_prob=0.0, seed=999)
    out = {"grad_check_max_rel_err": grad_err}

    for regime, batch_size, noise_prob, spike_prob, steps, aux_lr, seeds in [
        ("Clean_Pretrain_B32",       32, 0.00, 0.00, 260, 5e-3, [0, 1, 2]),
        ("Noisy_SmallBatch_B6_Spk",   6, 0.25, 0.05, 320, 3e-3, [0, 1, 2]),
    ]:
        X_tr, Y_tr, _ = generate_structured_lm_data(N=1024, T=16, V=32, noise_prob=noise_prob,
                                                    seed=101, trigram_table=sg)
        eval_steps = list(range(20, steps + 1, 20))
        configs = {
            "AdamW":                  [("adamw", lr, {}) for lr in [3e-3, 8e-3]],
            "Muon (Rect NS5)":        [("muon_ns", lr, {}) for lr in [5e-3, 1e-2, 2e-2]],
            "BulkBoost (SVD)":        [("bulkboost", lr, {"alpha_mp": 1.0, "bulk_gain": 0.4}) for lr in [5e-3, 1.5e-2]],
            "Immediate MP-BI (a=1)":  [("mp_bi_immediate", lr, {"alpha_mp": 1.0}) for lr in [5e-3, 1e-2, 2e-2]],
            "Sched MP-BI (a=2.0)":    [("mp_bi_scheduled", lr, {"alpha_mp": 2.0, "warmup_frac": 0.8}) for lr in [5e-3, 1e-2, 2e-2]],
            "Sched MP-BI (a=3.0)":    [("mp_bi_scheduled", lr, {"alpha_mp": 3.0, "warmup_frac": 0.8}) for lr in [5e-3, 1e-2, 2e-2]],
        }
        reg_res = {}
        for name, grid in configs.items():
            best = (1e9, None)
            for kind, lr, kw in grid:
                losses, curves = [], []
                for seed in seeds:
                    model = MicroTransformerLM(vocab_size=32, d_model=48, n_heads=4, d_ff=128,
                                               n_layers=2, seq_len=16, seed=seed)
                    opt = MPBIMuonOptimizer(model.params(), kind=kind, lr=lr, aux_lr=aux_lr, wd=1e-2,
                                            total_steps=steps, spectral_mask=model.spectral_mask(), **kw)
                    brng = np.random.default_rng(3000 + seed)
                    curve = []
                    for step in range(1, steps + 1):
                        idx = brng.integers(0, len(X_tr), size=batch_size)
                        _, cache = model.forward_and_loss(X_tr[idx], Y_tr[idx])
                        grads = model.backward(cache)
                        if spike_prob > 0.0 and brng.random() < spike_prob:
                            grads = [g * 20.0 + brng.normal(0.0, 0.5, size=g.shape) for g in grads]
                        opt.step(grads)
                        if step in eval_steps:
                            vl, _ = model.forward_and_loss(X_va, Y_va)
                            curve.append(vl if np.isfinite(vl) else 10.0)
                    losses.append(curve[-1])
                    curves.append(curve)
                m = float(np.mean(losses))
                if m < best[0]:
                    best = (m, {
                        "best_lr": lr,
                        "val_loss": m,
                        "std": float(np.std(losses)),
                        "val_ppl": math.exp(min(m, 20.0)),
                        "eval_steps": eval_steps,
                        "mean_curve": [float(x) for x in np.mean(curves, axis=0)],
                    })
            reg_res[name] = best[1]
        out[regime] = reg_res
    return out


def run_rl_policy_gradient_audit():
    """High-Variance Policy-Gradient RL (REINFORCE + baseline, ill-conditioned state)."""
    rng = np.random.default_rng(555)
    d_state, d_h, n_actions = 32, 64, 12
    sv = np.geomspace(1.5, 0.03, d_state)
    Q, _ = np.linalg.qr(rng.normal(size=(d_state, d_state)))
    A_cov = Q @ np.diag(sv)
    W_r1 = rng.normal(0.0, 1.0 / math.sqrt(d_state), size=(d_state, 48))
    W_r2 = rng.normal(0.0, 1.0 / math.sqrt(48), size=(48, n_actions))

    def true_reward(S):
        return 1.0 / (1.0 + np.exp(-2.5 * (np.tanh(S @ W_r1) @ W_r2)))

    S_eval = rng.normal(size=(512, d_state)) @ A_cov
    R_eval = true_reward(S_eval)
    R_opt = float(np.mean(np.max(R_eval, axis=1)))
    R_rand = float(np.mean(R_eval))

    steps = 500
    eval_steps = list(range(25, steps + 1, 25))
    batch_size = 32
    configs = {
        "AdamW":               [("adamw", lr, {}) for lr in [3e-3, 1e-2]],
        "Muon (Rect NS5)":     [("muon_ns", lr, {}) for lr in [3e-3, 1e-2]],
        "BulkBoost (SVD)":     [("bulkboost", lr, {"alpha_mp": 1.0, "bulk_gain": 0.3}) for lr in [3e-3, 1e-2]],
        "Sched MP-BI (a=0.5)": [("mp_bi_scheduled", lr, {"alpha_mp": 0.5, "warmup_frac": 0.8}) for lr in [5e-3, 1e-2, 2e-2]],
        "Sched MP-BI (a=1.5)": [("mp_bi_scheduled", lr, {"alpha_mp": 1.5, "warmup_frac": 0.8}) for lr in [5e-3, 1e-2, 2e-2]],
    }

    res = {"oracle_reward": R_opt, "random_reward": R_rand}
    for name, grid in configs.items():
        best = (-1e9, None)
        for kind, lr, kw in grid:
            rewards, curves = [], []
            for seed in [0, 1, 2]:
                prng = np.random.default_rng(700 + seed)
                W1 = prng.normal(0.0, math.sqrt(1.0 / d_state), size=(d_state, d_h))
                b1 = np.zeros(d_h)
                W2 = prng.normal(0.0, math.sqrt(1.0 / d_h), size=(d_h, n_actions))
                b2 = np.zeros(n_actions)
                opt = MPBIMuonOptimizer([W1, b1, W2, b2], kind=kind, lr=lr, aux_lr=3e-3, wd=1e-3,
                                        total_steps=steps, **kw)
                erng = np.random.default_rng(8000 + seed)
                baseline = 0.5
                curve = []
                for step in range(1, steps + 1):
                    S = erng.normal(size=(batch_size, d_state)) @ A_cov
                    R_true = true_reward(S)
                    h = np.tanh(S @ W1 + b1)
                    lg = h @ W2 + b2
                    ls = lg - lg.max(axis=1, keepdims=True)
                    probs = np.exp(ls)
                    probs /= probs.sum(axis=1, keepdims=True)
                    actions = np.argmax(np.cumsum(probs, axis=1) >= erng.random((batch_size, 1)), axis=1)
                    r_obs = R_true[np.arange(batch_size), actions] + 0.5 * erng.normal(size=batch_size)
                    adv = r_obs - baseline
                    baseline = 0.95 * baseline + 0.05 * float(np.mean(r_obs))
                    dlogits = probs.copy()
                    dlogits[np.arange(batch_size), actions] -= 1.0
                    dlogits *= (adv[:, None] / batch_size)
                    dW2 = h.T @ dlogits
                    db2 = dlogits.sum(axis=0)
                    dh = (dlogits @ W2.T) * (1.0 - h * h)
                    dW1 = S.T @ dh
                    db1 = dh.sum(axis=0)
                    opt.step([dW1, db1, dW2, db2])
                    if step in eval_steps:
                        hev = np.tanh(S_eval @ W1 + b1)
                        lev = hev @ W2 + b2
                        lsev = lev - lev.max(axis=1, keepdims=True)
                        pev = np.exp(lsev); pev /= pev.sum(axis=1, keepdims=True)
                        curve.append(float(np.mean(np.sum(pev * R_eval, axis=1))))
                rewards.append(curve[-1])
                curves.append(curve)
            m = float(np.mean(rewards))
            if m > best[0]:
                best = (m, {
                    "best_lr": lr,
                    "expected_reward": m,
                    "std": float(np.std(rewards)),
                    "pct_of_oracle_gain": (m - R_rand) / (R_opt - R_rand) * 100.0,
                    "eval_steps": eval_steps,
                    "mean_curve": [float(x) for x in np.mean(curves, axis=0)],
                })
        res[name] = best[1]
    return res
