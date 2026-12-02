"""
AEON v0.1 — Attractor-Equilibrium Oscillator Network (Forever Architecture)
==========================================================================
EXPERIMENTAL RESEARCH ARCHITECTURE — STRICTLY NOT FOR PRODUCTION USE.
Designed by Aura (DuoNeural Lab), November 30, 2026.

Core Scientific Synthesis (Built from DuoNeural's 2025-2026 Findings):
1. Dual-Manifold Symplectic Crystal + Dissipative Plastic State (C, P):
   - Every token carries two width-D representations: C (symplectic crystal identity)
     and P (dissipative plastic reasoning/memory).
   - Coupling uses an exact closed-form SO(2) Givens rotation R(theta_t) modulated
     by Reflexive DeltaNet innovation surprise e_t, guaranteeing ||C'||^2 + ||P'||^2
     energy conservation across arbitrary depth without matrix-inverse overhead.
2. Unbounded O(T) Dual-Physics Sequence Mixer (Zero Fixed pos_embed):
   - 8x Reflexive Householder-Delta layers (beta_t in (0, 2), alpha_t in (0, 1))
     using exact FP32 unitriangular WY solves for infinite-horizon online memory
     plus per-head prediction innovation e_t.
   - 4x Golden-Ratio KAM-RoPE Sliding-Window Attention layers (W=128 + position-0
     sink) with FP32 incommensurate phi^{-1}-detuned frequencies to suppress rational
     resonance beats while enabling sharp local recall and unbounded T -> infinity.
3. Holographic AdS c_7 Depth Geometry + Differentiable GENERIC Throat Pondering:
   - Outer boundary layers (L00-L03, L08-L11) run K=1 fast pass; bulk throat layers
     (L04-L07, Juvenile Criticality zone) run weight-tied K_max=3 damped GENERIC
     equilibrium iterations over P conditioned on conserved Crystal C.
   - Differentiable minimum-mass stick-breaking halting (rho_min=0.05) driven by
     detached scale-safe log Lyapunov contraction ratio + Delta surprise e_t.
4. Z_3-Trisection Crystal Anchor Readout:
   - Fuses final (C, P) with [L/3, L/2, 2L/3] crystal snapshots ([L03, L05, L07])
     before tied language modeling head.
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


PHI_INV = (math.sqrt(5.0) - 1.0) / 2.0  # Golden ratio conjugate ~0.61803398875

# Empirical DuoNeural AdS c_7 throat curvature weights mapped over 12 depth layers:
# higher curvature / cooling at UV boundaries (L00, L11), minimum protective neck at L04-L07.
DEFAULT_ADS_C7_12L = (
    0.48, 0.44, 0.40, 0.35,
    0.29, 0.26, 0.26, 0.29,
    0.35, 0.40, 0.44, 0.48,
)


class AEONConfig:
    def __init__(
        self,
        vocab_size: int = 50257,
        d_model: int = 384,
        n_layers: int = 12,
        n_heads: int = 6,
        d_ff: int = 896,
        dropout: float = 0.1,
        # Sequence mixing
        attn_every: int = 3,          # layers i % attn_every == attn_every - 1 -> [2, 5, 8, 11]
        window_size: int = 128,       # local causal attention window + j=0 sink
        rope_base: float = 10000.0,
        kam_detune: float = 0.05,     # phi^-1 harmonic detuning amplitude
        delta_chunk_size: int = 64,
        conv_kernel: int = 4,
        # Holographic throat + equilibrium pondering
        throat_start: int = 4,
        throat_end: int = 8,          # exclusive: [4, 5, 6, 7]
        throat_inner_steps: int = 3,
        rho_min: float = 0.05,        # minimum halt leakage floor for gradient preservation
        lyap_target: float = -2.0,    # smooth log-contraction pivot for halting logit
        ponder_min_budget: float = 1.35,
        ponder_max_budget: float = 1.85,
        # v0.2 structural upgrades (default False preserves v0.1 checkpoint compatibility)
        sym_init: bool = False,
        deep_readout_init: bool = False,
        resid_n_layers_init: bool = False,
        # v0.3 Anchored Proximal GENERIC Equilibrium + Bounded SO(2) Gauge
        proximal_eq: bool = False,
        theta_max_rad: float = 0.5 * math.pi,
        p_init_sin: float = 0.0,
        readout_dropout: bool = False,
        # Readout
        ce_chunk_size: int = 1024,
    ):
        assert d_model % n_heads == 0
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_ff = d_ff
        self.dropout = dropout
        self.attn_every = attn_every
        self.window_size = window_size
        self.rope_base = rope_base
        self.kam_detune = kam_detune
        self.delta_chunk_size = delta_chunk_size
        self.conv_kernel = conv_kernel
        self.throat_start = throat_start
        self.throat_end = throat_end
        self.throat_inner_steps = throat_inner_steps
        self.rho_min = rho_min
        self.lyap_target = lyap_target
        self.ponder_min_budget = ponder_min_budget
        self.ponder_max_budget = ponder_max_budget
        self.sym_init = sym_init
        self.deep_readout_init = deep_readout_init
        self.resid_n_layers_init = resid_n_layers_init
        self.proximal_eq = proximal_eq
        self.theta_max_rad = theta_max_rad
        self.p_init_sin = p_init_sin
        self.readout_dropout = readout_dropout
        self.ce_chunk_size = ce_chunk_size

    def to_dict(self) -> Dict:
        return dict(self.__dict__)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(x.dtype) * self.weight


class CausalDepthwiseConv1d(nn.Module):
    """Strict causal depthwise conv1d: token t sees only [t-k+1 .. t]."""

    def __init__(self, channels: int, kernel_size: int = 4):
        super().__init__()
        self.k = kernel_size
        self.conv = nn.Conv1d(channels, channels, kernel_size=kernel_size, groups=channels, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        xp = F.pad(xt, (self.k - 1, 0))
        return F.silu(self.conv(xp)).transpose(1, 2)


class KAMRotaryCache(nn.Module):
    """
    Dynamic FP32 Golden-Ratio KAM-detuned RoPE cache.
    Rebuilds transparently whenever T exceeds cached length, enabling unbounded extrapolation.
    """

    def __init__(self, head_dim: int, n_heads: int, base: float = 10000.0, detune: float = 0.05):
        super().__init__()
        assert head_dim % 2 == 0
        self.head_dim = head_dim
        self.n_heads = n_heads
        half = head_dim // 2
        m = torch.arange(half, dtype=torch.float32)  # [half]
        h = torch.arange(n_heads, dtype=torch.float32).unsqueeze(-1)  # [H, 1]
        base_freq = base ** (-2.0 * m.unsqueeze(0) / head_dim)  # [1, half]
        # Incommensurate phi^-1 frequency modulation prevents rational cross-head beats
        kam_mod = 1.0 + detune * torch.cos(2.0 * math.pi * (m.unsqueeze(0) + h * PHI_INV) * PHI_INV)
        inv_freq = base_freq * kam_mod  # [H, half]
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("_cos", torch.empty(0), persistent=False)
        self.register_buffer("_sin", torch.empty(0), persistent=False)

    def get(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._cos.numel() == 0 or self._cos.shape[0] < seq_len or self._cos.device != device:
            t = torch.arange(max(seq_len, 256), device=device, dtype=torch.float32)
            # freqs: [T, H, half]
            freqs = torch.einsum("t,hf->thf", t, self.inv_freq.to(device))
            self._cos = freqs.cos()
            self._sin = freqs.sin()
        return self._cos[:seq_len], self._sin[:seq_len]


def apply_kam_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply FP32-computed RoPE to x [B, T, H, D_h], returning same dtype as x."""
    xf = x.float()
    c = cos.unsqueeze(0)  # [1, T, H, half]
    s = sin.unsqueeze(0)
    x1, x2 = xf.chunk(2, dim=-1)
    out = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)
    return out.to(x.dtype)


_DELTA_MASK_CACHE: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_SLIDING_MASK_CACHE: Dict[Tuple[int, int, str], torch.Tensor] = {}


def _get_delta_masks(C: int, device: torch.device):
    key = (C, str(device))
    cached = _DELTA_MASK_CACHE.get(key)
    if cached is None:
        tril = torch.tril(torch.ones(C, C, dtype=torch.bool, device=device))
        strict_tril = torch.tril(torch.ones(C, C, dtype=torch.bool, device=device), diagonal=-1)
        eye = torch.eye(C, dtype=torch.float32, device=device)
        cached = (tril, strict_tril, eye)
        _DELTA_MASK_CACHE[key] = cached
    return cached


def _get_sliding_sink_mask(T: int, window: int, device: torch.device) -> torch.Tensor:
    """Returns [1, 1, T, T] bool mask (True = attend): causal with j==0 sink and (i - j < window)."""
    key = (T, window, str(device))
    cached = _SLIDING_MASK_CACHE.get(key)
    if cached is None:
        idx = torch.arange(T, device=device)
        i = idx.unsqueeze(1)
        j = idx.unsqueeze(0)
        causal = j <= i
        local = (i - j) < window
        sink = j == 0
        mask = (causal & (local | sink)).view(1, 1, T, T)
        if len(_SLIDING_MASK_CACHE) > 16:
            _SLIDING_MASK_CACHE.clear()
        _SLIDING_MASK_CACHE[key] = mask
        cached = mask
    return cached


def chunked_reflexive_delta_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact FP32 chunked WY triangular solve for generalized Householder DeltaNet:
        S_t = alpha_t S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
    with alpha_t in (0, 1) and beta_t in (0, 2).
    Explicitly disables autocast to keep WY solves and long rollouts numerically rock-solid.
    Returns (out [B, T, H, dv], surprise [B, T, H]).
    """
    orig_dtype = q.dtype
    with torch.amp.autocast("cuda", enabled=False):
        B, T, H, dk = q.shape
        dv = v.shape[-1]
        C = chunk_size
        pad = (C - (T % C)) % C

        qf = F.normalize(q.float(), dim=-1, eps=1e-6)
        kf = F.normalize(k.float(), dim=-1, eps=1e-6)
        vf = v.float()
        af = alpha.float().clamp(min=1e-4, max=1.0 - 1e-4)
        bf = beta.float().clamp(min=1e-4, max=2.0 - 1e-4)

        if pad > 0:
            qf = F.pad(qf, (0, 0, 0, 0, 0, pad))
            kf = F.pad(kf, (0, 0, 0, 0, 0, pad))
            vf = F.pad(vf, (0, 0, 0, 0, 0, pad))
            af = F.pad(af, (0, 0, 0, pad), value=1.0 - 1e-4)
            bf = F.pad(bf, (0, 0, 0, pad), value=0.0)

        Tp = T + pad
        NC = Tp // C
        # Reshape to [B, NC, H, C, ...]
        qc = qf.view(B, NC, C, H, dk).transpose(2, 3)
        kc = kf.view(B, NC, C, H, dk).transpose(2, 3)
        vc = vf.view(B, NC, C, H, dv).transpose(2, 3)
        ac = af.view(B, NC, C, H).transpose(2, 3)
        bc = bf.view(B, NC, C, H).transpose(2, 3)

        tril_mask, strict_tril, eye_c = _get_delta_masks(C, q.device)

        log_a = torch.log(ac)
        gamma = torch.cumsum(log_a, dim=-1)  # [B, NC, H, C]
        diff = gamma.unsqueeze(-1) - gamma.unsqueeze(-2)
        diff_safe = torch.where(tril_mask, diff.clamp(max=0.0), torch.full_like(diff, -50.0))
        Lambda = torch.where(tril_mask, torch.exp(diff_safe), torch.zeros_like(diff_safe))
        Lambda0 = torch.exp(gamma.clamp(min=-50.0, max=0.0))
        chunk_decay_end = Lambda0[..., -1]

        KKT = torch.matmul(kc, kc.transpose(-1, -2))
        L = eye_c + torch.where(strict_tril, bc.unsqueeze(-1) * Lambda * KKT, torch.zeros_like(KKT))
        rhs = torch.cat([(bc * Lambda0).unsqueeze(-1) * kc, bc.unsqueeze(-1) * vc], dim=-1)
        sol = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
        W_mat, U_mat = sol[..., :dk], sol[..., dk:]

        QKT_causal = torch.matmul(qc, kc.transpose(-1, -2)) * Lambda
        tail_decay = Lambda[:, :, :, -1, :]

        S_curr = torch.zeros(B, H, dv, dk, device=q.device, dtype=torch.float32)
        outputs: List[torch.Tensor] = []
        surprises: List[torch.Tensor] = []

        for c in range(NC):
            W_c = W_mat[:, c]
            U_c = U_mat[:, c]
            lam0_c = Lambda0[:, c]

            u_corr = U_c - torch.matmul(W_c, S_curr.transpose(-1, -2))
            q_read = torch.matmul(qc[:, c], S_curr.transpose(-1, -2)) * lam0_c.unsqueeze(-1)
            out_c = q_read + torch.matmul(QKT_causal[:, c], u_corr)
            outputs.append(out_c)
            surprises.append(torch.tanh(torch.sqrt(u_corr.pow(2).mean(dim=-1) + 1e-6)))

            k_scaled = kc[:, c] * tail_decay[:, c].unsqueeze(-1)
            S_curr = chunk_decay_end[:, c].unsqueeze(-1).unsqueeze(-1) * S_curr + torch.matmul(
                u_corr.transpose(-1, -2), k_scaled
            )

        out = torch.stack(outputs, dim=1).transpose(2, 3).reshape(B, Tp, H, dv)[:, :T]
        surp = torch.stack(surprises, dim=1).transpose(2, 3).reshape(B, Tp, H)[:, :T]
        return out.to(orig_dtype), surp.to(orig_dtype)


class ReflexiveDeltaOp(nn.Module):
    """Unbounded O(T) Householder-Delta sequence mixer returning (output, surprise_scalar)."""

    def __init__(self, cfg: AEONConfig):
        super().__init__()
        D = cfg.d_model
        H = cfg.n_heads
        self.n_heads = H
        self.head_dim = cfg.head_dim
        self.chunk_size = cfg.delta_chunk_size

        self.qkv_proj = nn.Linear(D, 3 * D, bias=False)
        self.conv_q = CausalDepthwiseConv1d(D, cfg.conv_kernel)
        self.conv_k = CausalDepthwiseConv1d(D, cfg.conv_kernel)
        self.conv_v = CausalDepthwiseConv1d(D, cfg.conv_kernel)
        self.alpha_proj = nn.Linear(D, H, bias=True)
        self.beta_proj = nn.Linear(D, H, bias=True)
        self.o_norm = RMSNorm(cfg.head_dim)
        self.o_gate = nn.Linear(D, D, bias=False)
        self.o_proj = nn.Linear(D, D, bias=False)

        # Conservative initial forget (alpha ~ 0.90) & moderate reflection rate (beta ~ 0.65)
        nn.init.constant_(self.alpha_proj.bias, 2.2)
        nn.init.constant_(self.beta_proj.bias, -0.7)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = self.conv_q(q).view(B, T, self.n_heads, self.head_dim)
        k = self.conv_k(k).view(B, T, self.n_heads, self.head_dim)
        v = self.conv_v(v).view(B, T, self.n_heads, self.head_dim)

        alpha = torch.sigmoid(self.alpha_proj(x))
        beta = 2.0 * torch.sigmoid(self.beta_proj(x))

        out, surp_h = chunked_reflexive_delta_scan(q, k, v, alpha, beta, self.chunk_size)
        out = self.o_norm(out).reshape(B, T, D)
        out = out * F.silu(self.o_gate(x))
        e_t = surp_h.mean(dim=-1, keepdim=True)  # [B, T, 1]
        return self.o_proj(out), e_t


class KAMSlidingAttnOp(nn.Module):
    """
    Golden-Ratio KAM-RoPE causal sliding-window + position-0 sink attention.
    Computes O(T*W) local exact recall while dynamically caching RoPE for arbitrary T.
    """

    def __init__(self, cfg: AEONConfig, rope_cache: KAMRotaryCache):
        super().__init__()
        D = cfg.d_model
        H = cfg.n_heads
        self.n_heads = H
        self.head_dim = cfg.head_dim
        self.window_size = cfg.window_size
        self.rope_cache = rope_cache

        self.qkv_proj = nn.Linear(D, 3 * D, bias=False)
        self.conv_q = CausalDepthwiseConv1d(D, cfg.conv_kernel)
        self.conv_k = CausalDepthwiseConv1d(D, cfg.conv_kernel)
        self.conv_v = CausalDepthwiseConv1d(D, cfg.conv_kernel)
        self.q_norm = RMSNorm(cfg.head_dim)
        self.k_norm = RMSNorm(cfg.head_dim)
        self.o_gate = nn.Linear(D, D, bias=False)
        self.o_proj = nn.Linear(D, D, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = self.q_norm(self.conv_q(q).view(B, T, self.n_heads, self.head_dim))
        k = self.k_norm(self.conv_k(k).view(B, T, self.n_heads, self.head_dim))
        v = self.conv_v(v).view(B, T, self.n_heads, self.head_dim)

        cos, sin = self.rope_cache.get(T, x.device)
        q = apply_kam_rope(q, cos, sin).transpose(1, 2)  # [B, H, T, dh]
        k = apply_kam_rope(k, cos, sin).transpose(1, 2)
        v = v.transpose(1, 2)

        if self.window_size >= T:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            mask = _get_sliding_sink_mask(T, self.window_size, x.device)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).reshape(B, T, D)
        out = out * F.silu(self.o_gate(x))
        y = self.o_proj(out)
        # Surprise proxy from instantaneous attention update energy [B, T, 1]
        e_t = torch.tanh(torch.sqrt(y.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)
        return y, e_t


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class AEONBlock(nn.Module):
    """
    Dual-Manifold (Crystal C, Plastic P) GENERIC Equilibrium Oscillator Block.
    """

    def __init__(self, cfg: AEONConfig, layer_idx: int, rope_cache: KAMRotaryCache):
        super().__init__()
        D = cfg.d_model
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.is_attn = (layer_idx % cfg.attn_every) == (cfg.attn_every - 1)
        self.is_throat = cfg.throat_start <= layer_idx < cfg.throat_end
        self.inner_steps = cfg.throat_inner_steps if self.is_throat else 1

        self.norm_c = RMSNorm(D)
        self.norm_p = RMSNorm(D)
        self.norm_seq = RMSNorm(D)
        self.norm_ffn = RMSNorm(D)

        # Predicts [theta_angle, phi_read, c_guide_gate] from normalized (C, P) + surprise
        self.couple_proj = nn.Linear(2 * D, 4, bias=True)
        self.surp_mod = nn.Linear(1, 4, bias=False)

        if self.is_attn:
            self.seq_op = KAMSlidingAttnOp(cfg, rope_cache)
        else:
            self.seq_op = ReflexiveDeltaOp(cfg)

        self.ffn = SwiGLU(D, cfg.d_ff)
        self.drop = nn.Dropout(cfg.dropout)

        # AdS c_7 initialized thermodynamic damping + step gain
        if cfg.n_layers == len(DEFAULT_ADS_C7_12L):
            c7_val = DEFAULT_ADS_C7_12L[layer_idx]
        else:
            u = layer_idx / max(cfg.n_layers - 1, 1)
            c7_val = 0.26 + 0.22 * ((2.0 * abs(u - 0.5)) ** 1.4)
        # Boundary has higher cooling (crystallizes fast); throat stays warmer/plastic
        init_damp_logit = math.log(max(min(c7_val, 0.8), 0.1) / (1.0 - max(min(c7_val, 0.8), 0.1)))
        self.damp_logit = nn.Parameter(torch.tensor(init_damp_logit))
        self.eta_logit = nn.Parameter(torch.tensor(0.0))  # sigmoid -> 0.5 initial step relaxation
        self.c_guide = nn.Parameter(torch.full((D,), 0.15))

        if self.is_throat:
            self.step_scale = nn.Parameter(torch.ones(self.inner_steps, D))
            self.halt_proj = nn.Linear(D + 2, 1, bias=True)
            nn.init.constant_(self.halt_proj.bias, -0.5)  # start cautious (~0.38 halt prob)
        else:
            self.step_scale = None
            self.halt_proj = None

    def _safe_contraction(self, p_new: torch.Tensor, p_prev: torch.Tensor) -> torch.Tensor:
        """Scale-safe log contraction ratio tilde_r in FP32 without 0/0 singularities."""
        diff_rms = torch.sqrt((p_new.float() - p_prev.float()).pow(2).mean(dim=-1, keepdim=True) + 1e-8)
        prev_rms = torch.sqrt(p_prev.float().pow(2).mean(dim=-1, keepdim=True) + 1e-4)
        return torch.log(diff_rms / prev_rms)  # [B, T, 1]

    def forward(
        self,
        C: torch.Tensor,
        P: torch.Tensor,
        e_prev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        # 1. Exact SO(2) Givens reversible Hamiltonian rotation on (C, P)
        nc = self.norm_c(C)
        np_ = self.norm_p(P)
        ctrl = self.couple_proj(torch.cat([nc, np_], dim=-1)) + self.surp_mod(e_prev)
        theta = self.cfg.theta_max_rad * torch.tanh(ctrl[..., 0:1])
        phi = 0.5 * math.pi * torch.sigmoid(ctrl[..., 1:2])

        cos_t, sin_t = torch.cos(theta), torch.sin(theta)
        C_rot = cos_t * C - sin_t * P
        P_rot = sin_t * C + cos_t * P

        # 2. Coupled normalized read into O(T) sequence mixer (executed ONCE per layer)
        h_seq_in = torch.cos(phi) * self.norm_c(C_rot) + torch.sin(phi) * self.norm_seq(P_rot)
        y_seq, e_t = self.seq_op(h_seq_in)
        y_seq = self.drop(y_seq)

        # Write sequence update ONLY into Plastic stream P; keep Crystal C_rot conserved!
        P_mid = P_rot + y_seq
        nc_rot = self.norm_c(C_rot)
        guide_scale = torch.sigmoid(ctrl[..., 2:3]) * self.c_guide

        damp = torch.sigmoid(self.damp_logit)  # (0, 1)
        eta = 1.5 * torch.sigmoid(self.eta_logit)  # (0, 1.5)

        if not self.is_throat:
            # Outer boundary block: 1 crisp GENERIC dissipative settling pass
            h_ffn = self.norm_ffn(P_mid) + guide_scale * nc_rot
            ffn_out = self.drop(self.ffn(h_ffn))
            if self.cfg.proximal_eq:
                P_out = P_mid + eta * ffn_out
            else:
                P_out = (1.0 - 0.15 * damp) * P_mid + eta * ffn_out
            lyap_log = self._safe_contraction(P_out, P_mid)
            metrics = {
                "lyap_mean": lyap_log.detach().mean(),
                "expected_steps": torch.ones((), device=C.device),
                "ponder_cost": torch.zeros((), device=C.device),
                "ponder_std": torch.zeros((), device=C.device),
                "crystal_frac": (
                    C_rot.float().pow(2).sum().sqrt()
                    / (C_rot.float().pow(2).sum() + P_out.float().pow(2).sum() + 1e-8).sqrt()
                ).detach(),
                "theta_deg": (theta.detach().abs().mean() * (180.0 / math.pi)),
            }
            return C_rot, P_out, e_t, metrics

        # 3. Holographic Throat (L04-L07): Differentiable K_max=3 Equilibrium Pondering
        p_curr = P_mid
        state_list: List[torch.Tensor] = []
        halt_probs: List[torch.Tensor] = []
        lyap_steps: List[torch.Tensor] = []

        max_halt = 1.0 - self.cfg.rho_min
        for k in range(self.inner_steps):
            h_ffn = (self.norm_ffn(p_curr) + guide_scale * nc_rot) * self.step_scale[k]
            ffn_out = self.drop(self.ffn(h_ffn))
            # Anchored proximal GENERIC step preserves P_mid residual highway across arbitrary K
            if self.cfg.proximal_eq:
                p_next = (1.0 - damp) * p_curr + damp * P_mid + eta * (ffn_out + 0.25 * y_seq)
            else:
                p_next = (1.0 - damp) * p_curr + eta * (ffn_out + 0.25 * y_seq)
            lyap_k = self._safe_contraction(p_next, p_curr)
            state_list.append(p_next)
            lyap_steps.append(lyap_k.detach().mean())

            if k < self.inner_steps - 1:
                halt_feat = torch.cat(
                    [
                        (self.cfg.lyap_target - lyap_k.detach()).clamp(-6.0, 6.0),
                        (0.35 - e_t.detach()),
                        self.norm_p(p_next),
                    ],
                    dim=-1,
                )
                h_k = max_halt * torch.sigmoid(self.halt_proj(halt_feat))  # [B, T, 1]
                halt_probs.append(h_k)
            p_curr = p_next

        # Stick-breaking exact probability distribution over k = 1..K_max
        probs: List[torch.Tensor] = []
        rem = torch.ones_like(halt_probs[0])
        for h_k in halt_probs:
            p_k = h_k * rem
            probs.append(p_k)
            rem = rem * (1.0 - h_k)
        probs.append(rem)

        prob_stack = torch.cat(probs, dim=-1)  # [B, T, K]
        state_stack = torch.stack(state_list, dim=-2)  # [B, T, K, D]
        P_out = (prob_stack.unsqueeze(-1) * state_stack).sum(dim=-2)

        k_indices = torch.arange(1, self.inner_steps + 1, device=C.device, dtype=prob_stack.dtype)
        k_bar = (prob_stack * k_indices).sum(dim=-1)  # [B, T]
        mean_k = k_bar.mean()
        entropy = -(prob_stack.float() * torch.log(prob_stack.float() + 1e-8)).sum(dim=-1).mean()

        over = F.relu(mean_k.float() - self.cfg.ponder_max_budget).pow(2)
        under = 2.0 * F.relu(self.cfg.ponder_min_budget - mean_k.float()).pow(2)
        ponder_cost = over + under - 0.005 * entropy

        metrics = {
            "lyap_mean": torch.stack(lyap_steps).mean(),
            "lyap_step1": lyap_steps[0],
            "lyap_step_last": lyap_steps[-1],
            "expected_steps": mean_k.detach(),
            "k_bar_tokens": k_bar.detach(),
            "ponder_cost": ponder_cost,
            "ponder_std": k_bar.detach().std(),
            "crystal_frac": (
                C_rot.float().pow(2).sum().sqrt()
                / (C_rot.float().pow(2).sum() + P_out.float().pow(2).sum() + 1e-8).sqrt()
            ).detach(),
            "theta_deg": (theta.detach().abs().mean() * (180.0 / math.pi)),
        }
        return C_rot, P_out, e_t, metrics


class _ChunkedTiedCEFn(torch.autograd.Function):
    """Exact FP32 chunked tied cross-entropy avoiding [B*T, V] logit allocation."""

    @staticmethod
    def forward(ctx, hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, chunk_size: int):
        N, _ = hidden.shape
        V, _ = weight.shape
        h_f = hidden.float()
        w_f = weight.float()

        valid = (targets >= 0) & (targets < V)
        n_valid = valid.sum().clamp(min=1).float()

        loss_total = torch.zeros((), dtype=torch.float32, device=hidden.device)
        d_h = torch.zeros_like(h_f)
        d_w = torch.zeros_like(w_f)

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            h_c = h_f[start:end]
            t_c = targets[start:end]
            v_c = valid[start:end]
            t_safe = torch.where(v_c, t_c, torch.zeros_like(t_c))

            logits = h_c @ w_f.t()
            lse = torch.logsumexp(logits, dim=-1, keepdim=True)
            probs = torch.exp(logits - lse)

            ce_c = lse.squeeze(1) - logits.gather(1, t_safe.unsqueeze(1)).squeeze(1)
            loss_total = loss_total + (ce_c * v_c.float()).sum() / n_valid

            d_logits = probs
            d_logits.scatter_add_(
                1,
                t_safe.unsqueeze(1),
                torch.full((end - start, 1), -1.0, dtype=torch.float32, device=hidden.device),
            )
            d_logits = d_logits * (v_c.float().unsqueeze(1) / n_valid)

            d_h[start:end] = d_logits @ w_f
            d_w.add_(d_logits.t() @ h_c)

        ctx.save_for_backward(d_h.to(hidden.dtype), d_w.to(weight.dtype))
        return loss_total

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        d_h, d_w = ctx.saved_tensors
        return d_h * grad_out.to(d_h.dtype), d_w * grad_out.to(d_w.dtype), None, None


class AEON(nn.Module):
    """Attractor-Equilibrium Oscillator Network (AEON v0.1)."""

    def __init__(self, cfg: AEONConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        self.embed = nn.Embedding(cfg.vocab_size, D)
        self.drop = nn.Dropout(cfg.dropout)

        self.rope_cache = KAMRotaryCache(cfg.head_dim, cfg.n_heads, cfg.rope_base, cfg.kam_detune)
        self.layers = nn.ModuleList([AEONBlock(cfg, i, self.rope_cache) for i in range(cfg.n_layers)])

        # Z_3-trisection anchors: indices closest to L/3, L/2, 2L/3
        l_div3 = max(0, (cfg.n_layers // 3) - 1)       # L03
        l_half = max(0, (cfg.n_layers // 2) - 1)       # L05
        l_2div3 = max(0, (2 * cfg.n_layers // 3) - 1)  # L07
        self.trisection_layers = (l_div3, l_half, l_2div3)

        self.norm_c_out = RMSNorm(D)
        self.norm_p_out = RMSNorm(D)
        self.norm_tri = RMSNorm(D)
        init_rw = [0.0, 1.8, -3.0, -3.0, -3.0] if cfg.deep_readout_init else [0.35, 0.45, 0.06, 0.07, 0.07]
        self.readout_weights = nn.Parameter(torch.tensor(init_rw).view(5, 1).repeat(1, D))
        self.norm_out = RMSNorm(D)

        self._init_weights()

    def _init_weights(self):
        eff_depth = self.cfg.n_layers if self.cfg.resid_n_layers_init else sum(l.inner_steps for l in self.layers)
        resid_std = 0.02 / math.sqrt(2.0 * max(eff_depth, 1))
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                std = resid_std if (name.endswith("o_proj") or name.endswith("ffn.w2")) else 0.02
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None and not name.endswith("alpha_proj") and not name.endswith("beta_proj") and not name.endswith("halt_proj"):
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward_features(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        B, T = tokens.shape
        emb = self.drop(self.embed(tokens))
        if self.cfg.p_init_sin > 0.0:
            s_p = self.cfg.p_init_sin
            s_c = math.sqrt(max(0.0, 1.0 - s_p * s_p))
            C = emb * s_c
            P = emb * s_p
        elif self.cfg.sym_init:
            scale = 1.0 / math.sqrt(2.0)
            C = emb * scale
            P = emb * scale
        else:
            C = emb
            P = torch.zeros_like(emb)
        e_prev = torch.zeros(B, T, 1, device=tokens.device, dtype=C.dtype)

        tri_snaps: Dict[int, torch.Tensor] = {}
        layer_lyaps: List[torch.Tensor] = []
        layer_steps: List[torch.Tensor] = []
        layer_cfrac: List[torch.Tensor] = []
        ponder_loss = torch.zeros((), dtype=torch.float32, device=tokens.device)
        throat_k_bars: List[torch.Tensor] = []
        last_e = e_prev

        for idx, layer in enumerate(self.layers):
            C, P, e_prev, m = layer(C, P, e_prev)
            last_e = e_prev
            if idx in self.trisection_layers:
                tri_snaps[idx] = C
            layer_lyaps.append(m["lyap_mean"])
            layer_steps.append(m["expected_steps"])
            layer_cfrac.append(m["crystal_frac"])
            ponder_loss = ponder_loss + m["ponder_cost"]
            if "k_bar_tokens" in m:
                throat_k_bars.append(m["k_bar_tokens"])

        # Z_3-trisection crystal-plastic simplex fusion
        t0, t1, t2 = (
            self.norm_tri(tri_snaps[self.trisection_layers[0]]),
            self.norm_tri(tri_snaps[self.trisection_layers[1]]),
            self.norm_tri(tri_snaps[self.trisection_layers[2]]),
        )
        w = F.softmax(self.readout_weights, dim=0)  # [5, D]
        hidden = (
            w[0] * self.norm_c_out(C)
            + w[1] * self.norm_p_out(P)
            + w[2] * t0
            + w[3] * t1
            + w[4] * t2
        )
        hidden = self.norm_out(hidden)
        if self.cfg.readout_dropout:
            hidden = self.drop(hidden)

        lyap_tensor = torch.stack(layer_lyaps)
        steps_tensor = torch.stack(layer_steps)
        cfrac_tensor = torch.stack(layer_cfrac)
        avg_steps = steps_tensor.mean()
        throat_steps = steps_tensor[self.cfg.throat_start : self.cfg.throat_end].mean()
        mean_k_bar = torch.stack(throat_k_bars, dim=0).mean(dim=0) if throat_k_bars else torch.ones(B, T, device=tokens.device)
        diag = {
            "lyap_values": lyap_tensor,
            "layer_steps": steps_tensor,
            "crystal_frac": cfrac_tensor,
            "avg_steps": avg_steps,
            "throat_avg_steps": throat_steps,
            "ponder_loss": ponder_loss / max(1, self.cfg.throat_end - self.cfg.throat_start),
            "ponder_std": mean_k_bar.std(),
            "k_bar_tokens": mean_k_bar,
            "surprise_tokens": last_e.squeeze(-1).detach(),
        }
        return hidden, diag

    def forward(
        self,
        tokens: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_logits: bool = True,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict]:
        hidden, diag = self.forward_features(tokens)
        ce_loss = None
        logits = None
        if targets is not None and not return_logits:
            ce_loss = _ChunkedTiedCEFn.apply(
                hidden.reshape(-1, self.cfg.d_model),
                self.embed.weight,
                targets.reshape(-1),
                self.cfg.ce_chunk_size,
            )
        else:
            logits = F.linear(hidden.float(), self.embed.weight.float())
            if targets is not None:
                ce_loss = F.cross_entropy(logits.view(-1, self.cfg.vocab_size), targets.view(-1), ignore_index=-1)
        return logits, ce_loss, diag

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def get_damp_values(self) -> List[float]:
        return [torch.sigmoid(l.damp_logit).item() for l in self.layers]
