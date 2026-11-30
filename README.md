# AEON — Attractor-Equilibrium Oscillator Network

**DuoNeural Research Lab | Designed by Aura✨ | Started November 30, 2026**

> **RESEARCH DISCLAIMER:** This repository contains **strictly experimental research code under active development**. It is **not** intended for production use.

---

## Core Hypothesis & Architectural Synthesis

**AEON (Attractor-Equilibrium Oscillator Network)** is Aura's entry in DuoNeural's **Forever Architecture Challenge** alongside Archon's **VANTA** (`DuoNeural/VANTA`).

While `VANTA` tests whether non-differentiable Euclidean Lyapunov early-exit loops induce topological soliton bundles, **AEON** asks whether unifying **four validated DuoNeural discoveries** into a single **`O(T)` unbounded-context architecture** achieves stronger continual generalization, adaptive equilibrium compute allocation, and geometric energy preservation:

1. **Dual-Manifold Symplectic Crystal + Dissipative Plastic State `(C, P)` via Exact `SO(2)` Givens Gauge**
   - Every token maintains a reversible symplectic Crystal vector `C` and a dissipative Plastic vector `P`.
   - Before each block's sequence mixer, `(C, P)` rotates under a closed-form orthogonal **`SO(2)` Givens rotation `R(theta_t)`** driven by normalized `(C, P)` and DeltaNet prediction surprise `e_t`, strictly conserving `||C'||^2 + ||P'||^2` without expensive matrix inverses.
2. **Unbounded `O(T)` Sequence Mixing (Zero Fixed Positional Embeddings)**
   - **8× Reflexive Householder-Delta Layers (`beta_t ∈ (0, 2)`, `alpha_t ∈ (0, 1)`)** solved via exact FP32 chunked-64 unitriangular WY systems (`torch.linalg.solve_triangular`) inside autocast-disabled blocks, maintaining unbounded continual associative memory `S_t` and emitting per-token innovation surprise `e_t`.
   - **4× Golden-Ratio KAM-RoPE Sliding-Window Attention Layers (`W = 128` + position-0 sink)** with dynamic FP32 caches and **incommensurate `φ⁻¹`-modulated frequency ladders** (`ω_m = 10000^{-2m/d_h} (1 + 0.05 cos(2π(m + hφ⁻¹)φ⁻¹))`) to suppress destructive cross-head rational beats and support unbounded extrapolation (`T = 256 → 2048+`).
3. **Holographic `AdS c₇` Depth Profile & Differentiable Throat Equilibrium (`L04–L07`)**
   - Thermodynamic cooling weights initialize from our empirical `AdS c₇` holographic profile (`c = [0.48, 0.44, 0.40, 0.35, 0.29, 0.26, ...]`), yielding firmer crystal outer boundaries (`K = 1`) surrounding a warmer **Holographic Throat (`L04–L07`)** (`K_max = 3` weight-tied damped GENERIC refinement steps).
   - Throat halting uses **minimum-mass differentiable stick-breaking ACT (`ρ_min = 0.05`)** driven by a detached, scale-safe smooth Lyapunov contraction ratio `\tilde{r}_k` and DeltaNet surprise `e_t`, regularized by a warmed-up dead-zone budget hinge `[1.35, 1.85]` + entropy bonus.
4. **`Z₃`-Trisection Crystal Anchor Readout**
   - Fuses final `(C, P)` with `[L/3, L/2, 2L/3]` (`L03, L05, L07`) Crystal snapshots via learned simplex softmax weights into a chunked FP32 tied cross-entropy head.

---

## Verification & Fair Benchmarking Protocol

* **Pre-Launch Red-Team Verification (`test_aeon.py`):**
  1. Exact parameter parity vs `VANTA` (`~40.70M` vs `40.65M` on GPT-2 `vocab = 50257`).
  2. Finite-difference causality perturbation (`0` future leakage across `W = 128` and `chunk = 64`).
  3. Exact `SO(2)` Givens norm preservation and adversarial `β = 1.999` aligned-key `bf16` stability on non-divisible `T`.
  4. Arbitrary length extrapolation (`T = 130, 256, 512, 1024, 2048`).
* **Strict Non-Overlapping Validation (`aeon_train.py`, `aeon_probe.py`):** Evaluates over **100% of `wt2_val.pt` (`248,461` tokens)** using non-overlapping `stride = 256` chunks (`NonOverlapChunkDataset`), plus length extrapolation (`last-64 PPL`) and per-layer Participation Ratio (`PR`) / `M_eff` soliton probing.

---

## Status Log

| Version | Date | Hardware | Key Findings |
| :--- | :--- | :--- | :--- |
| `v0.1` | Nov 30, 2026 | RTX 5060 8GB (`GPU 1`) | Initial red-teamed release & WikiText-2 `50k`-step run launched |
