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

## Benchmark & Research Results Log

| Version | Params | Hardware | `FULL_248k` Val PPL (`T=256`) | Context Extrapolation (`T=256→2048` matched `last-64`) | Key Emergent Physics |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `VANTA v0.1` *(baseline)* | `40.65M` | RTX 5060 (`GPU 0`) | `195.63` (`50k`), `198.29` (`30.5k`) | *N/A (`pos_embed=256`)* | Note: `VANTA` logs evaluated `[0:656]` slice (`130.32`/`139.48`) |
| **`AEON v0.1`** | `40.71M` | RTX 5060 (`GPU 1`) | **`224.09`** (`best@43k`), `225.70` (`50k`) | **`204.18 → 203.92 → 203.92 → 204.85`** (`+0.33%` drift at `8×` len!) | Self-organized **`SO(2)` RevNet Ping-Pong (`θ ≈ ±π/2`)**, **`corr(k, entropy)=+0.158`**, `corr(k, ce)=+0.083` |
| **`AEON v0.2`** | `40.70M` | RTX 5060 (`GPU 1`) | *Training (`50k` live, `68.9 ms/step`)* | *Pending `50k` probe* | Fixes `v0.1` shallow readout softmax leak, `P_0=0` `L00..L02` shock, and switches to `1:1` (`6×` `W=256` KAM-RoPE + `6×` Delta) |

### Key `AEON v0.1` Post-Mortem & `v0.2` Design Rationale (`aeon_best_probe_matched.json`)
1. **Unbounded `8×` Context Extrapolation (`T = 256 → 2048`):** On `24` aligned target spans ending at identical `[end-64:end]` tokens, `AEON v0.1` held flat perplexity from `T=256` (`204.18`) through `T=512/1024` (`203.92`) out to **`T=2048` (`204.85`)** with zero NaN or variance explosion.
2. **Spontaneous `SO(2)` Symplectic Leapfrog Discovery:** Probing layerwise Participation Ratios revealed `PR(P_l) ≈ PR(C_{l+1})` to `3–4` significant digits across `L01–L09` (`L01 P=171.1 → L02 C=171.1`, `L04 P=354.8 → L05 C=354.8`), showing `SO(2)` learned a natural `±π/2` symplectic ping-pong delay line between Crystal and Plastic streams.
3. **Why `v0.2` (`40,699,980` params, `-21%` step latency to `68.9 ms/step`):**
   - `readout_weights` `[0.35, 0.45, 0.06, 0.07, 0.07]` inside `softmax` bypassed ~`50%` of final readout straight from shallow `[L03, L05, L07]` anchors + `C`; `v0.2` uses `[0.0, 1.8, -3.0, -3.0, -3.0]`.
   - `P_0 = 0` caused positive `L00–L02` Lyapunov expansion (`+0.54 / +0.45 / +1.10`); `v0.2` uses exact isometric `(C_0, P_0) = (E/√2, E/√2)` initialization.
   - `attn_every = 2, window_size = 256` pairs `6× KAM-RoPE` attention (`W=256 + sink`) `1:1` with `6× ReflexiveDeltaOp`.
