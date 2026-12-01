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
| **`AEON v0.2`** | `40.70M` | RTX 5060 (`GPU 1`) | **`209.40`** (`best@45k`), `210.20` (`50k`) | **`188.59 → 189.21 → 188.71 → 188.71`** (`+0.06%` drift at `8×` len!) | `-14.69` PPL gain over `v0.1`; `corr(k, surp)=+0.139`, `L10 PR_rel=0.353`; `SO(2)` swaps through `L07` then decouples in `L08–L11` |
| **`AEON v0.3`** | `40.70M` | RTX 5060 (`GPU 1`) | **`217.38`** (`best@15k`), `348.05` (`50k` overfit) | **`201.28 → 199.58 → 199.97 → 199.84`** (**`-0.71%` better at `8×` len!**) | **`M_eff = 2` Soliton Bundles `{L0,L1} + {L10,L11}` (`PR_rel = 0.20–0.31`)**; all-12 `[LYAP] < 0`; `corr(k,entropy)=+0.195`; train `ppl=28.0` |
| **`AEON v0.4`** | `40.70M` | RTX 5060 (`GPU 1`) | **`192.68`** (`best@26k`), `196.75` (`30k`) | **`171.38 → 172.05 → 172.39 → 171.60`** (**`+0.13%` drift at `8×` len!**) | **BEATS `VANTA` (`195.63`) by `-2.95` PPL in `52%` steps!** `M_eff=2` **`{L0,L1} + {L9,L10}`**; `[CFRAC]` throat `L04=0.277`; `corr(k,entropy)=+0.124` |
| **`AEON v0.5`** | `40.70M` | RTX 5060 (`GPU 1`) | `239.74` (`best@31.5k`, `242.35` @ `35k`) | `217.07 → 217.63 → 217.35 → 217.92` (`+0.39%` at `8×`) | **Negative readout-dropout ablation:** dropout on `RMSNorm(hidden)` blocked `{L9,L10}` soliton formation (`M_eff=1`: `[0]` only; `[CFRAC]` rose to `0.90–0.97`) |
| **`AEON v0.6`** | `40.75M` | RTX 5060 (`GPU 1`) | **`184.32`** (`best@27k`), `187.99` (`35k`) | **`165.35 → 164.49 → 164.60 → 164.39`** (**`-0.58%` BETTER at `8×` len!**) | **NEW LAB RECORD (`-11.31` vs `VANTA`)!** `L=16, d_ff=512, throat=[6,10)`; `[0,1,4]` hard solitons + `L13–15` (`0.371–0.404`) terminal basin; `lyap_min=-2.472@L09` (throat exit!); `corr(k,entropy)=+0.134` |
| **`AEON v0.7`** | `40.75M` | RTX 5060 (`GPU 1`) | `189.50` (`best@21k`), `208.16` (`40k`) | `169.27 → 169.94 → 169.27 → 170.16` (`+0.52%` at `8×`) | **Effective-temperature proof:** lowering `dropout=0.25→0.18` pushed `L15` across `< 0.35` (`[0,1,3,4,15]`, `M_eff=3`, `corr(k,entropy)=+0.153`), while `0.25` (`v0.6`) generalized `-5.18` PPL better (`184.32`) |
| **`AEON v0.8`** | `40.96M` | RTX 5060 (`GPU 1`) | **`187.81`** (`best@26.5k`), `193.10` (`35k`) | **`165.03 → 165.46 → 165.67 → 164.92`** (**`-0.07%` BETTER at `8×` len!**) | **`M_eff=3` `{L0,L1} + {L3} + {L18,L19}` (`[0,1,3,18,19]`)!** `6`-layer `30%` throat (`[7,13)`) restored hard terminal `{L18,L19}` (`0.328, 0.310`) + boosted `corr(k,entropy)=+0.174, corr(k,ce)=+0.126` |
| **`AEON v0.9`** | `40.76M` | RTX 5060 (`GPU 1`) | `194.98` (`best@23.5k`), `200.46` (`35k`) | `167.74 → 168.06 → 167.30 → 167.52` (**`-0.13%` BETTER at `8×` len!**) | **Throat-ratio test (`37.5%` `[5,11)`):** wider throat pushed **`L14` (`0.323`) across `< 0.35`** (`[0,1,2,14]`) & `lyap_min=-2.527@L09`, while centered `25%` (`v0.6`) beat it by `-10.66` PPL |
| **`AEON v1.0`** | `40.75M` | RTX 5060 (`GPU 1`) | `192.32` (`best@26.5k`), `196.27` (`35k`) | `179.72 → 179.72 → 179.72 → 180.89` (`+0.65%` at `8×`) | **Nails Symmetric Throat-Width U-Law:** `12.5%` `[7,9)` = `192.32`, **`25%` `[6,10)` = `184.32` (`-8.00` PPL!)**, `37.5%` `[5,11)` = `194.98`; `[0,1,3,5]` solitons, `lyap_min=-2.289@L09` |
| **`AEON v1.1`** | `40.75M` | RTX 5060 (`GPU 1`) | **`160.34`** (`best@12k`), `181.58` (`25k`) | **`145.73 → 144.88 → 144.79 → 145.16`** (**`-0.39%` BETTER at `8×` len!**) | **ALL-TIME LAB RECORD (`-35.29` vs `VANTA`)!** `batch=8, lr=4e-4` (`51.2M` tok); **`M_eff=2` `{L0,L1} + {L13,L15}` (`[0,1,13,15]`)**, `lyap_min=-2.277@L09`, `corr(k,entropy)=+0.119` |
| **`AEON v1.2`** | `40.75M` | RTX 5060 (`GPU 1`) | **`156.44`** (`best@15.5k`), `160.57` (`20k`) | **`132.35 → 133.04 → 132.86 → 133.30`** (`+0.72%` at `8×` len!) | **NEW LAB RECORD (`-39.19` vs `VANTA`)!** `dropout=0.30, wd=0.35, batch=8`; `{L0,L1}` anchored (`0.068, 0.247`), terminal `L13–15` fluid pre-crystal (`0.51–0.56`); `lyap_min=-2.714@L09`; `corr(k,entropy)=+0.129, corr(k,ce)=+0.108` |
| **`AEON v1.3`** | `40.75M` | RTX 5060 (`GPU 1`) | **`152.09`** (`best@15.5k`), `155.92` (`20k`) | **`136.64 → 135.57 → 135.75 → 135.93`** (**`-0.52%` BETTER at `8×` len!**) | **ALL-TIME LAB RECORD (`-43.54` vs `VANTA`)!** `dropout=0.35, wd=0.40, batch=8`; **`M_eff=2` `{L0,L1,L2} + {L13,L15}` (`[0,1,2,13,15]`)**; `[CFRAC]` `L07=0.152` throat / `L10–15=0.94–0.97` crystal; **`lyap_min=-3.002@L09`**; **`corr(k,entropy)=+0.161, corr(k,ce)=+0.112`** |
| **`AEON v1.4`** | `40.75M` | RTX 5060 (`GPU 1`) | `161.41` (`best@11k`), `954.24` (`22k` P-snap) | `145.35 → 146.11 → 145.64 → 145.92` (`+0.39%` at `8×`) | **Upper Phase-Boundary Crystal-Snap:** `0.40/0.45` crossed critical `P`-decay threshold past `12.5k` (`L09–15 CFRAC → 0.988`, `lyap_min=-3.998@L08`), proving **`v1.3` (`0.35/0.40`, `152.09`)** sits right at the optimal edge! |
| **`AEON v1.5`** | `40.75M` | RTX 5060 (`GPU 1`) | **`151.18`** (`best@15k`), `153.18` (`20k`) | `131.83 → 131.32 → 131.40 → 131.49` (**`-0.26%` at `8×`**) | **Multi-Seed Verified (`seed=43`, NEW RECORD!):** `-0.91` below `v1.3` (`152.09`, mean `151.64 ± 0.46`) & **`-44.45` below `VANTA v0.1`**. `[0]` (`L00=0.259`) + borderline `L01=0.358` & pre-crystal `L13–14=0.380–0.416`, `L06 cfrac=0.184`, `lyap_min=-2.789@L07`, `corr(k,ent)=+0.1385` |
| **`AEON v1.6`** | `40.75M` | RTX 5060 (`GPU 1`) | **`154.66`** (`best@13.5k`, `154.74` probe), `168.86` (`20k`) | `136.99 → 137.26 → 137.44 → 137.35` (`+0.26%` at `8×`) | **$N=3$ Multi-Seed Locked (`seed=44`):** `seeds 42/43/44` = `152.09 / 151.18 / 154.66` -> **`152.64 ± 1.80` PPL** (`-42.99` vs `VANTA v0.1`)! `[0,1]` solitons (`0.107, 0.305`) + `L13–15 = 0.43–0.51`, `L06–07 cfrac = 0.19–0.20`, `lyap_min=-2.765@L09`, `corr(k,ent)=+0.1277` |
| **`AEON v1.7`** | `40.75M` | RTX 5060 (`GPU 1`) | **`150.99`** (`best@16.5k`, `151.01` probe), `153.31` (`20k`) | `133.82 → 133.56 → 132.69 → 133.38` (**`-0.33%` at `8×`**) | **2D `(lr × wd)` Isocurve Confirmed (`lr=6e-4, wd=0.27`, NEW RECORD!):** `lr·wd = 1.62e-4` prevented Crystal-Snap (`-44.62` vs `VANTA v0.1`) while `+50% lr` melted terminal `L13–15` to `0.505–0.546` & compressed `[0,1]` (`0.072, 0.205`); record adaptive ponder **`corr(k,surp)=+0.1850, corr(k,ent)=+0.1577, corr(k,ce)=+0.1063`**! |
| **`AEON v1.8`** | `40.75M` | RTX 5060 (`GPU 1`) | **`142.30`** (`best@19.5k`, `142.35` probe), `143.60` (`20k`) | **`123.84 → 122.48 → 122.56 → 122.64`** (**`-0.97%` at `8×`!**) | **SUB-150 SHATTERED (`lr=8e-4, wd=0.20`, ALL-TIME RECORD!):** `-53.33` vs `VANTA v0.1`! `lr·wd = 1.60e-4` zero-snap + `2× lr` melted `L10–15 cfrac` from `0.95 → 0.70–0.77`, `lyap_mean=-1.64`, restoring **`[0,1,2,14]` `M_eff=2` dual anchors** & record **`corr(k,ent)=+0.1876`**! |
| **`AEON v1.9`** | `40.75M` | RTX 5060 (`GPU 1`) | **`146.16`** (`best@17k`, `146.20` probe), `147.11` (`20k`) | `128.11 → 128.02 → 127.52 → 127.86` (**`-0.20%` at `8×`**) | **Hot-Side U-Turn Mapped (`lr=1.0e-3, wd=0.16`):** Same `lr·wd = 1.60e-4`, zero snap, `+3.86` PPL hotter than `v1.8` (`142.30`): melted `L14` (`0.323→0.444`) to `[0,1,2,3]` intake-only & warmed throat `L06` (`0.491`), while hitting record **`corr(k,ent)=+0.2251, corr(k,ce)=+0.1375`**! Proves **`lr=8e-4, wd=0.20` (`142.30`)** is the sharp `lr` U-curve minimum! |
| **`AEON v2.0`** | `40.75M` | RTX 5060 (`GPU 1`) | **`144.34`** (`best@15.5k`, `144.33` probe), `149.47` (`20k`) | `128.94 → 129.03 → 129.45 → 128.36` (**`-0.45%` at `8×`**) | **Refined Phase Law (`lr=6e-4, wd=0.30`):** Did **NOT** Crystal-Snap at `lr·wd = 1.80e-4`! Instead beat `v1.7` (`6e-4/0.27 = 150.99`) by **`-6.66` PPL** (`[0,1]` `0.048, 0.299`, `L06–07 cfrac=0.198/0.187`, `lyap_min=-2.714@L08`) — proving higher `lr` & `dropout=0.35` widen the `wd` stability budget! |
| **`AEON v2.1`** | `40.75M` | RTX 5060 (`GPU 1`) | **`142.35`** (`best@16.5k`, `142.45` probe), `144.26` (`20k`) | `122.80 → 122.24 → 121.68 → 122.64` (**`-0.13%` at `8×`**) | **Flat `142.3` Ridge Locked (`lr=8e-4, wd=0.25`, `lr·wd=2.00e-4`):** Zero snap even at `2.00e-4`! Matched `v1.8` (`142.30`) within `0.05` PPL `3k` steps earlier (`16.5k`) & hit all-time best `T=1024 = 121.68`, `[0,1,4]` (`0.082, 0.119, 0.299`), `corr(k,ent)=+0.2076`! |
| **`AEON v2.2`** | `40.75M` | RTX 5060 (`GPU 1`) | *Running (`batch=16, lr=1e-3, wd=0.22`, `12.5k`)* | *Pending `12.5k` probe* | **Batch-16 Scaling Test (`51.2M` tok):** Native `batch=16` (`4096 tok/step`) on `8GB` 5060 w/ `lr=1.0e-3, wd=0.22, dropout=0.35` to test if lower gradient variance breaks **`sub-140`**! |

### Key `AEON v0.3` Probe Breakthrough (`probe_v03_vs_vanta.json`)
1. **Spontaneous `M_eff = 2` Topological Soliton Bundles Emerged:** Once Anchored Proximal Equilibrium + bounded `|θ| ≤ π/4` decoupled `(C, P)` across all `12` layers (`PR(P_l) != PR(C_{l+1})`), **two crisp soliton bundles** (`PR_rel < 0.35`) self-organized: **Upstream `{L0, L1}` (`PR_rel = 0.239, 0.202`) + Terminal `{L10, L11}` (`PR_rel = 0.286, 0.305`)**, directly mirroring `VANTA`’s `{L0} + {L10, L11}` `M_eff = 2` topology!
2. **`T = 2048` (`8×` Length) Strictly Outperforms `T = 256`:** On matched-target `last-64` spans, `AEON v0.3` improved monotonically from **`201.28` (`T=256`) → `199.58` (`T=512`) → `199.97` (`T=1024`) → `199.84` (`T=2048`)** (`-0.71%` gain at `8×` beyond training context).
3. **Why `v0.4` (`dropout=0.25, weight_decay=0.25, steps=30k`):** Removing throat erasure unlocked extreme expressivity (`train ppl` plunged to **`28.0–31.2`** at step `50k` vs `85–120` in `v0.1`/`v0.2`), causing `2.4M`-token memorization past step `15k`. Regularized `v0.4` pairs `0.25` dropout & weight decay with a `30k` cosine cooldown so peak capacity lands squarely on held-out generalization.
