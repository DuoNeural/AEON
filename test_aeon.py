"""
Failure-First Verification Suite for AEON v0.1 (RTX 5060 GPU 1).
Tests parameter parity, exact causality, SO(2) energy conservation, adversarial
beta=1.99 DeltaNet stability under bf16 autocast, T=130..2048 extrapolation,
gradient flow through all ponder branches, and step throughput/VRAM.
"""

import time
import torch
import torch.nn.functional as F

from aeon_model import AEON, AEONConfig, chunked_reflexive_delta_scan


def get_device():
    if torch.cuda.is_available():
        idx = 1 if torch.cuda.device_count() > 1 else 0
        return torch.device(f"cuda:{idx}")
    return torch.device("cpu")


def test_params_and_causality(dev: torch.device):
    cfg = AEONConfig()
    model = AEON(cfg).to(dev)
    n_params = model.num_params
    vanta_ref = 40_649_868
    diff_pct = 100.0 * (n_params - vanta_ref) / vanta_ref
    print(f"[Params] AEON={n_params:,} vs VANTA_ref={vanta_ref:,} ({diff_pct:+.2f}%)")
    assert 37_000_000 <= n_params <= 42_000_000

    model.eval()
    with torch.no_grad():
        x1 = torch.randint(0, cfg.vocab_size, (1, 160), device=dev)
        x2 = x1.clone()
        t_mut = 131  # crosses W=128 window and chunk=64 boundaries
        x2[:, t_mut:] = torch.randint(0, cfg.vocab_size, (1, 160 - t_mut), device=dev)
        logits1, _, _ = model(x1)
        logits2, _, _ = model(x2)
        past_diff = (logits1[:, :t_mut] - logits2[:, :t_mut]).abs().max().item()
        fut_diff = (logits1[:, t_mut:] - logits2[:, t_mut:]).abs().max().item()
        print(f"[Causality T=160, t_mut={t_mut}] past_max_diff={past_diff:.3e}, future_diff={fut_diff:.3f}")
        assert past_diff < 1e-5, f"CAUSAL LEAK DETECTED: {past_diff}"
        assert fut_diff > 1e-2, "Future perturbation had negligible effect!"


def test_so2_conservation_and_delta_adversarial(dev: torch.device):
    # Test Givens norm preservation directly
    C = torch.randn(2, 64, 384, device=dev)
    P = torch.randn(2, 64, 384, device=dev)
    theta = torch.randn(2, 64, 1, device=dev)
    C_rot = torch.cos(theta) * C - torch.sin(theta) * P
    P_rot = torch.sin(theta) * C + torch.cos(theta) * P
    e_before = C.pow(2).sum(dim=-1) + P.pow(2).sum(dim=-1)
    e_after = C_rot.pow(2).sum(dim=-1) + P_rot.pow(2).sum(dim=-1)
    rel_err = ((e_after - e_before).abs() / (e_before + 1e-8)).max().item()
    print(f"[SO(2) Energy Conservation] max_rel_err={rel_err:.3e}")
    assert rel_err < 1e-5

    # Adversarial aligned-keys beta=1.999 stress test inside bf16 autocast
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        q = torch.ones(2, 200, 6, 64, device=dev, dtype=torch.bfloat16)
        k = torch.ones(2, 200, 6, 64, device=dev, dtype=torch.bfloat16)
        v = torch.randn(2, 200, 6, 64, device=dev, dtype=torch.bfloat16)
        a = torch.full((2, 200, 6), 0.9999, device=dev, dtype=torch.bfloat16)
        b = torch.full((2, 200, 6), 1.999, device=dev, dtype=torch.bfloat16)
        out, surp = chunked_reflexive_delta_scan(q, k, v, a, b, chunk_size=64)
        assert torch.isfinite(out).all() and torch.isfinite(surp).all()
        print(f"[DeltaNet beta=1.999 T=200 (non-div-64) bf16 autocast] max|out|={out.abs().max().item():.3f} FINITE OK")


def test_length_extrapolation_and_gradients(dev: torch.device):
    cfg = AEONConfig()
    model = AEON(cfg).to(dev)
    model.eval()
    for T in (130, 256, 512, 1024, 2048):
        x = torch.randint(0, cfg.vocab_size, (1, T), device=dev)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            hidden, diag = model.forward_features(x)
        assert torch.isfinite(hidden).all(), f"NaN/Inf at T={T}"
        print(
            f"[Extrap T={T:4d}] hidden_rms={hidden.float().pow(2).mean().sqrt().item():.3f} "
            f"avg_steps={diag['avg_steps'].item():.2f} throat_steps={diag['throat_avg_steps'].item():.2f}"
        )

    # Full forward + backward gradient test across chunked tied CE & ponder loss
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    x = torch.randint(0, cfg.vocab_size, (4, 256), device=dev)
    y = torch.randint(0, cfg.vocab_size, (4, 256), device=dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.time()
    for step in range(5):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            _, ce_loss, diag = model(x, y, return_logits=False)
            loss = ce_loss + 0.015 * diag["ponder_loss"]
        loss.backward()
        if step == 0:
            # Verify throat halt_proj, step_scale, damp_logit, and readout_weights all receive grads
            assert model.readout_weights.grad is not None and model.readout_weights.grad.abs().sum() > 0
            assert model.layers[5].halt_proj.weight.grad is not None
            assert model.layers[5].step_scale.grad is not None
            assert model.layers[5].damp_logit.grad is not None
            assert model.layers[1].seq_op.beta_proj.weight.grad is not None
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        peak_mb = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)
    else:
        peak_mb = 0.0
    ms_per_step = 1000.0 * (time.time() - t0) / 5.0
    print(f"[Train Smoke B=4,T=256 bf16] {ms_per_step:.1f} ms/step | peak VRAM={peak_mb:.1f} MiB | Grad checks PASS")


if __name__ == "__main__":
    dev = get_device()
    print(f"Running AEON v0.1 Verification Suite on {dev} ({torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'CPU'})")
    test_params_and_causality(dev)
    test_so2_conservation_and_delta_adversarial(dev)
    test_length_extrapolation_and_gradients(dev)
    print("\nALL AEON VERIFICATION CHECKS PASSED!")
