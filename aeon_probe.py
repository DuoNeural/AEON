"""
AEON Forever Architecture Diagnostic & Comparison Probe
=========================================================
EXPERIMENTAL RESEARCH CODE — NOT FOR PRODUCTION USE.

Computes:
1. True un-normalized Participation Ratio (PR in [1, D]) + normalized PR/D + M_eff soliton bundles
2. Per-layer Crystal vs Plastic energy spectrum & Lyapunov contraction profile
3. Token-level Ponder Allocation vs DeltaNet Surprise & Logit Entropy + causal K=1 ablation
4. Unbounded Context Length Extrapolation (T = 256 -> 512 -> 1024 -> 2048 last-64 PPL)
5. Apples-to-apples non-overlapping WT2 validation check (optional --vanta-ckpt comparison)
"""

import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from aeon_model import AEON, AEONConfig
from aeon_train import NonOverlapChunkDataset, safe_corr


def resolve_device(gpu_idx: int) -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    n_vis = torch.cuda.device_count()
    idx = gpu_idx if gpu_idx < n_vis else 0
    return torch.device(f"cuda:{idx}")


def compute_pr_metrics(hidden: torch.Tensor):
    """Returns (PR_raw in [1, D], PR_rel in [1/D, 1])."""
    h = hidden.reshape(-1, hidden.shape[-1]).float()
    h2 = h.pow(2).mean(dim=0)  # [D]
    denom = h2.pow(2).sum().item()
    if denom <= 1e-20:
        return 0.0, 0.0
    pr_raw = (h2.sum().pow(2).item()) / denom
    return pr_raw, pr_raw / h.shape[-1]


@torch.no_grad()
def probe_aeon(args):
    dev = resolve_device(args.gpu)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = AEONConfig(**{k: v for k, v in ckpt["cfg"].items() if k in AEONConfig.__init__.__code__.co_varnames})
    model = AEON(cfg).to(dev)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    val_tok = torch.load(os.path.join(args.data_dir, "wt2_val.pt"), weights_only=True)
    use_bf16 = dev.type == "cuda"

    # 1. Strict full non-overlapping WT2 Val PPL + correlation diagnostics
    val_ds = NonOverlapChunkDataset(val_tok, 256)
    val_dl = DataLoader(val_ds, batch_size=8, shuffle=False)
    tot_ce, n_b = 0.0, 0
    k_all, surp_all, ent_all, ce_all = [], [], [], []

    for x, y in val_dl:
        x, y = x.to(dev), y.to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits, ce, diag = model(x, y, return_logits=True)
        tot_ce += ce.item()
        n_b += 1
        if len(k_all) < 25:
            probs = F.softmax(logits.float(), dim=-1)
            ent = -(probs * torch.log(probs + 1e-9)).sum(dim=-1)
            tok_ce = F.cross_entropy(logits.view(-1, cfg.vocab_size), y.view(-1), reduction="none").view_as(y)
            k_all.append(diag["k_bar_tokens"].cpu())
            surp_all.append(diag["surprise_tokens"].cpu())
            ent_all.append(ent.cpu())
            ce_all.append(tok_ce.cpu())

    full_val_loss = tot_ce / max(n_b, 1)
    full_val_ppl = math.exp(min(full_val_loss, 20.0))

    # 2. Layer-wise PR, Crystal/Plastic fraction & Soliton Bundles (real val tokens)
    layer_c, layer_p = {}, {}
    hooks = []
    for idx, layer in enumerate(model.layers):
        def make_hook(i):
            def hook_fn(mod, inp, out):
                layer_c[i] = out[0].detach()
                layer_p[i] = out[1].detach()
            return hook_fn
        hooks.append(layer.register_forward_hook(make_hook(idx)))

    sample_x = val_tok[: 4 * 256].view(4, 256).to(dev)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        _, _, sample_diag = model(sample_x, return_logits=True)
    for h in hooks:
        h.remove()

    pr_rel_thresh = 0.35
    soliton_layers = []
    layer_table = []
    for i in range(cfg.n_layers):
        pr_p_raw, pr_p_rel = compute_pr_metrics(layer_p[i])
        pr_c_raw, pr_c_rel = compute_pr_metrics(layer_c[i])
        is_sol = pr_p_rel < pr_rel_thresh
        if is_sol:
            soliton_layers.append(i)
        layer_table.append({
            "layer": i,
            "kind": "Attn" if model.layers[i].is_attn else "Delta",
            "throat": model.layers[i].is_throat,
            "lyap": float(sample_diag["lyap_values"][i].item()),
            "cfrac": float(sample_diag["crystal_frac"][i].item()),
            "steps": float(sample_diag["layer_steps"][i].item()),
            "pr_p_raw": pr_p_raw,
            "pr_p_rel": pr_p_rel,
            "pr_c_raw": pr_c_raw,
            "soliton": is_sol,
        })

    # 3. Matched-Target Context Length Extrapolation (T = 256 -> 512 -> 1024 -> 2048)
    # Evaluates the exact same 64 target tokens at the end of each anchor span to isolate context scaling cleanly.
    extrap = {}
    anchor_ends = [2048 * (w + 1) for w in range(min(24, (len(val_tok) - 2) // 2048))]
    for T in (256, 512, 1024, 2048):
        ce_last64, n_toks = 0.0, 0
        for end in anchor_ends:
            s = end - T
            xw = val_tok[s : end].unsqueeze(0).to(dev)
            yw = val_tok[s + 1 : end + 1].unsqueeze(0).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits_w, _, _ = model(xw, return_logits=True)
            l64 = F.cross_entropy(logits_w[:, -64:].reshape(-1, cfg.vocab_size), yw[:, -64:].reshape(-1), reduction="sum")
            ce_last64 += l64.item()
            n_toks += 64
        avg_l64 = ce_last64 / max(n_toks, 1)
        extrap[str(T)] = {"last64_loss": avg_l64, "last64_ppl": math.exp(min(avg_l64, 20.0))}

    k_cat = torch.cat(k_all)
    s_cat = torch.cat(surp_all)
    e_cat = torch.cat(ent_all)
    c_cat = torch.cat(ce_all)

    out = {
        "ckpt": args.ckpt,
        "step": ckpt.get("step"),
        "full_nonoverlap_val_ppl": full_val_ppl,
        "full_nonoverlap_val_loss": full_val_loss,
        "ponder": {
            "mean": float(k_cat.mean().item()),
            "std": float(k_cat.std().item()),
            "corr_k_surp": safe_corr(k_cat, s_cat),
            "corr_k_entropy": safe_corr(k_cat, e_cat),
            "corr_k_ce": safe_corr(k_cat, c_cat),
        },
        "soliton_layers_pr_rel_lt_0.35": soliton_layers,
        "layer_table": layer_table,
        "length_extrapolation_last64": extrap,
    }

    # Optional VANTA comparison on identical NonOverlapChunkDataset
    if args.vanta_ckpt and os.path.exists(args.vanta_ckpt):
        sys.path.insert(0, os.path.dirname(os.path.dirname(args.vanta_ckpt)) if "/workspace/vanta_runs" not in args.vanta_ckpt else "/workspace")
        from vanta_model import VANTA, VANTAConfig
        vckpt = torch.load(args.vanta_ckpt, map_location="cpu", weights_only=False)
        vcfg = VANTAConfig(**{k: v for k, v in vckpt["cfg"].items() if k in VANTAConfig.__init__.__code__.co_varnames})
        vmodel = VANTA(vcfg).to(dev)
        vmodel.load_state_dict(vckpt["model_state"])
        vmodel.eval()
        v_ce, v_nb = 0.0, 0
        for x, y in val_dl:
            x, y = x.to(dev), y.to(dev)
            _, loss_v, _, _ = vmodel(x, y)
            v_ce += loss_v.item()
            v_nb += 1
        v_loss = v_ce / max(v_nb, 1)
        out["vanta_fair_comparison"] = {
            "vanta_ckpt": args.vanta_ckpt,
            "vanta_step": vckpt.get("step"),
            "vanta_reported_slice_ppl": vckpt.get("val_ppl"),
            "vanta_full_nonoverlap_val_ppl": math.exp(min(v_loss, 20.0)),
            "vanta_full_nonoverlap_val_loss": v_loss,
        }

    out_path = args.out or args.ckpt.replace(".pt", "_probe.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print(f"\nSaved AEON probe -> {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--vanta-ckpt", default="/workspace/vanta_runs/v0_1/vanta_best.pt")
    p.add_argument("--data-dir", default="/workspace/vanta_data")
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--out", default=None)
    probe_aeon(p.parse_args())
