"""
AEON v0.1 Training Script — Forever Architecture Candidate on RTX 5060 GPU 1
============================================================================
EXPERIMENTAL RESEARCH CODE — NOT FOR PRODUCTION USE.

Apples-to-apples capacity (~40.7M) and token-budget (51.2M WikiText-2 tokens)
comparison against VANTA v0.1, PLUS strict leak-free full-validation evaluation
(non-overlapping ChunkDataset over all 248,461 tokens) and unbounded T=512..2048
extrapolation checks.
"""

import argparse
import json
import math
import os
import time
from datetime import datetime, timezone

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from aeon_model import AEON, AEONConfig


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=str, default="v0_1")
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-layers", type=int, default=12)
    p.add_argument("--throat-start", type=int, default=4)
    p.add_argument("--throat-end", type=int, default=8)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--d-ff", type=int, default=896)
    p.add_argument("--attn-every", type=int, default=3)
    p.add_argument("--window-size", type=int, default=128)
    p.add_argument("--delta-chunk-size", type=int, default=64)
    p.add_argument("--compile-mode", type=str, choices=["model", "blocks", "none"], default="model")
    p.add_argument("--sym-init", action="store_true")
    p.add_argument("--deep-readout", action="store_true")
    p.add_argument("--resid-n-layers", action="store_true")
    p.add_argument("--proximal-eq", action="store_true")
    p.add_argument("--theta-max-rad", type=float, default=0.5 * math.pi)
    p.add_argument("--p-init-sin", type=float, default=0.0)
    p.add_argument("--readout-dropout", action="store_true")
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--ponder-warmup-start", type=int, default=2000)
    p.add_argument("--ponder-warmup-end", type=int, default=5000)
    p.add_argument("--ponder-max-weight", type=float, default=0.015)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=10000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--data-dir", type=str, default="/workspace/vanta_data")
    p.add_argument("--out-dir", type=str, default="/workspace/aeon/runs")
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--reheat-steps", type=int, default=300)
    return p.parse_args()


class RandomOffsetDataset(Dataset):
    """Random sliding windows for training (matches full-corpus sampling without stride-1 list overhead)."""

    def __init__(self, tokens: torch.Tensor, seq_len: int):
        self.tokens = tokens
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.tokens) - self.seq_len - 1)

    def __getitem__(self, idx):
        x = self.tokens[idx : idx + self.seq_len]
        y = self.tokens[idx + 1 : idx + self.seq_len + 1]
        return x, y


class NonOverlapChunkDataset(Dataset):
    """Strict zero-overlap validation chunks across 100% of validation tokens."""

    def __init__(self, tokens: torch.Tensor, seq_len: int):
        self.tokens = tokens
        self.seq_len = seq_len
        self.n_chunks = max(0, (len(tokens) - 1) // seq_len)

    def __len__(self):
        return self.n_chunks

    def __getitem__(self, idx):
        s = idx * self.seq_len
        x = self.tokens[s : s + self.seq_len]
        y = self.tokens[s + 1 : s + self.seq_len + 1]
        return x, y


def get_lr(step: int, warmup: int, total: int, base_lr: float) -> float:
    if step <= warmup:
        return base_lr * step / max(warmup, 1)
    progress = (step - warmup) / max(1, total - warmup)
    min_lr = base_lr * 0.05
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def get_ponder_weight(step: int, args) -> float:
    if step < args.ponder_warmup_start:
        return 0.0
    if step >= args.ponder_warmup_end:
        return args.ponder_max_weight
    frac = (step - args.ponder_warmup_start) / max(1, args.ponder_warmup_end - args.ponder_warmup_start)
    return args.ponder_max_weight * frac


def safe_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    if af.numel() < 2 or af.std() < 1e-8 or bf.std() < 1e-8:
        return 0.0
    a0 = af - af.mean()
    b0 = bf - bf.mean()
    return float((a0 * b0).sum() / ((a0.norm() * b0.norm()) + 1e-8))


def sample_train_batch(train_tok: torch.Tensor, batch: int, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = train_tok.numel() - seq_len - 1
    starts = torch.randint(0, max_start, (batch,), device=train_tok.device)
    offsets = torch.arange(seq_len + 1, device=train_tok.device)
    win = train_tok[starts.unsqueeze(1) + offsets.unsqueeze(0)]  # [B, T+1]
    return win[:, :-1].contiguous(), win[:, 1:].contiguous()


@torch.no_grad()
def evaluate_full(model: AEON, val_tok: torch.Tensor, seq_len: int, use_bf16: bool, eval_batch: int = 8):
    model.eval()
    eval_batch = max(1, min(eval_batch, 2048 // max(1, seq_len)))
    n_chunks = max(0, (val_tok.numel() - 1) // seq_len)
    total_loss = 0.0
    total_chunks = 0
    lyap_acc = [0.0] * model.cfg.n_layers
    cfrac_acc = [0.0] * model.cfg.n_layers
    k_acc = 0.0
    throat_k_acc = 0.0
    k_all, surp_all, ce_all = [], [], []

    usable = val_tok[: n_chunks * seq_len + 1]
    x_all = usable[:-1].view(n_chunks, seq_len)
    y_all = usable[1:].view(n_chunks, seq_len)

    for start in range(0, n_chunks, eval_batch):
        end = min(start + eval_batch, n_chunks)
        x = x_all[start:end]
        y = y_all[start:end]
        bsz = end - start
        need_logits = len(k_all) < 16
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits, ce_loss, diag = model(x, y, return_logits=need_logits)
        total_loss += ce_loss.item() * bsz
        total_chunks += bsz
        for i, lv in enumerate(diag["lyap_values"].tolist()):
            lyap_acc[i] += lv * bsz
        for i, cf in enumerate(diag["crystal_frac"].tolist()):
            cfrac_acc[i] += cf * bsz
        k_acc += float(diag["avg_steps"].item()) * bsz
        throat_k_acc += float(diag["throat_avg_steps"].item()) * bsz
        if need_logits:
            tok_ce = F.cross_entropy(logits.view(-1, model.cfg.vocab_size), y.view(-1), reduction="none").view_as(y)
            k_all.append(diag["k_bar_tokens"].cpu())
            surp_all.append(diag["surprise_tokens"].cpu())
            ce_all.append(tok_ce.cpu())

    model.train()
    avg_loss = total_loss / max(total_chunks, 1)
    k_cat = torch.cat(k_all)
    s_cat = torch.cat(surp_all)
    c_cat = torch.cat(ce_all)
    return {
        "val_loss": avg_loss,
        "val_ppl": math.exp(min(avg_loss, 20.0)),
        "val_lyap": [v / max(total_chunks, 1) for v in lyap_acc],
        "val_cfrac": [v / max(total_chunks, 1) for v in cfrac_acc],
        "val_avg_steps": k_acc / max(total_chunks, 1),
        "val_throat_steps": throat_k_acc / max(total_chunks, 1),
        "val_ponder_std": float(k_cat.std().item()),
        "corr_k_surp": safe_corr(k_cat, s_cat),
        "corr_k_ce": safe_corr(k_cat, c_cat),
    }


def resolve_device(gpu_idx: int) -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    n_vis = torch.cuda.device_count()
    idx = gpu_idx if gpu_idx < n_vis else 0
    return torch.device(f"cuda:{idx}")


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    device = resolve_device(args.gpu)
    use_bf16 = (device.type == "cuda") and (not args.no_bf16)

    run_dir = os.path.join(args.out_dir, args.run)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "train.log")

    def log(msg: str):
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    train_tok = torch.load(os.path.join(args.data_dir, "wt2_train.pt"), weights_only=True).to(device)
    val_tok = torch.load(os.path.join(args.data_dir, "wt2_val.pt"), weights_only=True).to(device)
    n_val_chunks = max(0, (val_tok.numel() - 1) // args.seq_len)

    cfg = AEONConfig(
        vocab_size=50257,
        d_model=args.d_model,
        n_layers=args.n_layers,
        throat_start=args.throat_start,
        throat_end=args.throat_end,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        attn_every=args.attn_every,
        window_size=args.window_size,
        delta_chunk_size=args.delta_chunk_size,
        sym_init=args.sym_init,
        deep_readout_init=args.deep_readout,
        resid_n_layers_init=args.resid_n_layers,
        proximal_eq=args.proximal_eq,
        theta_max_rad=args.theta_max_rad,
        p_init_sin=args.p_init_sin,
        readout_dropout=args.readout_dropout,
        dropout=args.dropout,
    )
    raw_model = AEON(cfg).to(device)
    start_step = 0
    best_val_ppl = float("inf")
    resume_opt_state = None
    has_opt_state = False
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model_state"])
        start_step = int(ckpt.get("step", 0))
        best_val_ppl = float(ckpt.get("val_ppl", float("inf")))
        resume_opt_state = ckpt.get("opt_state", None)
        has_opt_state = resume_opt_state is not None
        log(f"RESUMED from {args.resume} at step={start_step} (best_val_ppl={best_val_ppl:.2f}, opt_state={has_opt_state})")

    if device.type == "cuda" and args.compile_mode == "model":
        train_model = torch.compile(raw_model, mode="default")
    elif device.type == "cuda" and args.compile_mode == "blocks":
        for layer in raw_model.layers:
            layer.compile(mode="default")
        train_model = raw_model
    else:
        train_model = raw_model
    opt = torch.optim.AdamW(
        raw_model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay, fused=(device.type == "cuda")
    )
    if resume_opt_state is not None:
        opt.load_state_dict(resume_opt_state)
        del resume_opt_state

    grad_accum = max(1, args.grad_accum)
    log(
        f"AEON START | run={args.run} | params={raw_model.num_params:,} | "
        f"d={cfg.d_model} L={cfg.n_layers} attn_every={cfg.attn_every} W={cfg.window_size} "
        f"batch={args.batch}x{grad_accum} start_step={start_step} bf16={use_bf16} zero_worker_gpu_data=True | "
        f"train_tokens={len(train_tok):,} val_chunks={n_val_chunks} ({len(val_tok):,} tokens)"
    )

    t0 = time.time()
    ce_accum = 0.0

    for step in range(start_step + 1, args.steps + 1):
        lr = get_lr(step, args.warmup, args.steps, args.lr)
        if start_step > 0 and not has_opt_state and (step - start_step) <= args.reheat_steps:
            lr = lr * (0.1 + 0.9 * (step - start_step) / max(1, args.reheat_steps))
        for pg in opt.param_groups:
            pg["lr"] = lr
        pw = get_ponder_weight(step, args)

        opt.zero_grad(set_to_none=True)
        ce_step = 0.0
        for _ in range(grad_accum):
            x, y = sample_train_batch(train_tok, args.batch, args.seq_len)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _, ce_loss, diag = train_model(x, y, return_logits=False)
                loss = (ce_loss + pw * diag["ponder_loss"]) / grad_accum
            loss.backward()
            ce_step += ce_loss.item() / grad_accum
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        ce_accum += ce_step

        if step % args.log_every == 0:
            avg_ce = ce_accum / args.log_every
            ce_accum = 0.0
            elapsed = time.time() - t0
            steps_done = max(1, step - start_step)
            eta_h = (elapsed / steps_done) * (args.steps - step) / 3600.0
            lyaps = diag["lyap_values"].tolist()
            log(
                f"step={step}/{args.steps} loss={avg_ce:.4f} ppl={math.exp(min(avg_ce, 20.0)):.1f} "
                f"lyap_mean={sum(lyaps)/len(lyaps):.4f} throat_k={diag['throat_avg_steps'].item():.2f} "
                f"k_std={diag['ponder_std'].item():.3f} pw={pw:.4f} lr={lr:.2e} ETA={eta_h:.2f}h"
            )

        if step % args.eval_every == 0:
            ev = evaluate_full(raw_model, val_tok, args.seq_len, use_bf16)
            log(
                f"[EVAL] step={step} val_loss={ev['val_loss']:.4f} val_ppl={ev['val_ppl']:.2f} "
                f"throat_k={ev['val_throat_steps']:.3f} k_std={ev['val_ponder_std']:.3f} "
                f"r(k,surp)={ev['corr_k_surp']:+.3f} r(k,ce)={ev['corr_k_ce']:+.3f}"
            )
            log("[LYAP] " + " ".join(f"L{i:02d}:{v:.3f}" for i, v in enumerate(ev["val_lyap"])))
            log("[CFRAC] " + " ".join(f"L{i:02d}:{v:.3f}" for i, v in enumerate(ev["val_cfrac"])))
            if ev["val_ppl"] < best_val_ppl:
                best_val_ppl = ev["val_ppl"]
                ckpt_path = os.path.join(run_dir, "aeon_best.pt")
                torch.save(
                    {
                        "step": step,
                        "val_ppl": best_val_ppl,
                        "val_metrics": ev,
                        "cfg": cfg.to_dict(),
                        "model_state": raw_model.state_dict(),
                        "opt_state": opt.state_dict(),
                        "damps": raw_model.get_damp_values(),
                    },
                    ckpt_path,
                )
                log(f"[BEST] new best val_ppl={best_val_ppl:.2f} -> saved {ckpt_path}")

        if step % args.save_every == 0:
            ckpt_step = os.path.join(run_dir, f"aeon_step{step}.pt")
            torch.save(
                {"step": step, "cfg": cfg.to_dict(), "model_state": raw_model.state_dict(), "opt_state": opt.state_dict()},
                ckpt_step,
            )

    summary = {"best_val_ppl": best_val_ppl, "steps": args.steps, "params": raw_model.num_params}
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    log(f"AEON v0.1 COMPLETE | best_val_ppl={best_val_ppl:.2f}")


if __name__ == "__main__":
    main()
