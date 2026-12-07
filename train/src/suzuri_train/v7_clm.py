"""suzuri-nn v7: Stage 2 DeltaLM 2,000M トークン継続事前学習 (WSD + z-loss + Cooldown + EMA)。

v6-CLM-G2 (420M tok 済) の重みから出発し、
1. Warmup (300 steps, ~20M tok)
2. Stable 期 (1,700M tok, 定数 LR, FineWeb-2 40% + Edu 22% + Wiki 20% + open2ch 18%)
3. Cooldown (Annealing) 期 (300M tok, Cosine decay 1.0 -> 0.02, 高純度 Edu 40% + 厳格 Web 35% + Wiki 15% + Q&A 10%)
   + 終盤 1,500 step の FP32 Weight EMA (decay=0.995)
4. 出力ロジット安定化 z-loss (`1e-4 * lse^2`) により INT8 量子化 & LSE=4096 近似の精度劣化を抑制

計 2.42B トークン相当の純日本語汎用 DeltaLM (`8L d=384`, 21.75M, `SZNN0005` 22.3MB) を H100 で ~45〜60 分で学習する。
"""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import random
import struct
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .clm import (
    DeltaLMConfig,
    SuzuriDeltaLM,
    _EpochBlockSampler,
    evaluate_clm_val,
    run_clm_qualitative_probes,
)
from .optim import HybridMuonAdamW
from .tokenizer import Tokenizer


def load_delta_lm_state_from_sznn(sznn_path: str | Path) -> tuple[DeltaLMConfig, dict[str, torch.Tensor]]:
    """INT8/FP32 `SZNN0005` バイナリを FP32 PyTorch state_dict へ復元（継続事前学習ウォームスタート用）。"""
    data = Path(sznn_path).read_bytes()
    mv = memoryview(data)
    assert bytes(mv[:8]) == b"SZNN0005", f"Unexpected magic in {sznn_path}: {bytes(mv[:8])!r}"
    off = 8
    (_fp,) = struct.unpack_from("<Q", mv, off)
    off += 8
    vocab_size, d_model, n_layers, n_heads, ffn_hidden, conv_kernel, _max_ctx, _res = struct.unpack_from(
        "<8I", mv, off
    )
    off += 32
    (n_tensors,) = struct.unpack_from("<I", mv, off)
    off += 4

    sd: dict[str, torch.Tensor] = {}
    for _ in range(n_tensors):
        (nlen,) = struct.unpack_from("<H", mv, off)
        off += 2
        name = bytes(mv[off : off + nlen]).decode("utf-8")
        off += nlen
        dtype, ndim = struct.unpack_from("<BB", mv, off)
        off += 2
        shape = struct.unpack_from(f"<{ndim}I", mv, off)
        off += 4 * ndim
        (plen,) = struct.unpack_from("<I", mv, off)
        off += 4
        payload = mv[off : off + plen]
        off += plen

        if dtype == 1:
            rows, cols = shape
            n_q = rows * cols
            q = np.frombuffer(payload[:n_q], dtype=np.int8).reshape(rows, cols).astype(np.float32)
            scales = np.frombuffer(payload[n_q : n_q + rows * 4], dtype="<f4")
            arr = q * scales[:, None]
        else:
            arr = np.frombuffer(payload, dtype="<f4").reshape(shape).copy()

        if name.startswith("prior."):
            continue
        if name.startswith("layer."):
            parts = name.split(".", 2)
            idx, rest = parts[1], parts[2]
            if rest.endswith(".w") and rest.split(".")[0] in ("q_conv", "k_conv", "v_conv"):
                cname = rest.split(".")[0]
                sd[f"layers.{idx}.{cname}.conv.weight"] = torch.from_numpy(arr[:, None, :].copy())
            elif rest.endswith(".b") and rest.split(".")[0] in ("q_conv", "k_conv", "v_conv"):
                cname = rest.split(".")[0]
                sd[f"layers.{idx}.{cname}.conv.bias"] = torch.from_numpy(arr.copy())
            else:
                sd[f"layers.{idx}.{rest}"] = torch.from_numpy(arr.copy())
        else:
            sd[name] = torch.from_numpy(arr.copy())

    cfg = DeltaLMConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        ffn_hidden=ffn_hidden,
        conv_kernel=conv_kernel,
        wy_chunk_size=64,
    )
    return cfg, sd


def _compute_ce_and_zloss(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    z_loss_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CE 損失 + PaLM/Gemma 式 z-loss (`lse^2`) を返す。"""
    logits, ce_loss = model(x, targets=y, mask=None)
    assert ce_loss is not None
    if z_loss_weight > 0.0:
        # bf16 入力 -> Triton/PyTorch 内部 FP32 累積で軽量に LSE を算出
        lse = torch.logsumexp(logits, dim=-1).float()
        # pad (y == 0) は除外
        valid = (y != 0).float()
        z_loss = (lse * lse * valid).sum() / valid.sum().clamp_min(1.0)
        total = ce_loss + z_loss_weight * z_loss
    else:
        z_loss = torch.zeros((), device=x.device, dtype=torch.float32)
        total = ce_loss
    return total, ce_loss.detach().float(), z_loss.detach().float()


def run_v7_wsd_pretraining(
    stable_bin: str | Path,
    cooldown_bin: str | Path,
    val_v7_bin: str | Path,
    tok_path: str | Path,
    out_dir: str | Path,
    init_ckpt: str | Path,
    val_v6_bin: str | Path | None = None,
    cfg: DeltaLMConfig | None = None,
    stable_tokens: int = 1_700_000_000,
    cooldown_tokens: int = 300_000_000,
    batch_size: int = 128,
    grad_accum: int = 1,
    seq_len: int = 512,
    muon_lr: float = 0.014,
    adamw_lr: float = 2.0e-3,
    min_lr_ratio: float = 0.02,
    weight_decay: float = 0.01,
    z_loss_weight: float = 1.0e-4,
    grad_clip: float = 1.0,
    warmup_steps: int = 300,
    ema_window_steps: int = 1_500,
    ema_decay: float = 0.995,
    seed: int = 2027,
    use_compile: bool = True,
    milestone_tokens_m: tuple[int, ...] = (500, 1000, 1500, 1700),
    on_checkpoint=None,
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()

    tok = Tokenizer.load(tok_path)
    if cfg is None:
        cfg = DeltaLMConfig(
            vocab_size=tok.vocab_size,
            d_model=384,
            n_layers=8,
            n_heads=12,
            ffn_hidden=1024,
            conv_kernel=4,
            wy_chunk_size=64,
        )

    stable_data = np.memmap(stable_bin, dtype=np.uint16, mode="r")
    cooldown_data = np.memmap(cooldown_bin, dtype=np.uint16, mode="r")
    val_v7_data = np.memmap(val_v7_bin, dtype=np.uint16, mode="r")
    val_v6_data = (
        np.memmap(val_v6_bin, dtype=np.uint16, mode="r")
        if (val_v6_bin is not None and Path(val_v6_bin).exists())
        else None
    )

    tokens_per_step = batch_size * grad_accum * seq_len
    stable_steps = max(1, int(round(stable_tokens / tokens_per_step)))
    cooldown_steps = max(1, int(round(cooldown_tokens / tokens_per_step)))
    total_steps = stable_steps + cooldown_steps
    ema_start_step = max(stable_steps + 1, total_steps - ema_window_steps + 1)

    print(
        f"[v7-clm] stable={len(stable_data)/1e6:.1f}M tok ({stable_steps:,} steps) | "
        f"cooldown={len(cooldown_data)/1e6:.1f}M tok ({cooldown_steps:,} steps) | "
        f"total={total_steps:,} steps ({total_steps * tokens_per_step / 1e6:.1f}M tok) | "
        f"bs={batch_size}x{grad_accum}x{seq_len}={tokens_per_step:,} tok/step | "
        f"z_loss={z_loss_weight:g} | EMA start={ema_start_step:,} (decay={ema_decay})",
        flush=True,
    )

    model = SuzuriDeltaLM(cfg).to(device)
    init_p = Path(init_ckpt)
    assert init_p.exists(), f"Missing init_ckpt: {init_p}"
    if init_p.suffix == ".sznn":
        _scfg, sd_init = load_delta_lm_state_from_sznn(init_p)
        model.load_state_dict(sd_init, strict=True)
    else:
        ic = torch.load(init_p, map_location=device, weights_only=False)
        model.load_state_dict(ic["model"], strict=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[v7-clm] Initialized {n_params:,} ({n_params/1e6:.2f}M) params from {init_p}",
        flush=True,
    )

    opt = HybridMuonAdamW(
        model, muon_lr=muon_lr, adamw_lr=adamw_lr, weight_decay=weight_decay
    )
    base_lrs = [o.param_groups[0]["lr"] for o in opt.optimizers]
    params = list(model.parameters())

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_file = out_path / "clm_latest.pt"

    start_step = 1
    best_val_loss = 1e9
    ema_sd: dict[str, torch.Tensor] | None = None

    if ckpt_file.exists():
        try:
            ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
            c_step = int(ckpt.get("step", 0))
            c_fp = ckpt.get("vocab_fingerprint")
            if c_fp != tok.fingerprint:
                raise RuntimeError(f"vocab_fingerprint mismatch: {c_fp} != {tok.fingerprint}")
            if 0 < c_step < total_steps:
                model.load_state_dict(ckpt["model"], strict=True)
                opt.load_state_dict(ckpt["opt"])
                best_val_loss = float(ckpt.get("best_val_loss", 1e9))
                if ckpt.get("ema") is not None:
                    ema_sd = {k: v.to(device=device, dtype=torch.float32) for k, v in ckpt["ema"].items()}
                start_step = c_step + 1
                print(
                    f"[v7-clm] Auto-resumed from step {c_step:,}/{total_steps:,} "
                    f"(best_val={best_val_loss:.4f}, has_ema={ema_sd is not None})",
                    flush=True,
                )
        except Exception as exc:
            print(f"[v7-clm] Resume skipped ({exc})", flush=True)

    # 開始時のベースライン val 計測
    v7_l0, v7_p0 = evaluate_clm_val(model, val_v7_data, seq_len, min(64, batch_size), 16, device, use_bf16)
    v6_msg = ""
    if val_v6_data is not None:
        v6_l0, v6_p0 = evaluate_clm_val(model, val_v6_data, seq_len, min(64, batch_size), 16, device, use_bf16)
        v6_msg = f" | val_v6_ppl={v6_p0:.2f}"
    print(f"[v7-clm] Baseline before step {start_step}: val_v7_loss={v7_l0:.4f} (ppl={v7_p0:.2f}){v6_msg}", flush=True)

    run_model: nn.Module = torch.compile(model) if (use_compile and device == "cuda") else model  # type: ignore[assignment]
    stable_sampler = _EpochBlockSampler(stable_data, seq_len, batch_size, seed=seed + start_step)
    cooldown_sampler = _EpochBlockSampler(cooldown_data, seq_len, batch_size, seed=seed + 99991 + start_step)

    log_every = 500
    ckpt_every = 2_000
    milestone_steps = {
        max(1, min(total_steps, int(round((m * 1e6) / tokens_per_step)))): m
        for m in milestone_tokens_m
    }

    t_wall0 = time.perf_counter()
    train_sec_accum = 0.0
    steps_done = 0
    model.train()

    for step in range(start_step, total_steps + 1):
        in_cooldown = step > stable_steps
        if step <= warmup_steps:
            lr_scale = step / max(1, warmup_steps)
        elif not in_cooldown:
            lr_scale = 1.0
        else:
            prog = (step - stable_steps) / max(1, cooldown_steps)
            lr_scale = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

        for o, base_lr in zip(opt.optimizers, base_lrs):
            for g in o.param_groups:
                g["lr"] = base_lr * lr_scale

        if step == stable_steps + 1:
            print(
                f"\n=== [v7-clm] Entering WSD COOLDOWN phase at step {step:,}/{total_steps:,} "
                f"(switching to high-purity 300M cooldown shard!) ===\n",
                flush=True,
            )

        sampler = cooldown_sampler if in_cooldown else stable_sampler
        is_log = step in (1, 20, start_step, stable_steps, stable_steps + 1) or step % log_every == 0 or step == total_steps

        t_s0 = time.perf_counter()
        opt.zero_grad()
        ce_gpu = torch.zeros((), device=device, dtype=torch.float32)
        z_gpu = torch.zeros((), device=device, dtype=torch.float32)

        for _ in range(grad_accum):
            x, y = sampler.next_batch(device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                tot_loss, ce_det, z_det = _compute_ce_and_zloss(run_model, x, y, z_loss_weight)
            (tot_loss / grad_accum).backward()
            ce_gpu = ce_gpu + ce_det / grad_accum
            z_gpu = z_gpu + z_det / grad_accum

        if (is_log or step % 50 == 0) and not torch.isfinite(ce_gpu):
            raise RuntimeError(f"Non-finite CLM loss at step {step}: ce={ce_gpu.item()}, z={z_gpu.item()}")

        torch.nn.utils.clip_grad_norm_(params, grad_clip)
        opt.step()

        # Cooldown 終盤の FP32 Weight EMA 更新
        if step >= ema_start_step:
            with torch.no_grad():
                if ema_sd is None:
                    ema_sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                else:
                    for k, v in model.state_dict().items():
                        ema_sd[k].mul_(ema_decay).add_(v.detach().float(), alpha=1.0 - ema_decay)

        if is_log and device == "cuda":
            torch.cuda.synchronize()
        train_sec_accum += time.perf_counter() - t_s0
        steps_done += 1

        if is_log:
            ce_val = float(ce_gpu.item())
            z_val = float(z_gpu.item())
            t_v0 = time.perf_counter()
            val_loss, val_ppl = evaluate_clm_val(
                model, val_v7_data, seq_len, min(64, batch_size), n_batches=16, device=device, use_bf16=use_bf16
            )
            v6_s = ""
            if val_v6_data is not None and (step % (log_every * 2) == 0 or step in (stable_steps, total_steps)):
                _, v6_ppl = evaluate_clm_val(
                    model, val_v6_data, seq_len, min(64, batch_size), n_batches=16, device=device, use_bf16=use_bf16
                )
                v6_s = f" v6_ppl={v6_ppl:.2f}"
            val_s = time.perf_counter() - t_v0
            if val_loss < best_val_loss:
                best_val_loss = val_loss
            train_tps = (steps_done * tokens_per_step) / max(train_sec_accum, 1e-6)
            wall_tps = (steps_done * tokens_per_step) / max(time.perf_counter() - t_wall0, 1e-6)
            eta_m = ((total_steps - step) * tokens_per_step) / max(wall_tps, 1e-6) / 60.0
            ph = "CD" if in_cooldown else "ST"
            print(
                f"[v7-clm {ph} {step:05d}/{total_steps}] tok={step * tokens_per_step / 1e6:6.1f}M "
                f"tr={ce_val:.4f} z={z_val:.2f} val={val_loss:.4f} ppl={val_ppl:.2f}{v6_s} lr={lr_scale:.3f} | "
                f"tr={train_tps/1e3:.0f}k wall={wall_tps/1e3:.0f}k tok/s (v={val_s:.1f}s, ETA {eta_m:.1f}m)",
                flush=True,
            )

        if step in milestone_steps:
            m_tag = milestone_steps[step]
            m_file = out_path / f"clm_{m_tag}m.pt"
            torch.save(
                {
                    "step": step,
                    "tokens": step * tokens_per_step,
                    "cfg": cfg.__dict__,
                    "model": model.state_dict(),
                    "best_val_loss": best_val_loss,
                    "vocab_fingerprint": tok.fingerprint,
                },
                m_file,
            )
            print(f"[v7-clm] Saved milestone -> {m_file}", flush=True)
            if on_checkpoint is not None:
                on_checkpoint()

        if step % ckpt_every == 0 and step < total_steps:
            tmp = ckpt_file.with_suffix(".pt.tmp")
            torch.save(
                {
                    "step": step,
                    "cfg": cfg.__dict__,
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "ema": {k: v.cpu() for k, v in ema_sd.items()} if ema_sd is not None else None,
                    "best_val_loss": best_val_loss,
                    "vocab_fingerprint": tok.fingerprint,
                },
                tmp,
            )
            os.replace(tmp, ckpt_file)
            print(f"[v7-clm] Saved resumable checkpoint at step {step:,}", flush=True)
            if on_checkpoint is not None:
                on_checkpoint()

    # Raw 最終評価 & 保存
    raw_val_loss, raw_val_ppl = evaluate_clm_val(
        model, val_v7_data, seq_len, min(64, batch_size), n_batches=32, device=device, use_bf16=use_bf16
    )
    raw_v6_ppl = 0.0
    if val_v6_data is not None:
        _, raw_v6_ppl = evaluate_clm_val(
            model, val_v6_data, seq_len, min(64, batch_size), n_batches=32, device=device, use_bf16=use_bf16
        )

    raw_file = out_path / "clm_final_raw.pt"
    raw_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(
        {
            "step": total_steps,
            "tokens": total_steps * tokens_per_step,
            "cfg": cfg.__dict__,
            "model": raw_sd_cpu,
            "val_v7_loss": raw_val_loss,
            "val_v7_ppl": raw_val_ppl,
            "val_v6_ppl": raw_v6_ppl,
            "vocab_fingerprint": tok.fingerprint,
        },
        raw_file,
    )

    # EMA 最終評価 & 保存
    ema_val_loss, ema_val_ppl, ema_v6_ppl = 1e9, 1e9, 0.0
    if ema_sd is not None:
        model.load_state_dict({k: v.to(device=device) for k, v in ema_sd.items()}, strict=True)
        ema_val_loss, ema_val_ppl = evaluate_clm_val(
            model, val_v7_data, seq_len, min(64, batch_size), n_batches=32, device=device, use_bf16=use_bf16
        )
        if val_v6_data is not None:
            _, ema_v6_ppl = evaluate_clm_val(
                model, val_v6_data, seq_len, min(64, batch_size), n_batches=32, device=device, use_bf16=use_bf16
            )
        ema_file = out_path / "clm_final_ema.pt"
        torch.save(
            {
                "step": total_steps,
                "tokens": total_steps * tokens_per_step,
                "cfg": cfg.__dict__,
                "model": {k: v.detach().cpu() for k, v in ema_sd.items()},
                "val_v7_loss": ema_val_loss,
                "val_v7_ppl": ema_val_ppl,
                "val_v6_ppl": ema_v6_ppl,
                "vocab_fingerprint": tok.fingerprint,
            },
            ema_file,
        )

    use_ema = ema_sd is not None and ema_val_loss <= raw_val_loss
    chosen_tag = "ema" if use_ema else "raw"
    if not use_ema:
        model.load_state_dict({k: v.to(device=device) for k, v in raw_sd_cpu.items()}, strict=True)

    final_file = out_path / "clm_final.pt"
    torch.save(
        {
            "step": total_steps,
            "tokens": total_steps * tokens_per_step,
            "cfg": cfg.__dict__,
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "chosen": chosen_tag,
            "val_v7_loss": ema_val_loss if use_ema else raw_val_loss,
            "val_v7_ppl": ema_val_ppl if use_ema else raw_val_ppl,
            "val_v6_ppl": ema_v6_ppl if use_ema else raw_v6_ppl,
            "vocab_fingerprint": tok.fingerprint,
        },
        final_file,
    )
    print(
        f"[v7-clm FINAL] raw_ppl={raw_val_ppl:.2f} (v6={raw_v6_ppl:.2f}) | "
        f"ema_ppl={ema_val_ppl:.2f} (v6={ema_v6_ppl:.2f}) -> chosen={chosen_tag} ({final_file})",
        flush=True,
    )

    if ckpt_file.exists():
        try:
            ckpt_file.unlink()
        except OSError:
            pass
    if on_checkpoint is not None:
        on_checkpoint()

    probe_pass = run_clm_qualitative_probes(model, tok, device=device, use_bf16=use_bf16)
    elapsed_min = (time.perf_counter() - t_wall0) / 60.0
    return {
        "chosen": chosen_tag,
        "raw_val_v7_ppl": round(raw_val_ppl, 3),
        "ema_val_v7_ppl": round(ema_val_ppl, 3),
        "raw_val_v6_ppl": round(raw_v6_ppl, 3),
        "ema_val_v6_ppl": round(ema_v6_ppl, 3),
        "best_val_v7_loss": round(best_val_loss, 4),
        "probe_pass": int(probe_pass),
        "elapsed_min": round(elapsed_min, 2),
    }
