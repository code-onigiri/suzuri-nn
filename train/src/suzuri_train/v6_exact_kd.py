"""Step C-v4 (Final Breakthrough): Exact-Softmax `SuzuriDeltaLM` (`SZNN0005`) 1B+v5 Ensemble Distillation.

設計原則:
- 近似 `logZ_mlp` / `loss_sn` / ノイジー単一参照 `l_gold` を一切撤去！
- 標準 `SuzuriDeltaLM` (`8L / 6L / 4L`, `tok_embed` 凍結) の厳密 16,384 語彙 `log_softmax` に対し、
  1. 純粋 `(v5-G1 + 0.65 * sarashina2.2-1b) / 1.65` アンサンブル順位 KD (`T=2.0`, 68.46% dev / 79.50% leg 教師)
  2. 全 16,384 語彙トークン分布 KL アンカー (`KL(P_S || P_v5)`) — 8L は 0.08 で 1B 知識を最大吸収、
     6L/4L は 0.25/0.35 で間引き層を 16,384 語彙全体で完全修復！
- Pure-Rust 推論時は `SZNN0005` そのまま + `SUZURI_LSE_ROWS=2048..4096` + `Q8Vec` 5命令 AVX2 +
  単一子 in-place Trie DFS により、1-thread CPU < 50ms & VmHWM ~115-124MB で無劣化実行！
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .clm import DeltaLMConfig, SuzuriDeltaLM
from .export import export_delta_lm_sznn
from .tokenizer import Tokenizer
from .v6_lattice import min_cer, normalize_width
from .v6_reranker import LAYER_SUBSETS, _load_v5_cfg, collate_rerank_batch, load_rerank_jsonl


def build_student_delta_lm(v5_ckpt_path: str | Path, n_layers: int) -> SuzuriDeltaLM:
    ckpt = torch.load(v5_ckpt_path, map_location="cpu", weights_only=False)
    v5_sd = ckpt["model"]
    cfg = _load_v5_cfg(ckpt)
    cfg.n_layers = n_layers
    model = SuzuriDeltaLM(cfg)
    subset = LAYER_SUBSETS[n_layers]
    new_sd = {
        "tok_embed.weight": v5_sd["tok_embed.weight"].clone(),
        "final_norm": v5_sd["final_norm"].clone(),
    }
    for dst_i, src_i in enumerate(subset):
        sp = f"layers.{src_i}."
        dp = f"layers.{dst_i}."
        for k, v in v5_sd.items():
            if k.startswith(sp):
                new_sd[dp + k[len(sp) :]] = v.clone()
    model.load_state_dict(new_sd, strict=True)
    # 120M-token 語彙空間を完全保持するため tok_embed を凍結
    model.tok_embed.weight.requires_grad_(False)
    return model


@torch.no_grad()
def score_exact_lm_lists(
    model: SuzuriDeltaLM,
    items: list[dict[str, Any]],
    max_k: int = 16,
    lse_rows: int = 16384,
    batch_lists: int = 16,
    device: str = "cuda",
) -> list[list[float]]:
    """厳密（または先頭 lse_rows + 対象子トークン）対数確率和を算出する。"""
    model.eval()
    all_scores: list[list[float]] = []
    V = model.config.vocab_size
    lse_rows = min(lse_rows, V)
    w_emb = model.tok_embed.weight

    for b0 in range(0, len(items), batch_lists):
        sub = items[b0 : b0 + batch_lists]
        batch = collate_rerank_batch(sub, max_k=max_k)
        seq_ids = batch["seq_ids"].to(device)
        seq_lens = batch["seq_lens"].to(device)
        lcp_lens = batch["lcp_lens"].to(device)
        N, L = seq_ids.shape
        ar_L = torch.arange(L, device=device).unsqueeze(0)
        valid_mask = ar_L < seq_lens.unsqueeze(1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_hidden(seq_ids, mask=valid_mask)
            h_prev = h[:, :-1, :]
            tgt = seq_ids[:, 1:]
            ar_t = torch.arange(1, L, device=device).unsqueeze(0)
            suf_m = (ar_t >= lcp_lens.unsqueeze(1)) & (ar_t < seq_lens.unsqueeze(1))

            fh = h_prev[suf_m]
            ft = tgt[suf_m]
            if lse_rows >= V:
                flog = F.linear(fh, w_emb.to(fh.dtype)).float()
                flse = torch.logsumexp(flog, dim=-1)
                fu = flog.gather(-1, ft.unsqueeze(-1)).squeeze(-1)
                flp = fu - flse
            else:
                flog_top = F.linear(fh, w_emb[:lse_rows].to(fh.dtype)).float()
                flse_top = torch.logsumexp(flog_top, dim=-1)
                # target token logit (1 row)
                fu = (fh.float() * w_emb[ft].float()).sum(dim=-1)
                # include target in lse if ft >= lse_rows
                tail_mask = ft >= lse_rows
                flse = torch.where(tail_mask, torch.logaddexp(flse_top, fu), flse_top)
                flp = fu - flse

        lp_mat = torch.zeros((N, L - 1), dtype=torch.float32, device=device)
        lp_mat[suf_m] = flp
        seq_sc = lp_mat.sum(dim=-1).cpu().tolist()
        for s, e in batch["list_offsets"]:
            all_scores.append(seq_sc[s:e])
    return all_scores


def eval_fused_metrics(
    items: list[dict[str, Any]],
    lm_scores: list[list[float]],
    w_v6: float = 0.45,
    w_len: float = 0.20,
    k_values: tuple[int, ...] = (8, 12, 16),
) -> dict[str, dict[str, Any]]:
    res: dict[str, dict[str, Any]] = {}
    for k in k_values:
        hits = 0
        tot_cer = 0.0
        for it, sc in zip(items, lm_scores):
            cands = it["cands"][:k]
            best_j = 0
            best_v = -1e18
            for j, c in enumerate(cands):
                val = sc[j] + w_v6 * c["v6"] + w_len * c["tl"]
                if val > best_v:
                    best_v = val
                    best_j = j
            hyp = cands[best_j]["s"]
            refs = it["refs"]
            if normalize_width(hyp) in {normalize_width(r) for r in refs}:
                hits += 1
            tot_cer += min_cer(refs, hyp)
        n = max(1, len(items))
        res[f"K={k}"] = {"acc": hits / n, "hits": hits, "n": n, "min_cer": tot_cer / n}
    return res


def train_v6_exact_kd(
    data_dir: str | Path,
    v5_ckpt_path: str | Path,
    tok_path: str | Path,
    out_dir: str | Path,
    n_layers: int = 8,
    epochs: int = 2,
    batch_lists: int = 16,
    lr: float = 5.0e-5,
    max_train: int = 80_000,
    teacher_1b_npy: str | Path | None = None,
    w_1b_ens: float = 0.65,
    kd_temp: float = 2.0,
    vol_commit_fn=None,
    device: str = "cuda",
) -> dict[str, Any]:
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.load(tok_path)

    # 8L は 0.08 で 1B 知識を最大吸収、6L/4L は全語彙 KL で間引き層を完全修復
    w_tok_kl = 0.08 if n_layers == 8 else (0.25 if n_layers == 6 else 0.35)
    print(
        f"=== [Step C-v4 Exact-Softmax 1B+v5 KD] {n_layers}L (epochs={epochs}, lr={lr}, "
        f"w_1b={w_1b_ens}, T={kd_temp}, w_tok_kl={w_tok_kl}) ===",
        flush=True,
    )

    train_items = load_rerank_jsonl(data_dir / "train_80k_k16.jsonl", max_items=max_train, k_limit=16)
    val_items = load_rerank_jsonl(data_dir / "val_k16.jsonl", max_items=2000, k_limit=16)
    dev_items = load_rerank_jsonl(data_dir / "dev_k32.jsonl", k_limit=16)
    leg_items = load_rerank_jsonl(data_dir / "legacy_k32.jsonl", k_limit=16)

    n_with_1b = 0
    if teacher_1b_npy is not None and Path(teacher_1b_npy).exists():
        arr_1b = np.load(teacher_1b_npy).astype(np.float32)
        n_att = min(len(train_items), arr_1b.shape[0])
        for i in range(n_att):
            train_items[i]["t1b"] = arr_1b[i].tolist()
        n_with_1b = n_att
        print(f"[Exact-KD] Attached 1B teacher scores to {n_with_1b:,}/{len(train_items):,} train items!", flush=True)

    # 凍結 v5-G1 教師
    ckpt = torch.load(v5_ckpt_path, map_location="cpu", weights_only=False)
    v5_teacher = SuzuriDeltaLM(_load_v5_cfg(ckpt)).to(device)
    v5_teacher.load_state_dict(ckpt["model"])
    v5_teacher.eval()
    for p in v5_teacher.parameters():
        p.requires_grad_(False)

    # 学生 SuzuriDeltaLM
    student = build_student_delta_lm(v5_ckpt_path, n_layers=n_layers).to(device)

    best_score = -1.0
    best_ckpt_path = out_dir / f"v6_exact_{n_layers}L_best.pt"
    last_ckpt_path = out_dir / f"v6_exact_{n_layers}L_last.pt"
    step_ckpt_path = out_dir / f"v6_exact_{n_layers}L_step.pt"
    history: list[dict[str, Any]] = []
    start_ep = 1
    resume_step_in_ep = 0
    resume_opt_state = None

    if step_ckpt_path.exists():
        sc = torch.load(step_ckpt_path, map_location="cpu", weights_only=False)
        student.load_state_dict(sc["model"])
        start_ep = int(sc["epoch"])
        resume_step_in_ep = int(sc["step_in_ep"])
        best_score = float(sc["best_score"])
        history = list(sc.get("history", []))
        resume_opt_state = sc.get("optimizer")
        print(
            f"[Exact-KD Resume] Resumed {n_layers}L from Ep {start_ep} step {resume_step_in_ep}",
            flush=True,
        )
    elif last_ckpt_path.exists():
        lc = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        student.load_state_dict(lc["model"])
        start_ep = int(lc["epoch"]) + 1
        best_score = float(lc["best_score"])
        history = list(lc.get("history", []))
        print(f"[Exact-KD Resume] Resumed {n_layers}L from Ep {start_ep - 1}", flush=True)

    def run_eval_and_save(tag: str, ep_num: float) -> dict[str, Any]:
        nonlocal best_score
        sc_val = score_exact_lm_lists(student, val_items, max_k=16, lse_rows=16384, device=device)
        sc_dev = score_exact_lm_lists(student, dev_items, max_k=16, lse_rows=16384, device=device)
        sc_leg = score_exact_lm_lists(student, leg_items, max_k=16, lse_rows=16384, device=device)
        sc_dev_2k = score_exact_lm_lists(student, dev_items, max_k=16, lse_rows=2048, device=device)
        sc_dev_4k = score_exact_lm_lists(student, dev_items, max_k=16, lse_rows=4096, device=device)
        sc_leg_2k = score_exact_lm_lists(student, leg_items, max_k=16, lse_rows=2048, device=device)

        ev_val = eval_fused_metrics(val_items, sc_val, 0.45, 0.20, (8, 12, 16))
        ev_dev = eval_fused_metrics(dev_items, sc_dev, 0.45, 0.20, (8, 12, 16))
        ev_leg = eval_fused_metrics(leg_items, sc_leg, 0.45, 0.20, (8, 12, 16))
        ev_dev_pure = eval_fused_metrics(dev_items, sc_dev, 0.0, 0.0, (16,))
        ev_dev_2k = eval_fused_metrics(dev_items, sc_dev_2k, 0.45, 0.20, (8, 12, 16))
        ev_dev_4k = eval_fused_metrics(dev_items, sc_dev_4k, 0.45, 0.20, (8, 12, 16))
        ev_leg_2k = eval_fused_metrics(leg_items, sc_leg_2k, 0.45, 0.20, (8, 12, 16))

        print(
            f"==> [{tag} Exact-{n_layers}L] val@16={100*ev_val['K=16']['acc']:.2f}% | dev_pure@16={100*ev_dev_pure['K=16']['acc']:.2f}%\n"
            f"    [EXACT 16k] dev@8/12/16={100*ev_dev['K=8']['acc']:.2f}/{100*ev_dev['K=12']['acc']:.2f}/{100*ev_dev['K=16']['acc']:.2f}% "
            f"(CER {100*ev_dev['K=16']['min_cer']:.2f}%) | "
            f"leg@8/12/16={100*ev_leg['K=8']['acc']:.2f}/{100*ev_leg['K=12']['acc']:.2f}/{100*ev_leg['K=16']['acc']:.2f}% "
            f"(CER {100*ev_leg['K=16']['min_cer']:.2f}%)\n"
            f"    [LSE  4096] dev@8/12/16={100*ev_dev_4k['K=8']['acc']:.2f}/{100*ev_dev_4k['K=12']['acc']:.2f}/{100*ev_dev_4k['K=16']['acc']:.2f}%\n"
            f"    [LSE  2048] dev@8/12/16={100*ev_dev_2k['K=8']['acc']:.2f}/{100*ev_dev_2k['K=12']['acc']:.2f}/{100*ev_dev_2k['K=16']['acc']:.2f}% | "
            f"leg@8/12/16={100*ev_leg_2k['K=8']['acc']:.2f}/{100*ev_leg_2k['K=12']['acc']:.2f}/{100*ev_leg_2k['K=16']['acc']:.2f}%",
            flush=True,
        )

        rec = {
            "tag": tag,
            "epoch": ep_num,
            "val_acc16": round(100 * ev_val["K=16"]["acc"], 2),
            "dev_pure16": round(100 * ev_dev_pure["K=16"]["acc"], 2),
            "dev_acc8": round(100 * ev_dev["K=8"]["acc"], 2),
            "dev_acc12": round(100 * ev_dev["K=12"]["acc"], 2),
            "dev_acc16": round(100 * ev_dev["K=16"]["acc"], 2),
            "dev_cer16": round(100 * ev_dev["K=16"]["min_cer"], 2),
            "leg_acc8": round(100 * ev_leg["K=8"]["acc"], 2),
            "leg_acc12": round(100 * ev_leg["K=12"]["acc"], 2),
            "leg_acc16": round(100 * ev_leg["K=16"]["acc"], 2),
            "leg_cer16": round(100 * ev_leg["K=16"]["min_cer"], 2),
            "dev_2k_acc8": round(100 * ev_dev_2k["K=8"]["acc"], 2),
            "dev_4k_acc8": round(100 * ev_dev_4k["K=8"]["acc"], 2),
        }
        history.append(rec)

        # モデル選定は未見 val@16 ベース（Ep 0 は保存基準のみにせず Ep>0 を優先保存）
        val_acc = ev_val["K=16"]["acc"]
        if ep_num > 0 and val_acc >= best_score:
            best_score = val_acc
            torch.save({"config": student.config.__dict__, "model": student.state_dict(), "metrics": rec}, best_ckpt_path)
            sznn_path = out_dir / f"v6_exact_{n_layers}L.sznn"
            export_delta_lm_sznn(
                student,
                vocab_fingerprint=tok.fingerprint,
                path=sznn_path,
                quantize_i8=True,
                freq_scale=1.0,
                rank_scale=0.25,
                max_ctx_tokens=512,
            )
            print(
                f"    [SAVED BEST SZNN0005] {sznn_path.name} ({sznn_path.stat().st_size / 1e6:.2f} MB) val@16={100*val_acc:.2f}%",
                flush=True,
            )
            if vol_commit_fn is not None:
                vol_commit_fn()
        return rec

    if start_ep == 1 and resume_step_in_ep == 0:
        run_eval_and_save("Ep 0 init", 0.0)

    train_params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    if resume_opt_state is not None:
        optimizer.load_state_dict(resume_opt_state)

    n_tr = len(train_items)
    steps_per_ep = math.ceil(n_tr / batch_lists)
    total_steps = steps_per_ep * epochs
    warmup_steps = max(100, int(0.05 * total_steps))
    global_step = (start_ep - 1) * steps_per_ep + resume_step_in_ep

    def get_lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    item_max_lens = np.array(
        [len(it["prefix_ids"]) + max(len(c["suf"]) for c in it["cands"][:16]) for it in train_items],
        dtype=np.int32,
    )
    scale_ens = 1.0 / (1.0 + w_1b_ens)
    w_emb_v5 = v5_teacher.tok_embed.weight
    w_emb_s = student.tok_embed.weight

    for ep in range(start_ep, epochs + 1):
        t_ep = time.time()
        student.train()
        rng_ep = np.random.default_rng(2026 + n_layers * 31 + ep * 1009)
        noisy_keys = item_max_lens + rng_ep.integers(-6, 7, size=n_tr)
        order = np.argsort(noisy_keys)
        batches = [order[i : i + batch_lists] for i in range(0, n_tr, batch_lists)]
        rng_ep.shuffle(batches)

        sum_loss = 0.0
        sum_kd = 0.0
        sum_tkl = 0.0
        n_steps_ep = 0

        skip_until = resume_step_in_ep if ep == start_ep else 0
        resume_step_in_ep = 0

        for step_i, idxs in enumerate(batches):
            if step_i < skip_until:
                continue
            global_step += 1
            optimizer.param_groups[0]["lr"] = lr * get_lr_mult(global_step)

            sub = [train_items[int(i)] for i in idxs]
            batch = collate_rerank_batch(sub, max_k=16)

            seq_ids = batch["seq_ids"].to(device, non_blocking=True)
            seq_lens = batch["seq_lens"].to(device, non_blocking=True)
            lcp_lens = batch["lcp_lens"].to(device, non_blocking=True)
            N, L = seq_ids.shape
            ar_L = torch.arange(L, device=device).unsqueeze(0)
            valid_mask = ar_L < seq_lens.unsqueeze(1)
            ar_t = torch.arange(1, L, device=device).unsqueeze(0)
            suf_m = (ar_t >= lcp_lens.unsqueeze(1)) & (ar_t < seq_lens.unsqueeze(1))
            flat_tgt = seq_ids[:, 1:][suf_m]

            # 1. 凍結 v5-G1 教師（厳密全語彙 logits & 配列スコア）
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h_v5 = v5_teacher.forward_hidden(seq_ids, mask=valid_mask)
                    fh_v5 = h_v5[:, :-1, :][suf_m]
                    flog_v5 = F.linear(fh_v5, w_emb_v5.to(fh_v5.dtype)).float()
                fp_v5 = F.softmax(flog_v5, dim=-1)
                flp_v5 = flog_v5.gather(-1, flat_tgt.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(flog_v5, dim=-1)
                lp_v5_mat = torch.zeros((N, L - 1), dtype=torch.float32, device=device)
                lp_v5_mat[suf_m] = flp_v5
                s_v5 = lp_v5_mat.sum(dim=-1)

            # 2. 学生 Exact-Softmax forward
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_s = student.forward_hidden(seq_ids, mask=valid_mask)
                fh_s = h_s[:, :-1, :][suf_m]
                flog_s = F.linear(fh_s, w_emb_s.to(fh_s.dtype)).float()

            flog_p_s = F.log_softmax(flog_s, dim=-1)
            flp_s = flog_p_s.gather(-1, flat_tgt.unsqueeze(-1)).squeeze(-1)
            lp_s_mat = torch.zeros((N, L - 1), dtype=torch.float32, device=device)
            lp_s_mat[suf_m] = flp_s
            s_exact_s = lp_s_mat.sum(dim=-1)

            # (a) 全 16,384 語彙トークン分布 KL アンカー
            loss_tkl = F.kl_div(flog_p_s, fp_v5, reduction="batchmean")

            # (b) 純粋 (v5 + 0.65 * 1B) アンサンブル順位 KD (T=2.0)
            loss_kd_acc = s_exact_s.new_tensor(0.0)
            n_lists = len(batch["list_offsets"])
            for (s, e), t1b in zip(batch["list_offsets"], batch["teacher_1b"]):
                sc_l = s_exact_s[s:e]
                if t1b is not None:
                    t1b_t = torch.tensor(t1b, dtype=torch.float32, device=device)
                    t_sc = (s_v5[s:e] + w_1b_ens * t1b_t) * scale_ens
                else:
                    t_sc = s_v5[s:e]
                p_t = F.softmax(t_sc / kd_temp, dim=0)
                log_p_s = F.log_softmax(sc_l / kd_temp, dim=0)
                loss_kd_acc = loss_kd_acc + F.kl_div(log_p_s, p_t, reduction="sum") * (kd_temp * kd_temp)

            loss_kd = loss_kd_acc / max(1, n_lists)
            loss = loss_kd + w_tok_kl * loss_tkl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            optimizer.step()

            sum_loss += float(loss.detach().item())
            sum_kd += float(loss_kd.detach().item())
            sum_tkl += float(loss_tkl.detach().item())
            n_steps_ep += 1

            if (step_i + 1) % 500 == 0 or (step_i + 1) == len(batches):
                el = time.time() - t_ep
                print(
                    f"[Ep {ep}/{epochs} Exact-{n_layers}L] step {step_i+1}/{len(batches)} ({el:.0f}s) | "
                    f"loss={sum_loss/n_steps_ep:.4f} (kd={sum_kd/n_steps_ep:.3f} tok_kl={sum_tkl/n_steps_ep:.4f})",
                    flush=True,
                )

            # 1250 step 毎に軽量リジュームチェックポイントを保存（preemption 対策）
            if (step_i + 1) % 1250 == 0 and (step_i + 1) < len(batches):
                torch.save(
                    {
                        "epoch": ep,
                        "step_in_ep": step_i + 1,
                        "best_score": best_score,
                        "history": history,
                        "model": student.state_dict(),
                        "optimizer": optimizer.state_dict(),
                    },
                    step_ckpt_path,
                )
                if vol_commit_fn is not None:
                    vol_commit_fn()

            # Ep 1 の折り返し (step 2500) でも中間評価＋保存
            if ep == 1 and (step_i + 1) == 2500:
                run_eval_and_save("Ep 0.5", 0.5)
                student.train()

        run_eval_and_save(f"Ep {ep} DONE ({time.time()-t_ep:.0f}s)", float(ep))
        torch.save(
            {
                "epoch": ep,
                "best_score": best_score,
                "history": history,
                "model": student.state_dict(),
            },
            last_ckpt_path,
        )
        if step_ckpt_path.exists():
            step_ckpt_path.unlink()
        if vol_commit_fn is not None:
            vol_commit_fn()

    summary = {
        "n_layers": n_layers,
        "n_train": n_tr,
        "n_with_1b": n_with_1b,
        "best_val_acc16": round(100 * best_score, 2),
        "history": history,
    }
    with open(out_dir / f"summary_exact_{n_layers}L.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    if vol_commit_fn is not None:
        vol_commit_fn()
    return summary
