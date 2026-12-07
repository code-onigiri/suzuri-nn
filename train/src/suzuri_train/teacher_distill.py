"""`sbintuitions/sarashina2.2-1b` (MIT License) による高速バッチ 2-View LCP KV-cache 蒸留スコアラー。

高速化 & 厳密性設計:
- 長さソート + 左パディングによるマルチサンプル・バッチ prefill（16 ビュー同時）＋
  `index_select` KV キャッシュ共有バッチ・サフィックス採点（128 候補同時）で GPU 稼働率を大幅向上。
- 境界トークン結合バグを防ぐため、候補ごとに全文 `prefix + surface + right_head` をトークナイズ後に
  最長共通接頭辞 (LCP) を抽出、長さ正規化なしの厳密 `sum log P` を算出。
- 初回バッチでバッチ LCP KV キャッシュ版 vs 素朴単独フォワード版の厳密一致アサーションを実行し、
  さらに val 上の教師 Top-1 / Top-3 / MRR を自動ゲート検証する。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import torch
import torch.nn.functional as F

DEFAULT_TEACHER_MODEL = "sbintuitions/sarashina2.2-1b"
_SENTENCE_END = set("。！？\n")


def extract_right_head(local_right: str, max_chars: int = 8) -> str:
    if not local_right:
        return ""
    out: list[str] = []
    for ch in local_right[:max_chars]:
        out.append(ch)
        if ch in _SENTENCE_END:
            break
    return "".join(out)


def _build_global_snippet(global_chunks: list[str], max_chars: int) -> str:
    if not global_chunks or max_chars <= 0:
        return ""
    parts: list[str] = []
    cur = 0
    for ch in global_chunks:
        if not ch:
            continue
        take = ch[: max_chars - cur]
        parts.append(take)
        cur += len(take)
        if cur >= max_chars:
            break
    return " ".join(parts).strip()


def build_teacher_views(sample: dict) -> tuple[tuple[str, str], tuple[str, str]]:
    """学生の 2-View と整合する `(ime_view, full_view)` を決定論的に構成する。"""
    local_left = sample.get("local_left", "") or ""
    local_right = sample.get("local_right", "") or ""
    g_chunks = sample.get("global", []) or []

    # IME view: 右文脈なし・直前最大 24 字（+ 広域トピックスニペット 80 字）
    g_ime = _build_global_snippet(g_chunks, 80)
    l_ime = local_left[-24:]
    if g_ime and l_ime:
        prefix_ime = f"{g_ime}\n{l_ime}"
    else:
        prefix_ime = l_ime or g_ime
    ime_view = (prefix_ime, "")

    # Full view: 広域 120 字 + 左最大 64 字 + 共有右文脈ヘッド（最大 8 字 / 句点止め）
    g_full = _build_global_snippet(g_chunks, 120)
    l_full = local_left[-64:]
    if g_full and l_full:
        prefix_full = f"{g_full}\n{l_full}"
    else:
        prefix_full = l_full or g_full
    right_full = extract_right_head(local_right, max_chars=8)
    full_view = (prefix_full, right_full)

    return ime_view, full_view


def _index_select_past_kv(past_kv, row_indices: torch.Tensor):
    from transformers.cache_utils import DynamicCache

    if hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
        new_cache = DynamicCache()
        for layer_idx, (k, v) in enumerate(zip(past_kv.key_cache, past_kv.value_cache)):
            new_cache.update(
                k.index_select(0, row_indices),
                v.index_select(0, row_indices),
                layer_idx,
            )
        return new_cache
    if hasattr(past_kv, "layers"):
        new_cache = DynamicCache()
        for layer_idx, layer in enumerate(past_kv.layers):
            new_cache.update(
                layer.keys.index_select(0, row_indices),
                layer.values.index_select(0, row_indices),
                layer_idx,
            )
        return new_cache
    return tuple(
        (k.index_select(0, row_indices), v.index_select(0, row_indices))
        for k, v in past_kv
    )


@torch.inference_mode()
def _score_sequences_naive(
    model,
    seqs: list[list[int]],
    pad_id: int,
    device: str,
    start_pos: int = 1,
) -> list[float]:
    k = len(seqs)
    max_len = max(len(s) for s in seqs)
    if max_len < 2:
        return [0.0] * k

    inp = torch.full((k, max_len), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((k, max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        attn[i, : len(s)] = 1

    out = model(input_ids=inp, attention_mask=attn, use_cache=False)
    log_probs = F.log_softmax(out.logits[:, :-1, :].float(), dim=-1)
    targets = inp[:, 1:]
    gathered = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    valid = attn[:, 1:].float()
    if start_pos > 1:
        valid[:, : start_pos - 1] = 0.0
    totals = (gathered * valid).sum(dim=-1)
    return [float(x) for x in totals.cpu().tolist()]


@torch.inference_mode()
def score_views_batched_lcp(
    model,
    tokenizer,
    views: list[tuple[str, str, list[str]]],
    device: str,
    prefill_batch_size: int = 16,
    suf_batch_size: int = 128,
    verify_first_n: int = 0,
) -> list[list[float]]:
    """複数ビュー `(prefix, right, surfaces)` を長さソート + 左パディング LCP バッチで高速採点する。"""
    n_views = len(views)
    if n_views == 0:
        return []

    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else (tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
    )

    # 1. マクロバッチ全体を 1 回で高速 Rust トークナイズ
    flat_texts: list[str] = []
    offsets: list[tuple[int, int]] = []
    for prefix, right, surfaces in views:
        s_idx = len(flat_texts)
        for surf in surfaces:
            flat_texts.append(f"{prefix}{surf}{right}")
        offsets.append((s_idx, len(flat_texts)))

    all_seqs: list[list[int]] = tokenizer(flat_texts, add_special_tokens=True)["input_ids"]
    view_seqs: list[list[list[int]]] = [all_seqs[s:e] for s, e in offsets]

    results: list[list[float]] = [[] for _ in range(n_views)]
    normal_items: list[tuple[int, int]] = []  # (lcp_len, view_idx)

    for v_idx, seqs in enumerate(view_seqs):
        if not seqs:
            continue
        min_len = min(len(s) for s in seqs)
        if min_len < 2:
            results[v_idx] = _score_sequences_naive(model, seqs, pad_id, device)
            continue
        max_lcp = min_len - 1
        lcp_len = 0
        while lcp_len < max_lcp:
            t0 = seqs[0][lcp_len]
            if all(s[lcp_len] == t0 for s in seqs[1:]):
                lcp_len += 1
            else:
                break
        if lcp_len == 0:
            results[v_idx] = _score_sequences_naive(model, seqs, pad_id, device)
        else:
            normal_items.append((lcp_len, v_idx))

    # 2. lcp_len でソートして左パディング無駄を最小化
    normal_items.sort(key=lambda x: x[0])
    verified_cnt = 0

    for start in range(0, len(normal_items), prefill_batch_size):
        group = normal_items[start : start + prefill_batch_size]
        bsz = len(group)
        max_p = max(lp for lp, _ in group)

        pref_ids_cpu = torch.full((bsz, max_p), pad_id, dtype=torch.long)
        pref_mask_cpu = torch.zeros((bsz, max_p), dtype=torch.long)
        first_b_list: list[int] = []
        first_tok_list: list[int] = []
        first_slices: list[tuple[int, int, int]] = []  # (v_idx, offset, count)
        rem_items: list[tuple[int, int, int, list[int], list[int], int]] = []

        for b_i, (lp, v_idx) in enumerate(group):
            pad_left = max_p - lp
            pref_ids_cpu[b_i, pad_left:] = torch.tensor(view_seqs[v_idx][0][:lp], dtype=torch.long)
            pref_mask_cpu[b_i, pad_left:] = 1
            seqs = view_seqs[v_idx]
            off = len(first_tok_list)
            for k_i, s in enumerate(seqs):
                first_b_list.append(b_i)
                first_tok_list.append(s[lp])
                if len(s) - lp > 1:
                    rem_items.append((b_i, v_idx, k_i, s[lp:-1], s[lp + 1 :], lp))
            first_slices.append((v_idx, off, len(seqs)))

        pref_ids = pref_ids_cpu.to(device, non_blocking=True)
        pref_mask = pref_mask_cpu.to(device, non_blocking=True)
        pref_pos = (pref_mask.cumsum(dim=-1) - 1).clamp_min(0)

        # logits_to_keep=1 で 102,400 語彙 lm_head 射影を末尾 1 トークンのみに削減
        try:
            p_out = model(
                input_ids=pref_ids,
                attention_mask=pref_mask,
                position_ids=pref_pos,
                use_cache=True,
                logits_to_keep=1,
            )
        except TypeError:
            p_out = model(
                input_ids=pref_ids,
                attention_mask=pref_mask,
                position_ids=pref_pos,
                use_cache=True,
            )

        # GPU 上で target_logit - logsumexp を直接 gather（全語彙の CPU コピーを完全排除）
        last_logits = p_out.logits[:, -1, :].float()  # [bsz, V]
        last_lse = torch.logsumexp(last_logits, dim=-1)  # [bsz]
        fb_t = torch.tensor(first_b_list, dtype=torch.long, device=device)
        ft_t = torch.tensor(first_tok_list, dtype=torch.long, device=device)
        first_scores_all = (last_logits[fb_t, ft_t] - last_lse[fb_t]).cpu().tolist()
        for v_idx, off, cnt in first_slices:
            results[v_idx] = [float(x) for x in first_scores_all[off : off + cnt]]

        # 残余サフィックスを suf_batch_size 単位でバッチ採点（有効位置のみ lm_head 射影）
        has_split_head = hasattr(model, "model") and hasattr(model, "lm_head")
        for r_start in range(0, len(rem_items), suf_batch_size):
            chunk = rem_items[r_start : r_start + suf_batch_size]
            r_len = len(chunk)
            max_m = max(len(it[3]) for it in chunk)

            row_src_cpu = torch.tensor([it[0] for it in chunk], dtype=torch.long)
            suf_in_cpu = torch.full((r_len, max_m), pad_id, dtype=torch.long)
            suf_pos_cpu = torch.zeros((r_len, max_m), dtype=torch.long)
            suf_mask_cpu = torch.zeros((r_len, max_m), dtype=torch.long)
            valid_rows: list[int] = []
            valid_cols: list[int] = []
            valid_tgts: list[int] = []

            for r_i, (_b_i, _v_idx, _k_i, inp, tgt, lp) in enumerate(chunk):
                m_len = len(inp)
                suf_in_cpu[r_i, :m_len] = torch.tensor(inp, dtype=torch.long)
                suf_pos_cpu[r_i, :m_len] = torch.arange(lp, lp + m_len, dtype=torch.long)
                suf_mask_cpu[r_i, :m_len] = 1
                for c_j, t_id in enumerate(tgt):
                    valid_rows.append(r_i)
                    valid_cols.append(c_j)
                    valid_tgts.append(t_id)

            row_src = row_src_cpu.to(device, non_blocking=True)
            suf_in = suf_in_cpu.to(device, non_blocking=True)
            suf_pos = suf_pos_cpu.to(device, non_blocking=True)
            attn_mask = torch.cat(
                [pref_mask.index_select(0, row_src), suf_mask_cpu.to(device, non_blocking=True)],
                dim=1,
            )
            vr_t = torch.tensor(valid_rows, dtype=torch.long, device=device)
            vc_t = torch.tensor(valid_cols, dtype=torch.long, device=device)
            vt_t = torch.tensor(valid_tgts, dtype=torch.long, device=device)

            gathered_kv = _index_select_past_kv(p_out.past_key_values, row_src)
            cache_pos = torch.arange(max_p, max_p + max_m, dtype=torch.long, device=device)
            if has_split_head:
                base_out = model.model(
                    input_ids=suf_in,
                    attention_mask=attn_mask,
                    position_ids=suf_pos,
                    past_key_values=gathered_kv,
                    cache_position=cache_pos,
                    use_cache=False,
                )
                valid_h = base_out.last_hidden_state[vr_t, vc_t]  # [N_valid, H]
                v_logits = model.lm_head(valid_h).float()  # [N_valid, V]
            else:
                s_out = model(
                    input_ids=suf_in,
                    attention_mask=attn_mask,
                    position_ids=suf_pos,
                    past_key_values=gathered_kv,
                    cache_position=cache_pos,
                    use_cache=False,
                )
                v_logits = s_out.logits[vr_t, vc_t].float()

            v_lp = v_logits.gather(-1, vt_t.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(
                v_logits, dim=-1
            )
            row_totals = torch.zeros((r_len,), dtype=torch.float32, device=device)
            row_totals.index_add_(0, vr_t, v_lp)
            s_totals = row_totals.cpu().tolist()
            for r_i, (_b_i, v_idx, k_i, *_rest) in enumerate(chunk):
                results[v_idx][k_i] += float(s_totals[r_i])

        # 初回バッチパリティ検証（左パディング・RoPE position_ids・KV cache 展開の完全性確認）
        if verified_cnt < verify_first_n:
            for lp, v_idx in group:
                if verified_cnt >= verify_first_n:
                    break
                seqs = view_seqs[v_idx]
                naive = _score_sequences_naive(model, seqs, pad_id, device, start_pos=lp)
                batched = results[v_idx]
                max_err = max(abs(a - b) for a, b in zip(batched, naive))
                top_b = max(range(len(batched)), key=lambda i: batched[i])
                top_n = max(range(len(naive)), key=lambda i: naive[i])
                print(
                    f"[distill] Batched LCP parity #{verified_cnt + 1}: lcp={lp}, max_p={max_p}, "
                    f"k={len(seqs)}, max_abs_err={max_err:.5f}, top1_match={top_b == top_n}",
                    flush=True,
                )
                if max_err > 0.50:
                    raise RuntimeError(
                        f"Batched LCP parity check FAILED: max_abs_err={max_err:.5f} > 0.50 "
                        f"(batched={batched[:4]}, naive={naive[:4]})"
                    )
                verified_cnt += 1

    return results


def _rank_of_target(scores: list[float], target: int) -> int:
    t_val = scores[target]
    return 1 + sum(1 for i, v in enumerate(scores) if i != target and v > t_val)


def distill_dataset_jsonl(
    in_jsonl: str | Path,
    out_jsonl: str | Path,
    teacher_model_name: str = DEFAULT_TEACHER_MODEL,
    min_teacher_val_top1: float = 0.55,
    max_samples: int | None = None,
    chunk_samples: int = 128,
    prefill_batch_size: int = 32,
    suf_batch_size: int = 256,
    resume: bool = True,
    on_checkpoint=None,
    commit_every: int = 25_000,
) -> Path:
    """v3 JSONL の全サンプルへ `teacher_ime` / `teacher_full` ロジットをバッチ高速付与する。"""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if (device == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float32
    )
    print(
        f"[distill] loading teacher={teacher_model_name} on {device} (dtype={dtype}, "
        f"chunk={chunk_samples}, prefill_bs={prefill_batch_size}, suf_bs={suf_batch_size})",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(teacher_model_name, use_fast=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            teacher_model_name,
            dtype=dtype,
        ).to(device)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            teacher_model_name,
            torch_dtype=dtype,
        ).to(device)
    model.eval()

    in_path = Path(in_jsonl)
    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    already_done = 0
    resume_after_idx = -1
    if resume and out_path.exists():
        # 中断時に末尾行が途中切れになっていれば安全に切り詰め、入力行 ID (`_src_idx`) で厳密再開
        valid_end_offset = 0
        with open(out_path, "rb") as ef:
            while True:
                line_bytes = ef.readline()
                if not line_bytes:
                    break
                if not line_bytes.endswith(b"\n"):
                    break
                try:
                    parsed = json.loads(line_bytes.decode("utf-8"))
                except Exception:
                    break
                already_done += 1
                if isinstance(parsed, dict) and "_src_idx" in parsed:
                    resume_after_idx = max(resume_after_idx, int(parsed["_src_idx"]))
                else:
                    resume_after_idx = max(resume_after_idx, already_done - 1)
                valid_end_offset = ef.tell()
        file_size = out_path.stat().st_size
        if valid_end_offset < file_size:
            print(
                f"[distill] truncating incomplete tail ({file_size - valid_end_offset} bytes)",
                flush=True,
            )
            with open(out_path, "r+b") as tf:
                tf.truncate(valid_end_offset)
        if already_done > 0:
            print(
                f"[distill] resuming from {already_done:,} valid lines (skip input <= {resume_after_idx:,})",
                flush=True,
            )

    mode = "a" if (resume and already_done > 0) else "w"
    processed = already_done
    newly_done = 0
    t0 = time.perf_counter()
    verified_batch = False
    last_log = 0
    last_commit = 0

    val_n = 0
    val_ime_t1, val_ime_t3, val_ime_mrr = 0, 0, 0.0
    val_full_t1, val_full_t3, val_full_mrr = 0, 0, 0.0
    train_n = 0
    train_ime_t1, train_ime_t3 = 0, 0

    def _flush_chunk(buf: list[dict], wf) -> None:
        nonlocal processed, newly_done, verified_batch, last_log, last_commit
        nonlocal val_n, val_ime_t1, val_ime_t3, val_ime_mrr
        nonlocal val_full_t1, val_full_t3, val_full_mrr
        nonlocal train_n, train_ime_t1, train_ime_t3

        if not buf:
            return
        views: list[tuple[str, str, list[str]]] = []
        view_map: list[tuple[int, int]] = []  # (ime_view_idx, full_view_idx)
        for obj in buf:
            surfaces = [c[0] for c in obj["cands"]]
            (p_ime, r_ime), (p_full, r_full) = build_teacher_views(obj)
            i_idx = len(views)
            views.append((p_ime, r_ime, surfaces))
            if p_full == p_ime and r_full == r_ime:
                f_idx = i_idx
            else:
                f_idx = len(views)
                views.append((p_full, r_full, surfaces))
            view_map.append((i_idx, f_idx))

        all_scores = score_views_batched_lcp(
            model,
            tokenizer,
            views,
            device=device,
            prefill_batch_size=prefill_batch_size,
            suf_batch_size=suf_batch_size,
            verify_first_n=0 if verified_batch else 4,
        )
        verified_batch = True

        for obj, (i_idx, f_idx) in zip(buf, view_map):
            s_ime = all_scores[i_idx]
            s_full = all_scores[f_idx]
            m_ime = max(s_ime)
            m_full = max(s_full)
            obj["teacher_ime"] = [round(x - m_ime, 3) for x in s_ime]
            obj["teacher_full"] = [round(x - m_full, 3) for x in s_full]

            target = int(obj["target"])
            r_i = _rank_of_target(s_ime, target)
            r_f = _rank_of_target(s_full, target)
            if obj.get("split") == "val":
                val_n += 1
                if r_i == 1:
                    val_ime_t1 += 1
                if r_i <= 3:
                    val_ime_t3 += 1
                val_ime_mrr += 1.0 / r_i
                if r_f == 1:
                    val_full_t1 += 1
                if r_f <= 3:
                    val_full_t3 += 1
                val_full_mrr += 1.0 / r_f
            else:
                train_n += 1
                if r_i == 1:
                    train_ime_t1 += 1
                if r_i <= 3:
                    train_ime_t3 += 1

            wf.write(json.dumps(obj, ensure_ascii=False) + "\n")
            processed += 1
            newly_done += 1

        if newly_done - last_log >= 2000:
            wf.flush()
            last_log = newly_done
            elapsed = time.perf_counter() - t0
            rate = newly_done / max(elapsed, 1e-6)
            v_str = (
                f"val_ime={val_ime_t1 / val_n:.3f}(t3={val_ime_t3 / val_n:.3f}) "
                f"val_full={val_full_t1 / val_n:.3f}"
                if val_n > 0
                else "val=0"
            )
            print(
                f"[distill] done={processed:,} (+{newly_done:,}, {rate:.1f} sample/s) | {v_str}",
                flush=True,
            )
        if on_checkpoint is not None and (newly_done - last_commit) >= commit_every:
            wf.flush()
            last_commit = newly_done
            on_checkpoint()

    buf: list[dict] = []
    with open(in_path, "r", encoding="utf-8") as rf, open(out_path, mode, encoding="utf-8") as wf:
        for line_idx, line in enumerate(rf):
            if max_samples is not None and line_idx >= max_samples:
                break
            if line_idx <= resume_after_idx:
                continue
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if len(obj.get("cands", [])) < 2:
                continue
            obj["_src_idx"] = line_idx
            buf.append(obj)
            if len(buf) >= chunk_samples:
                _flush_chunk(buf, wf)
                buf.clear()
        if buf:
            _flush_chunk(buf, wf)
            buf.clear()

    elapsed = time.perf_counter() - t0
    rate = newly_done / max(elapsed, 1e-6)
    print(
        f"[distill] finished {processed:,} samples (+{newly_done:,} in {elapsed / 60:.1f}m, {rate:.1f} sample/s) -> {out_path}",
        flush=True,
    )
    if val_n > 0:
        ime_t1 = val_ime_t1 / val_n
        ime_t3 = val_ime_t3 / val_n
        ime_mrr = val_ime_mrr / val_n
        full_t1 = val_full_t1 / val_n
        full_t3 = val_full_t3 / val_n
        full_mrr = val_full_mrr / val_n
        print(
            f"[distill] Teacher Val ({val_n:,} samples):\n"
            f"  IME  view: Top-1={ime_t1:.4f}, Top-3={ime_t3:.4f}, MRR={ime_mrr:.4f}\n"
            f"  Full view: Top-1={full_t1:.4f}, Top-3={full_t3:.4f}, MRR={full_mrr:.4f}",
            flush=True,
        )
        if ime_t1 < min_teacher_val_top1:
            raise RuntimeError(
                f"Teacher quality gate FAILED: val IME Top-1={ime_t1:.4f} < {min_teacher_val_top1:.4f}"
            )
    if train_n > 0:
        print(
            f"[distill] Teacher Train ({train_n:,}): IME Top-1={train_ime_t1 / train_n:.4f}, Top-3={train_ime_t3 / train_n:.4f}",
            flush=True,
        )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline batched sarashina2.2-1b KL distillation scorer")
    parser.add_argument("--in-jsonl", type=str, required=True)
    parser.add_argument("--out-jsonl", type=str, required=True)
    parser.add_argument("--teacher", type=str, default=DEFAULT_TEACHER_MODEL)
    parser.add_argument("--min-val-top1", type=float, default=0.55)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    distill_dataset_jsonl(
        in_jsonl=args.in_jsonl,
        out_jsonl=args.out_jsonl,
        teacher_model_name=args.teacher,
        min_teacher_val_top1=args.min_val_top1,
        max_samples=args.max_samples,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
