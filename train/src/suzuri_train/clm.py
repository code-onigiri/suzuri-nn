"""Full-scratch `SuzuriDeltaLM` (Gated DeltaNet + Causal Conv1d + SwiGLU + Weight-Tied LM Head).

Pure-Rust 推論 (`O(1)` 状態・KV キャッシュ不要) と 100% 同じ数式で、
`delta_wy(C=64)` により Modal L4 上で日本語 CLM（次トークン予測）事前学習を高速実行し、
低分散 20k ローカル dev / AJIMEE-Bench / Hydrogen 10k で厳密検証する。
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from multiprocessing import Pool
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import NORM_EPS, delta_wy, rms_norm
from .optim import HybridMuonAdamW
from .tokenizer import TOKEN_BOS, TOKEN_EOS, Tokenizer


@dataclass
class DeltaLMConfig:
    vocab_size: int = 16_384
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 12
    ffn_hidden: int = 1024
    conv_kernel: int = 4
    wy_chunk_size: int = 64

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads


class CausalDepthwiseConv1d(nn.Module):
    """厳密に因果的な Depthwise Conv1d (k=4)。Rust では 3 スロットリングで O(1) 完全一致。"""

    def __init__(self, channels: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            groups=channels,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = F.pad(x.transpose(1, 2), (self.kernel_size - 1, 0))
        return self.conv(xt).transpose(1, 2)


class CausalDeltaNetBlock(nn.Module):
    """Gated DeltaNet (Causal Conv1d on q/k/v + L2-norm + WY recurrence) + SwiGLU FFN。"""

    def __init__(self, cfg: DeltaLMConfig) -> None:
        super().__init__()
        d = cfg.d_model
        h = cfg.n_heads
        self.n_heads = h
        self.head_dim = cfg.head_dim
        self.wy_chunk_size = cfg.wy_chunk_size

        self.norm1 = nn.Parameter(torch.ones(d))
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.q_conv = CausalDepthwiseConv1d(d, cfg.conv_kernel)
        self.k_conv = CausalDepthwiseConv1d(d, cfg.conv_kernel)
        self.v_conv = CausalDepthwiseConv1d(d, cfg.conv_kernel)
        self.alpha_proj = nn.Linear(d, h, bias=True)
        self.beta_proj = nn.Linear(d, h, bias=True)
        self.gate_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

        self.norm2 = nn.Parameter(torch.ones(d))
        self.ffn_gate = nn.Linear(d, cfg.ffn_hidden, bias=False)
        self.ffn_up = nn.Linear(d, cfg.ffn_hidden, bias=False)
        self.ffn_down = nn.Linear(cfg.ffn_hidden, d, bias=False)

        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.constant_(self.beta_proj.bias, -1.0)
        res_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
        nn.init.normal_(self.o_proj.weight, std=res_std)
        nn.init.normal_(self.ffn_down.weight, std=res_std)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        h, hd = self.n_heads, self.head_dim
        xn = rms_norm(x, self.norm1)

        q = F.silu(self.q_conv(self.q_proj(xn))).view(b, t, h, hd)
        k = F.silu(self.k_conv(self.k_proj(xn))).view(b, t, h, hd)
        q = F.normalize(q, p=2, dim=-1, eps=NORM_EPS)
        k = F.normalize(k, p=2, dim=-1, eps=NORM_EPS)
        v = F.silu(self.v_conv(self.v_proj(xn))).view(b, t, h, hd)

        alpha_logits = self.alpha_proj(xn)
        beta = torch.sigmoid(self.beta_proj(xn))
        gate = F.silu(self.gate_proj(xn)).view(b, t, h, hd)

        y = delta_wy(q, k, v, alpha_logits, beta, gate, mask, C=self.wy_chunk_size)
        h1 = x + self.o_proj(y.reshape(b, t, d))

        h1n = rms_norm(h1, self.norm2)
        f_mid = F.silu(self.ffn_gate(h1n)) * self.ffn_up(h1n)
        return h1 + self.ffn_down(f_mid)


class SuzuriDeltaLM(nn.Module):
    """フルスクラッチ日本語 Gated DeltaNet 言語モデル（重み共有 LM Head）。"""

    def __init__(self, cfg: DeltaLMConfig) -> None:
        super().__init__()
        self.config = cfg
        self.tok_embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=0)
        nn.init.normal_(self.tok_embed.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.tok_embed.weight[0].zero_()

        self.layers = nn.ModuleList(
            [CausalDeltaNetBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.final_norm = nn.Parameter(torch.ones(cfg.d_model))

    def forward_hidden(
        self, input_ids: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        h = self.tok_embed(input_ids)
        for layer in self.layers:
            h = layer(h, mask=mask)
        return rms_norm(h, self.final_norm)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.forward_hidden(input_ids, mask=mask)
        logits = F.linear(h, self.tok_embed.weight)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=0,
            )
        return logits, loss


# ---------------------------------------------------------------------------
# 高速マルチプロセス CLM トークンシャード生成 (文書内容ハッシュによる厳密 train/val 分離)
# ---------------------------------------------------------------------------

_WORKER_TOK: Tokenizer | None = None


def _init_tok_worker(tok_path: str) -> None:
    global _WORKER_TOK
    _WORKER_TOK = Tokenizer.load(tok_path)


def _encode_doc_batch(texts: list[str]) -> list[int]:
    assert _WORKER_TOK is not None
    tok = _WORKER_TOK
    out: list[int] = []
    for txt in texts:
        ids = tok.encode(txt, max_tokens=8192)
        if len(ids) >= 16:
            out.append(TOKEN_BOS)
            out.extend(ids)
            out.append(TOKEN_EOS)
    return out


def _doc_is_val_hash(text: str, mod: int = 50) -> bool:
    h = hashlib.blake2b(text[:256].encode("utf-8", errors="ignore"), digest_size=8).digest()
    return int.from_bytes(h, "little") % mod == 0


def build_clm_token_shards(
    tok_path: str | Path,
    out_train_bin: str | Path,
    out_val_bin: str | Path,
    target_train_tokens: int = 120_000_000,
    target_val_tokens: int = 1_500_000,
    edu_ratio: float = 0.65,
    wiki_ratio: float = 0.30,
    aozora_ratio: float = 0.05,
    seed: int = 42,
    num_workers: int = 8,
) -> tuple[Path, Path]:
    """FineWeb2-Edu + Wikipedia + 青空文庫を `SZTK0003` でトークナイズし uint16 バイナリ保存。"""
    from datasets import load_dataset
    from .dataset_builder import _is_modern_aozora

    train_path = Path(out_train_bin)
    val_path = Path(out_val_bin)
    train_path.parent.mkdir(parents=True, exist_ok=True)

    ds_edu = iter(
        load_dataset(
            "hotchpotch/fineweb-2-edu-japanese",
            "sample_10BT",
            split="train",
            streaming=True,
        )
    )
    ds_wiki = iter(
        load_dataset(
            "wikimedia/wikipedia",
            "20231101.ja",
            split="train",
            streaming=True,
        )
    )
    ds_aozora = None
    if aozora_ratio > 0.0:
        try:
            ds_aozora = iter(
                load_dataset(
                    "globis-university/aozorabunko-clean",
                    split="train",
                    streaming=True,
                )
            )
        except Exception as exc:
            print(f"[clm-data] WARN: aozora unavailable ({exc})", flush=True)

    rng = random.Random(seed)
    edu_done = False
    wiki_done = False
    aozora_done = ds_aozora is None

    train_count = 0
    val_count = 0
    docs_seen = 0
    t0 = time.perf_counter()

    def _pull_batch(n_docs: int) -> tuple[list[str], list[str]]:
        nonlocal edu_done, wiki_done, aozora_done, docs_seen
        tr_texts: list[str] = []
        va_texts: list[str] = []
        while len(tr_texts) + len(va_texts) < n_docs and not (
            edu_done and wiki_done and aozora_done
        ):
            avail: list[tuple[str, float]] = []
            if not edu_done:
                avail.append(("edu", edu_ratio))
            if not wiki_done:
                avail.append(("wiki", wiki_ratio))
            if not aozora_done:
                avail.append(("aozora", aozora_ratio))
            tot = sum(w for _, w in avail)
            u = rng.random() * tot
            acc = 0.0
            src = avail[-1][0]
            for name, w in avail:
                acc += w
                if u <= acc:
                    src = name
                    break
            try:
                if src == "edu":
                    row = next(ds_edu)
                elif src == "wiki":
                    row = next(ds_wiki)
                else:
                    row = next(ds_aozora)  # type: ignore[arg-type]
            except StopIteration:
                if src == "edu":
                    edu_done = True
                elif src == "wiki":
                    wiki_done = True
                else:
                    aozora_done = True
                continue
            if src == "aozora" and not _is_modern_aozora(row):
                continue
            txt = (row.get("text") or "").strip()
            if len(txt) < 40:
                continue
            docs_seen += 1
            is_val = _doc_is_val_hash(txt, 50)
            if is_val:
                if val_count < target_val_tokens:
                    va_texts.append(txt[:16000])
            else:
                tr_texts.append(txt[:16000])
        return tr_texts, va_texts

    tmp_train = train_path.with_suffix(".bin.tmp")
    tmp_val = val_path.with_suffix(".bin.tmp")
    chunk_docs = 64

    with (
        Pool(
            processes=num_workers,
            initializer=_init_tok_worker,
            initargs=(str(tok_path),),
        ) as pool,
        open(tmp_train, "wb") as f_tr,
        open(tmp_val, "wb") as f_va,
    ):
        while (train_count < target_train_tokens or val_count < target_val_tokens) and not (
            edu_done and wiki_done and aozora_done
        ):
            tr_batch, va_batch = _pull_batch(chunk_docs * num_workers)
            if tr_batch and train_count < target_train_tokens:
                slices = [tr_batch[i::num_workers] for i in range(num_workers)]
                slices = [s for s in slices if s]
                for ids in pool.map(_encode_doc_batch, slices):
                    if not ids:
                        continue
                    arr = np.asarray(ids, dtype=np.uint16)
                    rem = target_train_tokens - train_count
                    if arr.size > rem:
                        arr = arr[:rem]
                    f_tr.write(arr.tobytes())
                    train_count += int(arr.size)
            if va_batch and val_count < target_val_tokens:
                slices = [va_batch[i::num_workers] for i in range(num_workers)]
                slices = [s for s in slices if s]
                for ids in pool.map(_encode_doc_batch, slices):
                    if not ids:
                        continue
                    arr = np.asarray(ids, dtype=np.uint16)
                    rem = target_val_tokens - val_count
                    if arr.size > rem:
                        arr = arr[:rem]
                    f_va.write(arr.tobytes())
                    val_count += int(arr.size)

            if docs_seen % 5_000 < chunk_docs * num_workers:
                dt = max(time.perf_counter() - t0, 1e-6)
                print(
                    f"[clm-data] docs={docs_seen:,} train={train_count / 1e6:.2f}M/{target_train_tokens / 1e6:.1f}M "
                    f"val={val_count / 1e6:.2f}M ({(train_count + val_count) / dt / 1e3:.0f}k tok/s)",
                    flush=True,
                )

    os.replace(tmp_train, train_path)
    os.replace(tmp_val, val_path)
    dt = max(time.perf_counter() - t0, 1e-6)
    print(
        f"[clm-data] DONE: train={train_count:,} tok ({train_path.stat().st_size / 1e6:.1f} MB), "
        f"val={val_count:,} tok ({val_path.stat().st_size / 1e6:.1f} MB) in {dt:.1f}s",
        flush=True,
    )
    return train_path, val_path


def _is_clean_jp_web(txt: str) -> bool:
    n = len(txt)
    if n < 60:
        return False
    # Fast Japanese character ratio check on first 600 chars
    sample = txt[:600]
    jp = sum(
        1
        for ch in sample
        if ("\u3040" <= ch <= "\u30ff") or ("\u4e00" <= ch <= "\u9fff") or ch in "、。「」！？"
    )
    if jp / len(sample) < 0.42:
        return False
    if sample.count("http://") + sample.count("https://") >= 4:
        return False
    return True


def build_clm_v6_everyday_shards(
    tok_path: str | Path,
    out_train_bin: str | Path,
    out_val_bin: str | Path,
    target_train_tokens: int = 300_000_000,
    target_val_tokens: int = 2_000_000,
    web_ratio: float = 0.65,
    edu_ratio: float = 0.25,
    wiki_ratio: float = 0.10,
    seed: int = 2026,
    num_workers: int = 16,
) -> tuple[Path, Path]:
    """v6 継続事前学習向け 300M トークンシャード生成:
    65% 一般日本語 Web (HuggingFaceFW/fineweb-2 jpn_Jpan: 日常会話・ブログ・Q&A・レビュー・時事)
    + 25% FineWeb2-Edu (未見オフセット) + 10% Wikipedia (未見オフセット)。
    """
    from datasets import load_dataset

    train_path = Path(out_train_bin)
    val_path = Path(out_val_bin)
    train_path.parent.mkdir(parents=True, exist_ok=True)

    ds_web = None
    try:
        ds_web = iter(
            load_dataset(
                "HuggingFaceFW/fineweb-2",
                name="jpn_Jpan",
                split="train",
                streaming=True,
            )
        )
        print("[clm-v6-data] Connected to HuggingFaceFW/fineweb-2 (jpn_Jpan)!", flush=True)
    except Exception as exc:
        print(f"[clm-v6-data] WARN: fineweb-2 jpn_Jpan unavailable ({exc}), falling back to edu+wiki", flush=True)

    ds_edu = iter(
        load_dataset(
            "hotchpotch/fineweb-2-edu-japanese",
            "sample_10BT",
            split="train",
            streaming=True,
        ).skip(250_000)
    )
    ds_wiki = iter(
        load_dataset(
            "wikimedia/wikipedia",
            "20231101.ja",
            split="train",
            streaming=True,
        ).skip(150_000)
    )

    rng = random.Random(seed)
    web_done = ds_web is None
    edu_done = False
    wiki_done = False
    train_count = 0
    val_count = 0
    docs_seen = 0
    t0 = time.perf_counter()

    def _pull_batch(n_docs: int) -> tuple[list[str], list[str]]:
        nonlocal web_done, edu_done, wiki_done, docs_seen
        tr_texts: list[str] = []
        va_texts: list[str] = []
        while len(tr_texts) + len(va_texts) < n_docs and not (web_done and edu_done and wiki_done):
            avail: list[tuple[str, float]] = []
            if not web_done:
                avail.append(("web", web_ratio))
            if not edu_done:
                avail.append(("edu", edu_ratio))
            if not wiki_done:
                avail.append(("wiki", wiki_ratio))
            tot = sum(w for _, w in avail)
            u = rng.random() * tot
            acc = 0.0
            src = avail[-1][0]
            for name, w in avail:
                acc += w
                if u <= acc:
                    src = name
                    break
            try:
                if src == "web":
                    row = next(ds_web)  # type: ignore[arg-type]
                elif src == "edu":
                    row = next(ds_edu)
                else:
                    row = next(ds_wiki)
            except StopIteration:
                if src == "web":
                    web_done = True
                elif src == "edu":
                    edu_done = True
                else:
                    wiki_done = True
                continue
            txt = (row.get("text") or "").strip()
            if src == "web":
                if not _is_clean_jp_web(txt):
                    continue
            elif len(txt) < 40:
                continue
            docs_seen += 1
            is_val = _doc_is_val_hash(txt, 100)
            if is_val:
                if val_count < target_val_tokens:
                    va_texts.append(txt[:12000])
            else:
                tr_texts.append(txt[:12000])
        return tr_texts, va_texts

    tmp_train = train_path.with_suffix(".bin.tmp")
    tmp_val = val_path.with_suffix(".bin.tmp")
    chunk_docs = 64

    with (
        Pool(
            processes=num_workers,
            initializer=_init_tok_worker,
            initargs=(str(tok_path),),
        ) as pool,
        open(tmp_train, "wb") as f_tr,
        open(tmp_val, "wb") as f_va,
    ):
        while (train_count < target_train_tokens or val_count < target_val_tokens) and not (
            web_done and edu_done and wiki_done
        ):
            tr_batch, va_batch = _pull_batch(chunk_docs * num_workers)
            if tr_batch and train_count < target_train_tokens:
                slices = [tr_batch[i::num_workers] for i in range(num_workers)]
                slices = [s for s in slices if s]
                for ids in pool.map(_encode_doc_batch, slices):
                    if not ids:
                        continue
                    arr = np.asarray(ids, dtype=np.uint16)
                    rem = target_train_tokens - train_count
                    if arr.size > rem:
                        arr = arr[:rem]
                    f_tr.write(arr.tobytes())
                    train_count += int(arr.size)
            if va_batch and val_count < target_val_tokens:
                slices = [va_batch[i::num_workers] for i in range(num_workers)]
                slices = [s for s in slices if s]
                for ids in pool.map(_encode_doc_batch, slices):
                    if not ids:
                        continue
                    arr = np.asarray(ids, dtype=np.uint16)
                    rem = target_val_tokens - val_count
                    if arr.size > rem:
                        arr = arr[:rem]
                    f_va.write(arr.tobytes())
                    val_count += int(arr.size)

            if docs_seen % 10_000 < chunk_docs * num_workers:
                dt = max(time.perf_counter() - t0, 1e-6)
                print(
                    f"[clm-v6-data] docs={docs_seen:,} train={train_count / 1e6:.2f}M/{target_train_tokens / 1e6:.1f}M "
                    f"val={val_count / 1e6:.2f}M ({(train_count + val_count) / dt / 1e3:.0f}k tok/s)",
                    flush=True,
                )

    os.replace(tmp_train, train_path)
    os.replace(tmp_val, val_path)
    dt = max(time.perf_counter() - t0, 1e-6)
    print(
        f"[clm-v6-data] DONE: train={train_count:,} tok ({train_path.stat().st_size / 1e6:.1f} MB), "
        f"val={val_count:,} tok ({val_path.stat().st_size / 1e6:.1f} MB) in {dt:.1f}s",
        flush=True,
    )
    return train_path, val_path


# ---------------------------------------------------------------------------
# 低分散 20,000 スパン・リークゼロ・ローカル専用 dev セット生成 (G0)
# ---------------------------------------------------------------------------


def build_dev_20k_local(
    dict_dir: str | Path,
    out_jsonl: str | Path,
    freq_table_path: str | Path,
    extra_dicts: list[str | Path] | None = None,
    target_spans: int = 20_000,
    skip_edu_docs: int = 85_000,
    skip_wiki_docs: int = 45_000,
    seed: int = 2026,
) -> Path:
    """`clm_train_120m` や `train_v3` と文書重複 0% の低分散 20k ローカル専用 SKK dev を構築。"""
    from datasets import load_dataset
    from .dataset_builder import _try_load_sudachi, extract_hits_and_samples, load_freq_table
    from .fetch_dicts import load_merged_skk_dicts

    t0 = time.perf_counter()
    skk = load_merged_skk_dicts(dict_dir, extra_paths=extra_dicts)
    freq_table = load_freq_table(freq_table_path)
    sudachi_pair = _try_load_sudachi(require_sudachi=True)

    # 先頭スキップにより clm_train_120m (edu~49k, wiki~23k) および train_v3 と完全分離
    ds_edu = iter(
        load_dataset(
            "hotchpotch/fineweb-2-edu-japanese",
            "sample_10BT",
            split="train",
            streaming=True,
        ).skip(skip_edu_docs)
    )
    ds_wiki = iter(
        load_dataset(
            "wikimedia/wikipedia",
            "20231101.ja",
            split="train",
            streaming=True,
        ).skip(skip_wiki_docs)
    )

    rng = random.Random(seed)
    cand_cache: dict = {}
    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".jsonl.tmp")

    written = 0
    docs_used = 0
    prior_top1 = 0

    with open(tmp_path, "w", encoding="utf-8") as f:
        while written < target_spans:
            use_edu = rng.random() < 0.70
            try:
                row = next(ds_edu) if use_edu else next(ds_wiki)
            except StopIteration:
                try:
                    row = next(ds_wiki if use_edu else ds_edu)
                except StopIteration:
                    break
            txt = (row.get("text") or "").strip()
            if len(txt) < 60:
                continue
            docs_used += 1
            _, recs = extract_hits_and_samples(
                doc_id=10_000_000 + docs_used,
                split="dev",
                text=txt,
                skk=skk,
                rev_index=None,
                domain="fineweb_edu_ja" if use_edu else "wikipedia_ja",
                rng=rng,
                max_samples_per_doc=6,
                max_candidates=32,
                sudachi_pair=sudachi_pair,
                cand_cache=cand_cache,
            )
            for r in recs:
                if written >= target_spans:
                    break
                # 6要素候補 [surf, okuri, kind, ann, rank_prior, freq_prior]
                cands_full = []
                for c in r.candidates:
                    surf = str(c[0])
                    rp = float(c[4])
                    fp = freq_table.get((r.reading, surf), round(rp * 0.25, 6))
                    cands_full.append([surf, c[1], c[2], c[3], rp, fp])
                # prior baseline 集計
                scores = [2.0 * float(c[5]) + 0.5 * float(c[4]) for c in cands_full]
                best_k = max(range(len(scores)), key=lambda k: scores[k])
                if best_k == r.target:
                    prior_top1 += 1
                obj = {
                    "doc_id": r.doc_id,
                    "domain": r.domain,
                    "local_left": r.local_left,
                    "local_right": r.local_right,
                    "reading": r.reading,
                    "cands": cands_full,
                    "target": r.target,
                }
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
                written += 1
            if docs_used % 500 == 0:
                print(
                    f"[dev-20k] docs={docs_used:,} spans={written:,}/{target_spans:,} "
                    f"prior_top1={prior_top1 / max(1, written) * 100:.2f}% ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    os.replace(tmp_path, out_path)
    print(
        f"[dev-20k] DONE: {written:,} spans from {docs_used:,} held-out docs -> {out_path} | "
        f"Prior-Only Top-1={prior_top1 / max(1, written) * 100:.2f}% (SE ±{math.sqrt(0.25 / max(1, written)) * 100:.2f}pt) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return out_path


# ---------------------------------------------------------------------------
# 1周非重複ブロックサンプラ & クリーン計時 L4 100-step プロファイラ
# ---------------------------------------------------------------------------


class _EpochBlockSampler:
    """非重複ブロックをエポック毎にシャッフルし 1 周で全トークンを無駄なく読むサンプラ。"""

    def __init__(self, data: np.ndarray, seq_len: int, batch_size: int, seed: int = 42) -> None:
        self.data = data
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.n_blocks = (len(data) - 1) // seq_len
        if self.n_blocks < batch_size:
            raise ValueError(f"not enough blocks: {self.n_blocks} < batch_size={batch_size}")
        self.rng = np.random.default_rng(seed)
        self.offsets = np.arange(seq_len + 1, dtype=np.int64)[None, :]
        self._perm = self.rng.permutation(self.n_blocks)
        self._ptr = 0
        self.epoch = 0

    def next_batch(self, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        if self._ptr + self.batch_size > self.n_blocks:
            self.epoch += 1
            self._perm = self.rng.permutation(self.n_blocks)
            self._ptr = 0
        blocks = self._perm[self._ptr : self._ptr + self.batch_size]
        self._ptr += self.batch_size
        starts = blocks.astype(np.int64) * self.seq_len
        idx = starts[:, None] + self.offsets
        # 単一 H2D 転送後に GPU 上で x/y スライス（二重転送を排除）
        chunk = torch.from_numpy(self.data[idx].astype(np.int64)).to(device, non_blocking=True)
        return chunk[:, :-1], chunk[:, 1:]


def profile_clm_l4_100steps(
    train_bin: str | Path,
    cfg: DeltaLMConfig | None = None,
    batch_size: int = 32,
    grad_accum: int = 2,
    seq_len: int = 512,
    warmup_steps: int = 20,
    bench_steps: int = 100,
    test_compile: bool = True,
) -> dict[str, float]:
    """20 step ウォームアップ後、val なし・CUDA 同期ありの純 train 100 step 速度と内訳を厳密計測。"""
    device = "cuda"
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    if cfg is None:
        cfg = DeltaLMConfig()
    data = np.memmap(train_bin, dtype=np.uint16, mode="r")
    tokens_per_step = batch_size * grad_accum * seq_len

    def _run_one(label: str, do_compile: bool) -> dict[str, float]:
        torch.manual_seed(42)
        model = SuzuriDeltaLM(cfg).to(device)
        run_model: nn.Module = model
        if do_compile:
            run_model = torch.compile(model)  # type: ignore[assignment]
        opt = HybridMuonAdamW(model, muon_lr=0.02, adamw_lr=3e-3, weight_decay=0.01)
        params = list(model.parameters())
        sampler = _EpochBlockSampler(data, seq_len, batch_size, seed=42)

        for _ in range(warmup_steps):
            opt.zero_grad()
            for _ in range(grad_accum):
                x, y = sampler.next_batch(device)
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=True):
                    _, loss = run_model(x, targets=y)
                assert loss is not None
                (loss / grad_accum).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(bench_steps):
            opt.zero_grad()
            for _ in range(grad_accum):
                x, y = sampler.next_batch(device)
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=True):
                    _, loss = run_model(x, targets=y)
                assert loss is not None
                (loss / grad_accum).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tps = (bench_steps * tokens_per_step) / dt
        ms_step = (dt / bench_steps) * 1000.0
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        torch.cuda.reset_peak_memory_stats()

        # 内訳計測（20 step）
        t_fwd = t_head = t_bwd = t_opt = 0.0
        if not do_compile:
            for _ in range(20):
                opt.zero_grad()
                for _ in range(grad_accum):
                    x, y = sampler.next_batch(device)
                    torch.cuda.synchronize()
                    a0 = time.perf_counter()
                    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=True):
                        h = model.forward_hidden(x, mask=None)
                    torch.cuda.synchronize()
                    a1 = time.perf_counter()
                    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=True):
                        logits = F.linear(h, model.tok_embed.weight)
                        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=0)
                    torch.cuda.synchronize()
                    a2 = time.perf_counter()
                    (loss / grad_accum).backward()
                    torch.cuda.synchronize()
                    a3 = time.perf_counter()
                    t_fwd += a1 - a0
                    t_head += a2 - a1
                    t_bwd += a3 - a2
                torch.cuda.synchronize()
                a4 = time.perf_counter()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                torch.cuda.synchronize()
                t_opt += time.perf_counter() - a4
            print(
                f"[profile-breakdown {label}] backbone_fwd={t_fwd / 20 * 1000:.1f}ms | "
                f"lm_head+ce={t_head / 20 * 1000:.1f}ms | bwd={t_bwd / 20 * 1000:.1f}ms | opt={t_opt / 20 * 1000:.1f}ms",
                flush=True,
            )

        print(
            f"[profile-100step {label}] {tps / 1e3:.2f}k tok/s | {ms_step:.1f} ms/step | peak_vram={peak_gb:.2f} GB | "
            f"60M={60e6 / tps / 3600:.2f}h (${60e6 / tps / 3600 * 1.06:.2f}) | "
            f"120M={120e6 / tps / 3600:.2f}h (${120e6 / tps / 3600 * 1.06:.2f}) | "
            f"250M={250e6 / tps / 3600:.2f}h (${250e6 / tps / 3600 * 1.06:.2f})",
            flush=True,
        )
        return {"tps": tps, "ms_step": ms_step, "peak_gb": peak_gb}

    out: dict[str, float] = {}
    r_eager = _run_one("eager_wy64", do_compile=False)
    out["eager_tps"] = r_eager["tps"]
    out["eager_ms_step"] = r_eager["ms_step"]
    if test_compile:
        try:
            r_comp = _run_one("compiled_wy64", do_compile=True)
            out["compiled_tps"] = r_comp["tps"]
            out["compiled_ms_step"] = r_comp["ms_step"]
        except Exception as exc:
            print(f"[profile-100step compiled_wy64] skipped ({exc})", flush=True)
    return out


# ---------------------------------------------------------------------------
# CLM 評価・候補採点 (候補末尾を絶対に切り落とさない安全実装 + 右文脈対応)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_clm_val(
    model: SuzuriDeltaLM,
    val_data: np.ndarray,
    seq_len: int,
    batch_size: int,
    n_batches: int,
    device: str,
    use_bf16: bool,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    stride = seq_len
    n_avail = (len(val_data) - 1) // stride
    total_seqs = min(n_avail, batch_size * n_batches)
    n_done = 0
    for start_seq in range(0, total_seqs, batch_size):
        bs = min(batch_size, total_seqs - start_seq)
        if bs <= 0:
            break
        rows = []
        for i in range(bs):
            pos = (start_seq + i) * stride
            rows.append(val_data[pos : pos + seq_len + 1])
        arr = torch.from_numpy(np.stack(rows, axis=0).astype(np.int64)).to(device)
        x = arr[:, :-1]
        y = arr[:, 1:]
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
            _, loss = model(x, targets=y, mask=None)
        assert loss is not None
        total_loss += float(loss.item()) * bs
        n_done += bs
    model.train()
    mean_loss = total_loss / max(1, n_done)
    return mean_loss, math.exp(min(20.0, mean_loss))


@torch.no_grad()
def score_views_delta_lm(
    model: SuzuriDeltaLM,
    tok: Tokenizer,
    views: list[tuple[str, list[str]]] | list[tuple[str, str, list[str]]],
    device: str,
    use_bf16: bool = True,
    max_left_chars: int = 200,
    max_right_chars: int = 12,
    max_seq_tokens: int = 512,
    batch_seqs: int = 128,
) -> list[list[float]]:
    """`SuzuriDeltaLM` で各 (left, [right], cands) の厳密対数確率を算出。

    左文脈が長くバイトフォールバックが多くても候補＋右文脈が絶対に切り落とされないよう、
    全トークン長が `max_seq_tokens` を超えた場合は**先頭（左文脈の古い側）から**切り詰める。
    """
    model.eval()
    flat_seqs: list[list[int]] = []
    flat_meta: list[tuple[int, int, int]] = []
    results: list[list[float]] = []

    for v_idx, item in enumerate(views):
        if len(item) == 2:
            left_ctx, cands = item  # type: ignore[misc]
            right_ctx = ""
        else:
            left_ctx, right_ctx, cands = item  # type: ignore[misc]
        results.append([0.0] * len(cands))
        if not cands:
            continue
        left_trim = left_ctx[-max_left_chars:] if left_ctx else ""
        right_trim = right_ctx[:max_right_chars] if right_ctx else ""
        cand_ids_list: list[list[int]] = []
        for surf in cands:
            raw_ids = tok.encode(left_trim + surf + right_trim, max_tokens=2048)
            if len(raw_ids) > max_seq_tokens - 1:
                raw_ids = raw_ids[-(max_seq_tokens - 1) :]
            cand_ids_list.append([TOKEN_BOS] + raw_ids)

        min_len = min(len(s) for s in cand_ids_list)
        lcp = 1
        while lcp < min_len - 1:
            ref = cand_ids_list[0][lcp]
            if all(s[lcp] == ref for s in cand_ids_list):
                lcp += 1
            else:
                break

        for c_idx, seq in enumerate(cand_ids_list):
            flat_seqs.append(seq)
            flat_meta.append((v_idx, c_idx, lcp))

    order = sorted(range(len(flat_seqs)), key=lambda i: len(flat_seqs[i]))
    for start in range(0, len(order), batch_seqs):
        idxs = order[start : start + batch_seqs]
        bs = len(idxs)
        max_len = max(len(flat_seqs[i]) for i in idxs)
        inp = torch.zeros((bs, max_len), dtype=torch.long)
        mask = torch.zeros((bs, max_len), dtype=torch.bool)
        for row, i in enumerate(idxs):
            s = flat_seqs[i]
            inp[row, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[row, : len(s)] = True

        inp_d = inp.to(device)
        mask_d = mask.to(device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
            h = model.forward_hidden(inp_d, mask=mask_d)
        # 候補サフィックス位置のみ lm_head 射影して VRAM を 30x 削減（OOM 完全防止）
        sel_rows: list[int] = []
        sel_pos: list[int] = []
        sel_tgt: list[int] = []
        row_spans: list[tuple[int, int, int, int]] = []
        for row, i in enumerate(idxs):
            v_idx, c_idx, lcp = flat_meta[i]
            s = flat_seqs[i]
            p_start = len(sel_rows)
            for pos in range(lcp - 1, len(s) - 1):
                sel_rows.append(row)
                sel_pos.append(pos)
                sel_tgt.append(s[pos + 1])
            row_spans.append((v_idx, c_idx, p_start, len(sel_rows)))

        if sel_rows:
            r_t = torch.tensor(sel_rows, device=device, dtype=torch.long)
            p_t = torch.tensor(sel_pos, device=device, dtype=torch.long)
            t_t = torch.tensor(sel_tgt, device=device, dtype=torch.long)
            h_sel = h[r_t, p_t]  # [N_suf, D]
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                logits_sel = F.linear(h_sel, model.tok_embed.weight)
            lp_sel = F.log_softmax(logits_sel.float(), dim=-1)
            tok_lp = lp_sel.gather(-1, t_t.unsqueeze(-1)).squeeze(-1).cpu().tolist()
            for v_idx, c_idx, p0, p1 in row_spans:
                results[v_idx][c_idx] = float(sum(tok_lp[p0:p1]))

    return results


@torch.no_grad()
def eval_ajimee_delta_lm(
    model: SuzuriDeltaLM,
    tok: Tokenizer,
    trace_path: str | Path,
    device: str,
    use_bf16: bool = True,
) -> dict[str, float]:
    """Gate 1 (`sarashina2.2-1b`) と完全同一プロトコルで AJIMEE-Bench AR ロールアウト評価を実行。"""
    items = [json.loads(line) for line in open(trace_path, "r", encoding="utf-8") if line.strip()]

    def _lev(a: str, b: str) -> int:
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            curr = [i] + [0] * len(b)
            for j, cb in enumerate(b, 1):
                curr[j] = min(
                    prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1)
                )
            prev = curr
        return prev[-1]

    def _min_cer(refs: list[str], hyp: str) -> float:
        return min(_lev(r, hyp) / max(1, len(r)) for r in refs)

    summary: dict[str, float] = {}
    t0 = time.perf_counter()

    views: list[tuple[str, list[str]]] = []
    meta: list[dict] = []
    for it in items:
        for seg in it["segments"]:
            if seg["type"] != "conv":
                continue
            views.append((seg["v3_left"], [c[0] for c in seg["cands"]]))
            meta.append(seg)
    all_scores = score_views_delta_lm(model, tok, views, device=device, use_bf16=use_bf16)
    dt_f = time.perf_counter() - t0
    print(
        f"[AJIMEE-DeltaLM] Scored {len(views)} frozen spans in {dt_f:.2f}s ({len(views) / max(dt_f, 1e-6):.1f} span/s)",
        flush=True,
    )
    for pw in (0.0, 0.3, 0.5, 1.0):
        t1 = t3 = 0
        mrr = 0.0
        for seg, sc in zip(meta, all_scores):
            cands = seg["cands"]
            gold = seg["gold"]
            comb = [
                sc[k] + pw * (2.0 * float(cands[k][2]) + 0.5 * float(cands[k][1]))
                for k in range(len(cands))
            ]
            order = sorted(range(len(cands)), key=lambda k: -comb[k])
            r = [cands[k][0] for k in order].index(gold) + 1
            if r == 1:
                t1 += 1
            if r <= 3:
                t3 += 1
            mrr += 1.0 / r
        n = len(meta)
        print(
            f"  [Frozen pw={pw:.1f}] Span Top-1={t1 / n * 100:.2f}% ({t1}/{n}) | Top-3={t3 / n * 100:.2f}% | MRR={mrr / n:.4f}",
            flush=True,
        )
        summary[f"frozen_pw{pw:.1f}_top1"] = t1 / n

    for label, pw in [
        ("DeltaLM Only (AR)", 0.0),
        ("DeltaLM + 0.5*Prior (AR)", 0.5),
        ("DeltaLM + 1.0*Prior (AR)", 1.0),
    ]:
        t1 = t3 = n_sp = 0
        mrr = 0.0
        cer_all = cer_ctx = cer_noctx = 0.0
        em_all = em_ctx = em_noctx = 0
        n_ctx = n_noctx = 0
        states = [
            {"item": it, "pos": 0, "committed": it["context_text"], "hyp": ""}
            for it in items
        ]
        while True:
            b_views = []
            active_idx = []
            for idx, st in enumerate(states):
                segs = st["item"]["segments"]
                while st["pos"] < len(segs) and segs[st["pos"]]["type"] != "conv":
                    txt = segs[st["pos"]]["text"]
                    st["committed"] += txt
                    st["hyp"] += txt
                    st["pos"] += 1
                if st["pos"] < len(segs):
                    seg = segs[st["pos"]]
                    b_views.append((st["committed"], [c[0] for c in seg["cands"]]))
                    active_idx.append(idx)
            if not active_idx:
                break
            b_scores = score_views_delta_lm(model, tok, b_views, device=device, use_bf16=use_bf16)
            for idx, sc in zip(active_idx, b_scores):
                st = states[idx]
                seg = st["item"]["segments"][st["pos"]]
                cands = seg["cands"]
                gold = seg["gold"]
                comb = [
                    sc[k] + pw * (2.0 * float(cands[k][2]) + 0.5 * float(cands[k][1]))
                    for k in range(len(cands))
                ]
                order = sorted(range(len(cands)), key=lambda k: -comb[k])
                ranked = [cands[k][0] for k in order]
                r = ranked.index(gold) + 1
                n_sp += 1
                if r == 1:
                    t1 += 1
                if r <= 3:
                    t3 += 1
                mrr += 1.0 / r
                pred = ranked[0]
                st["committed"] += pred
                st["hyp"] += pred
                st["pos"] += 1

        for st in states:
            it = st["item"]
            cer = _min_cer(it["expected_output"], st["hyp"])
            em = int(st["hyp"] in it["expected_output"])
            cer_all += cer
            em_all += em
            if it["context_text"]:
                n_ctx += 1
                cer_ctx += cer
                em_ctx += em
            else:
                n_noctx += 1
                cer_noctx += cer
                em_noctx += em
        n_it = len(states)
        print(
            f"=== {label} ===\n"
            f"  Overall ({n_it:3d}): MinCER = {cer_all / n_it * 100:.2f}% | Exact@1 = {em_all}/{n_it} ({em_all / n_it * 100:.1f}%)\n"
            f"  WithCtx ({n_ctx:3d}): MinCER = {cer_ctx / max(1, n_ctx) * 100:.2f}% | Exact@1 = {em_ctx}/{n_ctx} ({em_ctx / max(1, n_ctx) * 100:.1f}%)\n"
            f"  NoCtx   ({n_noctx:3d}): MinCER = {cer_noctx / max(1, n_noctx) * 100:.2f}% | Exact@1 = {em_noctx}/{n_noctx} ({em_noctx / max(1, n_noctx) * 100:.1f}%)\n"
            f"  Spans ({n_sp}): Top-1 = {t1 / n_sp * 100:.2f}% ({t1}/{n_sp}) | Top-3 = {t3 / n_sp * 100:.2f}% | MRR = {mrr / n_sp:.4f}",
            flush=True,
        )
        summary[f"ar_pw{pw:.1f}_top1"] = t1 / n_sp
        summary[f"ar_pw{pw:.1f}_em"] = em_all / n_it
        summary[f"ar_pw{pw:.1f}_cer"] = cer_all / n_it

    return summary


@torch.no_grad()
def run_clm_qualitative_probes(
    model: SuzuriDeltaLM,
    tok: Tokenizer,
    device: str,
    use_bf16: bool = True,
) -> int:
    probes = [
        ("胃の中身を+はく -> 吐く", "気分が悪くて胃の中身を", ["吐く", "履く", "掃く", "箔", "白", "伯"], "吐く"),
        ("新しい靴を+はく -> 履く", "新しい靴を", ["吐く", "履く", "掃く", "箔", "白", "伯"], "履く"),
        ("ほうきで床を+はく -> 掃く", "ほうきで床を", ["吐く", "履く", "掃く", "箔", "白", "伯"], "掃く"),
        ("工芸品に金+はく -> 箔", "工芸品に金", ["吐く", "履く", "掃く", "箔", "白", "伯"], "箔"),
        ("スレッド間の+はいた -> 排他", "スレッド間の", ["排他", "吐いた", "履いた", "掃いた", "歯痛"], "排他"),
        ("スニーカーを+はいた -> 履いた", "新しいスニーカーを", ["排他", "吐いた", "履いた", "掃いた", "歯痛"], "履いた"),
        ("サプリメントの+せっしゅ -> 摂取", "急性中毒や、サプリメントの", ["摂取", "接種", "摂種"], "摂取"),
        ("骨董品が+とうなん -> 盗難", "と思われる版画など、骨董品３００点が", ["盗難", "東南", "当難"], "盗難"),
        ("歴史を+せんこう -> 専攻", "アインシュタインは歴史を", ["専攻", "先行", "選考", "閃光"], "専攻"),
        ("洗濯物をベランダに+ほし -> 干し", "洗濯物をベランダに", ["干し", "星", "欲し"], "干し"),
    ]
    views = [(left, cands) for _, left, cands, _ in probes]
    scores = score_views_delta_lm(model, tok, views, device=device, use_bf16=use_bf16)
    passed = 0
    print("\n--- SuzuriDeltaLM Qualitative Probes (Pure CLM, Zero Prior!) ---", flush=True)
    for (label, _, cands, gold), sc in zip(probes, scores):
        ranked = sorted(zip(cands, sc), key=lambda x: -x[1])
        ok = ranked[0][0] == gold
        passed += int(ok)
        top4 = ", ".join(f"{s}({v:+.2f})" for s, v in ranked[:4])
        print(f"  [{'PASS' if ok else 'MISS'}] {label} -> {top4}", flush=True)
    print(f"  CLM Probe score: {passed}/{len(probes)}", flush=True)
    print("---------------------------------------------------------------\n", flush=True)
    return passed


def run_clm_pretraining(
    train_bin: str | Path,
    val_bin: str | Path,
    tok_path: str | Path,
    out_dir: str | Path,
    trace_path: str | Path | None = None,
    cfg: DeltaLMConfig | None = None,
    total_steps: int = 3_663,
    batch_size: int = 32,
    grad_accum: int = 2,
    seq_len: int = 512,
    muon_lr: float = 0.02,
    adamw_lr: float = 3e-3,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    seed: int = 42,
    use_compile: bool = False,
    milestone_tokens_m: tuple[int, ...] = (30, 60, 120),
    on_checkpoint=None,
    init_ckpt: str | Path | None = None,
) -> dict[str, float]:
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
        cfg = DeltaLMConfig(vocab_size=tok.vocab_size)

    train_data = np.memmap(train_bin, dtype=np.uint16, mode="r")
    val_data = np.memmap(val_bin, dtype=np.uint16, mode="r")
    tokens_per_step = batch_size * grad_accum * seq_len
    print(
        f"[clm] Loaded train={len(train_data):,} tok, val={len(val_data):,} tok | "
        f"cfg=(L={cfg.n_layers}, d={cfg.d_model}, H={cfg.n_heads}, ffn={cfg.ffn_hidden}, C={cfg.wy_chunk_size}) | "
        f"steps={total_steps:,}, tok/step={tokens_per_step:,} (total={total_steps * tokens_per_step / 1e6:.1f}M tok, compile={use_compile})",
        flush=True,
    )

    model = SuzuriDeltaLM(cfg).to(device)
    if init_ckpt is not None and Path(init_ckpt).exists():
        ic = torch.load(init_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ic["model"], strict=True)
        print(f"[clm] Initialized weights from {init_ckpt} (continued pretraining!)", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[clm] SuzuriDeltaLM parameters: {n_params:,} ({n_params / 1e6:.2f}M)", flush=True)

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
                start_step = c_step + 1
                print(
                    f"[clm] Auto-resumed from step {c_step} (best_val={best_val_loss:.4f}, fp=0x{tok.fingerprint:016x})",
                    flush=True,
                )
        except Exception as exc:
            print(f"[clm] Resume skipped ({exc})", flush=True)

    run_model: nn.Module = torch.compile(model) if (use_compile and device == "cuda") else model  # type: ignore[assignment]
    sampler = _EpochBlockSampler(train_data, seq_len, batch_size, seed=seed + start_step)
    warmup_steps = max(50, min(200, total_steps // 15))
    log_every = max(1, min(250, total_steps // 10))
    ckpt_every = max(500, min(1000, total_steps // 3))
    milestone_steps = {
        max(1, min(total_steps, int(round((m * 1e6) / tokens_per_step)))): m
        for m in milestone_tokens_m
    }

    t_wall0 = time.perf_counter()
    train_sec_accum = 0.0
    steps_done = 0
    model.train()

    for step in range(start_step, total_steps + 1):
        if step <= warmup_steps:
            lr_scale = step / max(1, warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            lr_scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for o, base_lr in zip(opt.optimizers, base_lrs):
            for g in o.param_groups:
                g["lr"] = base_lr * lr_scale

        is_log = step in (1, 20, start_step) or step % log_every == 0 or step == total_steps
        t_s0 = time.perf_counter()
        opt.zero_grad()
        loss_gpu = torch.zeros((), device=device, dtype=torch.float32)
        for _ in range(grad_accum):
            x, y = sampler.next_batch(device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                _, loss = run_model(x, targets=y, mask=None)
            assert loss is not None
            (loss / grad_accum).backward()
            loss_gpu = loss_gpu + loss.detach().float() / grad_accum

        if (is_log or step % 50 == 0) and not torch.isfinite(loss_gpu):
            raise RuntimeError(f"Non-finite CLM loss at step {step}: {loss_gpu.item()}")

        torch.nn.utils.clip_grad_norm_(params, grad_clip)
        opt.step()
        if is_log and device == "cuda":
            torch.cuda.synchronize()
        train_sec_accum += time.perf_counter() - t_s0
        steps_done += 1

        if is_log:
            loss_val = float(loss_gpu.item())
            t_v0 = time.perf_counter()
            val_loss, val_ppl = evaluate_clm_val(
                model, val_data, seq_len, batch_size, n_batches=16, device=device, use_bf16=use_bf16
            )
            val_s = time.perf_counter() - t_v0
            if val_loss < best_val_loss:
                best_val_loss = val_loss
            train_tps = (steps_done * tokens_per_step) / max(train_sec_accum, 1e-6)
            wall_tps = (steps_done * tokens_per_step) / max(time.perf_counter() - t_wall0, 1e-6)
            eta_m = ((total_steps - step) * tokens_per_step) / max(wall_tps, 1e-6) / 60.0
            print(
                f"[clm step {step:05d}/{total_steps}] tok={step * tokens_per_step / 1e6:.1f}M (ep={sampler.epoch}) "
                f"tr={loss_val:.4f} val={val_loss:.4f} ppl={val_ppl:.2f} lr_s={lr_scale:.3f} | "
                f"train={train_tps / 1e3:.1f}k wall={wall_tps / 1e3:.1f}k tok/s (val={val_s:.1f}s, ETA {eta_m:.1f}m)",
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
            print(f"[clm] Saved milestone checkpoint -> {m_file}", flush=True)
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
                    "best_val_loss": best_val_loss,
                    "vocab_fingerprint": tok.fingerprint,
                },
                tmp,
            )
            os.replace(tmp, ckpt_file)
            if on_checkpoint is not None:
                on_checkpoint()

    final_file = out_path / "clm_final.pt"
    torch.save(
        {
            "step": total_steps,
            "tokens": total_steps * tokens_per_step,
            "cfg": cfg.__dict__,
            "model": model.state_dict(),
            "best_val_loss": best_val_loss,
            "vocab_fingerprint": tok.fingerprint,
        },
        final_file,
    )
    if ckpt_file.exists():
        try:
            ckpt_file.unlink()
        except OSError:
            pass
    if on_checkpoint is not None:
        on_checkpoint()

    probe_pass = run_clm_qualitative_probes(model, tok, device=device, use_bf16=use_bf16)
    summary: dict[str, float] = {
        "best_val_loss": best_val_loss,
        "best_val_ppl": math.exp(min(20.0, best_val_loss)),
        "probe_pass": float(probe_pass),
    }
    if trace_path is not None and Path(trace_path).exists():
        aj = eval_ajimee_delta_lm(model, tok, trace_path, device=device, use_bf16=use_bf16)
        summary.update(aj)
    return summary


@torch.no_grad()
def eval_dev_skk_delta_lm(
    model: SuzuriDeltaLM,
    tok: Tokenizer,
    dev_jsonl: str | Path,
    device: str,
    max_rows: int | None = None,
    use_bf16: bool = True,
    label: str = "dev20k",
) -> dict[str, float]:
    """低分散 20k ローカル専用 SKK dev (`dev_20k_local.jsonl`) で Prior / LM / LM+Prior を計測。"""
    rows = []
    with open(dev_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            t = line.strip()
            if not t:
                continue
            rows.append(json.loads(t))
            if max_rows is not None and len(rows) >= max_rows:
                break
    views = [(r["local_left"], [c[0] for c in r["cands"]]) for r in rows]
    t0 = time.perf_counter()
    scores = score_views_delta_lm(
        model, tok, views, device=device, use_bf16=use_bf16, batch_seqs=256
    )
    dt = max(time.perf_counter() - t0, 1e-6)

    n = len(rows)
    out: dict[str, float] = {"n": float(n)}
    prior_t1 = 0
    for r in rows:
        pr = [2.0 * float(c[5]) + 0.5 * float(c[4]) for c in r["cands"]]
        if max(range(len(pr)), key=lambda k: pr[k]) == int(r["target"]):
            prior_t1 += 1
    out["prior_top1"] = prior_t1 / max(1, n)
    parts = [f"prior={out['prior_top1'] * 100:.2f}%"]

    for pw in (0.0, 0.2, 0.3, 0.5, 1.0):
        t1 = t3 = 0
        mrr = 0.0
        for r, sc in zip(rows, scores):
            cands = r["cands"]
            tgt = int(r["target"])
            comb = [
                sc[k] + pw * (2.0 * float(cands[k][5]) + 0.5 * float(cands[k][4]))
                for k in range(len(cands))
            ]
            order = sorted(range(len(cands)), key=lambda k: -comb[k])
            rk = order.index(tgt) + 1
            if rk == 1:
                t1 += 1
            if rk <= 3:
                t3 += 1
            mrr += 1.0 / rk
        out[f"pw{pw:.1f}_top1"] = t1 / max(1, n)
        out[f"pw{pw:.1f}_mrr"] = mrr / max(1, n)
        parts.append(f"pw{pw:.1f}={t1 / max(1, n) * 100:.2f}%")

    print(
        f"[{label} n={n:,} ({n / dt:.0f} span/s)] " + " | ".join(parts),
        flush=True,
    )
    return out


@torch.no_grad()
def eval_suzuri_bench_delta_lm(
    model: SuzuriDeltaLM,
    tok: Tokenizer,
    skk,
    freq_table: dict[tuple[str, str], float],
    bench_jsonl: str | Path,
    device: str,
    label: str = "bench",
    use_bf16: bool = True,
    pw_eval: float = 0.3,
) -> dict[str, float]:
    """`suzuri-bench` JSONL (core_v1 / hard_context_v1 / hydrogen_clean_v1) を Left / Bi-Ctx / Global Prefill で評価。"""
    from .candidate_gen import generate_candidates

    raw_rows = [json.loads(l) for l in open(bench_jsonl, "r", encoding="utf-8") if l.strip()]
    cand_cache: dict[str, list] = {}
    valid = []
    for r in raw_rows:
        rd = r["reading"]
        ans = r["answer"]
        cands = cand_cache.get(rd)
        if cands is None:
            cands = generate_candidates(skk, rd, max_candidates=48)
            cand_cache[rd] = cands
        if len(cands) < 2:
            continue
        ans_idx = next((i for i, c in enumerate(cands) if c.surface == ans), None)
        if ans_idx is None:
            continue
        priors = [
            2.0 * freq_table.get((rd, c.surface), c.prior_score * 0.25) + 0.5 * c.prior_score
            for c in cands
        ]
        acc = set(r.get("acceptable") or [ans])
        acc.add(ans)
        valid.append(
            {
                "genre": r.get("genre", "unknown"),
                "global_ctx": r.get("global_context") or [],
                "left": r.get("left", ""),
                "right": r.get("right", ""),
                "reading": rd,
                "answer": ans,
                "acceptable": acc,
                "surfs": [c.surface for c in cands],
                "priors": priors,
                "ans_idx": ans_idx,
            }
        )

    n = len(valid)
    if n == 0:
        return {}

    def _summarize(tag: str, scores_list, pw: float) -> tuple[float, float]:
        t1 = len_t1 = 0
        mrr = 0.0
        by_g: dict[str, list[int]] = {}
        for it, sc in zip(valid, scores_list):
            comb = [sc[k] + pw * it["priors"][k] for k in range(len(it["surfs"]))]
            order = sorted(range(len(comb)), key=lambda k: -comb[k])
            rk = order.index(it["ans_idx"]) + 1
            if rk == 1:
                t1 += 1
            if it["surfs"][order[0]] in it["acceptable"]:
                len_t1 += 1
            mrr += 1.0 / rk
            g = by_g.setdefault(it["genre"], [0, 0])
            g[1] += 1
            if rk == 1:
                g[0] += 1
        extra = ""
        if "hard_homophones" in by_g:
            hm = by_g["hard_homophones"]
            dl = by_g.get("daily_life", [0, 1])
            bz = by_g.get("business", [0, 1])
            extra = (
                f" | hard={hm[0] / hm[1] * 100:5.1f}% ({hm[0]}/{hm[1]}) "
                f"daily={dl[0] / dl[1] * 100:5.1f}% biz={bz[0] / bz[1] * 100:5.1f}%"
            )
        print(
            f"  [{label} {tag:18s}] Strict={t1 / n * 100:5.2f}% ({t1}/{n}) "
            f"Lenient={len_t1 / n * 100:5.2f}% MRR={mrr / n:.4f}{extra}",
            flush=True,
        )
        return t1 / n, len_t1 / n

    # 1. Left-only (if global_ctx exists, prepend global chunks separated by newline for prefill test)
    views_left = [
        (
            ("\n".join(it["global_ctx"]) + "\n" + it["left"]) if it["global_ctx"] else it["left"],
            it["surfs"],
        )
        for it in valid
    ]
    sc_left = score_views_delta_lm(
        model, tok, views_left, device=device, use_bf16=use_bf16, batch_seqs=256
    )
    views_bi = [
        (
            ("\n".join(it["global_ctx"]) + "\n" + it["left"]) if it["global_ctx"] else it["left"],
            it["right"][:12],
            it["surfs"],
        )
        for it in valid
    ]
    sc_bi = score_views_delta_lm(
        model, tok, views_bi, device=device, use_bf16=use_bf16, batch_seqs=256
    )

    out: dict[str, float] = {}
    s_l0, _ = _summarize("Left LM-Only", sc_left, 0.0)
    s_lp, l_lp = _summarize(f"Left + {pw_eval:.1f}*Prior", sc_left, pw_eval)
    s_b0, _ = _summarize("Bi LM-Only", sc_bi, 0.0)
    s_bp, l_bp = _summarize(f"Bi + {pw_eval:.1f}*Prior", sc_bi, pw_eval)
    out[f"{label}_left_lm"] = s_l0
    out[f"{label}_left_prior"] = s_lp
    out[f"{label}_left_lenient"] = l_lp
    out[f"{label}_bi_lm"] = s_b0
    out[f"{label}_bi_prior"] = s_bp
    out[f"{label}_bi_lenient"] = l_bp
    return out
