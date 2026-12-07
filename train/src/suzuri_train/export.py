"""PyTorch 学習済み `SuzuriModel` v3 -> Rust `.sznn` (`SZNN0003`) & `.szdc` (`SZDC0003`) 書き出し。"""

from __future__ import annotations

from pathlib import Path
import struct
import numpy as np
import torch

from .candidate_gen import (
    KIND_OKURI_ARI,
    annotation_conflicts_with_okuri,
    infer_nasi_kind,
    is_cjk_ideograph,
    is_katakana,
)
from .model import SuzuriModel
from .skk_dict import SkkDictionary
from .tokenizer import Tokenizer

MODEL_MAGIC = b"SZNN0004"
CACHE_MAGIC = b"SZDC0003"

_COMMON_OKURI_BY_HEAD: dict[str, list[str]] = {
    "k": ["く", "いた", "いて", "き", "け", "かない", "った", "って"],
    "g": ["ぐ", "いだ", "いで", "ぎ"],
    "s": ["す", "した", "して", "し"],
    "t": ["つ", "った", "って", "ち"],
    "n": ["ぬ", "んだ", "んで"],
    "b": ["ぶ", "んだ", "んで", "び"],
    "m": ["む", "んだ", "んで", "み"],
    "r": ["る", "った", "って", "り", "れ"],
    "w": ["う", "った", "って", "い", "わ"],
    "i": ["い", "く", "かった", "くて"],
}


def candidate_key_hash(
    surface: str,
    okuri: str | None,
    kind: int,
    annotation: str | None = None,
) -> int:
    h = 0xCBF29CE484222325
    prime = 0x100000001B3
    mask64 = 0xFFFFFFFFFFFFFFFF

    def feed(data: bytes) -> None:
        nonlocal h
        for b in data:
            h ^= b
            h = (h * prime) & mask64

    feed(bytes([kind & 0xFF, 0x1F]))
    feed(surface.encode("utf-8"))
    feed(b"\x1f")
    if okuri:
        feed(okuri.encode("utf-8"))
    feed(b"\x1f")
    if annotation:
        feed(annotation.encode("utf-8"))
    return h


def reading_surface_hash(reading: str, surface: str) -> int:
    """Rust `dict_cache::reading_surface_hash` と 100% 一致する 64-bit FNV-1a ハッシュ。"""
    h = 0xCBF29CE484222325
    prime = 0x100000001B3
    mask64 = 0xFFFFFFFFFFFFFFFF

    def feed(data: bytes) -> None:
        nonlocal h
        for b in data:
            h ^= b
            h = (h * prime) & mask64

    feed(reading.encode("utf-8"))
    feed(b"\x1e")
    feed(surface.encode("utf-8"))
    return h


def _collect_rust_tensors(model: SuzuriModel) -> dict[str, np.ndarray]:
    sd = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}
    out: dict[str, np.ndarray] = {}

    out["tok_embed.weight"] = sd["tok_embed.weight"]
    for i in range(model.config.n_fast_layers):
        p_py = f"fast_layers.{i}"
        p_rs = f"fast.{i}"
        for suffix in (
            "norm1",
            "q_proj.weight",
            "k_proj.weight",
            "v_proj.weight",
            "alpha_proj.weight",
            "alpha_proj.bias",
            "beta_proj.weight",
            "beta_proj.bias",
            "gate_proj.weight",
            "o_proj.weight",
            "norm2",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ):
            out[f"{p_rs}.{suffix}"] = sd[f"{p_py}.{suffix}"]

    out["fast_no_local"] = sd["fast_no_local"]

    out["right.conv_w"] = sd["right_encoder.conv.weight"].squeeze(1)
    out["right.conv_b"] = sd["right_encoder.conv.bias"]
    out["right.pool_q"] = sd["right_encoder.pool_q"]
    out["right.no_right"] = sd["right_encoder.no_right"]

    out["global.conv_w"] = sd["global_encoder.conv.weight"].squeeze(1)
    out["global.conv_b"] = sd["global_encoder.conv.bias"]
    out["global.pool_q"] = sd["global_encoder.pool_q"]
    out["global.slot_queries"] = sd["global_encoder.slot_queries"]
    out["global.slot_k_proj.weight"] = sd["global_encoder.slot_k_proj.weight"]
    out["global.slot_v_proj.weight"] = sd["global_encoder.slot_v_proj.weight"]
    out["global.slot_o_proj.weight"] = sd["global_encoder.slot_o_proj.weight"]
    out["global.no_global"] = sd["global_encoder.no_global"]

    out["query.conv_w"] = sd["query_encoder.conv.weight"].squeeze(1)
    out["query.conv_b"] = sd["query_encoder.conv.bias"]
    out["query.pool_q"] = sd["query_encoder.pool_q"]

    out["fusion.norm"] = sd["fusion_norm"]
    out["fusion.proj.weight"] = sd["fusion_proj.weight"]
    out["fusion.proj.bias"] = sd["fusion_proj.bias"]

    out["ctx_mem.proj.weight"] = sd["ctx_mem_proj.weight"]
    out["ctx_mem.proj.bias"] = sd["ctx_mem_proj.bias"]
    out["ctx_mem.local_dist_emb"] = sd["local_dist_emb"]
    out["ctx_mem.global_type_emb"] = sd["global_type_emb"]
    out["ctx_mem.no_mem"] = sd["no_ctx_mem"]
    out["ctx_mem.query_proj.weight"] = sd["query_embed_proj.weight"]

    for i in range(model.config.n_cand_layers):
        out[f"cand.conv.{i}.w"] = sd[f"cand_encoder.layers.{i}.conv.weight"].squeeze(1)
        out[f"cand.conv.{i}.b"] = sd[f"cand_encoder.layers.{i}.conv.bias"]
        out[f"cand.pw.{i}.weight"] = sd[f"cand_encoder.layers.{i}.pw.weight"]
        out[f"cand.norm.{i}"] = sd[f"cand_encoder.layers.{i}.norm"]
    out["cand.pool_q"] = sd["cand_encoder.pool_q"]
    out["cand.out_proj.weight"] = sd["cand_encoder.out_proj.weight"]
    out["cand.out_proj.bias"] = sd["cand_encoder.out_proj.bias"]

    out["stage1.logit_scale"] = sd["stage1_logit_scale"].reshape(1)
    out["stage1.freq_scale"] = sd["stage1_freq_scale"].reshape(1)
    out["stage1.rank_scale"] = sd["stage1_rank_scale"].reshape(1)

    out["rerank.cross_norm_kv"] = sd["reranker.cross_norm_kv"]
    out["rerank.cross_q_proj.weight"] = sd["reranker.cross_q_proj.weight"]
    out["rerank.cross_k_proj.weight"] = sd["reranker.cross_k_proj.weight"]
    out["rerank.cross_v_proj.weight"] = sd["reranker.cross_v_proj.weight"]
    out["rerank.cross_o_proj.weight"] = sd["reranker.cross_o_proj.weight"]
    out["rerank.in_proj.weight"] = sd["reranker.in_proj.weight"]
    out["rerank.in_proj.bias"] = sd["reranker.in_proj.bias"]
    for i in range(model.config.n_rerank_layers):
        p_py = f"reranker.layers.{i}"
        p_rs = f"rerank.layers.{i}"
        for suffix in (
            "norm1",
            "q_proj.weight",
            "k_proj.weight",
            "v_proj.weight",
            "o_proj.weight",
            "norm2",
            "ffn_up.weight",
            "ffn_down.weight",
        ):
            out[f"{p_rs}.{suffix}"] = sd[f"{p_py}.{suffix}"]
    out["rerank.out_head.weight"] = sd["reranker.out_head.weight"]
    out["rerank.out_head.bias"] = sd["reranker.out_head.bias"]

    return out


def _quantize_i8_row(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    assert mat.ndim == 2
    max_abs = np.max(np.abs(mat), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(mat / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def export_model_sznn(
    model: SuzuriModel,
    vocab_fingerprint: int,
    path: str | Path,
    quantize_i8: bool = True,
) -> None:
    """モデルを Rust `.sznn` (`SZNN0003`) バイナリとして書き出す。"""
    cfg = model.config
    tensors = _collect_rust_tensors(model)

    with open(path, "wb") as f:
        f.write(MODEL_MAGIC)
        f.write(struct.pack("<Q", vocab_fingerprint))
        f.write(
            struct.pack(
                "<14I",
                cfg.vocab_size,
                cfg.d_model,
                cfg.d_embed,
                cfg.n_fast_layers,
                cfg.n_fast_heads,
                cfg.n_global_slots,
                cfg.n_cand_layers,
                cfg.n_rerank_layers,
                cfg.max_global_chunks,
                cfg.max_chunk_tokens,
                cfg.max_cand_tokens,
                cfg.stage1_topk,
                cfg.max_local_mem_tokens,
                cfg.n_cross_heads,
            )
        )
        names = sorted(tensors.keys())
        f.write(struct.pack("<I", len(names)))

        for name in names:
            arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
            nb = name.encode("utf-8")
            f.write(struct.pack("<H", len(nb)))
            f.write(nb)

            use_i8 = (
                quantize_i8
                and arr.ndim == 2
                and name.endswith(".weight")
                and arr.shape[0] >= 16
                and arr.shape[1] >= 16
            )
            if use_i8:
                q, scales = _quantize_i8_row(arr)
                f.write(struct.pack("<BB", 1, 2))
                f.write(struct.pack("<2I", arr.shape[0], arr.shape[1]))
                payload = q.tobytes() + scales.astype("<f4").tobytes()
                f.write(struct.pack("<I", len(payload)))
                f.write(payload)
            else:
                f.write(struct.pack("<BB", 0, arr.ndim))
                for dim in arr.shape:
                    f.write(struct.pack("<I", dim))
                payload = arr.astype("<f4").tobytes()
                f.write(struct.pack("<I", len(payload)))
                f.write(payload)


@torch.no_grad()
def export_dict_cache_szdc(
    model: SuzuriModel,
    tokenizer: Tokenizer,
    skk_dict: SkkDictionary,
    path: str | Path,
    freq_priors: dict[tuple[str, str], float] | None = None,
    batch_size: int = 1024,
    device: str = "cpu",
) -> tuple[int, int]:
    """SKK 辞書全候補（頻出送り展開含む）とコーパス頻度テーブルを `SZDC0003` へ書き出す。"""
    model.eval()
    unique_items: dict[int, tuple[str, str | None, int, str | None]] = {}

    for _reading, cands in skk_dict.okuri_nasi.items():
        for c in cands:
            kind = infer_nasi_kind(c.surface, c.annotation)
            k = candidate_key_hash(c.surface, None, kind, c.annotation)
            if k not in unique_items:
                unique_items[k] = (c.surface, None, kind, c.annotation)

    for reading, cands in skk_dict.okuri_ari.items():
        head = reading[-1] if reading else ""
        suffixes = _COMMON_OKURI_BY_HEAD.get(head, [])
        for c in cands:
            k0 = candidate_key_hash(c.surface, None, KIND_OKURI_ARI, c.annotation)
            if k0 not in unique_items:
                unique_items[k0] = (c.surface, None, KIND_OKURI_ARI, c.annotation)
            if any(is_cjk_ideograph(ch) or is_katakana(ch) for ch in c.surface):
                for ok in suffixes:
                    if annotation_conflicts_with_okuri(c.surface, c.annotation, ok):
                        continue
                    surf = f"{c.surface}{ok}"
                    k1 = candidate_key_hash(surf, ok, KIND_OKURI_ARI, c.annotation)
                    if k1 not in unique_items:
                        unique_items[k1] = (surf, ok, KIND_OKURI_ARI, c.annotation)

    keys_list = sorted(unique_items.keys())
    entries: dict[int, tuple[float, np.ndarray]] = {}

    for start in range(0, len(keys_list), batch_size):
        batch_keys = keys_list[start : start + batch_size]
        encoded = [
            tokenizer.encode_candidate(
                *unique_items[k], max_tokens=model.config.max_cand_tokens
            )
            for k in batch_keys
        ]
        max_len = max((len(seq) for seq in encoded), default=1) or 1
        ids = torch.zeros((len(batch_keys), max_len), dtype=torch.long, device=device)
        mask = torch.zeros((len(batch_keys), max_len), dtype=torch.bool, device=device)
        for i, seq in enumerate(encoded):
            if seq:
                ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                mask[i, : len(seq)] = True

        emb = model.tok_embed(ids)
        vecs = model.cand_encoder(emb, mask).float().cpu().numpy()
        for k, vec in zip(batch_keys, vecs):
            max_abs = float(np.max(np.abs(vec)))
            scale = max_abs / 127.0 if max_abs > 1e-8 else 1.0
            q = np.clip(np.round(vec / scale), -127, 127).astype(np.int8)
            entries[k] = (scale, q)
        done = min(start + batch_size, len(keys_list))
        if done % 102_400 == 0 or done == len(keys_list):
            print(f"[export_szdc] encoded {done:,}/{len(keys_list):,} entries", flush=True)

    # コーパス条件付き頻度テーブルをハッシュソートして格納 (1 byte / entry)
    freq_map: dict[int, int] = {}
    if freq_priors:
        for (r, s), val in freq_priors.items():
            u8 = int(round(max(0.0, min(1.0, val)) * 255.0))
            freq_map[reading_surface_hash(r, s)] = u8
    sorted_freq_keys = sorted(freq_map.keys())

    with open(path, "wb") as f:
        f.write(CACHE_MAGIC)
        f.write(
            struct.pack(
                "<QHIIH",
                tokenizer.fingerprint,
                model.config.d_embed,
                len(keys_list),
                len(sorted_freq_keys),
                0,
            )
        )
        for k in keys_list:
            scale, _ = entries[k]
            f.write(struct.pack("<Qf", k, scale))
        for k in keys_list:
            _, q = entries[k]
            f.write(q.tobytes())
        for fk in sorted_freq_keys:
            f.write(struct.pack("<QB", fk, freq_map[fk]))
    return len(keys_list), len(sorted_freq_keys)


DELTA_LM_MAGIC = b"SZNN0005"


def export_delta_lm_sznn(
    model,
    vocab_fingerprint: int,
    path: str | Path,
    quantize_i8: bool = True,
    freq_scale: float = 1.0,
    rank_scale: float = 0.25,
    max_ctx_tokens: int = 512,
) -> None:
    """`SuzuriDeltaLM` (v5) を Pure-Rust `.sznn` (`SZNN0005`, INT8 ~22 MB) として書き出す。"""
    cfg = model.config
    sd = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}
    tensors: dict[str, np.ndarray] = {}

    tensors["tok_embed.weight"] = sd["tok_embed.weight"]
    tensors["final_norm"] = sd["final_norm"]
    tensors["prior.freq_scale"] = np.array([freq_scale], dtype=np.float32)
    tensors["prior.rank_scale"] = np.array([rank_scale], dtype=np.float32)

    for i in range(cfg.n_layers):
        p = f"layers.{i}"
        q = f"layer.{i}"
        tensors[f"{q}.norm1"] = sd[f"{p}.norm1"]
        for name in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "gate_proj.weight", "o_proj.weight"):
            tensors[f"{q}.{name}"] = sd[f"{p}.{name}"]
        for cname in ("q_conv", "k_conv", "v_conv"):
            tensors[f"{q}.{cname}.w"] = sd[f"{p}.{cname}.conv.weight"].squeeze(1)
            tensors[f"{q}.{cname}.b"] = sd[f"{p}.{cname}.conv.bias"]
        for gname in ("alpha_proj.weight", "alpha_proj.bias", "beta_proj.weight", "beta_proj.bias"):
            tensors[f"{q}.{gname}"] = sd[f"{p}.{gname}"]
        tensors[f"{q}.norm2"] = sd[f"{p}.norm2"]
        tensors[f"{q}.ffn_gate.weight"] = sd[f"{p}.ffn_gate.weight"]
        tensors[f"{q}.ffn_up.weight"] = sd[f"{p}.ffn_up.weight"]
        tensors[f"{q}.ffn_down.weight"] = sd[f"{p}.ffn_down.weight"]

    with open(path, "wb") as f:
        f.write(DELTA_LM_MAGIC)
        f.write(struct.pack("<Q", vocab_fingerprint))
        f.write(
            struct.pack(
                "<8I",
                cfg.vocab_size,
                cfg.d_model,
                cfg.n_layers,
                cfg.n_heads,
                cfg.ffn_hidden,
                cfg.conv_kernel,
                max_ctx_tokens,
                0,
            )
        )
        names = sorted(tensors.keys())
        f.write(struct.pack("<I", len(names)))

        for name in names:
            arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
            nb = name.encode("utf-8")
            f.write(struct.pack("<H", len(nb)))
            f.write(nb)

            use_i8 = (
                quantize_i8
                and arr.ndim == 2
                and name.endswith(".weight")
                and arr.shape[0] >= 16
                and arr.shape[1] >= 16
            )
            if use_i8:
                qv, scales = _quantize_i8_row(arr)
                f.write(struct.pack("<BB", 1, 2))
                f.write(struct.pack("<2I", arr.shape[0], arr.shape[1]))
                payload = qv.tobytes() + scales.astype("<f4").tobytes()
                f.write(struct.pack("<I", len(payload)))
                f.write(payload)
            else:
                f.write(struct.pack("<BB", 0, arr.ndim))
                for dim in arr.shape:
                    f.write(struct.pack("<I", dim))
                payload = arr.astype("<f4").tobytes()
                f.write(struct.pack("<I", len(payload)))
                f.write(payload)


def export_freq_only_szdc(
    vocab_fingerprint: int,
    d_embed: int,
    path: str | Path,
    freq_priors: dict[tuple[str, str], float],
) -> int:
    """v5 用の軽量頻度テーブル専用 `SZDC0003`（候補埋め込み 0 件、約 1.1 MB）を書き出す。"""
    freq_map: dict[int, int] = {}
    for (r, s), val in freq_priors.items():
        u8 = int(round(max(0.0, min(1.0, val)) * 255.0))
        freq_map[reading_surface_hash(r, s)] = u8
    sorted_freq_keys = sorted(freq_map.keys())

    with open(path, "wb") as f:
        f.write(CACHE_MAGIC)
        f.write(
            struct.pack(
                "<QHIIH",
                vocab_fingerprint,
                d_embed,
                0,
                len(sorted_freq_keys),
                0,
            )
        )
        for fk in sorted_freq_keys:
            f.write(struct.pack("<QB", fk, freq_map[fk]))
    return len(sorted_freq_keys)
