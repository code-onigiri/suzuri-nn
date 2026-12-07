"""suzuri-nn v6: 双方向読みEncoder + 候補辺スコア U(e) + 出力隣接接続 T(prev, e) + 完全バッチ並列 DAG CRF 学習＆評価。

推論と 100% 同一の Rust 凍結ラティス (`SZDG0001`) を読み込み、
- Model A (`unary`): 双方向読みEncoder + 左文脈 + 辺スコア U(e) -> 厳密 Viterbi
- Model B (`trans`): Model A + 出力側隣接辺遷移 T(prev, e)（低ランク表層内積 + 接続クラス + Bigram特徴）-> 厳密 Viterbi
を **完全バッチ並列 GPU DP (`[B, K_in, K_out]`)** で 30〜50倍高速に学習し、
`AJIMEE-Bench v2 (dev / legacy_v1)` の公式 `Acc@1 (norm_width)` と `MinCER` を計測する。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

DAG_MAGIC = b"SZDG0001"
READ_VOCAB_SIZE = 137
NUM_ORIGINS = 7
NUM_CLASSES = 9
EDGE_FEAT_DIM = 8
MAX_READ_LEN = 128
MAX_LEFT_TOKS = 64
MAX_SURF_TOKS = 8

_FULLWIDTH = "".join(chr(c) for c in range(0xFF01, 0xFF5F))
_HALFWIDTH = "".join(chr(c - 0xFEE0) for c in range(0xFF01, 0xFF5F))
_WIDTH_TABLE = str.maketrans(_FULLWIDTH, _HALFWIDTH)


def normalize_width(s: str) -> str:
    return s.translate(_WIDTH_TABLE)


def levenshtein_cer(ref: str, hyp: str) -> float:
    m = len(ref)
    if m == 0:
        return 1.0
    prev = list(range(m + 1))
    for hc in hyp:
        cur = [prev[0] + 1]
        for j, rc in enumerate(ref, 1):
            cost = 0 if rc == hc else 1
            cur.append(min(prev[j - 1] + cost, prev[j] + 1, cur[j - 1] + 1))
        prev = cur
    return prev[m] / m


def min_cer(refs: list[str], hyp: str) -> float:
    return min(levenshtein_cer(r, hyp) for r in refs)


# ============================================================================
# 高速 SZDG0001 バイナリローダ
# ============================================================================


def load_szdg(path: str | Path, max_samples: int | None = None) -> list[dict[str, Any]]:
    data = Path(path).read_bytes()
    mv = memoryview(data)
    assert bytes(mv[:8]) == DAG_MAGIC, f"Invalid magic in {path}"
    (num_samples,) = struct.unpack_from("<I", mv, 8)
    if max_samples is not None:
        num_samples = min(num_samples, max_samples)
    off = 12
    out: list[dict[str, Any]] = []

    bi_dtype = np.dtype([("u", "<u2"), ("v", "<u2"), ("c", "<f4")])
    unpack_h = struct.Struct("<H").unpack_from
    unpack_i = struct.Struct("<I").unpack_from
    unpack_hh = struct.Struct("<HH").unpack_from
    unpack_edge = struct.Struct("<HHBBB").unpack_from

    for _ in range(num_samples):
        split = mv[off]
        off += 1
        (read_len,) = unpack_h(mv, off)
        off += 2
        read_ids = np.frombuffer(mv[off : off + read_len], dtype=np.uint8).copy()
        off += read_len

        (left_len,) = unpack_h(mv, off)
        off += 2
        left_toks = np.frombuffer(mv[off : off + left_len * 2], dtype="<u2").astype(np.int64)
        off += left_len * 2

        (n_edges,) = unpack_h(mv, off)
        off += 2
        pos = np.empty(n_edges, dtype=np.int32)
        end = np.empty(n_edges, dtype=np.int32)
        orig = np.empty(n_edges, dtype=np.int64)
        cls = np.empty(n_edges, dtype=np.int64)
        surf_toks = np.zeros((n_edges, MAX_SURF_TOKS), dtype=np.int64)
        surf_tlen = np.empty(n_edges, dtype=np.int64)
        feats = np.empty((n_edges, EDGE_FEAT_DIM), dtype=np.float32)

        for e in range(n_edges):
            p, en, og, cl, sl = unpack_edge(mv, off)
            off += 7
            pos[e] = p
            end[e] = en
            orig[e] = og
            cls[e] = cl
            surf_tlen[e] = sl if sl > 0 else 1
            if sl > 0:
                surf_toks[e, :sl] = np.frombuffer(mv[off : off + sl * 2], dtype="<u2")
                off += sl * 2
            feats[e] = np.frombuffer(mv[off : off + 32], dtype="<f4")
            off += 32

        (n_bi,) = unpack_i(mv, off)
        off += 4
        if n_bi > 0:
            bi_raw = np.frombuffer(mv[off : off + n_bi * 8], dtype=bi_dtype)
            bi_u = bi_raw["u"].astype(np.int32)
            bi_v = bi_raw["v"].astype(np.int32)
            bi_c = bi_raw["c"].astype(np.float32)
            off += n_bi * 8
        else:
            bi_u = np.empty(0, dtype=np.int32)
            bi_v = np.empty(0, dtype=np.int32)
            bi_c = np.empty(0, dtype=np.float32)

        (n_gold_nodes, n_gold_arcs) = unpack_hh(mv, off)
        off += 4
        if n_gold_arcs > 0:
            g_raw = np.frombuffer(mv[off : off + n_gold_arcs * 6], dtype="<u2").reshape(n_gold_arcs, 3)
            gold_u = g_raw[:, 0].astype(np.int32)
            gold_v = g_raw[:, 1].astype(np.int32)
            gold_eid = g_raw[:, 2].astype(np.int32)
            off += n_gold_arcs * 6
        else:
            gold_u = np.empty(0, dtype=np.int32)
            gold_v = np.empty(0, dtype=np.int32)
            gold_eid = np.empty(0, dtype=np.int32)

        has_eval = mv[off]
        off += 1
        rec: dict[str, Any] = {
            "split": split,
            "read_len": read_len,
            "read_ids": read_ids,
            "left_toks": left_toks,
            "n_edges": n_edges,
            "pos": pos,
            "end": end,
            "orig": orig,
            "cls": cls,
            "surf_toks": surf_toks,
            "surf_tlen": surf_tlen,
            "feats": feats,
            "bi_u": bi_u,
            "bi_v": bi_v,
            "bi_c": bi_c,
            "n_gold_nodes": n_gold_nodes,
            "gold_u": gold_u,
            "gold_v": gold_v,
            "gold_eid": gold_eid,
        }
        if has_eval:
            (ilen,) = unpack_h(mv, off)
            off += 2
            rec["index"] = bytes(mv[off : off + ilen]).decode("utf-8")
            off += ilen
            surfs: list[str] = []
            for _ in range(n_edges):
                (slen,) = unpack_h(mv, off)
                off += 2
                surfs.append(bytes(mv[off : off + slen]).decode("utf-8"))
                off += slen
            rec["surfaces"] = surfs
            (n_refs,) = unpack_h(mv, off)
            off += 2
            refs: list[str] = []
            for _ in range(n_refs):
                (rlen,) = unpack_h(mv, off)
                off += 2
                refs.append(bytes(mv[off : off + rlen]).decode("utf-8"))
                off += rlen
            rec["refs"] = refs
        out.append(rec)

    return out


# ============================================================================
# モデル定義: SuzuriV6LatticeModel
# ============================================================================


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


class BiTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.05):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn_mask = key_pad_mask[:, None, None, :] if key_pad_mask is not None else None
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        attn = attn.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.drop(self.o_proj(attn))
        h2 = self.norm2(x)
        ff = self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x + self.drop(ff)


class SuzuriV6LatticeModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 16384,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_read_layers: int = 2,
        n_ctx_layers: int = 2,
        d_edge_hidden: int = 192,
        d_trans: int = 16,
        mode: str = "trans",
        dropout: float = 0.05,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_trans = d_trans
        self.mode = mode

        self.tok_embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.ctx_pos_embed = nn.Embedding(MAX_LEFT_TOKS, d_model)
        self.empty_ctx_vec = nn.Parameter(torch.zeros(2, d_model))
        self.ctx_blocks = nn.ModuleList(
            [BiTransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_ctx_layers)]
        )
        self.ctx_norm = RMSNorm(d_model)

        self.read_embed = nn.Embedding(READ_VOCAB_SIZE, d_model, padding_idx=0)
        self.read_pos_embed = nn.Embedding(MAX_READ_LEN + 2, d_model)
        self.read_blocks = nn.ModuleList(
            [BiTransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_read_layers)]
        )
        self.read_norm = RMSNorm(d_model)

        self.bos_read_vec = nn.Parameter(torch.zeros(d_model))
        self.eos_read_vec = nn.Parameter(torch.zeros(d_model))

        self.orig_embed = nn.Embedding(NUM_ORIGINS, 16)
        self.cls_embed = nn.Embedding(NUM_CLASSES, 16)
        edge_in_dim = 7 * d_model + 16 + 16 + EDGE_FEAT_DIM
        self.edge_fc1 = nn.Linear(edge_in_dim, d_edge_hidden)
        self.edge_norm = RMSNorm(d_edge_hidden)
        self.edge_drop = nn.Dropout(dropout)
        self.edge_u_head = nn.Linear(d_edge_hidden, 1)

        self.w_uni = nn.Parameter(torch.tensor(1.0))
        self.w_extra = nn.Parameter(torch.tensor(1.0))

        self.w_cls_trans = nn.Parameter(torch.zeros(NUM_CLASSES + 1, NUM_CLASSES + 1))
        self.w_bi_scale = nn.Parameter(torch.tensor(1.0))
        self.w_backoff = nn.Parameter(torch.tensor(1.45))
        self.w_eos_bi = nn.Parameter(torch.tensor(0.25))
        self.w_eos_backoff = nn.Parameter(torch.tensor(0.80))

        self.trans_out_proj = nn.Linear(d_edge_hidden, d_trans, bias=False)
        self.trans_in_proj = nn.Linear(d_edge_hidden, d_trans, bias=False)
        self.bos_trans_out = nn.Parameter(torch.zeros(d_trans))
        self.eos_trans_in = nn.Parameter(torch.zeros(d_trans))

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.tok_embed.weight, std=0.04)
        with torch.no_grad():
            self.tok_embed.weight[0].zero_()
        nn.init.normal_(self.read_embed.weight, std=0.04)
        nn.init.normal_(self.ctx_pos_embed.weight, std=0.02)
        nn.init.normal_(self.read_pos_embed.weight, std=0.02)
        nn.init.zeros_(self.edge_u_head.weight)
        nn.init.zeros_(self.edge_u_head.bias)
        nn.init.normal_(self.trans_out_proj.weight, std=0.02)
        nn.init.normal_(self.trans_in_proj.weight, std=0.02)

    def init_tok_embed_from_v5(self, v5_ckpt_path: str | Path) -> None:
        p = Path(v5_ckpt_path)
        if p.suffix == ".sznn":
            from .v7_clm import load_delta_lm_state_from_sznn

            _cfg, sd = load_delta_lm_state_from_sznn(p)
        else:
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            sd = ckpt.get("model", ckpt)
        w_v5 = sd["tok_embed.weight"].float()
        v_copy = min(w_v5.shape[0], self.vocab_size)
        if w_v5.shape[1] == self.d_model:
            proj = w_v5[:v_copy]
        else:
            w_sub = w_v5[:v_copy]
            mean = w_sub.mean(dim=0, keepdim=True)
            _, _, vh = torch.linalg.svd(w_sub - mean, full_matrices=False)
            proj = (w_sub - mean) @ vh[: self.d_model].T
            proj = proj * (0.05 / proj.std().clamp_min(1e-6))
        with torch.no_grad():
            self.tok_embed.weight[:v_copy].copy_(proj)
            self.tok_embed.weight[0].zero_()
        print(f"[v6] Initialized tok_embed ({v_copy}x{self.d_model}) from v5-G1 SVD: {v5_ckpt_path}", flush=True)

    def encode_batch(
        self,
        read_ids: torch.Tensor,
        read_lens: torch.Tensor,
        left_toks: torch.Tensor,
        left_lens: torch.Tensor,
    ) -> torch.Tensor:
        B, L_max = read_ids.shape
        device = read_ids.device

        C_max = left_toks.shape[1]
        if C_max > 0 and (left_lens > 0).any():
            c_mask = torch.arange(C_max, device=device)[None, :] < left_lens[:, None]
            c_pos = torch.arange(C_max, device=device)[None, :]
            c_emb = self.tok_embed(left_toks) + self.ctx_pos_embed(c_pos)
            safe_mask = c_mask.clone()
            has_ctx = left_lens > 0
            safe_mask[~has_ctx, 0] = True
            h_c = c_emb
            for blk in self.ctx_blocks:
                h_c = blk(h_c, safe_mask)
            h_c = self.ctx_norm(h_c)
            c_mask_f = c_mask.float().unsqueeze(-1)
            c_mean = (h_c * c_mask_f).sum(dim=1) / c_mask_f.sum(dim=1).clamp_min(1.0)
            last_idx = (left_lens - 1).clamp_min(0)
            c_last = h_c[torch.arange(B, device=device), last_idx]
            ctx_pair = torch.stack([c_mean, c_last], dim=1)
            empty_exp = self.empty_ctx_vec.unsqueeze(0).expand(B, -1, -1)
            ctx_pair = torch.where(has_ctx[:, None, None], ctx_pair, empty_exp)
        else:
            ctx_pair = self.empty_ctx_vec.unsqueeze(0).expand(B, -1, -1)

        r_emb = self.read_embed(read_ids)
        x = torch.cat([ctx_pair, r_emb], dim=1)
        pos_ids = torch.arange(L_max + 2, device=device)[None, :]
        x = x + self.read_pos_embed(pos_ids)
        r_mask = torch.arange(L_max, device=device)[None, :] < read_lens[:, None]
        full_mask = torch.cat([torch.ones(B, 2, dtype=torch.bool, device=device), r_mask], dim=1)
        for blk in self.read_blocks:
            x = blk(x, full_mask)
        x = self.read_norm(x)
        return x[:, 2:, :]

    def score_edges_flat(
        self,
        h_read: torch.Tensor,
        read_lens: torch.Tensor,
        batch_idx: torch.Tensor,
        pos: torch.Tensor,
        end: torch.Tensor,
        orig: torch.Tensor,
        cls: torch.Tensor,
        surf_toks: torch.Tensor,
        surf_tlen: torch.Tensor,
        feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L_max, D = h_read.shape
        device = h_read.device

        csum = torch.zeros(B, L_max + 1, D, device=device, dtype=h_read.dtype)
        csum[:, 1:, :] = h_read.cumsum(dim=1)
        span_len = (end - pos).clamp_min(1).float().unsqueeze(-1)
        h_mean = (csum[batch_idx, end] - csum[batch_idx, pos]) / span_len

        h_start = h_read[batch_idx, pos]
        h_end = h_read[batch_idx, (end - 1).clamp_min(0)]

        prev_idx = (pos - 1).clamp_min(0)
        h_prev = torch.where(
            (pos > 0).unsqueeze(-1),
            h_read[batch_idx, prev_idx],
            self.bos_read_vec.unsqueeze(0),
        )
        rlen_e = read_lens[batch_idx]
        next_idx = end.clamp_max(L_max - 1)
        h_next = torch.where(
            (end < rlen_e).unsqueeze(-1),
            h_read[batch_idx, next_idx],
            self.eos_read_vec.unsqueeze(0),
        )

        s_emb = self.tok_embed(surf_toks)
        s_mask = (
            torch.arange(MAX_SURF_TOKS, device=device)[None, :] < surf_tlen[:, None]
        ).float().unsqueeze(-1)
        surf_mean = (s_emb * s_mask).sum(dim=1) / surf_tlen.float().unsqueeze(-1)
        surf_first = s_emb[:, 0, :]

        o_emb = self.orig_embed(orig)
        c_emb = self.cls_embed(cls)

        x_edge = torch.cat(
            [h_start, h_end, h_mean, h_prev, h_next, surf_mean, surf_first, o_emb, c_emb, feats],
            dim=-1,
        )
        h_edge = self.edge_drop(F.silu(self.edge_norm(self.edge_fc1(x_edge))))

        u_neural = self.edge_u_head(h_edge).squeeze(-1)
        u_base = -self.w_uni * (feats[:, 0] * 20.0) - self.w_extra * (feats[:, 7] * 5.0)
        u_scores = u_neural + u_base

        if self.mode == "trans":
            scale = 1.0 / math.sqrt(self.d_trans)
            v_out = self.trans_out_proj(h_edge) * scale
            v_in = self.trans_in_proj(h_edge) * scale
        else:
            v_out = torch.empty(0, device=device)
            v_in = torch.empty(0, device=device)

        return u_scores, v_out, v_in


# ============================================================================
# 完全バッチ並列 GPU DP 用の高速 CPU Collate & Batched DAG CRF Loss
# ============================================================================


class DagDataset(Dataset):
    def __init__(self, recs: list[dict[str, Any]]):
        self.recs = recs

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.recs[idx]


def make_collate_fn(mode: str, include_dp: bool = True):
    """DataLoader ワーカー内で CPU 上のバッチ DP 配列を一括パックする Collate 関数。"""

    def collate_fn(recs: list[dict[str, Any]]) -> dict[str, Any]:
        B = len(recs)
        L_max = max(r["read_len"] for r in recs)
        C_max = max((len(r["left_toks"]) for r in recs), default=0)

        read_ids = np.zeros((B, L_max), dtype=np.int64)
        read_lens = np.zeros(B, dtype=np.int64)
        left_toks = np.zeros((B, max(C_max, 1)), dtype=np.int64)
        left_lens = np.zeros(B, dtype=np.int64)

        batch_idx_l, pos_l, end_l, orig_l, cls_l, stoks_l, stlen_l, feats_l = [], [], [], [], [], [], [], []
        edge_offsets = [0]

        for b, r in enumerate(recs):
            rl = r["read_len"]
            read_ids[b, :rl] = r["read_ids"]
            read_lens[b] = rl
            ll = len(r["left_toks"])
            if ll > 0:
                left_toks[b, :ll] = r["left_toks"]
            left_lens[b] = ll
            ne = r["n_edges"]
            batch_idx_l.append(np.full(ne, b, dtype=np.int64))
            pos_l.append(r["pos"].astype(np.int64))
            end_l.append(r["end"].astype(np.int64))
            orig_l.append(r["orig"])
            cls_l.append(r["cls"])
            stoks_l.append(r["surf_toks"])
            stlen_l.append(r["surf_tlen"])
            feats_l.append(r["feats"])
            edge_offsets.append(edge_offsets[-1] + ne)

        E_tot = edge_offsets[-1]
        out: dict[str, Any] = {
            "read_ids": torch.from_numpy(read_ids),
            "read_lens": torch.from_numpy(read_lens),
            "left_toks": torch.from_numpy(left_toks),
            "left_lens": torch.from_numpy(left_lens),
            "batch_idx": torch.from_numpy(np.concatenate(batch_idx_l)),
            "pos": torch.from_numpy(np.concatenate(pos_l)),
            "end": torch.from_numpy(np.concatenate(end_l)),
            "orig": torch.from_numpy(np.concatenate(orig_l)),
            "cls": torch.from_numpy(np.concatenate(cls_l)),
            "surf_toks": torch.from_numpy(np.concatenate(stoks_l, axis=0)),
            "surf_tlen": torch.from_numpy(np.concatenate(stlen_l)),
            "feats": torch.from_numpy(np.concatenate(feats_l, axis=0)),
            "edge_offsets": edge_offsets,
            "E_tot": E_tot,
        }
        if not include_dp:
            return out

        # 各サンプルのトポロジーを収集してバッチ並列 DP 用テンソルをパック
        per_out: list[list[list[int]]] = []
        per_in: list[list[list[int]]] = []
        per_g_in: list[list[list[tuple[int, int]]]] = []
        per_a_start: list[list[list[int]]] = []
        per_a_end: list[list[list[int]]] = []
        g_nodes_arr = np.zeros(B, dtype=np.int64)
        k_in_max = 1
        k_out_max = 1
        g_max = 2
        kg_in_max = 1
        kg_out_max = 1
        arc_offsets = [0]

        for b, r in enumerate(recs):
            rl = r["read_len"]
            ne = r["n_edges"]
            pos_r = r["pos"]
            end_r = r["end"]
            o_p: list[list[int]] = [[] for _ in range(rl)]
            i_p: list[list[int]] = [[] for _ in range(rl + 1)]
            for eid in range(ne):
                o_p[pos_r[eid]].append(eid)
                i_p[end_r[eid]].append(eid)
            for lst in o_p:
                if len(lst) > k_out_max:
                    k_out_max = len(lst)
            for lst in i_p:
                if len(lst) > k_in_max:
                    k_in_max = len(lst)
            per_out.append(o_p)
            per_in.append(i_p)

            ngn = r["n_gold_nodes"]
            g_nodes_arr[b] = ngn
            if ngn > g_max:
                g_max = ngn
            gu = r["gold_u"]
            gv = r["gold_v"]
            ge = r["gold_eid"]
            gi: list[list[tuple[int, int]]] = [[] for _ in range(ngn)]
            a_st: list[list[int]] = [[] for _ in range(ngn)]
            a_en: list[list[int]] = [[] for _ in range(ngn)]
            for ai in range(len(ge)):
                u_n = int(gu[ai])
                v_n = int(gv[ai])
                gi[v_n].append((u_n, int(ge[ai])))
                a_st[u_n].append(ai)
                a_en[v_n].append(ai)
            for lst in a_st:
                if len(lst) > kg_out_max:
                    kg_out_max = len(lst)
            for lst in a_en:
                if len(lst) > kg_in_max:
                    kg_in_max = len(lst)
            per_g_in.append(gi)
            per_a_start.append(a_st)
            per_a_end.append(a_en)
            arc_offsets.append(arc_offsets[-1] + len(ge))

        A_tot = arc_offsets[-1]

        if mode == "unary":
            # Full DAG: [B, L_max + 1, K_in]
            in_eids = np.full((B, L_max + 1, k_in_max), E_tot, dtype=np.int64)
            in_srcs = np.zeros((B, L_max + 1, k_in_max), dtype=np.int64)
            for b, r in enumerate(recs):
                eoff = edge_offsets[b]
                pos_r = r["pos"]
                for p, lst in enumerate(per_in[b]):
                    for k_i, eid in enumerate(lst):
                        in_eids[b, p, k_i] = eoff + eid
                        in_srcs[b, p, k_i] = pos_r[eid]

            # Gold sub-DAG: [B, G_max, K_g_in]
            g_eids = np.full((B, g_max, kg_in_max), E_tot, dtype=np.int64)
            g_srcs = np.zeros((B, g_max, kg_in_max), dtype=np.int64)
            for b, r in enumerate(recs):
                eoff = edge_offsets[b]
                for v_n, lst in enumerate(per_g_in[b]):
                    for k_i, (u_n, eid) in enumerate(lst):
                        g_eids[b, v_n, k_i] = eoff + eid
                        g_srcs[b, v_n, k_i] = u_n

            out["u_in_eids"] = torch.from_numpy(in_eids)
            out["u_in_srcs"] = torch.from_numpy(in_srcs)
            out["u_g_eids"] = torch.from_numpy(g_eids)
            out["u_g_srcs"] = torch.from_numpy(g_srcs)
            out["g_nodes"] = torch.from_numpy(g_nodes_arr)
            return out

        # ---- mode == "trans": 完全バッチ並列隣接遷移 DP テンソル ----
        bos_out_e = np.full((B, k_out_max), E_tot, dtype=np.int64)
        bos_bi_hit = np.zeros((B, k_out_max), dtype=np.float32)
        bos_bi_val = np.zeros((B, k_out_max), dtype=np.float32)

        pos_in_e = np.full((B, L_max, k_in_max), E_tot, dtype=np.int64)
        pos_out_e = np.full((B, L_max, k_out_max), E_tot, dtype=np.int64)
        pos_bi_hit = np.zeros((B, L_max, k_in_max, k_out_max), dtype=np.float32)
        pos_bi_val = np.zeros((B, L_max, k_in_max, k_out_max), dtype=np.float32)

        eos_in_e = np.full((B, k_in_max), E_tot, dtype=np.int64)
        eos_bi_hit = np.zeros((B, k_in_max), dtype=np.float32)
        eos_bi_val = np.zeros((B, k_in_max), dtype=np.float32)

        # Gold sub-DAG (arc-based)
        g_bos_a = np.full((B, kg_out_max), A_tot, dtype=np.int64)
        g_bos_e = np.full((B, kg_out_max), E_tot, dtype=np.int64)
        g_bos_bh = np.zeros((B, kg_out_max), dtype=np.float32)
        g_bos_bv = np.zeros((B, kg_out_max), dtype=np.float32)

        g_in_a = np.full((B, g_max, kg_in_max), A_tot, dtype=np.int64)
        g_in_e = np.full((B, g_max, kg_in_max), E_tot, dtype=np.int64)
        g_out_a = np.full((B, g_max, kg_out_max), A_tot, dtype=np.int64)
        g_out_e = np.full((B, g_max, kg_out_max), E_tot, dtype=np.int64)
        g_bh = np.zeros((B, g_max, kg_in_max, kg_out_max), dtype=np.float32)
        g_bv = np.zeros((B, g_max, kg_in_max, kg_out_max), dtype=np.float32)

        g_eos_a = np.full((B, kg_in_max), A_tot, dtype=np.int64)
        g_eos_e = np.full((B, kg_in_max), E_tot, dtype=np.int64)
        g_eos_bh = np.zeros((B, kg_in_max), dtype=np.float32)
        g_eos_bv = np.zeros((B, kg_in_max), dtype=np.float32)

        for b, r in enumerate(recs):
            eoff = edge_offsets[b]
            aoff = arc_offsets[b]
            rl = r["read_len"]
            ne = r["n_edges"]
            bos_id = ne
            eos_id = ne + 1
            bi_map: dict[tuple[int, int], float] = {}
            for bu, bv, bc in zip(r["bi_u"], r["bi_v"], r["bi_c"]):
                bi_map[(int(bu), int(bv))] = float(bc)

            # BOS -> pos=0
            for jo, eid in enumerate(per_out[b][0]):
                bos_out_e[b, jo] = eoff + eid
                bc = bi_map.get((bos_id, eid))
                if bc is not None:
                    bos_bi_hit[b, jo] = 1.0
                    bos_bi_val[b, jo] = bc

            # 内部 p = 1..rl-1
            for p in range(1, rl):
                in_l = per_in[b][p]
                out_l = per_out[b][p]
                if not in_l or not out_l:
                    continue
                for ii, pe in enumerate(in_l):
                    pos_in_e[b, p, ii] = eoff + pe
                for jo, oe in enumerate(out_l):
                    pos_out_e[b, p, jo] = eoff + oe
                for ii, pe in enumerate(in_l):
                    for jo, oe in enumerate(out_l):
                        bc = bi_map.get((pe, oe))
                        if bc is not None:
                            pos_bi_hit[b, p, ii, jo] = 1.0
                            pos_bi_val[b, p, ii, jo] = bc

            # end=rl -> EOS
            for ii, pe in enumerate(per_in[b][rl]):
                eos_in_e[b, ii] = eoff + pe
                bc = bi_map.get((pe, eos_id))
                if bc is not None:
                    eos_bi_hit[b, ii] = 1.0
                    eos_bi_val[b, ii] = bc

            # Gold sub-DAG
            ngn = r["n_gold_nodes"]
            ge = r["gold_eid"]
            if ngn >= 2 and len(ge) > 0:
                for jo, ai in enumerate(per_a_start[b][0]):
                    eid = int(ge[ai])
                    g_bos_a[b, jo] = aoff + ai
                    g_bos_e[b, jo] = eoff + eid
                    bc = bi_map.get((bos_id, eid))
                    if bc is not None:
                        g_bos_bh[b, jo] = 1.0
                        g_bos_bv[b, jo] = bc

                for gn in range(1, ngn - 1):
                    in_a = per_a_end[b][gn]
                    out_a = per_a_start[b][gn]
                    if not in_a or not out_a:
                        continue
                    for ii, ai in enumerate(in_a):
                        g_in_a[b, gn, ii] = aoff + ai
                        g_in_e[b, gn, ii] = eoff + int(ge[ai])
                    for jo, ao in enumerate(out_a):
                        g_out_a[b, gn, jo] = aoff + ao
                        g_out_e[b, gn, jo] = eoff + int(ge[ao])
                    for ii, ai in enumerate(in_a):
                        pe = int(ge[ai])
                        for jo, ao in enumerate(out_a):
                            oe = int(ge[ao])
                            bc = bi_map.get((pe, oe))
                            if bc is not None:
                                g_bh[b, gn, ii, jo] = 1.0
                                g_bv[b, gn, ii, jo] = bc

                for ii, ai in enumerate(per_a_end[b][ngn - 1]):
                    pe = int(ge[ai])
                    g_eos_a[b, ii] = aoff + ai
                    g_eos_e[b, ii] = eoff + pe
                    bc = bi_map.get((pe, eos_id))
                    if bc is not None:
                        g_eos_bh[b, ii] = 1.0
                        g_eos_bv[b, ii] = bc

        out.update(
            {
                "A_tot": A_tot,
                "g_nodes": torch.from_numpy(g_nodes_arr),
                "bos_out_e": torch.from_numpy(bos_out_e),
                "bos_bi_hit": torch.from_numpy(bos_bi_hit),
                "bos_bi_val": torch.from_numpy(bos_bi_val),
                "pos_in_e": torch.from_numpy(pos_in_e),
                "pos_out_e": torch.from_numpy(pos_out_e),
                "pos_bi_hit": torch.from_numpy(pos_bi_hit),
                "pos_bi_val": torch.from_numpy(pos_bi_val),
                "eos_in_e": torch.from_numpy(eos_in_e),
                "eos_bi_hit": torch.from_numpy(eos_bi_hit),
                "eos_bi_val": torch.from_numpy(eos_bi_val),
                "g_bos_a": torch.from_numpy(g_bos_a),
                "g_bos_e": torch.from_numpy(g_bos_e),
                "g_bos_bh": torch.from_numpy(g_bos_bh),
                "g_bos_bv": torch.from_numpy(g_bos_bv),
                "g_in_a": torch.from_numpy(g_in_a),
                "g_in_e": torch.from_numpy(g_in_e),
                "g_out_a": torch.from_numpy(g_out_a),
                "g_out_e": torch.from_numpy(g_out_e),
                "g_bh": torch.from_numpy(g_bh),
                "g_bv": torch.from_numpy(g_bv),
                "g_eos_a": torch.from_numpy(g_eos_a),
                "g_eos_e": torch.from_numpy(g_eos_e),
                "g_eos_bh": torch.from_numpy(g_eos_bh),
                "g_eos_bv": torch.from_numpy(g_eos_bv),
            }
        )
        return out

    return collate_fn


def compute_batched_dag_nll(
    model: SuzuriV6LatticeModel,
    bt: dict[str, Any],
    u_all: torch.Tensor,  # [E_tot]
    v_out: torch.Tensor,  # [E_tot, r] or empty
    v_in: torch.Tensor,  # [E_tot, r] or empty
) -> torch.Tensor:
    """バッチ全体 [B] の厳密 DAG 負の対数尤度 `mean(log Z_all - log Z_gold)` を並列 GPU DP で計算する。"""
    device = u_all.device
    dtype = u_all.dtype
    NEG_INF = -1e4
    E_tot = bt["E_tot"]
    B = bt["read_lens"].shape[0]
    u_pad = torch.cat([u_all, torch.full((1,), NEG_INF, device=device, dtype=dtype)], dim=0)

    if model.mode == "unary":
        # 1. log Z_all: [B, L_max + 1]
        in_eids = bt["u_in_eids"]  # [B, L_max + 1, K]
        in_srcs = bt["u_in_srcs"]
        L_max = in_eids.shape[1] - 1
        dp_cols = [torch.zeros(B, device=device, dtype=dtype)]
        for p in range(1, L_max + 1):
            dp_mat = torch.stack(dp_cols, dim=1)  # [B, p]
            eids = in_eids[:, p, :]
            srcs = in_srcs[:, p, :]
            valid = eids < E_tot
            prev = dp_mat.gather(1, srcs)
            sc = (prev + u_pad[eids]).masked_fill(~valid, NEG_INF)
            has_any = valid.any(dim=1)
            nxt = torch.where(has_any, torch.logsumexp(sc, dim=1), torch.full((B,), NEG_INF, device=device, dtype=dtype))
            dp_cols.append(nxt)
        dp_all = torch.stack(dp_cols, dim=1)  # [B, L_max + 1]
        z_all = dp_all[torch.arange(B, device=device), bt["read_lens"]]

        # 2. log Z_gold: [B, G_max]
        g_eids = bt["u_g_eids"]
        g_srcs = bt["u_g_srcs"]
        G_max = g_eids.shape[1]
        gdp_cols = [torch.zeros(B, device=device, dtype=dtype)]
        for gn in range(1, G_max):
            gdp_mat = torch.stack(gdp_cols, dim=1)
            eids = g_eids[:, gn, :]
            srcs = g_srcs[:, gn, :]
            valid = eids < E_tot
            prev = gdp_mat.gather(1, srcs)
            sc = (prev + u_pad[eids]).masked_fill(~valid, NEG_INF)
            has_any = valid.any(dim=1)
            nxt = torch.where(has_any, torch.logsumexp(sc, dim=1), torch.full((B,), NEG_INF, device=device, dtype=dtype))
            gdp_cols.append(nxt)
        gdp_all = torch.stack(gdp_cols, dim=1)
        g_last = (bt["g_nodes"] - 1).clamp_min(0)
        z_gold = gdp_all[torch.arange(B, device=device), g_last]
        valid_b = (bt["g_nodes"] >= 2) & (z_all > NEG_INF * 0.5) & (z_gold > NEG_INF * 0.5)
        nll = (z_all - z_gold).clamp_min(0.0)
        return nll[valid_b].mean() if valid_b.any() else nll.sum() * 0.0

    # ---- Model B (`trans`): 完全バッチ並列 隣接辺遷移 DP ----
    r_dim = model.d_trans
    vo_pad = torch.cat([v_out, torch.zeros((1, r_dim), device=device, dtype=dtype)], dim=0)
    vi_pad = torch.cat([v_in, torch.zeros((1, r_dim), device=device, dtype=dtype)], dim=0)
    cls_pad = torch.cat([bt["cls"], torch.zeros((1,), device=device, dtype=torch.long)], dim=0)
    uni_pad = torch.cat([bt["feats"][:, 0] * 20.0, torch.zeros((1,), device=device, dtype=dtype)], dim=0)

    w_cls = model.w_cls_trans
    w_bi = model.w_bi_scale
    w_bo = model.w_backoff
    w_uni = model.w_uni

    # 1. log Z_all: dp_flat [E_tot + 1]
    dp_flat = torch.full((E_tot + 1,), NEG_INF, device=device, dtype=dtype)
    # BOS -> pos=0
    out0 = bt["bos_out_e"]  # [B, K_out]
    bh0 = bt["bos_bi_hit"]
    bv0 = bt["bos_bi_val"]
    dot0 = torch.einsum("d,bkd->bk", model.bos_trans_out, vi_pad[out0])
    cls0 = w_cls[0, cls_pad[out0]]
    bi0 = bh0 * (-w_bi * bv0 + w_uni * uni_pad[out0]) + (1.0 - bh0) * (-w_bo)
    sc0 = u_pad[out0] + dot0 + cls0 + bi0
    v0 = out0 < E_tot
    if v0.any():
        dp_flat = dp_flat.index_put((out0[v0],), sc0[v0])

    # 内部 p = 1..L_max-1
    pos_in_e = bt["pos_in_e"]  # [B, L_max, K_in]
    pos_out_e = bt["pos_out_e"]  # [B, L_max, K_out]
    pos_bh = bt["pos_bi_hit"]
    pos_bv = bt["pos_bi_val"]
    L_max = pos_in_e.shape[1]

    for p in range(1, L_max):
        in_e = pos_in_e[:, p, :]
        out_e = pos_out_e[:, p, :]
        valid_out = out_e < E_tot
        if not valid_out.any():
            continue
        valid_in = in_e < E_tot
        prev_dp = dp_flat[in_e]  # [B, K_in]
        dot = torch.bmm(vo_pad[in_e], vi_pad[out_e].transpose(1, 2))  # [B, K_in, K_out]
        cls_m = w_cls[cls_pad[in_e][:, :, None], cls_pad[out_e][:, None, :]]
        bh = pos_bh[:, p]
        bv = pos_bv[:, p]
        bi_m = bh * (-w_bi * bv + w_uni * uni_pad[out_e][:, None, :]) + (1.0 - bh) * (-w_bo)
        sc = (prev_dp[:, :, None] + dot + cls_m + bi_m).masked_fill(~valid_in[:, :, None], NEG_INF)
        nxt_dp = torch.logsumexp(sc, dim=1) + u_pad[out_e]
        dp_flat = dp_flat.index_put((out_e[valid_out],), nxt_dp[valid_out])

    # EOS
    eos_e = bt["eos_in_e"]  # [B, K_in]
    eos_v = eos_e < E_tot
    eos_dot = torch.einsum("bkd,d->bk", vo_pad[eos_e], model.eos_trans_in)
    eos_cls = w_cls[cls_pad[eos_e], NUM_CLASSES]
    ebh = bt["eos_bi_hit"]
    ebv = bt["eos_bi_val"]
    eos_bi = ebh * (-model.w_eos_bi * ebv) + (1.0 - ebh) * (-model.w_eos_backoff)
    eos_sc = (dp_flat[eos_e] + eos_dot + eos_cls + eos_bi).masked_fill(~eos_v, NEG_INF)
    z_all = torch.logsumexp(eos_sc, dim=1)  # [B]

    # 2. log Z_gold: gdp_flat [A_tot + 1]
    A_tot = bt["A_tot"]
    gdp_flat = torch.full((A_tot + 1,), NEG_INF, device=device, dtype=dtype)
    ga0 = bt["g_bos_a"]
    ge0 = bt["g_bos_e"]
    gbh0 = bt["g_bos_bh"]
    gbv0 = bt["g_bos_bv"]
    gv0 = ga0 < A_tot
    if gv0.any():
        gdot0 = torch.einsum("d,bkd->bk", model.bos_trans_out, vi_pad[ge0])
        gcls0 = w_cls[0, cls_pad[ge0]]
        gbi0 = gbh0 * (-w_bi * gbv0 + w_uni * uni_pad[ge0]) + (1.0 - gbh0) * (-w_bo)
        gsc0 = u_pad[ge0] + gdot0 + gcls0 + gbi0
        gdp_flat = gdp_flat.index_put((ga0[gv0],), gsc0[gv0])

    g_in_a = bt["g_in_a"]
    g_in_e = bt["g_in_e"]
    g_out_a = bt["g_out_a"]
    g_out_e = bt["g_out_e"]
    g_bh = bt["g_bh"]
    g_bv = bt["g_bv"]
    G_max = g_in_a.shape[1]

    for gn in range(1, G_max - 1):
        out_a = g_out_a[:, gn, :]
        valid_out = out_a < A_tot
        if not valid_out.any():
            continue
        in_a = g_in_a[:, gn, :]
        in_e = g_in_e[:, gn, :]
        out_e = g_out_e[:, gn, :]
        valid_in = in_a < A_tot
        prev_gdp = gdp_flat[in_a]
        gdot = torch.bmm(vo_pad[in_e], vi_pad[out_e].transpose(1, 2))
        gcls_m = w_cls[cls_pad[in_e][:, :, None], cls_pad[out_e][:, None, :]]
        bh = g_bh[:, gn]
        bv = g_bv[:, gn]
        gbi_m = bh * (-w_bi * bv + w_uni * uni_pad[out_e][:, None, :]) + (1.0 - bh) * (-w_bo)
        gsc = (prev_gdp[:, :, None] + gdot + gcls_m + gbi_m).masked_fill(~valid_in[:, :, None], NEG_INF)
        nxt_gdp = torch.logsumexp(gsc, dim=1) + u_pad[out_e]
        gdp_flat = gdp_flat.index_put((out_a[valid_out],), nxt_gdp[valid_out])

    geosa = bt["g_eos_a"]
    geose = bt["g_eos_e"]
    geosv = geosa < A_tot
    geos_dot = torch.einsum("bkd,d->bk", vo_pad[geose], model.eos_trans_in)
    geos_cls = w_cls[cls_pad[geose], NUM_CLASSES]
    gebh = bt["g_eos_bh"]
    gebv = bt["g_eos_bv"]
    geos_bi = gebh * (-model.w_eos_bi * gebv) + (1.0 - gebh) * (-model.w_eos_backoff)
    geos_sc = (gdp_flat[geosa] + geos_dot + geos_cls + geos_bi).masked_fill(~geosv, NEG_INF)
    z_gold = torch.logsumexp(geos_sc, dim=1)

    valid_b = (bt["g_nodes"] >= 2) & (z_all > NEG_INF * 0.5) & (z_gold > NEG_INF * 0.5)
    nll = (z_all - z_gold).clamp_min(0.0)
    return nll[valid_b].mean() if valid_b.any() else nll.sum() * 0.0


# ============================================================================
# 厳密 Viterbi デコーダ & AJIMEE 評価
# ============================================================================


@torch.no_grad()
def viterbi_decode_sample(
    model: SuzuriV6LatticeModel,
    rec: dict[str, Any],
    u_np: np.ndarray,
    vo_np: np.ndarray,
    vi_np: np.ndarray,
    w_cls_np: np.ndarray,
    bos_vo_np: np.ndarray,
    eos_vi_np: np.ndarray,
    w_uni: float,
    w_bi: float,
    w_bo: float,
    w_eos_bi: float,
    w_eos_bo: float,
) -> str:
    L = rec["read_len"]
    E = rec["n_edges"]
    pos_np = rec["pos"]
    end_np = rec["end"]
    cls_np = rec["cls"]
    surfs = rec["surfaces"]

    in_by_pos: list[list[int]] = [[] for _ in range(L + 1)]
    out_by_pos: list[list[int]] = [[] for _ in range(L)]
    for eid in range(E):
        out_by_pos[pos_np[eid]].append(eid)
        in_by_pos[end_np[eid]].append(eid)

    if model.mode == "unary":
        dp = np.full(L + 1, -1e18, dtype=np.float64)
        back_e = [-1] * (L + 1)
        dp[0] = 0.0
        for p in range(1, L + 1):
            for eid in in_by_pos[p]:
                cand = dp[pos_np[eid]] + float(u_np[eid])
                if cand > dp[p]:
                    dp[p] = cand
                    back_e[p] = eid
        parts = []
        cur = L
        while cur > 0 and back_e[cur] >= 0:
            eid = back_e[cur]
            parts.append(surfs[eid])
            cur = int(pos_np[eid])
        parts.reverse()
        return "".join(parts)

    bi_map: dict[tuple[int, int], float] = {}
    for bu, bv, bc in zip(rec["bi_u"], rec["bi_v"], rec["bi_c"]):
        bi_map[(int(bu), int(bv))] = float(bc)
    bos_eid = E
    eos_eid = E + 1
    uni_arr = rec["feats"][:, 0] * 20.0

    dp_e = np.full(E, -1e18, dtype=np.float64)
    back_e = [-1] * E

    for eid in out_by_pos[0]:
        dot = float(bos_vo_np @ vi_np[eid])
        c_sc = float(w_cls_np[0, cls_np[eid]])
        bc = bi_map.get((bos_eid, eid))
        b_sc = (-w_bi * bc + w_uni * float(uni_arr[eid])) if bc is not None else -w_bo
        dp_e[eid] = float(u_np[eid]) + dot + c_sc + b_sc

    for p in range(1, L):
        in_e = in_by_pos[p]
        out_e = out_by_pos[p]
        if not in_e or not out_e:
            continue
        in_arr = np.array(in_e, dtype=np.int32)
        out_arr = np.array(out_e, dtype=np.int32)
        dot_m = vo_np[in_arr] @ vi_np[out_arr].T
        cls_m = w_cls_np[cls_np[in_arr][:, None], cls_np[out_arr][None, :]]
        for j, ne in enumerate(out_e):
            best_v = -1e18
            best_p = -1
            u_ne = float(u_np[ne])
            uni_ne = float(uni_arr[ne])
            for i, pe in enumerate(in_e):
                if dp_e[pe] < -1e17:
                    continue
                bc = bi_map.get((pe, ne))
                b_sc = (-w_bi * bc + w_uni * uni_ne) if bc is not None else -w_bo
                v = dp_e[pe] + u_ne + float(dot_m[i, j]) + float(cls_m[i, j]) + b_sc
                if v > best_v:
                    best_v = v
                    best_p = pe
            dp_e[ne] = best_v
            back_e[ne] = best_p

    best_end = -1
    best_total = -1e18
    for eid in in_by_pos[L]:
        if dp_e[eid] < -1e17:
            continue
        eos_dot = float(vo_np[eid] @ eos_vi_np)
        eos_c = float(w_cls_np[cls_np[eid], NUM_CLASSES])
        bc = bi_map.get((eid, eos_eid))
        eos_b = (-w_eos_bi * bc) if bc is not None else -w_eos_bo
        tot = dp_e[eid] + eos_dot + eos_c + eos_b
        if tot > best_total:
            best_total = tot
            best_end = eid

    parts = []
    cur = best_end
    while cur >= 0:
        parts.append(surfs[cur])
        cur = back_e[cur]
    parts.reverse()
    return "".join(parts)


def _to_device(bt: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
        for k, v in bt.items()
    }


@torch.no_grad()
def evaluate_ajimee_szdg(
    model: SuzuriV6LatticeModel,
    eval_recs: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    model.eval()
    w_cls_np = model.w_cls_trans.detach().cpu().numpy()
    bos_vo_np = model.bos_trans_out.detach().cpu().numpy()
    eos_vi_np = model.eos_trans_in.detach().cpu().numpy()
    w_uni = float(model.w_uni.item())
    w_bi = float(model.w_bi_scale.item())
    w_bo = float(model.w_backoff.item())
    w_eos_bi = float(model.w_eos_bi.item())
    w_eos_bo = float(model.w_eos_backoff.item())

    eval_collate = make_collate_fn(model.mode, include_dp=False)
    acc_hits = 0
    cer_sum = 0.0
    preds: list[dict[str, str]] = []
    b_hit = [0, 0, 0, 0]
    b_tot = [0, 0, 0, 0]

    for i in range(0, len(eval_recs), batch_size):
        chunk = eval_recs[i : i + batch_size]
        bt = _to_device(eval_collate(chunk), device)
        h_read = model.encode_batch(bt["read_ids"], bt["read_lens"], bt["left_toks"], bt["left_lens"])
        u_all, vo_all, vi_all = model.score_edges_flat(
            h_read,
            bt["read_lens"],
            bt["batch_idx"],
            bt["pos"],
            bt["end"],
            bt["orig"],
            bt["cls"],
            bt["surf_toks"],
            bt["surf_tlen"],
            bt["feats"],
        )
        u_np_all = u_all.cpu().numpy()
        vo_np_all = vo_all.cpu().numpy() if model.mode == "trans" else np.empty(0)
        vi_np_all = vi_all.cpu().numpy() if model.mode == "trans" else np.empty(0)

        offs = bt["edge_offsets"]
        for bi, rec in enumerate(chunk):
            s, e = offs[bi], offs[bi + 1]
            hyp = viterbi_decode_sample(
                model,
                rec,
                u_np_all[s:e],
                vo_np_all[s:e] if model.mode == "trans" else vo_np_all,
                vi_np_all[s:e] if model.mode == "trans" else vi_np_all,
                w_cls_np,
                bos_vo_np,
                eos_vi_np,
                w_uni,
                w_bi,
                w_bo,
                w_eos_bi,
                w_eos_bo,
            )
            refs = rec["refs"]
            refs_norm = {normalize_width(r) for r in refs}
            ok = normalize_width(hyp) in refs_norm
            rl = rec["read_len"]
            bk = 0 if rl <= 16 else (1 if rl <= 32 else (2 if rl <= 64 else 3))
            b_tot[bk] += 1
            if ok:
                acc_hits += 1
                b_hit[bk] += 1
            cer_sum += min_cer(refs, hyp)
            preds.append({"index": rec["index"], "hypothesis": hyp})

    n = max(len(eval_recs), 1)
    return {
        "n": len(eval_recs),
        "acc1": acc_hits / n,
        "acc_hits": acc_hits,
        "min_cer": cer_sum / n,
        "buckets": [(b_hit[k], b_tot[k]) for k in range(4)],
        "preds": preds,
    }


def _length_bucket_batches(recs: list[dict[str, Any]], batch_size: int, rng: np.random.Generator) -> list[list[int]]:
    """長さバケット付きシャッフル（パディング無駄を最小化してバッチ GPU DP をさらに 2x 高速化）。"""
    n = len(recs)
    perm = rng.permutation(n)
    mega = batch_size * 32
    batches: list[list[int]] = []
    for start in range(0, n, mega):
        sub = perm[start : start + mega]
        sub_sorted = sorted(sub.tolist(), key=lambda i: recs[i]["read_len"])
        for j in range(0, len(sub_sorted), batch_size):
            b = sub_sorted[j : j + batch_size]
            if len(b) >= 4:
                batches.append(b)
    rng.shuffle(batches)
    return batches


def _apply_ngram_oov_dropout(bt: dict[str, Any], p: float, mode: str) -> dict[str, Any]:
    """学習時のみランダムに辺の N-gram 統計を OOV 状態へ落とし、未知語・ユーザ辞書耐性を鍛える。
    full DAG と gold sub-DAG で 100% 同一の drop マスクを適用するため log Z_all >= log Z_gold を厳密保持。
    """
    if p <= 0.0:
        return bt
    E_tot = bt["E_tot"]
    device = bt["feats"].device
    drop_e = torch.rand(E_tot, device=device) < p
    if not drop_e.any():
        return bt
    bt = dict(bt)
    feats = bt["feats"].clone()
    feats[drop_e, 0] = 0.65  # OOV unigram cost ~ 13.0 / 20.0
    feats[drop_e, 1] = 1.0   # is_oov = 1.0
    feats[drop_e, 2] = 0.0   # freq_prior = 0.0
    feats[drop_e, 4] = 0.35  # neutral regret
    bt["feats"] = feats

    if mode == "trans":
        drop_pad = torch.cat([drop_e, torch.zeros(1, device=device, dtype=torch.bool)], dim=0)
        bt["bos_bi_hit"] = bt["bos_bi_hit"] * (~drop_pad[bt["bos_out_e"]]).float()
        bt["g_bos_bh"] = bt["g_bos_bh"] * (~drop_pad[bt["g_bos_e"]]).float()
        pos_keep = (~drop_pad[bt["pos_in_e"]][:, :, :, None]) & (~drop_pad[bt["pos_out_e"]][:, :, None, :])
        bt["pos_bi_hit"] = bt["pos_bi_hit"] * pos_keep.float()
        g_keep = (~drop_pad[bt["g_in_e"]][:, :, :, None]) & (~drop_pad[bt["g_out_e"]][:, :, None, :])
        bt["g_bh"] = bt["g_bh"] * g_keep.float()
        bt["eos_bi_hit"] = bt["eos_bi_hit"] * (~drop_pad[bt["eos_in_e"]]).float()
        bt["g_eos_bh"] = bt["g_eos_bh"] * (~drop_pad[bt["g_eos_e"]]).float()
    return bt


def train_v6_model(
    train_path: str | Path,
    val_path: str | Path,
    dev_eval_path: str | Path,
    legacy_eval_path: str | Path,
    out_dir: str | Path,
    mode: str = "trans",
    d_model: int = 128,
    n_heads: int = 4,
    d_ff: int | None = None,
    n_read_layers: int = 2,
    n_ctx_layers: int = 2,
    d_edge_hidden: int | None = None,
    d_trans: int = 16,
    epochs: int = 6,
    batch_size: int = 64,
    lr: float = 2.0e-3,
    weight_decay: float = 0.02,
    ngram_dropout: float = 0.0,
    init_v5_ckpt: str | Path | None = None,
    max_train_samples: int | None = None,
    seed: int = 42,
    preloaded: tuple | None = None,
    on_epoch_save=None,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if preloaded is not None:
        train_recs, val_recs, dev_recs, leg_recs = preloaded
    else:
        train_recs = load_szdg(train_path, max_samples=max_train_samples)
        val_recs = load_szdg(val_path)
        dev_recs = load_szdg(dev_eval_path)
        leg_recs = load_szdg(legacy_eval_path)
    print(
        f"[v6:{mode}] Ready train={len(train_recs)}, val={len(val_recs)}, "
        f"dev={len(dev_recs)}, legacy={len(leg_recs)} in {time.time() - t0:.1f}s (device={device})",
        flush=True,
    )

    model = SuzuriV6LatticeModel(
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff if d_ff is not None else d_model * 2,
        n_read_layers=n_read_layers,
        n_ctx_layers=n_ctx_layers,
        d_edge_hidden=d_edge_hidden if d_edge_hidden is not None else max(192, d_model * 3 // 2),
        d_trans=d_trans,
        mode=mode,
    ).to(device)

    if init_v5_ckpt is not None and Path(init_v5_ckpt).exists():
        model.init_tok_embed_from_v5(init_v5_ckpt)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[v6:{mode}] Params={n_params / 1e6:.2f}M | d_model={d_model} | read_L={n_read_layers}", flush=True)

    ev0_dev = evaluate_ajimee_szdg(model, dev_recs, device)
    ev0_leg = evaluate_ajimee_szdg(model, leg_recs, device)
    print(
        f"[v6:{mode}] Init  | dev Acc@1={ev0_dev['acc1']*100:.2f}% ({ev0_dev['acc_hits']}/{ev0_dev['n']}) "
        f"CER={ev0_dev['min_cer']*100:.2f}% | legacy Acc@1={ev0_leg['acc1']*100:.2f}% CER={ev0_leg['min_cer']*100:.2f}%",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_ep = max(1, len(train_recs) // batch_size)
    total_steps = steps_per_ep * epochs
    warmup = min(300, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    train_ds = DagDataset(train_recs)
    val_ds = DagDataset(val_recs[:2000])
    collate_dp = make_collate_fn(mode, include_dp=True)
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_dp,
    )

    best_dev_cer = 1e9
    best_summary: dict[str, Any] = {}
    global_step = 0
    rng = np.random.default_rng(seed)

    for ep in range(1, epochs + 1):
        model.train()
        ep_t0 = time.time()
        batch_sampler = _length_bucket_batches(train_recs, batch_size, rng)
        train_loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            num_workers=4,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_dp,
        )
        loss_sum = 0.0
        n_batches = 0

        for bt_cpu in train_loader:
            bt = _to_device(bt_cpu, device)
            if ngram_dropout > 0.0:
                bt = _apply_ngram_oov_dropout(bt, ngram_dropout, mode)
            opt.zero_grad(set_to_none=True)
            h_read = model.encode_batch(bt["read_ids"], bt["read_lens"], bt["left_toks"], bt["left_lens"])
            u_all, vo_all, vi_all = model.score_edges_flat(
                h_read,
                bt["read_lens"],
                bt["batch_idx"],
                bt["pos"],
                bt["end"],
                bt["orig"],
                bt["cls"],
                bt["surf_toks"],
                bt["surf_tlen"],
                bt["feats"],
            )
            loss = compute_batched_dag_nll(model, bt, u_all, vo_all, vi_all)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

            global_step += 1
            loss_sum += float(loss.item())
            n_batches += 1

            if global_step % 300 == 0:
                print(
                    f"  [ep {ep} step {global_step}/{total_steps}] nll={loss_sum / max(n_batches, 1):.4f} "
                    f"lr={sched.get_last_lr()[0]:.2e} ({time.time() - ep_t0:.1f}s)",
                    flush=True,
                )

        # Val NLL
        model.eval()
        val_loss_sum = 0.0
        val_nb = 0
        with torch.no_grad():
            for bt_cpu in val_loader:
                bt = _to_device(bt_cpu, device)
                h_read = model.encode_batch(bt["read_ids"], bt["read_lens"], bt["left_toks"], bt["left_lens"])
                u_all, vo_all, vi_all = model.score_edges_flat(
                    h_read,
                    bt["read_lens"],
                    bt["batch_idx"],
                    bt["pos"],
                    bt["end"],
                    bt["orig"],
                    bt["cls"],
                    bt["surf_toks"],
                    bt["surf_tlen"],
                    bt["feats"],
                )
                lv = compute_batched_dag_nll(model, bt, u_all, vo_all, vi_all)
                if torch.isfinite(lv):
                    val_loss_sum += float(lv.item())
                    val_nb += 1

        ev_dev = evaluate_ajimee_szdg(model, dev_recs, device)
        ev_leg = evaluate_ajimee_szdg(model, leg_recs, device)
        tr_nll = loss_sum / max(n_batches, 1)
        va_nll = val_loss_sum / max(val_nb, 1)
        print(
            f"[v6:{mode}] Ep {ep}/{epochs} ({time.time() - ep_t0:.1f}s) | tr_nll={tr_nll:.4f} va_nll={va_nll:.4f} | "
            f"dev Acc@1={ev_dev['acc1']*100:.2f}% ({ev_dev['acc_hits']}/{ev_dev['n']}) CER={ev_dev['min_cer']*100:.2f}% | "
            f"legacy Acc@1={ev_leg['acc1']*100:.2f}% ({ev_leg['acc_hits']}/{ev_leg['n']}) CER={ev_leg['min_cer']*100:.2f}%",
            flush=True,
        )

        if ev_dev["min_cer"] < best_dev_cer:
            best_dev_cer = ev_dev["min_cer"]
            best_summary = {
                "mode": mode,
                "epoch": ep,
                "tr_nll": tr_nll,
                "va_nll": va_nll,
                "dev_acc1": ev_dev["acc1"],
                "dev_cer": ev_dev["min_cer"],
                "dev_buckets": ev_dev["buckets"],
                "legacy_acc1": ev_leg["acc1"],
                "legacy_cer": ev_leg["min_cer"],
                "legacy_buckets": ev_leg["buckets"],
            }
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": {
                        "mode": mode,
                        "d_model": d_model,
                        "n_heads": n_heads,
                        "d_ff": d_ff if d_ff is not None else d_model * 2,
                        "n_read_layers": n_read_layers,
                        "n_ctx_layers": n_ctx_layers,
                        "d_edge_hidden": d_edge_hidden if d_edge_hidden is not None else max(192, d_model * 3 // 2),
                        "d_trans": d_trans,
                    },
                    "summary": best_summary,
                },
                out_dir / f"v6_{mode}_best.pt",
            )
            (out_dir / f"v6_{mode}_dev_preds.json").write_text(
                json.dumps(ev_dev["preds"], ensure_ascii=False, indent=2), encoding="utf-8"
            )
            (out_dir / f"v6_{mode}_legacy_preds.json").write_text(
                json.dumps(ev_leg["preds"], ensure_ascii=False, indent=2), encoding="utf-8"
            )
            if on_epoch_save is not None:
                on_epoch_save(model, out_dir / f"v6_{mode}_best.pt")

    print(f"[v6:{mode}] BEST: {best_summary}", flush=True)
    return best_summary
