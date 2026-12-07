"""PyTorch 版 `SuzuriModel` v3（Rust v3 と数式・スコア契約・テンソル名 100% 完全一致）。

v3 の核心:
- Fast Local Stream は左文脈専用。カーソル直前で h_fast を読み、直近最大 32 トークンの
  隠れ状態列 H_local を Stage 2 Cross-Attention へ渡す。
- 右文脈は独立 RightEncoder で処理（右なし IME 入力時に左状態を汚染しない）。
- Slow Global Stream の 8 スロット個別列を H_local と結合して文脈メモリ列 ctx_mem (<=40) を構成。
- Stage 2 は Multi-Head Cross-Attention (4 heads) + Set-Attention (2 層) + 8*tanh(o/8) ゼロ平均化。
- 学習時も Stage 1+prior のオンライン Top-16 に対して Stage 2 を適用し、推論分布と完全一致させる。
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig

NORM_EPS = 1e-5
STAGE2_MAX_DELTA = 8.0


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = NORM_EPS) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * weight


def attentive_pool(
    seq: torch.Tensor, mask: torch.Tensor, query: torch.Tensor
) -> torch.Tensor:
    scale = 1.0 / math.sqrt(query.shape[0])
    seq_f = seq.float()
    logits = torch.einsum("btd,d->bt", seq_f, query.float()) * scale
    logits = logits.masked_fill(~mask, -1e4)
    weights = F.softmax(logits, dim=-1) * mask.float()
    denom = weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    weights = weights / denom
    return torch.einsum("bt,btd->bd", weights, seq_f).to(seq.dtype)


class FastDeltaNetLayer(nn.Module):
    """Gated DeltaNet + SwiGLU ブロック（Pre-RMSNorm）。"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.d_model
        h = cfg.n_fast_heads
        self.n_heads = h
        self.head_dim = cfg.head_dim
        self.use_wy = True
        self.wy_chunk_size = 64

        self.norm1 = nn.Parameter(torch.ones(d))
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.alpha_proj = nn.Linear(d, h, bias=True)
        self.beta_proj = nn.Linear(d, h, bias=True)
        self.gate_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

        self.norm2 = nn.Parameter(torch.ones(d))
        self.ffn_gate = nn.Linear(d, 2 * d, bias=False)
        self.ffn_up = nn.Linear(d, 2 * d, bias=False)
        self.ffn_down = nn.Linear(2 * d, d, bias=False)

        nn.init.constant_(self.alpha_proj.bias, 1.5)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h, hd = self.n_heads, self.head_dim
        xn = rms_norm(x, self.norm1)

        q = F.silu(self.q_proj(xn)).view(b, t, h, hd)
        k = F.silu(self.k_proj(xn)).view(b, t, h, hd)
        q = F.normalize(q, p=2, dim=-1, eps=NORM_EPS)
        k = F.normalize(k, p=2, dim=-1, eps=NORM_EPS)
        v = self.v_proj(xn).view(b, t, h, hd)

        alpha_logits = self.alpha_proj(xn)
        beta = torch.sigmoid(self.beta_proj(xn))
        gate = F.silu(self.gate_proj(xn)).view(b, t, h, hd)

        if self.use_wy and x.is_cuda:
            y = delta_wy(q, k, v, alpha_logits, beta, gate, mask, C=self.wy_chunk_size)
        else:
            y = delta_serial(q, k, v, alpha_logits, beta, gate, mask)

        attn_out = y.reshape(b, t, d)
        h1 = x + self.o_proj(attn_out)
        h1n = rms_norm(h1, self.norm2)
        f_mid = F.silu(self.ffn_gate(h1n)) * self.ffn_up(h1n)
        return h1 + self.ffn_down(f_mid)


_WY_MASK_CACHE: dict[tuple[int, str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_wy_masks(
    n: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (n, str(device), dtype)
    cached = _WY_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    eye = torch.eye(n, device=device, dtype=dtype)
    lower = torch.ones((n, n), device=device, dtype=torch.bool).tril()
    _WY_MASK_CACHE[key] = (eye, lower)
    return eye, lower


def delta_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha_logits: torch.Tensor,
    beta: torch.Tensor,
    gate: torch.Tensor,
    mask: torch.Tensor | None,
    C: int = 64,
    compute_dtype: torch.dtype | None = torch.float32,
) -> torch.Tensor:
    """Gated DeltaNet exact chunked WY recurrence (1 triangular solve per chunk).

    Algebraically identical to `delta_serial` and Rust `FastDeltaNetLayer::step`.
    """
    with torch.autocast(device_type=q.device.type, enabled=False):
        dt = compute_dtype if compute_dtype is not None else q.dtype
        Q = q.transpose(1, 2).to(dt)
        K = k.transpose(1, 2).to(dt)
        V = v.transpose(1, 2).to(dt)
        loga = F.logsigmoid(alpha_logits.to(dt)).transpose(1, 2)
        b = beta.to(dt).transpose(1, 2)
        if mask is not None:
            valid = mask[:, None, :]  # [B, 1, T]
            loga = loga.masked_fill(~valid, 0.0)
            b = b.masked_fill(~valid, 0.0)
        t_len = Q.size(2)
        M: torch.Tensor | None = None
        ys: list[torch.Tensor] = []

        for start in range(0, t_len, C):
            s = slice(start, start + C)
            qc, kc, vc = Q[:, :, s], K[:, :, s], V[:, :, s]
            bc = b[:, :, s, None]
            p = loga[:, :, s].cumsum(-1)
            n = kc.size(-2)
            eye, lower = _get_wy_masks(n, q.device, dt)
            # Mask upper triangle before exp: upper entries could otherwise overflow.
            D = (p[..., :, None] - p[..., None, :]).masked_fill(~lower, -torch.inf).exp()
            kt = kc.transpose(-1, -2)
            L = (bc * D * (kc @ kt)).tril(-1) + eye
            if M is None:
                rhs = bc * vc
                U = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
                ys.append((D * (qc @ kt)) @ U)
                if start + C < t_len:
                    M = kt @ (D[..., -1, :, None] * U)
            else:
                prefix = p.exp()[..., None]
                rhs = bc * (vc - prefix * (kc @ M))
                U = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
                ys.append(prefix * (qc @ M) + (D * (qc @ kt)) @ U)
                if start + C < t_len:
                    M = prefix[..., -1:, :] * M + kt @ (D[..., -1, :, None] * U)

        y = ys[0] if len(ys) == 1 else torch.cat(ys, dim=2)
        y = y.transpose(1, 2)
        return (y * gate.to(dt)).to(v.dtype)


def delta_serial(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha_logits: torch.Tensor,
    beta: torch.Tensor,
    gate: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Token-by-token reference recurrence matching Rust `FastDeltaNetLayer::step`."""
    b, t, h, hd = q.shape
    bh = b * h
    alpha = torch.sigmoid(alpha_logits)
    q_flat = q.transpose(1, 2).reshape(bh, t, hd)
    k_flat = k.transpose(1, 2).reshape(bh, t, hd)
    v_flat = v.transpose(1, 2).reshape(bh, t, hd)
    g_flat = gate.transpose(1, 2).reshape(bh, t, hd)
    a_flat = alpha.transpose(1, 2).reshape(bh, t, 1, 1)
    b_flat = beta.transpose(1, 2).reshape(bh, t, 1)
    valid_flat = (
        mask.unsqueeze(1).expand(b, h, t).reshape(bh, t, 1, 1).to(v.dtype)
    )

    state = v.new_zeros((bh, hd, hd))
    outs = []
    for qt, kt, vt, gt, at, bt, vf in zip(
        q_flat.unbind(1),
        k_flat.unbind(1),
        v_flat.unbind(1),
        g_flat.unbind(1),
        a_flat.unbind(1),
        b_flat.unbind(1),
        valid_flat.unbind(1),
    ):
        sk = at.squeeze(-1) * torch.bmm(state, kt.unsqueeze(-1)).squeeze(-1)
        delta = bt * (vt - sk)
        new_state = at * state + torch.bmm(delta.unsqueeze(-1), kt.unsqueeze(1))
        state = vf * new_state + (1.0 - vf) * state
        ot = torch.bmm(state, qt.unsqueeze(-1)).squeeze(-1) * gt
        outs.append(ot)

    return torch.stack(outs, dim=1).view(b, h, t, hd).transpose(1, 2)


class RightEncoder(nn.Module):
    """右文脈専用の独立軽量エンコーダ。"""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            d_model, d_model, kernel_size=3, padding=1, groups=d_model, bias=True
        )
        self.pool_q = nn.Parameter(torch.randn(d_model) * (1.0 / math.sqrt(d_model)))
        self.no_right = nn.Parameter(torch.randn(d_model) * (1.0 / math.sqrt(d_model)))

    def forward(self, embeds: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b = embeds.shape[0]
        d = embeds.shape[-1]
        masked = embeds * mask.unsqueeze(-1).to(embeds.dtype)
        h = F.silu(self.conv(masked.transpose(1, 2)).transpose(1, 2))
        pooled = attentive_pool(h, mask, self.pool_q)
        has_r = mask.any(dim=-1, keepdim=True)
        return torch.where(has_r, pooled, self.no_right.to(pooled.dtype).unsqueeze(0).expand(b, d))


class SlowGlobalEncoder(nn.Module):
    """最大 4,000 字・不連続/順不同 OK の Perceiver 型トピックスロットエンコーダ。"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.d_model = d
        self.n_slots = cfg.n_global_slots
        self.conv = nn.Conv1d(d, d, kernel_size=3, padding=1, groups=d, bias=True)
        self.pool_q = nn.Parameter(torch.randn(d) * (1.0 / math.sqrt(d)))
        self.slot_queries = nn.Parameter(
            torch.randn(cfg.n_global_slots, d) * (1.0 / math.sqrt(d))
        )
        self.slot_k_proj = nn.Linear(d, d, bias=False)
        self.slot_v_proj = nn.Linear(d, d, bias=False)
        self.slot_o_proj = nn.Linear(d, d, bias=False)
        self.no_global = nn.Parameter(torch.randn(d) * (1.0 / math.sqrt(d)))

    def encode_chunks(
        self, chunk_embeds: torch.Tensor, chunk_tok_mask: torch.Tensor
    ) -> torch.Tensor:
        b, n, t, d = chunk_embeds.shape
        masked = chunk_embeds * chunk_tok_mask.unsqueeze(-1).to(chunk_embeds.dtype)
        flat = masked.reshape(b * n, t, d).transpose(1, 2)
        conv_out = F.silu(self.conv(flat)).transpose(1, 2)
        pooled = attentive_pool(conv_out, chunk_tok_mask.reshape(b * n, t), self.pool_q)
        return pooled.view(b, n, d)

    def encode_chunks_packed(
        self, packed_embeds: torch.Tensor, packed_tok_mask: torch.Tensor
    ) -> torch.Tensor:
        """有効チャンクのみ `[N_valid, T, D]` をエンコード（パディング無駄計算を排除）。"""
        masked = packed_embeds * packed_tok_mask.unsqueeze(-1).to(packed_embeds.dtype)
        conv_out = F.silu(self.conv(masked.transpose(1, 2))).transpose(1, 2)
        return attentive_pool(conv_out, packed_tok_mask, self.pool_q)

    def aggregate_chunks_with_slots(
        self, chunk_vecs: torch.Tensor, chunk_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """戻り値: (h_slow: [B, D], slots: [B, S, D], has_global: [B])."""
        b, _n, d = chunk_vecs.shape
        keys = self.slot_k_proj(chunk_vecs)
        vals = self.slot_v_proj(chunk_vecs)

        scale = 1.0 / math.sqrt(d)
        logits = torch.einsum("sd,bnd->bsn", self.slot_queries.float(), keys.float()) * scale
        cm = chunk_mask.unsqueeze(1)
        logits = logits.masked_fill(~cm, -1e4)
        weights = F.softmax(logits, dim=-1) * cm.float()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        slot_vecs = torch.einsum("bsn,bnd->bsd", weights, vals.float()).to(vals.dtype)
        slots = self.slot_o_proj(slot_vecs)  # [B, S, D]
        mean_proj = slots.mean(dim=1)  # [B, D]

        has_any = chunk_mask.any(dim=-1)  # [B]
        h_slow = torch.where(
            has_any.unsqueeze(-1),
            mean_proj,
            self.no_global.to(mean_proj.dtype).unsqueeze(0).expand(b, d),
        )
        return h_slow, slots, has_any


class QueryEncoder(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            d_model, d_model, kernel_size=3, padding=1, groups=d_model, bias=True
        )
        self.pool_q = nn.Parameter(torch.randn(d_model) * (1.0 / math.sqrt(d_model)))

    def forward(self, embeds: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        masked = embeds * mask.unsqueeze(-1).to(embeds.dtype)
        h = F.silu(self.conv(masked.transpose(1, 2)).transpose(1, 2))
        pooled = attentive_pool(h, mask, self.pool_q)
        has_q = mask.any(dim=-1, keepdim=True)
        return torch.where(has_q, pooled, torch.zeros_like(pooled))


class CandConvLayer(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            d_model, d_model, kernel_size=3, padding=1, groups=d_model, bias=True
        )
        self.pw = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        xm = x * mask.unsqueeze(-1).to(x.dtype)
        h = F.silu(self.conv(xm.transpose(1, 2)).transpose(1, 2))
        return rms_norm(x + self.pw(h), self.norm)


class CandidateEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.layers = nn.ModuleList([CandConvLayer(d) for _ in range(cfg.n_cand_layers)])
        self.pool_q = nn.Parameter(torch.randn(d) * (1.0 / math.sqrt(d)))
        self.out_proj = nn.Linear(d, cfg.d_embed, bias=True)

    def forward(self, embeds: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = embeds
        for layer in self.layers:
            h = layer(h, mask)
        pooled = attentive_pool(h, mask, self.pool_q)
        out = self.out_proj(pooled)
        normed = F.normalize(out, p=2, dim=-1, eps=NORM_EPS)
        has_tok = mask.any(dim=-1, keepdim=True)
        return torch.where(has_tok, normed, torch.zeros_like(normed))


class SetAttentionLayer(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.norm1 = nn.Parameter(torch.ones(d))
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.norm2 = nn.Parameter(torch.ones(d))
        self.ffn_up = nn.Linear(d, 2 * d, bias=False)
        self.ffn_down = nn.Linear(2 * d, d, bias=False)

    def forward(self, x: torch.Tensor, cand_mask: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1]
        xn = rms_norm(x, self.norm1)
        q = self.q_proj(xn)
        k = self.k_proj(xn)
        v = self.v_proj(xn)
        logits = torch.einsum("bkd,bjd->bkj", q.float(), k.float()) / math.sqrt(d)
        cm = cand_mask.unsqueeze(1)
        logits = logits.masked_fill(~cm, -1e4)
        w = F.softmax(logits, dim=-1) * cm.float()
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        ctx = torch.einsum("bkj,bjd->bkd", w, v.float()).to(v.dtype)
        h1 = x + self.o_proj(ctx)
        h1n = rms_norm(h1, self.norm2)
        return h1 + self.ffn_down(F.silu(self.ffn_up(h1n)))


class Stage2CrossSetReranker(nn.Module):
    """Multi-Head Cross-Attention (候補 -> 文脈メモリ列) + Set-Attention 2 層 + 8*tanh(o/8) ゼロ平均化。"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.d_embed
        self.d_embed = d
        self.n_heads = cfg.n_cross_heads
        self.head_dim = cfg.cross_head_dim

        self.cross_norm_kv = nn.Parameter(torch.ones(d))
        self.cross_q_proj = nn.Linear(2 * d, d, bias=False)
        self.cross_k_proj = nn.Linear(d, d, bias=False)
        self.cross_v_proj = nn.Linear(d, d, bias=False)
        self.cross_o_proj = nn.Linear(d, d, bias=False)

        self.in_proj = nn.Linear(3 * d + 7, d, bias=True)
        self.layers = nn.ModuleList(
            [SetAttentionLayer(d) for _ in range(cfg.n_rerank_layers)]
        )
        self.out_head = nn.Linear(d, 1, bias=True)
        nn.init.normal_(self.out_head.weight, std=0.01)
        nn.init.zeros_(self.out_head.bias)

    def forward(
        self,
        ctx_mem: torch.Tensor,
        ctx_mem_mask: torch.Tensor,
        query_embed: torch.Tensor,
        cand_vecs: torch.Tensor,
        stage1_logits: torch.Tensor,
        cand_scalars: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        ctx_mem: [B, M, D], ctx_mem_mask: [B, M]
        query_embed: [B, D]
        cand_vecs: [B, K, D]
        stage1_logits: [B, K]
        cand_scalars: [B, K, 6] = [freq_prior, rank_prior, is_okuri, is_single_kanji, ann_overlap, doc_repeat]
        cand_mask: [B, K]
        -> deltas: [B, K] (zero-centered, bounded in ±8)
        """
        b, k, d = cand_vecs.shape
        m = ctx_mem.shape[1]
        h, hd = self.n_heads, self.head_dim

        # 1. Multi-Head Cross-Attention: [e_i; c_query] -> ctx_mem
        q_exp = query_embed.unsqueeze(1).expand(b, k, d)
        q_in = torch.cat([cand_vecs, q_exp], dim=-1)
        q = self.cross_q_proj(q_in).view(b, k, h, hd)

        kv_norm = rms_norm(ctx_mem, self.cross_norm_kv)
        k_proj = self.cross_k_proj(kv_norm).view(b, m, h, hd)
        v_proj = self.cross_v_proj(kv_norm).view(b, m, h, hd)

        attn_logits = (
            torch.einsum("bkhd,bmhd->bhkm", q.float(), k_proj.float()) / math.sqrt(hd)
        )
        mm = ctx_mem_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, M]
        attn_logits = attn_logits.masked_fill(~mm, -1e4)
        attn_w = F.softmax(attn_logits, dim=-1) * mm.float()
        attn_w = attn_w / attn_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        a_heads = torch.einsum("bhkm,bmhd->bkhd", attn_w, v_proj.float()).to(cand_vecs.dtype)
        a = self.cross_o_proj(a_heads.reshape(b, k, d))  # [B, K, D]

        # 2. Stage 1 ロジットを候補集合内で z-score 正規化
        m_f = cand_mask.float()
        cnt = m_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        s1_f = stage1_logits.detach().float() * m_f
        mean_s1 = s1_f.sum(dim=-1, keepdim=True) / cnt
        var_s1 = (((s1_f - mean_s1) ** 2) * m_f).sum(dim=-1, keepdim=True) / cnt
        s1_norm = ((s1_f - mean_s1) / (var_s1.sqrt() + 1e-5)) * m_f

        feat = torch.cat(
            [
                cand_vecs,
                a,
                cand_vecs * a,
                s1_norm.unsqueeze(-1).to(cand_vecs.dtype),
                cand_scalars.to(cand_vecs.dtype),
            ],
            dim=-1,
        )
        hidden = self.in_proj(feat)
        for layer in self.layers:
            hidden = layer(hidden, cand_mask)

        raw = STAGE2_MAX_DELTA * torch.tanh(
            self.out_head(hidden).squeeze(-1).float() / STAGE2_MAX_DELTA
        )
        mean_d = (raw * m_f).sum(dim=-1, keepdim=True) / cnt
        return (raw - mean_d) * m_f


class SuzuriModel(nn.Module):
    """suzuri-nn v4 本体 (`SZNN0004`)。"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.config = cfg
        d = cfg.d_model
        de = cfg.d_embed
        self.tok_embed = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        # PyTorch 標準 N(0, 1) 初期化だと norm≈16 で中〜低頻度漢字が凍結するため std=0.04 で初期化
        nn.init.normal_(self.tok_embed.weight, mean=0.0, std=0.04)
        with torch.no_grad():
            self.tok_embed.weight[0].zero_()
        self.fast_layers = nn.ModuleList(
            [FastDeltaNetLayer(cfg) for _ in range(cfg.n_fast_layers)]
        )
        self.fast_no_local = nn.Parameter(torch.randn(d) * (1.0 / math.sqrt(d)))
        self.right_encoder = RightEncoder(d)
        self.global_encoder = SlowGlobalEncoder(cfg)
        self.query_encoder = QueryEncoder(d)
        self.fusion_norm = nn.Parameter(torch.ones(3 * d))
        self.fusion_proj = nn.Linear(3 * d, de, bias=True)

        self.ctx_mem_proj = nn.Linear(d, de, bias=True)
        self.local_dist_emb = nn.Parameter(
            torch.randn(cfg.max_local_mem_tokens, de) * (0.2 / math.sqrt(de))
        )
        self.global_type_emb = nn.Parameter(torch.randn(de) * (0.2 / math.sqrt(de)))
        self.no_ctx_mem = nn.Parameter(torch.randn(de) * (1.0 / math.sqrt(de)))
        self.query_embed_proj = nn.Linear(d, de, bias=False)

        self.cand_encoder = CandidateEncoder(cfg)
        self.stage1_logit_scale = nn.Parameter(torch.tensor([math.log(12.0)]))
        self.stage1_freq_scale = nn.Parameter(torch.tensor([2.0]))
        self.stage1_rank_scale = nn.Parameter(torch.tensor([0.5]))
        self.reranker = Stage2CrossSetReranker(cfg)

    def stage1_temperature(self) -> torch.Tensor:
        return self.stage1_logit_scale.exp().clamp(1.0, 50.0)

    def freq_scale(self) -> torch.Tensor:
        return self.stage1_freq_scale.clamp(0.0, 8.0)

    def rank_scale(self) -> torch.Tensor:
        return self.stage1_rank_scale.clamp(0.0, 4.0)

    def encode_context(
        self,
        local_ids: torch.Tensor,
        local_mask: torch.Tensor,
        right_ids: torch.Tensor,
        right_mask: torch.Tensor,
        global_ids: torch.Tensor,
        global_tok_mask: torch.Tensor,
        global_chunk_mask: torch.Tensor,
        query_ids: torch.Tensor,
        query_mask: torch.Tensor,
        packed_global: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        戻り値:
          context_vec: [B, d_embed]
          ctx_mem: [B, M, d_embed]
          ctx_mem_mask: [B, M]
          query_embed: [B, d_embed]
        """
        b, t_loc = local_ids.shape
        d = self.config.d_model
        de = self.config.d_embed
        max_loc_mem = self.config.max_local_mem_tokens
        device = local_ids.device

        # 1. Fast Local Left Stream（左文脈専用: カーソル直前トークンで h_fast + 末尾最大32隠れ状態抽出）
        h = self.tok_embed(local_ids)
        for layer in self.fast_layers:
            h = layer(h, local_mask)

        lengths = local_mask.long().sum(dim=-1)  # [B]
        has_local = lengths > 0
        last_idx = (lengths - 1).clamp_min(0)
        batch_ar = torch.arange(b, device=device)
        h_fast_seq = h[batch_ar, last_idx]
        h_fast = torch.where(
            has_local.unsqueeze(-1),
            h_fast_seq,
            self.fast_no_local.to(h_fast_seq.dtype).unsqueeze(0).expand(b, d),
        )

        # 各サンプルの末尾最大 max_loc_mem 個の有効トークンを抽出し、カーソル距離 dist=0..31 を付与
        m_loc = min(max_loc_mem, t_loc)
        # 相対オフセット: pos_in_win = 0..m_loc-1 -> 末尾に近いほど dist が小さい
        win_offsets = torch.arange(m_loc, device=device).unsqueeze(0)  # [1, m_loc]
        start_idx = (lengths - m_loc).clamp_min(0).unsqueeze(1)  # [B, 1]
        gather_idx = (start_idx + win_offsets).clamp(max=max(0, t_loc - 1))  # [B, m_loc]
        valid_len = lengths.clamp(max=m_loc).unsqueeze(1)  # [B, 1]
        loc_mem_mask = win_offsets < valid_len  # [B, m_loc]
        h_loc_mem = h[batch_ar.unsqueeze(1), gather_idx]  # [B, m_loc, d]
        dist_idx = (valid_len - 1 - win_offsets).clamp(min=0, max=max_loc_mem - 1)  # [B, m_loc]
        loc_mem = self.ctx_mem_proj(h_loc_mem) + self.local_dist_emb[dist_idx].to(h_loc_mem.dtype)

        # 2. 独立 Right Encoder
        r_emb = self.tok_embed(right_ids)
        h_right = self.right_encoder(r_emb, right_mask)

        # 3. Slow Global Stream（平均 h_slow + 8 スロット個別列、packed 対応でパディング計算を削減）
        if packed_global is not None:
            pg_ids, pg_tmask, pg_b, pg_n = packed_global
            n_max_chunks = global_chunk_mask.shape[1]
            if pg_ids.shape[0] > 0:
                pg_emb = self.tok_embed(pg_ids)
                pg_vecs = self.global_encoder.encode_chunks_packed(pg_emb, pg_tmask)
                g_chunks = pg_vecs.new_zeros((b, n_max_chunks, d))
                g_chunks[pg_b, pg_n] = pg_vecs
            else:
                g_chunks = h_fast.new_zeros((b, n_max_chunks, d))
        else:
            g_emb = self.tok_embed(global_ids)
            g_chunks = self.global_encoder.encode_chunks(g_emb, global_tok_mask)
        h_slow, g_slots, has_global = self.global_encoder.aggregate_chunks_with_slots(
            g_chunks, global_chunk_mask
        )
        glob_mem = self.ctx_mem_proj(g_slots) + self.global_type_emb.to(g_slots.dtype).view(1, 1, de)
        glob_mem_mask = has_global.unsqueeze(1).expand(b, self.config.n_global_slots)

        # 4. 文脈メモリ列結合（常に no_ctx_mem スロットをマスク付き付与して GPU 同期を完全排除）
        ctx_mem = torch.cat([loc_mem, glob_mem], dim=1)  # [B, m_loc + S, de]
        ctx_mem_mask = torch.cat([loc_mem_mask, glob_mem_mask], dim=1)
        any_mem = ctx_mem_mask.any(dim=-1)  # [B]
        fallback = self.no_ctx_mem.to(ctx_mem.dtype).view(1, 1, de).expand(b, 1, de)
        ctx_mem = torch.cat([ctx_mem, fallback], dim=1)
        ctx_mem_mask = torch.cat([ctx_mem_mask, (~any_mem).unsqueeze(1)], dim=1)

        # 5. Query Reading (Stage 2 Cross-Attention 専用)
        q_emb = self.tok_embed(query_ids)
        h_query = self.query_encoder(q_emb, query_mask)
        query_embed = F.normalize(self.query_embed_proj(h_query), p=2, dim=-1, eps=NORM_EPS)

        # 6. Stage 1 Fusion: [h_fast, h_right, h_slow] のみ（文脈空なら厳密にゼロベクトル）
        has_right = right_mask.any(dim=-1)
        has_any_ctx = has_local | has_right | has_global
        concat = torch.cat([h_fast, h_right, h_slow], dim=-1)
        normed = rms_norm(concat, self.fusion_norm)
        c = self.fusion_proj(normed)
        context_vec = F.normalize(c, p=2, dim=-1, eps=NORM_EPS)
        context_vec = torch.where(
            has_any_ctx.unsqueeze(-1), context_vec, torch.zeros_like(context_vec)
        )

        return context_vec, ctx_mem, ctx_mem_mask, query_embed

    def encode_candidates(
        self,
        cand_ids: torch.Tensor,
        cand_tok_mask: torch.Tensor,
        packed_cand: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        batch_k_shape: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        if packed_cand is not None:
            pc_ids, pc_tmask, pc_b, pc_k = packed_cand
            b, k = batch_k_shape if batch_k_shape is not None else (cand_ids.shape[0], cand_ids.shape[1])
            emb = self.tok_embed(pc_ids)
            valid_vecs = self.cand_encoder(emb, pc_tmask)
            out = valid_vecs.new_zeros((b, k, self.config.d_embed))
            out[pc_b, pc_k] = valid_vecs
            return out
        b, k, t = cand_ids.shape
        emb = self.tok_embed(cand_ids.reshape(b * k, t))
        out = self.cand_encoder(emb, cand_tok_mask.reshape(b * k, t))
        return out.view(b, k, -1)

    def forward(
        self,
        local_ids: torch.Tensor,
        local_mask: torch.Tensor,
        right_ids: torch.Tensor,
        right_mask: torch.Tensor,
        global_ids: torch.Tensor,
        global_tok_mask: torch.Tensor,
        global_chunk_mask: torch.Tensor,
        query_ids: torch.Tensor,
        query_mask: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_tok_mask: torch.Tensor,
        cand_mask: torch.Tensor,
        cand_scalars: torch.Tensor,
        targets: torch.Tensor | None = None,
        teacher_logits: torch.Tensor | None = None,
        inject_missed_gold_prob: float = 0.5,
        packed_global: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        packed_cand: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        cand_scalars: [B, K, 5] = [freq_prior, rank_prior, is_okuri, is_single_kanji, ann_overlap]
        """
        ctx, ctx_mem, ctx_mem_mask, query_embed = self.encode_context(
            local_ids,
            local_mask,
            right_ids,
            right_mask,
            global_ids,
            global_tok_mask,
            global_chunk_mask,
            query_ids,
            query_mask,
            packed_global=packed_global,
        )
        cands = self.encode_candidates(
            cand_ids,
            cand_tok_mask,
            packed_cand=packed_cand,
            batch_k_shape=(cand_mask.shape[0], cand_mask.shape[1]),
        )
        temp = self.stage1_temperature()
        f_scale = self.freq_scale()
        r_scale = self.rank_scale()

        sim = torch.einsum("bd,bkd->bk", ctx.float(), cands.float())
        stage1_logits = temp.float() * sim
        freq_prior = cand_scalars[:, :, 0].float()
        rank_prior = cand_scalars[:, :, 1].float()
        prior_contrib = f_scale.float() * freq_prior + r_scale.float() * rank_prior
        stage1_with_prior = stage1_logits + prior_contrib

        b, k_all = stage1_logits.shape
        topk = min(self.config.stage1_topk, k_all)

        # オンライン Top-K 選別（完全 GPU ベクトル化: ホスト同期 0 回）
        rank_key = stage1_with_prior.detach().masked_fill(~cand_mask, -1e9)
        topk_idx = rank_key.topk(topk, dim=-1).indices  # [B, topk]

        if targets is not None:
            hit_mask = topk_idx == targets.unsqueeze(1)  # [B, topk]
            in_topk = hit_mask.any(dim=-1)  # [B]
            hit_pos = hit_mask.long().argmax(dim=-1)  # [B]
            if self.training and inject_missed_gold_prob > 0.0:
                inject = (~in_topk) & (
                    torch.rand((b,), device=ctx.device) < inject_missed_gold_prob
                )
                last_col = torch.where(inject, targets, topk_idx[:, topk - 1])
                if topk > 1:
                    topk_idx = torch.cat([topk_idx[:, : topk - 1], last_col.unsqueeze(1)], dim=1)
                else:
                    topk_idx = last_col.unsqueeze(1)
                topk_targets = torch.where(
                    in_topk, hit_pos, torch.full_like(hit_pos, topk - 1)
                )
                stage2_active = in_topk | inject
            else:
                topk_targets = hit_pos
                stage2_active = in_topk
        else:
            stage2_active = torch.ones((b,), dtype=torch.bool, device=ctx.device)
            topk_targets = torch.zeros((b,), dtype=torch.long, device=ctx.device)

        batch_ar = torch.arange(b, device=ctx.device).unsqueeze(1)
        top_cands = cands[batch_ar, topk_idx]  # [B, topk, D]
        top_s1 = stage1_logits[batch_ar, topk_idx]  # [B, topk]
        top_s1_prior = stage1_with_prior[batch_ar, topk_idx]  # [B, topk]
        top_scalars = cand_scalars[batch_ar, topk_idx]  # [B, topk, 5]
        top_mask = cand_mask[batch_ar, topk_idx]  # [B, topk]

        deltas = self.reranker(
            ctx_mem, ctx_mem_mask, query_embed, top_cands, top_s1, top_scalars, top_mask
        )
        final_top_logits = top_s1_prior + deltas

        # 全候補配列へ戻したスコアも返す（評価・パリティ確認用）
        full_final = stage1_with_prior.clone()
        full_final.scatter_(1, topk_idx, final_top_logits)

        out = {
            "context_vec": ctx,
            "cand_vecs": cands,
            "stage1_logits": stage1_logits,
            "prior_contrib": prior_contrib,
            "stage1_with_prior": stage1_with_prior,
            "topk_idx": topk_idx,
            "topk_mask": top_mask,
            "topk_targets": topk_targets,
            "stage2_active": stage2_active,
            "stage2_deltas": deltas,
            "final_top_logits": final_top_logits,
            "final_logits": full_final,
            "temperature": temp,
        }
        if teacher_logits is not None:
            out["teacher_full_logits"] = teacher_logits
            out["teacher_top_logits"] = teacher_logits[batch_ar, topk_idx]
        return out
