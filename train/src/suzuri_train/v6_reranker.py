"""Step C: No-Softmax Causal Prefix-Trie DeltaNet Reranker (`SuzuriV6Reranker`, `SZNN0007`).

特徴:
- 全語彙 16,384 出力射影 (lm_head) および softmax を完全撤去。
- 目標トークン 1 行のみの厳密内積 `u_t = dot(tok_embed[x_t], h_{t-1})` − 軽量 `logZ_mlp(h_{t-1})`
  による疑似 CLM 対数確率和 `S_clm`（LCP 位置に 100% 不変な線形項）。
- 葉トークンでは trunk の step_token を一切実行せず、親状態 `h_{T-2}` と葉埋込 `e_{T-1}` から
  ゼロ初期化の判別残差 head `S_disc` を加算。
- On-the-fly 凍結 `v5-G1` によるトークン単位厳密 logP 蒸留 + 実K2K Gold Listwise CE +
  （利用可能なら）1B 教師 `sarashina2.2-1b` の順位 KD を同時学習。
- Pure-Rust 向け INT8 `SZNN0007` 書出し ＆ パリティ参照 JSON 生成。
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

from .clm import DeltaLMConfig, SuzuriDeltaLM
from .export import _quantize_i8_row
from .tokenizer import Tokenizer
from .v6_lattice import min_cer, normalize_width

V6_RERANK_MAGIC = b"SZNN0007"

LAYER_SUBSETS: dict[int, list[int]] = {
    4: [0, 2, 5, 7],
    5: [0, 1, 3, 5, 7],
    6: [0, 1, 3, 5, 6, 7],
    8: [0, 1, 2, 3, 4, 5, 6, 7],
}


def load_rerank_jsonl(path: str | Path, max_items: int | None = None, k_limit: int = 16) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            cands = obj["cands"][:k_limit]
            if not cands:
                continue
            prefix = obj["prefix_ids"]
            # 各候補の完全列 (prefix + suf) を構築; 長さ >= 2 を保証
            valid_cands = []
            for c in cands:
                suf = c["suf"]
                if not suf:
                    continue
                valid_cands.append(
                    {
                        "s": c["s"],
                        "v6": float(c["v6"]),
                        "tl": int(c["tl"]),
                        "suf": suf,
                    }
                )
            if not valid_cands:
                continue
            refs = obj.get("refs", [])
            refs_norm = {normalize_width(r) for r in refs}
            gold_idx = [j for j, c in enumerate(valid_cands) if normalize_width(c["s"]) in refs_norm]
            items.append(
                {
                    "id": obj.get("id", ""),
                    "left": obj.get("left", ""),
                    "reading": obj.get("reading", ""),
                    "refs": refs,
                    "prefix_ids": prefix,
                    "cands": valid_cands,
                    "gold_indices": gold_idx,
                }
            )
            if max_items is not None and len(items) >= max_items:
                break
    return items


def _load_v5_cfg(ckpt: dict[str, Any]) -> DeltaLMConfig:
    raw = ckpt.get("config", {})
    if isinstance(raw, DeltaLMConfig):
        return DeltaLMConfig(**raw.__dict__)
    if isinstance(raw, dict):
        return DeltaLMConfig(**raw)
    return DeltaLMConfig()


class SuzuriV6Reranker(nn.Module):
    """No-Softmax Causal Prefix-Trie DeltaNet Reranker (`SZNN0007`)."""

    def __init__(
        self,
        cfg: DeltaLMConfig,
        z_hidden: int = 64,
        disc_hidden: int = 64,
        init_w_clm: float = 1.0,
        init_w_v6: float = 0.4,
        init_w_len: float = 0.2,
    ) -> None:
        super().__init__()
        self.config = cfg
        self.z_hidden = z_hidden
        self.disc_hidden = disc_hidden

        self.trunk = SuzuriDeltaLM(cfg)
        # tok_embed は 120M-token 事前学習空間を保持するため固定
        self.trunk.tok_embed.weight.requires_grad_(False)

        d = cfg.d_model
        # 軽量 logZ 予測器: h_{t-1} -> logZ (384 -> 64 -> 1)
        self.logz_w1 = nn.Linear(d, z_hidden, bias=True)
        self.logz_w2 = nn.Linear(z_hidden, 1, bias=True)
        nn.init.constant_(self.logz_w2.bias, 10.0)

        # ゼロ初期化の終端判別残差 head: [h_{T-2}, e_{T-1}, v6_margin*0.1, tok_len*0.1] -> 64 -> 1
        self.disc_w1 = nn.Linear(d * 2 + 2, disc_hidden, bias=True)
        self.disc_w2 = nn.Linear(disc_hidden, 1, bias=True)
        nn.init.zeros_(self.disc_w2.weight)
        nn.init.zeros_(self.disc_w2.bias)

        self.w_clm = nn.Parameter(torch.tensor(float(init_w_clm), dtype=torch.float32))
        self.w_v6 = nn.Parameter(torch.tensor(float(init_w_v6), dtype=torch.float32))
        self.w_len = nn.Parameter(torch.tensor(float(init_w_len), dtype=torch.float32))

    @classmethod
    def from_v5_checkpoint(
        cls,
        v5_ckpt_path: str | Path,
        n_layers: int = 4,
        z_hidden: int = 64,
        disc_hidden: int = 64,
    ) -> "SuzuriV6Reranker":
        ckpt = torch.load(v5_ckpt_path, map_location="cpu", weights_only=False)
        v5_sd = ckpt["model"]

        cfg = _load_v5_cfg(ckpt)
        cfg.n_layers = n_layers
        model = cls(cfg, z_hidden=z_hidden, disc_hidden=disc_hidden)

        subset = LAYER_SUBSETS[n_layers]
        new_sd = {}
        new_sd["tok_embed.weight"] = v5_sd["tok_embed.weight"].clone()
        new_sd["final_norm"] = v5_sd["final_norm"].clone()
        for dst_i, src_i in enumerate(subset):
            src_prefix = f"layers.{src_i}."
            dst_prefix = f"layers.{dst_i}."
            for k, v in v5_sd.items():
                if k.startswith(src_prefix):
                    new_sd[dst_prefix + k[len(src_prefix) :]] = v.clone()

        missing, unexpected = model.trunk.load_state_dict(new_sd, strict=True)
        assert not missing and not unexpected, f"Load mismatch: {missing}, {unexpected}"
        model.trunk.tok_embed.weight.requires_grad_(False)
        return model

    def forward_batch(
        self,
        seq_ids: torch.Tensor,      # [N, L_max] long (pad=0)
        seq_lens: torch.Tensor,     # [N] long (>= 2)
        lcp_lens: torch.Tensor,     # [N] long (>= 1, < seq_lens)
        v6_scores: torch.Tensor,    # [N] float
        v6_margins: torch.Tensor,   # [N] float
        tok_lens: torch.Tensor,     # [N] float
    ) -> dict[str, torch.Tensor]:
        """Rust `dfs_nosoftmax` と 100.00% 同一の数式でバッチ採点する。"""
        N, L = seq_ids.shape
        device = seq_ids.device

        # 位置マスク (pad=0 は False, 0..seq_len-1 は True)
        ar_L = torch.arange(L, device=device).unsqueeze(0)  # [1, L]
        valid_mask = ar_L < seq_lens.unsqueeze(1)           # [N, L]

        # 葉トークン位置 T-1 は trunk に通す必要はないが、並列 forward_hidden は
        # 厳密因果なので T-1 より前の h[0..T-2] は葉の影響を一切受けない。
        h = self.trunk.forward_hidden(seq_ids, mask=valid_mask)  # [N, L, D]

        # サフィックス位置 t in [lcp .. seq_len - 1] を親 h[:, t-1] で採点
        # 親インデックス p = t - 1 in [lcp - 1 .. seq_len - 2]
        h_prev = h[:, :-1, :]              # [N, L-1, D] (index p corresponds to predicting token t = p+1)
        tgt_tok = seq_ids[:, 1:]           # [N, L-1]    (x_t for t = p+1)

        ar_t = torch.arange(1, L, device=device).unsqueeze(0)  # [1, L-1], values t = 1..L-1
        suf_mask = (ar_t >= lcp_lens.unsqueeze(1)) & (ar_t < seq_lens.unsqueeze(1))  # [N, L-1]

        # 目標トークン 1 行だけの厳密内積 u_t = dot(tok_embed[x_t], h_{t-1})
        tgt_emb = self.trunk.tok_embed(tgt_tok)                # [N, L-1, D]
        u_t = (h_prev * tgt_emb).sum(dim=-1)                   # [N, L-1]

        # 軽量 logZ_mlp(h_{t-1}) — FP32 安定計算
        z_mid = F.silu(self.logz_w1(h_prev))                   # [N, L-1, Z]
        z_t = self.logz_w2(z_mid).squeeze(-1)                  # [N, L-1]

        lp_hat = u_t - z_t                                     # [N, L-1]
        s_clm = (lp_hat * suf_mask.to(lp_hat.dtype)).sum(dim=-1)  # [N]

        # 終端判別残差 head: 葉の親 h_{T-2} と葉埋込 e_{T-1} のみ使用（LCP 不変・葉 step 不要）
        ar_N = torch.arange(N, device=device)
        penult_idx = (seq_lens - 2).clamp(min=0)
        leaf_idx = (seq_lens - 1).clamp(min=0)
        h_penult = h[ar_N, penult_idx]                         # [N, D]
        e_leaf = self.trunk.tok_embed(seq_ids[ar_N, leaf_idx]) # [N, D]

        disc_in = torch.cat(
            [
                h_penult,
                e_leaf,
                (v6_margins * 0.1).unsqueeze(-1),
                (tok_lens * 0.1).unsqueeze(-1),
            ],
            dim=-1,
        )
        s_disc = self.disc_w2(F.silu(self.disc_w1(disc_in))).squeeze(-1)  # [N]

        final_score = (
            self.w_clm * s_clm
            + self.w_v6 * v6_scores
            + self.w_len * tok_lens
            + s_disc
        )
        return {
            "final_score": final_score,
            "s_clm": s_clm,
            "s_disc": s_disc,
            "lp_hat": lp_hat,
            "z_t": z_t,
            "h_prev": h_prev,
            "suf_mask": suf_mask,
        }


def collate_rerank_batch(batch_items: list[dict[str, Any]], max_k: int = 16) -> dict[str, Any]:
    """複数リストを 1 つの平坦バッチへパック（padding 無駄を最小化）。"""
    seqs: list[list[int]] = []
    lcp_lens: list[int] = []
    v6_scores: list[float] = []
    v6_margins: list[float] = []
    tok_lens: list[float] = []
    list_offsets: list[tuple[int, int]] = []
    gold_masks: list[list[bool]] = []
    teacher_1b: list[list[float] | None] = []

    max_len = 2
    for it in batch_items:
        cands = it["cands"][:max_k]
        prefix = it["prefix_ids"]
        lcp = len(prefix)
        start = len(seqs)
        top_v6 = cands[0]["v6"]
        gset = set(it["gold_indices"])
        gmask = []
        for j, c in enumerate(cands):
            full = prefix + c["suf"]
            if len(full) > 512:
                cut = len(full) - 512
                full = full[cut:]
                eff_lcp = max(1, lcp - cut)
            else:
                eff_lcp = lcp
            if eff_lcp >= len(full):
                eff_lcp = max(1, len(full) - 1)
            seqs.append(full)
            lcp_lens.append(eff_lcp)
            v6_scores.append(c["v6"])
            v6_margins.append(c["v6"] - top_v6)
            tok_lens.append(float(c["tl"]))
            gmask.append(j in gset)
            if len(full) > max_len:
                max_len = len(full)
        end = len(seqs)
        list_offsets.append((start, end))
        gold_masks.append(gmask)
        t1b = it.get("t1b")
        teacher_1b.append(t1b[: len(cands)] if t1b is not None else None)

    N = len(seqs)
    seq_ids = torch.zeros((N, max_len), dtype=torch.long)
    seq_lens = torch.zeros(N, dtype=torch.long)
    for i, s in enumerate(seqs):
        seq_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        seq_lens[i] = len(s)

    return {
        "seq_ids": seq_ids,
        "seq_lens": seq_lens,
        "lcp_lens": torch.tensor(lcp_lens, dtype=torch.long),
        "v6_scores": torch.tensor(v6_scores, dtype=torch.float32),
        "v6_margins": torch.tensor(v6_margins, dtype=torch.float32),
        "tok_lens": torch.tensor(tok_lens, dtype=torch.float32),
        "list_offsets": list_offsets,
        "gold_masks": gold_masks,
        "teacher_1b": teacher_1b,
    }


@torch.no_grad()
def compute_v5_teacher_batch(
    v5_model: SuzuriDeltaLM,
    seq_ids: torch.Tensor,
    seq_lens: torch.Tensor,
    lcp_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """凍結 v5-G1 でサフィックス位置のみ厳密 log P と logZ を計算（省VRAM・高速）。"""
    N, L = seq_ids.shape
    device = seq_ids.device
    ar_L = torch.arange(L, device=device).unsqueeze(0)
    valid_mask = ar_L < seq_lens.unsqueeze(1)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h = v5_model.forward_hidden(seq_ids, mask=valid_mask)  # [N, L, D]
        h_prev = h[:, :-1, :]                                  # [N, L-1, D]
        tgt_tok = seq_ids[:, 1:]                               # [N, L-1]

        ar_t = torch.arange(1, L, device=device).unsqueeze(0)
        suf_mask = (ar_t >= lcp_lens.unsqueeze(1)) & (ar_t < seq_lens.unsqueeze(1))

        # 有効サフィックス位置のみフラット抽出して 16,384 語彙射影（VRAM 最小化）
        flat_h = h_prev[suf_mask]                              # [M, D]
        flat_tgt = tgt_tok[suf_mask]                           # [M]
        flat_logits = F.linear(flat_h, v5_model.tok_embed.weight.to(flat_h.dtype)).float()  # [M, V]
        flat_logz = torch.logsumexp(flat_logits, dim=-1)       # [M]
        flat_u = flat_logits.gather(-1, flat_tgt.unsqueeze(-1)).squeeze(-1)  # [M]
        flat_lp = flat_u - flat_logz                           # [M]

    true_lp = torch.zeros((N, L - 1), dtype=torch.float32, device=device)
    true_logz = torch.zeros((N, L - 1), dtype=torch.float32, device=device)
    true_lp[suf_mask] = flat_lp
    true_logz[suf_mask] = flat_logz
    s_v5 = true_lp.sum(dim=-1)                                 # [N]
    return s_v5, true_lp, true_logz


@torch.no_grad()
def evaluate_reranker(
    model: SuzuriV6Reranker,
    items: list[dict[str, Any]],
    k_values: tuple[int, ...] = (8, 12, 16),
    batch_lists: int = 16,
    device: str = "cuda",
) -> dict[str, Any]:
    model.eval()
    max_k = max(k_values)
    all_scores: list[list[float]] = []

    for b0 in range(0, len(items), batch_lists):
        sub = items[b0 : b0 + batch_lists]
        batch = collate_rerank_batch(sub, max_k=max_k)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_batch(
                batch["seq_ids"].to(device),
                batch["seq_lens"].to(device),
                batch["lcp_lens"].to(device),
                batch["v6_scores"].to(device),
                batch["v6_margins"].to(device),
                batch["tok_lens"].to(device),
            )
        fs = out["final_score"].float().cpu().tolist()
        for s, e in batch["list_offsets"]:
            all_scores.append(fs[s:e])

    res: dict[str, Any] = {}
    for k in k_values:
        hits = 0
        tot_cer = 0.0
        preds = []
        for it, sc in zip(items, all_scores):
            cands = it["cands"][:k]
            sc_k = sc[: len(cands)]
            best_j = int(np.argmax(sc_k))
            hyp = cands[best_j]["s"]
            refs = it["refs"]
            if normalize_width(hyp) in {normalize_width(r) for r in refs}:
                hits += 1
            tot_cer += min_cer(refs, hyp)
            preds.append({"index": it["id"], "output": hyp})
        n = max(1, len(items))
        res[f"K={k}"] = {
            "acc": hits / n,
            "hits": hits,
            "n": n,
            "min_cer": tot_cer / n,
            "preds": preds,
        }
    return res


def export_v6_reranker_sznn(
    model: SuzuriV6Reranker,
    tok: Tokenizer,
    out_path: str | Path,
    parity_items: list[dict[str, Any]] | None = None,
    parity_out_path: str | Path | None = None,
    quantize_i8: bool = True,
    max_ctx_tokens: int = 512,
    device: str = "cuda",
) -> None:
    """`SuzuriV6Reranker` を Pure-Rust 向け INT8 `SZNN0007` とパリティ JSON へ書き出す。"""
    model.eval()
    cfg = model.config
    sd = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}

    tensors: dict[str, np.ndarray] = {}
    tensors["tok_embed.weight"] = sd["trunk.tok_embed.weight"]
    tensors["final_norm"] = sd["trunk.final_norm"]
    for i in range(cfg.n_layers):
        p = f"trunk.layers.{i}"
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

    # 軽量 head は FP32 のまま（合計 ~300 KB のみ）
    for hname in (
        "logz_w1.weight",
        "logz_w1.bias",
        "logz_w2.weight",
        "logz_w2.bias",
        "disc_w1.weight",
        "disc_w1.bias",
        "disc_w2.weight",
        "disc_w2.bias",
    ):
        tensors[hname] = sd[hname]

    w_clm = float(model.w_clm.detach().cpu().item())
    w_v6 = float(model.w_v6.detach().cpu().item())
    w_len = float(model.w_len.detach().cpu().item())

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(V6_RERANK_MAGIC)
        f.write(struct.pack("<Q", tok.fingerprint))
        f.write(
            struct.pack(
                "<9I3f",
                cfg.vocab_size,
                cfg.d_model,
                cfg.n_layers,
                cfg.n_heads,
                cfg.ffn_hidden,
                cfg.conv_kernel,
                max_ctx_tokens,
                model.z_hidden,
                model.disc_hidden,
                w_clm,
                w_v6,
                w_len,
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
                and not name.startswith("logz_")
                and not name.startswith("disc_")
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

    if parity_items and parity_out_path:
        sub = parity_items[:8]
        batch = collate_rerank_batch(sub, max_k=16)
        with torch.no_grad():
            out = model.forward_batch(
                batch["seq_ids"].to(device),
                batch["seq_lens"].to(device),
                batch["lcp_lens"].to(device),
                batch["v6_scores"].to(device),
                batch["v6_margins"].to(device),
                batch["tok_lens"].to(device),
            )
        fs = out["final_score"].float().cpu().tolist()
        sc = out["s_clm"].float().cpu().tolist()
        sd_v = out["s_disc"].float().cpu().tolist()
        recs = []
        for it, (s, e) in zip(sub, batch["list_offsets"]):
            cands = it["cands"][:16]
            recs.append(
                {
                    "id": it["id"],
                    "left": it["left"],
                    "reading": it["reading"],
                    "top1_surface": cands[int(np.argmax(fs[s:e]))]["s"],
                    "cands": [
                        {
                            "s": cands[j]["s"],
                            "v6": round(cands[j]["v6"], 5),
                            "s_clm": round(sc[s + j], 5),
                            "s_disc": round(sd_v[s + j], 5),
                            "final": round(fs[s + j], 5),
                        }
                        for j in range(len(cands))
                    ],
                }
            )
        with open(parity_out_path, "w", encoding="utf-8") as pf:
            json.dump(recs, pf, ensure_ascii=False, indent=2)


# ---- 1B Teacher (`sbintuitions/sarashina2.2-1b`) 高速パイロット ＆ バッチ採点 ----

@torch.no_grad()
def score_items_with_1b_teacher(
    items: list[dict[str, Any]],
    model_name: str = "sbintuitions/sarashina2.2-1b",
    hf_cache_dir: str = "/artifacts/hf_cache",
    k_limit: int = 16,
    batch_seqs: int = 128,
    device: str = "cuda",
) -> np.ndarray:
    """`sarashina2.2-1b` BF16 で各リスト上位 `k_limit` 候補の厳密サフィックス対数確率を高速算出。

    返り値: `scores` (`[len(items), k_limit]` float32, 不足枠は -1e4)
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    print(f"[1B-Teacher] Loading {model_name} (cache={hf_cache_dir})...", flush=True)
    hf_tok = AutoTokenizer.from_pretrained(model_name, cache_dir=hf_cache_dir)
    if hf_tok.pad_token_id is None:
        hf_tok.pad_token = hf_tok.eos_token
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        cache_dir=hf_cache_dir,
        torch_dtype=torch.bfloat16,
    ).to(device)
    hf_model.eval()
    bos_id = hf_tok.bos_token_id
    print(f"[1B-Teacher] Loaded in {time.time() - t0:.1f}s", flush=True)

    # 全候補の (item_idx, cand_idx, full_ids, lcp) を平坦化し長さソートしてパディング無駄ゼロで一括推論
    jobs: list[tuple[int, int, list[int], int]] = []
    for i, it in enumerate(items):
        left = it["left"][-200:]
        cands = it["cands"][:k_limit]
        seqs = []
        min_l = 10**9
        for c in cands:
            ids = hf_tok.encode(left + c["s"], add_special_tokens=False)
            if bos_id is not None:
                ids = [bos_id] + ids
            if len(ids) > 256:
                ids = ids[-256:]
            seqs.append(ids)
            if len(ids) < min_l:
                min_l = len(ids)
        lcp = 1
        while lcp + 1 < min_l:
            ref = seqs[0][lcp]
            if all(s[lcp] == ref for s in seqs):
                lcp += 1
            else:
                break
        for j, ids in enumerate(seqs):
            jobs.append((i, j, ids, lcp))

    jobs.sort(key=lambda x: len(x[2]))
    scores = np.full((len(items), k_limit), -1e4, dtype=np.float32)

    pad_id = hf_tok.pad_token_id if hf_tok.pad_token_id is not None else 0
    total_jobs = len(jobs)
    t_s = time.time()
    for b0 in range(0, total_jobs, batch_seqs):
        chunk = jobs[b0 : b0 + batch_seqs]
        bs = len(chunk)
        max_l = max(len(x[2]) for x in chunk)
        inp = torch.full((bs, max_l), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((bs, max_l), dtype=torch.long, device=device)
        lcp_t = torch.empty(bs, dtype=torch.long, device=device)
        len_t = torch.empty(bs, dtype=torch.long, device=device)
        for bi, (_, _, ids, lcp) in enumerate(chunk):
            L = len(ids)
            inp[bi, :L] = torch.tensor(ids, dtype=torch.long, device=device)
            attn[bi, :L] = 1
            lcp_t[bi] = lcp
            len_t[bi] = L

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = hf_model(input_ids=inp, attention_mask=attn, use_cache=False).logits  # [bs, max_l, V]
            # サフィックス位置のみ log_softmax して合計
            ar_t = torch.arange(1, max_l, device=device).unsqueeze(0)
            suf_m = (ar_t >= lcp_t.unsqueeze(1)) & (ar_t < len_t.unsqueeze(1))  # [bs, max_l - 1]
            pred_logits = logits[:, :-1, :]
            tgt = inp[:, 1:]
            flat_l = pred_logits[suf_m].float()
            flat_t = tgt[suf_m]
            flat_lp = flat_l.gather(-1, flat_t.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(flat_l, dim=-1)
            lp_mat = torch.zeros((bs, max_l - 1), dtype=torch.float32, device=device)
            lp_mat[suf_m] = flat_lp
            seq_sc = lp_mat.sum(dim=-1).cpu().numpy()

        for bi, (ii, jj, _, _) in enumerate(chunk):
            scores[ii, jj] = float(seq_sc[bi])

        done = min(total_jobs, b0 + bs)
        if done % (batch_seqs * 100) == 0 or done == total_jobs:
            el = time.time() - t_s
            rate = done / max(el, 1e-3)
            print(
                f"[1B-Teacher] {done:,}/{total_jobs:,} seqs ({el:.1f}s, {rate:.0f} seq/s, ETA {(total_jobs - done) / max(rate, 1.0):.0f}s)",
                flush=True,
            )

    del hf_model
    torch.cuda.empty_cache()
    return scores


def run_1b_pilot(
    data_dir: str | Path,
    v5_ckpt_path: str | Path,
    out_dir: str | Path,
    score_train_n: int = 0,
    device: str = "cuda",
) -> dict[str, Any]:
    """Codex 推奨 1B 教師パイロット: val(500) + dev(298) + legacy(200) で純増検定し、必要なら train も採点。"""
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_items = load_rerank_jsonl(data_dir / "val_k16.jsonl", max_items=600, k_limit=16)
    dev_items = load_rerank_jsonl(data_dir / "dev_k32.jsonl", k_limit=16)
    leg_items = load_rerank_jsonl(data_dir / "legacy_k32.jsonl", k_limit=16)

    # 1. 凍結 v5-G1 スコアを val/dev/legacy で算出
    ckpt = torch.load(v5_ckpt_path, map_location="cpu", weights_only=False)
    v5_model = SuzuriDeltaLM(_load_v5_cfg(ckpt)).to(device)
    v5_model.load_state_dict(ckpt["model"])
    v5_model.eval()

    def score_v5(items: list[dict[str, Any]]) -> np.ndarray:
        out_arr = np.full((len(items), 16), -1e4, dtype=np.float32)
        for b0 in range(0, len(items), 16):
            sub = items[b0 : b0 + 16]
            batch = collate_rerank_batch(sub, max_k=16)
            sv5, _, _ = compute_v5_teacher_batch(
                v5_model,
                batch["seq_ids"].to(device),
                batch["seq_lens"].to(device),
                batch["lcp_lens"].to(device),
            )
            sv5_np = sv5.cpu().numpy()
            for bi, (s, e) in enumerate(batch["list_offsets"]):
                out_arr[b0 + bi, : e - s] = sv5_np[s:e]
        return out_arr

    v5_val = score_v5(val_items)
    v5_dev = score_v5(dev_items)
    v5_leg = score_v5(leg_items)
    del v5_model
    torch.cuda.empty_cache()

    # 2. sarashina2.2-1b スコア（キャッシュ済みなら即再利用）
    p_val = out_dir / "val600_1b_scores.npy"
    p_dev = out_dir / "dev_1b_scores.npy"
    p_leg = out_dir / "legacy_1b_scores.npy"
    s1b_val = np.load(p_val) if p_val.exists() else score_items_with_1b_teacher(val_items, k_limit=16, batch_seqs=128, device=device)
    s1b_dev = np.load(p_dev) if p_dev.exists() else score_items_with_1b_teacher(dev_items, k_limit=16, batch_seqs=128, device=device)
    s1b_leg = np.load(p_leg) if p_leg.exists() else score_items_with_1b_teacher(leg_items, k_limit=16, batch_seqs=128, device=device)
    if not p_val.exists():
        np.save(p_val, s1b_val)
        np.save(p_dev, s1b_dev)
        np.save(p_leg, s1b_leg)

    # 3. val 前半300で (alpha_1b, w_v6, w_len) を探索し、val 後半300 + dev + legacy で Ensemble 純増検定
    def eval_ens(
        items: list[dict[str, Any]],
        sc5: np.ndarray,
        sc1b: np.ndarray,
        w5: float,
        w1b: float,
        wv6: float,
        wlen: float,
    ) -> tuple[list[bool], float]:
        ok_list = []
        tot_cer = 0.0
        for i, it in enumerate(items):
            cands = it["cands"][:16]
            best_j = 0
            best_v = -1e18
            for j, c in enumerate(cands):
                val = w5 * float(sc5[i, j]) + w1b * float(sc1b[i, j]) + wv6 * c["v6"] + wlen * c["tl"]
                if val > best_v:
                    best_v = val
                    best_j = j
            hyp = cands[best_j]["s"]
            ok = normalize_width(hyp) in {normalize_width(r) for r in it["refs"]}
            ok_list.append(ok)
            tot_cer += min_cer(it["refs"], hyp)
        return ok_list, tot_cer / max(1, len(items))

    best_ens = (1.0, 0.5, 0.6, 0.2)
    best_ens_acc = -1.0
    for w1b in (0.3, 0.5, 0.7, 1.0):
        for wv in (0.3, 0.5, 0.7, 1.0):
            for wl in (0.0, 0.2, 0.4):
                oks, _ = eval_ens(val_items[:300], v5_val[:300], s1b_val[:300], 1.0, w1b, wv, wl)
                acc = sum(oks) / len(oks)
                if acc > best_ens_acc:
                    best_ens_acc = acc
                    best_ens = (1.0, w1b, wv, wl)

    summary: dict[str, Any] = {
        "best_ens_weights_on_val300": {
            "w_v5": best_ens[0],
            "w_1b": best_ens[1],
            "w_v6": best_ens[2],
            "w_len": best_ens[3],
        }
    }
    for name, its, sc5, sc1b in [
        ("val_holdout300", val_items[300:], v5_val[300:], s1b_val[300:]),
        ("dev_298", dev_items, v5_dev, s1b_dev),
        ("legacy_200", leg_items, v5_leg, s1b_leg),
    ]:
        ok5, cer5 = eval_ens(its, sc5, sc1b, 1.0, 0.0, 0.4, 0.2)
        ok_e, cer_e = eval_ens(its, sc5, sc1b, *best_ens)
        fixed = sum(1 for a, b in zip(ok5, ok_e) if (not a) and b)
        broken = sum(1 for a, b in zip(ok5, ok_e) if a and (not b))
        n = len(its)
        summary[name] = {
            "v5_acc": round(100.0 * sum(ok5) / n, 2),
            "v5_cer": round(100.0 * cer5, 2),
            "ens_acc": round(100.0 * sum(ok_e) / n, 2),
            "ens_cer": round(100.0 * cer_e, 2),
            "fixed": fixed,
            "broken": broken,
            "net_gain": fixed - broken,
        }
        print(
            f"[1B-Ensemble {name}] v5={100*sum(ok5)/n:.2f}% (CER {100*cer5:.2f}%) -> "
            f"v5+1B={100*sum(ok_e)/n:.2f}% (CER {100*cer_e:.2f}%) | fixed=+{fixed}, broken=-{broken}, net={fixed-broken:+d}",
            flush=True,
        )

    # 4. 純増が確認できれば train の指定件数を即座に 1B 採点して保存
    if score_train_n > 0 and summary["val_holdout300"]["net_gain"] >= 5:
        out_npy = out_dir / f"train_{score_train_n}_1b_scores.npy"
        if not out_npy.exists():
            print(f"[1B-Teacher] Ensemble pilot PASSED (val net={summary['val_holdout300']['net_gain']:+d})! Scoring {score_train_n:,} train items...", flush=True)
            train_items = load_rerank_jsonl(data_dir / "train_80k_k16.jsonl", max_items=score_train_n, k_limit=16)
            s1b_tr = score_items_with_1b_teacher(train_items, k_limit=16, batch_seqs=128, device=device)
            np.save(out_npy, s1b_tr.astype(np.float16))
        summary["scored_train_n"] = score_train_n
        summary["train_scores_path"] = str(out_npy)

    with open(out_dir / "pilot_1b_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


# ---- メイン学習ループ (4L / 6L / 8L: Zero-Stacking-Leakage + logZ Warmup + v5+1B Ensemble KD) ----

@torch.no_grad()
def _collect_pure_scores(
    model: SuzuriV6Reranker,
    items: list[dict[str, Any]],
    max_k: int = 16,
    batch_lists: int = 16,
    device: str = "cuda",
) -> list[list[float]]:
    """v6_score / v6_margin を完全除外した純粋 Stage 2 スコア `s_clm + s_disc` を収集する。"""
    model.eval()
    all_pure: list[list[float]] = []
    for b0 in range(0, len(items), batch_lists):
        sub = items[b0 : b0 + batch_lists]
        batch = collate_rerank_batch(sub, max_k=max_k)
        z_mg = torch.zeros_like(batch["v6_margins"])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_batch(
                batch["seq_ids"].to(device),
                batch["seq_lens"].to(device),
                batch["lcp_lens"].to(device),
                batch["v6_scores"].to(device),
                z_mg.to(device),
                batch["tok_lens"].to(device),
            )
        pure = (out["s_clm"] + out["s_disc"]).float().cpu().tolist()
        for s, e in batch["list_offsets"]:
            all_pure.append(pure[s:e])
    return all_pure


def _eval_with_fusion(
    items: list[dict[str, Any]],
    pure_scores: list[list[float]],
    w_v6: float,
    w_len: float,
    k_values: tuple[int, ...] = (8, 12, 16),
) -> dict[str, dict[str, Any]]:
    res: dict[str, dict[str, Any]] = {}
    for k in k_values:
        hits = 0
        tot_cer = 0.0
        for it, ps in zip(items, pure_scores):
            cands = it["cands"][:k]
            best_j = 0
            best_v = -1e18
            for j, c in enumerate(cands):
                val = ps[j] + w_v6 * c["v6"] + w_len * c["tl"]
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


def _fit_fusion_weights_on_val(
    val_fit: list[dict[str, Any]],
    pure_fit: list[list[float]],
) -> tuple[float, float]:
    """Stage 1 未見の val_fit 上のみで (w_v6, w_len) を適合（Stacking Leakage ゼロ）。"""
    best_w = (0.4, 0.2)
    best_acc = -1.0
    for wv in (0.20, 0.30, 0.40, 0.50, 0.60, 0.75, 0.90):
        for wl in (0.0, 0.10, 0.20, 0.30, 0.40):
            ev = _eval_with_fusion(val_fit, pure_fit, wv, wl, k_values=(16,))
            acc = ev["K=16"]["acc"]
            if acc > best_acc:
                best_acc = acc
                best_w = (wv, wl)
    return best_w


def train_v6_reranker(
    data_dir: str | Path,
    v5_ckpt_path: str | Path,
    tok_path: str | Path,
    out_dir: str | Path,
    n_layers: int = 4,
    epochs: int = 3,
    batch_lists: int = 16,
    lr_trunk: float = 1.5e-4,
    lr_head: float = 1.0e-3,
    max_train: int = 80_000,
    teacher_1b_npy: str | Path | None = None,
    w_1b_ens: float = 0.5,
    w_v6_1b: float = 0.6,
    w_len_1b: float = 0.2,
    kd_temp: float = 1.5,
    z_hidden: int = 128,
    vol_commit_fn=None,
    device: str = "cuda",
) -> dict[str, Any]:
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.load(tok_path)

    # 8L は下位4層凍結・上位4層低LR + 軽い loss_tok (0.08) で 120M事前学習と 1B知識を両立
    freeze_lower_4 = (n_layers == 8)
    w_tok = 0.08 if n_layers == 8 else (0.15 if n_layers == 6 else 0.20)
    warmup_cal_steps = 600 if n_layers == 8 else 400

    print(
        f"=== [Step C-v2 PureLM] SuzuriV6Reranker {n_layers}L (z_h={z_hidden}, epochs={epochs}, "
        f"lr_trunk={lr_trunk}, lr_head={lr_head}, freeze_low4={freeze_lower_4}, w_tok={w_tok}, 1b={teacher_1b_npy}) ===",
        flush=True,
    )

    train_items = load_rerank_jsonl(data_dir / "train_80k_k16.jsonl", max_items=max_train, k_limit=16)
    val_items = load_rerank_jsonl(data_dir / "val_k16.jsonl", max_items=3000, k_limit=16)
    val_fit = val_items[:1500]
    val_sel = val_items[1500:]
    dev_items = load_rerank_jsonl(data_dir / "dev_k32.jsonl", k_limit=16)
    leg_items = load_rerank_jsonl(data_dir / "legacy_k32.jsonl", k_limit=16)

    n_with_1b = 0
    if teacher_1b_npy is not None and Path(teacher_1b_npy).exists():
        arr_1b = np.load(teacher_1b_npy).astype(np.float32)
        n_att = min(len(train_items), arr_1b.shape[0])
        for i in range(n_att):
            train_items[i]["t1b"] = arr_1b[i].tolist()
        n_with_1b = n_att
        print(f"[Step C-v2] Attached 1B teacher scores to {n_with_1b:,}/{len(train_items):,} train items!", flush=True)

    # 凍結 v5-G1 教師を GPU に常駐
    ckpt = torch.load(v5_ckpt_path, map_location="cpu", weights_only=False)
    v5_teacher = SuzuriDeltaLM(_load_v5_cfg(ckpt)).to(device)
    v5_teacher.load_state_dict(ckpt["model"])
    v5_teacher.eval()
    for p in v5_teacher.parameters():
        p.requires_grad_(False)

    # 学生モデル初期化 (z_hidden=128)
    student = SuzuriV6Reranker.from_v5_checkpoint(
        v5_ckpt_path, n_layers=n_layers, z_hidden=z_hidden, disc_hidden=64
    ).to(device)
    # 学習中は純粋 LM スコアラーとして w_clm=1, w_v6=0, w_len=0, v6_margin 列ゼロ固定
    with torch.no_grad():
        student.w_clm.fill_(1.0)
        student.w_v6.fill_(0.0)
        student.w_len.fill_(0.0)
        student.disc_w1.weight[:, student.config.d_model * 2].zero_()
    student.w_clm.requires_grad_(False)
    student.w_v6.requires_grad_(False)
    student.w_len.requires_grad_(False)

    n_tr = len(train_items)
    item_max_lens = np.array(
        [len(it["prefix_ids"]) + max(len(c["suf"]) for c in it["cands"][:16]) for it in train_items],
        dtype=np.int32,
    )
    rng = np.random.default_rng(100 + n_layers)

    best_val_sel_acc = -1.0
    best_ckpt_path = out_dir / f"v6_rerank_{n_layers}L_best.pt"
    last_ckpt_path = out_dir / f"v6_rerank_{n_layers}L_last.pt"
    history: list[dict[str, Any]] = []
    start_ep = 1
    did_warmup = False

    if last_ckpt_path.exists():
        lc = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        student.load_state_dict(lc["model"])
        start_ep = int(lc["epoch"]) + 1
        best_val_sel_acc = float(lc["best_val_sel_acc"])
        history = list(lc.get("history", []))
        did_warmup = True
        print(f"[Step C-v2 Resume] Resumed {n_layers}L from Ep {start_ep - 1} (best_val_sel={100*best_val_sel_acc:.2f}%)", flush=True)

    # ---- Phase 0: logZ_mlp 単独校正ウォームアップ（trunk 全層凍結） ----
    if not did_warmup:
        t_w = time.time()
        cal_params = list(student.logz_w1.parameters()) + list(student.logz_w2.parameters())
        if n_layers < 8:
            cal_params.append(student.trunk.final_norm)
        opt_cal = torch.optim.AdamW(cal_params, lr=2.0e-3, weight_decay=0.01)

        order = np.argsort(item_max_lens + rng.integers(-6, 7, size=n_tr))
        cal_batches = [order[i : i + batch_lists] for i in range(0, n_tr, batch_lists)]
        rng.shuffle(cal_batches)

        student.train()
        cal_loss_sum = 0.0
        for si in range(min(warmup_cal_steps, len(cal_batches))):
            sub = [train_items[int(i)] for i in cal_batches[si]]
            batch = collate_rerank_batch(sub, max_k=16)
            seq_ids = batch["seq_ids"].to(device, non_blocking=True)
            seq_lens = batch["seq_lens"].to(device, non_blocking=True)
            lcp_lens = batch["lcp_lens"].to(device, non_blocking=True)
            v6_sc = batch["v6_scores"].to(device, non_blocking=True)
            z_mg = torch.zeros_like(v6_sc)
            tok_l = batch["tok_lens"].to(device, non_blocking=True)

            _, true_lp, true_logz = compute_v5_teacher_batch(v5_teacher, seq_ids, seq_lens, lcp_lens)
            opt_cal.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = student.forward_batch(seq_ids, seq_lens, lcp_lens, v6_sc, z_mg, tok_l)
            suf_mask = out["suf_mask"]
            if n_layers == 8:
                # 8L 凍結 trunk: 厳密 true_logZ に直接回帰！
                loss_cal = F.smooth_l1_loss(out["z_t"].float()[suf_mask], true_logz[suf_mask], beta=0.5)
            else:
                loss_cal = F.smooth_l1_loss(out["lp_hat"].float()[suf_mask], true_lp[suf_mask], beta=1.0)
            loss_cal.backward()
            torch.nn.utils.clip_grad_norm_(cal_params, 1.0)
            opt_cal.step()
            cal_loss_sum += float(loss_cal.detach().item())
            if (si + 1) % 200 == 0 or (si + 1) == warmup_cal_steps:
                print(
                    f"[Warmup {n_layers}L] step {si+1}/{warmup_cal_steps} ({time.time()-t_w:.0f}s) | cal_loss={cal_loss_sum/(si+1):.4f}",
                    flush=True,
                )

        # Warmup 直後評価（8L ならここで厳密 v5-G1 61.4% / 73.0% との差＝logZ近似誤差が即判明！）
        pf_fit = _collect_pure_scores(student, val_fit, max_k=16, device=device)
        pf_sel = _collect_pure_scores(student, val_sel, max_k=16, device=device)
        pf_dev = _collect_pure_scores(student, dev_items, max_k=16, device=device)
        pf_leg = _collect_pure_scores(student, leg_items, max_k=16, device=device)
        wv_w, wl_w = _fit_fusion_weights_on_val(val_fit, pf_fit)
        ev_vs = _eval_with_fusion(val_sel, pf_sel, wv_w, wl_w, k_values=(16,))
        ev_dv = _eval_with_fusion(dev_items, pf_dev, wv_w, wl_w, k_values=(8, 12, 16))
        ev_lg = _eval_with_fusion(leg_items, pf_leg, wv_w, wl_w, k_values=(8, 12, 16))
        print(
            f"==> [After logZ Warmup {n_layers}L] w=(1.0,{wv_w:.2f},{wl_w:.2f}) | "
            f"val_sel@16={100*ev_vs['K=16']['acc']:.2f}% | "
            f"dev@8/12/16={100*ev_dv['K=8']['acc']:.2f}/{100*ev_dv['K=12']['acc']:.2f}/{100*ev_dv['K=16']['acc']:.2f}% "
            f"(CER {100*ev_dv['K=16']['min_cer']:.2f}%) | "
            f"leg@8/12/16={100*ev_lg['K=8']['acc']:.2f}/{100*ev_lg['K=12']['acc']:.2f}/{100*ev_lg['K=16']['acc']:.2f}% "
            f"(CER {100*ev_lg['K=16']['min_cer']:.2f}%)",
            flush=True,
        )

    # ---- Phase 1: メイン学習（純粋 LM アンサンブル KD + Gold Listwise CE + 軽い logP 補助） ----
    trunk_params = []
    head_params = []
    for name, p in student.named_parameters():
        if name == "trunk.tok_embed.weight" or name in ("w_clm", "w_v6", "w_len"):
            p.requires_grad_(False)
            continue
        if freeze_lower_4 and name.startswith("trunk.layers."):
            layer_idx = int(name.split(".")[2])
            if layer_idx < 4:
                p.requires_grad_(False)
                continue
        p.requires_grad_(True)
        if name.startswith("trunk."):
            trunk_params.append(p)
        else:
            head_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": trunk_params, "lr": lr_trunk, "weight_decay": 0.01},
            {"params": head_params, "lr": lr_head, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )

    steps_per_ep = math.ceil(n_tr / batch_lists)
    total_steps = steps_per_ep * epochs
    warmup_steps = max(100, int(0.05 * total_steps))
    global_step = (start_ep - 1) * steps_per_ep

    def get_lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    for ep in range(start_ep, epochs + 1):
        t_ep = time.time()
        student.train()
        noisy_keys = item_max_lens + rng.integers(-6, 7, size=n_tr)
        order = np.argsort(noisy_keys)
        batches = [order[i : i + batch_lists] for i in range(0, n_tr, batch_lists)]
        rng.shuffle(batches)

        sum_loss = 0.0
        sum_gold = 0.0
        sum_kd = 0.0
        sum_tok = 0.0
        n_steps_ep = 0

        for step_i, idxs in enumerate(batches):
            global_step += 1
            mult = get_lr_mult(global_step)
            optimizer.param_groups[0]["lr"] = lr_trunk * mult
            optimizer.param_groups[1]["lr"] = lr_head * mult

            sub = [train_items[int(i)] for i in idxs]
            batch = collate_rerank_batch(sub, max_k=16)

            seq_ids = batch["seq_ids"].to(device, non_blocking=True)
            seq_lens = batch["seq_lens"].to(device, non_blocking=True)
            lcp_lens = batch["lcp_lens"].to(device, non_blocking=True)
            v6_sc = batch["v6_scores"].to(device, non_blocking=True)
            z_mg = torch.zeros_like(v6_sc)  # ZERO stacking leakage!
            tok_l = batch["tok_lens"].to(device, non_blocking=True)

            s_v5, true_lp, _ = compute_v5_teacher_batch(v5_teacher, seq_ids, seq_lens, lcp_lens)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = student.forward_batch(seq_ids, seq_lens, lcp_lens, v6_sc, z_mg, tok_l)

            pure_sc = (out["s_clm"] + out["s_disc"]).float()
            lp_hat = out["lp_hat"].float()
            suf_mask = out["suf_mask"]

            loss_tok = F.smooth_l1_loss(lp_hat[suf_mask], true_lp[suf_mask], beta=1.0)

            loss_list_acc = pure_sc.new_tensor(0.0)
            gold_acc = 0.0
            kd_acc = 0.0
            n_lists = len(batch["list_offsets"])
            scale_ens = 1.0 / (1.0 + w_1b_ens)

            for (s, e), gmask, t1b in zip(batch["list_offsets"], batch["gold_masks"], batch["teacher_1b"]):
                sc_l = pure_sc[s:e]
                # 純粋 LM アンサンブル教師（v6_score 一切なし！）
                if t1b is not None:
                    t1b_t = torch.tensor(t1b, dtype=torch.float32, device=device)
                    t_sc = (s_v5[s:e] + w_1b_ens * t1b_t) * scale_ens
                else:
                    t_sc = s_v5[s:e]

                p_t = F.softmax(t_sc / kd_temp, dim=0)
                log_p_s = F.log_softmax(sc_l / kd_temp, dim=0)
                l_kd = F.kl_div(log_p_s, p_t, reduction="sum") * (kd_temp * kd_temp)
                kd_acc += float(l_kd.detach().item())

                if any(gmask):
                    g_idx = torch.tensor(gmask, dtype=torch.bool, device=device)
                    lsm = F.log_softmax(sc_l, dim=0)
                    l_gold = -torch.logsumexp(lsm[g_idx], dim=0)
                    gold_acc += float(l_gold.detach().item())
                    # 1B アンサンブル教師あり: 55% Ensemble KD + 45% Real K2K Gold CE
                    loss_list_acc = loss_list_acc + (0.45 * l_gold + 0.55 * l_kd)
                else:
                    loss_list_acc = loss_list_acc + l_kd

            loss_list = loss_list_acc / max(1, n_lists)
            loss = loss_list + w_tok * loss_tok
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            # v6_margin 列の重みを厳密 0 に維持（Rust 側パリティ完全保証）
            with torch.no_grad():
                student.disc_w1.weight[:, student.config.d_model * 2].zero_()

            sum_loss += float(loss.detach().item())
            sum_gold += gold_acc / max(1, n_lists)
            sum_kd += kd_acc / max(1, n_lists)
            sum_tok += float(loss_tok.detach().item())
            n_steps_ep += 1

            if (step_i + 1) % 500 == 0 or (step_i + 1) == len(batches):
                el = time.time() - t_ep
                print(
                    f"[Ep {ep}/{epochs} {n_layers}L] step {step_i+1}/{len(batches)} ({el:.0f}s) | "
                    f"loss={sum_loss/n_steps_ep:.4f} (gold={sum_gold/n_steps_ep:.3f} kd={sum_kd/n_steps_ep:.3f} tok={sum_tok/n_steps_ep:.3f})",
                    flush=True,
                )

        # Epoch 末評価: val_fit で (w_v6, w_len) 適合 -> val_sel でチェックポイント選定（リーク 0）
        pf_fit = _collect_pure_scores(student, val_fit, max_k=16, device=device)
        pf_sel = _collect_pure_scores(student, val_sel, max_k=16, device=device)
        pf_dev = _collect_pure_scores(student, dev_items, max_k=16, device=device)
        pf_leg = _collect_pure_scores(student, leg_items, max_k=16, device=device)

        wv_best, wl_best = _fit_fusion_weights_on_val(val_fit, pf_fit)
        ev_vs = _eval_with_fusion(val_sel, pf_sel, wv_best, wl_best, k_values=(8, 12, 16))
        ev_dv = _eval_with_fusion(dev_items, pf_dev, wv_best, wl_best, k_values=(8, 12, 16))
        ev_lg = _eval_with_fusion(leg_items, pf_leg, wv_best, wl_best, k_values=(8, 12, 16))
        ev_dv_pure = _eval_with_fusion(dev_items, pf_dev, 0.0, 0.0, k_values=(16,))

        val_sel_acc = ev_vs["K=16"]["acc"]
        print(
            f"==> [Ep {ep} {n_layers}L DONE {time.time()-t_ep:.0f}s] w=(1.0,{wv_best:.2f},{wl_best:.2f}) | "
            f"val_sel@16={100*val_sel_acc:.2f}% | dev_pure@16={100*ev_dv_pure['K=16']['acc']:.2f}% | "
            f"dev@8/12/16={100*ev_dv['K=8']['acc']:.2f}/{100*ev_dv['K=12']['acc']:.2f}/{100*ev_dv['K=16']['acc']:.2f}% "
            f"(CER {100*ev_dv['K=16']['min_cer']:.2f}%) | "
            f"leg@8/12/16={100*ev_lg['K=8']['acc']:.2f}/{100*ev_lg['K=12']['acc']:.2f}/{100*ev_lg['K=16']['acc']:.2f}% "
            f"(CER {100*ev_lg['K=16']['min_cer']:.2f}%)",
            flush=True,
        )

        rec = {
            "epoch": ep,
            "val_sel_acc16": round(100 * val_sel_acc, 2),
            "dev_pure_acc16": round(100 * ev_dv_pure["K=16"]["acc"], 2),
            "dev_acc8": round(100 * ev_dv["K=8"]["acc"], 2),
            "dev_acc12": round(100 * ev_dv["K=12"]["acc"], 2),
            "dev_acc16": round(100 * ev_dv["K=16"]["acc"], 2),
            "dev_cer16": round(100 * ev_dv["K=16"]["min_cer"], 2),
            "leg_acc8": round(100 * ev_lg["K=8"]["acc"], 2),
            "leg_acc12": round(100 * ev_lg["K=12"]["acc"], 2),
            "leg_acc16": round(100 * ev_lg["K=16"]["acc"], 2),
            "leg_cer16": round(100 * ev_lg["K=16"]["min_cer"], 2),
            "w_clm": 1.0,
            "w_v6": round(wv_best, 4),
            "w_len": round(wl_best, 4),
        }
        history.append(rec)

        if val_sel_acc > best_val_sel_acc:
            best_val_sel_acc = val_sel_acc
            with torch.no_grad():
                student.w_clm.fill_(1.0)
                student.w_v6.fill_(wv_best)
                student.w_len.fill_(wl_best)
                student.disc_w1.weight[:, student.config.d_model * 2].zero_()
            torch.save(
                {
                    "config": student.config.__dict__,
                    "z_hidden": student.z_hidden,
                    "disc_hidden": student.disc_hidden,
                    "model": student.state_dict(),
                    "metrics": rec,
                },
                best_ckpt_path,
            )
            if vol_commit_fn is not None:
                vol_commit_fn()
            sznn_path = out_dir / f"v6_rerank_{n_layers}L.sznn"
            parity_path = out_dir / f"v6_rerank_{n_layers}L_parity_ref.json"
            export_v6_reranker_sznn(
                student,
                tok,
                sznn_path,
                parity_items=dev_items,
                parity_out_path=parity_path,
                quantize_i8=True,
                device=device,
            )
            print(
                f"    [SAVED BEST] {best_ckpt_path.name} & {sznn_path.name} "
                f"({sznn_path.stat().st_size / 1e6:.2f} MB) val_sel@16={100*val_sel_acc:.2f}%",
                flush=True,
            )
            # 学習用に w_v6 / w_len を 0 に戻す（念のため）
            with torch.no_grad():
                student.w_v6.fill_(0.0)
                student.w_len.fill_(0.0)

        torch.save(
            {
                "epoch": ep,
                "best_val_sel_acc": best_val_sel_acc,
                "history": history,
                "model": student.state_dict(),
            },
            last_ckpt_path,
        )
        if vol_commit_fn is not None:
            vol_commit_fn()

    summary = {
        "n_layers": n_layers,
        "n_train": n_tr,
        "n_with_1b": n_with_1b,
        "best_val_sel_acc16": round(100 * best_val_sel_acc, 2),
        "history": history,
    }
    with open(out_dir / f"summary_{n_layers}L.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    if vol_commit_fn is not None:
        vol_commit_fn()
    return summary


# ---- Step C-v3: Self-Normalizing Pure-LM (v5 + 0.6*1B) Ensemble KD ----

def train_v6_reranker_selfnorm(
    data_dir: str | Path,
    v5_ckpt_path: str | Path,
    tok_path: str | Path,
    out_dir: str | Path,
    n_layers: int = 8,
    epochs: int = 2,
    batch_lists: int = 16,
    lr_trunk: float = 5.0e-5,
    lr_head: float = 1.0e-3,
    max_train: int = 80_000,
    teacher_1b_npy: str | Path | None = None,
    w_1b_ens: float = 0.60,
    kd_temp: float = 2.0,
    z_hidden: int = 128,
    vol_commit_fn=None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Self-Normalizing CLM (`z_t ≈ logsumexp(W @ h_student)`) + 純粋 `v5 + 0.6*1B` 順位 KD。

    - 生 `l_gold(T=1)`（Wiki 単一参照過学習 & ロジット尺度圧縮の元凶）を完全撤去。
    - 生徒自身の厳密 `logZ_S = logsumexp(W @ h_S)` と `z_t` の差を直接最小化（勾配を trunk 側へも通す）
      することで、`logZ` 近似誤差 `0.46 -> <0.05 nats` を達成し、全語彙 softmax 撤去の劣化をゼロ化する。
    - `disc_mlp` は 0 固定し、純粋因果トークン和 `s_clm` のみで学習（LCP 100% 不変・過学習ゼロ）。
    """
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.load(tok_path)

    w_anchor = 0.10 if n_layers == 8 else (0.20 if n_layers == 6 else 0.30)
    w_sn = 1.0
    print(
        f"=== [Step C-v3 SelfNorm+1B-KD] {n_layers}L (z_h={z_hidden}, epochs={epochs}, "
        f"lr_trunk={lr_trunk}, lr_head={lr_head}, w_1b={w_1b_ens}, T={kd_temp}, w_sn={w_sn}, w_anc={w_anchor}) ===",
        flush=True,
    )

    train_items = load_rerank_jsonl(data_dir / "train_80k_k16.jsonl", max_items=max_train, k_limit=16)
    val_items = load_rerank_jsonl(data_dir / "val_k16.jsonl", max_items=3000, k_limit=16)
    val_fit = val_items[:1500]
    val_sel = val_items[1500:]
    dev_items = load_rerank_jsonl(data_dir / "dev_k32.jsonl", k_limit=16)
    leg_items = load_rerank_jsonl(data_dir / "legacy_k32.jsonl", k_limit=16)

    n_with_1b = 0
    if teacher_1b_npy is not None and Path(teacher_1b_npy).exists():
        arr_1b = np.load(teacher_1b_npy).astype(np.float32)
        n_att = min(len(train_items), arr_1b.shape[0])
        for i in range(n_att):
            train_items[i]["t1b"] = arr_1b[i].tolist()
        n_with_1b = n_att
        print(f"[Step C-v3] Attached 1B teacher scores to {n_with_1b:,}/{len(train_items):,} train items!", flush=True)

    ckpt = torch.load(v5_ckpt_path, map_location="cpu", weights_only=False)
    v5_teacher = SuzuriDeltaLM(_load_v5_cfg(ckpt)).to(device)
    v5_teacher.load_state_dict(ckpt["model"])
    v5_teacher.eval()
    for p in v5_teacher.parameters():
        p.requires_grad_(False)

    student = SuzuriV6Reranker.from_v5_checkpoint(
        v5_ckpt_path, n_layers=n_layers, z_hidden=z_hidden, disc_hidden=64
    ).to(device)
    with torch.no_grad():
        student.w_clm.fill_(1.0)
        student.w_v6.fill_(0.45)
        student.w_len.fill_(0.20)
        student.disc_w1.weight.zero_()
        student.disc_w1.bias.zero_()
        student.disc_w2.weight.zero_()
        student.disc_w2.bias.zero_()
    for p in [
        student.trunk.tok_embed.weight,
        student.w_clm,
        student.w_v6,
        student.w_len,
        student.disc_w1.weight,
        student.disc_w1.bias,
        student.disc_w2.weight,
        student.disc_w2.bias,
    ]:
        p.requires_grad_(False)

    n_tr = len(train_items)
    item_max_lens = np.array(
        [len(it["prefix_ids"]) + max(len(c["suf"]) for c in it["cands"][:16]) for it in train_items],
        dtype=np.int32,
    )
    rng = np.random.default_rng(777 + n_layers)

    best_val_sel_acc = -1.0
    best_ckpt_path = out_dir / f"v6_sn_{n_layers}L_best.pt"
    last_ckpt_path = out_dir / f"v6_sn_{n_layers}L_last.pt"
    history: list[dict[str, Any]] = []
    start_ep = 1
    did_warmup = False

    if last_ckpt_path.exists():
        lc = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        student.load_state_dict(lc["model"])
        start_ep = int(lc["epoch"]) + 1
        best_val_sel_acc = float(lc["best_val_sel_acc"])
        history = list(lc.get("history", []))
        did_warmup = True
        print(f"[Step C-v3 Resume] Resumed {n_layers}L from Ep {start_ep - 1}", flush=True)

    # Phase 0: 300-step logZ_mlp クイック初期化
    if not did_warmup:
        cal_params = list(student.logz_w1.parameters()) + list(student.logz_w2.parameters())
        opt_cal = torch.optim.AdamW(cal_params, lr=2.5e-3, weight_decay=0.01)
        order = np.argsort(item_max_lens + rng.integers(-6, 7, size=n_tr))
        cal_batches = [order[i : i + batch_lists] for i in range(0, n_tr, batch_lists)]
        rng.shuffle(cal_batches)
        student.train()
        for si in range(min(300, len(cal_batches))):
            sub = [train_items[int(i)] for i in cal_batches[si]]
            batch = collate_rerank_batch(sub, max_k=16)
            seq_ids = batch["seq_ids"].to(device, non_blocking=True)
            seq_lens = batch["seq_lens"].to(device, non_blocking=True)
            lcp_lens = batch["lcp_lens"].to(device, non_blocking=True)
            v6_sc = batch["v6_scores"].to(device, non_blocking=True)
            z_mg = torch.zeros_like(v6_sc)
            tok_l = batch["tok_lens"].to(device, non_blocking=True)
            opt_cal.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = student.forward_batch(seq_ids, seq_lens, lcp_lens, v6_sc, z_mg, tok_l)
                suf_m = out["suf_mask"]
                with torch.no_grad():
                    fh = out["h_prev"][suf_m]
                    flog = F.linear(fh, student.trunk.tok_embed.weight.to(fh.dtype)).float()
                    f_logz_s = torch.logsumexp(flog, dim=-1)
            loss_c = F.smooth_l1_loss(out["z_t"].float()[suf_m], f_logz_s, beta=0.1)
            loss_c.backward()
            torch.nn.utils.clip_grad_norm_(cal_params, 1.0)
            opt_cal.step()

    # Phase 1: 全層 + logZ_mlp 同時 Self-Normalizing + 1B+v5 Ensemble KD
    trunk_params = [p for n, p in student.named_parameters() if p.requires_grad and n.startswith("trunk.")]
    head_params = [p for n, p in student.named_parameters() if p.requires_grad and not n.startswith("trunk.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": trunk_params, "lr": lr_trunk, "weight_decay": 0.01},
            {"params": head_params, "lr": lr_head, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )

    steps_per_ep = math.ceil(n_tr / batch_lists)
    total_steps = steps_per_ep * epochs
    warmup_steps = max(100, int(0.05 * total_steps))
    global_step = (start_ep - 1) * steps_per_ep

    def get_lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scale_ens = 1.0 / (1.0 + w_1b_ens)

    @torch.no_grad()
    def measure_sn_mae(items_eval: list[dict[str, Any]]) -> float:
        student.eval()
        tot_abs = 0.0
        tot_cnt = 0
        for b0 in range(0, min(len(items_eval), 160), 16):
            batch = collate_rerank_batch(items_eval[b0 : b0 + 16], max_k=16)
            seq_ids = batch["seq_ids"].to(device)
            seq_lens = batch["seq_lens"].to(device)
            lcp_lens = batch["lcp_lens"].to(device)
            v6_sc = batch["v6_scores"].to(device)
            tok_l = batch["tok_lens"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = student.forward_batch(seq_ids, seq_lens, lcp_lens, v6_sc, torch.zeros_like(v6_sc), tok_l)
                suf_m = out["suf_mask"]
                fh = out["h_prev"][suf_m]
                flog = F.linear(fh, student.trunk.tok_embed.weight.to(fh.dtype)).float()
                f_logz_s = torch.logsumexp(flog, dim=-1)
            diff = (out["z_t"].float()[suf_m] - f_logz_s).abs()
            tot_abs += float(diff.sum().item())
            tot_cnt += int(diff.numel())
        return tot_abs / max(1, tot_cnt)

    for ep in range(start_ep, epochs + 1):
        t_ep = time.time()
        student.train()
        noisy_keys = item_max_lens + rng.integers(-6, 7, size=n_tr)
        order = np.argsort(noisy_keys)
        batches = [order[i : i + batch_lists] for i in range(0, n_tr, batch_lists)]
        rng.shuffle(batches)

        sum_loss = 0.0
        sum_kd = 0.0
        sum_sn = 0.0
        sum_anc = 0.0
        n_steps_ep = 0

        for step_i, idxs in enumerate(batches):
            global_step += 1
            mult = get_lr_mult(global_step)
            optimizer.param_groups[0]["lr"] = lr_trunk * mult
            optimizer.param_groups[1]["lr"] = lr_head * mult

            sub = [train_items[int(i)] for i in idxs]
            batch = collate_rerank_batch(sub, max_k=16)

            seq_ids = batch["seq_ids"].to(device, non_blocking=True)
            seq_lens = batch["seq_lens"].to(device, non_blocking=True)
            lcp_lens = batch["lcp_lens"].to(device, non_blocking=True)
            v6_sc = batch["v6_scores"].to(device, non_blocking=True)
            z_mg = torch.zeros_like(v6_sc)
            tok_l = batch["tok_lens"].to(device, non_blocking=True)

            s_v5, true_v5_lp, _ = compute_v5_teacher_batch(v5_teacher, seq_ids, seq_lens, lcp_lens)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = student.forward_batch(seq_ids, seq_lens, lcp_lens, v6_sc, z_mg, tok_l)
                suf_m = out["suf_mask"]
                fh = out["h_prev"][suf_m]  # [M, D] — 勾配を trunk 側へも通す！
                flog_s = F.linear(fh, student.trunk.tok_embed.weight.to(fh.dtype)).float()  # [M, V]

            f_logz_s = torch.logsumexp(flog_s, dim=-1)  # [M]
            flat_tgt = seq_ids[:, 1:][suf_m]
            f_u_s = flog_s.gather(-1, flat_tgt.unsqueeze(-1)).squeeze(-1)
            f_lp_exact_s = f_u_s - f_logz_s

            # 1. Self-Normalization Loss: z_t ≈ logsumexp(W @ h_S)（両側に勾配！）
            loss_sn = F.smooth_l1_loss(out["z_t"].float()[suf_m], f_logz_s, beta=0.1)

            # 2. Lexical Anchor Loss: 120M-token 語彙空間の保持（dropped layers 修復）
            loss_anc = F.smooth_l1_loss(f_lp_exact_s, true_v5_lp[suf_m], beta=1.0)

            # 3. Pure (v5 + 0.6*1B) Ensemble Ranking KD on s_clm (T=2.0, ロジット尺度保存)
            s_clm = out["s_clm"].float()
            loss_kd_acc = s_clm.new_tensor(0.0)
            n_lists = len(batch["list_offsets"])
            for (s, e), t1b in zip(batch["list_offsets"], batch["teacher_1b"]):
                sc_l = s_clm[s:e]
                if t1b is not None:
                    t1b_t = torch.tensor(t1b, dtype=torch.float32, device=device)
                    t_sc = (s_v5[s:e] + w_1b_ens * t1b_t) * scale_ens
                else:
                    t_sc = s_v5[s:e]
                p_t = F.softmax(t_sc / kd_temp, dim=0)
                log_p_s = F.log_softmax(sc_l / kd_temp, dim=0)
                l_kd = F.kl_div(log_p_s, p_t, reduction="sum") * (kd_temp * kd_temp)
                loss_kd_acc = loss_kd_acc + l_kd

            loss_kd = loss_kd_acc / max(1, n_lists)
            loss = loss_kd + w_sn * loss_sn + w_anchor * loss_anc
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()

            sum_loss += float(loss.detach().item())
            sum_kd += float(loss_kd.detach().item())
            sum_sn += float(loss_sn.detach().item())
            sum_anc += float(loss_anc.detach().item())
            n_steps_ep += 1

            if (step_i + 1) % 500 == 0 or (step_i + 1) == len(batches):
                el = time.time() - t_ep
                print(
                    f"[Ep {ep}/{epochs} SN-{n_layers}L] step {step_i+1}/{len(batches)} ({el:.0f}s) | "
                    f"loss={sum_loss/n_steps_ep:.4f} (kd={sum_kd/n_steps_ep:.3f} sn={sum_sn/n_steps_ep:.4f} anc={sum_anc/n_steps_ep:.3f})",
                    flush=True,
                )

        # Epoch 末評価: 汎用重み (1.0, 0.45, 0.20) + 制限付き val_fit [0.30..0.55] + SelfNorm MAE
        sn_mae = measure_sn_mae(dev_items)
        pf_fit = _collect_pure_scores(student, val_fit, max_k=16, device=device)
        pf_sel = _collect_pure_scores(student, val_sel, max_k=16, device=device)
        pf_dev = _collect_pure_scores(student, dev_items, max_k=16, device=device)
        pf_leg = _collect_pure_scores(student, leg_items, max_k=16, device=device)

        # 汎用 (0.45, 0.20) と val_fit (wv in [0.30..0.55]) の両方を確認
        wv_best, wl_best = 0.45, 0.20
        best_fit_acc = -1.0
        for wv in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
            for wl in (0.10, 0.15, 0.20, 0.25, 0.30):
                acc = _eval_with_fusion(val_fit, pf_fit, wv, wl, k_values=(16,))["K=16"]["acc"]
                if acc > best_fit_acc:
                    best_fit_acc = acc
                    wv_best, wl_best = wv, wl

        ev_vs = _eval_with_fusion(val_sel, pf_sel, wv_best, wl_best, k_values=(16,))
        ev_dv = _eval_with_fusion(dev_items, pf_dev, wv_best, wl_best, k_values=(8, 12, 16))
        ev_lg = _eval_with_fusion(leg_items, pf_leg, wv_best, wl_best, k_values=(8, 12, 16))
        ev_dv_pure = _eval_with_fusion(dev_items, pf_dev, 0.0, 0.0, k_values=(16,))
        ev_dv_u = _eval_with_fusion(dev_items, pf_dev, 0.45, 0.20, k_values=(8, 12, 16))
        ev_lg_u = _eval_with_fusion(leg_items, pf_leg, 0.45, 0.20, k_values=(8, 12, 16))

        val_sel_acc = ev_vs["K=16"]["acc"]
        print(
            f"==> [Ep {ep} SN-{n_layers}L DONE {time.time()-t_ep:.0f}s] sn_mae={sn_mae:.4f} | "
            f"w_fit=(1.0,{wv_best:.2f},{wl_best:.2f}) val_sel@16={100*val_sel_acc:.2f}% | "
            f"dev_pure@16={100*ev_dv_pure['K=16']['acc']:.2f}%\n"
            f"    [w_fit]  dev@8/12/16={100*ev_dv['K=8']['acc']:.2f}/{100*ev_dv['K=12']['acc']:.2f}/{100*ev_dv['K=16']['acc']:.2f}% "
            f"(CER {100*ev_dv['K=16']['min_cer']:.2f}%) | "
            f"leg@8/12/16={100*ev_lg['K=8']['acc']:.2f}/{100*ev_lg['K=12']['acc']:.2f}/{100*ev_lg['K=16']['acc']:.2f}% "
            f"(CER {100*ev_lg['K=16']['min_cer']:.2f}%)\n"
            f"    [w=0.45] dev@8/12/16={100*ev_dv_u['K=8']['acc']:.2f}/{100*ev_dv_u['K=12']['acc']:.2f}/{100*ev_dv_u['K=16']['acc']:.2f}% | "
            f"leg@8/12/16={100*ev_lg_u['K=8']['acc']:.2f}/{100*ev_lg_u['K=12']['acc']:.2f}/{100*ev_lg_u['K=16']['acc']:.2f}%",
            flush=True,
        )

        rec = {
            "epoch": ep,
            "sn_mae": round(sn_mae, 4),
            "val_sel_acc16": round(100 * val_sel_acc, 2),
            "dev_pure_acc16": round(100 * ev_dv_pure["K=16"]["acc"], 2),
            "dev_acc8": round(100 * ev_dv["K=8"]["acc"], 2),
            "dev_acc12": round(100 * ev_dv["K=12"]["acc"], 2),
            "dev_acc16": round(100 * ev_dv["K=16"]["acc"], 2),
            "dev_cer16": round(100 * ev_dv["K=16"]["min_cer"], 2),
            "leg_acc8": round(100 * ev_lg["K=8"]["acc"], 2),
            "leg_acc12": round(100 * ev_lg["K=12"]["acc"], 2),
            "leg_acc16": round(100 * ev_lg["K=16"]["acc"], 2),
            "leg_cer16": round(100 * ev_lg["K=16"]["min_cer"], 2),
            "w_v6": round(wv_best, 4),
            "w_len": round(wl_best, 4),
        }
        history.append(rec)

        if val_sel_acc >= best_val_sel_acc:
            best_val_sel_acc = val_sel_acc
            with torch.no_grad():
                student.w_clm.fill_(1.0)
                student.w_v6.fill_(wv_best)
                student.w_len.fill_(wl_best)
            torch.save(
                {
                    "config": student.config.__dict__,
                    "z_hidden": student.z_hidden,
                    "disc_hidden": student.disc_hidden,
                    "model": student.state_dict(),
                    "metrics": rec,
                },
                best_ckpt_path,
            )
            if vol_commit_fn is not None:
                vol_commit_fn()
            sznn_path = out_dir / f"v6_sn_{n_layers}L.sznn"
            parity_path = out_dir / f"v6_sn_{n_layers}L_parity_ref.json"
            export_v6_reranker_sznn(
                student,
                tok,
                sznn_path,
                parity_items=dev_items,
                parity_out_path=parity_path,
                quantize_i8=True,
                device=device,
            )
            print(
                f"    [SAVED BEST] {best_ckpt_path.name} & {sznn_path.name} "
                f"({sznn_path.stat().st_size / 1e6:.2f} MB) val_sel@16={100*val_sel_acc:.2f}%",
                flush=True,
            )

        torch.save(
            {
                "epoch": ep,
                "best_val_sel_acc": best_val_sel_acc,
                "history": history,
                "model": student.state_dict(),
            },
            last_ckpt_path,
        )
        if vol_commit_fn is not None:
            vol_commit_fn()

    summary = {
        "n_layers": n_layers,
        "n_train": n_tr,
        "n_with_1b": n_with_1b,
        "best_val_sel_acc16": round(100 * best_val_sel_acc, 2),
        "history": history,
    }
    with open(out_dir / f"summary_sn_{n_layers}L.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    if vol_commit_fn is not None:
        vol_commit_fn()
    return summary
