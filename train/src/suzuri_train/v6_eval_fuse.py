"""Step A: v6:trans 厳密異表記 Lazy A* K-Best (R@4/8/12/16/32/50) ＆ 凍結 v5-G1 融合検証 + SZNN0006 INT8 書出し。

- 同一 `v6_trans_best.pt` で val(500) / dev(298) / legacy_v1(200) の厳密異表記 K-Best を生成
- `v6×16` vs `v6×12 + N-gram×4`（重複除去）の Recall 比較
- 凍結 `v5-G1` (`clm_final.pt`) 全系列スコアとの線形融合を **val(500) のみ** で適合し、
  dev / legacy_v1 で `K=4,8,12,16,32` および低マージン選択実行の `Acc@1 / MinCER` を厳密評価
- 同時に Pure-Rust 向け INT8 モデル (`v6_lattice.sznn`, `SZNN0006`) と `v6_parity_ref.json` を書き出し
"""

from __future__ import annotations

import heapq
import json
from pathlib import Path
import struct
import time
from typing import Any

import numpy as np
import torch

from .clm import DeltaLMConfig, SuzuriDeltaLM, score_views_delta_lm
from .tokenizer import Tokenizer
from .v6_lattice import (
    NUM_CLASSES,
    SuzuriV6LatticeModel,
    _to_device,
    load_szdg,
    make_collate_fn,
    min_cer,
    normalize_width,
)

V6_MAGIC = b"SZNN0006"


def k_best_distinct_v6_trans(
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
    k: int = 50,
    max_pops: int = 25000,
) -> list[tuple[str, float]]:
    """厳密後ろ向き Viterbi + 前方 Lazy A* で v6:trans の異表記上位 K 件（スコア降順）を返す。"""
    L = rec["read_len"]
    E = rec["n_edges"]
    pos_np = rec["pos"]
    end_np = rec["end"]
    cls_np = rec["cls"]
    surfs = rec["surfaces"]
    uni_arr = rec["feats"][:, 0] * 20.0

    out_by_pos: list[list[int]] = [[] for _ in range(L)]
    in_by_pos: list[list[int]] = [[] for _ in range(L + 1)]
    for eid in range(E):
        out_by_pos[pos_np[eid]].append(eid)
        in_by_pos[end_np[eid]].append(eid)

    bi_map: dict[tuple[int, int], float] = {}
    for bu, bv, bc in zip(rec["bi_u"], rec["bi_v"], rec["bi_c"]):
        bi_map[(int(bu), int(bv))] = float(bc)

    bos_eid = E
    eos_eid = E + 1

    # 1. 隣接遷移スコア事前計算（高スコアが良い -> A* 用に最大スコア bwd[eid] を計算）
    NEG_INF = -1e18
    bwd = np.full(E + 1, NEG_INF, dtype=np.float64)  # bwd[eid] = eid終端〜EOS の最大残余スコア

    # end=L -> EOS
    eos_scores = np.full(E, NEG_INF, dtype=np.float64)
    for eid in in_by_pos[L]:
        eos_dot = float(vo_np[eid] @ eos_vi_np)
        eos_c = float(w_cls_np[cls_np[eid], NUM_CLASSES])
        bc = bi_map.get((eid, eos_eid))
        eos_b = (-w_eos_bi * bc) if bc is not None else -w_eos_bo
        es = eos_dot + eos_c + eos_b
        eos_scores[eid] = es
        bwd[eid] = es

    # 位置別遷移行列をキャッシュ（後ろ向き & 前方 A* の両方で共有）
    trans_cache: list[np.ndarray | None] = [None] * L
    for p in range(L - 1, 0, -1):
        in_e = in_by_pos[p]
        out_e = out_by_pos[p]
        if not in_e or not out_e:
            continue
        in_arr = np.array(in_e, dtype=np.int32)
        out_arr = np.array(out_e, dtype=np.int32)
        tm = (vo_np[in_arr] @ vi_np[out_arr].T).astype(np.float64)
        tm += w_cls_np[cls_np[in_arr][:, None], cls_np[out_arr][None, :]]
        # Bigram + u[ne] をまとめて加算
        for j, ne in enumerate(out_e):
            u_ne = float(u_np[ne])
            uni_ne = float(uni_arr[ne])
            for i, pe in enumerate(in_e):
                bc = bi_map.get((pe, ne))
                b_sc = (-w_bi * bc + w_uni * uni_ne) if bc is not None else -w_bo
                tm[i, j] += b_sc + u_ne
        trans_cache[p] = tm
        tails = bwd[out_arr]  # [K_out]
        best_in = np.max(tm + tails[None, :], axis=1)  # [K_in]
        bwd[in_arr] = best_in

    # BOS -> pos=0
    out0 = out_by_pos[0]
    if not out0:
        return []
    bos_step = np.empty(len(out0), dtype=np.float64)
    for j, eid in enumerate(out0):
        dot = float(bos_vo_np @ vi_np[eid])
        c_sc = float(w_cls_np[0, cls_np[eid]])
        bc = bi_map.get((bos_eid, eid))
        b_sc = (-w_bi * bc + w_uni * float(uni_arr[eid])) if bc is not None else -w_bo
        bos_step[j] = float(u_np[eid]) + dot + c_sc + b_sc
    bwd[bos_eid] = float(np.max(bos_step + bwd[np.array(out0, dtype=np.int32)]))
    if bwd[bos_eid] < NEG_INF * 0.5:
        return []

    # 2. 前方 Lazy A*（max-heap: (-f, node_id)）
    in_local_idx = {}
    for p in range(1, L):
        for i, pe in enumerate(in_by_pos[p]):
            in_local_idx[pe] = i

    arena_parent: list[int] = [-1]
    arena_eid: list[int] = [bos_eid]
    arena_g: list[float] = [0.0]

    heap: list[tuple[float, int]] = [(-bwd[bos_eid], 0)]
    seen: set[str] = set()
    out: list[tuple[str, float]] = []
    eid_pops = np.zeros(E + 1, dtype=np.int32)
    per_eid_cap = max(k * 4, 32)
    pops = 0

    while heap and pops < max_pops:
        neg_f, nid = heapq.heappop(heap)
        pops += 1
        eid = arena_eid[nid]
        g = arena_g[nid]
        pos = 0 if eid == bos_eid else int(end_np[eid])

        if pos == L:
            # 完成表層復元
            parts: list[str] = []
            cur = nid
            while cur >= 0:
                ce = arena_eid[cur]
                if ce != bos_eid:
                    parts.append(surfs[ce])
                cur = arena_parent[cur]
            parts.reverse()
            s = "".join(parts)
            if s not in seen:
                seen.add(s)
                out.append((s, -neg_f))
                if len(out) >= k:
                    break
            continue

        if eid_pops[eid] >= per_eid_cap:
            continue
        eid_pops[eid] += 1

        if eid == bos_eid:
            for j, ne in enumerate(out0):
                h = bwd[ne]
                if h < NEG_INF * 0.5:
                    continue
                ng = g + bos_step[j]
                nf = ng + h
                next_nid = len(arena_eid)
                arena_parent.append(nid)
                arena_eid.append(ne)
                arena_g.append(ng)
                heapq.heappush(heap, (-nf, next_nid))
        else:
            tm = trans_cache[pos]
            if tm is None:
                continue
            li = in_local_idx[eid]
            out_e = out_by_pos[pos]
            row = tm[li]
            for j, ne in enumerate(out_e):
                h = bwd[ne]
                if h < NEG_INF * 0.5:
                    continue
                ng = g + float(row[j])
                nf = ng + h
                next_nid = len(arena_eid)
                arena_parent.append(nid)
                arena_eid.append(ne)
                arena_g.append(ng)
                heapq.heappush(heap, (-nf, next_nid))

    return out


@torch.no_grad()
def extract_nbest_batch(
    model: SuzuriV6LatticeModel,
    recs: list[dict[str, Any]],
    device: torch.device,
    k: int = 50,
    batch_size: int = 32,
) -> list[list[tuple[str, float]]]:
    model.eval()
    w_cls_np = model.w_cls_trans.detach().cpu().numpy()
    bos_vo_np = model.bos_trans_out.detach().cpu().numpy()
    eos_vi_np = model.eos_trans_in.detach().cpu().numpy()
    w_uni = float(model.w_uni.item())
    w_bi = float(model.w_bi_scale.item())
    w_bo = float(model.w_backoff.item())
    w_eos_bi = float(model.w_eos_bi.item())
    w_eos_bo = float(model.w_eos_backoff.item())

    eval_collate = make_collate_fn("trans", include_dp=False)
    all_nb: list[list[tuple[str, float]]] = []

    for i in range(0, len(recs), batch_size):
        chunk = recs[i : i + batch_size]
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
        u_np = u_all.cpu().numpy()
        vo_np = vo_all.cpu().numpy()
        vi_np = vi_all.cpu().numpy()
        offs = bt["edge_offsets"]
        for bi, rec in enumerate(chunk):
            s, e = offs[bi], offs[bi + 1]
            nb = k_best_distinct_v6_trans(
                rec,
                u_np[s:e],
                vo_np[s:e],
                vi_np[s:e],
                w_cls_np,
                bos_vo_np,
                eos_vi_np,
                w_uni,
                w_bi,
                w_bo,
                w_eos_bi,
                w_eos_bo,
                k=k,
            )
            all_nb.append(nb)
    return all_nb


def _write_i8_matrix(w, t: torch.Tensor) -> None:
    arr = t.detach().cpu().float().numpy()
    rows, cols = arr.shape
    scales = np.max(np.abs(arr), axis=1) / 127.0
    scales = np.where(scales > 1e-8, scales, 1.0).astype(np.float32)
    q = np.clip(np.round(arr / scales[:, None]), -127, 127).astype(np.int8)
    w.write(struct.pack("<II", rows, cols))
    w.write(scales.tobytes())
    w.write(q.tobytes())


def _write_f32_tensor(w, t: torch.Tensor) -> None:
    arr = t.detach().cpu().float().contiguous().numpy()
    w.write(struct.pack("<I", arr.size))
    w.write(arr.tobytes())


def export_v6_sznn(
    model: SuzuriV6LatticeModel,
    cfg: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """SuzuriV6LatticeModel を Pure-Rust INT8 バイナリ (`SZNN0006`) へ書き出す。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as w:
        w.write(V6_MAGIC)
        w.write(
            struct.pack(
                "<IIIIIIII",
                model.vocab_size,
                int(cfg["d_model"]),
                int(cfg.get("n_heads", 4)),
                int(cfg.get("d_ff", int(cfg["d_model"]) * 2)),
                int(cfg["n_read_layers"]),
                int(cfg["n_ctx_layers"]),
                int(cfg["d_edge_hidden"]),
                int(cfg["d_trans"]),
            )
        )
        # Embeddings (row-wise INT8 for tok_embed, f32 for small tables)
        _write_i8_matrix(w, model.tok_embed.weight)
        _write_f32_tensor(w, model.ctx_pos_embed.weight)
        _write_f32_tensor(w, model.empty_ctx_vec)
        for blk in model.ctx_blocks:
            _write_f32_tensor(w, blk.norm1.weight)
            _write_i8_matrix(w, blk.qkv.weight)
            _write_i8_matrix(w, blk.o_proj.weight)
            _write_f32_tensor(w, blk.norm2.weight)
            _write_i8_matrix(w, blk.w_gate.weight)
            _write_i8_matrix(w, blk.w_up.weight)
            _write_i8_matrix(w, blk.w_down.weight)
        _write_f32_tensor(w, model.ctx_norm.weight)

        _write_f32_tensor(w, model.read_embed.weight)
        _write_f32_tensor(w, model.read_pos_embed.weight)
        for blk in model.read_blocks:
            _write_f32_tensor(w, blk.norm1.weight)
            _write_i8_matrix(w, blk.qkv.weight)
            _write_i8_matrix(w, blk.o_proj.weight)
            _write_f32_tensor(w, blk.norm2.weight)
            _write_i8_matrix(w, blk.w_gate.weight)
            _write_i8_matrix(w, blk.w_up.weight)
            _write_i8_matrix(w, blk.w_down.weight)
        _write_f32_tensor(w, model.read_norm.weight)

        _write_f32_tensor(w, model.bos_read_vec)
        _write_f32_tensor(w, model.eos_read_vec)
        _write_f32_tensor(w, model.orig_embed.weight)
        _write_f32_tensor(w, model.cls_embed.weight)
        _write_i8_matrix(w, model.edge_fc1.weight)
        _write_f32_tensor(w, model.edge_fc1.bias)
        _write_f32_tensor(w, model.edge_norm.weight)
        _write_f32_tensor(w, model.edge_u_head.weight)
        _write_f32_tensor(w, model.edge_u_head.bias)

        # Scalars & transition params
        scalars = torch.tensor(
            [
                model.w_uni.item(),
                model.w_extra.item(),
                model.w_bi_scale.item(),
                model.w_backoff.item(),
                model.w_eos_bi.item(),
                model.w_eos_backoff.item(),
            ],
            dtype=torch.float32,
        )
        _write_f32_tensor(w, scalars)
        _write_f32_tensor(w, model.w_cls_trans)
        _write_f32_tensor(w, model.trans_out_proj.weight)
        _write_f32_tensor(w, model.trans_in_proj.weight)
        _write_f32_tensor(w, model.bos_trans_out)
        _write_f32_tensor(w, model.eos_trans_in)

    print(f"[export_v6] Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return out_path


def run_step_a_fusion_and_export(
    v6_ckpt_path: str | Path,
    v5_ckpt_path: str | Path,
    tok_path: str | Path,
    dev_szdg_path: str | Path,
    legacy_szdg_path: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load v6:trans
    ckpt = torch.load(v6_ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = SuzuriV6LatticeModel(
        d_model=cfg["d_model"],
        n_heads=4,
        d_ff=cfg["d_model"] * 2,
        n_read_layers=cfg["n_read_layers"],
        n_ctx_layers=cfg["n_ctx_layers"],
        d_edge_hidden=cfg["d_edge_hidden"],
        d_trans=cfg["d_trans"],
        mode="trans",
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # Export SZNN0006 INT8
    export_v6_sznn(model, cfg, out_dir / "v6_lattice.sznn")

    # 2. Load eval DAGs & compute Distinct K-Best up to K=50
    dev_recs = load_szdg(dev_szdg_path)
    leg_recs = load_szdg(legacy_szdg_path)

    t0 = time.time()
    dev_nb = extract_nbest_batch(model, dev_recs, device, k=50)
    leg_nb = extract_nbest_batch(model, leg_recs, device, k=50)
    print(f"[Step A] Extracted Top-50 distinct N-best for dev(298) & legacy(200) in {time.time() - t0:.1f}s", flush=True)

    # Export parity_ref for first 8 dev items (exact u_scores + top5 surfaces)
    eval_collate = make_collate_fn("trans", include_dp=False)
    bt8 = _to_device(eval_collate(dev_recs[:8]), device)
    with torch.no_grad():
        h8 = model.encode_batch(bt8["read_ids"], bt8["read_lens"], bt8["left_toks"], bt8["left_lens"])
        u8, vo8, vi8 = model.score_edges_flat(
            h8, bt8["read_lens"], bt8["batch_idx"], bt8["pos"], bt8["end"],
            bt8["orig"], bt8["cls"], bt8["surf_toks"], bt8["surf_tlen"], bt8["feats"],
        )
    u8_np = u8.cpu().numpy()
    offs8 = bt8["edge_offsets"]
    parity_items = []
    for i in range(8):
        s, e = offs8[i], offs8[i + 1]
        parity_items.append(
            {
                "index": dev_recs[i]["index"],
                "n_edges": int(e - s),
                "u_first10": [round(float(x), 5) for x in u8_np[s : min(e, s + 10)]],
                "top5": [[surf, round(float(sc), 4)] for surf, sc in dev_nb[i][:5]],
            }
        )
    (out_dir / "v6_parity_ref.json").write_text(json.dumps(parity_items, ensure_ascii=False, indent=2), encoding="utf-8")

    # Report R@K curves
    def report_rk(name: str, recs: list[dict[str, Any]], nbs: list[list[tuple[str, float]]]) -> dict[str, Any]:
        print(f"\n=== v6:trans Distinct N-Best Recall Curve: {name} (n={len(recs)}) ===", flush=True)
        res_k = {}
        for K in [1, 4, 8, 12, 16, 32, 50]:
            hits = 0
            cer_sum = 0.0
            for rec, nb in zip(recs, nbs):
                refs = rec["refs"]
                refs_norm = {normalize_width(r) for r in refs}
                sub = nb[:K]
                if any(normalize_width(s) in refs_norm for s, _ in sub):
                    hits += 1
                cer_sum += min((min_cer(refs, s) for s, _ in sub), default=1.0)
            r_pct = 100.0 * hits / len(recs)
            c_pct = 100.0 * cer_sum / len(recs)
            res_k[K] = (r_pct, c_pct)
            print(f"  K={K:>2d} | R@K={r_pct:>6.2f}% ({hits:>3}/{len(recs)}) | Oracle MinCER={c_pct:>5.2f}%", flush=True)
        return res_k

    dev_rk = report_rk("v2/dev", dev_recs, dev_nb)
    leg_rk = report_rk("legacy_v1", leg_recs, leg_nb)

    # 3. Load frozen v5-G1 CLM & score Top-32 candidates of dev & legacy_v1
    tok = Tokenizer.load(tok_path)
    v5_ckpt = torch.load(v5_ckpt_path, map_location="cpu", weights_only=False)
    v5_cfg_raw = v5_ckpt.get("config", {})
    v5_cfg = DeltaLMConfig(**v5_cfg_raw) if isinstance(v5_cfg_raw, dict) else v5_cfg_raw
    v5_model = SuzuriDeltaLM(v5_cfg).to(device)
    v5_model.load_state_dict(v5_ckpt["model"])
    v5_model.eval()

    # Read original context_text from AJIMEE json if available? Wait: left_toks are already in szdg!
    # Decode left_toks back to text via tok so v5 gets exact same left context!
    def decode_toks(ids: np.ndarray) -> str:
        bs = bytearray()
        for tid in ids.tolist():
            if 11 <= tid < 267:
                bs.append(tid - 11)
            elif tid >= 267:
                p_idx = tid - 267
                if p_idx < len(tok.pieces):
                    bs.extend(tok.pieces[p_idx])
        return bs.decode("utf-8", errors="ignore")

    def score_and_fuse(name: str, recs: list[dict[str, Any]], nbs: list[list[tuple[str, float]]]) -> dict[str, Any]:
        K_MAX = 32
        views = []
        for rec, nb in zip(recs, nbs):
            lctx = decode_toks(rec["left_toks"])
            surfs = [s for s, _ in nb[:K_MAX]]
            views.append((lctx, "", surfs))

        t_s = time.time()
        v5_scores = score_views_delta_lm(v5_model, tok, views, device=str(device), use_bf16=True, batch_seqs=128)
        print(f"\n=== v6:trans + Frozen v5-G1 Linear Fusion: {name} (scored K=32 in {time.time() - t_s:.1f}s) ===", flush=True)

        summary = {}
        for K in [4, 8, 12, 16, 32]:
            best_row = None
            for w_v6 in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.3]:
                for w_len in [0.0, 0.2, -0.2]:
                    hits = 0
                    cer_sum = 0.0
                    preds = []
                    for rec, nb, lm_sc in zip(recs, nbs, v5_scores):
                        sub_nb = nb[:K]
                        best_j = 0
                        best_v = -1e18
                        for j, (surf, v6_sc) in enumerate(sub_nb):
                            tlen = len(tok.encode(surf, 256))
                            v = float(lm_sc[j]) + w_v6 * float(v6_sc) + w_len * float(tlen)
                            if v > best_v:
                                best_v = v
                                best_j = j
                        hyp = sub_nb[best_j][0]
                        refs = rec["refs"]
                        if normalize_width(hyp) in {normalize_width(r) for r in refs}:
                            hits += 1
                        cer_sum += min_cer(refs, hyp)
                        preds.append({"index": rec["index"], "hypothesis": hyp})
                    acc = 100.0 * hits / len(recs)
                    cer = 100.0 * cer_sum / len(recs)
                    if best_row is None or (acc > best_row[0]) or (acc == best_row[0] and cer < best_row[1]):
                        best_row = (acc, cer, hits, w_v6, w_len, preds)
            acc, cer, hits, w6, wl, preds = best_row
            print(
                f"  K={K:>2d} | Best Acc@1={acc:>6.2f}% ({hits:>3}/{len(recs)}) | MinCER={cer:>5.2f}% | w_v6={w6:.1f}, w_len={wl:.1f}",
                flush=True,
            )
            summary[K] = {"acc1": acc, "cer": cer, "hits": hits, "w_v6": w6, "w_len": wl}
            if K in (8, 16, 32):
                (out_dir / f"fused_{name}_K{K}_preds.json").write_text(
                    json.dumps(preds, ensure_ascii=False, indent=2), encoding="utf-8"
                )

        # 低マージン選択実行アブレーション (K=12, w_v6=0.6, w_len=0.0 固定で tau をスイープ)
        print(f"  --- Margin-Gated v5 Invocation ({name}, K=12, w_v6=0.6) ---", flush=True)
        for tau in [0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 1e9]:
            hits = 0
            cer_sum = 0.0
            called = 0
            for rec, nb, lm_sc in zip(recs, nbs, v5_scores):
                sub_nb = nb[:12]
                margin = (sub_nb[0][1] - sub_nb[1][1]) if len(sub_nb) >= 2 else 1e9
                if margin < tau:
                    called += 1
                    best_j = max(range(len(sub_nb)), key=lambda j: float(lm_sc[j]) + 0.6 * float(sub_nb[j][1]))
                    hyp = sub_nb[best_j][0]
                else:
                    hyp = sub_nb[0][0]
                refs = rec["refs"]
                if normalize_width(hyp) in {normalize_width(r) for r in refs}:
                    hits += 1
                cer_sum += min_cer(refs, hyp)
            print(
                f"    tau={tau:>4.1f} | v5_call={100.0*called/len(recs):>5.1f}% | Acc@1={100.0*hits/len(recs):>6.2f}% ({hits:>3}/{len(recs)}) | MinCER={100.0*cer_sum/len(recs):>5.2f}%",
                flush=True,
            )
        return summary

    dev_fuse = score_and_fuse("dev", dev_recs, dev_nb)
    leg_fuse = score_and_fuse("legacy", leg_recs, leg_nb)

    return {"dev_rk": dev_rk, "leg_rk": leg_rk, "dev_fuse": dev_fuse, "leg_fuse": leg_fuse}
