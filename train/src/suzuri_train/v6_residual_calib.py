"""Codex-guided Step D-Calib:
1. Exact deployment-K (K=8, 12, 16, LSE=4096) replay of frozen v5-G1 8L, Exact-8L, Exact-6L, and 1B ensemble teacher.
2. Zero-leakage Reading-Aware Residual Scorer (2-param calibration, 18-feature Linear, 18->32->1 Tiny MLP)
   trained strictly on train_80k_k16.jsonl (gold-only AND gold + 1B-pilot fusion KD) and selected on val_k16.jsonl!
3. Pre-LM K=16->8 cheap shortlist evaluation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .clm import SuzuriDeltaLM
from .v6_exact_kd import eval_fused_metrics, score_exact_lm_lists
from .v6_lattice import min_cer, normalize_width
from .v6_reranker import _load_v5_cfg, load_rerank_jsonl


def char_script_stats(surf: str, reading: str) -> tuple[float, float, float, float, float, float]:
    n = max(1, len(surf))
    n_hira = 0
    n_kata = 0
    n_kanji = 0
    n_ascii = 0
    for ch in surf:
        o = ord(ch)
        if 0x3041 <= o <= 0x309F or ch == "ー":
            n_hira += 1
        elif 0x30A1 <= o <= 0x30FF:
            n_kata += 1
        elif 0x4E00 <= o <= 0x9FFF or ch == "々":
            n_kanji += 1
        elif o < 128:
            n_ascii += 1
    exact_rd = 1.0 if surf == reading else 0.0
    # Reading-surface hiragana overlap (cheap multiset/char intersection ratio)
    rd_set = set(reading)
    ov = sum(1 for ch in surf if ch in rd_set) / float(n)
    return n_hira / n, n_kata / n, n_kanji / n, n_ascii / n, exact_rd, ov


def build_feature_matrix(
    items: list[dict[str, Any]],
    lm_scores: list[list[float]],
    k_limit: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Return per-list (feats [k, 18], lm [k], v6 [k], tl [k])."""
    feats_list: list[np.ndarray] = []
    lm_list: list[np.ndarray] = []
    v6_list: list[np.ndarray] = []
    tl_list: list[np.ndarray] = []

    for it, sc in zip(items, lm_scores):
        cands = it["cands"][:k_limit]
        k = len(cands)
        rd = it.get("reading", "")
        lm = np.array(sc[:k], dtype=np.float32)
        v6 = np.array([float(c["v6"]) for c in cands], dtype=np.float32)
        tl = np.array([float(c["tl"]) for c in cands], dtype=np.float32)

        lm_max = float(lm.max()) if k > 0 else 0.0
        v6_max = float(v6.max()) if k > 0 else 0.0
        lm_std = float(lm.std()) + 1e-4
        v6_std = float(v6.std()) + 1e-4
        lm_mean = float(lm.mean()) if k > 0 else 0.0
        v6_mean = float(v6.mean()) if k > 0 else 0.0

        fmat = np.zeros((k, 18), dtype=np.float32)
        for j, c in enumerate(cands):
            s = c["s"]
            clen = float(max(1, len(s)))
            hira, kata, kanji, asc, exact_rd, ov = char_script_stats(s, rd)
            lm_m = float(lm[j] - lm_max)
            v6_m = float(v6[j] - v6_max)
            fmat[j, 0] = lm_m * 0.1
            fmat[j, 1] = v6_m * 0.1
            fmat[j, 2] = (float(lm[j]) - lm_mean) / lm_std
            fmat[j, 3] = (float(v6[j]) - v6_mean) / v6_std
            fmat[j, 4] = float(tl[j]) * 0.1
            fmat[j, 5] = clen * 0.1
            fmat[j, 6] = float(tl[j]) / clen
            fmat[j, 7] = hira
            fmat[j, 8] = kata
            fmat[j, 9] = kanji
            fmat[j, 10] = asc
            fmat[j, 11] = exact_rd
            fmat[j, 12] = ov
            fmat[j, 13] = 1.0 / float(j + 1)
            fmat[j, 14] = (float(lm[j]) / max(1.0, float(tl[j]))) * 0.1
            fmat[j, 15] = hira * (v6_m * 0.1)
            fmat[j, 16] = hira * (lm_m * 0.1)
            fmat[j, 17] = kanji * (v6_m * 0.1)
        feats_list.append(fmat)
        lm_list.append(lm)
        v6_list.append(v6)
        tl_list.append(tl)
    return feats_list, lm_list, v6_list, tl_list


def eval_scores_exact(
    items: list[dict[str, Any]],
    scores_list: list[np.ndarray],
    k_limit: int,
) -> dict[str, Any]:
    hits = 0
    tot_cer = 0.0
    oracle_present = 0
    winners = []
    for it, sc in zip(items, scores_list):
        cands = it["cands"][:k_limit]
        k = len(cands)
        refs = it["refs"]
        ref_norm = {normalize_width(r) for r in refs}
        if any(normalize_width(c["s"]) in ref_norm for c in cands):
            oracle_present += 1
        j_best = int(np.argmax(sc[:k]))
        hyp = cands[j_best]["s"]
        winners.append(hyp)
        if normalize_width(hyp) in ref_norm:
            hits += 1
        tot_cer += min_cer(refs, hyp)
    n = max(1, len(items))
    return {
        "acc": 100.0 * hits / n,
        "hits": hits,
        "n": n,
        "oracle": 100.0 * oracle_present / n,
        "min_cer": 100.0 * tot_cer / n,
        "winners": winners,
    }


def paired_diff(items: list[dict[str, Any]], w_base: list[str], w_new: list[str]) -> tuple[int, int, int]:
    fixed = broken = 0
    for it, hb, hn in zip(items, w_base, w_new):
        ref_norm = {normalize_width(r) for r in it["refs"]}
        ok_b = normalize_width(hb) in ref_norm
        ok_n = normalize_width(hn) in ref_norm
        if ok_n and not ok_b:
            fixed += 1
        elif ok_b and not ok_n:
            broken += 1
    return fixed, broken, fixed - broken


def pack_padded_lists(
    items: list[dict[str, Any]],
    feats_list: list[np.ndarray],
    lm_list: list[np.ndarray],
    v6_list: list[np.ndarray],
    tl_list: list[np.ndarray],
    k_limit: int,
    t1b_arr: np.ndarray | None = None,
) -> dict[str, torch.Tensor]:
    n = len(items)
    F_dim = feats_list[0].shape[1]
    X = np.zeros((n, k_limit, F_dim), dtype=np.float32)
    LM = np.full((n, k_limit), -1e4, dtype=np.float32)
    V6 = np.full((n, k_limit), -1e4, dtype=np.float32)
    TL = np.zeros((n, k_limit), dtype=np.float32)
    MASK = np.zeros((n, k_limit), dtype=np.bool_)
    GOLD = np.zeros((n, k_limit), dtype=np.bool_)
    T1B = np.full((n, k_limit), -1e4, dtype=np.float32)
    HAS_1B = np.zeros((n,), dtype=np.bool_)

    for i, it in enumerate(items):
        k = min(k_limit, len(it["cands"]))
        X[i, :k] = feats_list[i][:k]
        LM[i, :k] = lm_list[i][:k]
        V6[i, :k] = v6_list[i][:k]
        TL[i, :k] = tl_list[i][:k]
        MASK[i, :k] = True
        for gi in it["gold_indices"]:
            if gi < k:
                GOLD[i, gi] = True
        if t1b_arr is not None and i < t1b_arr.shape[0]:
            T1B[i, :k] = t1b_arr[i, :k]
            HAS_1B[i] = True

    return {
        "X": torch.from_numpy(X),
        "LM": torch.from_numpy(LM),
        "V6": torch.from_numpy(V6),
        "TL": torch.from_numpy(TL),
        "MASK": torch.from_numpy(MASK),
        "GOLD": torch.from_numpy(GOLD),
        "T1B": torch.from_numpy(T1B),
        "HAS_1B": torch.from_numpy(HAS_1B),
    }


def fit_residual_model(
    tr_pack: dict[str, torch.Tensor],
    va_pack: dict[str, torch.Tensor],
    mode: str = "linear",
    use_1b_kd: bool = False,
    w_kd: float = 0.5,
    l2: float = 1e-2,
    steps: int = 1200,
    lr: float = 3e-2,
    device: str = "cuda",
) -> tuple[nn.Module, float]:
    """Fit zero-initialized residual `final = LM + 0.45*V6 + 0.20*TL + residual(X)` strictly on train, select on val."""
    F_dim = tr_pack["X"].shape[-1]

    class LinearRes(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(F_dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.einsum("bkf,f->bk", x, self.w)

    class MlpRes(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(F_dim, 32)
            self.fc2 = nn.Linear(32, 1)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(F.silu(self.fc1(x))).squeeze(-1)

    class TwoParamRes(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dw_v6 = nn.Parameter(torch.zeros(1))
            self.dw_len = nn.Parameter(torch.zeros(1))

        def forward(self, x: torch.Tensor, v6: torch.Tensor, tl: torch.Tensor) -> torch.Tensor:
            return self.dw_v6 * v6 + self.dw_len * tl

    model: nn.Module = TwoParamRes() if mode == "2param" else (LinearRes() if mode == "linear" else MlpRes())
    model = model.to(device)

    X_tr = tr_pack["X"].to(device)
    LM_tr = tr_pack["LM"].to(device)
    V6_tr = tr_pack["V6"].to(device)
    TL_tr = tr_pack["TL"].to(device)
    M_tr = tr_pack["MASK"].to(device)
    G_tr = tr_pack["GOLD"].to(device)
    T1B_tr = tr_pack["T1B"].to(device)
    H1B_tr = tr_pack["HAS_1B"].to(device)
    base_tr = LM_tr + 0.45 * V6_tr + 0.20 * TL_tr
    has_gold_tr = G_tr.any(dim=-1)
    # Pilot 1B teacher fusion: LM + 0.50*1B + 0.70*V6 + 0.40*TL (scaled to 1.0)
    t_pilot_tr = (LM_tr + 0.50 * T1B_tr + 0.70 * V6_tr + 0.40 * TL_tr).masked_fill(~M_tr, -1e9)

    X_va = va_pack["X"].to(device)
    LM_va = va_pack["LM"].to(device)
    V6_va = va_pack["V6"].to(device)
    TL_va = va_pack["TL"].to(device)
    M_va = va_pack["MASK"].to(device)
    G_va = va_pack["GOLD"].to(device)
    base_va = LM_va + 0.45 * V6_va + 0.20 * TL_va

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=l2)

    def calc_val_acc() -> float:
        model.eval()
        with torch.no_grad():
            res = model(X_va, V6_va, TL_va) if mode == "2param" else model(X_va)
            sc = (base_va + res).masked_fill(~M_va, -1e9)
            pred = sc.argmax(dim=-1)
            ok = G_va.gather(-1, pred.unsqueeze(-1)).squeeze(-1).float().mean().item()
        return ok

    best_va = calc_val_acc()
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    n_tr = X_tr.shape[0]
    bs = 1024
    for st in range(1, steps + 1):
        model.train()
        idx = torch.randint(0, n_tr, (bs,), device=device)
        res = model(X_tr[idx], V6_tr[idx], TL_tr[idx]) if mode == "2param" else model(X_tr[idx])
        sc = (base_tr[idx] + res).masked_fill(~M_tr[idx], -1e9)

        # Gold listwise NLL on lists with accepted reference
        hg = has_gold_tr[idx]
        loss_gold = sc.new_tensor(0.0)
        if hg.any():
            lsm = F.log_softmax(sc[hg], dim=-1)
            g_lsm = lsm.masked_fill(~G_tr[idx][hg], -1e9)
            loss_gold = -torch.logsumexp(g_lsm, dim=-1).mean()

        loss = loss_gold
        if use_1b_kd:
            h1 = H1B_tr[idx]
            if h1.any():
                p_t = F.softmax(t_pilot_tr[idx][h1] / 2.0, dim=-1)
                lp_s = F.log_softmax(sc[h1] / 2.0, dim=-1)
                loss_kd = F.kl_div(lp_s, p_t, reduction="batchmean") * 4.0
                loss = (1.0 - w_kd) * loss_gold + w_kd * loss_kd

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if st % 100 == 0 or st == steps:
            va = calc_val_acc()
            if va > best_va + 1e-6:
                best_va = va
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_sd)
    model.eval()
    return model.cpu(), best_va


def predict_with_model(
    model: nn.Module,
    mode: str,
    feats_list: list[np.ndarray],
    lm_list: list[np.ndarray],
    v6_list: list[np.ndarray],
    tl_list: list[np.ndarray],
) -> list[np.ndarray]:
    out = []
    model.eval()
    with torch.no_grad():
        for f, lm, v6, tl in zip(feats_list, lm_list, v6_list, tl_list):
            xt = torch.from_numpy(f).unsqueeze(0)
            if mode == "2param":
                r = model(xt, torch.from_numpy(v6).unsqueeze(0), torch.from_numpy(tl).unsqueeze(0)).squeeze(0).numpy()
            else:
                r = model(xt).squeeze(0).numpy()
            out.append(lm + 0.45 * v6 + 0.20 * tl + r)
    return out


def run_v6_calib_suite(
    data_dir: str | Path,
    v5_ckpt_path: str | Path,
    exact8_ckpt_path: str | Path | None,
    out_dir: str | Path,
    max_train: int = 40_000,
    lse_rows: int = 4096,
    device: str = "cuda",
) -> dict[str, Any]:
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    train_items = load_rerank_jsonl(data_dir / "train_80k_k16.jsonl", max_items=max_train, k_limit=16)
    val_items = load_rerank_jsonl(data_dir / "val_k16.jsonl", max_items=8034, k_limit=16)
    dev_items = load_rerank_jsonl(data_dir / "dev_k32.jsonl", k_limit=16)
    leg_items = load_rerank_jsonl(data_dir / "legacy_k32.jsonl", k_limit=16)

    t1b_tr = np.load(data_dir / "train_80000_1b_scores.npy").astype(np.float32)[: len(train_items)]
    t1b_val600 = np.load(data_dir / "val600_1b_scores.npy").astype(np.float32)
    t1b_dev = np.load(data_dir / "dev_1b_scores.npy").astype(np.float32)
    t1b_leg = np.load(data_dir / "legacy_1b_scores.npy").astype(np.float32)

    print(
        f"[v6-Calib] Loaded train={len(train_items):,}, val={len(val_items):,}, dev={len(dev_items)}, leg={len(leg_items)} | LSE={lse_rows}",
        flush=True,
    )

    # Load frozen v5-G1 8L
    ckpt_v5 = torch.load(v5_ckpt_path, map_location="cpu", weights_only=False)
    v5 = SuzuriDeltaLM(_load_v5_cfg(ckpt_v5)).to(device)
    v5.load_state_dict(ckpt_v5["model"])
    v5.eval()

    # Score (or load cached) train, val, dev, leg with frozen v5-G1 8L at deployment LSE=4096
    cache_pt = out_dir / f"v5_lse{lse_rows}_tr{len(train_items)}.pt"
    if cache_pt.exists():
        cc = torch.load(cache_pt, map_location="cpu", weights_only=False)
        sc_v5_tr, sc_v5_val, sc_v5_dev, sc_v5_leg = cc["tr"], cc["val"], cc["dev"], cc["leg"]
        print(f"[v6-Calib] Loaded cached v5-G1 8L scores from {cache_pt}", flush=True)
    else:
        print("[v6-Calib] Scoring train/val/dev/leg with frozen v5-G1 8L (LSE=4096)...", flush=True)
        sc_v5_tr = score_exact_lm_lists(v5, train_items, max_k=16, lse_rows=lse_rows, batch_lists=32, device=device)
        sc_v5_val = score_exact_lm_lists(v5, val_items, max_k=16, lse_rows=lse_rows, batch_lists=32, device=device)
        sc_v5_dev = score_exact_lm_lists(v5, dev_items, max_k=16, lse_rows=lse_rows, batch_lists=32, device=device)
        sc_v5_leg = score_exact_lm_lists(v5, leg_items, max_k=16, lse_rows=lse_rows, batch_lists=32, device=device)
        torch.save({"tr": sc_v5_tr, "val": sc_v5_val, "dev": sc_v5_dev, "leg": sc_v5_leg}, cache_pt)
        print(f"[v6-Calib] Scored & cached v5-G1 8L in {time.time() - t0:.1f}s!", flush=True)

    # 1. Replay 1B teacher & fusion formulas at K=8, 12, 16 on val[:600], dev, leg
    print("\n=== [PART 1] Deployment-K Replay (LSE=4096): v5-G1 vs Pilot 1B Ensemble vs Perfect-KD ===", flush=True)
    replay_summary: dict[str, Any] = {}
    for split_name, items_s, sc_s, t1b_s in [
        ("val600", val_items[:600], sc_v5_val[:600], t1b_val600[:600]),
        ("dev", dev_items, sc_v5_dev, t1b_dev),
        ("leg", leg_items, sc_v5_leg, t1b_leg),
    ]:
        replay_summary[split_name] = {}
        for K in (8, 12, 16):
            base, v5_p, pil, pkd = [], [], [], []
            for it, sc, t1b in zip(items_s, sc_s, t1b_s):
                k = min(K, len(sc), len(it["cands"]))
                lm_a = np.array(sc[:k], dtype=np.float32)
                v6_a = np.array([c["v6"] for c in it["cands"][:k]], dtype=np.float32)
                tl_a = np.array([c["tl"] for c in it["cands"][:k]], dtype=np.float32)
                t1_a = np.array(t1b[:k], dtype=np.float32)
                base.append(lm_a + 0.45 * v6_a + 0.20 * tl_a)
                v5_p.append(lm_a + 0.70 * v6_a + 0.40 * tl_a)
                pil.append(lm_a + 0.50 * t1_a + 0.70 * v6_a + 0.40 * tl_a)
                pkd.append(lm_a + 0.65 * t1_a + 0.7425 * v6_a + 0.33 * tl_a)
            eb = eval_scores_exact(items_s, base, K)
            evp = eval_scores_exact(items_s, v5_p, K)
            ep = eval_scores_exact(items_s, pil, K)
            ek = eval_scores_exact(items_s, pkd, K)
            fp, bp, npg = paired_diff(items_s, eb["winners"], ep["winners"])
            fk, bk, nkg = paired_diff(items_s, eb["winners"], ek["winners"])
            print(
                f"  [{split_name:6s} K={K:2d}] oracle={eb['oracle']:5.2f}% | "
                f"v5(0.45/0.20)={eb['acc']:5.2f}% (CER {eb['min_cer']:.2f}%) | "
                f"v5(0.70/0.40)={evp['acc']:5.2f}% | "
                f"pilot_1B={ep['acc']:5.2f}% (+{fp}/-{bp}, net {npg:+d}) | "
                f"perfect_KD={ek['acc']:5.2f}% (+{fk}/-{bk}, net {nkg:+d})",
                flush=True,
            )
            replay_summary[split_name][f"K={K}"] = {
                "oracle": round(eb["oracle"], 2),
                "v5_base": round(eb["acc"], 2),
                "v5_pilot_w": round(evp["acc"], 2),
                "pilot_1b": round(ep["acc"], 2),
                "pilot_net": npg,
                "perfect_kd": round(ek["acc"], 2),
                "perfect_kd_net": nkg,
            }

    # Optional: compare Exact-8L checkpoint if present
    exact8_summary = {}
    if exact8_ckpt_path is not None and Path(exact8_ckpt_path).exists():
        print("\n=== [PART 1b] Exact-8L Checkpoint Replay (LSE=4096) ===", flush=True)
        ck8 = torch.load(exact8_ckpt_path, map_location="cpu", weights_only=False)
        m8 = SuzuriDeltaLM(_load_v5_cfg(ckpt_v5)).to(device)
        m8.load_state_dict(ck8["model"])
        m8.eval()
        sc_e8_val = score_exact_lm_lists(m8, val_items, max_k=16, lse_rows=lse_rows, batch_lists=32, device=device)
        sc_e8_dev = score_exact_lm_lists(m8, dev_items, max_k=16, lse_rows=lse_rows, batch_lists=32, device=device)
        sc_e8_leg = score_exact_lm_lists(m8, leg_items, max_k=16, lse_rows=lse_rows, batch_lists=32, device=device)
        for K in (8, 12, 16):
            for wv, wl in [(0.45, 0.20), (0.55, 0.30), (0.65, 0.35)]:
                ev = eval_fused_metrics(val_items, sc_e8_val, wv, wl, (K,))[f"K={K}"]
                ed = eval_fused_metrics(dev_items, sc_e8_dev, wv, wl, (K,))[f"K={K}"]
                el = eval_fused_metrics(leg_items, sc_e8_leg, wv, wl, (K,))[f"K={K}"]
                print(
                    f"  [Exact-8L K={K:2d} w=({wv:.2f},{wl:.2f})] val={100*ev['acc']:.2f}% | "
                    f"dev={100*ed['acc']:.2f}% (CER {100*ed['min_cer']:.2f}%) | leg={100*el['acc']:.2f}% (CER {100*el['min_cer']:.2f}%)",
                    flush=True,
                )
        exact8_summary["checked"] = True

    # 2. Reading-Aware Residual Scorer on Frozen v5-G1 8L (K=8 and K=12)
    print("\n=== [PART 2] Zero-Leakage Reading-Aware Residual Scorer (fit=train_40k, select=val_8k) ===", flush=True)
    residual_results: dict[str, Any] = {}
    exported_models: dict[str, Any] = {}

    for K in (8, 12):
        f_tr, lm_tr, v6_tr, tl_tr = build_feature_matrix(train_items, sc_v5_tr, K)
        f_va, lm_va, v6_va, tl_va = build_feature_matrix(val_items, sc_v5_val, K)
        f_de, lm_de, v6_de, tl_de = build_feature_matrix(dev_items, sc_v5_dev, K)
        f_le, lm_le, v6_le, tl_le = build_feature_matrix(leg_items, sc_v5_leg, K)

        tr_pack = pack_padded_lists(train_items, f_tr, lm_tr, v6_tr, tl_tr, K, t1b_tr)
        va_pack = pack_padded_lists(val_items, f_va, lm_va, v6_va, tl_va, K)

        base_va = eval_scores_exact(val_items, [l + 0.45 * v + 0.20 * t for l, v, t in zip(lm_va, v6_va, tl_va)], K)
        base_de = eval_scores_exact(dev_items, [l + 0.45 * v + 0.20 * t for l, v, t in zip(lm_de, v6_de, tl_de)], K)
        base_le = eval_scores_exact(leg_items, [l + 0.45 * v + 0.20 * t for l, v, t in zip(lm_le, v6_le, tl_le)], K)
        print(
            f"\n--- [K={K}] Frozen v5-G1 Baseline (0.45/0.20): val={base_va['acc']:.2f}% | "
            f"dev={base_de['acc']:.2f}% (CER {base_de['min_cer']:.2f}%) | leg={base_le['acc']:.2f}% (CER {base_le['min_cer']:.2f}%) ---",
            flush=True,
        )

        residual_results[f"K={K}"] = {}
        configs = [
            ("2param_gold", "2param", False, 0.0, 0.0, 800, 2e-2),
            ("2param_gold_kd", "2param", True, 0.5, 0.0, 800, 2e-2),
            ("linear_gold", "linear", False, 0.0, 2e-2, 1200, 3e-2),
            ("linear_gold_kd50", "linear", True, 0.5, 2e-2, 1200, 3e-2),
            ("linear_kd100", "linear", True, 1.0, 2e-2, 1200, 3e-2),
            ("mlp32_gold", "mlp", False, 0.0, 5e-2, 1500, 1e-2),
            ("mlp32_gold_kd50", "mlp", True, 0.5, 5e-2, 1500, 1e-2),
        ]
        for cname, mode, use_kd, wkd, l2, steps, lr in configs:
            m, _ = fit_residual_model(
                tr_pack, va_pack, mode=mode, use_1b_kd=use_kd, w_kd=wkd, l2=l2, steps=steps, lr=lr, device=device
            )
            p_va = predict_with_model(m, mode, f_va, lm_va, v6_va, tl_va)
            p_de = predict_with_model(m, mode, f_de, lm_de, v6_de, tl_de)
            p_le = predict_with_model(m, mode, f_le, lm_le, v6_le, tl_le)
            eva = eval_scores_exact(val_items, p_va, K)
            ede = eval_scores_exact(dev_items, p_de, K)
            ele = eval_scores_exact(leg_items, p_le, K)
            fd, bd, nd = paired_diff(dev_items, base_de["winners"], ede["winners"])
            fl, bl, nl_ = paired_diff(leg_items, base_le["winners"], ele["winners"])
            print(
                f"  {cname:18s} | val={eva['acc']:5.2f}% ({eva['acc']-base_va['acc']:+.2f}) | "
                f"dev={ede['acc']:5.2f}% (CER {ede['min_cer']:.2f}%, +{fd}/-{bd} net {nd:+d}) | "
                f"leg={ele['acc']:5.2f}% (CER {ele['min_cer']:.2f}%, +{fl}/-{bl} net {nl_:+d})",
                flush=True,
            )
            residual_results[f"K={K}"][cname] = {
                "val_acc": round(eva["acc"], 2),
                "dev_acc": round(ede["acc"], 2),
                "dev_cer": round(ede["min_cer"], 2),
                "dev_net": nd,
                "leg_acc": round(ele["acc"], 2),
                "leg_cer": round(ele["min_cer"], 2),
                "leg_net": nl_,
            }
            # Export parameters for Rust porting
            sd_json = {k_: v_.tolist() for k_, v_ in m.state_dict().items()}
            exported_models[f"K{K}_{cname}"] = {"mode": mode, "params": sd_json}

    # 3. Cheap Pre-LM K=16->8 Shortlist Test
    print("\n=== [PART 3] Pre-LM Cheap Shortlist (K=16 -> 8) Oracle Recall Check ===", flush=True)
    # Build pre-LM only features (indices 1,3,4,5,6,7,8,9,10,11,12,13,15,17 — zero LM columns!)
    pre_cols = [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 17]
    f16_tr, _, v6_16_tr, _ = build_feature_matrix(train_items, sc_v5_tr, 16)
    f16_va, _, v6_16_va, _ = build_feature_matrix(val_items, sc_v5_val, 16)
    f16_de, _, v6_16_de, _ = build_feature_matrix(dev_items, sc_v5_dev, 16)
    f16_le, _, v6_16_le, _ = build_feature_matrix(leg_items, sc_v5_leg, 16)

    # Fit linear pre-LM scorer on train_items (maximize gold probability)
    X_p_tr = torch.zeros((len(train_items), 16, len(pre_cols)), dtype=torch.float32)
    M_p_tr = torch.zeros((len(train_items), 16), dtype=torch.bool)
    G_p_tr = torch.zeros((len(train_items), 16), dtype=torch.bool)
    V_p_tr = torch.full((len(train_items), 16), -1e4, dtype=torch.float32)
    for i, it in enumerate(train_items):
        k = min(16, len(it["cands"]))
        X_p_tr[i, :k] = torch.from_numpy(f16_tr[i][:k, pre_cols])
        V_p_tr[i, :k] = torch.from_numpy(v6_16_tr[i][:k])
        M_p_tr[i, :k] = True
        for gi in it["gold_indices"]:
            if gi < k:
                G_p_tr[i, gi] = True

    w_pre = nn.Parameter(torch.zeros(len(pre_cols), device=device))
    opt_p = torch.optim.AdamW([w_pre], lr=5e-2, weight_decay=2e-2)
    X_p_tr_g, V_p_tr_g, M_p_tr_g, G_p_tr_g = X_p_tr.to(device), V_p_tr.to(device), M_p_tr.to(device), G_p_tr.to(device)
    hg_p = G_p_tr_g.any(dim=-1)
    for _ in range(600):
        idx = torch.randint(0, len(train_items), (1024,), device=device)
        sc = (V_p_tr_g[idx] + torch.einsum("bkf,f->bk", X_p_tr_g[idx], w_pre)).masked_fill(~M_p_tr_g[idx], -1e9)
        hg = hg_p[idx]
        if hg.any():
            lsm = F.log_softmax(sc[hg], dim=-1).masked_fill(~G_p_tr_g[idx][hg], -1e9)
            loss = -torch.logsumexp(lsm, dim=-1).mean()
            opt_p.zero_grad(set_to_none=True)
            loss.backward()
            opt_p.step()
    wp_np = w_pre.detach().cpu().numpy()

    shortlist_res = {}
    for sname, items_s, f16_s, v6_s in [
        ("val", val_items, f16_va, v6_16_va),
        ("dev", dev_items, f16_de, v6_16_de),
        ("leg", leg_items, f16_le, v6_16_le),
    ]:
        r8_raw = r8_sl = r16_raw = 0
        for it, f, v6 in zip(items_s, f16_s, v6_s):
            cands = it["cands"][:16]
            ref_norm = {normalize_width(r) for r in it["refs"]}
            if any(normalize_width(c["s"]) in ref_norm for c in cands[:8]):
                r8_raw += 1
            if any(normalize_width(c["s"]) in ref_norm for c in cands):
                r16_raw += 1
            sc = v6 + f[:, pre_cols] @ wp_np
            top8 = np.argsort(-sc)[:8]
            if any(normalize_width(cands[j]["s"]) in ref_norm for j in top8):
                r8_sl += 1
        n = len(items_s)
        print(
            f"  [{sname:3s}] R@8(Stage1)={100*r8_raw/n:.2f}% -> R@8(Shortlist 16->8)={100*r8_sl/n:.2f}% "
            f"(R@16={100*r16_raw/n:.2f}%)",
            flush=True,
        )
        shortlist_res[sname] = {
            "r8_raw": round(100 * r8_raw / n, 2),
            "r8_sl": round(100 * r8_sl / n, 2),
            "r16": round(100 * r16_raw / n, 2),
        }

    out_summary = {
        "replay": replay_summary,
        "exact8": exact8_summary,
        "residual": residual_results,
        "shortlist": shortlist_res,
        "pre_lm_cols": pre_cols,
        "pre_lm_w": wp_np.tolist(),
    }
    with open(out_dir / "calib_summary.json", "w", encoding="utf-8") as f:
        json.dump(out_summary, f, ensure_ascii=False, indent=2)
    with open(out_dir / "residual_weights.json", "w", encoding="utf-8") as f:
        json.dump(exported_models, f, ensure_ascii=False, indent=2)
    return out_summary
