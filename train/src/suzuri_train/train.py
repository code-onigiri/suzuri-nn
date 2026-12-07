"""`suzuri-nn` v3 学習ランナー。

v3 の主要変更点:
- 単漢字強制収録 16k 語彙 (`Tokenizer.train_v3`) + 辞書文字カバレッジ >= 99.9% 自動ゲート
- 2-View 決定論的データセット（IME View: 右なし・多様な左長 / Full View: 独立 RightEncoder）
- `sbintuitions/sarashina2.2-1b` オフライン KL 蒸留（0 -> kl_weight_max ランプ、教師 Top-3 外自動マスク）
- EMA (0.999) 重み管理・IME Hard サブセット重視のベスト選定・定期チェックポイント保存
- `SZNN0003` / `SZTK0003` / `SZDC0003` (頻度テーブル付き) + PyTorch⇄Rust パリティ検証用 `parity_ref.json` 書き出し
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import copy
import json
import math
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .candidate_gen import (
    KIND_OKURI_ARI,
    KIND_SINGLE_KANJI,
    KIND_WORD,
    generate_candidates,
)
from .config import ModelConfig, TrainConfig, load_configs
from .dataset_builder import load_freq_table
from .export import export_dict_cache_szdc, export_model_sznn
from .fetch_dicts import load_merged_skk_dicts
from .losses import suzuri_v3_loss
from .model import SuzuriModel
from .optim import HybridMuonAdamW
from .skk_dict import SkkDictionary
from .tokenizer import ContextKanjiIndex, Tokenizer


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _normalize_cand_v3(
    item,
    reading: str,
    freq_table: dict[tuple[str, str], float] | None = None,
) -> tuple[str, str | None, int, str | None, float, float]:
    """[surface, okuri, kind, annotation, rank_prior, freq_prior] に正規化する。"""
    if len(item) >= 6:
        surf, ok, kind, ann, rp, fp = item[:6]
        rp_f = max(0.0, min(1.0, float(rp))) if math.isfinite(float(rp)) else 0.0
        fp_f = max(0.0, min(1.0, float(fp))) if math.isfinite(float(fp)) else rp_f * 0.25
        return str(surf), ok, int(kind), ann, rp_f, fp_f
    if len(item) == 5:
        surf, ok, kind, ann, rp = item
        rp_f = max(0.0, min(1.0, float(rp))) if math.isfinite(float(rp)) else 0.0
        fp_f = (
            freq_table.get((reading, str(surf)), rp_f * 0.25)
            if freq_table is not None
            else rp_f * 0.25
        )
        return str(surf), ok, int(kind), ann, rp_f, fp_f
    surf = str(item[0])
    ann = item[1] if len(item) > 1 else None
    rp_f = float(item[2]) if len(item) > 2 else 0.0
    return surf, None, KIND_WORD, ann, rp_f, rp_f * 0.25


def _load_jsonl_dataset(path: str | Path, max_rows: int | None = None) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            cands = obj.get("cands", [])
            target = obj.get("target", -1)
            if len(cands) < 2 or not (0 <= target < len(cands)):
                continue
            rows.append(obj)
            if max_rows is not None and len(rows) >= max_rows:
                break
    return rows


def split_train_val(
    rows: list[dict],
    val_doc_ratio: float = 0.05,
    max_val_rows: int = 15_000,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """v3 の明示 `split` フィールドを優先使用（文書リーク 0% を検証）。無ければ `doc_id` 分割。"""
    has_explicit = any("split" in r for r in rows)
    if has_explicit:
        train_rows = [r for r in rows if r.get("split") != "val"]
        val_rows = [r for r in rows if r.get("split") == "val"]
        if train_rows and val_rows:
            train_docs = {int(r["doc_id"]) for r in train_rows if "doc_id" in r}
            val_docs = {int(r["doc_id"]) for r in val_rows if "doc_id" in r}
            overlap = train_docs & val_docs
            if overlap:
                raise RuntimeError(f"doc_id leakage detected between train and val: {len(overlap)} docs")
            return train_rows, val_rows[:max_val_rows]

    by_doc: dict[int, list[dict]] = {}
    for idx, r in enumerate(rows):
        did = int(r.get("doc_id", idx))
        by_doc.setdefault(did, []).append(r)
    doc_ids = list(by_doc.keys())
    rng = random.Random(seed)
    rng.shuffle(doc_ids)

    n_val_docs = max(1, int(len(doc_ids) * val_doc_ratio))
    val_rows = []
    train_rows = []
    for i, did in enumerate(doc_ids):
        if i < n_val_docs and len(val_rows) < max_val_rows:
            val_rows.extend(by_doc[did])
        else:
            train_rows.extend(by_doc[did])
    if not train_rows:
        raise ValueError("train split is empty after doc_id split")
    return train_rows, val_rows


class RerankDatasetV3(Dataset):
    """2-View (IME / Full) 整合・左文脈長バリエ・独立 RightEncoder・注釈オーバーラップ算出 Dataset。"""

    def __init__(
        self,
        examples: list[dict],
        tok: Tokenizer,
        mcfg: ModelConfig,
        tcfg: TrainConfig,
        freq_table: dict[tuple[str, str], float] | None = None,
        view_mode: str = "train",  # "train" | "val_ime" | "val_full"
        max_local_tokens: int = 64,
    ) -> None:
        self.examples = examples
        self.tok = tok
        self.mcfg = mcfg
        self.tcfg = tcfg
        self.freq_table = freq_table
        self.view_mode = view_mode
        self.is_train = view_mode == "train"
        self.max_local_tokens = max_local_tokens
        # ワーカー内トークナイズ LRU 簡易キャッシュ（空で初期化 -> fork 後各ワーカーで構築）
        self._cand_tok_cache: dict[tuple[str, str | None, int, str | None], list[int]] = {}
        self._chunk_tok_cache: dict[str, list[int]] = {}

    def _encode_cand_cached(
        self, surf: str, okuri: str | None, kind: int, ann: str | None
    ) -> list[int]:
        key = (surf, okuri, kind, ann)
        cached = self._cand_tok_cache.get(key)
        if cached is not None:
            return cached
        seq = self.tok.encode_candidate(
            surf, okuri, kind, ann, max_tokens=self.mcfg.max_cand_tokens
        )
        if len(self._cand_tok_cache) >= 65_536:
            self._cand_tok_cache.clear()
        self._cand_tok_cache[key] = seq
        return seq

    def _encode_chunk_cached(self, text: str) -> list[int]:
        cached = self._chunk_tok_cache.get(text)
        if cached is not None:
            return cached
        seq = self.tok.encode(text, self.mcfg.max_chunk_tokens)
        if len(self._chunk_tok_cache) >= 65_536:
            self._chunk_tok_cache.clear()
        self._chunk_tok_cache[text] = seq
        return seq

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        orig_left = ex.get("local_left", "") or ""
        orig_right = ex.get("local_right", "") or ""
        orig_global = list(ex.get("global", []) or [])
        reading = ex["reading"]

        left_text = orig_left
        right_text = ""
        chunks = orig_global
        teacher_raw: list[float] | None = None
        teacher_valid = False

        if self.view_mode == "train":
            use_ime = random.random() < 0.60
            if use_ime:
                # IME view: 右文脈なし、左文脈長を短(30%)/中(30%)/全(40%)で多様化
                u = random.random()
                artificially_blanked = False
                if u < 0.10:
                    if orig_left:
                        artificially_blanked = True
                    left_text = ""
                elif u < 0.30:
                    cut = random.randint(1, 8)
                    left_text = orig_left[-cut:]
                elif u < 0.60:
                    cut = random.randint(8, 32)
                    left_text = orig_left[-cut:]
                else:
                    left_text = orig_left
                right_text = ""
                if left_text and random.random() < 0.20:
                    chunks = []
                t_cand = ex.get("teacher_ime")
                if not artificially_blanked and isinstance(t_cand, list) and len(t_cand) == len(ex["cands"]):
                    teacher_raw = t_cand
                    teacher_valid = True
            else:
                # Full view: 独立 RightEncoder（75% で右あり -> 全体で ~30% が右あり）
                left_text = orig_left
                keep_right = bool(orig_right) and (random.random() < 0.75)
                right_text = orig_right if keep_right else ""
                if left_text and random.random() < 0.15:
                    chunks = []
                t_cand = ex.get("teacher_full") if keep_right else ex.get("teacher_ime")
                if isinstance(t_cand, list) and len(t_cand) == len(ex["cands"]):
                    teacher_raw = t_cand
                    teacher_valid = True
        elif self.view_mode == "val_ime":
            left_text = orig_left
            right_text = ""
            chunks = orig_global
            t_cand = ex.get("teacher_ime")
            if isinstance(t_cand, list) and len(t_cand) == len(ex["cands"]):
                teacher_raw = t_cand
                teacher_valid = True
        else:  # val_full
            left_text = orig_left
            right_text = orig_right
            chunks = orig_global
            t_cand = ex.get("teacher_full")
            if isinstance(t_cand, list) and len(t_cand) == len(ex["cands"]):
                teacher_raw = t_cand
                teacher_valid = True

        # 左文脈（カーソル末尾基準）・右文脈（独立）・広域チャンクをトークナイズ
        loc_ids = self.tok.encode_tail(left_text, self.max_local_tokens) if left_text else []
        right_ids = self.tok.encode(right_text, 24) if right_text else []

        if self.is_train and chunks and random.random() < self.tcfg.global_shuffle_prob:
            chunks = list(chunks)
            random.shuffle(chunks)
        chunk_limit = min(self.mcfg.max_global_chunks, 32 if self.is_train else 64)
        used_chunks = [ch for ch in chunks[:chunk_limit] if ch]
        g_encoded = [self._encode_chunk_cached(ch) for ch in used_chunks]
        q_ids = self.tok.encode(reading, 32)

        drop_prior = self.is_train and (random.random() < self.tcfg.prior_drop_prob)
        ctx_idx = ContextKanjiIndex(left_text if left_text else None, used_chunks)

        c_list: list[list[int]] = []
        scalars_list: list[list[float]] = []
        for raw_c in ex["cands"]:
            surf, okuri, kind, ann, rank_p, freq_p = _normalize_cand_v3(
                raw_c, reading, self.freq_table
            )
            if (
                self.is_train
                and ann is not None
                and random.random() < self.tcfg.annotation_drop_prob
            ):
                ann = None
            c_list.append(self._encode_cand_cached(surf, okuri, kind, ann))
            ann_ov = ctx_idx.annotation_overlap(ann, surf)
            doc_rep = ctx_idx.doc_repeat(surf)
            scalars_list.append(
                [
                    0.0 if drop_prior else freq_p,
                    0.0 if drop_prior else rank_p,
                    1.0 if kind == KIND_OKURI_ARI else 0.0,
                    1.0 if kind == KIND_SINGLE_KANJI else 0.0,
                    ann_ov,
                    doc_rep,
                ]
            )

        return {
            "local": loc_ids,
            "right": right_ids,
            "global": g_encoded,
            "query": q_ids,
            "cands": c_list,
            "scalars": scalars_list,
            "target": int(ex["target"]),
            "teacher": teacher_raw if teacher_valid else None,
        }


def collate_rerank_batch_v3(items: list[dict]) -> dict[str, torch.Tensor]:
    bsz = len(items)
    max_k = max(len(it["cands"]) for it in items)
    max_loc = max((len(it["local"]) for it in items), default=1) or 1
    max_right = max((len(it["right"]) for it in items), default=1) or 1
    max_chunks = max((len(it["global"]) for it in items), default=1) or 1
    max_ctok = (
        max((len(seq) for it in items for seq in it["global"]), default=1) or 1
    )
    max_q = max((len(it["query"]) for it in items), default=1) or 1
    max_cand_t = (
        max((len(seq) for it in items for seq in it["cands"]), default=1) or 1
    )

    # CPU 側で有効チャンク・有効候補のみ Packed テンソルを構築（GPU nonzero() 同期と空パディング計算をゼロ化）
    n_valid_chunks = sum(1 for it in items for ch in it["global"] if ch)
    n_valid_cands = sum(len(it["cands"]) for it in items)

    local_ids = torch.zeros((bsz, max_loc), dtype=torch.long)
    local_mask = torch.zeros((bsz, max_loc), dtype=torch.bool)
    right_ids = torch.zeros((bsz, max_right), dtype=torch.long)
    right_mask = torch.zeros((bsz, max_right), dtype=torch.bool)
    global_chunk_mask = torch.zeros((bsz, max_chunks), dtype=torch.bool)
    packed_glob_ids = torch.zeros((n_valid_chunks, max_ctok), dtype=torch.long)
    packed_glob_tok_mask = torch.zeros((n_valid_chunks, max_ctok), dtype=torch.bool)
    packed_glob_b = torch.zeros((n_valid_chunks,), dtype=torch.long)
    packed_glob_n = torch.zeros((n_valid_chunks,), dtype=torch.long)
    query_ids = torch.zeros((bsz, max_q), dtype=torch.long)
    query_mask = torch.zeros((bsz, max_q), dtype=torch.bool)
    packed_cand_ids = torch.zeros((n_valid_cands, max_cand_t), dtype=torch.long)
    packed_cand_tok_mask = torch.zeros((n_valid_cands, max_cand_t), dtype=torch.bool)
    packed_cand_b = torch.zeros((n_valid_cands,), dtype=torch.long)
    packed_cand_k = torch.zeros((n_valid_cands,), dtype=torch.long)
    cand_mask = torch.zeros((bsz, max_k), dtype=torch.bool)
    cand_scalars = torch.zeros((bsz, max_k, 6), dtype=torch.float32)
    targets = torch.zeros((bsz,), dtype=torch.long)
    teacher_logits = torch.zeros((bsz, max_k), dtype=torch.float32)
    teacher_valid = torch.zeros((bsz,), dtype=torch.bool)

    g_ptr = 0
    c_ptr = 0
    for i, it in enumerate(items):
        loc = it["local"]
        if loc:
            local_ids[i, : len(loc)] = torch.tensor(loc, dtype=torch.long)
            local_mask[i, : len(loc)] = True
        rt = it["right"]
        if rt:
            right_ids[i, : len(rt)] = torch.tensor(rt, dtype=torch.long)
            right_mask[i, : len(rt)] = True
        for j, ch in enumerate(it["global"]):
            if ch:
                packed_glob_ids[g_ptr, : len(ch)] = torch.tensor(ch, dtype=torch.long)
                packed_glob_tok_mask[g_ptr, : len(ch)] = True
                packed_glob_b[g_ptr] = i
                packed_glob_n[g_ptr] = j
                global_chunk_mask[i, j] = True
                g_ptr += 1
        q = it["query"]
        if q:
            query_ids[i, : len(q)] = torch.tensor(q, dtype=torch.long)
            query_mask[i, : len(q)] = True
        for k, (cseq, sc) in enumerate(zip(it["cands"], it["scalars"])):
            cand_mask[i, k] = True
            cand_scalars[i, k] = torch.tensor(sc, dtype=torch.float32)
            packed_cand_b[c_ptr] = i
            packed_cand_k[c_ptr] = k
            if cseq:
                packed_cand_ids[c_ptr, : len(cseq)] = torch.tensor(cseq, dtype=torch.long)
                packed_cand_tok_mask[c_ptr, : len(cseq)] = True
            c_ptr += 1
        targets[i] = it["target"]
        t_raw = it["teacher"]
        if t_raw is not None:
            teacher_logits[i, : len(t_raw)] = torch.tensor(t_raw, dtype=torch.float32)
            teacher_valid[i] = True

    return {
        "local_ids": local_ids,
        "local_mask": local_mask,
        "right_ids": right_ids,
        "right_mask": right_mask,
        "global_chunk_mask": global_chunk_mask,
        "packed_glob_ids": packed_glob_ids,
        "packed_glob_tok_mask": packed_glob_tok_mask,
        "packed_glob_b": packed_glob_b,
        "packed_glob_n": packed_glob_n,
        "query_ids": query_ids,
        "query_mask": query_mask,
        "packed_cand_ids": packed_cand_ids,
        "packed_cand_tok_mask": packed_cand_tok_mask,
        "packed_cand_b": packed_cand_b,
        "packed_cand_k": packed_cand_k,
        "cand_mask": cand_mask,
        "cand_scalars": cand_scalars,
        "targets": targets,
        "teacher_logits": teacher_logits,
        "teacher_valid": teacher_valid,
    }


def _forward_packed(
    model: SuzuriModel,
    batch: dict[str, torch.Tensor],
    targets: torch.Tensor | None = None,
    teacher_logits: torch.Tensor | None = None,
    inject_missed_gold_prob: float = 0.5,
) -> dict[str, torch.Tensor]:
    dummy = batch["local_ids"]
    return model(
        batch["local_ids"],
        batch["local_mask"],
        batch["right_ids"],
        batch["right_mask"],
        dummy,
        dummy,
        batch["global_chunk_mask"],
        batch["query_ids"],
        batch["query_mask"],
        dummy,
        dummy,
        batch["cand_mask"],
        batch["cand_scalars"],
        targets=targets,
        teacher_logits=teacher_logits,
        inject_missed_gold_prob=inject_missed_gold_prob,
        packed_global=(
            batch["packed_glob_ids"],
            batch["packed_glob_tok_mask"],
            batch["packed_glob_b"],
            batch["packed_glob_n"],
        ),
        packed_cand=(
            batch["packed_cand_ids"],
            batch["packed_cand_tok_mask"],
            batch["packed_cand_b"],
            batch["packed_cand_k"],
        ),
    )


def _to_device(batch: dict[str, torch.Tensor], device: str) -> dict[str, torch.Tensor]:
    non_blocking = device == "cuda"
    return {k: v.to(device, non_blocking=non_blocking) for k, v in batch.items()}


def _sample_ranks_gpu(
    logits: torch.Tensor, cand_mask: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """完全 GPU ベクトル化ランク算出（ホスト同期ゼロ）。"""
    masked = logits.float().masked_fill(~cand_mask, -1e9)
    gold_scores = masked.gather(1, targets.unsqueeze(1))
    return (masked > gold_scores).sum(dim=-1) + 1


@torch.no_grad()
def evaluate_model_v3(
    model: SuzuriModel,
    val_loader: DataLoader,
    device: str,
    use_bf16: bool,
) -> dict[str, float]:
    """全体 + Hard サブセット（prior のみで外した難例）の Top-1 / MRR を GPU 上で一括集計する。"""
    model.eval()
    acc = torch.zeros((12,), dtype=torch.float64, device=device)

    for raw_batch in val_loader:
        batch = _to_device(raw_batch, device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
            outputs = _forward_packed(model, batch, targets=None)
        targets = batch["targets"]
        cm = batch["cand_mask"]
        prior_only = 2.0 * batch["cand_scalars"][:, :, 0] + 0.5 * batch["cand_scalars"][:, :, 1]

        r_p = _sample_ranks_gpu(prior_only, cm, targets)
        r_s1 = _sample_ranks_gpu(outputs["stage1_with_prior"], cm, targets)
        r_s2 = _sample_ranks_gpu(outputs["final_logits"], cm, targets)
        is_hard = r_p > 1

        acc[0] += targets.shape[0]
        acc[1] += is_hard.sum()
        acc[2] += (r_p == 1).sum()
        acc[3] += (1.0 / r_p.double()).sum()
        acc[4] += (r_s1 == 1).sum()
        acc[5] += (1.0 / r_s1.double()).sum()
        acc[6] += (r_s2 == 1).sum()
        acc[7] += (1.0 / r_s2.double()).sum()
        acc[8] += ((r_s1 == 1) & is_hard).sum()
        acc[9] += (torch.where(is_hard, 1.0 / r_s1.double(), 0.0)).sum()
        acc[10] += ((r_s2 == 1) & is_hard).sum()
        acc[11] += (torch.where(is_hard, 1.0 / r_s2.double(), 0.0)).sum()

    vals = acc.cpu().tolist()
    total = vals[0]
    hard_total = vals[1]
    denom = max(1.0, total)
    h_denom = max(1.0, hard_total)
    return {
        "n": total,
        "hard_n": hard_total,
        "prior_top1": vals[2] / denom,
        "prior_mrr": vals[3] / denom,
        "s1_top1": vals[4] / denom,
        "s1_mrr": vals[5] / denom,
        "s2_top1": vals[6] / denom,
        "s2_mrr": vals[7] / denom,
        "hard_s1_top1": vals[8] / h_denom,
        "hard_s1_mrr": vals[9] / h_denom,
        "hard_s2_top1": vals[10] / h_denom,
        "hard_s2_mrr": vals[11] / h_denom,
    }


@torch.no_grad()
def run_qualitative_probe_v3(
    model: SuzuriModel,
    tok: Tokenizer,
    skk: SkkDictionary,
    mcfg: ModelConfig,
    tcfg: TrainConfig,
    freq_table: dict[tuple[str, str], float] | None,
    device: str,
) -> int:
    """実辞書候補生成 (`candidate_gen`) + 実 IME 入力条件（右文脈なし中心）での合格プローブ。"""
    model.eval()
    probes = [
        ("胃の中身を+はく (IME) -> 吐く", "気分が悪くて胃の中身を", "", ["体調不良", "吐き気とめまい"], "はく", "吐く"),
        ("新しい靴を+はく (IME) -> 履く", "新しい靴を", "", ["スニーカーを買った", "散歩に出かける"], "はく", "履く"),
        ("ほうきで床を+はく (IME) -> 掃く", "ほうきで床を", "", ["部屋の掃除", "ちりとりとほうき"], "はく", "掃く"),
        ("工芸品に金+はく (IME) -> 箔", "工芸品に金", "", ["金沢の伝統工芸", "漆器と装飾"], "はく", "箔"),
        ("スレッド間の+はいた (Full) -> 排他", "スレッド間の", "制御を実装する", ["Linuxカーネル", "ミューテックス"], "はいた", "排他"),
        ("スニーカーを+はいた (IME) -> 履いた", "新しいスニーカーを", "", ["週末のショッピング", "散歩"], "はいた", "履いた"),
        ("気分が悪くて+はいた (IME) -> 吐いた", "気分が悪くて胃の中身を", "", ["食中毒", "吐き気"], "はいた", "吐いた"),
        ("忘年会(直前欠損)+かんじ -> 幹事", "", "", ["飲み会の店を予約した", "出欠確認と会費の回収"], "かんじ", "幹事"),
        ("とても難しい+かんじ (IME) -> 漢字", "とても難しい", "", ["国語のテスト", "部首と画数"], "かんじ", "漢字"),
        ("なんだか嫌な+かんじ (IME) -> 感じ", "なんだか嫌な", "", ["日常の出来事"], "かんじ", "感じ"),
    ]
    passed = 0
    print("\n--- v3 Acceptance Probe (Real SKK Candidates + Freq Table) ---", flush=True)
    for label, left, right, glb, reading, expected in probes:
        cands = generate_candidates(skk, reading, max_candidates=48)
        if not cands:
            continue
        cands_raw = [
            [
                c.surface,
                c.okuri,
                c.kind,
                c.annotation,
                c.prior_score,
                freq_table.get((reading, c.surface), c.prior_score * 0.25)
                if freq_table is not None
                else c.prior_score * 0.25,
            ]
            for c in cands
        ]
        ex = {
            "local_left": left,
            "local_right": right,
            "global": glb,
            "reading": reading,
            "cands": cands_raw,
            "target": 0,
        }
        ds = RerankDatasetV3([ex], tok, mcfg, tcfg, freq_table=freq_table, view_mode="val_full")
        batch = _to_device(collate_rerank_batch_v3([ds[0]]), device)
        outputs = _forward_packed(model, batch, targets=None)
        logits = outputs["final_logits"][0].float().cpu()
        s1 = outputs["stage1_with_prior"][0].float().cpu()
        topk_idx = outputs["topk_idx"][0].cpu().tolist()
        deltas_top = outputs["stage2_deltas"][0].float().cpu().tolist()
        delta_map = {idx: d for idx, d in zip(topk_idx, deltas_top)}

        ranked = sorted(
            [
                (cands[k].surface, float(logits[k]), float(s1[k]), float(delta_map.get(k, 0.0)))
                for k in range(len(cands))
            ],
            key=lambda x: -x[1],
        )
        top5 = ", ".join(f"{s}({v:+.2f},Δ{d:+.2f})" for s, v, _, d in ranked[:5])
        ok = ranked[0][0] == expected
        if ok:
            passed += 1
        print(f"  [{'PASS' if ok else 'MISS'}] {label} -> {top5}", flush=True)
    print(f"  Probe score: {passed}/{len(probes)}", flush=True)
    print("--------------------------------------------------------------\n", flush=True)
    return passed


@torch.no_grad()
def export_parity_reference(
    model: SuzuriModel,
    tok: Tokenizer,
    skk: SkkDictionary,
    mcfg: ModelConfig,
    tcfg: TrainConfig,
    freq_table: dict[tuple[str, str], float] | None,
    out_path: Path,
) -> None:
    """PyTorch FP32 推論結果を JSON 出力し、Rust INT8 実装とのパリティ自動検証に使う。"""
    cpu_model = copy.deepcopy(model).cpu().float().eval()
    cases = [
        ("ime_haku_vomit", "気分が悪くて胃の中身を", "", ["体調不良", "吐き気とめまい"], "はく"),
        ("ime_haku_shoes", "新しい靴を", "", ["スニーカーを買った"], "はく"),
        ("full_haita_mutex", "スレッド間の", "制御を実装する", ["Linuxカーネル", "ミューテックス"], "はいた"),
        ("global_only_kanji", "", "", ["飲み会の店を予約した", "出欠確認と会費の回収"], "かんじ"),
        ("no_ctx_haku", "", "", [], "はく"),
        ("repeat_kaku_manga", "男性青年誌で描くことが多いが、男性青年誌で", "", ["漫画家の仕事場"], "かく"),
    ]
    records = []
    for name, left, right, glb, reading in cases:
        cands = generate_candidates(skk, reading, max_candidates=24)
        if len(cands) < 2:
            continue
        cands_raw = [
            [
                c.surface,
                c.okuri,
                c.kind,
                c.annotation,
                round(c.prior_score, 6),
                freq_table.get((reading, c.surface), round(c.prior_score * 0.25, 6))
                if freq_table is not None
                else round(c.prior_score * 0.25, 6),
            ]
            for c in cands
        ]
        ex = {
            "local_left": left,
            "local_right": right,
            "global": glb,
            "reading": reading,
            "cands": cands_raw,
            "target": 0,
        }
        ds = RerankDatasetV3([ex], tok, mcfg, tcfg, freq_table=freq_table, view_mode="val_full")
        batch = collate_rerank_batch_v3([ds[0]])
        outputs = _forward_packed(cpu_model, batch, targets=None)
        s1 = outputs["stage1_logits"][0].tolist()
        s1_p = outputs["stage1_with_prior"][0].tolist()
        final = outputs["final_logits"][0].tolist()
        topk_idx = outputs["topk_idx"][0].tolist()
        deltas_top = outputs["stage2_deltas"][0].tolist()
        delta_map = {idx: d for idx, d in zip(topk_idx, deltas_top)}

        records.append(
            {
                "name": name,
                "local_left": left,
                "local_right": right,
                "global_chunks": glb,
                "reading": reading,
                "candidates": [
                    {
                        "surface": c[0],
                        "okuri": c[1],
                        "kind": c[2],
                        "annotation": c[3],
                        "rank_prior": c[4],
                        "freq_prior": c[5],
                        "py_stage1": round(float(s1[k]), 5),
                        "py_stage1_with_prior": round(float(s1_p[k]), 5),
                        "py_stage2_delta": round(float(delta_map.get(k, 0.0)), 5),
                        "py_final": round(float(final[k]), 5),
                    }
                    for k, c in enumerate(cands_raw)
                ],
            }
        )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"[parity] wrote {len(records)} reference cases -> {out_path}", flush=True)


def _set_lr_scale(opt: HybridMuonAdamW, base_lrs: list[float], scale: float) -> None:
    for o, base_lr in zip(opt.optimizers, base_lrs):
        for g in o.param_groups:
            g["lr"] = base_lr * scale


def run_training_v3(
    config_path: str | Path,
    out_dir: str | Path,
    dataset_path: str | Path,
    dict_dir: str | Path,
    freq_table_path: str | Path | None = None,
    extra_dicts: list[str | Path] | None = None,
    steps: int | None = None,
    quantize_i8: bool = True,
    num_workers: int | None = None,
    seed: int = 42,
    on_checkpoint: Callable[[], None] | None = None,
    init_from: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    hard_margin_weight: float | None = None,
) -> Path:
    _seed_everything(seed)
    mcfg, tcfg = load_configs(config_path)
    total_steps = steps if steps is not None else tcfg.max_steps
    hm_weight = hard_margin_weight if hard_margin_weight is not None else tcfg.hard_margin_weight
    if total_steps <= 0:
        raise ValueError("steps must be > 0")
    ds_file = Path(dataset_path)
    if not ds_file.exists():
        raise FileNotFoundError(f"dataset not found: {ds_file}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. SKK 統合辞書 & 頻度テーブルロード
    skk = load_merged_skk_dicts(dict_dir, extra_paths=extra_dicts)
    freq_table: dict[tuple[str, str], float] | None = None
    if freq_table_path is not None and Path(freq_table_path).exists():
        freq_table = load_freq_table(freq_table_path)
        print(f"Loaded freq_table: {len(freq_table):,} entries from {freq_table_path}", flush=True)

    # 2. データセットロード & 厳密文書分割
    all_examples = _load_jsonl_dataset(ds_file)
    train_examples, val_examples = split_train_val(all_examples, seed=seed)
    n_teacher = sum(1 for ex in train_examples if isinstance(ex.get("teacher_ime"), list))
    print(
        f"Loaded v3/v4 dataset: train={len(train_examples):,} (with_teacher={n_teacher:,}), "
        f"val={len(val_examples):,}, device={device}",
        flush=True,
    )

    # 3. トークナイザ（Warm-start 時は既存 SZTK0003 の語彙 ID を厳密継承）
    if tokenizer_path is not None and Path(tokenizer_path).exists():
        tok = Tokenizer.load(tokenizer_path)
        if tok.vocab_size != mcfg.vocab_size:
            raise ValueError(
                f"tokenizer vocab_size={tok.vocab_size} != config vocab_size={mcfg.vocab_size}"
            )
        print(
            f"Loaded existing tokenizer SZTK0003 for warm-start: vocab={tok.vocab_size}, "
            f"pieces={len(tok.pieces)}, fp=0x{tok.fingerprint:016x}",
            flush=True,
        )
    else:
        corpus_texts: list[str] = []
        for ex in train_examples[:40_000]:
            if ex.get("local_left"):
                corpus_texts.append(ex["local_left"][-120:])
            if ex.get("local_right"):
                corpus_texts.append(ex["local_right"])
            corpus_texts.append(ex["reading"])
            corpus_texts.extend((ex.get("global") or [])[:4])
            for raw_c in ex["cands"][:8]:
                surf, okuri, _, ann, _, _ = _normalize_cand_v3(raw_c, ex["reading"], freq_table)
                corpus_texts.append(surf)
                if okuri:
                    corpus_texts.append(okuri)
                if ann:
                    corpus_texts.append(ann)

        tok = Tokenizer.train_v3(
            corpus_texts, skk_dict=skk, vocab_size=mcfg.vocab_size, min_ngram_freq=4
        )
        tok.verify_dict_coverage(skk, min_coverage=0.999)
        probe_chars = "履吐掃穿箔幹排靴床"
        probe_tok_lens = {ch: len(tok.encode(ch, 8)) for ch in probe_chars}
        print(
            f"Trained tokenizer SZTK0003: vocab={tok.vocab_size}, pieces={len(tok.pieces)}, "
            f"fp=0x{tok.fingerprint:016x}, probe_kanji_lens={probe_tok_lens}",
            flush=True,
        )
        if any(v != 1 for v in probe_tok_lens.values()):
            raise RuntimeError(f"Key kanji failed single-token check: {probe_tok_lens}")

    # 4. DataLoader
    if num_workers is None:
        cpu_cnt = os.cpu_count() or 2
        num_workers = min(4, max(0, cpu_cnt - 1)) if len(train_examples) >= 512 else 0

    bsz = min(tcfg.batch_size, max(4, len(train_examples)))
    train_ds = RerankDatasetV3(
        train_examples, tok, mcfg, tcfg, freq_table=freq_table, view_mode="train"
    )
    val_eval_slice = val_examples[:2048]
    val_ime_ds = RerankDatasetV3(
        val_eval_slice, tok, mcfg, tcfg, freq_table=freq_table, view_mode="val_ime"
    )
    val_full_ds = RerankDatasetV3(
        val_eval_slice, tok, mcfg, tcfg, freq_table=freq_table, view_mode="val_full"
    )

    loader_kwargs = dict(
        batch_size=bsz,
        collate_fn=collate_rerank_batch_v3,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_ds, shuffle=True, drop_last=len(train_examples) >= bsz, **loader_kwargs
    )
    val_ime_loader = DataLoader(
        val_ime_ds,
        batch_size=min(64, max(1, len(val_ime_ds))),
        shuffle=False,
        collate_fn=collate_rerank_batch_v3,
        num_workers=min(2, num_workers),
        pin_memory=False,
    )
    val_full_loader = DataLoader(
        val_full_ds,
        batch_size=min(64, max(1, len(val_full_ds))),
        shuffle=False,
        collate_fn=collate_rerank_batch_v3,
        num_workers=min(2, num_workers),
        pin_memory=False,
    )
    # 決定論的 Val 2,048 件は CPU 上に 1 回だけ事前 collate してキャッシュ（毎ログ時の 16s -> ~0.5s 短縮）
    t_vcache = time.perf_counter()
    val_ime_batches = list(val_ime_loader)
    val_full_batches = list(val_full_loader)
    print(
        f"Pre-collated val caches: ime={len(val_ime_batches)} batches, "
        f"full={len(val_full_batches)} batches ({time.perf_counter() - t_vcache:.2f}s)",
        flush=True,
    )

    # 5. モデル & EMA & HybridMuonAdamW（任意 Warm-start 対応）
    model = SuzuriModel(mcfg).to(device)
    if init_from is not None and Path(init_from).exists():
        ckpt_obj = torch.load(init_from, map_location=device, weights_only=True)
        sd = ckpt_obj.get("ema") or ckpt_obj.get("model") or ckpt_obj
        model.load_state_dict(sd, strict=True)
        print(f"Warm-started SuzuriModel weights from {init_from}", flush=True)

    # 学習前後での漢字埋め込み移動量診断用スナップショット（v3 凍結バグ再発検知）
    probe_kanji_chars = "靴履吐掃床胃箔幹排"
    probe_kanji_ids = [
        tok.encode(ch, 4)[0] for ch in probe_kanji_chars if len(tok.encode(ch, 4)) == 1
    ]
    init_probe_emb = (
        model.tok_embed.weight.detach()[probe_kanji_ids].float().cpu().clone()
        if probe_kanji_ids
        else None
    )

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    model_params = list(model.parameters())
    ema_params = list(ema_model.parameters())

    n_params = sum(p.numel() for p in model_params)
    print(
        f"SuzuriModel v3/v4 parameters: {n_params:,} ({n_params / 1e6:.2f}M), "
        f"workers={num_workers}, batch_size={bsz}, steps={total_steps:,}, hard_margin_w={hm_weight}",
        flush=True,
    )

    opt = HybridMuonAdamW(
        model,
        muon_lr=tcfg.muon_lr,
        adamw_lr=tcfg.adamw_lr,
        weight_decay=tcfg.weight_decay,
    )
    base_lrs = [o.param_groups[0]["lr"] for o in opt.optimizers]
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    start_step = 1

    # Preemption 等による再起動時は checkpoint_latest.pt から自動再開
    ckpt_file = out_path / "checkpoint_latest.pt"
    if init_from is None and ckpt_file.exists():
        try:
            ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
            ckpt_fp = ckpt.get("vocab_fingerprint")
            ckpt_step = int(ckpt.get("step", 0))
            if (ckpt_fp is None or ckpt_fp == tok.fingerprint) and 0 < ckpt_step < total_steps:
                model.load_state_dict(ckpt["model"], strict=True)
                ema_model.load_state_dict(ckpt["ema"], strict=True)
                if "opt" in ckpt:
                    try:
                        opt.load_state_dict(ckpt["opt"])
                    except Exception as opt_exc:
                        print(f"[resume] skipped optimizer state load ({opt_exc})", flush=True)
                best_score = float(ckpt.get("best_score", -1.0))
                best_state = ckpt.get("best_ema") or copy.deepcopy(ema_model.state_dict())
                start_step = ckpt_step + 1
                print(
                    f"[resume] auto-resumed from {ckpt_file} at step {ckpt_step} "
                    f"(best_score={best_score:.4f}, remaining={total_steps - ckpt_step} steps)",
                    flush=True,
                )
        except Exception as exc:
            print(f"[resume] failed to load {ckpt_file} ({exc}); starting fresh", flush=True)

    train_iter = iter(train_loader)
    t_start = time.perf_counter()
    train_time_accum = 0.0
    steps_done_this_run = 0
    warmup_steps = min(tcfg.warmup_steps, max(1, total_steps // 10))
    kl_ramp_steps = max(1, int(total_steps * 0.25))
    log_every = max(1, min(500, total_steps // 10))
    ckpt_every = max(500, min(1000, total_steps // 4))

    model.train()
    for step in range(start_step, total_steps + 1):
        t_step0 = time.perf_counter()
        try:
            raw_batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            raw_batch = next(train_iter)

        if step <= warmup_steps:
            lr_scale = step / max(1, warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            lr_scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        _set_lr_scale(opt, base_lrs, lr_scale)

        kl_w = tcfg.kl_weight_max * min(1.0, step / kl_ramp_steps) if n_teacher > 0 else 0.0
        is_log_step = step in (1, 10, start_step) or step % log_every == 0 or step == total_steps

        batch = _to_device(raw_batch, device)
        opt.zero_grad()
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
            outputs = _forward_packed(
                model,
                batch,
                targets=batch["targets"],
                teacher_logits=batch["teacher_logits"],
                inject_missed_gold_prob=0.5,
            )
            loss, metrics = suzuri_v3_loss(
                outputs,
                batch["targets"],
                batch["cand_mask"],
                mcfg.mrl_dims,
                teacher_valid=batch["teacher_valid"],
                kl_temp=tcfg.kl_temp,
                kl_weight=kl_w,
                hard_margin_weight=hm_weight,
                materialize_metrics=is_log_step,
            )
        if (is_log_step or step % 50 == 0) and not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss detected at step {step}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_params, tcfg.grad_clip)
        opt.step()

        # Foreach EMA 更新（1 カーネルで全パラメータ一括更新）
        decay = min(tcfg.ema_decay, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, [p.detach() for p in model_params], 1.0 - decay)
        train_time_accum += time.perf_counter() - t_step0
        steps_done_this_run += 1

        if is_log_step and metrics is not None:
            t_val0 = time.perf_counter()
            val_ime = evaluate_model_v3(ema_model, val_ime_batches, device, use_bf16)
            val_full = evaluate_model_v3(ema_model, val_full_batches, device, use_bf16)
            val_sec = time.perf_counter() - t_val0
            score = 0.5 * val_ime["s2_mrr"] + 0.5 * val_ime["hard_s2_mrr"]
            if score >= best_score:
                best_score = score
                best_state = copy.deepcopy(ema_model.state_dict())
            train_sps = steps_done_this_run / max(train_time_accum, 1e-6)
            wall_sps = steps_done_this_run / max(time.perf_counter() - t_start, 1e-6)
            eta_sec = (total_steps - step) / max(wall_sps, 1e-6)
            print(
                f"[step {step:05d}/{total_steps}] loss={metrics['loss']:.4f} "
                f"(mrl={metrics['mrl_loss']:.3f} s1kl={metrics['s1_kl_loss']:.3f} "
                f"s2={metrics['stage2_loss']:.3f} "
                f"s2kl={metrics['kl_loss']:.3f}[w={kl_w:.2f},use={metrics['kl_ratio']:.2f}] "
                f"hm={metrics['hard_loss']:.3f} |Δ|={metrics['delta_abs']:.2f}) | "
                f"IME prior={val_ime['prior_top1']:.3f} S1={val_ime['s1_top1']:.3f} "
                f"S2={val_ime['s2_top1']:.3f}/{val_ime['s2_mrr']:.3f} "
                f"HARD(n={int(val_ime['hard_n'])}) S1={val_ime['hard_s1_top1']:.3f} "
                f"S2={val_ime['hard_s2_top1']:.3f}/{val_ime['hard_s2_mrr']:.3f} | "
                f"FULL S2={val_full['s2_top1']:.3f} "
                f"(train={train_sps:.1f} step/s, val={val_sec:.1f}s, ETA {eta_sec / 60:.1f}m)",
                flush=True,
            )

        if step % ckpt_every == 0 and step < total_steps:
            tmp_ckpt = out_path / "checkpoint_latest.pt.tmp"
            torch.save(
                {
                    "step": step,
                    "vocab_fingerprint": tok.fingerprint,
                    "model": model.state_dict(),
                    "ema": ema_model.state_dict(),
                    "best_ema": best_state,
                    "opt": opt.state_dict(),
                    "best_score": best_score,
                },
                tmp_ckpt,
            )
            os.replace(tmp_ckpt, ckpt_file)
            if on_checkpoint is not None:
                on_checkpoint()

    if best_state is not None:
        ema_model.load_state_dict(best_state)
        print(f"Restored best EMA checkpoint (blended_mrr={best_score:.4f})", flush=True)

    if init_probe_emb is not None and probe_kanji_ids:
        final_probe_emb = ema_model.tok_embed.weight.detach()[probe_kanji_ids].float().cpu()
        rel_disp = (final_probe_emb - init_probe_emb).norm(dim=-1) / (
            init_probe_emb.norm(dim=-1) + 1e-6
        )
        final_norms = final_probe_emb.norm(dim=-1)
        print(
            f"[diag] probe kanji tok_embed ('{probe_kanji_chars}'): "
            f"mean_norm={final_norms.mean():.3f}, "
            f"mean_rel_disp={rel_disp.mean():.3f} (min={rel_disp.min():.3f}, max={rel_disp.max():.3f}), "
            f"temp={ema_model.stage1_temperature().item():.2f}, "
            f"freq_scale={ema_model.freq_scale().item():.3f}, "
            f"rank_scale={ema_model.rank_scale().item():.3f}",
            flush=True,
        )

    # 最終全量 val 評価（最大 5,000 件）
    if len(val_examples) > len(val_eval_slice):
        full_ime_ds = RerankDatasetV3(
            val_examples[:5000], tok, mcfg, tcfg, freq_table=freq_table, view_mode="val_ime"
        )
        full_ime_loader = DataLoader(
            full_ime_ds,
            batch_size=64,
            shuffle=False,
            collate_fn=collate_rerank_batch_v3,
            num_workers=min(2, num_workers),
            pin_memory=(device == "cuda"),
        )
        final_val = evaluate_model_v3(ema_model, full_ime_loader, device, use_bf16)
        print(
            f"[FINAL VAL IME n={int(final_val['n'])}] "
            f"prior={final_val['prior_top1']:.4f}/{final_val['prior_mrr']:.4f} -> "
            f"S1={final_val['s1_top1']:.4f}/{final_val['s1_mrr']:.4f} -> "
            f"S2={final_val['s2_top1']:.4f}/{final_val['s2_mrr']:.4f} | "
            f"HARD(n={int(final_val['hard_n'])}) S1={final_val['hard_s1_top1']:.4f} -> "
            f"S2={final_val['hard_s2_top1']:.4f}/{final_val['hard_s2_mrr']:.4f}",
            flush=True,
        )

    run_qualitative_probe_v3(ema_model, tok, skk, mcfg, tcfg, freq_table, device)

    # 世代整合した成果物 3 点 + パリティ参照 JSON + 次世代 Warm-start 用 EMA チェックポイント書き出し
    tok_file = out_path / "tokenizer.sztk"
    model_file = out_path / "model.sznn"
    cache_file = out_path / "dict.szdc"
    parity_file = out_path / "parity_ref.json"
    ema_pt_file = out_path / "model_ema.pt"

    tok.save(tok_file)
    export_model_sznn(ema_model, tok.fingerprint, model_file, quantize_i8=quantize_i8)
    n_cached, n_freq = export_dict_cache_szdc(
        ema_model, tok, skk, cache_file, freq_priors=freq_table, device=device
    )
    export_parity_reference(ema_model, tok, skk, mcfg, tcfg, freq_table, parity_file)
    torch.save({"ema": ema_model.state_dict(), "vocab_fingerprint": tok.fingerprint}, ema_pt_file)

    ckpt_file = out_path / "checkpoint_latest.pt"
    if ckpt_file.exists():
        try:
            ckpt_file.unlink()
        except OSError:
            pass

    print(
        f"Exported artifacts (fp=0x{tok.fingerprint:016x}):\n"
        f"  {model_file} ({model_file.stat().st_size / 1e6:.2f} MB)\n"
        f"  {tok_file} ({tok_file.stat().st_size / 1e3:.1f} KB)\n"
        f"  {cache_file} ({cache_file.stat().st_size / 1e6:.2f} MB, {n_cached:,} vecs, {n_freq:,} freq entries)\n"
        f"  {parity_file}\n"
        f"  {ema_pt_file}",
        flush=True,
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export suzuri-nn v3/v4")
    parser.add_argument("--config", type=str, default="configs/base.toml")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--freq-table", type=str, default=None)
    parser.add_argument("--dict-dir", type=str, required=True)
    parser.add_argument("--extra-dict", action="append", default=[])
    parser.add_argument("--out-dir", type=str, default="artifacts/v3")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--tokenizer-path", type=str, default=None)
    parser.add_argument("--hard-margin-weight", type=float, default=None)
    args = parser.parse_args()
    run_training_v3(
        config_path=args.config,
        out_dir=args.out_dir,
        dataset_path=args.dataset,
        dict_dir=args.dict_dir,
        freq_table_path=args.freq_table,
        extra_dicts=args.extra_dict,
        steps=args.steps,
        quantize_i8=not args.fp32,
        seed=args.seed,
        init_from=args.init_from,
        tokenizer_path=args.tokenizer_path,
        hard_margin_weight=args.hard_margin_weight,
    )


if __name__ == "__main__":
    main()
