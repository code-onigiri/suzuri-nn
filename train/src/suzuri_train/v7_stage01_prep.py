"""suzuri-nn v7: Stage 0 N-gram / 辞書 gaps 補完 / Stage 1 多ソース K2K アノテーション一括生成。

入力:
  - `/artifacts/data_v7/v7_clean_docs_stage1.jsonl` (500k 掃除済み多ソース文書: Web 35% + Edu 25% + Wiki 20% + open2ch 20%)
  - 既存の `merged.utf8.skk` (gaps 差分抽出用)

出力 (`/artifacts/data_v7/`):
  - `v7_ngram_sents.txt`      : Stage 0 `ngram_v7.szng` 構築用の最大 5,000,000 文
  - `v7_k2k_annotated.jsonl`  : Stage 1 学習用の 320k train + 10k val (30% 隣接文連結による長文強化＋25% 無文脈混合)
  - `SKK-JISYO.v7-extra`      : 既存 SKK 辞書に欠けている現代語・複合語・口語 gaps (出現回数 >= 12, 上位 15,000 語)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any

from .annotate_k2k_readings import _has_kanji, _kata_to_hira, arabic_to_natural_hira

_TOK = None
_RE_SENT_SPLIT = re.compile(r"(?<=[。！？\n])")
_RE_PURE_HIRA = re.compile(r"^[\u3041-\u3096ー]+$")
_RE_HAS_KANJI_OR_KATA = re.compile(r"[\u4e00-\u9fff\u30a1-\u30f6]")
_RE_BAD_SURF = re.compile(r"[\s0-9A-Za-z０-９Ａ-Ｚａ-ｚ!-/:-@\[-`{-~。、！？「」『』（）・…]")


def _init_sudachi():
    global _TOK
    from sudachipy import dictionary

    _TOK = dictionary.Dictionary().tokenizer()


def _annotate_and_mine_batch(
    items: list[tuple[str, str, str]],
) -> tuple[list[str], dict[tuple[str, str], int], dict[str, int]]:
    """items = [(split, left, surface), ...] を SudachiPy Mode C で読み付与しつつ語彙 gaps 候補を集計。"""
    from sudachipy import tokenizer

    mode = tokenizer.Tokenizer.SplitMode.C
    out_lines: list[str] = []
    word_counts: dict[tuple[str, str], int] = defaultdict(int)
    stats = {"total": 0, "kept": 0, "drop_oov_kanji": 0, "drop_num": 0, "drop_bad_read": 0, "drop_len": 0}

    for split, left, surf in items:
        stats["total"] += 1
        ms = list(_TOK.tokenize(surf, mode))
        if not ms:
            stats["drop_bad_read"] += 1
            continue

        tokens_info = []
        bad = False
        for m in ms:
            msurf = m.surface()
            mread = m.reading_form()
            is_oov = m.is_oov()
            if is_oov and _has_kanji(msurf):
                stats["drop_oov_kanji"] += 1
                bad = True
                break
            tokens_info.append((msurf, mread, is_oov))
        if bad:
            continue

        hira_parts: list[str] = []
        n_m = len(tokens_info)
        for idx, (msurf, mread, is_oov) in enumerate(tokens_info):
            if msurf.isascii() and msurf.isdigit():
                next_first = ""
                if idx + 1 < n_m:
                    nr = _kata_to_hira(tokens_info[idx + 1][1])
                    if nr:
                        next_first = nr[0]
                nat = arabic_to_natural_hira(msurf, next_first)
                if nat is None:
                    stats["drop_num"] += 1
                    bad = True
                    break
                hira_parts.append(nat)
            elif not mread or mread == "*":
                if _has_kanji(msurf):
                    stats["drop_bad_read"] += 1
                    bad = True
                    break
                hira_parts.append(_kata_to_hira(msurf))
            else:
                h = _kata_to_hira(mread)
                if _has_kanji(h):
                    stats["drop_bad_read"] += 1
                    bad = True
                    break
                hira_parts.append(h)

                # gaps 候補収集: 既知の漢字/カタカナ語 (2..10字) で読みが純ひらがな
                if (
                    not is_oov
                    and 2 <= len(msurf) <= 10
                    and 2 <= len(h) <= 16
                    and _RE_PURE_HIRA.match(h)
                    and _RE_HAS_KANJI_OR_KATA.search(msurf)
                    and not _RE_BAD_SURF.search(msurf)
                    and msurf != h
                ):
                    word_counts[(h, msurf)] += 1
        if bad:
            continue

        reading_hira = "".join(hira_parts)
        if not (5 <= len(reading_hira) <= 122):
            stats["drop_len"] += 1
            continue
        if any(ch.isascii() and ch.isalpha() for ch in reading_hira):
            stats["drop_bad_read"] += 1
            continue

        out_lines.append(
            json.dumps(
                {"split": split, "left": left, "surface": surf, "reading": reading_hira},
                ensure_ascii=False,
            )
        )
        stats["kept"] += 1

    return out_lines, dict(word_counts), stats


def _load_existing_skk_pairs(skk_path: Path) -> set[tuple[str, str]]:
    existing: set[tuple[str, str]] = set()
    if not skk_path.exists():
        return existing
    with open(skk_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line or line.startswith(";") or " /" not in line:
                continue
            k, rest = line.split(" ", 1)
            # 送りなし見出しのみ厳密照合
            if not _RE_PURE_HIRA.match(k):
                continue
            for cand in rest.strip().strip("/").split("/"):
                surf = cand.split(";", 1)[0]
                if surf:
                    existing.add((k, surf))
    return existing


def _is_val_sent(s: str) -> bool:
    h = hashlib.blake2b(s[:128].encode("utf-8", errors="ignore"), digest_size=8).digest()
    return (int.from_bytes(h, "little") % 35) == 0


def prepare_v7_stage01_assets(
    stage1_docs_jsonl: str | Path,
    base_skk_path: str | Path,
    out_dir: str | Path,
    target_ngram_sents: int = 4_500_000,
    target_k2k_raw: int = 460_000,
    max_k2k_train: int = 320_000,
    max_k2k_val: int = 10_000,
    concat_prob: float = 0.30,
    no_ctx_prob: float = 0.25,
    min_gap_count: int = 12,
    max_gap_entries: int = 15_000,
    num_workers: int = 16,
    seed: int = 2027,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ngram_txt = out_dir / "v7_ngram_sents.txt"
    k2k_jsonl = out_dir / "v7_k2k_annotated.jsonl"
    extra_skk = out_dir / "SKK-JISYO.v7-extra"

    rng = random.Random(seed)
    k2k_candidates: list[tuple[str, str, str]] = []
    ngram_written = 0
    docs_read = 0

    with (
        open(stage1_docs_jsonl, "r", encoding="utf-8") as fin,
        open(ngram_txt, "w", encoding="utf-8") as f_ng,
    ):
        for raw in fin:
            if not raw.strip():
                continue
            docs_read += 1
            obj = json.loads(raw)
            txt = obj.get("text", "")
            if not txt:
                continue
            sents = [s.strip() for s in _RE_SENT_SPLIT.split(txt) if s.strip()]
            # 1. N-gram 用 clean 文書ダンプ
            if ngram_written < target_ngram_sents:
                for s in sents:
                    if 4 <= len(s) <= 160:
                        f_ng.write(s + "\n")
                        ngram_written += 1
                        if ngram_written >= target_ngram_sents:
                            break

            # 2. Stage 1 K2K サンプル候補抽出（30% 隣接文連結 + 25% 無文脈混合）
            if len(k2k_candidates) < target_k2k_raw and sents:
                # 1 文書から最大 2 サンプル抽出（出典多様性を最大化）
                n_s = len(sents)
                idxs = rng.sample(range(n_s), min(2, n_s))
                for idx in idxs:
                    surf = sents[idx]
                    # 30% の確率で次文を連結し長文耐性を強化
                    if idx + 1 < n_s and rng.random() < concat_prob:
                        comb = surf + sents[idx + 1]
                        if len(comb) <= 85:
                            surf = comb
                    if not (6 <= len(surf) <= 85):
                        continue
                    # 過度に英字が多い文は除外
                    ascii_alpha = sum(1 for c in surf if c.isascii() and c.isalpha())
                    if ascii_alpha > 0:
                        continue
                    if idx > 0 and rng.random() >= no_ctx_prob:
                        left = sents[idx - 1][-60:]
                    else:
                        left = ""
                    split = "val" if _is_val_sent(surf) else "train"
                    k2k_candidates.append((split, left, surf))
                    if len(k2k_candidates) >= target_k2k_raw:
                        break

    print(
        f"[v7-s01] Extracted ngram_sents={ngram_written:,}, k2k_raw={len(k2k_candidates):,} "
        f"from {docs_read:,} docs in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # 3. SudachiPy 16並列アノテーション + gaps 収集
    t1 = time.perf_counter()
    batch_size = 2000
    batches = [k2k_candidates[i : i + batch_size] for i in range(0, len(k2k_candidates), batch_size)]
    agg_stats: dict[str, int] = defaultdict(int)
    gap_counter: Counter[tuple[str, str]] = Counter()
    tr_kept = 0
    va_kept = 0

    with (
        ProcessPoolExecutor(max_workers=num_workers, initializer=_init_sudachi) as ex,
        open(k2k_jsonl, "w", encoding="utf-8") as fk,
    ):
        for out_lines, w_cnt, st in ex.map(_annotate_and_mine_batch, batches):
            for k, v in st.items():
                agg_stats[k] += v
            for pair, cnt in w_cnt.items():
                gap_counter[pair] += cnt
            for ln in out_lines:
                is_va = '"split": "val"' in ln[:32]
                if is_va:
                    if va_kept < max_k2k_val:
                        fk.write(ln + "\n")
                        va_kept += 1
                else:
                    if tr_kept < max_k2k_train:
                        fk.write(ln + "\n")
                        tr_kept += 1

    print(
        f"[v7-s01] Sudachi annotated train={tr_kept:,}, val={va_kept:,} "
        f"(raw stats={dict(agg_stats)}) in {time.perf_counter()-t1:.1f}s",
        flush=True,
    )

    # 4. 既存 SKK との差分から高頻度 gaps を抽出して SKK-JISYO.v7-extra 出力
    existing = _load_existing_skk_pairs(Path(base_skk_path))
    by_read: dict[str, list[tuple[int, str]]] = defaultdict(list)
    n_gaps = 0
    for (read_h, surf), cnt in gap_counter.most_common():
        if cnt < min_gap_count:
            break
        if (read_h, surf) in existing:
            continue
        by_read[read_h].append((cnt, surf))
        n_gaps += 1
        if n_gaps >= max_gap_entries:
            break

    with open(extra_skk, "w", encoding="utf-8") as fe:
        fe.write(";; okuri-ari entries.\n")
        fe.write(";; okuri-nasi entries.\n")
        for read_h in sorted(by_read.keys()):
            cands = [s for _, s in sorted(by_read[read_h], key=lambda x: -x[0])[:6]]
            fe.write(f"{read_h} /{'/'.join(cands)}/\n")

    summary = {
        "docs_read": docs_read,
        "ngram_sents": ngram_written,
        "k2k_train": tr_kept,
        "k2k_val": va_kept,
        "gap_pairs": n_gaps,
        "gap_readings": len(by_read),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    with open(out_dir / "v7_stage01_prep_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[v7-s01 DONE] {summary}", flush=True)
    return summary
