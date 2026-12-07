"""Hugging Face 日本語コーパス (`fineweb-2-edu-japanese` 60% + `wikimedia/wikipedia` 30% +
`aozorabunko-clean` 新字新仮名 10%) を使った `suzuri-nn` v3 学習データ＆頻度テーブル生成。

v3 の改善点:
- 全生成候補（最大 48 件）をそのまま保持し、Stage 1 オンライン Top-16 選別の分布を推論と一致させる
- 文書単位 `doc_id` ハッシュ分割を Pass 1 時点で確定し、コーパス条件付き頻度 `freq_table.json` を
  train 文書のみから集計（val への頻度リーク 0%）
- `freq_prior` は `SZDC0003` と同一の 1-byte (`round(val * 255) / 255`) 精度に揃え、
  未観測語には Rust 推論と同じ `rank_prior * 0.25` バックオフを適用
- train のみ 30% 自然分布 + 70% 難易度重み付け (`1 - p_freq`) ＆ (reading, surface) 上限 2,000 件で
  難変換例を厚くしつつ、val は完全な自然分布を保持
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re

from .candidate_gen import (
    GeneratedCandidate,
    generate_candidates,
    is_cjk_ideograph,
)
from .fetch_dicts import load_merged_skk_dicts
from .skk_dict import SkkDictionary
from .wiki_dict import katakana_to_hiragana

_ATTACH_AUX_SURFACES = {
    "た",
    "て",
    "だ",
    "で",
    "ない",
    "ます",
    "かった",
    "くて",
    "くない",
    "たり",
    "たら",
}

_ARCHAIC_MARKERS = ("ゐ", "ゑ", "ヰ", "ヱ", "候ふ", "給ふ", "けり。", "べし。", "なり。")
_LOG1P_100 = math.log1p(100.0)


def compute_freq_prior_u8(cnt: int, total: int) -> float:
    """コーパス条件付き頻度から `[0, 1]` の滑らかな `freq_prior` を算出（u8 量子化済み）。"""
    p = (cnt + 0.2) / (total + 2.0)
    raw = math.log1p(100.0 * p) / _LOG1P_100
    clamped = max(0.0, min(1.0, raw))
    return round(clamped * 255.0) / 255.0


def load_freq_table(path: str | Path) -> dict[tuple[str, str], float]:
    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, float] = json.load(f)
    out: dict[tuple[str, str], float] = {}
    for k, v in raw.items():
        if "\t" in k:
            r, s = k.split("\t", 1)
            out[(r, s)] = float(v)
    return out


def save_freq_table(path: str | Path, table: dict[tuple[str, str], float]) -> None:
    serializable = {f"{r}\t{s}": round(v, 5) for (r, s), v in table.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False)


def _is_val_doc(doc_id: int, val_percent: int = 6) -> bool:
    return (((doc_id * 2654435761) & 0xFFFFFFFF) % 100) < val_percent


def _is_modern_aozora(row: dict) -> bool:
    """青空文庫から現代仮名遣い（新字新仮名）のみを厳密に抽出する。"""
    meta = row.get("meta")
    if isinstance(meta, dict):
        orth = meta.get("文字遣い種別") or meta.get("orthography")
        if orth is not None:
            return str(orth) == "新字新仮名"
    orth_top = row.get("文字遣い種別")
    if orth_top is not None:
        return str(orth_top) == "新字新仮名"
    text = row.get("text", "")[:1200]
    if not text:
        return False
    return not any(m in text for m in _ARCHAIC_MARKERS)


@dataclass
class RawSampleRecord:
    doc_id: int
    split: str
    local_left: str
    local_right: str
    global_chunks: list[str]
    reading: str
    candidates: list[list]  # [surface, okuri, kind, annotation, rank_prior]
    target: int
    target_kind: int
    domain: str


def split_global_chunks(text: str, max_chars: int = 4000, chunk_chars: int = 64) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[-max_chars:]
    return [
        cleaned[i : i + chunk_chars]
        for i in range(0, len(cleaned), chunk_chars)
        if cleaned[i : i + chunk_chars]
    ]


class SurfaceReverseIndex:
    """SudachiPy 未導入時のフォールバック用逆引き。"""

    def __init__(self, skk: SkkDictionary, max_len: int = 12) -> None:
        self.skk = skk
        self.max_len = max_len
        self.surface_to_readings: dict[str, list[str]] = {}
        for reading, cands in skk.okuri_nasi.items():
            for c in cands:
                if 1 <= len(c.surface) <= max_len and any(is_cjk_ideograph(ch) for ch in c.surface):
                    lst = self.surface_to_readings.setdefault(c.surface, [])
                    if reading not in lst:
                        lst.append(reading)
        _okuri_map = {
            "k": ("く", "いた", "いて", "き"),
            "g": ("ぐ", "いだ", "いで"),
            "s": ("す", "した", "して"),
            "t": ("つ", "った", "って"),
            "r": ("る", "った", "って"),
            "m": ("む", "んだ", "んで"),
            "w": ("う", "った", "って"),
            "i": ("い", "く", "かった"),
        }
        for skk_key, cands in skk.okuri_ari.items():
            if len(skk_key) < 2:
                continue
            stem_r, head = skk_key[:-1], skk_key[-1]
            for ok in _okuri_map.get(head, ()):
                full_r = f"{stem_r}{ok}"
                for c in cands[:8]:
                    if any(is_cjk_ideograph(ch) for ch in c.surface):
                        surf = f"{c.surface}{ok}"
                        if len(surf) <= max_len:
                            lst = self.surface_to_readings.setdefault(surf, [])
                            if full_r not in lst:
                                lst.append(full_r)


def _try_load_sudachi(require_sudachi: bool = False):
    try:
        from sudachipy import dictionary, tokenizer as sudachi_tok

        tok = dictionary.Dictionary().create()
        return tok, sudachi_tok.Tokenizer.SplitMode.B
    except Exception as exc:
        if require_sudachi:
            raise RuntimeError(f"SudachiPy is required but failed to initialize: {exc}") from exc
        return None, None


def extract_hits_and_samples(
    doc_id: int,
    split: str,
    text: str,
    skk: SkkDictionary,
    rev_index: SurfaceReverseIndex | None,
    domain: str,
    rng: random.Random,
    max_samples_per_doc: int = 8,
    max_candidates: int = 48,
    sudachi_pair=None,
    cand_cache: dict[str, list[GeneratedCandidate]] | None = None,
) -> tuple[list[tuple[str, str]], list[RawSampleRecord]]:
    """1 ドキュメントから (全出現 (reading, surface) ペア, 抽出サンプル列) を返す。"""
    if len(text) < 20:
        return [], []

    clipped = text[:4500]
    hits: list[tuple[int, int, str, str]] = []

    if sudachi_pair is not None and sudachi_pair[0] is not None:
        tok, mode = sudachi_pair
        morphemes = list(tok.tokenize(clipped, mode))
        i = 0
        while i < len(morphemes):
            m = morphemes[i]
            surf = m.surface()
            pos0 = m.part_of_speech()[0] if m.part_of_speech() else ""
            combined = False
            if (
                i + 1 < len(morphemes)
                and pos0 in ("動詞", "形容詞")
                and any(is_cjk_ideograph(ch) for ch in surf)
            ):
                nxt = morphemes[i + 1]
                if nxt.surface() in _ATTACH_AUX_SURFACES:
                    r1 = m.reading_form()
                    r2 = nxt.reading_form()
                    if r1 and r2:
                        comb_surf = surf + nxt.surface()
                        comb_read = katakana_to_hiragana(r1 + r2)
                        hits.append((m.begin(), nxt.end(), comb_surf, comb_read))
                        combined = True
                        i += 2
                        continue
            if not combined and any(is_cjk_ideograph(ch) for ch in surf):
                r = m.reading_form()
                if r:
                    reading = katakana_to_hiragana(r)
                    hits.append((m.begin(), m.end(), surf, reading))
            i += 1
    elif rev_index is not None:
        pos = 0
        n = len(clipped)
        while pos < n:
            matched = None
            upper = min(rev_index.max_len, n - pos)
            for span in range(upper, 0, -1):
                sub = clipped[pos : pos + span]
                readings = rev_index.surface_to_readings.get(sub)
                if readings:
                    matched = (pos, pos + span, sub, rng.choice(readings))
                    break
            if matched is not None:
                hits.append(matched)
                pos = matched[1]
            else:
                pos += 1

    if not hits:
        return [], []

    all_pairs = [(reading, surface) for _, _, surface, reading in hits]

    rng.shuffle(hits)
    records: list[RawSampleRecord] = []
    seen_spans: set[tuple[int, int]] = set()
    if cand_cache is None:
        cand_cache = {}

    for start, end, surface, reading in hits:
        if len(records) >= max_samples_per_doc:
            break
        if (start, end) in seen_spans:
            continue
        all_cands = cand_cache.get(reading)
        if all_cands is None:
            all_cands = generate_candidates(skk, reading, max_candidates=max_candidates)
            if len(cand_cache) < 200_000:
                cand_cache[reading] = all_cands
        if len(all_cands) < 2:
            continue

        target_idx = next((i for i, c in enumerate(all_cands) if c.surface == surface), None)
        if target_idx is None:
            continue

        seen_spans.add((start, end))
        local_left = clipped[max(0, start - 200) : start]
        local_right = clipped[end : min(len(clipped), end + 48)]
        doc_without_span = (
            clipped[max(0, start - 2000) : start]
            + " "
            + clipped[end : min(len(clipped), end + 2000)]
        )
        # 50% の確率で同一表記の他出現もマスクし、広域からの単純コピー暗記を防止
        if len(surface) >= 2 and rng.random() < 0.5:
            doc_without_span = doc_without_span.replace(surface, " ")
        global_chunks = split_global_chunks(doc_without_span, max_chars=4000, chunk_chars=64)

        cands_compact = [
            [c.surface, c.okuri, c.kind, c.annotation, round(c.prior_score, 4)]
            for c in all_cands
        ]
        records.append(
            RawSampleRecord(
                doc_id=doc_id,
                split=split,
                local_left=local_left,
                local_right=local_right,
                global_chunks=global_chunks,
                reading=reading,
                candidates=cands_compact,
                target=target_idx,
                target_kind=all_cands[target_idx].kind,
                domain=domain,
            )
        )
    return all_pairs, records


def build_hf_dataset_v3(
    dict_dir: str | Path,
    out_jsonl: str | Path,
    freq_table_out: str | Path | None = None,
    extra_dicts: list[str | Path] | None = None,
    max_samples: int = 180_000,
    max_candidates: int = 32,
    edu_ratio: float = 0.60,
    wiki_ratio: float = 0.30,
    aozora_ratio: float = 0.10,
    max_per_pair: int | None = None,
    seed: int = 42,
    require_sudachi: bool = True,
) -> tuple[int, Path]:
    """v3 データセット（JSONL）と leak-free コーパス条件付き頻度テーブル（JSON）を生成する。"""
    from datasets import load_dataset

    skk = load_merged_skk_dicts(dict_dir, extra_paths=extra_dicts)
    sudachi_pair = _try_load_sudachi(require_sudachi=require_sudachi)
    rev_index = None if sudachi_pair[0] is not None else SurfaceReverseIndex(skk)
    print(
        f"[dataset_v3] analyzer={'SudachiPy(SplitMode.B)' if sudachi_pair[0] else 'Fallback'}, "
        f"target_samples={max_samples:,}, max_cands={max_candidates}",
        flush=True,
    )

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
            print(f"[dataset_v3] WARN: failed to load aozorabunko-clean ({exc}), continuing without it", flush=True)
            ds_aozora = None

    rng = random.Random(seed)
    out_file = Path(out_jsonl)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    freq_file = (
        Path(freq_table_out)
        if freq_table_out is not None
        else out_file.with_name(f"{out_file.stem}_freq.json")
    )
    raw_file = out_file.with_suffix(".raw.jsonl")

    val_target = min(15_000, max(400, int(max_samples * 0.05)))
    train_target = max(1, max_samples - val_target)
    raw_train_target = int(train_target * 1.75) + 500
    pair_cap = max_per_pair if max_per_pair is not None else min(2000, max(50, max_samples // 125))

    # --- Pass 1: ストリーミング抽出 + train 文書のみの頻度集計 ---
    pair_counts: Counter[tuple[str, str]] = Counter()
    reading_totals: Counter[str] = Counter()
    cand_cache: dict[str, list[GeneratedCandidate]] = {}

    raw_train = 0
    raw_val = 0
    doc_id = 0
    edu_done = False
    wiki_done = False
    aozora_done = ds_aozora is None
    aozora_skipped_archaic = 0

    with open(raw_file, "w", encoding="utf-8") as rf:
        while (raw_train < raw_train_target or raw_val < val_target) and not (
            edu_done and wiki_done and aozora_done
        ):
            # ソース選択（枯渇分を自動再配分）
            avail: list[tuple[str, float]] = []
            if not edu_done:
                avail.append(("fineweb_edu_ja", edu_ratio))
            if not wiki_done:
                avail.append(("wikipedia_ja", wiki_ratio))
            if not aozora_done:
                avail.append(("aozora_modern", aozora_ratio))
            total_w = sum(w for _, w in avail)
            u = rng.random() * total_w
            acc = 0.0
            domain = avail[-1][0]
            for d_name, w in avail:
                acc += w
                if u <= acc:
                    domain = d_name
                    break

            try:
                if domain == "fineweb_edu_ja":
                    row = next(ds_edu)
                elif domain == "wikipedia_ja":
                    row = next(ds_wiki)
                else:
                    row = next(ds_aozora)  # type: ignore[arg-type]
            except StopIteration:
                if domain == "fineweb_edu_ja":
                    edu_done = True
                elif domain == "wikipedia_ja":
                    wiki_done = True
                else:
                    aozora_done = True
                continue

            if domain == "aozora_modern" and not _is_modern_aozora(row):
                aozora_skipped_archaic += 1
                continue

            doc_id += 1
            split = "val" if _is_val_doc(doc_id) else "train"
            if split == "val" and raw_val >= val_target:
                continue
            if split == "train" and raw_train >= raw_train_target:
                continue

            text = row.get("text", "")
            all_pairs, recs = extract_hits_and_samples(
                doc_id=doc_id,
                split=split,
                text=text,
                skk=skk,
                rev_index=rev_index,
                domain=domain,
                rng=rng,
                max_samples_per_doc=8,
                max_candidates=max_candidates,
                sudachi_pair=sudachi_pair,
                cand_cache=cand_cache,
            )

            # train 文書からのみ条件付き頻度をカウント（val リーク 0%）
            if split == "train":
                for r, s in all_pairs:
                    pair_counts[(r, s)] += 1
                    reading_totals[r] += 1

            for rec in recs:
                if rec.split == "val":
                    if raw_val >= val_target:
                        break
                    raw_val += 1
                else:
                    if raw_train >= raw_train_target:
                        break
                    raw_train += 1
                rf.write(
                    json.dumps(
                        {
                            "doc_id": rec.doc_id,
                            "split": rec.split,
                            "local_left": rec.local_left,
                            "local_right": rec.local_right,
                            "global": rec.global_chunks,
                            "reading": rec.reading,
                            "cands": rec.candidates,
                            "target": rec.target,
                            "target_kind": rec.target_kind,
                            "domain": rec.domain,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            if (raw_train + raw_val) % 40_000 == 0 and (raw_train + raw_val) > 0:
                print(
                    f"[dataset_v3 pass1] raw_train={raw_train:,}/{raw_train_target:,} "
                    f"raw_val={raw_val:,}/{val_target:,} docs={doc_id:,} "
                    f"freq_pairs={len(pair_counts):,} aozora_archaic_skip={aozora_skipped_archaic:,}",
                    flush=True,
                )

    # --- 頻度テーブル確定 ---
    freq_table: dict[tuple[str, str], float] = {}
    raw_cond_p: dict[tuple[str, str], float] = {}
    for (r, s), cnt in pair_counts.items():
        tot = reading_totals[r]
        if cnt >= 2 and tot >= 3:
            freq_table[(r, s)] = compute_freq_prior_u8(cnt, tot)
            raw_cond_p[(r, s)] = cnt / tot
    save_freq_table(freq_file, freq_table)
    print(
        f"[dataset_v3] saved freq_table: {len(freq_table):,} entries -> {freq_file}",
        flush=True,
    )

    # --- Pass 2: 30% 自然 / 70% 難易度重み付けサンプリング + freq_prior 付与 ---
    written_train = 0
    written_val = 0
    pair_written: Counter[tuple[str, str]] = Counter()
    domain_counts: Counter[str] = Counter()
    kind_counts: Counter[int] = Counter()
    val_rank_top1 = 0
    val_rank_mrr = 0.0
    val_freq_top1 = 0
    val_freq_mrr = 0.0
    overflow_lines: list[str] = []

    def _enrich_and_serialize(obj: dict) -> str:
        reading = obj["reading"]
        cands_out = []
        for c in obj["cands"]:
            surf, ok, kind, ann, rank_p = c[0], c[1], c[2], c[3], float(c[4])
            fp = freq_table.get((reading, surf), round(rank_p * 0.25, 5))
            cands_out.append([surf, ok, kind, ann, rank_p, fp])
        out_obj = {
            "doc_id": obj["doc_id"],
            "split": obj["split"],
            "local_left": obj["local_left"],
            "local_right": obj["local_right"],
            "global": obj["global"],
            "reading": reading,
            "cands": cands_out,
            "target": obj["target"],
            "domain": obj["domain"],
        }
        return json.dumps(out_obj, ensure_ascii=False)

    with open(raw_file, "r", encoding="utf-8") as rf, open(out_file, "w", encoding="utf-8") as wf:
        for line in rf:
            obj = json.loads(line)
            split = obj["split"]
            reading = obj["reading"]
            target_idx = int(obj["target"])
            gold_surf = obj["cands"][target_idx][0]

            if split == "val":
                if written_val >= val_target:
                    continue
                enriched_str = _enrich_and_serialize(obj)
                enriched = json.loads(enriched_str)
                # val ベースライン集計（rank_prior のみ vs freq_prior + 0.25*rank_prior）
                cands = enriched["cands"]
                ord_r = sorted(range(len(cands)), key=lambda i: -cands[i][4])
                rr = ord_r.index(target_idx) + 1
                if rr == 1:
                    val_rank_top1 += 1
                val_rank_mrr += 1.0 / rr

                ord_f = sorted(range(len(cands)), key=lambda i: -(cands[i][5] + 0.25 * cands[i][4]))
                rf_rank = ord_f.index(target_idx) + 1
                if rf_rank == 1:
                    val_freq_top1 += 1
                val_freq_mrr += 1.0 / rf_rank

                wf.write(enriched_str + "\n")
                written_val += 1
                domain_counts[obj["domain"]] += 1
                kind_counts[int(obj["target_kind"])] += 1
            else:
                if written_train >= train_target:
                    continue
                key = (reading, gold_surf)
                if pair_written[key] >= pair_cap:
                    continue
                p_freq = raw_cond_p.get(key, 0.0)
                # 30% 自然 + 70% 難易度重み付け（低頻度/難変換ほど優先的に残す）
                accept_prob = 0.30 + 0.70 * max(0.10, 1.0 - p_freq)
                if rng.random() <= accept_prob:
                    wf.write(_enrich_and_serialize(obj) + "\n")
                    written_train += 1
                    pair_written[key] += 1
                    domain_counts[obj["domain"]] += 1
                    kind_counts[int(obj["target_kind"])] += 1
                elif len(overflow_lines) < 50_000:
                    overflow_lines.append(line)

        # 万一 train_target に少し届かなかった場合のみ overflow から補充
        if written_train < train_target and overflow_lines:
            rng.shuffle(overflow_lines)
            for line in overflow_lines:
                if written_train >= train_target:
                    break
                obj = json.loads(line)
                key = (obj["reading"], obj["cands"][int(obj["target"])][0])
                if pair_written[key] >= pair_cap:
                    continue
                wf.write(_enrich_and_serialize(obj) + "\n")
                written_train += 1
                pair_written[key] += 1
                domain_counts[obj["domain"]] += 1
                kind_counts[int(obj["target_kind"])] += 1

    try:
        raw_file.unlink()
    except OSError:
        pass

    total_written = written_train + written_val
    v_denom = max(1, written_val)
    print(
        f"[dataset_v3] finished: total={total_written:,} (train={written_train:,}, val={written_val:,}) -> {out_file}\n"
        f"  domains: {dict(domain_counts)}\n"
        f"  kinds (0=Word,1=SingleKanji,2=OkuriAri,3=Proper): {dict(kind_counts)}\n"
        f"  val rank_prior baseline: top1={val_rank_top1 / v_denom:.4f}, mrr={val_rank_mrr / v_denom:.4f}\n"
        f"  val freq_prior baseline: top1={val_freq_top1 / v_denom:.4f}, mrr={val_freq_mrr / v_denom:.4f}",
        flush=True,
    )
    return total_written, freq_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Build suzuri-nn v3 reranking dataset JSONL + freq_table")
    parser.add_argument("--dict-dir", type=str, default="data/skk_dicts")
    parser.add_argument("--extra-dict", action="append", default=[])
    parser.add_argument("--out", type=str, default="data/train_v3.jsonl")
    parser.add_argument("--freq-out", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=250_000)
    parser.add_argument("--max-candidates", type=int, default=48)
    args = parser.parse_args()
    build_hf_dataset_v3(
        dict_dir=args.dict_dir,
        out_jsonl=args.out,
        freq_table_out=args.freq_out,
        extra_dicts=args.extra_dict,
        max_samples=args.max_samples,
        max_candidates=args.max_candidates,
    )


if __name__ == "__main__":
    main()
