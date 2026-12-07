"""suzuri-nn v7: 2,000M トークン高品質多ソース日本語コーパス生成パイプライン。

出力（`/artifacts/data_v7/`）:
1. `clm_train_v7_stable_1700m.bin`   : WSD Stable 期用 1,700M tok (uint16, 3.4 GB)
   - FineWeb-2 jpn_Jpan 40% + FineWeb-2-Edu (small_tokens_cleaned/sample_10BT) 22%
   - Wikipedia ja 20% + 厳格掃除済み open2ch 18%
2. `clm_train_v7_cooldown_300m.bin`  : WSD Cooldown (Annealing) 期用 高純度 300M tok (uint16, 600 MB)
   - FineWeb-2-Edu (small_tokens_cleaned) 40% + 厳格選別 FineWeb-2 35%
   - Wikipedia ja 15% + クリーン対話/Q&A (llm-jp-instructions + izumi-lab) 10%
3. `clm_val_v7_2m.bin`               : 全ソース均等・文書非重複検証用 2M tok (uint16)
4. `v7_holdout_1000.jsonl`           : 未見評価用 1,000 文（出典タグ付き）
5. `v7_clean_docs_stage1.jsonl`      : Stage 0 N-gram 刷新・辞書 gaps 抽出・Stage 1 学習用の
                                       掃除済み多ソース日本語文書 400,000 件
"""

from __future__ import annotations

import hashlib
import json
from multiprocessing import Pool
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Iterator

import numpy as np

from .clm import _doc_is_val_hash, _encode_doc_batch, _init_tok_worker

# --- IME 特化テキスト掃除正規表現（shuntelligence clean_open2ch.py 準拠＋Web 向け強化） ---
_RE_ANCHOR = re.compile(r">>\d+(?:-\d+)?")
_RE_URL = re.compile(r"https?://\S+|www\.\S+")
_RE_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_RE_W_RUN = re.compile(r"[wWｗＷ]{2,}")
_RE_LONG_RUN = re.compile(r"(.)\1{4,}")
_RE_KAOMOJI = re.compile(r"[（(][^()（）\u4e00-\u9fff\u3040-\u30ff]{2,18}[)）]")
_RE_EMOJI = re.compile(
    "[\U0001f300-\U0001faff\u2600-\u27bf\u25a0-\u25ff\u2500-\u257f]+",
    flags=re.UNICODE,
)
_RE_JP_OR_ALNUM = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff0-9A-Za-z０-９Ａ-Ｚａ-ｚ]")
_RE_SPAM_UNIT = re.compile(r"(.{2,6})\1{4,}")
_RE_NORM_DEDUP = re.compile(r"[\s。、．，,.！？!?「」『』（）()ｗwWＷ…・ー〜～0-9０-９]")
_RE_BOILERPLATE = re.compile(
    r"(?:Copyright|All Rights Reserved|プライバシーポリシー|特定商取引法|お問い合わせフォーム|"
    r"Cookieを使用|サイトマップ|ログイン|新規会員登録|カートに入れる|シェアする|ツイートする|"
    r"関連記事はこちら|スポンサーリンク|PR記事|無断転載を禁じます|"
    r"0120-\d|0800-\d|フリーダイヤル|資料請求|お気軽にお問い合わせ|無料相談|受付時間)"
)
_RE_TOXIC_HARD = re.compile(
    r"(?:死ね|殺すぞ|キチガイ|ガイジ|池沼|チョン|シナ人|部落民|障害者死|自殺しろ|レイプ)"
)
_RE_MILD_PROFANITY = re.compile(r"(?:ゴミクズ|カス野郎|クソ雑魚|ボケナス|アホくさ)")


def _script_ratios(txt: str) -> tuple[float, float, float]:
    """(jp_ratio, hira_ratio, kanji_ratio) を先頭 800 文字で高速計算。"""
    s = txt[:800]
    n = len(s)
    if n == 0:
        return 0.0, 0.0, 0.0
    jp = hira = kanji = 0
    for ch in s:
        o = ord(ch)
        if 0x3041 <= o <= 0x309F:
            jp += 1
            hira += 1
        elif 0x30A1 <= o <= 0x30FF or ch in "ー、。「」！？（）":
            jp += 1
        elif 0x4E00 <= o <= 0x9FFF or ch == "々":
            jp += 1
            kanji += 1
    inv = 1.0 / n
    return jp * inv, hira * inv, kanji * inv


def clean_jp_web_text(txt: str, strict: bool = False) -> str | None:
    """FineWeb-2 / Edu / Wikipedia 向けの IME 高品質テキスト掃除。"""
    if not txt or len(txt) < (80 if strict else 50):
        return None
    if _RE_TOXIC_HARD.search(txt):
        return None
    txt = _RE_URL.sub("", txt)
    txt = _RE_EMAIL.sub("", txt)
    txt = _RE_EMOJI.sub("", txt)
    txt = _RE_LONG_RUN.sub(lambda m: m.group(1) * 3, txt)

    lines: list[str] = []
    for raw_ln in txt.split("\n"):
        ln = raw_ln.strip(" \t\u3000")
        if not ln or ln.strip("`~*-_=|") == "":
            continue
        if _RE_BOILERPLATE.search(ln):
            continue
        if len(ln) >= 6 and len(_RE_JP_OR_ALNUM.findall(ln)) < len(ln) * 0.55:
            continue
        if _RE_SPAM_UNIT.search(ln):
            continue
        lines.append(ln)
    if not lines:
        return None
    out = "\n".join(lines)[:12000]
    if len(out) < (80 if strict else 50):
        return None

    jp_r, hira_r, kanji_r = _script_ratios(out)
    min_jp = 0.62 if strict else 0.45
    min_kanji = 0.12 if strict else 0.07
    if jp_r < min_jp or hira_r > 0.84 or kanji_r < min_kanji or kanji_r > 0.72:
        return None
    if strict and ("。" not in out and "、" not in out and "？" not in out):
        return None
    return out


def clean_open2ch_dialogue(turns: Any, rng: random.Random) -> str | None:
    """`p1atdev/open2ch` 対話を IME 口語学習向けに厳格クリーニング。"""
    if not turns:
        return None
    if isinstance(turns, dict):
        raw_contents = turns.get("content") or []
    elif isinstance(turns, list):
        raw_contents = [t.get("content", "") if isinstance(t, dict) else str(t) for t in turns]
    else:
        return None
    cleaned_turns: list[str] = []
    for raw_c in raw_contents:
        p = str(raw_c or "").replace("__BR__", "\n")
        if _RE_TOXIC_HARD.search(p):
            return None
        if _RE_MILD_PROFANITY.search(p) and rng.random() > 0.10:
            return None
        p = _RE_ANCHOR.sub("", p)
        p = _RE_URL.sub("", p)
        p = _RE_KAOMOJI.sub("", p)
        p = _RE_EMOJI.sub("", p)
        p = _RE_W_RUN.sub("ｗ", p)
        p = _RE_LONG_RUN.sub(lambda m: m.group(1) * 3, p)

        lines: list[str] = []
        for ln in p.split("\n"):
            ln = ln.strip(" \t\u3000")
            if not ln:
                continue
            if len(ln) >= 4 and len(_RE_JP_OR_ALNUM.findall(ln)) < len(ln) * 0.55:
                continue
            if _RE_SPAM_UNIT.search(ln):
                continue
            lines.append(ln)
        joined = " ".join(lines).strip()
        if len(joined) < 8:
            continue
        cleaned_turns.append(joined)

    if not cleaned_turns:
        return None
    out = "\n".join(cleaned_turns)[:4000]
    if len(out) < 28:
        return None
    jp_r, hira_r, kanji_r = _script_ratios(out)
    # 口語なので漢字率下限は緩め(0.06)だが、ひらがな過多(>0.86)や非日本語は確実に弾く
    if jp_r < 0.55 or hira_r > 0.86 or kanji_r < 0.06:
        return None
    return out


def _dedup_key(txt: str) -> bytes | None:
    n = _RE_NORM_DEDUP.sub("", txt[:300])
    if len(n) < 16:
        return None
    return hashlib.blake2b(n.encode("utf-8"), digest_size=8).digest()


def _make_source_iterators(seed: int = 2027) -> dict[str, Iterator[Any]]:
    from datasets import load_dataset

    iters: dict[str, Iterator[Any]] = {}
    iters["web"] = iter(
        load_dataset("HuggingFaceFW/fineweb-2", name="jpn_Jpan", split="train", streaming=True).skip(250_000)
    )
    iters["edu_small"] = iter(
        load_dataset("hotchpotch/fineweb-2-edu-japanese", "small_tokens_cleaned", split="train", streaming=True)
    )
    iters["edu_10bt"] = iter(
        load_dataset("hotchpotch/fineweb-2-edu-japanese", "sample_10BT", split="train", streaming=True).skip(450_000)
    )
    iters["wiki"] = iter(
        load_dataset("wikimedia/wikipedia", "20231101.ja", split="train", streaming=True)
    )
    iters["open2ch"] = iter(
        load_dataset(
            "p1atdev/open2ch",
            data_files="all-corpus-cleaned/train-*.parquet",
            split="train",
            streaming=True,
        )
    )
    # Cooldown 用クリーン対話/Q&A
    try:
        iters["llmjp_qa"] = iter(
            load_dataset("llm-jp/llm-jp-instructions", "v1.0", split="train", streaming=True)
        )
    except Exception as exc:
        print(f"[v7-corpus] WARN llm-jp-instructions unavailable: {exc}", flush=True)
    return iters


def _extract_clean_doc(src: str, row: dict[str, Any], rng: random.Random, strict: bool = False) -> str | None:
    if src == "open2ch":
        return clean_open2ch_dialogue(row.get("dialogue") or [], rng)
    if src == "llmjp_qa":
        q = (row.get("text") or "").strip()
        a = (row.get("output") or "").strip()
        comb = f"{q}\n{a}".strip()
        return clean_jp_web_text(comb, strict=False)
    return clean_jp_web_text(str(row.get("text") or ""), strict=strict)


def probe_v7_sources(n_per_src: int = 3) -> dict[str, list[str]]:
    """全ソースの疎通と IME クリーニング後のサンプル品質を数十秒で確認する。"""
    iters = _make_source_iterators()
    rng = random.Random(42)
    samples: dict[str, list[str]] = {}
    for src, it in iters.items():
        got: list[str] = []
        tries = 0
        while len(got) < n_per_src and tries < 200:
            tries += 1
            try:
                row = next(it)
            except StopIteration:
                break
            cleaned = _extract_clean_doc(src, row, rng, strict=(src == "web"))
            if cleaned is not None:
                got.append(cleaned[:180].replace("\n", " / "))
        samples[src] = got
        print(f"\n=== [PROBE {src}] kept={len(got)}/{tries} ===", flush=True)
        for i, s in enumerate(got):
            print(f"  [{i+1}] {s}", flush=True)
    return samples


def _encode_tagged_batch(pairs: list[tuple[str, str]]) -> tuple[list[int], dict[str, int]]:
    """ワーカー内でテキスト列をトークン化し、出典ごとの厳密トークン数も返す。"""
    from . import clm as _clm_mod
    from .tokenizer import TOKEN_BOS, TOKEN_EOS

    tok = _clm_mod._WORKER_TOK
    assert tok is not None
    out: list[int] = []
    counts: dict[str, int] = {}
    for src, txt in pairs:
        ids = tok.encode(txt, max_tokens=8192)
        if len(ids) >= 16:
            out.append(TOKEN_BOS)
            out.extend(ids)
            out.append(TOKEN_EOS)
            counts[src] = counts.get(src, 0) + len(ids) + 2
    return out, counts


def build_v7_corpus_shards(
    tok_path: str | Path,
    out_dir: str | Path,
    target_stable_tokens: int = 1_700_000_000,
    target_cooldown_tokens: int = 300_000_000,
    target_val_tokens: int = 2_000_000,
    target_stage1_docs: int = 500_000,
    target_holdout_sents: int = 1_000,
    num_workers: int = 16,
    seed: int = 2027,
) -> dict[str, Any]:
    """2,000M トークン (1,700M Stable + 300M Cooldown) + 2M Val + 1,000 未見評価文 + 500k Stage1/Ngram 文書を一括生成。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stable_path = out_dir / "clm_train_v7_stable_1700m.bin"
    cooldown_path = out_dir / "clm_train_v7_cooldown_300m.bin"
    val_path = out_dir / "clm_val_v7_2m.bin"
    holdout_path = out_dir / "v7_holdout_1000.jsonl"
    stage1_docs_path = out_dir / "v7_clean_docs_stage1.jsonl"

    iters = _make_source_iterators(seed=seed)
    rng = random.Random(seed)
    done: dict[str, bool] = {k: False for k in iters}
    stable_tok_by_src: dict[str, int] = {k: 0 for k in iters}
    cooldown_tok_by_src: dict[str, int] = {k: 0 for k in iters}
    doc_cnt_by_src: dict[str, int] = {k: 0 for k in iters}
    tok_ema_by_src: dict[str, float] = {
        "web": 450.0,
        "edu_small": 450.0,
        "edu_10bt": 500.0,
        "wiki": 600.0,
        "open2ch": 90.0,
        "llmjp_qa": 140.0,
    }

    # Blake2b 重複排除セット（メモリ上限 200 万キー ≒ ~60 MB で安全にローリング）
    seen_keys: set[bytes] = set()
    max_seen = 2_000_000

    # Phase 1: Stable 1,700M tok（トークン比率目標）
    stable_weights = {
        "web": 0.40,
        "edu_small": 0.12,
        "edu_10bt": 0.10,
        "wiki": 0.20,
        "open2ch": 0.18,
    }
    # Phase 2: Cooldown 300M tok（トークン比率目標）
    cooldown_weights = {
        "edu_small": 0.25,
        "edu_10bt": 0.15,
        "web": 0.35,
        "wiki": 0.15,
        "llmjp_qa": 0.10,
    }

    # バランス付き Stage1 / Holdout 上限
    s1_caps = {
        "web": int(target_stage1_docs * 0.35),
        "edu_small": int(target_stage1_docs * 0.15),
        "edu_10bt": int(target_stage1_docs * 0.10),
        "wiki": int(target_stage1_docs * 0.20),
        "open2ch": int(target_stage1_docs * 0.20),
    }
    s1_by_src: dict[str, int] = {k: 0 for k in iters}
    hold_caps = {
        "web": 300,
        "edu_small": 150,
        "edu_10bt": 100,
        "wiki": 200,
        "open2ch": 250,
    }
    hold_by_src: dict[str, int] = {k: 0 for k in iters}

    def _pick_source(weights: dict[str, float], phase_tok: dict[str, int], phase_total: int) -> str | None:
        """文書長の差を補正しつつ目標トークン比率へ閉ループ追従するサンプラー。"""
        avail = [(k, w) for k, w in weights.items() if k in iters and not done.get(k, True)]
        if not avail:
            return None
        w_sum = sum(w for _, w in avail)
        scores: list[tuple[str, float]] = []
        tot_s = 0.0
        for k, w in avail:
            target_frac = w / w_sum
            doc_rate = target_frac / max(tok_ema_by_src.get(k, 300.0), 30.0)
            if phase_total > 2_000_000:
                actual_frac = phase_tok.get(k, 0) / max(phase_total, 1)
                # 目標とのズレを [0.25, 4.0] 倍で閉ループ補正
                corr = min(4.0, max(0.25, (target_frac + 1e-4) / (actual_frac + 1e-4)))
            else:
                corr = 1.0
            sc = doc_rate * corr
            scores.append((k, sc))
            tot_s += sc
        u = rng.random() * tot_s
        acc = 0.0
        for k, sc in scores:
            acc += sc
            if u <= acc:
                return k
        return scores[-1][0]

    def _pull_batch(
        weights: dict[str, float],
        phase_tok: dict[str, int],
        phase_total: int,
        n_docs: int,
        strict_web: bool,
        collect_val: bool,
        f_hold,
        holdout_cnt_ref: list[int],
        f_s1,
        s1_cnt_ref: list[int],
    ) -> tuple[list[tuple[str, str]], list[str]]:
        tr_pairs: list[tuple[str, str]] = []
        va_texts: list[str] = []
        attempts = 0
        max_attempts = n_docs * 14
        while len(tr_pairs) + len(va_texts) < n_docs and attempts < max_attempts:
            attempts += 1
            src = _pick_source(weights, phase_tok, phase_total)
            if src is None:
                break
            try:
                row = next(iters[src])
            except StopIteration:
                done[src] = True
                print(f"[v7-corpus] Source exhausted: {src}", flush=True)
                continue
            txt = _extract_clean_doc(src, row, rng, strict=(strict_web and src == "web"))
            if txt is None:
                continue
            dk = _dedup_key(txt)
            if dk is not None:
                if dk in seen_keys:
                    continue
                if len(seen_keys) >= max_seen:
                    seen_keys.clear()
                seen_keys.add(dk)

            is_val = _doc_is_val_hash(txt, 200)
            if is_val:
                if collect_val:
                    va_texts.append(txt)
                    if (
                        holdout_cnt_ref[0] < target_holdout_sents
                        and hold_by_src.get(src, 0) < hold_caps.get(src, 200)
                    ):
                        # 1 文 18〜55 字の綺麗な未見評価文を抽出
                        for sent in re.split(r"[。\n]", txt):
                            sent = sent.strip()
                            if 18 <= len(sent) <= 55:
                                jp_r, hira_r, kanji_r = _script_ratios(sent)
                                if jp_r >= 0.75 and 0.12 <= kanji_r <= 0.55 and hira_r <= 0.80:
                                    f_hold.write(
                                        json.dumps({"src": src, "text": sent + "。"}, ensure_ascii=False) + "\n"
                                    )
                                    holdout_cnt_ref[0] += 1
                                    hold_by_src[src] = hold_by_src.get(src, 0) + 1
                                    break
            else:
                tr_pairs.append((src, txt))
                doc_cnt_by_src[src] = doc_cnt_by_src.get(src, 0) + 1
                if (
                    f_s1 is not None
                    and s1_cnt_ref[0] < target_stage1_docs
                    and s1_by_src.get(src, 0) < s1_caps.get(src, 0)
                    and rng.random() < 0.35
                ):
                    f_s1.write(json.dumps({"src": src, "text": txt[:2000]}, ensure_ascii=False) + "\n")
                    s1_cnt_ref[0] += 1
                    s1_by_src[src] = s1_by_src.get(src, 0) + 1
        return tr_pairs, va_texts

    t0 = time.perf_counter()
    stable_cnt = 0
    cooldown_cnt = 0
    val_cnt = 0
    holdout_cnt = [0]
    s1_cnt = [0]
    chunk_docs = 96 * num_workers

    tmp_stable = stable_path.with_suffix(".bin.tmp")
    tmp_cool = cooldown_path.with_suffix(".bin.tmp")
    tmp_val = val_path.with_suffix(".bin.tmp")

    with (
        Pool(processes=num_workers, initializer=_init_tok_worker, initargs=(str(tok_path),)) as pool,
        open(tmp_stable, "wb") as f_st,
        open(tmp_cool, "wb") as f_cd,
        open(tmp_val, "wb") as f_va,
        open(holdout_path, "w", encoding="utf-8") as f_hold,
        open(stage1_docs_path, "w", encoding="utf-8") as f_s1,
    ):
        # --- Phase 1: Stable 1,700M ---
        last_log_m = 0
        while stable_cnt < target_stable_tokens:
            tr_pairs, va_batch = _pull_batch(
                stable_weights,
                stable_tok_by_src,
                stable_cnt,
                chunk_docs,
                strict_web=False,
                collect_val=(val_cnt < target_val_tokens),
                f_hold=f_hold,
                holdout_cnt_ref=holdout_cnt,
                f_s1=f_s1,
                s1_cnt_ref=s1_cnt,
            )
            if not tr_pairs and not va_batch:
                break
            if tr_pairs:
                batch_doc_counts: dict[str, int] = {}
                for s, _ in tr_pairs:
                    batch_doc_counts[s] = batch_doc_counts.get(s, 0) + 1
                slices = [tr_pairs[i::num_workers] for i in range(num_workers)]
                slices = [s for s in slices if s]
                batch_tok_counts: dict[str, int] = {}
                for ids, cnts in pool.map(_encode_tagged_batch, slices):
                    if not ids:
                        continue
                    for s, c in cnts.items():
                        batch_tok_counts[s] = batch_tok_counts.get(s, 0) + c
                        stable_tok_by_src[s] = stable_tok_by_src.get(s, 0) + c
                    arr = np.asarray(ids, dtype=np.uint16)
                    rem = target_stable_tokens - stable_cnt
                    if arr.size > rem:
                        arr = arr[:rem]
                    f_st.write(arr.tobytes())
                    stable_cnt += int(arr.size)
                for s, d_n in batch_doc_counts.items():
                    if d_n > 0 and s in batch_tok_counts:
                        obs = batch_tok_counts[s] / d_n
                        tok_ema_by_src[s] = 0.8 * tok_ema_by_src.get(s, obs) + 0.2 * obs
            if va_batch and val_cnt < target_val_tokens:
                slices = [va_batch[i::num_workers] for i in range(num_workers)]
                slices = [s for s in slices if s]
                for ids in pool.map(_encode_doc_batch, slices):
                    if not ids:
                        continue
                    arr = np.asarray(ids, dtype=np.uint16)
                    rem = target_val_tokens - val_cnt
                    if arr.size > rem:
                        arr = arr[:rem]
                    f_va.write(arr.tobytes())
                    val_cnt += int(arr.size)

            cur_m = stable_cnt // 50_000_000
            if cur_m > last_log_m:
                last_log_m = cur_m
                dt = max(time.perf_counter() - t0, 1e-6)
                tot_s = max(sum(stable_tok_by_src.values()), 1)
                mix_str = " ".join(
                    f"{k}:{100.0*stable_tok_by_src[k]/tot_s:.1f}%" for k in stable_weights
                )
                print(
                    f"[v7-corpus Stable] {stable_cnt/1e6:6.1f}M / {target_stable_tokens/1e6:.0f}M tok | "
                    f"{mix_str} | val={val_cnt/1e6:.2f}M | s1={s1_cnt[0]:,} | hold={holdout_cnt[0]} | "
                    f"{(stable_cnt+val_cnt)/dt/1e3:.0f}k tok/s ({dt/60:.1f}m)",
                    flush=True,
                )

        # --- Phase 2: High-Quality Cooldown 300M ---
        t_cd0 = time.perf_counter()
        last_cd_m = 0
        while cooldown_cnt < target_cooldown_tokens:
            tr_pairs, va_batch = _pull_batch(
                cooldown_weights,
                cooldown_tok_by_src,
                cooldown_cnt,
                chunk_docs,
                strict_web=True,
                collect_val=(val_cnt < target_val_tokens),
                f_hold=f_hold,
                holdout_cnt_ref=holdout_cnt,
                f_s1=None,
                s1_cnt_ref=s1_cnt,
            )
            if not tr_pairs and not va_batch:
                break
            if tr_pairs:
                batch_doc_counts = {}
                for s, _ in tr_pairs:
                    batch_doc_counts[s] = batch_doc_counts.get(s, 0) + 1
                slices = [tr_pairs[i::num_workers] for i in range(num_workers)]
                slices = [s for s in slices if s]
                batch_tok_counts = {}
                for ids, cnts in pool.map(_encode_tagged_batch, slices):
                    if not ids:
                        continue
                    for s, c in cnts.items():
                        batch_tok_counts[s] = batch_tok_counts.get(s, 0) + c
                        cooldown_tok_by_src[s] = cooldown_tok_by_src.get(s, 0) + c
                    arr = np.asarray(ids, dtype=np.uint16)
                    rem = target_cooldown_tokens - cooldown_cnt
                    if arr.size > rem:
                        arr = arr[:rem]
                    f_cd.write(arr.tobytes())
                    cooldown_cnt += int(arr.size)
                for s, d_n in batch_doc_counts.items():
                    if d_n > 0 and s in batch_tok_counts:
                        obs = batch_tok_counts[s] / d_n
                        tok_ema_by_src[s] = 0.8 * tok_ema_by_src.get(s, obs) + 0.2 * obs
            if va_batch and val_cnt < target_val_tokens:
                slices = [va_batch[i::num_workers] for i in range(num_workers)]
                slices = [s for s in slices if s]
                for ids in pool.map(_encode_doc_batch, slices):
                    if not ids:
                        continue
                    arr = np.asarray(ids, dtype=np.uint16)
                    rem = target_val_tokens - val_cnt
                    if arr.size > rem:
                        arr = arr[:rem]
                    f_va.write(arr.tobytes())
                    val_cnt += int(arr.size)

            cur_m = cooldown_cnt // 50_000_000
            if cur_m > last_cd_m:
                last_cd_m = cur_m
                dt = max(time.perf_counter() - t_cd0, 1e-6)
                tot_c = max(sum(cooldown_tok_by_src.values()), 1)
                mix_str = " ".join(
                    f"{k}:{100.0*cooldown_tok_by_src[k]/tot_c:.1f}%" for k in cooldown_weights
                )
                print(
                    f"[v7-corpus Cooldown] {cooldown_cnt/1e6:5.1f}M / {target_cooldown_tokens/1e6:.0f}M tok | "
                    f"{mix_str} | val={val_cnt/1e6:.2f}M | {cooldown_cnt/dt/1e3:.0f}k tok/s ({dt/60:.1f}m)",
                    flush=True,
                )

    os.replace(tmp_stable, stable_path)
    os.replace(tmp_cool, cooldown_path)
    os.replace(tmp_val, val_path)
    dt_all = time.perf_counter() - t0
    summary = {
        "stable_tokens": stable_cnt,
        "cooldown_tokens": cooldown_cnt,
        "val_tokens": val_cnt,
        "stage1_docs": s1_cnt[0],
        "stage1_by_src": s1_by_src,
        "holdout_sents": holdout_cnt[0],
        "holdout_by_src": hold_by_src,
        "stable_tok_by_src": stable_tok_by_src,
        "cooldown_tok_by_src": cooldown_tok_by_src,
        "elapsed_sec": round(dt_all, 1),
    }
    with open(out_dir / "v7_corpus_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[v7-corpus DONE in {dt_all/60:.1f}m] {summary}", flush=True)
    return summary
