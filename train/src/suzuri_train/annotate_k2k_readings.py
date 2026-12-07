"""SudachiPy (Mode C) + 自然日本語数詞読み変換によるクリーン K2K (reading, surface) アノテータ。

- 多読・未知語漢字 (is_oov + 漢字) を含む文を除外し、合成読みノイズを防止
- 算用数字 (`1987`, `10%`, `38度`, `18歳`) を Sudachi の「イチキュウハチナナ」ではなく
  自然な日本語読み（「せんきゅうひゃくはちじゅうなな」「じゅっぱーせんと」「さんじゅうはちど」「じゅうはっさい」）へ変換
- マルチプロセス並列で 22万文をローカルCPU ~1〜2分・$0 で処理
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

_TOK = None


def _init_worker():
    global _TOK
    from sudachipy import dictionary

    _TOK = dictionary.Dictionary().tokenizer()


def _kata_to_hira(s: str) -> str:
    out = []
    for ch in s:
        u = ord(ch)
        if 0x30A1 <= u <= 0x30F6:
            out.append(chr(u - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def _has_kanji(s: str) -> bool:
    return any(0x4E00 <= ord(c) <= 0x9FFF for c in s)


def _int_under_10000_to_hira(n: int, next_hira_first: str) -> str:
    """0 < n < 10000 を自然な日本語ひらがな読みへ変換する。"""
    parts: list[str] = []
    th = n // 1000
    hu = (n % 1000) // 100
    te = (n % 100) // 10
    on = n % 10

    if th > 0:
        if th == 1:
            parts.append("せん")
        elif th == 3:
            parts.append("さんぜん")
        elif th == 8:
            parts.append("はっせん")
        else:
            parts.append(["", "いっ", "に", "さん", "よん", "ご", "ろく", "なな", "はっ", "きゅう"][th] + "せん")

    if hu > 0:
        end_hu = te == 0 and on == 0 and next_hira_first in ("け", "か", "こ", "き", "く", "ぱ", "ぴ", "ぷ", "ぺ", "ぽ")
        hyaku = "ひゃっ" if end_hu else "ひゃく"
        byaku = "びゃっ" if end_hu else "びゃく"
        pyaku = "ぴゃっ" if end_hu else "ぴゃく"
        if hu == 1:
            parts.append(hyaku)
        elif hu == 3:
            parts.append("さん" + byaku)
        elif hu == 6:
            parts.append("ろっ" + pyaku)
        elif hu == 8:
            parts.append("はっ" + pyaku)
        else:
            parts.append(["", "", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう"][hu] + hyaku)

    if te > 0:
        end_te = on == 0 and next_hira_first in ("か", "き", "く", "け", "こ", "さ", "し", "す", "せ", "そ", "た", "ち", "つ", "て", "と", "ぱ", "ぴ", "ぷ", "ぺ", "ぽ")
        juu = "じゅっ" if end_te else "じゅう"
        if te == 1:
            parts.append(juu)
        else:
            parts.append(["", "", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう"][te] + juu)

    if on > 0:
        soku_k = next_hira_first in ("か", "き", "く", "け", "こ", "さ", "し", "す", "せ", "そ", "た", "ち", "つ", "て", "と", "ぱ", "ぴ", "ぷ", "ぺ", "ぽ")
        if on == 1 and soku_k:
            parts.append("いっ")
        elif on == 6 and next_hira_first in ("か", "き", "く", "け", "こ", "ぱ", "ぴ", "ぷ", "ぺ", "ぽ"):
            parts.append("ろっ")
        elif on == 8 and soku_k:
            parts.append("はっ")
        else:
            parts.append(["", "いち", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう"][on])

    return "".join(parts)


def arabic_to_natural_hira(num_str: str, next_hira_first: str) -> str | None:
    if not (num_str.isascii() and num_str.isdigit()) or len(num_str) > 8:
        return None
    if len(num_str) > 1 and num_str.startswith("0"):
        return None
    val = int(num_str)
    if val == 0:
        return "ぜろ"
    if val >= 100_000_000:
        return None
    if val >= 10_000:
        hi = val // 10_000
        lo = val % 10_000
        hi_s = _int_under_10000_to_hira(hi, "") + "まん"
        lo_s = _int_under_10000_to_hira(lo, next_hira_first) if lo > 0 else ""
        return hi_s + lo_s
    return _int_under_10000_to_hira(val, next_hira_first)


def _process_batch(lines: list[str]) -> tuple[list[str], dict[str, int]]:
    from sudachipy import tokenizer

    mode = tokenizer.Tokenizer.SplitMode.C
    out_lines: list[str] = []
    stats = {"total": 0, "kept": 0, "drop_oov_kanji": 0, "drop_num": 0, "drop_bad_read": 0, "drop_len": 0}

    for raw in lines:
        stats["total"] += 1
        row = json.loads(raw)
        surf = row["surface"]
        ms = list(_TOK.tokenize(surf, mode))
        if not ms:
            stats["drop_bad_read"] += 1
            continue

        # まず各形態素の基本読みを取得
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

        # 読みを組み立て（連続する算用数字は自然な日本語数詞読みに変換）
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
                # 読みに漢字が残っていたら除外
                if _has_kanji(h):
                    stats["drop_bad_read"] += 1
                    bad = True
                    break
                hira_parts.append(h)
        if bad:
            continue

        reading_hira = "".join(hira_parts)
        if not (5 <= len(reading_hira) <= 120):
            stats["drop_len"] += 1
            continue
        # 英語スペルや記号だらけの読みを弾く
        if any(ch.isascii() and ch.isalpha() for ch in reading_hira):
            stats["drop_bad_read"] += 1
            continue

        row["reading"] = reading_hira
        out_lines.append(json.dumps(row, ensure_ascii=False))
        stats["kept"] += 1

    return out_lines, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_jsonl", type=Path)
    ap.add_argument("out_jsonl", type=Path)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    args = ap.parse_args()

    t0 = time.time()
    with open(args.in_jsonl, "r", encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip()]

    batch_size = 2000
    batches = [lines[i : i + batch_size] for i in range(0, len(lines), batch_size)]

    agg: dict[str, int] = {}
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with (
        ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex,
        open(args.out_jsonl, "w", encoding="utf-8") as fout,
    ):
        for out_batch, st in ex.map(_process_batch, batches):
            for ln in out_batch:
                fout.write(ln + "\n")
            for k, v in st.items():
                agg[k] = agg.get(k, 0) + v

    dt = time.time() - t0
    print(f"[annotate_k2k] Done in {dt:.1f}s (workers={args.workers}): {agg} -> {args.out_jsonl}")


if __name__ == "__main__":
    main()
