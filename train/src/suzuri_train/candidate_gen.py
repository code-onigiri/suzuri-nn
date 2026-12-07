"""Rust `src/candidate_gen.rs` と 100% 同一の送り仮名自動展開・音便・誤活用ガード候補生成器。"""

from __future__ import annotations

from dataclasses import dataclass

from .skk_dict import SkkDictionary

KIND_WORD = 0
KIND_SINGLE_KANJI = 1
KIND_OKURI_ARI = 2
KIND_PROPER = 3
KIND_MEMORY = 4


@dataclass
class GeneratedCandidate:
    surface: str
    okuri: str | None
    reading: str
    annotation: str | None
    prior_score: float
    kind: int


def is_cjk_ideograph(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x2A6DF
        or code == 0x3005
    )


def is_hiragana(ch: str) -> bool:
    code = ord(ch)
    return (0x3041 <= code <= 0x3096) or code == 0x30FC


def is_katakana(ch: str) -> bool:
    code = ord(ch)
    return 0x30A1 <= code <= 0x30F6


def rank_to_prior(rank: int) -> float:
    return 1.0 / (1.0 + 0.35 * rank)


def is_explicit_okuri_key(reading: str) -> bool:
    return (
        len(reading) >= 2
        and reading[-1].isascii()
        and reading[-1].islower()
        and not reading[0].isascii()
    )


def infer_nasi_kind(surface: str, annotation: str | None) -> int:
    if len(surface) == 1 and is_cjk_ideograph(surface[0]):
        return KIND_SINGLE_KANJI
    if annotation and (
        annotation.startswith("[")
        or "人名" in annotation
        or "地名" in annotation
        or "駅" in annotation
    ):
        return KIND_PROPER
    return KIND_WORD


_KANA_TO_HEAD: dict[str, str] = {}
for _chars, _h in [
    ("あいうえお", "a"),
    ("かきくけこ", "k"),
    ("がぎぐげご", "g"),
    ("さしすせそ", "s"),
    ("ざじずぜぞ", "z"),
    ("たちつてと", "t"),
    ("だぢづでど", "d"),
    ("なにぬねの", "n"),
    ("はひふへほ", "h"),
    ("ばびぶべぼ", "b"),
    ("まみむめも", "m"),
    ("やゆよ", "y"),
    ("らりるれろ", "r"),
    ("わを", "w"),
]:
    for _c in _chars:
        _KANA_TO_HEAD[_c] = _h

_EXPLICIT_OKURI_HEADS: dict[str, list[str]] = {
    "いた": ["k", "i"],
    "いて": ["k", "i"],
    "いたり": ["k", "i"],
    "いたら": ["k", "i"],
    "いだ": ["g"],
    "いで": ["g"],
    "いだり": ["g"],
    "いだら": ["g"],
    "った": ["r", "t", "w", "k"],
    "って": ["r", "t", "w", "k"],
    "ったり": ["r", "t", "w", "k"],
    "ったら": ["r", "t", "w", "k"],
    "んだ": ["m", "b", "n"],
    "んで": ["m", "b", "n"],
    "んだり": ["m", "b", "n"],
    "んだら": ["m", "b", "n"],
    "い": ["i", "w", "u"],
    "く": ["k", "i"],
    "かった": ["i", "k"],
    "かって": ["i", "k"],
    "ければ": ["i", "k"],
    "くない": ["i", "k"],
    "くて": ["i", "k"],
    "さ": ["i", "k"],
    "う": ["w", "u"],
    "わ": ["w", "u"],
    "わない": ["w", "u"],
    "えば": ["w", "u"],
    "おう": ["w", "u"],
    "かす": ["k"],
    "ける": ["k"],
    "けた": ["k"],
    "けて": ["k"],
    "かない": ["k"],
    "きます": ["k"],
    "けば": ["k"],
    "こう": ["k"],
    "げる": ["g"],
    "げた": ["g"],
    "げて": ["g"],
    "がない": ["g"],
    "ぎます": ["g"],
    "げば": ["g"],
    "した": ["s"],
    "して": ["s"],
    "さない": ["s"],
    "します": ["s"],
    "せば": ["s"],
    "そう": ["s"],
    "せる": ["s"],
    "てる": ["t"],
    "てた": ["t"],
    "てて": ["t"],
    "たない": ["t"],
    "ちます": ["t"],
    "てば": ["t"],
    "ねる": ["n"],
    "ねた": ["n"],
    "ねて": ["n"],
    "なない": ["n"],
    "にます": ["n"],
    "べる": ["b"],
    "べた": ["b"],
    "べて": ["b"],
    "ばない": ["b"],
    "びます": ["b"],
    "める": ["m"],
    "めた": ["m"],
    "めて": ["m"],
    "まない": ["m"],
    "みます": ["m"],
    "めば": ["m"],
    "れる": ["r"],
    "れた": ["r"],
    "れて": ["r"],
    "らない": ["r"],
    "ります": ["r"],
    "れば": ["r"],
    "ろう": ["r"],
    "る": ["r"],
}

_SINGLE_CHAR_HEADS: dict[str, list[str]] = {
    **{c: ["k"] for c in "かきけこ"},
    **{c: ["g"] for c in "がぎぐげご"},
    **{c: ["s"] for c in "さしすせそ"},
    **{c: ["t"] for c in "ちつてと"},
    **{c: ["n"] for c in "なにぬねの"},
    **{c: ["b"] for c in "ばびぶべぼ"},
    **{c: ["m"] for c in "まみむめも"},
    **{c: ["r"] for c in "らりれろ"},
    "え": ["w", "e"],
    "お": ["w", "e"],
}

_ICHIDAN_SUFFIXES = ("ける", "げる", "せる", "てる", "ねる", "べる", "める", "れる")


def valid_okuri_heads(okuri: str) -> list[str]:
    if okuri in _EXPLICIT_OKURI_HEADS:
        return _EXPLICIT_OKURI_HEADS[okuri]
    if len(okuri) == 1 and okuri in _SINGLE_CHAR_HEADS:
        return _SINGLE_CHAR_HEADS[okuri]
    return []


def okuri_split_candidates(reading: str) -> list[tuple[str, str, str]]:
    if len(reading) < 2 or not all(is_hiragana(c) for c in reading):
        return []
    results: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    max_okuri_len = min(4, len(reading) - 1)
    for okuri_len in range(1, max_okuri_len + 1):
        stem_len = len(reading) - okuri_len
        if stem_len <= 0 or stem_len > 5:
            continue
        stem = reading[:stem_len]
        okuri = reading[stem_len:]
        for head in valid_okuri_heads(okuri):
            skk_key = f"{stem}{head}"
            if (skk_key, okuri) not in seen:
                seen.add((skk_key, okuri))
                results.append((stem, okuri, skk_key))
    return results


def annotation_conflicts_with_okuri(
    stem_surface: str, annotation: str | None, okuri: str
) -> bool:
    if not annotation or not okuri:
        return False
    okuri_first = okuri[0]
    pos = 0
    while True:
        idx = annotation.find(stem_surface, pos)
        if idx < 0:
            break
        after = idx + len(stem_surface)
        if after < len(annotation):
            next_ch = annotation[after]
            if is_hiragana(next_ch):
                rest = annotation[after:]
                if any(rest.startswith(suf) for suf in _ICHIDAN_SUFFIXES):
                    if okuri_first != next_ch:
                        return True
                if rest.startswith("きる") and okuri_first != "き":
                    return True
                is_adj_inflection = next_ch == "い" and okuri in (
                    "い",
                    "く",
                    "かった",
                    "かって",
                    "くて",
                    "くない",
                    "ければ",
                    "さ",
                )
                is_onbin = okuri.startswith(
                    ("いた", "いて", "いだ", "いで", "った", "って", "んだ", "んで")
                )
                ann_row = _KANA_TO_HEAD.get(next_ch)
                ok_row = _KANA_TO_HEAD.get(okuri_first)
                if not is_adj_inflection and not is_onbin and ann_row and ok_row and ann_row != ok_row:
                    return True
        pos = after
    return False


def generate_candidates(
    skk: SkkDictionary, reading: str, max_candidates: int = 48
) -> list[GeneratedCandidate]:
    """Rust `SkkDictStore::generate_candidates` と完全同一の候補生成。"""
    reading = reading.strip()
    if not reading or max_candidates <= 0:
        return []

    out: list[GeneratedCandidate] = []
    seen: set[str] = set()

    if is_explicit_okuri_key(reading):
        for e in skk.okuri_ari.get(reading, []):
            if e.surface not in seen:
                seen.add(e.surface)
                out.append(
                    GeneratedCandidate(
                        surface=e.surface,
                        okuri=None,
                        reading=reading,
                        annotation=e.annotation,
                        prior_score=rank_to_prior(e.rank_in_dict),
                        kind=KIND_OKURI_ARI,
                    )
                )
                if len(out) >= max_candidates:
                    break
        return out

    okuri_cands: list[GeneratedCandidate] = []
    for stem, okuri, skk_key in okuri_split_candidates(reading):
        entries = skk.okuri_ari.get(skk_key)
        if not entries:
            continue
        for e in entries:
            if annotation_conflicts_with_okuri(e.surface, e.annotation, okuri):
                continue
            if not any(is_cjk_ideograph(c) or is_katakana(c) for c in e.surface):
                continue
            surface = f"{e.surface}{okuri}"
            if surface not in seen:
                seen.add(surface)
                bonus = 0.05 if len(stem) >= 2 else 0.0
                okuri_cands.append(
                    GeneratedCandidate(
                        surface=surface,
                        okuri=okuri,
                        reading=reading,
                        annotation=e.annotation,
                        prior_score=min(1.0, rank_to_prior(e.rank_in_dict) + bonus),
                        kind=KIND_OKURI_ARI,
                    )
                )

    nasi_cands: list[GeneratedCandidate] = []
    for e in skk.okuri_nasi.get(reading, []):
        if e.surface not in seen:
            seen.add(e.surface)
            nasi_cands.append(
                GeneratedCandidate(
                    surface=e.surface,
                    okuri=None,
                    reading=reading,
                    annotation=e.annotation,
                    prior_score=rank_to_prior(e.rank_in_dict),
                    kind=infer_nasi_kind(e.surface, e.annotation),
                )
            )

    oi = 0
    ni = 0
    while len(out) < max_candidates and (oi < len(okuri_cands) or ni < len(nasi_cands)):
        if ni < len(nasi_cands):
            out.append(nasi_cands[ni])
            ni += 1
            if len(out) >= max_candidates:
                break
        if oi < len(okuri_cands):
            out.append(okuri_cands[oi])
            oi += 1
    return out
