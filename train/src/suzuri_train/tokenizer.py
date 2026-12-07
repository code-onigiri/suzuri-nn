"""Rust `src/tokenizer.rs` (`SZTK0003`) と 100% バイト互換のトークナイザ v3。

v3 の最重要改善:
- SKK 統合辞書（表記・注釈）とコーパスに出現する単文字（全漢字・仮名・記号）を
  優先的に単一トークンとして強制収録（vocab 16k）。
- 残りの語彙枠を純粋頻度 `cnt` 降順の 2〜4 文字サブワードで埋める。
- 辞書表記の文字カバレッジ >= 99.9% を自動検証する `verify_dict_coverage()` を提供。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import struct

from .candidate_gen import (
    KIND_MEMORY,
    KIND_OKURI_ARI,
    KIND_PROPER,
    KIND_SINGLE_KANJI,
    KIND_WORD,
    is_cjk_ideograph,
)
from .skk_dict import SkkDictionary

TOKEN_PAD = 0
TOKEN_BOS = 1
TOKEN_EOS = 2
TOKEN_SEP_OKURI = 3
TOKEN_SEP_ANN = 4
TOKEN_BREAK = 5
TOKEN_KIND_WORD = 6
TOKEN_KIND_SINGLE_KANJI = 7
TOKEN_KIND_OKURI_ARI = 8
TOKEN_KIND_PROPER = 9
TOKEN_KIND_MEMORY = 10
BYTE_TOKEN_OFFSET = 11
SUBWORD_TOKEN_OFFSET = 267

TOK_MAGIC = b"SZTK0003"

_KIND_TO_TOK = {
    KIND_WORD: TOKEN_KIND_WORD,
    KIND_SINGLE_KANJI: TOKEN_KIND_SINGLE_KANJI,
    KIND_OKURI_ARI: TOKEN_KIND_OKURI_ARI,
    KIND_PROPER: TOKEN_KIND_PROPER,
    KIND_MEMORY: TOKEN_KIND_MEMORY,
}


def compute_vocab_fingerprint(vocab_size: int, pieces: list[bytes]) -> int:
    h = 0xCBF29CE484222325
    prime = 0x100000001B3
    mask64 = 0xFFFFFFFFFFFFFFFF

    def feed(data: bytes) -> None:
        nonlocal h
        for b in data:
            h ^= b
            h = (h * prime) & mask64

    feed(struct.pack("<I", vocab_size))
    feed(struct.pack("<I", len(pieces)))
    for p in pieces:
        feed(struct.pack("<H", len(p)))
        feed(p)
    return h


class ContextKanjiIndex:
    """サンプル単位で 1 回だけ文脈漢字・バイグラム集合を遅延構築し、候補ループ内の重複スキャンを排除する。"""

    def __init__(self, local_left: str | None, global_chunks: list[str]) -> None:
        self._local_left = local_left
        self._global_chunks = global_chunks
        self._built = False
        self.ctx_kanji: set[str] = set()
        self.ctx_bigrams: set[tuple[str, str]] = set()
        self._left_48 = local_left[-48:] if local_left else ""
        self._left_64 = local_left[-64:] if local_left else ""
        self._left_200 = local_left[-200:] if local_left else ""
        self._global_64 = global_chunks[:64]

    def _ensure_kanji_index(self) -> None:
        if self._built:
            return
        self._built = True
        ctx_kanji = self.ctx_kanji
        ctx_bigrams = self.ctx_bigrams

        def collect(text: str) -> None:
            prev: str | None = None
            for ch in text:
                if is_cjk_ideograph(ch):
                    ctx_kanji.add(ch)
                    if prev is not None:
                        ctx_bigrams.add((prev, ch))
                    prev = ch
                else:
                    prev = None

        if self._local_left:
            collect(self._local_left[-128:])
        for ch in self._global_64:
            collect(ch)

    def annotation_overlap(self, annotation: str | None, surface: str) -> float:
        if not annotation:
            return 0.0
        surf_kanji = {c for c in surface if is_cjk_ideograph(c)}
        ann_kanji = [c for c in annotation if is_cjk_ideograph(c) and c not in surf_kanji]
        if not ann_kanji:
            return 0.0
        self._ensure_kanji_index()
        if not self.ctx_kanji:
            return 0.0
        hits = 0.0
        total = 0.0
        seen_u: set[str] = set()
        for c in ann_kanji:
            if c not in seen_u:
                seen_u.add(c)
                total += 1.0
                if c in self.ctx_kanji:
                    hits += 1.0
        for i in range(len(ann_kanji) - 1):
            total += 2.0
            if (ann_kanji[i], ann_kanji[i + 1]) in self.ctx_bigrams:
                hits += 2.0
        return min(1.0, max(0.0, hits / total)) if total > 0.0 else 0.0

    def doc_repeat(self, surface: str) -> float:
        """Rust `tokenizer::compute_doc_repeat` と 100% 一致する既出リピート近接スコア。"""
        if not surface:
            return 0.0
        if not any(is_cjk_ideograph(c) or (0x30A1 <= ord(c) <= 0x30F6) for c in surface):
            return 0.0
        if len(surface) >= 2:
            if self._left_48 and surface in self._left_48:
                return 1.0
            if self._left_200 and surface in self._left_200:
                return 0.7
            for ch in self._global_64:
                if surface in ch:
                    return 0.45
            return 0.0
        if self._left_64 and surface in self._left_64:
            return 0.35
        return 0.0


def compute_annotation_overlap(
    annotation: str | None,
    surface: str,
    local_left: str | None,
    global_chunks: list[str],
) -> float:
    """Rust `tokenizer::compute_annotation_overlap` と 100% 一致する注釈漢字オーバーラップ。"""
    return ContextKanjiIndex(local_left, global_chunks).annotation_overlap(annotation, surface)


def compute_doc_repeat(
    surface: str,
    local_left: str | None,
    global_chunks: list[str],
) -> float:
    """Rust `tokenizer::compute_doc_repeat` と 100% 一致する既出リピート近接スコア。"""
    return ContextKanjiIndex(local_left, global_chunks).doc_repeat(surface)


@dataclass
class _TrieNode:
    token_id: int | None = None
    children: dict[int, int] = field(default_factory=dict)


class Tokenizer:
    """単漢字強制収録 + 最長一致 Trie + UTF-8 バイトフォールバックトークナイザ。"""

    def __init__(self, pieces: list[bytes], vocab_size: int = 16384) -> None:
        max_pieces = max(0, vocab_size - SUBWORD_TOKEN_OFFSET)
        seen: set[bytes] = set()
        deduped: list[bytes] = []
        for p in pieces:
            if len(p) >= 2 and p not in seen:
                seen.add(p)
                deduped.append(p)
                if len(deduped) >= max_pieces:
                    break
        self.pieces: list[bytes] = deduped
        self.vocab_size: int = max(vocab_size, SUBWORD_TOKEN_OFFSET + len(self.pieces))
        self.fingerprint: int = compute_vocab_fingerprint(self.vocab_size, self.pieces)
        self._piece_set: set[bytes] = set(self.pieces)
        self._nodes: list[_TrieNode] = []
        self._rebuild_trie()

    @classmethod
    def byte_only(cls, vocab_size: int = 4096) -> Tokenizer:
        return cls([], vocab_size=vocab_size)

    @classmethod
    def train_v3(
        cls,
        texts: list[str],
        skk_dict: SkkDictionary | None = None,
        vocab_size: int = 16384,
        min_ngram_freq: int = 4,
        max_char_ngram: int = 4,
    ) -> Tokenizer:
        """
        v3 語彙構築:
        1. SKK 辞書（表記・注釈）とコーパスに現れるマルチバイト単文字（漢字・仮名・記号）を
           すべて頻度順に強制収録（最大 vocab_size の 60% 枠、16k なら ~9,600 単文字で
           JIS 第1・第2水準および SKK 辞書全常用漢字を 99.9%+ カバー！）
        2. 残り枠をコーパスの 2〜4 文字サブワードから純粋頻度 `cnt` 降順で埋める。
        """
        max_pieces = max(0, vocab_size - SUBWORD_TOKEN_OFFSET)
        char_counts: Counter[bytes] = Counter()

        # 1. SKK 辞書の全表記・注釈の文字を強制カウント
        if skk_dict is not None:
            for _r, _ari, c in skk_dict.iter_all():
                for ch in c.surface:
                    b = ch.encode("utf-8")
                    if len(b) >= 2:
                        # 辞書表記の単漢字は特に強い優先度を与える
                        char_counts[b] += 5
                if c.annotation:
                    for ch in c.annotation:
                        b = ch.encode("utf-8")
                        if len(b) >= 2:
                            char_counts[b] += 1

        # 2. コーパス単文字 + 2〜4 文字サブワード頻度（純粋 cnt）
        ngram_counts: Counter[bytes] = Counter()
        for text in texts:
            n = len(text)
            for i in range(n):
                ch_b = text[i].encode("utf-8")
                if len(ch_b) >= 2:
                    char_counts[ch_b] += 1
                for span in range(2, max_char_ngram + 1):
                    if i + span > n:
                        break
                    seg = text[i : i + span]
                    b = seg.encode("utf-8")
                    if len(b) >= 2:
                        ngram_counts[b] += 1

        # 単文字を優先確保（16k なら最大 9,800 字 → JIS 第1・第2水準 6,355 字 + 拡張漢字を余裕で全収録）
        single_cap = min(len(char_counts), int(max_pieces * 0.62))
        single_pieces = [
            b for b, _ in sorted(char_counts.items(), key=lambda x: (-x[1], x[0]))[:single_cap]
        ]

        # 残り枠に 2〜4 文字サブワードを純粋頻度 `cnt` で追加
        rem = max_pieces - len(single_pieces)
        single_set = set(single_pieces)
        multi_scored = [
            (cnt, b)
            for b, cnt in ngram_counts.items()
            if cnt >= min_ngram_freq and b not in single_set
        ]
        multi_scored.sort(key=lambda x: (-x[0], x[1]))
        multi_pieces = [b for _, b in multi_scored[:rem]]

        return cls(single_pieces + multi_pieces, vocab_size=vocab_size)

    def verify_dict_coverage(self, skk_dict: SkkDictionary, min_coverage: float = 0.999) -> float:
        """SKK 辞書表記のマルチバイト文字に対する単文字カバレッジを検証し、基準未達なら例外を投げる。"""
        total = 0
        covered = 0
        for _r, _ari, c in skk_dict.iter_all():
            for ch in c.surface:
                b = ch.encode("utf-8")
                if len(b) >= 2:
                    total += 1
                    if b in self._piece_set:
                        covered += 1
        cov = covered / max(1, total)
        print(
            f"[tokenizer] SKK surface char coverage: {cov * 100:.3f}% ({covered:,}/{total:,}), "
            f"single-char pieces={sum(1 for p in self.pieces if len(p.decode('utf-8', 'ignore')) == 1):,}",
            flush=True,
        )
        if cov < min_coverage:
            raise RuntimeError(
                f"Tokenizer coverage gate failed: {cov:.5f} < {min_coverage:.5f}"
            )
        return cov

    def _rebuild_trie(self) -> None:
        self._nodes = [_TrieNode()]
        for idx, piece in enumerate(self.pieces):
            cur = 0
            for b in piece:
                nxt = self._nodes[cur].children.get(b)
                if nxt is None:
                    nxt = len(self._nodes)
                    self._nodes.append(_TrieNode())
                    self._nodes[cur].children[b] = nxt
                cur = nxt
            self._nodes[cur].token_id = SUBWORD_TOKEN_OFFSET + idx

    def encode(self, text: str, max_tokens: int) -> list[int]:
        raw = text.encode("utf-8")
        out: list[int] = []
        pos = 0
        n = len(raw)
        nodes = self._nodes
        while pos < n and len(out) < max_tokens:
            cur = 0
            best_id: int | None = None
            best_len = 0
            i = pos
            while i < n:
                nxt = nodes[cur].children.get(raw[i])
                if nxt is None:
                    break
                cur = nxt
                i += 1
                tid = nodes[cur].token_id
                if tid is not None:
                    best_id = tid
                    best_len = i - pos
            if best_id is not None:
                out.append(best_id)
                pos += best_len
            else:
                out.append(BYTE_TOKEN_OFFSET + raw[pos])
                pos += 1
        return out

    def encode_tail(self, text: str, max_tokens: int) -> list[int]:
        if max_tokens <= 0 or not text:
            return []
        char_budget = max(64, max_tokens * 2)
        tail_slice = text[-char_budget:] if len(text) > char_budget else text
        full = self.encode(tail_slice, max(len(tail_slice.encode("utf-8")), max_tokens))
        return full[-max_tokens:] if len(full) > max_tokens else full

    def encode_candidate(
        self,
        surface: str,
        okuri: str | None = None,
        kind: int = KIND_WORD,
        annotation: str | None = None,
        max_tokens: int = 64,
    ) -> list[int]:
        if max_tokens <= 0:
            return []
        out = [_KIND_TO_TOK.get(kind, TOKEN_KIND_WORD)]
        surf_budget = min(24, max(0, max_tokens - len(out)))
        out.extend(self.encode(surface, surf_budget))
        if okuri and len(out) + 1 < max_tokens:
            out.append(TOKEN_SEP_OKURI)
            ok_budget = min(8, max(0, max_tokens - len(out)))
            out.extend(self.encode(okuri, ok_budget))
        if annotation and len(out) + 1 < max_tokens:
            out.append(TOKEN_SEP_ANN)
            ann_budget = min(28, max(0, max_tokens - len(out)))
            out.extend(self.encode(annotation, ann_budget))
        return out

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            f.write(TOK_MAGIC)
            f.write(struct.pack("<IQI", self.vocab_size, self.fingerprint, len(self.pieces)))
            for p in self.pieces:
                f.write(struct.pack("<H", len(p)))
                f.write(p)

    @classmethod
    def load(cls, path: str | Path) -> Tokenizer:
        with open(path, "rb") as f:
            magic = f.read(8)
            if magic != TOK_MAGIC:
                raise ValueError(f"invalid tokenizer magic: {magic!r}")
            vocab_size, stored_fp, count = struct.unpack("<IQI", f.read(16))
            pieces: list[bytes] = []
            for _ in range(count):
                (length,) = struct.unpack("<H", f.read(2))
                pieces.append(f.read(length))
        tok = cls(pieces, vocab_size=vocab_size)
        if tok.fingerprint != stored_fp:
            raise ValueError("tokenizer fingerprint mismatch")
        return tok
