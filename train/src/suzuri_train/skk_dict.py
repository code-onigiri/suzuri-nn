"""SKK-JISYO.L および拡張専門用語 SKK 辞書のパーサ・マージャー。

SKK 辞書形式:
  ;; okuri-ari entries.
  かk /書/描/欠;たりない/
  ;; okuri-nasi entries.
  はいた /排他;他を排除すること/履いた/吐いた/
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re


@dataclass
class SkkCandidate:
    surface: str
    annotation: str | None = None
    source: str = "system"
    rank_in_dict: int = 0


@dataclass
class SkkDictionary:
    okuri_ari: dict[str, list[SkkCandidate]] = field(default_factory=dict)
    okuri_nasi: dict[str, list[SkkCandidate]] = field(default_factory=dict)

    def total_entries(self) -> int:
        return sum(len(v) for v in self.okuri_ari.values()) + sum(
            len(v) for v in self.okuri_nasi.values()
        )

    def lookup(self, reading: str, okuri_ari: bool = False) -> list[SkkCandidate]:
        table = self.okuri_ari if okuri_ari else self.okuri_nasi
        return table.get(reading, [])

    def iter_all(self):
        for reading, cands in self.okuri_nasi.items():
            for c in cands:
                yield reading, False, c
        for reading, cands in self.okuri_ari.items():
            for c in cands:
                yield reading, True, c

    def save_utf8(self, path: str | Path) -> None:
        """統合済み辞書を UTF-8 SKK 形式で書き出す（Rust 側で高速ロード＆キャッシュキー完全一致用）。"""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write(";; suzuri-nn merged UTF-8 SKK dictionary\n")
            f.write(";; okuri-ari entries.\n")
            for reading in sorted(self.okuri_ari.keys()):
                items = [
                    f"{c.surface};{c.annotation}" if c.annotation else c.surface
                    for c in self.okuri_ari[reading]
                ]
                f.write(f"{reading} /{'/'.join(items)}/\n")
            f.write(";; okuri-nasi entries.\n")
            for reading in sorted(self.okuri_nasi.keys()):
                items = [
                    f"{c.surface};{c.annotation}" if c.annotation else c.surface
                    for c in self.okuri_nasi[reading]
                ]
                f.write(f"{reading} /{'/'.join(items)}/\n")

    def merge_file(self, path: str | Path, source: str = "system") -> int:
        """SKK 辞書ファイル（UTF-8 / EUC-JP 自動判定）を読み込んでマージする。"""
        raw = Path(path).read_bytes()
        text = _decode_skk_bytes(raw)
        return self.merge_text(text, source=source)

    def merge_text(self, text: str, source: str = "system") -> int:
        added = 0
        section = "okuri-nasi"
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(";;"):
                lower = line.lower()
                if "okuri-ari entries" in lower:
                    section = "okuri-ari"
                elif "okuri-nasi entries" in lower:
                    section = "okuri-nasi"
                continue
            parts = line.split(" ", 1)
            if len(parts) != 2:
                continue
            reading, cand_blob = parts[0].strip(), parts[1].strip()
            if not reading or not cand_blob.startswith("/"):
                continue
            is_okuri_ari = section == "okuri-ari" or bool(_OKURI_ARI_RE.match(reading))
            target_map = self.okuri_ari if is_okuri_ari else self.okuri_nasi
            existing = target_map.setdefault(reading, [])
            seen = {c.surface for c in existing}

            in_okuri_block = False
            for raw_item in cand_blob.strip("/").split("/"):
                if not raw_item:
                    continue
                if raw_item.startswith("["):
                    in_okuri_block = not raw_item.endswith("]")
                    continue
                if in_okuri_block:
                    if raw_item.endswith("]"):
                        in_okuri_block = False
                    continue
                surface, annotation = _split_annotation(raw_item)
                if not surface or _is_lisp_expr(surface):
                    continue
                if surface in seen:
                    # 既存候補に注釈が無く、新規側に注釈があれば補完する
                    if annotation:
                        for c in existing:
                            if c.surface == surface and not c.annotation:
                                c.annotation = annotation
                    continue
                seen.add(surface)
                existing.append(
                    SkkCandidate(
                        surface=surface,
                        annotation=annotation,
                        source=source,
                        rank_in_dict=len(existing),
                    )
                )
                added += 1
        return added


_OKURI_ARI_RE = re.compile(r"^[^a-zA-Z]+[a-z]$")


def _decode_skk_bytes(raw: bytes) -> str:
    for enc in ("utf-8", "euc_jisx0213", "euc_jp", "cp932"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _split_annotation(item: str) -> tuple[str, str | None]:
    if ";" not in item:
        return item.strip(), None
    surface, ann = item.split(";", 1)
    ann = ann.strip()
    return surface.strip(), (ann if ann else None)


def _is_lisp_expr(surface: str) -> bool:
    return surface.startswith("(") and surface.endswith(")")
