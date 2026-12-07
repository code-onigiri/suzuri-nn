"""日本語 Wikipedia (`wikimedia/wikipedia`) から誤記・ゴミを厳格排除して
高品質な専門用語 SKK 辞書（`; アノテーション` 付き）を構築するモジュール。

誤記・ノイズ排除ルール:
1. タイトル構造フィルタ:
   - `一覧`, `曖昧さ回避`, `の登場人物`, 名前空間 (`Category:`, `Template:` 等), 年月日タイトルを除外
   - 括弧付き曖昧さ回避 `用語 (分野)` は見出し語 `用語` と分野タグ `分野` に分離
   - 長すぎる文タイトル (> 16 文字)・記号過多・制御文字を除外
2. 品質（スタブ・荒らし・誤記）フィルタ:
   - 本文長が一定未満（デフォルト 400 文字未満）のスタブ記事を除外
   - 見出し語が本文先頭付近に実際に登場しない不一致記事を除外
3. 厳格な読み抽出 & 整合性検証:
   - 本文第 1 文の `見出し語（読み、...）` からひらがな/カタカナ読みを抽出
   - 読みは平仮名へ正規化し、純粋なひらがな＋長音 `ー` のみ許可
   - 表記長と読み長の比率異常（極端な短縮・長大説明文の誤抽出）を除外
   - 見出し語がひらがなのみ、またはカタカナと読みが完全一致する自明エントリは任意除外
4. 自動アノテーション付与:
   - 分野タグ＋冒頭定義の要点（最大 32 文字）を `; 注釈` として付与し、
     `suzuri-nn` Candidate Encoder のゼロショット文脈照合を強化する。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import unicodedata


@dataclass
class WikiFilterConfig:
    min_article_chars: int = 400
    max_surface_len: int = 16
    min_surface_len: int = 2
    max_reading_len: int = 24
    min_reading_len: int = 2
    max_annotation_len: int = 32
    skip_pure_kana_identity: bool = True


_DISALLOWED_TITLE_SUBSTRS = (
    "一覧",
    "曖昧さ回避",
    "の登場人物",
    "のエピソード",
    "のディスコグラフィ",
    "の年表",
    "の比較",
    "を題材とした",
    "の一覧",
)
_NAMESPACE_RE = re.compile(r"^[A-Za-z]+:")
_DATE_OR_YEAR_RE = re.compile(r"^(\d+年|\d+月\d+日|\d+世紀|紀元前\d+年)")
_PAREN_DOMAIN_RE = re.compile(r"^(.+?)\s*[（(]([^()（）]{1,20})[)）]$")
_VALID_READING_RE = re.compile(r"^[ぁ-ゖー]+$")
_VALID_SURFACE_RE = re.compile(r"^[\u3040-\u30ff\u3400-\u9fff\u3005A-Za-z0-9・ー\-]+$")
_PURE_HIRAGANA_RE = re.compile(r"^[ぁ-ゖー]+$")
_PURE_KATAKANA_RE = re.compile(r"^[ァ-ヶー・]+$")
_FIRST_PAREN_RE = re.compile(r"[（(]([^()（）]{1,80})[)）]")


def katakana_to_hiragana(text: str) -> str:
    out = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def _clean_reading_candidate(raw_inside_paren: str) -> str | None:
    """括弧内の最初の区切り（読点・スペース・セミコロン・英名区切り）から読みを抽出する。"""
    # 例: "はいたせいぎょ、英: mutual exclusion" -> "はいたせいぎょ"
    head = re.split(r"[、,，;；/／・\s]", raw_inside_paren.strip(), maxsplit=1)[0]
    head = unicodedata.normalize("NFKC", head).strip()
    if not head:
        return None
    hira = katakana_to_hiragana(head)
    if not _VALID_READING_RE.match(hira):
        return None
    return hira


def _extract_short_definition(first_paragraph: str, domain_hint: str | None, max_len: int) -> str | None:
    """冒頭段落から簡潔な定義フレーズ（最大 max_len 字）を作る。"""
    # 先に括弧内（読み仮名・英名など）を取り除いてから「〜は、」をマッチさせる
    stripped = re.sub(r"[（(][^()（）]{0,120}[)）]", "", first_paragraph)
    m = re.search(r"(?:とは|は)、?\s*([^。]{4,80})", stripped)
    snippet = m.group(1).strip() if m else ""
    snippet = re.sub(r"\s+", " ", snippet).strip(" 、,。")
    if domain_hint and snippet:
        ann = f"[{domain_hint}] {snippet}"
    elif domain_hint:
        ann = f"[{domain_hint}]"
    elif snippet:
        ann = snippet
    else:
        return None
    # SKK の区切り文字 `/` `;` を除去
    ann = ann.replace("/", "・").replace(";", "：")
    if len(ann) > max_len:
        ann = ann[:max_len].rstrip(" 、,・")
    return ann if ann else None


def extract_wiki_entry(
    title: str,
    text: str,
    cfg: WikiFilterConfig | None = None,
) -> tuple[str, str, str | None] | None:
    """1 記事から `(reading, surface, annotation)` を抽出する。基準未達なら `None`。"""
    cfg = cfg or WikiFilterConfig()
    if not title or not text or len(text) < cfg.min_article_chars:
        return None

    title_norm = unicodedata.normalize("NFKC", title).strip()
    if _NAMESPACE_RE.match(title_norm) or _DATE_OR_YEAR_RE.match(title_norm):
        return None
    if any(bad in title_norm for bad in _DISALLOWED_TITLE_SUBSTRS):
        return None

    domain_hint: str | None = None
    surface = title_norm
    m_dom = _PAREN_DOMAIN_RE.match(title_norm)
    if m_dom:
        surface = m_dom.group(1).strip()
        domain_hint = m_dom.group(2).strip()
        if any(bad in domain_hint for bad in _DISALLOWED_TITLE_SUBSTRS):
            return None

    if not (cfg.min_surface_len <= len(surface) <= cfg.max_surface_len):
        return None
    if not _VALID_SURFACE_RE.match(surface):
        return None
    if _PURE_HIRAGANA_RE.match(surface):
        return None

    first_para = text.split("\n", 1)[0].strip()
    if len(first_para) < 20:
        return None

    # 記事冒頭付近に見出し語が現れない場合（リダイレクト残骸・タイトル不整合）を除外
    head_window = unicodedata.normalize("NFKC", first_para[: max(40, len(surface) * 3)])
    if surface not in head_window:
        return None

    # 読み抽出: 冒頭括弧から取得し、なければ純カタカナ語のみカタカナ→ひらがな変換
    reading: str | None = None
    m_paren = _FIRST_PAREN_RE.search(first_para[: min(len(first_para), 120)])
    if m_paren:
        reading = _clean_reading_candidate(m_paren.group(1))
    if reading is None and _PURE_KATAKANA_RE.match(surface):
        cand_hira = katakana_to_hiragana(surface.replace("・", ""))
        if _VALID_READING_RE.match(cand_hira):
            reading = cand_hira

    if reading is None:
        return None
    if not (cfg.min_reading_len <= len(reading) <= cfg.max_reading_len):
        return None

    # 表記と読みの極端な長さ不整合（誤抽出・誤記）を排除
    if len(reading) > len(surface) * 4 + 2:
        return None
    if len(reading) * 3 < len(surface):
        return None
    if cfg.skip_pure_kana_identity and reading == surface:
        return None

    annotation = _extract_short_definition(first_para, domain_hint, cfg.max_annotation_len)
    return reading, surface, annotation


def build_wiki_skk_dict(
    out_path: str | Path,
    dataset_name: str = "wikimedia/wikipedia",
    dataset_config: str = "20231101.ja",
    max_articles: int | None = None,
    cfg: WikiFilterConfig | None = None,
) -> int:
    """Hugging Face の日本語 Wikipedia からフィルタ済み SKK 辞書ファイルを生成する。"""
    from datasets import load_dataset

    cfg = cfg or WikiFilterConfig()
    ds = load_dataset(dataset_name, dataset_config, split="train", streaming=True)

    by_reading: dict[str, list[tuple[str, str | None]]] = {}
    seen_pairs: set[tuple[str, str]] = set()
    scanned = 0
    kept = 0

    for row in ds:
        scanned += 1
        res = extract_wiki_entry(row.get("title", ""), row.get("text", ""), cfg)
        if res is not None:
            reading, surface, ann = res
            key = (reading, surface)
            if key not in seen_pairs:
                seen_pairs.add(key)
                by_reading.setdefault(reading, []).append((surface, ann))
                kept += 1
        if scanned % 50_000 == 0:
            print(f"[wiki_dict] scanned={scanned:,} kept={kept:,}")
        if max_articles is not None and scanned >= max_articles:
            break

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(";; suzuri-nn filtered Japanese Wikipedia SKK dictionary\n")
        f.write(";; okuri-nasi entries.\n")
        for reading in sorted(by_reading.keys()):
            items = []
            for surface, ann in by_reading[reading]:
                items.append(f"{surface};{ann}" if ann else surface)
            f.write(f"{reading} /{'/'.join(items)}/\n")

    print(f"[wiki_dict] done: scanned={scanned:,}, kept={kept:,} -> {out_file}")
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean SKK dictionary from Japanese Wikipedia")
    parser.add_argument("--out", type=str, default="data/skk_dicts/SKK-JISYO.wiki.clean")
    parser.add_argument("--max-articles", type=int, default=None)
    parser.add_argument("--min-chars", type=int, default=400)
    args = parser.parse_args()
    cfg = WikiFilterConfig(min_article_chars=args.min_chars)
    build_wiki_skk_dict(args.out, max_articles=args.max_articles, cfg=cfg)


if __name__ == "__main__":
    main()
