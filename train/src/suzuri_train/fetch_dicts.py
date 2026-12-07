"""SKK 公式辞書 (`skk-dev/dict`) の全拡張辞書取得・統合ビルダー。"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path
import urllib.request

from .skk_dict import SkkDictionary

SKK_DICT_BASE_URL = "https://skk-dev.github.io/dict"

# SKK-JISYO.L を基盤に、公式の主要・専門・固有名詞拡張辞書を網羅
DEFAULT_SKK_DICTS: list[tuple[str, str]] = [
    ("SKK-JISYO.L", "system"),
    ("SKK-JISYO.jinmei", "jinmei"),
    ("SKK-JISYO.fullname", "fullname"),
    ("SKK-JISYO.geo", "geo"),
    ("SKK-JISYO.station", "station"),
    ("SKK-JISYO.law", "law"),
    ("SKK-JISYO.propernoun", "propernoun"),
    ("SKK-JISYO.assoc", "assoc"),
    ("SKK-JISYO.edict2", "edict2"),
    ("SKK-JISYO.itaiji", "itaiji"),
    ("SKK-JISYO.okinawa", "okinawa"),
    ("SKK-JISYO.china_taiwan", "china_taiwan"),
]


def download_skk_dicts(
    out_dir: str | Path,
    dict_list: list[tuple[str, str]] | None = None,
    force: bool = False,
) -> list[tuple[Path, str]]:
    """`skk-dev.github.io/dict` から `.gz` を取得して展開保存する。"""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    specs = dict_list or DEFAULT_SKK_DICTS
    fetched: list[tuple[Path, str]] = []

    for filename, source_tag in specs:
        dest = target_dir / filename
        if dest.exists() and not force:
            fetched.append((dest, source_tag))
            continue
        url = f"{SKK_DICT_BASE_URL}/{filename}.gz"
        print(f"Downloading {url} ...")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "suzuri-nn/0.1"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                compressed = resp.read()
            raw = gzip.decompress(compressed)
            dest.write_bytes(raw)
            fetched.append((dest, source_tag))
        except Exception as exc:
            print(f"  [warn] failed to fetch {filename}: {exc}")
    return fetched


def load_merged_skk_dicts(
    dict_dir: str | Path, extra_paths: list[str | Path] | None = None
) -> SkkDictionary:
    """ディレクトリ内の取得済み SKK 辞書および追加辞書（Wikipedia 辞書等）を統合する。"""
    skk = SkkDictionary()
    base = Path(dict_dir)
    for filename, source_tag in DEFAULT_SKK_DICTS:
        p = base / filename
        if p.exists():
            added = skk.merge_file(p, source=source_tag)
            print(f"Loaded {filename} ({source_tag}): +{added:,} entries")
    for extra in extra_paths or []:
        ep = Path(extra)
        if ep.exists():
            added = skk.merge_file(ep, source="wiki_or_custom")
            print(f"Loaded extra {ep.name}: +{added:,} entries")
    print(f"Total merged SKK entries: {skk.total_entries():,}")
    return skk


def main() -> None:
    parser = argparse.ArgumentParser(description="Download SKK-JISYO.L and extension dicts")
    parser.add_argument("--out-dir", type=str, default="data/skk_dicts")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    download_skk_dicts(args.out_dir, force=args.force)


if __name__ == "__main__":
    main()
