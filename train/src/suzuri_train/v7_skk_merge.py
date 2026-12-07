"""merged.utf8.skk から誤変換誘発の単発算用数字・単発英字見出しを除去し、SKK-JISYO.v7-extra を統合する。"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import re

_RE_PURE_HIRA = re.compile(r"^[\u3041-\u3096]+$")


def merge_and_clean_skk(base_skk: Path, extra_skk: Path, out_skk: Path) -> dict[str, int]:
    okuri_ari_lines: list[str] = []
    nasi_map: dict[str, list[str]] = defaultdict(list)
    nasi_seen: dict[str, set[str]] = defaultdict(set)

    in_nasi = False
    removed_bogus = 0

    with open(base_skk, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if line.startswith(";; okuri-nasi entries"):
                in_nasi = True
                continue
            if line.startswith(";") or not line or " /" not in line:
                continue
            if not in_nasi:
                okuri_ari_lines.append(line)
                continue
            k, rest = line.split(" ", 1)
            pure_hira = bool(_RE_PURE_HIRA.match(k))
            for cand in rest.strip().strip("/").split("/"):
                if not cand:
                    continue
                surf = cand.split(";", 1)[0]
                if not surf:
                    continue
                # 純ひらがな読みにぶら下がる単発算用数字・単発ASCII英字 (例: いち->1, ご->5, すいそ->H) を除去
                # （数詞変換は文脈対応の ArabicNum 辺が担うため）
                if pure_hira and surf.isascii() and (surf.isdigit() or (len(surf) == 1 and surf.isalpha())):
                    removed_bogus += 1
                    continue
                if surf not in nasi_seen[k]:
                    nasi_seen[k].add(surf)
                    nasi_map[k].append(cand)

    added_extra = 0
    if extra_skk.exists():
        with open(extra_skk, "r", encoding="utf-8", errors="ignore") as f:
            for raw in f:
                line = raw.rstrip("\r\n")
                if line.startswith(";") or not line or " /" not in line:
                    continue
                k, rest = line.split(" ", 1)
                for cand in rest.strip().strip("/").split("/"):
                    surf = cand.split(";", 1)[0]
                    if surf and surf not in nasi_seen[k]:
                        nasi_seen[k].add(surf)
                        nasi_map[k].append(surf)
                        added_extra += 1

    out_skk.parent.mkdir(parents=True, exist_ok=True)
    with open(out_skk, "w", encoding="utf-8") as w:
        w.write(";; okuri-ari entries.\n")
        for ln in okuri_ari_lines:
            w.write(ln + "\n")
        w.write(";; okuri-nasi entries.\n")
        for k in sorted(nasi_map.keys()):
            if nasi_map[k]:
                w.write(f"{k} /{'/'.join(nasi_map[k])}/\n")

    stats = {
        "okuri_ari": len(okuri_ari_lines),
        "okuri_nasi_keys": len(nasi_map),
        "removed_bogus_ascii": removed_bogus,
        "added_extra_pairs": added_extra,
    }
    print(f"[v7_skk_merge] {stats} -> {out_skk}")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base_skk", type=Path)
    ap.add_argument("extra_skk", type=Path)
    ap.add_argument("out_skk", type=Path)
    args = ap.parse_args()
    merge_and_clean_skk(args.base_skk, args.extra_skk, args.out_skk)


if __name__ == "__main__":
    main()
