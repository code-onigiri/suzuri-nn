# suzuri-nn

Pure-Rust・**外部クレート依存ゼロ**で動作する、外部辞書駆動（SKK 辞書）の日本語かな漢字変換ニューラルエンジン & 学習パイプラインです。

## 特徴

- **Pure-Rust / Zero External Crates**: 推論コア（`src/`）は標準ライブラリのみで完結。AVX-VNNI (`vpdpbusd`) / AVX2 + BFS 層別バッチ Trie による高速 INT8 推論を実装。
- **完全外部辞書駆動 & 未知語耐性**:
  - 外部 SKK 辞書をそのまま利用し、`<UNK>` ゼロ・ハルシネーションゼロ。
  - 実行時に `add_user_word` / `load_user_skk_dict` で未知語や専門用語をモデル再学習なしで即座に追加可能。
  - 確定履歴から頻度＋文脈類似度で自動学習する **`AutoMemory`** と、直近文書内の既出語を優先する **`doc_repeat`** を内蔵。
- **2 段階ハイブリッド構成 (`v7`)**:
  - **Stage 0/1**: 外部 SKK 辞書＋数詞文法＋表層 N-gram 後悔値枝刈り＋双方向読み Transformer (`SuzuriV6Lattice`, `SZNN0006` INT8, 5.78 MB)＋厳密異表記 Lazy A* K-Best。
  - **Stage 2**: 8 層 Gated DeltaNet 言語モデル (`SuzuriDeltaLm`, 21.75M, `SZNN0005` INT8, 22.34 MB, 2.42B 日本語トークン WSD + `z-loss` + Cooldown + EMA 学習) による文脈リランク。

## ベンチマーク（`v7`, 1-thread CPU）

AJIMEE-Bench v2（`run_eval.py --normalize-width`, `SUZURI_INNER_THREADS=1`, Intel Core i5-1235U）での計測結果：

| 分割 | `v6` Acc@1 (MinCER) | **`v7` Acc@1 (MinCER)** | Cold p50 | Peak RSS (`VmHWM`) |
|---|---:|---:|---:|---:|
| `legacy_v1` (200) | 74.00% (3.19%) | **77.00% (2.69%)** | 44.0 ms | 167.5 MB |
| `v2/dev` (298) | 65.44% (4.72%) | **70.13% (4.21%)** | 51.6 ms | 167.4 MB |
| `v2/test` (130) | 57.69% (6.07%) | **63.85% (4.76%)** | 55.7 ms | 167.4 MB |
| **全 628 問** | **66.56% (4.51%)** | **71.02% (3.84%)** | **49.8 ms** | **167.6 MB** |

## クイックスタート（`v0.7.0` リリースアセット使用）

[GitHub Releases (`v0.7.0`)](https://github.com/code-onigiri/suzuri-nn/releases/tag/v0.7.0) からモデル一式を取得し、以下のように配置します：

```bash
mkdir -p artifacts/v5_g1 artifacts/v7 artifacts/skk_dicts
# Releases から取得した各ファイルを配置（merged_v7.utf8.skk.gz は gunzip で展開）
#   artifacts/v5_g1/{tokenizer.sztk, dict.szdc}
#   artifacts/v7/{v7_clm_g3_ema.sznn, v7_lattice.sznn, ngram_v7.szng}
#   artifacts/skk_dicts/merged_v7.utf8.skk

# ユニットテスト
RUSTFLAGS="-C target-cpu=native" cargo test --release --lib

# 未知語・ユーザー辞書・AutoMemory・doc_repeat の動作確認
RUSTFLAGS="-C target-cpu=native" cargo run --release --example verify_v6_unknown -- --v7
```

## ディレクトリ構成

- `src/` — Pure-Rust 推論コア（Tokenizer, SKK 辞書ローダ, Lattice, Surface N-gram, `SuzuriV6Lattice`, `SuzuriDeltaLm`, `AutoMemory`, `SuzuriV6Pipeline`）
- `examples/` — 評価・ベンチマーク・N-gram / DAG 構築・誤答犯人分解 (`blame_v6`)・未知語耐性検証 (`verify_v6_unknown`)
- `train/` — PyTorch / Modal 学習パイプライン（多ソースコーパス生成、WSD + `z-loss` + EMA CLM 学習、Stage 1 DAG CRF 学習、INT8 エクスポータ）
- `DESIGN.md` — 初期アーキテクチャ設計書

## ライセンス（Licensing）

`suzuri-nn` はコード・学習済みモデル・外部辞書でライセンスを明確に分離しています。詳細な帰属表記は [`NOTICE`](./NOTICE) を参照してください。

| コンポーネント | ライセンス | 備考 |
|---|---|---|
| **ソースコード** (`src/`, `examples/`, `train/`) | **`MIT OR Apache-2.0`** | [`LICENSE-MIT`](./LICENSE-MIT) / [`LICENSE-APACHE`](./LICENSE-APACHE)（外部クレート依存ゼロ） |
| **学習済みモデル・統計ファイル** (`v7_clm_g3_ema.sznn`, `v7_lattice.sznn`, `ngram_v7.szng`, `tokenizer.sztk`, `dict.szdc`, `SKK-JISYO.v7-extra`) | **`Apache-2.0`** | ODC-By 1.0 (`FineWeb-2`, `FineWeb-2-Edu-Japanese`)・CC-BY-SA 4.0 (`Wikipedia ja`)・Apache-2.0 (`p1atdev/open2ch`, `SudachiDict-core`)・CC-BY-4.0 (`llm-jp-instructions`) 等から学習・生成 |
| **同梱外部 SKK 辞書** (`merged_v7.utf8.skk`, Release 添付) | **`GPL-3.0-or-later`** | [`LICENSES/GPL-3.0.txt`](./LICENSES/GPL-3.0.txt)。`skk-dev/dict` (GPL-2.0-or-later / PD)＋日本語 Wikipedia 見出し (CC-BY-SA 4.0, GPL-3.0 互換)＋`SKK-JISYO.v7-extra` (Apache-2.0)。実行時に外部ファイルとして読み込むため、エンジン本体（`MIT OR Apache-2.0`）とは独立しており、任意の独自 SKK 辞書へ差し替え可能です |
