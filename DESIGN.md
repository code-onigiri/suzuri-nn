# `suzuri-nn` アーキテクチャ & 開発設計書

`suzuri-nn` は、外部辞書駆動・超低遅延・省メモリ（600 MB 以内）で動作する IME 向け **汎用コンテキストリランカー & 自動記憶ニューラルエンジン** です。

## 1. 設計思想と非目標（Non-Goals）

### 重視する 4 つの柱
1. **文脈判断（最大 4,000 字・不連続耐性）**:
   Linux（Wayland / X11）では `surrounding_text` が取得できなかったり、フォーカス移動で文脈が飛んだりすることが頻繁にある。そのため「直前の連続文脈」と「最大 4,000 字の不連続・順不同 OK な広域文脈（確定履歴や周辺断片）」の **2 系統ハイブリッド** で文脈を理解する。
2. **汎用候補リランク**:
   SKK のような単語・送りあり変換から、文節 N-best・予測補完までそのまま受けられる汎用的な Candidate Set Reranking API を提供する。
3. **完全外部辞書依存（`<UNK>` ゼロ・専門用語対応）**:
   単語 ID 埋め込みを持たない。SKK-JISYO.L を基盤に専門用語辞書を何十万語追加してもモデル再学習が不要。SKK 辞書の `; アノテーション` もオプショナル特徴として活用し、初見の専門用語をゼロショットで文脈照合する。
4. **未知語対応 & 自動記憶**:
   複雑なオンライン勾配更新は行わず、**「多く選択した語が安定して高めに出る（時間減衰付き対数頻度）」＋「どの文脈で選んだか（マルチプロトタイプ文脈類似度）」＋「辞書にない未知語の自動候補注入」** で壊れにくく実用的な記憶を実現する。

### 非目標（やらないこと）
- **かな漢字変換の自己回帰生成**: 候補生成は `suzuri-ime`（外部辞書 + 自動記憶）が担い、`suzuri-nn` はハルシネーションゼロのスコアリングと記憶に専念する。

---

## 2. システム全体像と責務分担

```text
                       ┌───────────────────────────────────────────────┐
                       │                 suzuri-ime                    │
                       │  外部辞書 (SKK-JISYO.L + 専門辞書) / UI / I/O │
                       └───────────────┬───────────────▲───────────────┘
                 ContextInput +        │               │ ScoredCandidate[]
                 Candidate[] / Commit  │               │ (リランク結果)
                       ┌───────────────▼───────────────┴───────────────┐
                       │            suzuri-nn (Rust Core)              │
                       │                                               │
                       │  ┌─────────────────┐   ┌───────────────────┐  │
                       │  │ Fast Local      │   │ Slow Global       │  │
                       │  │ Gated DeltaNet  │   │ Topic Slots       │  │
                       │  │ (連続直前文脈)  │   │ (〜4000字・順不同) │  │
                       │  └────────┬────────┘   └─────────┬─────────┘  │
                       │           └──────────┬───────────┘            │
                       │                      ▼                        │
                       │            [統合文脈ベクトル c]                │
                       │                      │                        │
                       │  ┌───────────────────┼─────────────────────┐  │
                       │  ▼                   ▼                     ▼  │
                       │ [事前計算辞書]   [未知語即時]         [自動記憶]│
                       │ (.szdc INT8     (Candidate         (頻度+文脈 │
                       │  mmapキャッシュ) Encoder)           +未知語注入)│
                       │  └───────────────────┬─────────────────────┘  │
                       │                      ▼                        │
                       │        [2段階リランカー (Stage1 + Set-Attn)]   │
                       └───────────────────────────────────────────────┘
```

---

## 3. モデルアーキテクチャ詳細

Python（学習: PyTorch / Colab / Modal）と Rust（推論: 純 Rust + AVX2/VNNI 指向）で **完全一致する数式** を定義する。

### 3.1 モデルサイズプリセット

| パラメータ | `tiny`（ローカル CPU 検証） | `base`（v3 本番） | 役割 |
| :--- | :---: | :---: | :--- |
| `vocab_size` | 4,096 | **16,384** | 特殊トークン + 256 UTF-8 bytes + 全単漢字強制収録 + サブワード |
| `d_model` | 128 | 256 | 文脈エンコーダ隠れ次元 |
| `d_embed` | 64 | 128 | 文脈・候補・自動記憶の共通埋め込み次元 |
| `mrl_dims` | `[32, 64]` | `[32, 64, 128]` | Matryoshka 多段階次元 |
| `n_fast_layers` | 2 | 4 | Fast Local (Gated DeltaNet) 層数（左文脈専用） |
| `n_fast_heads` | 4 (`head_dim=32`) | 8 (`head_dim=32`) | DeltaNet ヘッド数 |
| `n_global_slots` | 4 | 8 | 広域 4,000 字トピックスロット数 |
| `n_cand_layers` | 2 | 2 | Candidate Encoder (Depthwise Conv) 層数 |
| `n_rerank_layers` | 1 | 2 | Stage 2 Set-Attention 層数 |
| `n_cross_heads` | 4 | 4 | Stage 2 Multi-Head Cross-Attention ヘッド数 |
| `max_local_mem_tokens` | 16 | 32 | Stage 2 が直接参照するカーソル直前隠れ状態列長 |
| `stage1_topk` | 16 | 16 | Stage 2 へ渡すオンライン上位候補数 |
| パラメータ数 / INT8 | ~1.5M (~1.6 MB) | **8.06M (8.30 MB)** | |
| CPU 実測レイテンシ | < 0.5 ms | **0.65–2.42 ms (平均 1.59 ms)** | Alder Lake CPU・Stage 2 ON |

### 3.2 トークナイザ（単漢字強制収録 Byte-Fallback Subword `SZTK0003`）
- `0`: `<PAD>`, `1`: `<BOS>`, `2`: `<EOS>`
- `3`: `<SEP_OKURI>`（表記 / 送り仮名区切り）, `4`: `<SEP_ANN>`（注釈区切り）, `5`: `<BREAK>`（境界）
- `6..10`: 候補種別トークン (`<KIND_WORD>`, `<KIND_SINGLE_KANJI>`, `<KIND_OKURI_ARI>`, `<KIND_PROPER>`, `<KIND_MEMORY>`)
- `11..266`: Raw UTF-8 Bytes (`0x00..0xFF`)
- `267..16383`: **SKK 統合辞書・コーパスの単文字（7,851 文字、SKK 辞書表記文字カバレッジ 100.000%）を最優先収録**し、残り枠を純粋頻度 `cnt` 降順の 2〜4 文字サブワードで埋める。

未知の漢字・専門記号・絵文字でも自動的に UTF-8 バイト列へフォールバックし、`<UNK>` を一切発生させない。左文脈は `encode_tail` によりカーソル直前の末尾側（最大 64 トークン）を必ず保持する。

### 3.3 Fast Local Stream（左文脈専用 Gated DeltaNet）＋ 独立 `RightEncoder`
連続した直前テキスト `local_left` をカーソル直前トークンで $O(1)$ 増分更新する線形 RNN ブロック。右文脈は左状態を汚染しない独立の軽量 `RightEncoder`（Depthwise Conv1D + Attentive Pooling + `no_right`）で処理する。

各ヘッド $h \in \{1, \dots, H\}$ は状態行列 $S_t \in \mathbb{R}^{d_h \times d_h}$ を保持する：
1. $q_t, k_t = \text{L2Norm}(\text{SiLU}(W_{q,k} x_t))$、$v_t = W_v x_t$。
2. 忘却ゲート $\alpha_t = \sigma(W_\alpha x_t + b_\alpha)$、更新率 $\beta_t = \sigma(W_\beta x_t + b_\beta)$。
3. **Gated Delta Rule 更新**:
   $$S_t = \alpha_t S_{t-1} + \beta_t (v_t - \alpha_t S_{t-1} k_t) k_t^\top$$
4. 出力 $o_t = (S_t q_t) \odot \text{SiLU}(W_g x_t)$ に射影と SwiGLU FFN（Pre-RMSNorm）を適用し、直近最大 32 トークンの隠れ状態列 $H_{\text{local}}$ をリングバッファ保持して Stage 2 Cross-Attention へ渡す。

**Linux 対応 ＆ 超低遅延のポイント**:
- `LocalStateCache` が直前の `local_left` トークン列・状態行列・直近 32 隠れ状態リングをキャッシュし、同一または追記入力時は差分トークンだけ進める。
- AVX2 + FMA の INT8/FP32 SIMD カーネルと合わせて、`base` v3 でも Stage 2 ON で **0.65–2.42 ms**（AJIMEE-Bench 617 語平均 **1.59 ms/語**、Alder Lake CPU 実測）で完了する。

### 3.4 Slow Global Stream（最大 4,000 字・順不同耐性）
1. 最大 4,000 字の確定履歴・周辺スニペットを 64 文字チャンク（最大 64 チャンク ≒ 4,096 字）に正規化。
2. 各チャンクを軽量エンコーダ（Embedding + Depthwise Conv1D + Attentive Pooling）でチャンクベクトル $g_j \in \mathbb{R}^{d_{\text{model}}}$ に圧縮。
3. **位置埋め込みを持たない** Perceiver 型 Cross-Attention により、学習可能な 8 個のトピッククエリ $Q_{\text{slot}}$ でチャンク集合 $\{g_j\}$ を集約し、平均ベクトル $h_{\text{slow}}$ と **8 個の個別トピックスロット列 $S_{\text{global}}$** を得る（$S_{\text{global}}$ も Stage 2 文脈メモリ列へ供給）。
4. 読み（`query_reading`）は Depthwise Conv1D + Attentive Pooling（`QueryEncoder`）でエンコードする。

### 3.5 Candidate Encoder & 事前計算辞書キャッシュ（`.szdc` / `SZDC0003`）
- 入力形式：`[KIND]` + `surface (<=24)` + `(<SEP_OKURI> okuri <=8)` + `(<SEP_ANN> annotation <=28)`
  - 単漢字音読み・送りあり動詞/形容詞・熟語・専門語を構造的に識別する。
- 2 層 Depthwise-Separable Conv1D + Attentive Pooling + L2 正規化 (`x / max(||x||, eps)`) → $e_i \in \mathbb{R}^{d_{\text{embed}}}$。
- **事前計算トリック**: SKK 全 11 拡張辞書 + クリーン Wikipedia 辞書（計 499,176 語・頻出送り展開含む 523,803 ベクトル）と、**コーパス条件付き頻度テーブル（118,951 件、1 byte/entry）** をオフラインで `SZDC0003` に同梱。Stage 1 ではゼロコピー INT8 内積でフィルタする。

### 3.6 2 段階リランカー（Stage 2 Multi-Head Cross-Attention + KL 蒸留）
学習・検証・Rust 推論のすべてで以下の同一式を使用する（記憶は外付け分離）：
- **Stage 1**:
  $$s^{(1)}_i = \tau \langle c, e_i \rangle, \quad p_i = w_{\text{freq}} \cdot \text{freq\_prior}_i + w_{\text{rank}} \cdot \text{rank\_prior}_i$$
- **Stage 2（4-head Multi-Head Cross-Attention + 2 層 Set-Attention）**:
  オンライン上位 `stage1_topk=16` 候補ごとに $[e_i;\; c_{\text{query}}]$ をクエリとして文脈メモリ列 $M = [H_{\text{local}}(\le 32) + E_{\text{dist}};\; S_{\text{global}}(8) + e_{\text{glob}}]$ へ Cross-Attention を行い、抽出文脈 $a_i$ と 6 スカラー特徴 $[\text{zscore}(s^{(1)}_i), \text{freq\_prior}_i, \text{rank\_prior}_i, \text{is\_okuri}_i, \text{is\_single\_kanji}_i, \text{ann\_overlap}_i]$ を結合して Set-Attention 2 層を通す：
  $$\tilde{\Delta}_i = 8.0 \tanh(\text{head}(h_i) / 8.0), \quad \Delta_i = \tilde{\Delta}_i - \frac{1}{K}\sum_{j=1}^K \tilde{\Delta}_j$$
- **学習損失（v3）**:
  `sbintuitions/sarashina2.2-1b` (MIT License) による 2-View（IME / Full）LCP KV-cache オフライン蒸留を組み合わせ：
  $$\mathcal{L} = 0.5\,\mathcal{L}_{\text{MRL}} + \mathcal{L}_{\text{Stage2 CE}} + w_{\text{KL}} T^2\,\text{KL}_T(p_{\text{teacher}} \,\|\, p_{\text{student}})$$
  （教師 Top-3 外の誤ラベルは自動マスク、EMA `0.999` 管理）。
- **最終統合スコア**:
  $$s_{\text{total}, i} = s^{(1)}_i + p_i + \Delta_i + \text{MemoryBonus}(c, \text{cand}_i)$$

---

## 4. 自動記憶（`AutoMemory`）設計

「多く選択した時高めに出る」＋「文脈に応じた使い分け」＋「未知語の自動記憶」を、過学習や破綻のない決定論的アルゴリズムで実現する。

### スコア式
$$\text{MemoryBonus}(c, w) = \alpha \cdot \log(1 + \text{count}_{\text{decay}}(w)) + \beta \cdot \max_{p \in P(w)} \max(0, \langle c, p \rangle) \cdot \min\left(1, \frac{\text{count}_{\text{decay}}(w)}{3}\right)$$

- **時間減衰付き選択回数**:
  前回更新から $\Delta t$ 秒経過したとき、半減期 $T_{1/2}$（デフォルト 30 日）で減衰させてから $+1$ する：
  $$\text{count}_{\text{decay}} \leftarrow \text{count}_{\text{decay}} \cdot 2^{-\Delta t / T_{1/2}} + 1$$
- **マルチプロトタイプ文脈記憶 $P(w)$**:
  1 単語あたり最大 4 個の代表文脈ベクトル（INT8 量子化）を保持。新しい確定文脈 $c$ が既存プロトタイプと類似していれば EMA 更新、遠ければ新スロット追加（満杯なら最弱スロットを置換）。
- **未知語の自動候補供給**:
  外部辞書に存在しない表記をユーザーが確定すると、`AutoMemory` に記録され、次回以降同じ読みで自動的に候補リストへ注入される。
- **メモリ上限**:
  デフォルト最大 100,000 エントリ（約 30〜50 MB）で自動エビクションし、600 MB 予算を厳守する。

---

## 5. バイナリフォーマット仕様

### 5.1 モデル重みフォーマット（`.sznn` / `SZNN0003`）
- Magic: `b"SZNN0003"` (8 bytes)
- `vocab_fingerprint: u64` (8 bytes — `SZTK0003` との世代・語彙一致をロード時に厳格検証)
- `ModelConfig`: 14 個の `u32` (little-endian, 56 bytes)
- `tensor_count: u32` (little-endian)
- 各テンソルエントリ: `name_len (u16)`, `name (UTF-8)`, `dtype (0=F32 | 1=I8Row)`, `rank (u8)`, `dims ([u32; rank])`, `byte_len (u32)`, `payload`

### 5.2 事前計算辞書キャッシュ（`.szdc` / `SZDC0003`）
- Magic: `b"SZDC0003"` (8 bytes)
- `vocab_fingerprint: u64`, `d_embed: u16`, `entry_count: u32`, `freq_count: u32`, `flags: u16`
- Index Table: `entry_count` 個の `(key_hash: u64, scale: f32)`（厳密昇順ソート検証済み、二分探索 $O(\log N)$）
- Vector Slab: `entry_count × d_embed` の `i8` 配列
- Corpus Freq Table: `freq_count` 個の `(reading_surface_hash: u64, freq_u8: u8)`（厳密昇順ソート、1 byte/entry）

---

## 6. v3 実測ベンチマーク & メモリ実績

- **メモリ実測**: エンジン **83.60 MB**（`model.sznn` 8.30 MB + `dict.szdc` 74.40 MB + `tokenizer.sztk` 113 KB）+ 統合 SKK 辞書 499,176 語 **47.84 MB** = **合計 131.44 MB**（上限 600 MB に対し 4.5× 余裕）
- **ロード時間 / CPU 推論速度**: ロード **228 ms** / 推論 **0.65–2.42 ms**（AJIMEE-Bench 617 語平均 **1.59 ms/語**、Stage 2 ON）
- **PyTorch FP32 ⇄ Rust INT8 パリティ**: 5/5 Top-1 完全一致、`max|Δtotal| = 0.0265`
- **Val IME（右文脈なし 5,000 件）**: `prior 86.08% / 0.9168` → `S1 86.70% / 0.9183` → **S2 `87.78% / 0.9264`**（Hard 難問 696 件: `S1 34.34%` → **S2 `39.37% / 0.6174`**）
- **AJIMEE-Bench (`JWTD_v2` 200 問・617 語)**:
  - `Prior-Only (SKK rank)`: MinCER **11.04%** / Exact@1 **35.5%** / Span Top-1 **61.91%**
  - `Stage 1 Only`: MinCER **7.67%** / Exact@1 **43.0%** / Span Top-1 **70.66%**
  - **`Full v3 (Stage 1 + Stage 2)`**: MinCER **6.80%** / Exact@1 **49.5%** / Span Top-1 **74.07%** / Top-3 **94.49%** / MRR **0.8434**

---

## 7. 次フェーズ（v4）の明確な改善ポイント

1. **Stage 1 MRL の頻度二重計上の解消（最優先）**: v3 の `mrl_loss` は `prior_contrib` なしで学習したため、`h_query` 経由で `Stage 1` が文脈非依存の静的頻度バイアス（例: `感じ +5.3` vs `漢字 +3.1`、`履く +5.38` vs `吐く +4.28`）を二重学習し、Stage 2 が正しく文脈判定した `+0.97` / `+0.33` を押し潰すケースが確認された。`mrl_loss` に `prior_contrib.detach()` を加え、Stage 1 が純粋な文脈 PMI 残差のみを学ぶ設計へ改める。
2. **口語・技術会話コーパス追加 + 8-gram Decontamination**: おーぷん2ch 対話 / GitHub 日本語 Issue・PR 等を追加し、日常動詞・開発者語彙の文脈表現を強化（AJIMEE-Bench テスト文は 8-gram 除外）。
3. **学習高速化（`fla` `chunk_gated_delta_rule`）+ Hard-Negative Pairwise 微調整**: v3 EMA (`model_ema.pt`) から Warm-start + `hard_margin_weight` で難問の 2〜4 位落ちを直接押し上げる。
