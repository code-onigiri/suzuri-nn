//! 汎用候補リランキングおよび自動記憶の公開データ型 (v3)。

/// 候補の出自（外部辞書・ユーザー辞書・自動記憶など）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CandidateSource {
    /// SKK-JISYO.L などのシステム辞書
    SystemDict = 0,
    /// 専門用語辞書などの拡張辞書
    DomainDict = 1,
    /// ユーザー手動登録辞書
    UserDict = 2,
    /// `suzuri-nn` 自動記憶から供給された候補（未知語含む）
    AutoMemory = 3,
    /// その他外部ソース
    External = 4,
}

/// 候補の語彙種別（音読み単漢字 / 送りあり動詞・形容詞 / 熟語・一般語 / 固有名詞・専門語 / 未知語）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CandidateKind {
    Word = 0,
    SingleKanji = 1,
    OkuriAri = 2,
    ProperNoun = 3,
    AutoMemory = 4,
}

impl CandidateKind {
    pub fn infer(surface: &str, okuri: Option<&str>, source: CandidateSource) -> Self {
        if source == CandidateSource::AutoMemory {
            return Self::AutoMemory;
        }
        if okuri.is_some_and(|o| !o.is_empty()) {
            return Self::OkuriAri;
        }
        if source == CandidateSource::DomainDict {
            return Self::ProperNoun;
        }
        let mut chars = surface.chars();
        if let (Some(ch), None) = (chars.next(), chars.next())
            && is_cjk_ideograph(ch)
        {
            return Self::SingleKanji;
        }
        Self::Word
    }
}

pub fn is_cjk_ideograph(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2A6DF | 0x3005
    )
}

/// 推論時に渡される文脈入力。
#[derive(Debug, Clone, Default)]
pub struct ContextInput<'a> {
    /// カーソル直前の連続テキスト（取得不能・フォーカス移動直後なら `None`）
    pub local_left: Option<&'a str>,
    /// カーソル直後の連続テキスト（取得できれば独立 RightEncoder で活用）
    pub local_right: Option<&'a str>,
    /// 最大 4,000 字相当の文脈断片（確定履歴や周辺テキスト、順不同・不連続 OK）
    pub global_chunks: &'a [&'a str],
    /// 現在の入力読み（例: `"はく"`, `"はいた"`, `"かんじ"`, `"かk"`）
    pub query_reading: &'a str,
}

/// リランク対象の 1 候補。
#[derive(Debug, Clone)]
pub struct Candidate<'a> {
    /// 変換表記（例: `"吐く"`, `"白"`, `"排他制御"`）
    pub surface: &'a str,
    /// 送り仮名部分（送りあり展開時のみ、例: `Some("く")` / `Some("いた")`）
    pub okuri: Option<&'a str>,
    /// 候補に対応する読み（省略時は `ContextInput::query_reading` を使用）
    pub reading: Option<&'a str>,
    /// SKK の `; 注釈` や分野タグなどの補助説明（任意）
    pub annotation: Option<&'a str>,
    /// 外部辞書順位由来の事前スコア (`0.0..=1.0`)
    pub prior_score: f32,
    /// コーパス条件付き頻度事前スコア (`0.0..=1.0`, `None` なら `.szdc` 格納値または `prior_score` へバックオフ)
    pub freq_prior: Option<f32>,
    /// 候補の出自
    pub source: CandidateSource,
    /// 候補の語彙種別
    pub kind: CandidateKind,
}

impl<'a> Candidate<'a> {
    pub fn new(surface: &'a str) -> Self {
        let kind = CandidateKind::infer(surface, None, CandidateSource::SystemDict);
        Self {
            surface,
            okuri: None,
            reading: None,
            annotation: None,
            prior_score: 0.0,
            freq_prior: None,
            source: CandidateSource::SystemDict,
            kind,
        }
    }

    pub fn with_okuri(mut self, okuri: &'a str) -> Self {
        self.okuri = if okuri.is_empty() { None } else { Some(okuri) };
        self.kind = CandidateKind::infer(self.surface, self.okuri, self.source);
        self
    }

    pub fn with_annotation(mut self, annotation: &'a str) -> Self {
        self.annotation = if annotation.is_empty() {
            None
        } else {
            Some(annotation)
        };
        self
    }

    pub fn with_prior(mut self, prior: f32) -> Self {
        self.prior_score = if prior.is_finite() { prior } else { 0.0 };
        self
    }

    pub fn with_freq_prior(mut self, freq_prior: f32) -> Self {
        self.freq_prior = if freq_prior.is_finite() {
            Some(freq_prior.clamp(0.0, 1.0))
        } else {
            None
        };
        self
    }

    pub fn with_source(mut self, source: CandidateSource) -> Self {
        self.source = source;
        self.kind = CandidateKind::infer(self.surface, self.okuri, self.source);
        self
    }

    pub fn with_kind(mut self, kind: CandidateKind) -> Self {
        self.kind = kind;
        self
    }
}

/// リランク結果の 1 エントリ。
#[derive(Debug, Clone)]
pub struct ScoredCandidate {
    pub surface: String,
    pub okuri: Option<String>,
    pub reading: Option<String>,
    pub annotation: Option<String>,
    pub source: CandidateSource,
    pub kind: CandidateKind,
    pub original_index: Option<usize>,
    pub total_score: f32,
    pub stage1_score: f32,
    pub stage2_delta: f32,
    pub neural_score: f32,
    pub memory_bonus: f32,
    pub prior_contrib: f32,
}

/// ユーザーが確定したときのフィードバック情報。
#[derive(Debug, Clone)]
pub struct CommitEvent<'a> {
    pub context: ContextInput<'a>,
    pub chosen_surface: &'a str,
    pub annotation: Option<&'a str>,
    pub timestamp_secs: u64,
}

/// モデル構造ハイパーパラメータ (v3)。Python 学習側と完全一致する。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub d_embed: usize,
    pub n_fast_layers: usize,
    pub n_fast_heads: usize,
    pub n_global_slots: usize,
    pub n_cand_layers: usize,
    pub n_rerank_layers: usize,
    pub max_global_chunks: usize,
    pub max_chunk_tokens: usize,
    pub max_cand_tokens: usize,
    pub stage1_topk: usize,
    /// Stage 2 Cross-Attention で参照する直近 Local トークン数上限 (v3: 32)
    pub max_local_mem_tokens: usize,
    /// Stage 2 Cross-Attention のヘッド数 (v3: 4)
    pub n_cross_heads: usize,
}

impl ModelConfig {
    /// ローカル CPU 検証・テスト向けプリセット (~2M params)
    pub fn tiny() -> Self {
        Self {
            vocab_size: 4096,
            d_model: 128,
            d_embed: 64,
            n_fast_layers: 2,
            n_fast_heads: 4,
            n_global_slots: 4,
            n_cand_layers: 2,
            n_rerank_layers: 1,
            max_global_chunks: 64,
            max_chunk_tokens: 96,
            max_cand_tokens: 64,
            stage1_topk: 16,
            max_local_mem_tokens: 32,
            n_cross_heads: 4,
        }
    }

    /// Modal GPU 本番向け v3 プリセット (16k 単漢字強制語彙 + Cross-Attention, ~8.5M params, INT8 ~8.5MB)
    pub fn base() -> Self {
        Self {
            vocab_size: 16384,
            d_model: 256,
            d_embed: 128,
            n_fast_layers: 4,
            n_fast_heads: 8,
            n_global_slots: 8,
            n_cand_layers: 2,
            n_rerank_layers: 2,
            max_global_chunks: 64,
            max_chunk_tokens: 96,
            max_cand_tokens: 64,
            stage1_topk: 16,
            max_local_mem_tokens: 32,
            n_cross_heads: 4,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.vocab_size < 267 || self.vocab_size > 262_144 {
            return Err(format!("invalid vocab_size: {}", self.vocab_size));
        }
        if self.d_model == 0 || self.d_model > 4096 {
            return Err(format!("invalid d_model: {}", self.d_model));
        }
        if self.d_embed == 0 || self.d_embed > 2048 {
            return Err(format!("invalid d_embed: {}", self.d_embed));
        }
        if self.n_fast_heads == 0 || self.d_model % self.n_fast_heads != 0 {
            return Err(format!(
                "d_model ({}) must be divisible by n_fast_heads ({})",
                self.d_model, self.n_fast_heads
            ));
        }
        if self.n_cross_heads == 0 || self.d_embed % self.n_cross_heads != 0 {
            return Err(format!(
                "d_embed ({}) must be divisible by n_cross_heads ({})",
                self.d_embed, self.n_cross_heads
            ));
        }
        if self.max_local_mem_tokens == 0 || self.max_local_mem_tokens > 128 {
            return Err(format!(
                "invalid max_local_mem_tokens: {}",
                self.max_local_mem_tokens
            ));
        }
        if self.n_fast_layers > 32
            || self.n_global_slots == 0
            || self.n_global_slots > 64
            || self.n_cand_layers > 16
            || self.n_rerank_layers > 16
        {
            return Err("layer/slot counts out of valid bounds".to_string());
        }
        Ok(())
    }

    pub fn head_dim(&self) -> usize {
        debug_assert!(self.n_fast_heads > 0 && self.d_model % self.n_fast_heads == 0);
        self.d_model / self.n_fast_heads
    }

    pub fn cross_head_dim(&self) -> usize {
        debug_assert!(self.n_cross_heads > 0 && self.d_embed % self.n_cross_heads == 0);
        self.d_embed / self.n_cross_heads
    }
}

/// リランクおよび自動記憶のチューニング設定。
#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Stage 2 Cross-Attention + Set-Attention リランカーを有効にするか
    pub enable_stage2: bool,
    pub memory_freq_alpha: f32,
    pub memory_ctx_beta: f32,
    pub memory_half_life_secs: f64,
    pub memory_min_inject_count: f32,
    pub memory_max_entries: usize,
    pub inject_memory_candidates: bool,
    pub max_injected_candidates: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            enable_stage2: true,
            memory_freq_alpha: 0.65,
            memory_ctx_beta: 0.65,
            memory_half_life_secs: 30.0 * 24.0 * 3600.0,
            memory_min_inject_count: 0.35,
            memory_max_entries: 100_000,
            inject_memory_candidates: true,
            max_injected_candidates: 8,
        }
    }
}
