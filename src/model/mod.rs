//! `SuzuriModel` v3 本体と `.sznn` アーカイブ変換 (`SZNN0003`)。
//!
//! v3 の核心:
//! - Fast Local Stream (`Gated DeltaNet`) は左文脈専用。カーソル直前の最終トークンで `h_fast` を読み、
//!   さらに直近最大 32 トークンの各トークン隠れ状態列を増分リングで保持する。
//! - 右文脈は独立の `RightEncoder` でエンコード（右なしの通常 IME 入力時に左状態を汚染しない）。
//! - Slow Global Stream の 8 トピックスロットは個別列のまま保持し、Local 32 トークン列と合わせて
//!   Stage 2 Multi-Head Cross-Attention の Key/Value メモリ列 `ctx_mem` を構成する。

pub mod context;
pub mod delta_lm;
pub mod format;
pub mod ops;
pub mod reranker;
pub mod v6_lattice;
pub mod v6_reranker;

use std::collections::VecDeque;
use std::io;
use std::path::Path;

use crate::model::context::{
    FastContextState, FastDeltaNetLayer, QueryEncoder, RightEncoder, SlowGlobalEncoder,
};
use crate::model::format::{ModelArchive, RawTensor};
use crate::model::ops::{
    DeterministicRng, LinearWeight, l2_normalize_in_place, rms_norm_new,
};
use crate::model::reranker::{CandidateEncoder, Stage2SetReranker};
use crate::tokenizer::Tokenizer;
use crate::types::{CandidateKind, ContextInput, ModelConfig};

const NORM_EPS: f32 = 1e-5;
pub const MAX_LOCAL_LEFT_TOKENS: usize = 64;
pub const MAX_LOCAL_RIGHT_TOKENS: usize = 24;

/// トークン埋め込みテーブル（FP32 または行単位 INT8 量子化）。
#[derive(Debug, Clone)]
pub enum TokenEmbedding {
    F32 {
        vocab_size: usize,
        d_model: usize,
        data: Vec<f32>,
    },
    I8Row {
        vocab_size: usize,
        d_model: usize,
        data: Vec<i8>,
        scales: Vec<f32>,
    },
}

impl TokenEmbedding {
    pub fn lookup(&self, token_id: u32) -> Vec<f32> {
        match self {
            TokenEmbedding::F32 {
                vocab_size,
                d_model,
                data,
            } => {
                let id = (token_id as usize).min(vocab_size.saturating_sub(1));
                data[id * d_model..(id + 1) * d_model].to_vec()
            }
            TokenEmbedding::I8Row {
                vocab_size,
                d_model,
                data,
                scales,
            } => {
                let id = (token_id as usize).min(vocab_size.saturating_sub(1));
                let s = scales[id];
                data[id * d_model..(id + 1) * d_model]
                    .iter()
                    .map(|&q| q as f32 * s)
                    .collect()
            }
        }
    }

    pub fn lookup_seq(&self, ids: &[u32]) -> Vec<Vec<f32>> {
        ids.iter().map(|&id| self.lookup(id)).collect()
    }

    pub fn estimated_bytes(&self) -> usize {
        match self {
            TokenEmbedding::F32 { data, .. } => data.len() * 4,
            TokenEmbedding::I8Row { data, scales, .. } => data.len() + scales.len() * 4,
        }
    }
}

/// `local_left` の FastDeltaNet 状態＋直近最大 `max_local_mem_tokens` 個のトークン隠れ状態リング。
#[derive(Debug, Clone)]
pub struct LocalStateCache {
    pub vocab_fingerprint: u64,
    pub max_mem_tokens: usize,
    pub left_tokens: Vec<u32>,
    pub left_state: FastContextState,
    /// 古い順 -> 新しい順（最後尾がカーソル直前 dist=0）
    pub recent_hiddens: VecDeque<Vec<f32>>,
}

impl LocalStateCache {
    pub fn new(cfg: &ModelConfig, vocab_fingerprint: u64) -> Self {
        Self {
            vocab_fingerprint,
            max_mem_tokens: cfg.max_local_mem_tokens,
            left_tokens: Vec::new(),
            left_state: FastContextState::new(cfg),
            recent_hiddens: VecDeque::with_capacity(cfg.max_local_mem_tokens),
        }
    }

    pub fn clear(&mut self) {
        self.left_tokens.clear();
        self.left_state.reset();
        self.recent_hiddens.clear();
    }

    fn push_hidden(&mut self, h: Vec<f32>) {
        if self.recent_hiddens.len() >= self.max_mem_tokens {
            self.recent_hiddens.pop_front();
        }
        self.recent_hiddens.push_back(h);
    }
}

/// 文脈エンコード結果（Stage 1 用の単一ベクトル `context_vec` + Stage 2 Cross-Attention 用のメモリ列）。
#[derive(Debug, Clone)]
pub struct EncodedContext {
    /// Stage 1 内積用の L2 正規化文脈ベクトル `[d_embed]`
    pub context_vec: Vec<f32>,
    /// Stage 2 Cross-Attention 用の文脈メモリ列 `[L_ctx, d_embed]` (L_ctx <= 40)
    pub ctx_mem: Vec<Vec<f32>>,
    /// Stage 2 Cross-Attention クエリ条件付け用の読みベクトル `[d_embed]`
    pub query_embed: Vec<f32>,
}

/// `suzuri-nn` v3 ニューラルモデル本体。
#[derive(Debug, Clone)]
pub struct SuzuriModel {
    pub config: ModelConfig,
    pub vocab_fingerprint: u64,
    pub tok_embed: TokenEmbedding,
    pub fast_layers: Vec<FastDeltaNetLayer>,
    pub fast_no_local: Vec<f32>,
    pub right_encoder: RightEncoder,
    pub global_encoder: SlowGlobalEncoder,
    pub query_encoder: QueryEncoder,
    pub fusion_norm: Vec<f32>,
    pub fusion_proj: LinearWeight,
    /// Stage 2 文脈メモリ射影 (`[d_embed, d_model]`)
    pub ctx_mem_proj: LinearWeight,
    /// カーソルからの距離埋め込み (`[max_local_mem_tokens * d_embed]`, 0=カーソル直前)
    pub local_dist_emb: Vec<f32>,
    /// 広域トピックスロット種別埋め込み (`[d_embed]`)
    pub global_type_emb: Vec<f32>,
    /// 文脈ゼロ時のフォールバックメモリトークン (`[d_embed]`)
    pub no_ctx_mem: Vec<f32>,
    /// `h_query` -> `d_embed` 射影 (`[d_embed, d_model]`)
    pub query_embed_proj: LinearWeight,
    pub cand_encoder: CandidateEncoder,
    pub stage1_logit_scale: f32,
    pub stage1_freq_scale: f32,
    pub stage1_rank_scale: f32,
    pub reranker: Stage2SetReranker,
}

impl SuzuriModel {
    pub fn init_deterministic(config: ModelConfig, vocab_fingerprint: u64, seed: u64) -> Self {
        let mut rng = DeterministicRng::new(seed);
        let d = config.d_model;
        let de = config.d_embed;
        let emb_scale = (1.0 / d as f32).sqrt();
        let de_scale = (1.0 / de as f32).sqrt();
        let tok_embed = TokenEmbedding::F32 {
            vocab_size: config.vocab_size,
            d_model: d,
            data: rng.vec(config.vocab_size * d, emb_scale),
        };
        let fast_layers = (0..config.n_fast_layers)
            .map(|_| FastDeltaNetLayer::init_deterministic(&config, &mut rng))
            .collect();
        let fast_no_local = rng.vec(d, emb_scale);
        let right_encoder = RightEncoder::init_deterministic(d, &mut rng);
        let global_encoder = SlowGlobalEncoder::init_deterministic(&config, &mut rng);
        let query_encoder = QueryEncoder::init_deterministic(d, &mut rng);
        let fusion_norm = vec![1.0; 3 * d];
        let fusion_proj = rng.linear_weight(de, 3 * d, true);
        let ctx_mem_proj = rng.linear_weight(de, d, true);
        let local_dist_emb = rng.vec(config.max_local_mem_tokens * de, de_scale * 0.2);
        let global_type_emb = rng.vec(de, de_scale * 0.2);
        let no_ctx_mem = rng.vec(de, de_scale);
        let query_embed_proj = rng.linear_weight(de, d, false);
        let cand_encoder = CandidateEncoder::init_deterministic(&config, &mut rng);
        let reranker = Stage2SetReranker::init_deterministic(&config, &mut rng);

        Self {
            config,
            vocab_fingerprint,
            tok_embed,
            fast_layers,
            fast_no_local,
            right_encoder,
            global_encoder,
            query_encoder,
            fusion_norm,
            fusion_proj,
            ctx_mem_proj,
            local_dist_emb,
            global_type_emb,
            no_ctx_mem,
            query_embed_proj,
            cand_encoder,
            stage1_logit_scale: 12.0f32.ln(),
            stage1_freq_scale: 2.0,
            stage1_rank_scale: 0.5,
            reranker,
        }
    }

    pub fn load_from_file<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let ar = ModelArchive::load_from_file(path)?;
        Self::from_archive(&ar)
    }

    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        self.to_archive().save_to_file(path)
    }

    pub fn from_archive(ar: &ModelArchive) -> io::Result<Self> {
        let cfg = ar.config.clone();
        let d = cfg.d_model;
        let de = cfg.d_embed;
        let tok_embed = match ar.tensors.get("tok_embed.weight") {
            Some(RawTensor::F32 { shape, data }) if shape == &[cfg.vocab_size, d] => {
                TokenEmbedding::F32 {
                    vocab_size: cfg.vocab_size,
                    d_model: d,
                    data: data.clone(),
                }
            }
            Some(RawTensor::I8Row {
                shape,
                data,
                scales,
            }) if shape == &[cfg.vocab_size, d] && scales.len() == cfg.vocab_size => {
                TokenEmbedding::I8Row {
                    vocab_size: cfg.vocab_size,
                    d_model: d,
                    data: data.clone(),
                    scales: scales.clone(),
                }
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "missing or invalid tok_embed.weight",
                ));
            }
        };

        let mut fast_layers = Vec::with_capacity(cfg.n_fast_layers);
        for i in 0..cfg.n_fast_layers {
            fast_layers.push(FastDeltaNetLayer::from_archive(&cfg, ar, i)?);
        }
        let fast_no_local = ar.take_f32("fast_no_local", d)?;
        let right_encoder = RightEncoder::from_archive(d, ar)?;
        let global_encoder = SlowGlobalEncoder::from_archive(&cfg, ar)?;
        let query_encoder = QueryEncoder::from_archive(d, ar)?;
        let fusion_norm = ar.take_f32("fusion.norm", 3 * d)?;
        let fusion_proj = ar.take_linear("fusion.proj", de, 3 * d, true)?;
        let ctx_mem_proj = ar.take_linear("ctx_mem.proj", de, d, true)?;
        let local_dist_emb = ar.take_f32("ctx_mem.local_dist_emb", cfg.max_local_mem_tokens * de)?;
        let global_type_emb = ar.take_f32("ctx_mem.global_type_emb", de)?;
        let no_ctx_mem = ar.take_f32("ctx_mem.no_mem", de)?;
        let query_embed_proj = ar.take_linear("ctx_mem.query_proj", de, d, false)?;
        let cand_encoder = CandidateEncoder::from_archive(&cfg, ar)?;
        let logit_scale_vec = ar.take_f32("stage1.logit_scale", 1)?;
        let freq_scale_vec = ar.take_f32("stage1.freq_scale", 1)?;
        let rank_scale_vec = ar.take_f32("stage1.rank_scale", 1)?;
        let reranker = Stage2SetReranker::from_archive(&cfg, ar)?;

        Ok(Self {
            config: cfg,
            vocab_fingerprint: ar.vocab_fingerprint,
            tok_embed,
            fast_layers,
            fast_no_local,
            right_encoder,
            global_encoder,
            query_encoder,
            fusion_norm,
            fusion_proj,
            ctx_mem_proj,
            local_dist_emb,
            global_type_emb,
            no_ctx_mem,
            query_embed_proj,
            cand_encoder,
            stage1_logit_scale: logit_scale_vec[0],
            stage1_freq_scale: freq_scale_vec[0],
            stage1_rank_scale: rank_scale_vec[0],
            reranker,
        })
    }

    pub fn to_archive(&self) -> ModelArchive {
        let mut ar = ModelArchive::new(self.config.clone(), self.vocab_fingerprint);
        match &self.tok_embed {
            TokenEmbedding::F32 {
                vocab_size,
                d_model,
                data,
            } => {
                ar.insert_f32("tok_embed.weight", vec![*vocab_size, *d_model], data.clone());
            }
            TokenEmbedding::I8Row {
                vocab_size,
                d_model,
                data,
                scales,
            } => {
                ar.tensors.insert(
                    "tok_embed.weight".to_string(),
                    RawTensor::I8Row {
                        shape: vec![*vocab_size, *d_model],
                        data: data.clone(),
                        scales: scales.clone(),
                    },
                );
            }
        }
        for (i, l) in self.fast_layers.iter().enumerate() {
            l.write_to_archive(&mut ar, i);
        }
        ar.insert_f32(
            "fast_no_local",
            vec![self.config.d_model],
            self.fast_no_local.clone(),
        );
        self.right_encoder.write_to_archive(&mut ar);
        self.global_encoder.write_to_archive(&mut ar);
        self.query_encoder.write_to_archive(&mut ar);
        ar.insert_f32(
            "fusion.norm",
            vec![3 * self.config.d_model],
            self.fusion_norm.clone(),
        );
        ar.insert_linear("fusion.proj", &self.fusion_proj);
        ar.insert_linear("ctx_mem.proj", &self.ctx_mem_proj);
        ar.insert_f32(
            "ctx_mem.local_dist_emb",
            vec![self.config.max_local_mem_tokens, self.config.d_embed],
            self.local_dist_emb.clone(),
        );
        ar.insert_f32(
            "ctx_mem.global_type_emb",
            vec![self.config.d_embed],
            self.global_type_emb.clone(),
        );
        ar.insert_f32(
            "ctx_mem.no_mem",
            vec![self.config.d_embed],
            self.no_ctx_mem.clone(),
        );
        ar.insert_linear("ctx_mem.query_proj", &self.query_embed_proj);
        self.cand_encoder.write_to_archive(&mut ar);
        ar.insert_f32("stage1.logit_scale", vec![1], vec![self.stage1_logit_scale]);
        ar.insert_f32("stage1.freq_scale", vec![1], vec![self.stage1_freq_scale]);
        ar.insert_f32("stage1.rank_scale", vec![1], vec![self.stage1_rank_scale]);
        self.reranker.write_to_archive(&mut ar);
        ar
    }

    pub fn stage1_temperature(&self) -> f32 {
        self.stage1_logit_scale.exp().clamp(1.0, 50.0)
    }

    pub fn freq_scale(&self) -> f32 {
        self.stage1_freq_scale.clamp(0.0, 8.0)
    }

    pub fn rank_scale(&self) -> f32 {
        self.stage1_rank_scale.clamp(0.0, 4.0)
    }

    pub fn estimated_memory_bytes(&self) -> usize {
        self.tok_embed.estimated_bytes()
            + self
                .fast_layers
                .iter()
                .map(|l| l.estimated_bytes())
                .sum::<usize>()
            + self.fast_no_local.len() * 4
            + self.right_encoder.estimated_bytes()
            + self.global_encoder.estimated_bytes()
            + self.query_encoder.estimated_bytes()
            + self.fusion_norm.len() * 4
            + self.fusion_proj.estimated_bytes()
            + self.ctx_mem_proj.estimated_bytes()
            + (self.local_dist_emb.len() + self.global_type_emb.len() + self.no_ctx_mem.len()) * 4
            + self.query_embed_proj.estimated_bytes()
            + self.cand_encoder.estimated_bytes()
            + self.reranker.estimated_bytes()
    }

    /// 1 トークン分だけ Fast Local Stream の状態を進める。
    pub fn step_fast_token(&self, token_id: u32, state: &mut FastContextState) {
        let mut h = self.tok_embed.lookup(token_id);
        for (layer, lstate) in self.fast_layers.iter().zip(state.layers.iter_mut()) {
            h = layer.step(&h, lstate);
        }
        state.last_hidden = h;
        state.has_tokens = true;
    }

    /// 非キャッシュ版の文脈エンコード（テスト・パリティ検証用）。
    pub fn encode_context(
        &self,
        tokenizer: &Tokenizer,
        ctx: &ContextInput<'_>,
        precomputed_global_chunks: Option<&[Vec<f32>]>,
    ) -> EncodedContext {
        let mut ephemeral = LocalStateCache::new(&self.config, self.vocab_fingerprint);
        self.encode_context_cached(tokenizer, ctx, precomputed_global_chunks, &mut ephemeral)
    }

    /// 増分 `LocalStateCache` を活用して `EncodedContext`（Stage 1 + Stage 2 メモリ列）を計算する。
    pub fn encode_context_cached(
        &self,
        tokenizer: &Tokenizer,
        ctx: &ContextInput<'_>,
        precomputed_global_chunks: Option<&[Vec<f32>]>,
        local_cache: &mut LocalStateCache,
    ) -> EncodedContext {
        let d = self.config.d_model;
        let de = self.config.d_embed;
        if local_cache.vocab_fingerprint != self.vocab_fingerprint {
            local_cache.clear();
            local_cache.vocab_fingerprint = self.vocab_fingerprint;
        }

        // 1. Fast Local Left Stream（左文脈専用: カーソル直前トークンで h_fast を取得 + 直近32隠れ状態保持）
        let left_ids = match ctx.local_left {
            Some(left) if !left.is_empty() => tokenizer.encode_tail(left, MAX_LOCAL_LEFT_TOKENS),
            _ => Vec::new(),
        };

        let has_local = !left_ids.is_empty();
        let h_fast = if !has_local {
            local_cache.clear();
            self.fast_no_local.clone()
        } else {
            if left_ids != local_cache.left_tokens {
                if !local_cache.left_tokens.is_empty()
                    && left_ids.len() > local_cache.left_tokens.len()
                    && left_ids.starts_with(&local_cache.left_tokens)
                {
                    for &tid in &left_ids[local_cache.left_tokens.len()..] {
                        self.step_fast_token(tid, &mut local_cache.left_state);
                        local_cache.push_hidden(local_cache.left_state.last_hidden.clone());
                    }
                    local_cache.left_tokens = left_ids;
                } else {
                    local_cache.left_state.reset();
                    local_cache.recent_hiddens.clear();
                    for &tid in &left_ids {
                        self.step_fast_token(tid, &mut local_cache.left_state);
                        local_cache.push_hidden(local_cache.left_state.last_hidden.clone());
                    }
                    local_cache.left_tokens = left_ids;
                }
            }
            local_cache.left_state.last_hidden.clone()
        };

        // 2. 独立 Right Context Encoder（右文脈が無い場合は学習済み no_right）
        let (h_right, has_right) = match ctx.local_right {
            Some(right) if !right.is_empty() => {
                let r_ids = tokenizer.encode(right, MAX_LOCAL_RIGHT_TOKENS);
                if r_ids.is_empty() {
                    (self.right_encoder.no_right.clone(), false)
                } else {
                    let r_emb = self.tok_embed.lookup_seq(&r_ids);
                    (self.right_encoder.encode(&r_emb), true)
                }
            }
            _ => (self.right_encoder.no_right.clone(), false),
        };

        // 3. Slow Global Stream（平均 h_slow + 個別 8 トピックスロット列）
        let (h_slow, global_slots) = if let Some(chunks) = precomputed_global_chunks {
            self.global_encoder.aggregate_chunks_with_slots(chunks)
        } else if ctx.global_chunks.is_empty() {
            (self.global_encoder.no_global.clone(), Vec::new())
        } else {
            let normalized = split_into_64char_chunks(ctx.global_chunks, self.config.max_global_chunks);
            let chunk_vecs: Vec<Vec<f32>> = normalized
                .iter()
                .map(|chunk| {
                    let ids = tokenizer.encode(chunk, self.config.max_chunk_tokens);
                    let embeds = self.tok_embed.lookup_seq(&ids);
                    self.global_encoder.encode_chunk(&embeds)
                })
                .collect();
            self.global_encoder.aggregate_chunks_with_slots(&chunk_vecs)
        };
        let has_global = !global_slots.is_empty();

        // 4. Query Reading（Stage 2 Cross-Attention 専用。Stage 1 からは除外して頻度二重計上を根治）
        let h_query = if ctx.query_reading.is_empty() {
            vec![0.0f32; d]
        } else {
            let q_ids = tokenizer.encode(ctx.query_reading, 32);
            let q_emb = self.tok_embed.lookup_seq(&q_ids);
            self.query_encoder.encode(&q_emb)
        };

        // 5. Stage 1 Fusion: [h_fast, h_right, h_slow] -> 文脈空なら厳密にゼロベクトル
        let has_any_ctx = has_local || has_right || has_global;
        let context_vec = if has_any_ctx {
            let mut concat = Vec::with_capacity(3 * d);
            concat.extend_from_slice(&h_fast);
            concat.extend_from_slice(&h_right);
            concat.extend_from_slice(&h_slow);
            let normed = rms_norm_new(&concat, &self.fusion_norm, NORM_EPS);
            let mut c = self.fusion_proj.matvec_new(&normed);
            l2_normalize_in_place(&mut c, NORM_EPS);
            c
        } else {
            vec![0.0f32; de]
        };

        // 6. Stage 2 Cross-Attention 用文脈メモリ列構築:
        //    Local 直近最大 32 トークン (+ 距離埋め込み) + Global 8 スロット (+ 種別埋め込み)
        let n_loc = local_cache.recent_hiddens.len();
        let mut ctx_mem = Vec::with_capacity(n_loc + global_slots.len() + 1);
        for (i, h_tok) in local_cache.recent_hiddens.iter().enumerate() {
            let mut m = self.ctx_mem_proj.matvec_new(h_tok);
            // カーソル直前（末尾）が距離 0
            let dist = (n_loc - 1 - i).min(self.config.max_local_mem_tokens - 1);
            let dist_off = dist * de;
            for c in 0..de {
                m[c] += self.local_dist_emb[dist_off + c];
            }
            ctx_mem.push(m);
        }
        for slot in &global_slots {
            let mut m = self.ctx_mem_proj.matvec_new(slot);
            for c in 0..de {
                m[c] += self.global_type_emb[c];
            }
            ctx_mem.push(m);
        }
        if ctx_mem.is_empty() {
            ctx_mem.push(self.no_ctx_mem.clone());
        }

        let mut query_embed = self.query_embed_proj.matvec_new(&h_query);
        l2_normalize_in_place(&mut query_embed, NORM_EPS);

        EncodedContext {
            context_vec,
            ctx_mem,
            query_embed,
        }
    }

    pub fn encode_candidate(
        &self,
        tokenizer: &Tokenizer,
        surface: &str,
        okuri: Option<&str>,
        kind: CandidateKind,
        annotation: Option<&str>,
    ) -> Vec<f32> {
        let ids = tokenizer.encode_candidate(
            surface,
            okuri,
            kind,
            annotation,
            self.config.max_cand_tokens,
        );
        let embeds = self.tok_embed.lookup_seq(&ids);
        self.cand_encoder.encode(&embeds)
    }
}

/// 任意の長さのスニペット群を 64 文字チャンク単位（最大 `max_chunks` 個 ≒ 4,096 字）へ正規化する。
pub fn split_into_64char_chunks(snippets: &[&str], max_chunks: usize) -> Vec<String> {
    let mut out = Vec::new();
    for &snip in snippets {
        let trimmed = snip.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut buf = String::new();
        let mut count = 0usize;
        for ch in trimmed.chars() {
            buf.push(ch);
            count += 1;
            if count >= 64 {
                out.push(std::mem::take(&mut buf));
                count = 0;
            }
        }
        if !buf.is_empty() {
            out.push(buf);
        }
    }
    if out.len() > max_chunks {
        out.drain(0..(out.len() - max_chunks));
    }
    out
}
