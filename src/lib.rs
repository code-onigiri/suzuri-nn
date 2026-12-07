//! `suzuri-nn` v3: 外部辞書依存・文脈判断・Cross-Attention リランク・未知語対応・自動記憶エンジン。

pub mod candidate_gen;
pub mod decoder;
pub mod dict_cache;
pub mod lattice;
pub mod memory;
pub mod model;
pub mod ngram;
pub mod tokenizer;
pub mod types;
pub mod v6;

use std::collections::{HashSet, VecDeque};
use std::io;
use std::path::Path;

use crate::dict_cache::{DictEmbeddingCache, candidate_key_hash};
use crate::memory::AutoMemory;
use crate::model::delta_lm::{DeltaLmPrefixCache, SuzuriDeltaLm};
use crate::model::format::{DELTA_LM_MAGIC, peek_model_magic};
use crate::model::{LocalStateCache, SuzuriModel};
use crate::model::ops::{dot_f32, dot_i8_f32, l2_normalize_in_place};
use crate::model::reranker::Stage2ScalarFeatures;
use crate::tokenizer::{Tokenizer, compute_annotation_overlap, compute_doc_repeat};
use crate::types::{
    Candidate, CandidateKind, CandidateSource, CommitEvent, ContextInput, EngineConfig,
    ModelConfig, ScoredCandidate,
};

const NORM_EPS: f32 = 1e-5;

/// 4,000 字分の広域文脈を 64 文字チャンク単位で保持するリングバッファ。
#[derive(Debug, Clone)]
struct GlobalChunkRing {
    max_chunks: usize,
    pending_text: String,
    chunk_texts: VecDeque<String>,
    chunk_vecs: VecDeque<Vec<f32>>,
}

impl GlobalChunkRing {
    fn new(max_chunks: usize) -> Self {
        Self {
            max_chunks: max_chunks.max(1),
            pending_text: String::new(),
            chunk_texts: VecDeque::with_capacity(max_chunks.max(1)),
            chunk_vecs: VecDeque::with_capacity(max_chunks.max(1)),
        }
    }

    fn push_text(&mut self, text: &str, model: &SuzuriModel, tok: &Tokenizer) {
        if text.is_empty() {
            return;
        }
        self.pending_text.push_str(text);
        while self.pending_text.chars().count() >= 64 {
            let split_byte = self
                .pending_text
                .char_indices()
                .nth(64)
                .map(|(idx, _)| idx)
                .unwrap_or(self.pending_text.len());
            let chunk: String = self.pending_text.drain(..split_byte).collect();
            let ids = tok.encode(&chunk, model.config.max_chunk_tokens);
            let embeds = model.tok_embed.lookup_seq(&ids);
            let vec = model.global_encoder.encode_chunk(&embeds);
            if self.chunk_vecs.len() >= self.max_chunks {
                self.chunk_vecs.pop_front();
                self.chunk_texts.pop_front();
            }
            self.chunk_texts.push_back(chunk);
            self.chunk_vecs.push_back(vec);
        }
    }

    fn clear(&mut self) {
        self.pending_text.clear();
        self.chunk_texts.clear();
        self.chunk_vecs.clear();
    }

    fn is_empty(&self) -> bool {
        self.chunk_vecs.is_empty() && self.pending_text.is_empty()
    }

    fn snapshot_vecs(&self, model: &SuzuriModel, tok: &Tokenizer) -> Vec<Vec<f32>> {
        let mut out: Vec<Vec<f32>> = self.chunk_vecs.iter().cloned().collect();
        if !self.pending_text.is_empty() {
            let ids = tok.encode(&self.pending_text, model.config.max_chunk_tokens);
            let embeds = model.tok_embed.lookup_seq(&ids);
            out.push(model.global_encoder.encode_chunk(&embeds));
            if out.len() > self.max_chunks {
                out.remove(0);
            }
        }
        out
    }

    fn snapshot_texts(&self) -> Vec<&str> {
        let mut out: Vec<&str> = self.chunk_texts.iter().map(|s| s.as_str()).collect();
        if !self.pending_text.is_empty() {
            out.push(self.pending_text.as_str());
        }
        out
    }
}

/// `suzuri-nn` v3/v4/v5 推論・自動記憶のメインエンジン。
#[derive(Debug, Clone)]
pub struct SuzuriEngine {
    pub model: SuzuriModel,
    pub delta_lm: Option<SuzuriDeltaLm>,
    pub tokenizer: Tokenizer,
    pub dict_cache: DictEmbeddingCache,
    pub memory: AutoMemory,
    pub config: EngineConfig,
    global_ring: GlobalChunkRing,
    local_cache: LocalStateCache,
    delta_cache: Option<DeltaLmPrefixCache>,
    delta_global_chunks: VecDeque<String>,
}

impl SuzuriEngine {
    pub fn new(
        model: SuzuriModel,
        tokenizer: Tokenizer,
        dict_cache: DictEmbeddingCache,
        memory: AutoMemory,
        config: EngineConfig,
    ) -> io::Result<Self> {
        if model.config.vocab_size != tokenizer.vocab_size() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "vocab_size mismatch: model={}, tokenizer={}",
                    model.config.vocab_size,
                    tokenizer.vocab_size()
                ),
            ));
        }
        if model.vocab_fingerprint != 0 && model.vocab_fingerprint != tokenizer.fingerprint() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "artifact mismatch: model.sznn and tokenizer.sztk come from different builds",
            ));
        }
        if dict_cache.d_embed() != model.config.d_embed {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "dict cache d_embed mismatch: cache={}, model={}",
                    dict_cache.d_embed(),
                    model.config.d_embed
                ),
            ));
        }
        if dict_cache.static_len() > 0
            && dict_cache.vocab_fingerprint() != 0
            && dict_cache.vocab_fingerprint() != tokenizer.fingerprint()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "artifact mismatch: dict.szdc does not match tokenizer.sztk/model.sznn",
            ));
        }
        let max_chunks = model.config.max_global_chunks;
        let local_cache = LocalStateCache::new(&model.config, model.vocab_fingerprint);
        Ok(Self {
            model,
            delta_lm: None,
            tokenizer,
            dict_cache,
            memory,
            config,
            global_ring: GlobalChunkRing::new(max_chunks),
            local_cache,
            delta_cache: None,
            delta_global_chunks: VecDeque::new(),
        })
    }

    pub fn init_deterministic(model_cfg: ModelConfig, engine_cfg: EngineConfig, seed: u64) -> Self {
        let d_embed = model_cfg.d_embed;
        let vocab_size = model_cfg.vocab_size;
        let tokenizer = Tokenizer::byte_only(vocab_size);
        let fp = tokenizer.fingerprint();
        let model = SuzuriModel::init_deterministic(model_cfg, fp, seed);
        let dict_cache = DictEmbeddingCache::empty(d_embed, fp);
        let memory = AutoMemory::new(
            d_embed,
            engine_cfg.memory_half_life_secs,
            engine_cfg.memory_max_entries,
        );
        Self::new(model, tokenizer, dict_cache, memory, engine_cfg).expect("deterministic init valid")
    }

    pub fn load<P1: AsRef<Path>, P2: AsRef<Path>, P3: AsRef<Path>, P4: AsRef<Path>>(
        model_path: P1,
        tokenizer_path: P2,
        dict_cache_path: Option<P3>,
        memory_path: Option<P4>,
        config: EngineConfig,
    ) -> io::Result<Self> {
        let magic = peek_model_magic(&model_path)?;
        let tok_file = std::fs::File::open(tokenizer_path)?;
        let tokenizer = Tokenizer::read_from(io::BufReader::new(tok_file))?;
        let fp = tokenizer.fingerprint();

        if &magic == DELTA_LM_MAGIC {
            let dlm = SuzuriDeltaLm::load_from_file(model_path)?;
            if dlm.config.vocab_size != tokenizer.vocab_size() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "vocab_size mismatch: delta_lm={}, tokenizer={}",
                        dlm.config.vocab_size,
                        tokenizer.vocab_size()
                    ),
                ));
            }
            if dlm.vocab_fingerprint != 0 && dlm.vocab_fingerprint != fp {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "artifact mismatch: v5 model.sznn and tokenizer.sztk come from different builds",
                ));
            }
            let d_model = dlm.config.d_model;
            let dict_cache = match dict_cache_path {
                Some(p) if p.as_ref().exists() => DictEmbeddingCache::load_from_file(p)?,
                _ => DictEmbeddingCache::empty(d_model, fp),
            };
            let memory = match memory_path {
                Some(p) if p.as_ref().exists() => AutoMemory::load_from_file(p)?,
                _ => AutoMemory::new(d_model, config.memory_half_life_secs, config.memory_max_entries),
            };
            // 既存 API (`model.config.d_embed`, `model.freq_scale()`, `model.rank_scale()`) 互換用プレースホルダ
            let mut stub_cfg = ModelConfig::tiny();
            stub_cfg.d_embed = d_model;
            let mut stub_model = SuzuriModel::init_deterministic(stub_cfg, fp, 0);
            stub_model.stage1_freq_scale = dlm.freq_scale;
            stub_model.stage1_rank_scale = dlm.rank_scale;
            let local_cache = LocalStateCache::new(&stub_model.config, fp);
            let delta_cache = DeltaLmPrefixCache::new(&dlm.config);
            return Ok(Self {
                model: stub_model,
                delta_lm: Some(dlm),
                tokenizer,
                dict_cache,
                memory,
                config,
                global_ring: GlobalChunkRing::new(1),
                local_cache,
                delta_cache: Some(delta_cache),
                delta_global_chunks: VecDeque::with_capacity(64),
            });
        }

        let model = SuzuriModel::load_from_file(model_path)?;
        let d_embed = model.config.d_embed;
        let dict_cache = match dict_cache_path {
            Some(p) if p.as_ref().exists() => DictEmbeddingCache::load_from_file(p)?,
            _ => DictEmbeddingCache::empty(d_embed, fp),
        };
        let memory = match memory_path {
            Some(p) if p.as_ref().exists() => AutoMemory::load_from_file(p)?,
            _ => AutoMemory::new(d_embed, config.memory_half_life_secs, config.memory_max_entries),
        };
        Self::new(model, tokenizer, dict_cache, memory, config)
    }

    pub fn estimated_memory_bytes(&self) -> usize {
        let model_bytes = match &self.delta_lm {
            Some(dlm) => dlm.estimated_memory_bytes(),
            None => {
                self.model.estimated_memory_bytes()
                    + self.global_ring.chunk_vecs.len() * self.model.config.d_model * 4
            }
        };
        model_bytes
            + self.tokenizer.estimated_memory_bytes()
            + self.dict_cache.estimated_memory_bytes()
            + self.memory.estimated_memory_bytes()
    }

    pub fn push_global_chunk(&mut self, text: &str) {
        if self.delta_lm.is_some() {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                if self.delta_global_chunks.len() >= 32 {
                    self.delta_global_chunks.pop_front();
                }
                self.delta_global_chunks.push_back(trimmed.to_string());
            }
            return;
        }
        self.global_ring.push_text(text, &self.model, &self.tokenizer);
    }

    pub fn clear_global_context(&mut self) {
        self.global_ring.clear();
        self.delta_global_chunks.clear();
    }

    pub fn reset_local_context(&mut self) {
        self.local_cache.clear();
        if let Some(ref mut dc) = self.delta_cache {
            dc.clear();
        }
    }

    /// 候補リストを文脈（v5 `SuzuriDeltaLM` または v3/v4 Bi-Encoder+Cross-Attn）＋自動記憶でリランクする。
    pub fn rerank(
        &mut self,
        ctx: &ContextInput<'_>,
        candidates: &[Candidate<'_>],
        now_secs: u64,
    ) -> Vec<ScoredCandidate> {
        if self.delta_lm.is_some() {
            return self.rerank_delta_lm(ctx, candidates, now_secs);
        }
        let use_ring = ctx.global_chunks.is_empty() && !self.global_ring.is_empty();
        let encoded_ctx = if use_ring {
            let ring_vecs = self.global_ring.snapshot_vecs(&self.model, &self.tokenizer);
            self.model.encode_context_cached(
                &self.tokenizer,
                ctx,
                Some(&ring_vecs),
                &mut self.local_cache,
            )
        } else {
            self.model
                .encode_context_cached(&self.tokenizer, ctx, None, &mut self.local_cache)
        };

        let global_texts_for_overlap: Vec<&str> = if use_ring {
            self.global_ring.snapshot_texts()
        } else {
            ctx.global_chunks.to_vec()
        };

        struct WorkCand {
            surface: String,
            okuri: Option<String>,
            reading: Option<String>,
            annotation: Option<String>,
            rank_prior: f32,
            freq_prior: f32,
            source: CandidateSource,
            kind: CandidateKind,
            original_index: Option<usize>,
        }

        let mut work: Vec<WorkCand> = Vec::with_capacity(candidates.len() + 8);
        let mut seen_surfaces: HashSet<String> = HashSet::with_capacity(candidates.len() + 8);
        for (idx, c) in candidates.iter().enumerate() {
            if !seen_surfaces.insert(c.surface.to_string()) {
                continue;
            }
            let rank_prior = if c.prior_score.is_finite() {
                c.prior_score.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let reading_key = c.reading.unwrap_or(ctx.query_reading);
            // freq_prior: 明示指定 > .szdc のコーパス集計頻度 > SKK 順位由来の穏やかなバックオフ
            let freq_prior = c
                .freq_prior
                .or_else(|| self.dict_cache.get_freq_prior(reading_key, c.surface))
                .unwrap_or(rank_prior * 0.25);
            work.push(WorkCand {
                surface: c.surface.to_string(),
                okuri: c.okuri.map(|s| s.to_string()),
                reading: c.reading.map(|s| s.to_string()),
                annotation: c.annotation.map(|s| s.to_string()),
                rank_prior,
                freq_prior,
                source: c.source,
                kind: c.kind,
                original_index: Some(idx),
            });
        }

        if self.config.inject_memory_candidates && !ctx.query_reading.is_empty() {
            let mem_entries = self.memory.entries_for_reading(ctx.query_reading);
            let mut extra: Vec<(f32, &memory::MemoryEntry)> = mem_entries
                .iter()
                .filter(|e| !seen_surfaces.contains(&e.surface))
                .filter_map(|e| {
                    let s = self.memory.score_entry(
                        e,
                        &encoded_ctx.context_vec,
                        now_secs,
                        self.config.memory_freq_alpha,
                        self.config.memory_ctx_beta,
                    );
                    if s.effective_count >= self.config.memory_min_inject_count {
                        Some((s.total, e))
                    } else {
                        None
                    }
                })
                .collect();
            extra.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (_, entry) in extra.into_iter().take(self.config.max_injected_candidates) {
                seen_surfaces.insert(entry.surface.clone());
                work.push(WorkCand {
                    surface: entry.surface.clone(),
                    okuri: None,
                    reading: Some(ctx.query_reading.to_string()),
                    annotation: entry.annotation.clone(),
                    rank_prior: 0.0,
                    freq_prior: 0.0,
                    source: CandidateSource::AutoMemory,
                    kind: CandidateKind::AutoMemory,
                    original_index: None,
                });
            }
        }

        if work.is_empty() {
            return Vec::new();
        }

        let temp = self.model.stage1_temperature();
        let freq_scale = self.model.freq_scale();
        let rank_scale = self.model.rank_scale();
        let d_embed = self.model.config.d_embed;

        struct Stage1Item {
            work_idx: usize,
            key_hash: u64,
            embed_opt: Option<Vec<f32>>,
            freq_prior: f32,
            rank_prior: f32,
            stage1_score: f32,
            prior_contrib: f32,
            mem_total: f32,
            stage1_rank_key: f32,
        }

        let mut stage1: Vec<Stage1Item> = Vec::with_capacity(work.len());
        let mut pending_cache_inserts: Vec<(u64, Vec<f32>)> = Vec::new();
        for (idx, wc) in work.iter().enumerate() {
            let key_hash = candidate_key_hash(
                &wc.surface,
                wc.okuri.as_deref(),
                wc.kind,
                wc.annotation.as_deref(),
            );

            let (sim, embed_opt) = if let Some((scale, q8)) = self.dict_cache.get(key_hash) {
                (dot_i8_f32(q8, &encoded_ctx.context_vec) * scale, None)
            } else {
                let v = self.model.encode_candidate(
                    &self.tokenizer,
                    &wc.surface,
                    wc.okuri.as_deref(),
                    wc.kind,
                    wc.annotation.as_deref(),
                );
                let s = dot_f32(&v, &encoded_ctx.context_vec);
                pending_cache_inserts.push((key_hash, v.clone()));
                (s, Some(v))
            };

            let stage1_score = temp * sim;
            let prior_contrib = freq_scale * wc.freq_prior + rank_scale * wc.rank_prior;
            let mem = if !ctx.query_reading.is_empty() {
                self.memory.score(
                    ctx.query_reading,
                    &wc.surface,
                    &encoded_ctx.context_vec,
                    now_secs,
                    self.config.memory_freq_alpha,
                    self.config.memory_ctx_beta,
                )
            } else {
                memory::MemoryScore::default()
            };
            let stage1_rank_key = stage1_score + prior_contrib + mem.total;
            stage1.push(Stage1Item {
                work_idx: idx,
                key_hash,
                embed_opt,
                freq_prior: wc.freq_prior,
                rank_prior: wc.rank_prior,
                stage1_score,
                prior_contrib,
                mem_total: mem.total,
                stage1_rank_key,
            });
        }

        stage1.sort_by(|a, b| b.stage1_rank_key.total_cmp(&a.stage1_rank_key));
        let topk = self.model.config.stage1_topk.min(stage1.len());

        let deltas = if self.config.enable_stage2 && topk >= 2 {
            let mut top_vecs: Vec<Vec<f32>> = Vec::with_capacity(topk);
            let mut top_scalars: Vec<Stage2ScalarFeatures> = Vec::with_capacity(topk);
            for item in &stage1[..topk] {
                let wc = &work[item.work_idx];
                if let Some(ref v) = item.embed_opt {
                    top_vecs.push(v.clone());
                } else if let Some((scale, q8)) = self.dict_cache.get(item.key_hash) {
                    let mut v = Vec::with_capacity(d_embed);
                    for &q in q8 {
                        v.push(q as f32 * scale);
                    }
                    l2_normalize_in_place(&mut v, NORM_EPS);
                    top_vecs.push(v);
                } else {
                    top_vecs.push(self.model.encode_candidate(
                        &self.tokenizer,
                        &wc.surface,
                        wc.okuri.as_deref(),
                        wc.kind,
                        wc.annotation.as_deref(),
                    ));
                }
                let ann_overlap = compute_annotation_overlap(
                    wc.annotation.as_deref(),
                    &wc.surface,
                    ctx.local_left,
                    &global_texts_for_overlap,
                );
                let doc_repeat = compute_doc_repeat(
                    &wc.surface,
                    ctx.local_left,
                    &global_texts_for_overlap,
                );
                top_scalars.push(Stage2ScalarFeatures {
                    stage1_sim: item.stage1_score,
                    freq_prior: item.freq_prior,
                    rank_prior: item.rank_prior,
                    is_okuri: if wc.kind == CandidateKind::OkuriAri { 1.0 } else { 0.0 },
                    is_single_kanji: if wc.kind == CandidateKind::SingleKanji { 1.0 } else { 0.0 },
                    ann_overlap,
                    doc_repeat,
                });
            }
            let top_embeds: Vec<&[f32]> = top_vecs.iter().map(|v| v.as_slice()).collect();
            self.model.reranker.score_deltas(
                &encoded_ctx.ctx_mem,
                &encoded_ctx.query_embed,
                &top_embeds,
                &top_scalars,
            )
        } else {
            vec![0.0; topk]
        };

        for (kh, vec) in pending_cache_inserts {
            self.dict_cache.insert_runtime(kh, &vec);
        }

        let mut results: Vec<ScoredCandidate> = Vec::with_capacity(stage1.len());
        for (rank_i, item) in stage1.into_iter().enumerate() {
            let stage2_delta = if rank_i < deltas.len() {
                deltas[rank_i]
            } else {
                0.0
            };
            let wc = &work[item.work_idx];
            let neural_score = item.stage1_score + stage2_delta;
            let total_score = neural_score + item.prior_contrib + item.mem_total;
            results.push(ScoredCandidate {
                surface: wc.surface.clone(),
                okuri: wc.okuri.clone(),
                reading: wc.reading.clone(),
                annotation: wc.annotation.clone(),
                source: wc.source,
                kind: wc.kind,
                original_index: wc.original_index,
                total_score,
                stage1_score: item.stage1_score,
                stage2_delta,
                neural_score,
                memory_bonus: item.mem_total,
                prior_contrib: item.prior_contrib,
            });
        }

        results[..topk].sort_by(|a, b| b.total_score.total_cmp(&a.total_score));
        results
    }

    fn rerank_delta_lm(
        &mut self,
        ctx: &ContextInput<'_>,
        candidates: &[Candidate<'_>],
        now_secs: u64,
    ) -> Vec<ScoredCandidate> {
        let dlm = self.delta_lm.as_ref().expect("delta_lm present");
        let freq_scale = dlm.freq_scale;
        let rank_scale = dlm.rank_scale;

        struct WorkCand {
            surface: String,
            okuri: Option<String>,
            reading: Option<String>,
            annotation: Option<String>,
            rank_prior: f32,
            freq_prior: f32,
            source: CandidateSource,
            kind: CandidateKind,
            original_index: Option<usize>,
        }

        let mut work: Vec<WorkCand> = Vec::with_capacity(candidates.len() + 8);
        let mut seen: HashSet<String> = HashSet::with_capacity(candidates.len() + 8);
        for (idx, c) in candidates.iter().enumerate() {
            if !seen.insert(c.surface.to_string()) {
                continue;
            }
            let rank_prior = if c.prior_score.is_finite() {
                c.prior_score.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let reading_key = c.reading.unwrap_or(ctx.query_reading);
            let freq_prior = c
                .freq_prior
                .or_else(|| self.dict_cache.get_freq_prior(reading_key, c.surface))
                .unwrap_or(rank_prior * 0.25);
            work.push(WorkCand {
                surface: c.surface.to_string(),
                okuri: c.okuri.map(|s| s.to_string()),
                reading: c.reading.map(|s| s.to_string()),
                annotation: c.annotation.map(|s| s.to_string()),
                rank_prior,
                freq_prior,
                source: c.source,
                kind: c.kind,
                original_index: Some(idx),
            });
        }

        // AutoMemory 候補の注入（最新プレフィックス隠れ状態を文脈ベクトルに利用）
        let mut mem_ctx_vec = self
            .delta_cache
            .as_ref()
            .map(|c| c.last_hidden.clone())
            .unwrap_or_else(|| vec![0.0; dlm.config.d_model]);
        l2_normalize_in_place(&mut mem_ctx_vec, NORM_EPS);

        if self.config.inject_memory_candidates && !ctx.query_reading.is_empty() {
            let mem_entries = self.memory.entries_for_reading(ctx.query_reading);
            let mut extra: Vec<(f32, &memory::MemoryEntry)> = mem_entries
                .iter()
                .filter(|e| !seen.contains(&e.surface))
                .filter_map(|e| {
                    let s = self.memory.score_entry(
                        e,
                        &mem_ctx_vec,
                        now_secs,
                        self.config.memory_freq_alpha,
                        self.config.memory_ctx_beta,
                    );
                    if s.effective_count >= self.config.memory_min_inject_count {
                        Some((s.total, e))
                    } else {
                        None
                    }
                })
                .collect();
            extra.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (_, entry) in extra.into_iter().take(self.config.max_injected_candidates) {
                seen.insert(entry.surface.clone());
                work.push(WorkCand {
                    surface: entry.surface.clone(),
                    okuri: None,
                    reading: Some(ctx.query_reading.to_string()),
                    annotation: entry.annotation.clone(),
                    rank_prior: 0.0,
                    freq_prior: 0.0,
                    source: CandidateSource::AutoMemory,
                    kind: CandidateKind::AutoMemory,
                    original_index: None,
                });
            }
        }

        if work.is_empty() {
            return Vec::new();
        }

        // Global Prefill + Local Left を結合してプレフィックス文字列を構成
        let mut prefix_text = String::new();
        let use_ring = ctx.global_chunks.is_empty() && !self.delta_global_chunks.is_empty();
        if !ctx.global_chunks.is_empty() {
            for ch in ctx.global_chunks {
                let t = ch.trim();
                if !t.is_empty() {
                    if !prefix_text.is_empty() {
                        prefix_text.push('\n');
                    }
                    prefix_text.push_str(t);
                }
            }
        } else if use_ring {
            for ch in &self.delta_global_chunks {
                if !prefix_text.is_empty() {
                    prefix_text.push('\n');
                }
                prefix_text.push_str(ch);
            }
        }
        if let Some(left) = ctx.local_left {
            if !left.is_empty() {
                if !prefix_text.is_empty() {
                    prefix_text.push('\n');
                }
                prefix_text.push_str(left);
            }
        }

        let surfaces: Vec<&str> = work.iter().map(|w| w.surface.as_str()).collect();
        let priors: Vec<f32> = work
            .iter()
            .map(|w| freq_scale * w.freq_prior + rank_scale * w.rank_prior)
            .collect();

        let has_right = ctx
            .local_right
            .map(|r| !r.trim().is_empty())
            .unwrap_or(false);
        let cache = self.delta_cache.as_mut().expect("delta_cache present");

        let lm_scores = if has_right && surfaces.len() > 24 {
            // 候補が多い場合は 2-pass 右文脈採点（Pass 1 左のみ -> 上位 8 件に右文脈を適用）
            let mut s_left = dlm.score_candidates(
                &self.tokenizer,
                &prefix_text,
                None,
                &surfaces,
                &priors,
                16,
                cache,
            );
            let mut order: Vec<usize> = (0..surfaces.len()).collect();
            order.sort_by(|&a, &b| (s_left[b] + priors[b]).total_cmp(&(s_left[a] + priors[a])));
            let top_r = order.len().min(8);
            let top_indices = &order[..top_r];
            let sub_surfs: Vec<&str> = top_indices.iter().map(|&i| surfaces[i]).collect();
            let sub_priors: Vec<f32> = top_indices.iter().map(|&i| priors[i]).collect();
            let s_bi = dlm.score_candidates(
                &self.tokenizer,
                &prefix_text,
                ctx.local_right,
                &sub_surfs,
                &sub_priors,
                top_r,
                cache,
            );
            // Pass 2 の対数確率は右文脈分だけ定数シフトするので、未更新候補の相対位置が壊れないよう整合させる
            let max_left_top = top_indices
                .iter()
                .map(|&i| s_left[i])
                .fold(f32::NEG_INFINITY, f32::max);
            let max_bi_top = s_bi.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let shift = max_left_top - max_bi_top;
            for (&orig_i, &bi_v) in top_indices.iter().zip(s_bi.iter()) {
                s_left[orig_i] = bi_v + shift;
            }
            s_left
        } else {
            let shortlist_k = if surfaces.len() <= 24 { 24 } else { 16 };
            dlm.score_candidates(
                &self.tokenizer,
                &prefix_text,
                if has_right { ctx.local_right } else { None },
                &surfaces,
                &priors,
                shortlist_k,
                cache,
            )
        };

        // 最新プレフィックス隠れ状態で AutoMemory スコアを計算
        let mut ctx_vec_after = cache.last_hidden.clone();
        l2_normalize_in_place(&mut ctx_vec_after, NORM_EPS);

        let mut results: Vec<ScoredCandidate> = Vec::with_capacity(work.len());
        for (i, wc) in work.into_iter().enumerate() {
            let lm_s = lm_scores[i];
            let prior_c = priors[i];
            let mem = if !ctx.query_reading.is_empty() {
                self.memory.score(
                    ctx.query_reading,
                    &wc.surface,
                    &ctx_vec_after,
                    now_secs,
                    self.config.memory_freq_alpha,
                    self.config.memory_ctx_beta,
                )
            } else {
                memory::MemoryScore::default()
            };
            let total_score = lm_s + prior_c + mem.total;
            results.push(ScoredCandidate {
                surface: wc.surface,
                okuri: wc.okuri,
                reading: wc.reading,
                annotation: wc.annotation,
                source: wc.source,
                kind: wc.kind,
                original_index: wc.original_index,
                total_score,
                stage1_score: lm_s,
                stage2_delta: 0.0,
                neural_score: lm_s,
                memory_bonus: mem.total,
                prior_contrib: prior_c,
            });
        }

        results.sort_by(|a, b| b.total_score.total_cmp(&a.total_score));
        results
    }

    pub fn record_commit(&mut self, event: &CommitEvent<'_>) {
        if let Some(ref dlm) = self.delta_lm {
            let mut ctx_vec = self
                .delta_cache
                .as_ref()
                .map(|c| c.last_hidden.clone())
                .unwrap_or_else(|| vec![0.0; dlm.config.d_model]);
            l2_normalize_in_place(&mut ctx_vec, NORM_EPS);
            self.memory.record_commit(
                event.context.query_reading,
                event.chosen_surface,
                event.annotation,
                &ctx_vec,
                event.timestamp_secs,
            );
            self.push_global_chunk(event.chosen_surface);
            return;
        }
        let encoded_ctx =
            if event.context.global_chunks.is_empty() && !self.global_ring.is_empty() {
                let ring_vecs = self.global_ring.snapshot_vecs(&self.model, &self.tokenizer);
                self.model.encode_context_cached(
                    &self.tokenizer,
                    &event.context,
                    Some(&ring_vecs),
                    &mut self.local_cache,
                )
            } else {
                self.model.encode_context_cached(
                    &self.tokenizer,
                    &event.context,
                    None,
                    &mut self.local_cache,
                )
            };

        self.memory.record_commit(
            event.context.query_reading,
            event.chosen_surface,
            event.annotation,
            &encoded_ctx.context_vec,
            event.timestamp_secs,
        );
        self.push_global_chunk(event.chosen_surface);
    }

    pub fn undo_commit(&mut self, reading: &str, surface: &str) {
        self.memory.undo_commit(reading, surface);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn end_to_end_v3_cross_attn_memory_and_unknown_word() {
        let mut engine = SuzuriEngine::init_deterministic(
            ModelConfig::tiny(),
            EngineConfig::default(),
            42,
        );

        let ctx = ContextInput {
            local_left: Some("新しい靴を"),
            local_right: None,
            global_chunks: &["スニーカーを買った"],
            query_reading: "はく",
        };
        let dict_cands = [
            Candidate::new("吐く").with_okuri("く"),
            Candidate::new("履く").with_okuri("く").with_annotation("靴を履く"),
        ];

        let r0 = engine.rerank(&ctx, &dict_cands, 1_700_000_000);
        assert_eq!(r0.len(), 2);
        let sum_delta: f32 = r0.iter().map(|r| r.stage2_delta).sum();
        assert!(sum_delta.abs() < 1e-4, "stage2 deltas not zero-centered: {sum_delta}");

        // 注釈オーバーラップ検証: "靴を履く" の "靴" が "新しい靴を" に含まれる
        let ov = compute_annotation_overlap(Some("靴を履く"), "履く", Some("新しい靴を"), &[]);
        assert!(ov > 0.5, "expected positive ann_overlap, got {ov}");

        for step in 0..8 {
            engine.record_commit(&CommitEvent {
                context: ctx.clone(),
                chosen_surface: "suzuri-nn",
                annotation: Some("IME用NN"),
                timestamp_secs: 1_700_000_100 + step * 30,
            });
        }
        let r1 = engine.rerank(&ctx, &dict_cands, 1_700_000_500);
        assert_eq!(r1.len(), 3);
        assert_eq!(r1[0].surface, "suzuri-nn");
        assert_eq!(r1[0].source, CandidateSource::AutoMemory);
    }

    #[test]
    fn model_archive_roundtrip_and_incremental_local_cache_v3() {
        let tok = Tokenizer::byte_only(4096);
        let model = SuzuriModel::init_deterministic(ModelConfig::tiny(), tok.fingerprint(), 7);
        let mut buf = Vec::new();
        model.to_archive().write_to(&mut buf).unwrap();
        let restored = SuzuriModel::from_archive(
            &crate::model::format::ModelArchive::read_from(buf.as_slice()).unwrap(),
        )
        .unwrap();

        let mut cache = LocalStateCache::new(&restored.config, restored.vocab_fingerprint);
        let ctx1 = ContextInput {
            local_left: Some("スレッド間の"),
            local_right: None,
            global_chunks: &["カーネルスレッド", "ロック競合"],
            query_reading: "はいた",
        };
        let ctx2 = ContextInput {
            local_left: Some("スレッド間の排他制御を"),
            local_right: Some("実装する"),
            global_chunks: &["カーネルスレッド", "ロック競合"],
            query_reading: "じっそう",
        };

        let e1_c = restored.encode_context_cached(&tok, &ctx1, None, &mut cache);
        let e1_f = restored.encode_context(&tok, &ctx1, None);
        assert_eq!(e1_c.ctx_mem.len(), e1_f.ctx_mem.len());
        for (a, b) in e1_c.context_vec.iter().zip(e1_f.context_vec.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        let e2_c = restored.encode_context_cached(&tok, &ctx2, None, &mut cache);
        let e2_f = restored.encode_context(&tok, &ctx2, None);
        assert_eq!(e2_c.ctx_mem.len(), e2_f.ctx_mem.len());
        for (a, b) in e2_c.context_vec.iter().zip(e2_f.context_vec.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
        for (m1, m2) in e2_c.ctx_mem.iter().zip(e2_f.ctx_mem.iter()) {
            for (a, b) in m1.iter().zip(m2.iter()) {
                assert!((a - b).abs() < 1e-6);
            }
        }
    }
}
