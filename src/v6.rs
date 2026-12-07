//! `suzuri-nn` v6 統合変換パイプライン（Pure-Rust・外部クレートゼロ・< 50ms / < 200MB）。
//!
//! 2 段階構成 + 外部辞書・未知語耐性・自動記憶:
//! - Stage 0/1: Flat-Arena 外部 SKK 辞書 + ユーザー辞書 + `AutoMemory` 動的候補注入（枝刈り保護付）+
//!   120M コーパス表層 N-gram 後悔値枝刈り + `SuzuriV6Lattice` (`SZNN0006` INT8, 3.07 MB) + Lazy A*
//! - Stage 2: Exact-Softmax 蒸留済み `SuzuriDeltaLm` (`SZNN0005` INT8) +
//!   BFS 層別バッチ Trie + AVX-VNNI (`vpdpbusd`) / AVX2 カーネル +
//!   ユーザー辞書 / 自動記憶 / 文書内反復 (`doc_repeat`) ボーナスによる文脈リランク

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufReader};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::candidate_gen::SkkDictStore;

fn katakana_to_hiragana(s: &str) -> String {
    s.chars()
        .map(|c| {
            let u = c as u32;
            if (0x30A1..=0x30F6).contains(&u) {
                char::from_u32(u - 0x60).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}
use crate::dict_cache::DictEmbeddingCache;
use crate::lattice::{
    EdgeOrigin, LatticeGraph, LatticePolicy, RawLatticeEdge, build_lattice, classify_edge,
};
use crate::memory::AutoMemory;
use crate::model::delta_lm::{DeltaLmPrefixCache, SuzuriDeltaLm};
use crate::model::v6_lattice::SuzuriV6Lattice;
use crate::ngram::{NgramDecodeConfig, SurfaceNgram, prune_lattice_by_ngram_regret};
use crate::tokenizer::Tokenizer;

const DEFAULT_MEMORY_HALF_LIFE_SECS: f64 = 14.0 * 86_400.0;
const DEFAULT_MEMORY_MAX_ENTRIES: usize = 20_000;
const MAX_RECENT_DOC_CHARS: usize = 2_000;

/// `SuzuriV6Pipeline` の推論設定。
#[derive(Debug, Clone)]
pub struct SuzuriV6Config {
    /// Stage 1 から Stage 2 へ渡す文全体 Top-K 候補数（既定: 12）。
    pub k_rerank: usize,
    /// Stage 2 LM Head の LSE 近似に使う頻出語彙行数（`Some(4096)` 推奨、`None` で全語彙厳密計算）。
    pub lse_rows: Option<usize>,
    /// Stage 1 (`v6:trans`) スコア融合重み。
    pub w_v6: f32,
    /// サフィックストークン長ボーナス重み。
    pub w_len: f32,
    /// Stage 0 N-gram 後悔値枝刈りのマージン（既定: 16.0）。
    pub prune_regret_margin: f32,
    /// Lazy A* の最大展開ノード数（既定: 25,000）。
    pub astar_max_pops: usize,
    /// ユーザー辞書登録語への Stage 1 保護ブースト（N-gram OOV 押し負け防止）。
    pub user_dict_stage1_boost: f32,
    /// ユーザー辞書登録語への Stage 2 ボーナス。
    pub w_user_dict: f32,
    /// `AutoMemory`（確定履歴の自動記憶）の Stage 1 保護ブースト倍率。
    pub memory_stage1_boost: f32,
    /// `AutoMemory` の頻度項重み。
    pub memory_alpha_freq: f32,
    /// `AutoMemory` の文脈類似度項重み。
    pub memory_beta_ctx: f32,
    /// `AutoMemory` の Stage 2 融合重み。
    pub w_memory: f32,
    /// 左文脈・直近文書内に既出の 2 文字以上の漢字/カタカナ語への `doc_repeat` ボーナス。
    pub w_doc_repeat: f32,
}

impl Default for SuzuriV6Config {
    fn default() -> Self {
        Self {
            k_rerank: 12,
            lse_rows: Some(4096),
            w_v6: 0.45,
            w_len: 0.20,
            prune_regret_margin: 16.0,
            astar_max_pops: 25_000,
            user_dict_stage1_boost: 8.5,
            w_user_dict: 12.0,
            memory_stage1_boost: 6.5,
            memory_alpha_freq: 3.5,
            memory_beta_ctx: 3.0,
            w_memory: 3.8,
            w_doc_repeat: 0.85,
        }
    }
}

impl SuzuriV6Config {
    /// `suzuri-nn v7` 出荷既定設定（`v7_lattice` + 2.42B `v7_clm_g3_ema` + `merged_v7.utf8.skk` + `ngram_v7`）。
    /// `z-loss` 安定化により `LSE=1536` で `K=16` を 1-thread CPU Cold p50 < 50ms / VmHWM < 170MB に収める。
    pub fn v7_default() -> Self {
        Self {
            k_rerank: 16,
            lse_rows: Some(1536),
            w_v6: 0.65,
            w_len: 0.0,
            ..Self::default()
        }
    }
}

/// v6 パイプラインのリランク済み変換候補。
#[derive(Debug, Clone)]
pub struct SuzuriV6Candidate {
    pub surface: String,
    pub total_score: f32,
    pub lm_score: f32,
    pub stage1_score: f32,
    pub token_len: usize,
    pub memory_bonus: f32,
    pub doc_repeat_bonus: f32,
}

/// `suzuri-nn` v6 統合変換エンジン（外部辞書 + ユーザー辞書 + 自動記憶 + Stage 1/2）。
#[derive(Debug, Clone)]
pub struct SuzuriV6Pipeline {
    pub tokenizer: Tokenizer,
    pub dict_cache: DictEmbeddingCache,
    pub lattice_scorer: SuzuriV6Lattice,
    pub delta_lm: SuzuriDeltaLm,
    pub skk: SkkDictStore,
    pub ngram: SurfaceNgram,
    pub prefix_cache: DeltaLmPrefixCache,
    pub user_dict: HashMap<String, Vec<String>>,
    pub memory: AutoMemory,
    pub recent_doc: String,
    pub config: SuzuriV6Config,
}

#[inline]
fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[inline]
fn is_content_script_char(ch: char) -> bool {
    let o = ch as u32;
    (0x4E00..=0x9FFF).contains(&o) || (0x30A1..=0x30FF).contains(&o) || ch == '々' || ch == 'ー'
}

/// 候補中の 2 文字以上の漢字・カタカナ連続語が左文脈／直近文書に既出かを検出し、最大一致長ベースのスコアを返す。
/// 1 文字漢字やひらがな機能語は対象外とし、固有名詞・未知語・専門用語の再登場のみ安全にブーストする。
fn compute_content_doc_repeat(cand: &str, left_ctx: &str, recent_doc: &str) -> f32 {
    if left_ctx.is_empty() && recent_doc.is_empty() {
        return 0.0;
    }
    let chars: Vec<char> = cand.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut best_bonus = 0.0f32;
    while i < n {
        if !is_content_script_char(chars[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && is_content_script_char(chars[i]) {
            i += 1;
        }
        let run_len = i - start;
        if run_len >= 2 {
            let run: String = chars[start..i].iter().collect();
            // 少なくとも 1 文字は漢字またはカタカナ本体（「ーー」等を除外）
            if run.chars().any(|c| c != 'ー' && c != '々')
                && (left_ctx.contains(&run) || recent_doc.contains(&run))
            {
                let b = (run_len.min(6) as f32 / 2.0).min(2.5);
                if b > best_bonus {
                    best_bonus = b;
                }
            }
        }
    }
    best_bonus
}

impl SuzuriV6Pipeline {
    /// すべてのモデル・辞書・N-gram アーティファクトを読み込んで v6 パイプラインを初期化する。
    #[allow(clippy::too_many_arguments)]
    pub fn load_from_paths<P: AsRef<Path>>(
        tokenizer_path: P,
        dict_cache_path: P,
        v6_lattice_path: P,
        delta_lm_path: P,
        skk_dict_path: P,
        ngram_path: P,
        config: SuzuriV6Config,
    ) -> io::Result<Self> {
        let tokenizer = Tokenizer::read_from(BufReader::new(File::open(tokenizer_path)?))?;
        let dict_cache = DictEmbeddingCache::load_from_file(dict_cache_path)?;
        let lattice_scorer = SuzuriV6Lattice::load_from_file(v6_lattice_path)?;
        let delta_lm = SuzuriDeltaLm::load_from_file(delta_lm_path)?;
        let skk = SkkDictStore::load_utf8(skk_dict_path.as_ref())?;
        let ngram = SurfaceNgram::load_from_file(ngram_path)?;
        let prefix_cache = DeltaLmPrefixCache::new(&delta_lm.config);
        let memory = AutoMemory::new(
            delta_lm.config.d_model,
            DEFAULT_MEMORY_HALF_LIFE_SECS,
            DEFAULT_MEMORY_MAX_ENTRIES,
        );
        Ok(Self {
            tokenizer,
            dict_cache,
            lattice_scorer,
            delta_lm,
            skk,
            ngram,
            prefix_cache,
            user_dict: HashMap::new(),
            memory,
            recent_doc: String::new(),
            config,
        })
    }

    /// ユーザー辞書へ `(reading, surface)` を動的追加する（再学習ゼロで即座に変換候補へ反映）。
    pub fn add_user_word(&mut self, reading: &str, surface: &str) {
        let key = katakana_to_hiragana(reading.trim());
        let surf = surface.trim();
        if key.is_empty() || surf.is_empty() {
            return;
        }
        let list = self.user_dict.entry(key).or_default();
        if !list.iter().any(|s| s == surf) {
            list.push(surf.to_string());
        }
    }

    /// UTF-8 SKK 形式のユーザー辞書ファイルを追加読み込みする。
    pub fn load_user_skk_dict<P: AsRef<Path>>(&mut self, path: P) -> io::Result<usize> {
        let raw = std::fs::read_to_string(path)?;
        let mut added = 0usize;
        for line in raw.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with(';') {
                continue;
            }
            let Some((reading, rest)) = line.split_once(|c: char| c.is_whitespace()) else {
                continue;
            };
            let rest = rest.trim();
            if !rest.starts_with('/') {
                continue;
            }
            for part in rest.split('/').skip(1) {
                if part.is_empty() {
                    continue;
                }
                let surf = part.split(';').next().unwrap_or("").trim();
                if !surf.is_empty() {
                    self.add_user_word(reading, surf);
                    added += 1;
                }
            }
        }
        Ok(added)
    }

    /// 自動記憶ストア (`AutoMemory`) をファイルへ保存する。
    pub fn save_memory<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        self.memory.save_to_file(path)
    }

    /// 自動記憶ストア (`AutoMemory`) をファイルから読み込む。
    pub fn load_memory<P: AsRef<Path>>(&mut self, path: P) -> io::Result<()> {
        self.memory = AutoMemory::load_from_file(path)?;
        Ok(())
    }

    /// 確定済み左文脈を事前にプレフィックスキャッシュへ読み込む（IME 確定時 O(Δ) 更新）。
    pub fn warm_left_context(&mut self, left_ctx: &str) {
        self.delta_lm
            .warm_left_context(&self.tokenizer, left_ctx, &mut self.prefix_cache);
    }

    /// 確定イベントを記録する:
    /// 1. 未知語・希少語を含め `(reading, surface)` を `AutoMemory` へ自動学習（DeltaLM 隠れ状態を文脈プロトタイプに流用）
    /// 2. 直近文書リング (`recent_doc`) とプレフィックスキャッシュを更新
    pub fn commit(&mut self, left_ctx: &str, reading: &str, surface: &str, now_secs: u64) {
        let key = katakana_to_hiragana(reading.trim());
        let surf = surface.trim();
        if !key.is_empty() && !surf.is_empty() {
            if !left_ctx.is_empty() {
                self.warm_left_context(left_ctx);
            }
            let ctx_vec = self.prefix_cache.last_hidden.clone();
            self.memory
                .record_commit(&key, surf, None, &ctx_vec, now_secs);
        }
        if !surf.is_empty() {
            self.recent_doc.push_str(surf);
            let char_cnt = self.recent_doc.chars().count();
            if char_cnt > MAX_RECENT_DOC_CHARS {
                let drop_n = char_cnt - MAX_RECENT_DOC_CHARS;
                if let Some((byte_idx, _)) = self.recent_doc.char_indices().nth(drop_n) {
                    self.recent_doc.drain(..byte_idx);
                }
            }
            let mut combined = String::with_capacity(left_ctx.len() + surf.len());
            combined.push_str(left_ctx);
            combined.push_str(surf);
            self.warm_left_context(&combined);
        }
    }

    /// プレフィックスキャッシュおよび直近文書リングを初期化する（`user_dict` / `memory` は保持）。
    pub fn clear_context(&mut self) {
        self.prefix_cache.clear();
        self.recent_doc.clear();
    }

    /// メモリ使用量（構造体見積もり・バイト単位）を返す。
    pub fn estimated_memory_bytes(&self) -> usize {
        self.lattice_scorer.estimated_memory_bytes()
            + self.delta_lm.estimated_memory_bytes()
            + self.skk.estimated_memory_bytes()
            + self.ngram.memory_bytes()
            + self.memory.estimated_memory_bytes()
    }

    /// ユーザー辞書・`AutoMemory` の一致エントリをラティスへ注入し、
    /// `(pos, end, surface) -> (stage1_boost, stage2_user_bonus, stage2_mem_bonus)` の保護テーブルを返す。
    fn collect_protected_edges(
        &self,
        reading_hira: &str,
        ctx_vec: &[f32],
        now_secs: u64,
        lat: &mut LatticeGraph,
    ) -> HashMap<(usize, usize, String), (f32, f32, f32)> {
        let mut protected: HashMap<(usize, usize, String), (f32, f32, f32)> = HashMap::new();
        if self.user_dict.is_empty() && self.memory.is_empty() {
            return protected;
        }
        let hira_chars: Vec<char> = reading_hira.chars().collect();
        let n = hira_chars.len();
        let max_len = 24usize.min(n);

        for pos in 0..n {
            for len in 1..=max_len.min(n - pos) {
                let end = pos + len;
                let sub: String = hira_chars[pos..end].iter().collect();

                if let Some(u_list) = self.user_dict.get(&sub) {
                    for surf in u_list {
                        let key = (pos, end, surf.clone());
                        let entry = protected.entry(key).or_insert((0.0, 0.0, 0.0));
                        entry.0 = entry.0.max(self.config.user_dict_stage1_boost);
                        entry.1 = entry.1.max(self.config.w_user_dict);
                        if !lat.edges[pos]
                            .iter()
                            .any(|e| e.end == end && e.surface == *surf)
                        {
                            let cls = classify_edge(surf, EdgeOrigin::SkkNasi);
                            lat.edges[pos].push(RawLatticeEdge {
                                end,
                                surface: surf.clone(),
                                origin: EdgeOrigin::SkkNasi,
                                cls,
                                skk_rank: Some(0),
                                freq_prior: 1.5,
                                dict_prior: 1.5,
                            });
                        }
                    }
                }

                for m_entry in self.memory.entries_for_reading(&sub) {
                    let ms = self.memory.score_entry(
                        m_entry,
                        ctx_vec,
                        now_secs,
                        self.config.memory_alpha_freq,
                        self.config.memory_beta_ctx,
                    );
                    if ms.total <= 0.05 {
                        continue;
                    }
                    let key = (pos, end, m_entry.surface.clone());
                    let entry = protected.entry(key).or_insert((0.0, 0.0, 0.0));
                    entry.0 = entry.0.max(self.config.memory_stage1_boost * ms.total.min(2.5));
                    entry.2 = entry.2.max(self.config.w_memory * ms.total);
                    if !lat.edges[pos]
                        .iter()
                        .any(|e| e.end == end && e.surface == m_entry.surface)
                    {
                        let cls = classify_edge(&m_entry.surface, EdgeOrigin::SkkNasi);
                        lat.edges[pos].push(RawLatticeEdge {
                            end,
                            surface: m_entry.surface.clone(),
                            origin: EdgeOrigin::SkkNasi,
                            cls,
                            skk_rank: Some(0),
                            freq_prior: 1.2,
                            dict_prior: 1.2,
                        });
                    }
                }
            }
        }
        protected
    }

    /// `left_ctx` の直後に続く読み `reading` を指定時刻 `now_secs` で変換し、Top-K 候補をスコア降順で返す。
    pub fn convert_n_best_at(
        &mut self,
        left_ctx: &str,
        reading: &str,
        now_secs: u64,
    ) -> Vec<SuzuriV6Candidate> {
        if reading.is_empty() {
            return Vec::new();
        }
        let policy = LatticePolicy::step0b_full_c16();
        let ngram_cfg = NgramDecodeConfig::default();
        let reading_hira = katakana_to_hiragana(reading);

        // `memory` が空でないかつ左文脈がある場合は、キャッシュ済み隠れ状態を文脈ベクトルとして使用
        let ctx_vec_opt: Vec<f32> = if !self.memory.is_empty() {
            if !left_ctx.is_empty() {
                self.warm_left_context(left_ctx);
            }
            self.prefix_cache.last_hidden.clone()
        } else {
            Vec::new()
        };

        let mut lat = build_lattice(reading, &self.skk, &self.dict_cache, &policy);
        let protected =
            self.collect_protected_edges(&reading_hira, &ctx_vec_opt, now_secs, &mut lat);

        let (mut pg, mut reg) = prune_lattice_by_ngram_regret(
            &lat,
            &self.ngram,
            &ngram_cfg,
            self.config.prune_regret_margin,
        );

        // Stage 0 枝刈り保護: ユーザー辞書・AutoMemory 由来の未知語が N-gram OOV で落ちた場合は必ず復帰させる
        if !protected.is_empty() {
            for ((pos, end, surf), _) in &protected {
                if *pos < pg.edges.len()
                    && !pg.edges[*pos]
                        .iter()
                        .any(|e| e.end == *end && e.surface == *surf)
                {
                    let cls = classify_edge(surf, EdgeOrigin::SkkNasi);
                    pg.edges[*pos].push(RawLatticeEdge {
                        end: *end,
                        surface: surf.clone(),
                        origin: EdgeOrigin::SkkNasi,
                        cls,
                        skk_rank: Some(0),
                        freq_prior: 1.5,
                        dict_prior: 1.5,
                    });
                    reg[*pos].push(0.0);
                }
            }
        }

        let mut sg = self.lattice_scorer.score_pruned_graph(
            &pg,
            &reg,
            self.config.prune_regret_margin,
            &self.ngram,
            &ngram_cfg,
            &self.tokenizer,
            left_ctx,
        );

        // Stage 1 保護ブースト: ユーザー辞書・AutoMemory 辺を Top-K へ確実に押し上げる
        if !protected.is_empty() {
            for eid in 0..sg.u_scores.len() {
                let key = (sg.flat_pos[eid], sg.flat_end[eid], sg.flat_surfs[eid].clone());
                if let Some(&(s1_boost, _, _)) = protected.get(&key) {
                    sg.u_scores[eid] += s1_boost;
                }
            }
        }

        let k = self.config.k_rerank.max(1);
        let stage1_cands = self
            .lattice_scorer
            .k_best_from_scored(&sg, pg.len(), k, self.config.astar_max_pops);
        if stage1_cands.is_empty() {
            return vec![SuzuriV6Candidate {
                surface: reading.to_string(),
                total_score: 0.0,
                lm_score: 0.0,
                stage1_score: 0.0,
                token_len: 1,
                memory_bonus: 0.0,
                doc_repeat_bonus: 0.0,
            }];
        }

        let surf_refs: Vec<&str> = stage1_cands.iter().map(|(s, _)| s.as_str()).collect();
        let lm_scores = self.delta_lm.score_candidates_v6_with_lse(
            &self.tokenizer,
            left_ctx,
            &surf_refs,
            Some(&mut self.prefix_cache),
            self.config.lse_rows,
        );

        // 保護対象表記（ユーザー辞書 / 自動記憶）の Stage 2 ボーナス lookup
        // 希少漢字の UTF-8 バイトフォールバックによる対数確率低下をトークン長に応じて補正する
        let mut surf_s2_bonus: HashMap<String, f32> = HashMap::new();
        if !protected.is_empty() {
            for ((_, _, surf), &(_, u_b, m_b)) in &protected {
                let raw_b = u_b + m_b;
                let part_tl = self.tokenizer.encode(surf, 64).len();
                let oov_tok_comp = if raw_b > 0.0 {
                    4.5 * (part_tl.saturating_sub(1) as f32)
                } else {
                    0.0
                };
                let eff_b = (raw_b + oov_tok_comp).min(28.0);
                let cur = surf_s2_bonus.entry(surf.clone()).or_insert(0.0);
                *cur = cur.max(eff_b);
            }
        }

        let mut out: Vec<SuzuriV6Candidate> = Vec::with_capacity(stage1_cands.len());
        for ((surface, s1_score), lm_sc) in stage1_cands.into_iter().zip(lm_scores.into_iter()) {
            let tl = self.tokenizer.encode(&surface, 256).len();
            // 候補全体に一致または部分一致する保護語（ユーザー辞書・自動記憶）の最大ボーナス
            let mut mem_bonus = 0.0f32;
            if !surf_s2_bonus.is_empty() {
                if let Some(&b) = surf_s2_bonus.get(&surface) {
                    mem_bonus = b;
                } else {
                    let mut seen_parts: HashSet<&str> = HashSet::new();
                    for (part, &b) in &surf_s2_bonus {
                        if part.chars().count() >= 2
                            && surface.contains(part.as_str())
                            && seen_parts.insert(part.as_str())
                        {
                            mem_bonus += b;
                        }
                    }
                    mem_bonus = mem_bonus.min(28.0);
                }
            }
            let doc_rep = if self.config.w_doc_repeat > 0.0 {
                self.config.w_doc_repeat
                    * compute_content_doc_repeat(&surface, left_ctx, &self.recent_doc)
            } else {
                0.0
            };
            let total = lm_sc
                + self.config.w_v6 * s1_score
                + self.config.w_len * (tl as f32)
                + mem_bonus
                + doc_rep;
            out.push(SuzuriV6Candidate {
                surface,
                total_score: total,
                lm_score: lm_sc,
                stage1_score: s1_score,
                token_len: tl,
                memory_bonus: mem_bonus,
                doc_repeat_bonus: doc_rep,
            });
        }
        out.sort_by(|a, b| b.total_score.total_cmp(&a.total_score));
        out
    }

    /// `left_ctx` の直後に続く読み `reading` を変換し、Top-K 候補をスコア降順で返す。
    pub fn convert_n_best(&mut self, left_ctx: &str, reading: &str) -> Vec<SuzuriV6Candidate> {
        self.convert_n_best_at(left_ctx, reading, now_unix_secs())
    }

    /// Top-1 変換結果文字列を返す。
    pub fn convert(&mut self, left_ctx: &str, reading: &str) -> String {
        self.convert_n_best(left_ctx, reading)
            .into_iter()
            .next()
            .map(|c| c.surface)
            .unwrap_or_else(|| reading.to_string())
    }
}
