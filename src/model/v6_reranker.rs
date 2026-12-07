//! Pure-Rust Zero-Dep INT8 `SuzuriV6Reranker` (`SZNN0007`):
//! No-Softmax Causal Prefix-Trie DeltaNet Reranker.
//!
//! PyTorch `suzuri_train/v6_reranker.py` (`SuzuriV6Reranker`) と 100.00% 同一演算:
//! - 全語彙 16,384 出力射影 (lm_head) & softmax ゼロ
//! - 親状態 `h_{t-1}` から軽量 `logZ_mlp` (384->64->1) を 1 回だけ計算し、各子トークン `x_t` に
//!   1 行厳密内積 `u_t = dot(tok_embed[x_t], h_{t-1}) - z_t` を加算
//! - 葉トークンでは trunk `step_token` を一切実行せず、`[h_{T-2}, e_{T-1}, v6_margin*0.1, tok_len*0.1]`
//!   から判別残差 head `S_disc` を加算
//! - 単一子チェーンでは `DeltaLmState` を in-place 更新（不要な state clone ゼロ）
//! - 増分 `DeltaLmPrefixCache` 対応（warm IME モードで左文脈 prefill 0ms）

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

use crate::model::delta_lm::{
    CausalConv1d, CausalDeltaNetBlock, DeltaLmConfig, DeltaLmPrefixCache, DeltaLmState,
    StepScratch,
};
use crate::model::format::{RawTensor, read_tensors_from};
use crate::model::ops::{LinearWeight, rms_norm, silu};
use crate::tokenizer::{TOKEN_BOS, Tokenizer};

pub const V6_RERANK_MAGIC: &[u8; 8] = b"SZNN0007";
const NORM_EPS: f32 = 1e-5;
const MAX_CHECKPOINTS: usize = 8;

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32<R: Read>(r: &mut R) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn take_f32_map(
    tensors: &HashMap<String, RawTensor>,
    name: &str,
    expected_len: usize,
) -> io::Result<Vec<f32>> {
    match tensors.get(name) {
        Some(RawTensor::F32 { data, .. }) if data.len() == expected_len => Ok(data.clone()),
        Some(_) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("tensor {name} shape/dtype mismatch (expected f32 len={expected_len})"),
        )),
        None => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("missing tensor {name}"),
        )),
    }
}

fn take_linear_map(
    tensors: &HashMap<String, RawTensor>,
    prefix: &str,
    rows: usize,
    cols: usize,
    has_bias: bool,
) -> io::Result<LinearWeight> {
    let w_name = format!("{prefix}.weight");
    let bias = if has_bias {
        Some(take_f32_map(tensors, &format!("{prefix}.bias"), rows)?)
    } else {
        None
    };
    match tensors.get(&w_name) {
        Some(RawTensor::F32 { shape, data }) if shape == &[rows, cols] => {
            Ok(LinearWeight::from_f32(rows, cols, data.clone(), bias))
        }
        Some(RawTensor::I8Row {
            shape,
            data,
            scales,
        }) if shape == &[rows, cols] && scales.len() == rows => Ok(LinearWeight::from_i8_row(
            rows,
            cols,
            data.clone(),
            scales.clone(),
            bias,
        )),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("missing or invalid linear weight {w_name} ({rows}x{cols})"),
        )),
    }
}

/// 候補群の採点結果と内訳（パリティ検証・プロファイリング用）。
#[derive(Debug, Clone)]
pub struct RerankScores {
    pub final_scores: Vec<f32>,
    pub s_clm: Vec<f32>,
    pub s_disc: Vec<f32>,
    pub steps: usize,
    pub clones: usize,
}

#[derive(Debug, Clone)]
pub struct SuzuriV6Reranker {
    pub config: DeltaLmConfig,
    pub vocab_fingerprint: u64,
    pub z_hidden: usize,
    pub disc_hidden: usize,
    pub w_clm: f32,
    pub w_v6: f32,
    pub w_len: f32,
    pub tok_embed: LinearWeight,
    pub layers: Vec<CausalDeltaNetBlock>,
    pub final_norm: Vec<f32>,
    pub logz_w1: LinearWeight,
    pub logz_w2: LinearWeight,
    pub disc_w1: LinearWeight,
    pub disc_w2: LinearWeight,
}

struct TrieNode {
    children: Vec<(u32, TrieNode)>,
    terminals: Vec<usize>,
}

impl TrieNode {
    fn new() -> Self {
        Self {
            children: Vec::new(),
            terminals: Vec::new(),
        }
    }
    fn child_mut(&mut self, tok: u32) -> &mut TrieNode {
        if let Some(pos) = self.children.iter().position(|(t, _)| *t == tok) {
            return &mut self.children[pos].1;
        }
        self.children.push((tok, TrieNode::new()));
        &mut self.children.last_mut().unwrap().1
    }
}

impl SuzuriV6Reranker {
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let f = File::open(path)?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != V6_RERANK_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected magic {:?}, expected SZNN0007", magic),
            ));
        }
        let vocab_fingerprint = read_u64(&mut r)?;
        let vocab_size = read_u32(&mut r)? as usize;
        let d_model = read_u32(&mut r)? as usize;
        let n_layers = read_u32(&mut r)? as usize;
        let n_heads = read_u32(&mut r)? as usize;
        let ffn_hidden = read_u32(&mut r)? as usize;
        let conv_kernel = read_u32(&mut r)? as usize;
        let max_ctx_tokens = read_u32(&mut r)? as usize;
        let z_hidden = read_u32(&mut r)? as usize;
        let disc_hidden = read_u32(&mut r)? as usize;
        let w_clm = read_f32(&mut r)?;
        let w_v6 = read_f32(&mut r)?;
        let w_len = read_f32(&mut r)?;

        if d_model == 0 || n_heads == 0 || d_model % n_heads != 0 || conv_kernel == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid SuzuriV6Reranker config in SZNN0007",
            ));
        }

        let config = DeltaLmConfig {
            vocab_size,
            d_model,
            n_layers,
            n_heads,
            ffn_hidden,
            conv_kernel,
            max_ctx_tokens: max_ctx_tokens.max(64),
        };

        let tensors = read_tensors_from(&mut r)?;
        let tok_embed = take_linear_map(&tensors, "tok_embed", vocab_size, d_model, false)?;
        let final_norm = take_f32_map(&tensors, "final_norm", d_model)?;

        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("layer.{i}");
            let load_conv = |cname: &str| -> io::Result<CausalConv1d> {
                let w = take_f32_map(&tensors, &format!("{p}.{cname}.w"), d_model * conv_kernel)?;
                let b = take_f32_map(&tensors, &format!("{p}.{cname}.b"), d_model)?;
                Ok(CausalConv1d {
                    d: d_model,
                    k: conv_kernel,
                    w,
                    b,
                })
            };
            layers.push(CausalDeltaNetBlock {
                n_heads,
                head_dim: d_model / n_heads,
                norm1: take_f32_map(&tensors, &format!("{p}.norm1"), d_model)?,
                q_proj: take_linear_map(&tensors, &format!("{p}.q_proj"), d_model, d_model, false)?,
                k_proj: take_linear_map(&tensors, &format!("{p}.k_proj"), d_model, d_model, false)?,
                v_proj: take_linear_map(&tensors, &format!("{p}.v_proj"), d_model, d_model, false)?,
                q_conv: load_conv("q_conv")?,
                k_conv: load_conv("k_conv")?,
                v_conv: load_conv("v_conv")?,
                alpha_proj: take_linear_map(
                    &tensors,
                    &format!("{p}.alpha_proj"),
                    n_heads,
                    d_model,
                    true,
                )?,
                beta_proj: take_linear_map(
                    &tensors,
                    &format!("{p}.beta_proj"),
                    n_heads,
                    d_model,
                    true,
                )?,
                gate_proj: take_linear_map(
                    &tensors,
                    &format!("{p}.gate_proj"),
                    d_model,
                    d_model,
                    false,
                )?,
                o_proj: take_linear_map(&tensors, &format!("{p}.o_proj"), d_model, d_model, false)?,
                norm2: take_f32_map(&tensors, &format!("{p}.norm2"), d_model)?,
                ffn_gate: take_linear_map(
                    &tensors,
                    &format!("{p}.ffn_gate"),
                    ffn_hidden,
                    d_model,
                    false,
                )?,
                ffn_up: take_linear_map(
                    &tensors,
                    &format!("{p}.ffn_up"),
                    ffn_hidden,
                    d_model,
                    false,
                )?,
                ffn_down: take_linear_map(
                    &tensors,
                    &format!("{p}.ffn_down"),
                    d_model,
                    ffn_hidden,
                    false,
                )?,
            });
        }

        let logz_w1 = take_linear_map(&tensors, "logz_w1", z_hidden, d_model, true)?;
        let logz_w2 = take_linear_map(&tensors, "logz_w2", 1, z_hidden, true)?;
        let disc_w1 = take_linear_map(&tensors, "disc_w1", disc_hidden, d_model * 2 + 2, true)?;
        let disc_w2 = take_linear_map(&tensors, "disc_w2", 1, disc_hidden, true)?;

        Ok(Self {
            config,
            vocab_fingerprint,
            z_hidden,
            disc_hidden,
            w_clm,
            w_v6,
            w_len,
            tok_embed,
            layers,
            final_norm,
            logz_w1,
            logz_w2,
            disc_w1,
            disc_w2,
        })
    }

    pub fn estimated_memory_bytes(&self) -> usize {
        self.tok_embed.estimated_bytes()
            + self.final_norm.len() * 4
            + self.layers.iter().map(|l| l.estimated_bytes()).sum::<usize>()
            + self.logz_w1.estimated_bytes()
            + self.logz_w2.estimated_bytes()
            + self.disc_w1.estimated_bytes()
            + self.disc_w2.estimated_bytes()
    }

    pub fn new_prefix_cache(&self) -> DeltaLmPrefixCache {
        DeltaLmPrefixCache::new(&self.config)
    }

    /// 確定済み左文脈 `left_ctx` を事前にプレフィックスキャッシュへ読み込む（IME の打鍵確定時処理）。
    pub fn warm_left_context(
        &self,
        tok: &Tokenizer,
        left_ctx: &str,
        cache: &mut DeltaLmPrefixCache,
    ) {
        let left_trim: String = {
            let chars: Vec<char> = left_ctx.chars().collect();
            let start = chars.len().saturating_sub(200);
            chars[start..].iter().collect()
        };
        let max_body = self.config.max_ctx_tokens.saturating_sub(1);
        let mut raw = tok.encode(&left_trim, 2048);
        if raw.len() > max_body {
            raw.drain(0..(raw.len() - max_body));
        }
        let mut prefix_ids = Vec::with_capacity(raw.len() + 1);
        prefix_ids.push(TOKEN_BOS);
        prefix_ids.extend_from_slice(&raw);

        let d = self.config.d_model;
        let mut scratch = StepScratch::new(&self.config);
        let mut buf_a = vec![0.0f32; d];
        let mut buf_b = vec![0.0f32; d];
        let _ = self.advance_prefix_cache(&prefix_ids, cache, &mut scratch, &mut buf_a, &mut buf_b);
    }

    /// ゼロ割当で 1 トークン分をステップし、正規化済み隠れ状態 `out` (`[d_model]`) を書く。
    pub fn step_token_into(
        &self,
        token_id: u32,
        state: &mut DeltaLmState,
        scratch: &mut StepScratch,
        buf_a: &mut [f32],
        buf_b: &mut [f32],
        out: &mut [f32],
    ) {
        let id = (token_id as usize).min(self.config.vocab_size.saturating_sub(1));
        if id == 0 {
            buf_a.fill(0.0);
        } else {
            self.tok_embed.copy_row_f32(id, buf_a);
        }
        let mut use_a = true;
        for (layer, lst) in self.layers.iter().zip(state.layers.iter_mut()) {
            if use_a {
                layer.step_into(buf_a, lst, scratch, buf_b);
            } else {
                layer.step_into(buf_b, lst, scratch, buf_a);
            }
            use_a = !use_a;
        }
        let final_in = if use_a { buf_a } else { buf_b };
        rms_norm(final_in, &self.final_norm, NORM_EPS, out);
    }

    #[inline]
    fn pred_logz(&self, h: &[f32], mid: &mut [f32]) -> f32 {
        self.logz_w1.matvec(h, mid);
        for v in mid.iter_mut() {
            *v = silu(*v);
        }
        let mut out = [0.0f32; 1];
        self.logz_w2.matvec(mid, &mut out);
        out[0]
    }

    #[inline]
    fn pred_disc(
        &self,
        h_penult: &[f32],
        e_leaf: &[f32],
        v6_margin: f32,
        tok_len: f32,
        feat: &mut [f32],
        mid: &mut [f32],
    ) -> f32 {
        let d = self.config.d_model;
        feat[..d].copy_from_slice(h_penult);
        feat[d..2 * d].copy_from_slice(e_leaf);
        feat[2 * d] = v6_margin * 0.1;
        feat[2 * d + 1] = tok_len * 0.1;
        self.disc_w1.matvec(feat, mid);
        for v in mid.iter_mut() {
            *v = silu(*v);
        }
        let mut out = [0.0f32; 1];
        self.disc_w2.matvec(mid, &mut out);
        out[0]
    }

    /// 増分キャッシュを `prefix_ids` 末尾まで進め、`(state, last_hidden)` と実行ステップ数を返す。
    fn advance_prefix_cache(
        &self,
        prefix_ids: &[u32],
        cache: &mut DeltaLmPrefixCache,
        scratch: &mut StepScratch,
        buf_a: &mut [f32],
        buf_b: &mut [f32],
    ) -> (DeltaLmState, Vec<f32>, usize) {
        if cache.tokens == prefix_ids && !cache.last_hidden.is_empty() {
            return (cache.state.clone(), cache.last_hidden.clone(), 0);
        }

        let mut common = 0usize;
        let min_len = cache.tokens.len().min(prefix_ids.len());
        while common < min_len && cache.tokens[common] == prefix_ids[common] {
            common += 1;
        }

        let d = self.config.d_model;
        let mut h_tmp = vec![0.0f32; d];
        let mut steps = 0usize;

        if common == cache.tokens.len() && prefix_ids.len() >= cache.tokens.len() {
            for &tid in &prefix_ids[common..] {
                self.step_token_into(tid, &mut cache.state, scratch, buf_a, buf_b, &mut h_tmp);
                steps += 1;
                cache.tokens.push(tid);
                cache.last_hidden = h_tmp.clone();
                if cache.checkpoints.len() >= MAX_CHECKPOINTS {
                    cache.checkpoints.pop_front();
                }
                cache.checkpoints.push_back((
                    cache.tokens.len(),
                    cache.state.clone(),
                    cache.last_hidden.clone(),
                ));
            }
        } else {
            let mut restored_len = 0usize;
            if let Some((cp_len, cp_state, cp_h)) = cache
                .checkpoints
                .iter()
                .rev()
                .find(|(len, _, _)| *len <= common)
                .cloned()
            {
                cache.state = cp_state;
                cache.last_hidden = cp_h;
                cache.tokens.truncate(cp_len);
                while cache
                    .checkpoints
                    .back()
                    .map(|(l, _, _)| *l > cp_len)
                    .unwrap_or(false)
                {
                    cache.checkpoints.pop_back();
                }
                restored_len = cp_len;
            } else {
                cache.clear();
            }

            let n = prefix_ids.len();
            let cp_start = n.saturating_sub(MAX_CHECKPOINTS);
            for (idx, &tid) in prefix_ids[restored_len..].iter().enumerate() {
                let abs_pos = restored_len + idx + 1;
                self.step_token_into(tid, &mut cache.state, scratch, buf_a, buf_b, &mut h_tmp);
                steps += 1;
                cache.tokens.push(tid);
                cache.last_hidden = h_tmp.clone();
                if abs_pos >= cp_start {
                    if cache.checkpoints.len() >= MAX_CHECKPOINTS {
                        cache.checkpoints.pop_front();
                    }
                    cache.checkpoints.push_back((
                        cache.tokens.len(),
                        cache.state.clone(),
                        cache.last_hidden.clone(),
                    ));
                }
            }
        }

        (cache.state.clone(), cache.last_hidden.clone(), steps)
    }

    /// Stage 1 候補 `(surface, v6_score)` 群を厳密 Prefix-Trie で一括採点する。
    ///
    /// - `cache`: `Some(&mut cache)` で warm IME プレフィックス再利用、`None` で毎回 cold 実行。
    /// - `max_trie_steps`: `Some(limit)` で p95 レイテンシ上限ガード（超過した未展開候補は `v6` フォールバック）。
    pub fn score_candidates(
        &self,
        tok: &Tokenizer,
        left_ctx: &str,
        cands: &[(String, f32)],
        mut cache: Option<&mut DeltaLmPrefixCache>,
        max_trie_steps: Option<usize>,
    ) -> RerankScores {
        let k = cands.len();
        if k == 0 {
            return RerankScores {
                final_scores: Vec::new(),
                s_clm: Vec::new(),
                s_disc: Vec::new(),
                steps: 0,
                clones: 0,
            };
        }

        let left_trim: String = {
            let chars: Vec<char> = left_ctx.chars().collect();
            let start = chars.len().saturating_sub(200);
            chars[start..].iter().collect()
        };
        let max_body = self.config.max_ctx_tokens.saturating_sub(1);
        let top_v6 = cands[0].1;

        let mut seqs: Vec<Vec<u32>> = Vec::with_capacity(k);
        let mut v6_scores = Vec::with_capacity(k);
        let mut v6_margins = Vec::with_capacity(k);
        let mut tok_lens = Vec::with_capacity(k);
        let mut min_len = usize::MAX;

        for (surf, v6_sc) in cands {
            let mut comb = String::with_capacity(left_trim.len() + surf.len());
            comb.push_str(&left_trim);
            comb.push_str(surf);
            let mut raw = tok.encode(&comb, 2048);
            if raw.len() > max_body {
                raw.drain(0..(raw.len() - max_body));
            }
            let mut seq = Vec::with_capacity(raw.len() + 1);
            seq.push(TOKEN_BOS);
            seq.extend_from_slice(&raw);
            min_len = min_len.min(seq.len());
            seqs.push(seq);
            v6_scores.push(*v6_sc);
            v6_margins.push(*v6_sc - top_v6);
            tok_lens.push(tok.encode(surf, 256).len() as f32);
        }

        let mut lcp = 1usize;
        while lcp + 1 < min_len {
            let ref_t = seqs[0][lcp];
            if seqs.iter().all(|s| s[lcp] == ref_t) {
                lcp += 1;
            } else {
                break;
            }
        }

        let d = self.config.d_model;
        let mut scratch = StepScratch::new(&self.config);
        let mut buf_a = vec![0.0f32; d];
        let mut buf_b = vec![0.0f32; d];

        let (base_state, h_lcp, mut steps) = if let Some(ref mut c) = cache {
            self.advance_prefix_cache(&seqs[0][..lcp], c, &mut scratch, &mut buf_a, &mut buf_b)
        } else {
            let mut st = DeltaLmState::new(&self.config);
            let mut h_out = vec![0.0f32; d];
            let mut s_cnt = 0usize;
            for &tid in &seqs[0][..lcp] {
                self.step_token_into(tid, &mut st, &mut scratch, &mut buf_a, &mut buf_b, &mut h_out);
                s_cnt += 1;
            }
            (st, h_out, s_cnt)
        };

        // 共通接頭辞より後ろを Trie 構築（候補順＝Stage 1 上位優先で DFS されるため、
        // max_trie_steps 到達時も上位候補は確実に厳密採点済みになる！）
        let mut root = TrieNode::new();
        for (j, seq) in seqs.iter().enumerate() {
            let mut cur = &mut root;
            for &tid in &seq[lcp..] {
                cur = cur.child_mut(tid);
            }
            cur.terminals.push(j);
        }

        let mut s_clm = vec![f32::NEG_INFINITY; k];
        let mut s_disc = vec![0.0f32; k];
        let mut final_scores = vec![f32::NEG_INFINITY; k];
        let mut z_mid = vec![0.0f32; self.z_hidden];
        let mut d_feat = vec![0.0f32; d * 2 + 2];
        let mut d_mid = vec![0.0f32; self.disc_hidden];
        let mut e_leaf = vec![0.0f32; d];
        let mut clones = 0usize;

        #[allow(clippy::too_many_arguments)]
        fn dfs(
            model: &SuzuriV6Reranker,
            node: &TrieNode,
            mut state: DeltaLmState,
            h_parent: &[f32],
            acc_clm: f32,
            v6_scores: &[f32],
            v6_margins: &[f32],
            tok_lens: &[f32],
            s_clm: &mut [f32],
            s_disc: &mut [f32],
            final_scores: &mut [f32],
            scratch: &mut StepScratch,
            buf_a: &mut [f32],
            buf_b: &mut [f32],
            z_mid: &mut [f32],
            d_feat: &mut [f32],
            d_mid: &mut [f32],
            e_leaf: &mut [f32],
            steps: &mut usize,
            clones: &mut usize,
            max_steps: Option<usize>,
        ) {
            let z_parent = model.pred_logz(h_parent, z_mid);

            let mut expand_indices: Vec<usize> = Vec::new();
            let mut child_clms: Vec<f32> = Vec::with_capacity(node.children.len());

            for (ci_pos, &(tok_id, ref child)) in node.children.iter().enumerate() {
                let tid = (tok_id as usize).min(model.config.vocab_size - 1);
                let u_t = model.tok_embed.dot_row(tid, h_parent);
                let next_clm = acc_clm + (u_t - z_parent);
                child_clms.push(next_clm);

                if !child.terminals.is_empty() {
                    model.tok_embed.copy_row_f32(tid, e_leaf);
                    for &ci in &child.terminals {
                        let d_sc = model.pred_disc(
                            h_parent,
                            e_leaf,
                            v6_margins[ci],
                            tok_lens[ci],
                            d_feat,
                            d_mid,
                        );
                        s_clm[ci] = next_clm;
                        s_disc[ci] = d_sc;
                        final_scores[ci] = model.w_clm * next_clm
                            + model.w_v6 * v6_scores[ci]
                            + model.w_len * tok_lens[ci]
                            + d_sc;
                    }
                }
                if !child.children.is_empty() {
                    expand_indices.push(ci_pos);
                }
            }

            if expand_indices.is_empty() {
                return;
            }
            let last_expand_idx = expand_indices.last().copied();
            let mut next_h = vec![0.0f32; model.config.d_model];

            for &ci_pos in &expand_indices {
                if let Some(lim) = max_steps {
                    if *steps >= lim {
                        break;
                    }
                }
                let (tok_id, ref child) = node.children[ci_pos];
                let next_clm = child_clms[ci_pos];
                if Some(ci_pos) == last_expand_idx {
                    model.step_token_into(tok_id, &mut state, scratch, buf_a, buf_b, &mut next_h);
                    *steps += 1;
                    dfs(
                        model, child, state, &next_h, next_clm, v6_scores, v6_margins, tok_lens,
                        s_clm, s_disc, final_scores, scratch, buf_a, buf_b, z_mid, d_feat, d_mid,
                        e_leaf, steps, clones, max_steps,
                    );
                    return;
                } else {
                    let mut st_clone = state.clone();
                    *clones += 1;
                    model.step_token_into(
                        tok_id,
                        &mut st_clone,
                        scratch,
                        buf_a,
                        buf_b,
                        &mut next_h,
                    );
                    *steps += 1;
                    dfs(
                        model, child, st_clone, &next_h, next_clm, v6_scores, v6_margins, tok_lens,
                        s_clm, s_disc, final_scores, scratch, buf_a, buf_b, z_mid, d_feat, d_mid,
                        e_leaf, steps, clones, max_steps,
                    );
                }
            }
        }

        dfs(
            self,
            &root,
            base_state,
            &h_lcp,
            0.0,
            &v6_scores,
            &v6_margins,
            &tok_lens,
            &mut s_clm,
            &mut s_disc,
            &mut final_scores,
            &mut scratch,
            &mut buf_a,
            &mut buf_b,
            &mut z_mid,
            &mut d_feat,
            &mut d_mid,
            &mut e_leaf,
            &mut steps,
            &mut clones,
            max_trie_steps,
        );

        RerankScores {
            final_scores,
            s_clm,
            s_disc,
            steps,
            clones,
        }
    }
}
