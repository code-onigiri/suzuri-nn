//! Candidate Encoder (Depthwise-Separable Conv1D + Attentive Pooling) および
//! Stage 2 Set-Attention リランカー。

use std::io;

use crate::model::context::attentive_pool;
use crate::model::format::ModelArchive;
use crate::model::ops::{
    DeterministicRng, LinearWeight, dot_f32, l2_normalize_in_place, rms_norm_new, silu,
    softmax_in_place,
};
use crate::types::ModelConfig;

const NORM_EPS: f32 = 1e-5;

/// Candidate Encoder 1 層（Depthwise Conv1D k=3 + Pointwise Linear + Residual RMSNorm）。
#[derive(Debug, Clone)]
pub struct CandConvLayer {
    pub conv_w: Vec<f32>,
    pub conv_b: Vec<f32>,
    pub pw: LinearWeight,
    pub norm: Vec<f32>,
}

impl CandConvLayer {
    pub fn init_deterministic(d_model: usize, rng: &mut DeterministicRng) -> Self {
        Self {
            conv_w: rng.vec(d_model * 3, (1.0 / 3.0f32).sqrt()),
            conv_b: vec![0.0; d_model],
            pw: rng.linear_weight(d_model, d_model, false),
            norm: vec![1.0; d_model],
        }
    }

    pub fn from_archive(d_model: usize, ar: &ModelArchive, idx: usize) -> io::Result<Self> {
        Ok(Self {
            conv_w: ar.take_f32(&format!("cand.conv.{idx}.w"), d_model * 3)?,
            conv_b: ar.take_f32(&format!("cand.conv.{idx}.b"), d_model)?,
            pw: ar.take_linear(&format!("cand.pw.{idx}"), d_model, d_model, false)?,
            norm: ar.take_f32(&format!("cand.norm.{idx}"), d_model)?,
        })
    }

    pub fn write_to_archive(&self, ar: &mut ModelArchive, idx: usize) {
        let d = self.norm.len();
        ar.insert_f32(format!("cand.conv.{idx}.w"), vec![d, 3], self.conv_w.clone());
        ar.insert_f32(format!("cand.conv.{idx}.b"), vec![d], self.conv_b.clone());
        ar.insert_linear(&format!("cand.pw.{idx}"), &self.pw);
        ar.insert_f32(format!("cand.norm.{idx}"), vec![d], self.norm.clone());
    }

    pub fn estimated_bytes(&self) -> usize {
        (self.conv_w.len() + self.conv_b.len() + self.norm.len()) * 4 + self.pw.estimated_bytes()
    }

    pub fn forward(&self, seq: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let t = seq.len();
        let d = self.norm.len();
        let mut out = vec![vec![0.0f32; d]; t];
        let mut tmp = vec![0.0f32; d];
        for i in 0..t {
            for c in 0..d {
                let w = &self.conv_w[c * 3..(c + 1) * 3];
                let left = if i > 0 { seq[i - 1][c] } else { 0.0 };
                let mid = seq[i][c];
                let right = if i + 1 < t { seq[i + 1][c] } else { 0.0 };
                tmp[c] = silu(left * w[0] + mid * w[1] + right * w[2] + self.conv_b[c]);
            }
            let pw_out = self.pw.matvec_new(&tmp);
            let mut res = vec![0.0f32; d];
            for c in 0..d {
                res[c] = seq[i][c] + pw_out[c];
            }
            out[i] = rms_norm_new(&res, &self.norm, NORM_EPS);
        }
        out
    }
}

/// 任意の辞書候補・未知語 `(surface, reading, annotation)` を L2 正規化ベクトル `e_i` へ変換する。
#[derive(Debug, Clone)]
pub struct CandidateEncoder {
    pub layers: Vec<CandConvLayer>,
    pub pool_q: Vec<f32>,
    pub out_proj: LinearWeight,
}

impl CandidateEncoder {
    pub fn init_deterministic(cfg: &ModelConfig, rng: &mut DeterministicRng) -> Self {
        let d = cfg.d_model;
        let scale = (1.0 / d as f32).sqrt();
        Self {
            layers: (0..cfg.n_cand_layers)
                .map(|_| CandConvLayer::init_deterministic(d, rng))
                .collect(),
            pool_q: rng.vec(d, scale),
            out_proj: rng.linear_weight(cfg.d_embed, d, true),
        }
    }

    pub fn from_archive(cfg: &ModelConfig, ar: &ModelArchive) -> io::Result<Self> {
        let mut layers = Vec::with_capacity(cfg.n_cand_layers);
        for i in 0..cfg.n_cand_layers {
            layers.push(CandConvLayer::from_archive(cfg.d_model, ar, i)?);
        }
        Ok(Self {
            layers,
            pool_q: ar.take_f32("cand.pool_q", cfg.d_model)?,
            out_proj: ar.take_linear("cand.out_proj", cfg.d_embed, cfg.d_model, true)?,
        })
    }

    pub fn write_to_archive(&self, ar: &mut ModelArchive) {
        for (i, l) in self.layers.iter().enumerate() {
            l.write_to_archive(ar, i);
        }
        ar.insert_f32(
            "cand.pool_q",
            vec![self.pool_q.len()],
            self.pool_q.clone(),
        );
        ar.insert_linear("cand.out_proj", &self.out_proj);
    }

    pub fn estimated_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.estimated_bytes()).sum::<usize>()
            + self.pool_q.len() * 4
            + self.out_proj.estimated_bytes()
    }

    pub fn encode(&self, token_embeds: &[Vec<f32>]) -> Vec<f32> {
        if token_embeds.is_empty() {
            return vec![0.0f32; self.out_proj.rows];
        }
        let mut h = token_embeds.to_vec();
        for layer in &self.layers {
            h = layer.forward(&h);
        }
        let pooled = attentive_pool(&h, &self.pool_q);
        let mut emb = self.out_proj.matvec_new(&pooled);
        l2_normalize_in_place(&mut emb, NORM_EPS);
        emb
    }
}

/// 位置埋め込みなしの Candidate Self-Attention 1 層（候補順不変）。
#[derive(Debug, Clone)]
pub struct SetAttentionLayer {
    pub norm1: Vec<f32>,
    pub q_proj: LinearWeight,
    pub k_proj: LinearWeight,
    pub v_proj: LinearWeight,
    pub o_proj: LinearWeight,
    pub norm2: Vec<f32>,
    pub ffn_up: LinearWeight,
    pub ffn_down: LinearWeight,
}

impl SetAttentionLayer {
    pub fn init_deterministic(d: usize, rng: &mut DeterministicRng) -> Self {
        Self {
            norm1: vec![1.0; d],
            q_proj: rng.linear_weight(d, d, false),
            k_proj: rng.linear_weight(d, d, false),
            v_proj: rng.linear_weight(d, d, false),
            o_proj: rng.linear_weight(d, d, false),
            norm2: vec![1.0; d],
            ffn_up: rng.linear_weight(2 * d, d, false),
            ffn_down: rng.linear_weight(d, 2 * d, false),
        }
    }

    pub fn from_archive(d: usize, ar: &ModelArchive, idx: usize) -> io::Result<Self> {
        let p = format!("rerank.layers.{idx}");
        Ok(Self {
            norm1: ar.take_f32(&format!("{p}.norm1"), d)?,
            q_proj: ar.take_linear(&format!("{p}.q_proj"), d, d, false)?,
            k_proj: ar.take_linear(&format!("{p}.k_proj"), d, d, false)?,
            v_proj: ar.take_linear(&format!("{p}.v_proj"), d, d, false)?,
            o_proj: ar.take_linear(&format!("{p}.o_proj"), d, d, false)?,
            norm2: ar.take_f32(&format!("{p}.norm2"), d)?,
            ffn_up: ar.take_linear(&format!("{p}.ffn_up"), 2 * d, d, false)?,
            ffn_down: ar.take_linear(&format!("{p}.ffn_down"), d, 2 * d, false)?,
        })
    }

    pub fn write_to_archive(&self, ar: &mut ModelArchive, idx: usize) {
        let d = self.norm1.len();
        let p = format!("rerank.layers.{idx}");
        ar.insert_f32(format!("{p}.norm1"), vec![d], self.norm1.clone());
        ar.insert_linear(&format!("{p}.q_proj"), &self.q_proj);
        ar.insert_linear(&format!("{p}.k_proj"), &self.k_proj);
        ar.insert_linear(&format!("{p}.v_proj"), &self.v_proj);
        ar.insert_linear(&format!("{p}.o_proj"), &self.o_proj);
        ar.insert_f32(format!("{p}.norm2"), vec![d], self.norm2.clone());
        ar.insert_linear(&format!("{p}.ffn_up"), &self.ffn_up);
        ar.insert_linear(&format!("{p}.ffn_down"), &self.ffn_down);
    }

    pub fn estimated_bytes(&self) -> usize {
        (self.norm1.len() + self.norm2.len()) * 4
            + self.q_proj.estimated_bytes()
            + self.k_proj.estimated_bytes()
            + self.v_proj.estimated_bytes()
            + self.o_proj.estimated_bytes()
            + self.ffn_up.estimated_bytes()
            + self.ffn_down.estimated_bytes()
    }

    pub fn forward(&self, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let n = xs.len();
        let d = self.norm1.len();
        let scale = 1.0 / (d as f32).sqrt();

        let normed: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| rms_norm_new(x, &self.norm1, NORM_EPS))
            .collect();
        let qs: Vec<Vec<f32>> = normed.iter().map(|x| self.q_proj.matvec_new(x)).collect();
        let ks: Vec<Vec<f32>> = normed.iter().map(|x| self.k_proj.matvec_new(x)).collect();
        let vs: Vec<Vec<f32>> = normed.iter().map(|x| self.v_proj.matvec_new(x)).collect();

        let mut out = Vec::with_capacity(n);
        let mut weights = vec![0.0f32; n];
        for i in 0..n {
            for j in 0..n {
                weights[j] = dot_f32(&qs[i], &ks[j]) * scale;
            }
            softmax_in_place(&mut weights);
            let mut ctx = vec![0.0f32; d];
            for j in 0..n {
                let w = weights[j];
                for c in 0..d {
                    ctx[c] += w * vs[j][c];
                }
            }
            let attn = self.o_proj.matvec_new(&ctx);
            let mut h1 = vec![0.0f32; d];
            for c in 0..d {
                h1[c] = xs[i][c] + attn[c];
            }
            let h1n = rms_norm_new(&h1, &self.norm2, NORM_EPS);
            let mut up = self.ffn_up.matvec_new(&h1n);
            for v in &mut up {
                *v = silu(*v);
            }
            let down = self.ffn_down.matvec_new(&up);
            let mut h2 = vec![0.0f32; d];
            for c in 0..d {
                h2[c] = h1[c] + down[c];
            }
            out.push(h2);
        }
        out
    }
}

/// Stage 2 リランカー (v3): 文脈メモリ列 (直近 Local 最大32トークン + Global 8スロット) への
/// Multi-Head Cross-Attention と候補間 Set-Attention により、ピンポイント共起照合と
/// 有界・ゼロ平均な残差スコア `delta_i` を出力する。
#[derive(Debug, Clone)]
pub struct Stage2SetReranker {
    pub d_embed: usize,
    pub n_cross_heads: usize,
    pub cross_head_dim: usize,
    /// Cross-Attention Pre-RMSNorm (`[d_embed]`)
    pub cross_norm_kv: Vec<f32>,
    /// Query 射影 (`[d_embed, 2 * d_embed]`): `[e_i; c_query]` -> `q_i`
    pub cross_q_proj: LinearWeight,
    pub cross_k_proj: LinearWeight,
    pub cross_v_proj: LinearWeight,
    pub cross_o_proj: LinearWeight,
    /// Set-Attention 入力射影 (`[d_embed, 3 * d_embed + 7]`)
    /// `[e_i, a_i, e_i * a_i, zscore(s1_i), freq_prior, rank_prior, is_okuri, is_single_kanji, ann_overlap, doc_repeat]`
    pub in_proj: LinearWeight,
    pub layers: Vec<SetAttentionLayer>,
    /// `[1, d_embed]`
    pub out_head: LinearWeight,
}

/// Stage 2 へ渡す候補ごとのスカラー特徴量（Python v4 と 100% 完全一致）。
#[derive(Debug, Clone, Copy)]
pub struct Stage2ScalarFeatures {
    /// Stage 1 ニューラル生ロジット（内部で候補集合内 z-score 正規化される）
    pub stage1_sim: f32,
    /// コーパス条件付き頻度事前スコア `[0.0, 1.0]`
    pub freq_prior: f32,
    /// SKK 辞書順位事前スコア `[0.0, 1.0]`
    pub rank_prior: f32,
    /// 送りあり候補なら 1.0、それ以外は 0.0
    pub is_okuri: f32,
    /// 単漢字候補なら 1.0、それ以外は 0.0
    pub is_single_kanji: f32,
    /// SKK 注釈の漢字・バイグラムと文脈の一致度 `[0.0, 1.0]`
    pub ann_overlap: f32,
    /// 直前・広域文脈内の同一表記リピート近接スコア `[0.0, 1.0]`
    pub doc_repeat: f32,
}

pub const STAGE2_MAX_DELTA: f32 = 8.0;

impl Stage2SetReranker {
    pub fn init_deterministic(cfg: &ModelConfig, rng: &mut DeterministicRng) -> Self {
        let d = cfg.d_embed;
        let mut out_head = rng.linear_weight(1, d, true);
        if let crate::model::ops::WeightData::F32(ref mut w) = out_head.data {
            for v in w.iter_mut() {
                *v *= 0.05;
            }
        }
        Self {
            d_embed: d,
            n_cross_heads: cfg.n_cross_heads,
            cross_head_dim: cfg.cross_head_dim(),
            cross_norm_kv: vec![1.0; d],
            cross_q_proj: rng.linear_weight(d, 2 * d, false),
            cross_k_proj: rng.linear_weight(d, d, false),
            cross_v_proj: rng.linear_weight(d, d, false),
            cross_o_proj: rng.linear_weight(d, d, false),
            in_proj: rng.linear_weight(d, 3 * d + 7, true),
            layers: (0..cfg.n_rerank_layers)
                .map(|_| SetAttentionLayer::init_deterministic(d, rng))
                .collect(),
            out_head,
        }
    }

    pub fn from_archive(cfg: &ModelConfig, ar: &ModelArchive) -> io::Result<Self> {
        let d = cfg.d_embed;
        let mut layers = Vec::with_capacity(cfg.n_rerank_layers);
        for i in 0..cfg.n_rerank_layers {
            layers.push(SetAttentionLayer::from_archive(d, ar, i)?);
        }
        Ok(Self {
            d_embed: d,
            n_cross_heads: cfg.n_cross_heads,
            cross_head_dim: cfg.cross_head_dim(),
            cross_norm_kv: ar.take_f32("rerank.cross_norm_kv", d)?,
            cross_q_proj: ar.take_linear("rerank.cross_q_proj", d, 2 * d, false)?,
            cross_k_proj: ar.take_linear("rerank.cross_k_proj", d, d, false)?,
            cross_v_proj: ar.take_linear("rerank.cross_v_proj", d, d, false)?,
            cross_o_proj: ar.take_linear("rerank.cross_o_proj", d, d, false)?,
            in_proj: ar.take_linear("rerank.in_proj", d, 3 * d + 7, true)?,
            layers,
            out_head: ar.take_linear("rerank.out_head", 1, d, true)?,
        })
    }

    pub fn write_to_archive(&self, ar: &mut ModelArchive) {
        let d = self.d_embed;
        ar.insert_f32("rerank.cross_norm_kv", vec![d], self.cross_norm_kv.clone());
        ar.insert_linear("rerank.cross_q_proj", &self.cross_q_proj);
        ar.insert_linear("rerank.cross_k_proj", &self.cross_k_proj);
        ar.insert_linear("rerank.cross_v_proj", &self.cross_v_proj);
        ar.insert_linear("rerank.cross_o_proj", &self.cross_o_proj);
        ar.insert_linear("rerank.in_proj", &self.in_proj);
        for (i, l) in self.layers.iter().enumerate() {
            l.write_to_archive(ar, i);
        }
        ar.insert_linear("rerank.out_head", &self.out_head);
    }

    pub fn estimated_bytes(&self) -> usize {
        self.cross_norm_kv.len() * 4
            + self.cross_q_proj.estimated_bytes()
            + self.cross_k_proj.estimated_bytes()
            + self.cross_v_proj.estimated_bytes()
            + self.cross_o_proj.estimated_bytes()
            + self.in_proj.estimated_bytes()
            + self.layers.iter().map(|l| l.estimated_bytes()).sum::<usize>()
            + self.out_head.estimated_bytes()
    }

    pub fn score_deltas(
        &self,
        ctx_mem: &[Vec<f32>],
        query_embed: &[f32],
        cand_vecs: &[&[f32]],
        scalars: &[Stage2ScalarFeatures],
    ) -> Vec<f32> {
        let n = cand_vecs.len();
        if n <= 1 {
            return vec![0.0; n];
        }
        let d = self.d_embed;
        let m = ctx_mem.len();

        // 1. 文脈メモリ列の K/V を 1 回だけ射影（全候補で共用）
        let ks: Vec<Vec<f32>> = ctx_mem
            .iter()
            .map(|x| {
                let xn = rms_norm_new(x, &self.cross_norm_kv, NORM_EPS);
                self.cross_k_proj.matvec_new(&xn)
            })
            .collect();
        let vs: Vec<Vec<f32>> = ctx_mem
            .iter()
            .map(|x| {
                let xn = rms_norm_new(x, &self.cross_norm_kv, NORM_EPS);
                self.cross_v_proj.matvec_new(&xn)
            })
            .collect();

        // 2. Stage 1 ロジットを候補集合内で z-score 正規化
        let mean_s1 = scalars.iter().map(|s| s.stage1_sim).sum::<f32>() / (n as f32);
        let var_s1 = scalars
            .iter()
            .map(|s| {
                let diff = s.stage1_sim - mean_s1;
                diff * diff
            })
            .sum::<f32>()
            / (n as f32);
        let inv_std = 1.0 / (var_s1.sqrt() + 1e-5);

        let inv_sqrt_hd = 1.0 / (self.cross_head_dim as f32).sqrt();
        let mut q_in = vec![0.0f32; 2 * d];
        let mut feat = vec![0.0f32; 3 * d + 7];
        let mut hidden = Vec::with_capacity(n);
        let mut attn_w = vec![0.0f32; m];

        for i in 0..n {
            let e = cand_vecs[i];
            // Multi-Head Cross-Attention: q_i = W_q([e_i; c_query]) -> ctx_mem
            q_in[..d].copy_from_slice(e);
            q_in[d..].copy_from_slice(query_embed);
            let q = self.cross_q_proj.matvec_new(&q_in);

            let mut head_concat = vec![0.0f32; d];
            if m > 0 {
                for h in 0..self.n_cross_heads {
                    let off = h * self.cross_head_dim;
                    let qh = &q[off..off + self.cross_head_dim];
                    for j in 0..m {
                        let kh = &ks[j][off..off + self.cross_head_dim];
                        attn_w[j] = dot_f32(qh, kh) * inv_sqrt_hd;
                    }
                    softmax_in_place(&mut attn_w);
                    let oh = &mut head_concat[off..off + self.cross_head_dim];
                    for j in 0..m {
                        let w = attn_w[j];
                        let vh = &vs[j][off..off + self.cross_head_dim];
                        for c in 0..self.cross_head_dim {
                            oh[c] += w * vh[c];
                        }
                    }
                }
            }
            let a = self.cross_o_proj.matvec_new(&head_concat);

            feat[..d].copy_from_slice(e);
            feat[d..2 * d].copy_from_slice(&a);
            for c in 0..d {
                feat[2 * d + c] = e[c] * a[c];
            }
            feat[3 * d] = (scalars[i].stage1_sim - mean_s1) * inv_std;
            feat[3 * d + 1] = scalars[i].freq_prior;
            feat[3 * d + 2] = scalars[i].rank_prior;
            feat[3 * d + 3] = scalars[i].is_okuri;
            feat[3 * d + 4] = scalars[i].is_single_kanji;
            feat[3 * d + 5] = scalars[i].ann_overlap;
            feat[3 * d + 6] = scalars[i].doc_repeat;
            hidden.push(self.in_proj.matvec_new(&feat));
        }

        // 3. 候補間 Set-Attention 2 層
        for layer in &self.layers {
            hidden = layer.forward(&hidden);
        }

        // 4. 有界残差 8.0 * tanh(o_i / 8.0) + 集合内ゼロ平均化
        let mut deltas = Vec::with_capacity(n);
        let mut out1 = [0.0f32; 1];
        for h in &hidden {
            self.out_head.matvec(h, &mut out1);
            deltas.push(STAGE2_MAX_DELTA * (out1[0] / STAGE2_MAX_DELTA).tanh());
        }
        let mean_d = deltas.iter().sum::<f32>() / (n as f32);
        for v in &mut deltas {
            *v -= mean_d;
        }
        deltas
    }
}
