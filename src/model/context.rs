//! 文脈エンコーダ: Fast Local Stream (Gated DeltaNet) + Slow Global Stream (不連続OK Topic Slots)。

use std::io;

use crate::model::format::ModelArchive;
use crate::model::ops::{
    DeterministicRng, LinearWeight, dot_f32, l2_normalize_in_place, rms_norm_new, sigmoid, silu,
    softmax_in_place,
};
use crate::types::ModelConfig;

const NORM_EPS: f32 = 1e-5;

/// Gated DeltaNet 1 層のオンライン状態（ヘッドごとの状態行列 `S_h: [d_h, d_h]`）。
#[derive(Debug, Clone)]
pub struct FastDeltaNetLayerState {
    pub n_heads: usize,
    pub head_dim: usize,
    /// 長さ `n_heads * head_dim * head_dim`
    pub states: Vec<f32>,
}

impl FastDeltaNetLayerState {
    pub fn new(n_heads: usize, head_dim: usize) -> Self {
        Self {
            n_heads,
            head_dim,
            states: vec![0.0f32; n_heads * head_dim * head_dim],
        }
    }

    pub fn reset(&mut self) {
        self.states.fill(0.0);
    }
}

/// Fast Local Stream 全体の状態。アプリ切替や文脈断絶時は `reset()` を呼ぶだけでよい。
#[derive(Debug, Clone)]
pub struct FastContextState {
    pub layers: Vec<FastDeltaNetLayerState>,
    pub last_hidden: Vec<f32>,
    pub has_tokens: bool,
}

impl FastContextState {
    pub fn new(cfg: &ModelConfig) -> Self {
        let hd = cfg.head_dim();
        Self {
            layers: (0..cfg.n_fast_layers)
                .map(|_| FastDeltaNetLayerState::new(cfg.n_fast_heads, hd))
                .collect(),
            last_hidden: vec![0.0f32; cfg.d_model],
            has_tokens: false,
        }
    }

    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.reset();
        }
        self.last_hidden.fill(0.0);
        self.has_tokens = false;
    }
}

/// Gated DeltaNet + SwiGLU ブロック（Pre-RMSNorm）。
#[derive(Debug, Clone)]
pub struct FastDeltaNetLayer {
    pub n_heads: usize,
    pub head_dim: usize,
    pub norm1: Vec<f32>,
    pub q_proj: LinearWeight,
    pub k_proj: LinearWeight,
    pub v_proj: LinearWeight,
    pub alpha_proj: LinearWeight,
    pub beta_proj: LinearWeight,
    pub gate_proj: LinearWeight,
    pub o_proj: LinearWeight,
    pub norm2: Vec<f32>,
    pub ffn_gate: LinearWeight,
    pub ffn_up: LinearWeight,
    pub ffn_down: LinearWeight,
}

impl FastDeltaNetLayer {
    pub fn init_deterministic(cfg: &ModelConfig, rng: &mut DeterministicRng) -> Self {
        let d = cfg.d_model;
        let h = cfg.n_fast_heads;
        let hd = cfg.head_dim();
        let mut alpha_proj = rng.linear_weight(h, d, true);
        // 初期状態では記憶を緩やかに保持するようバイアスを正寄りに設定
        if let Some(ref mut b) = alpha_proj.bias {
            b.fill(1.5);
        }
        Self {
            n_heads: h,
            head_dim: hd,
            norm1: vec![1.0; d],
            q_proj: rng.linear_weight(d, d, false),
            k_proj: rng.linear_weight(d, d, false),
            v_proj: rng.linear_weight(d, d, false),
            alpha_proj,
            beta_proj: rng.linear_weight(h, d, true),
            gate_proj: rng.linear_weight(d, d, false),
            o_proj: rng.linear_weight(d, d, false),
            norm2: vec![1.0; d],
            ffn_gate: rng.linear_weight(2 * d, d, false),
            ffn_up: rng.linear_weight(2 * d, d, false),
            ffn_down: rng.linear_weight(d, 2 * d, false),
        }
    }

    pub fn from_archive(cfg: &ModelConfig, ar: &ModelArchive, idx: usize) -> io::Result<Self> {
        let d = cfg.d_model;
        let h = cfg.n_fast_heads;
        let p = format!("fast.{idx}");
        Ok(Self {
            n_heads: h,
            head_dim: cfg.head_dim(),
            norm1: ar.take_f32(&format!("{p}.norm1"), d)?,
            q_proj: ar.take_linear(&format!("{p}.q_proj"), d, d, false)?,
            k_proj: ar.take_linear(&format!("{p}.k_proj"), d, d, false)?,
            v_proj: ar.take_linear(&format!("{p}.v_proj"), d, d, false)?,
            alpha_proj: ar.take_linear(&format!("{p}.alpha_proj"), h, d, true)?,
            beta_proj: ar.take_linear(&format!("{p}.beta_proj"), h, d, true)?,
            gate_proj: ar.take_linear(&format!("{p}.gate_proj"), d, d, false)?,
            o_proj: ar.take_linear(&format!("{p}.o_proj"), d, d, false)?,
            norm2: ar.take_f32(&format!("{p}.norm2"), d)?,
            ffn_gate: ar.take_linear(&format!("{p}.ffn_gate"), 2 * d, d, false)?,
            ffn_up: ar.take_linear(&format!("{p}.ffn_up"), 2 * d, d, false)?,
            ffn_down: ar.take_linear(&format!("{p}.ffn_down"), d, 2 * d, false)?,
        })
    }

    pub fn write_to_archive(&self, ar: &mut ModelArchive, idx: usize) {
        let d = self.norm1.len();
        let p = format!("fast.{idx}");
        ar.insert_f32(format!("{p}.norm1"), vec![d], self.norm1.clone());
        ar.insert_linear(&format!("{p}.q_proj"), &self.q_proj);
        ar.insert_linear(&format!("{p}.k_proj"), &self.k_proj);
        ar.insert_linear(&format!("{p}.v_proj"), &self.v_proj);
        ar.insert_linear(&format!("{p}.alpha_proj"), &self.alpha_proj);
        ar.insert_linear(&format!("{p}.beta_proj"), &self.beta_proj);
        ar.insert_linear(&format!("{p}.gate_proj"), &self.gate_proj);
        ar.insert_linear(&format!("{p}.o_proj"), &self.o_proj);
        ar.insert_f32(format!("{p}.norm2"), vec![d], self.norm2.clone());
        ar.insert_linear(&format!("{p}.ffn_gate"), &self.ffn_gate);
        ar.insert_linear(&format!("{p}.ffn_up"), &self.ffn_up);
        ar.insert_linear(&format!("{p}.ffn_down"), &self.ffn_down);
    }

    pub fn estimated_bytes(&self) -> usize {
        self.norm1.len() * 4
            + self.norm2.len() * 4
            + self.q_proj.estimated_bytes()
            + self.k_proj.estimated_bytes()
            + self.v_proj.estimated_bytes()
            + self.alpha_proj.estimated_bytes()
            + self.beta_proj.estimated_bytes()
            + self.gate_proj.estimated_bytes()
            + self.o_proj.estimated_bytes()
            + self.ffn_gate.estimated_bytes()
            + self.ffn_up.estimated_bytes()
            + self.ffn_down.estimated_bytes()
    }

    /// 1 トークン分の O(1) 状態更新と順伝播。
    pub fn step(&self, x: &[f32], state: &mut FastDeltaNetLayerState) -> Vec<f32> {
        let d = x.len();
        let xn = rms_norm_new(x, &self.norm1, NORM_EPS);

        let mut q = self.q_proj.matvec_new(&xn);
        let mut k = self.k_proj.matvec_new(&xn);
        let v = self.v_proj.matvec_new(&xn);
        let alpha_raw = self.alpha_proj.matvec_new(&xn);
        let beta_raw = self.beta_proj.matvec_new(&xn);
        let gate_raw = self.gate_proj.matvec_new(&xn);

        let mut attn_out = vec![0.0f32; d];
        let hd = self.head_dim;
        let mut sk = vec![0.0f32; hd];

        for h in 0..self.n_heads {
            let off = h * hd;
            let qh = &mut q[off..off + hd];
            let kh = &mut k[off..off + hd];
            let vh = &v[off..off + hd];
            // SiLU + L2 正規化で Delta Rule の数値安定性を保証
            for j in 0..hd {
                qh[j] = silu(qh[j]);
                kh[j] = silu(kh[j]);
            }
            l2_normalize_in_place(qh, NORM_EPS);
            l2_normalize_in_place(kh, NORM_EPS);

            let alpha = sigmoid(alpha_raw[h]);
            let beta = sigmoid(beta_raw[h]);

            let s_base = h * hd * hd;
            let s_mat = &mut state.states[s_base..s_base + hd * hd];

            // sk = alpha * (S_{t-1} @ k_t)
            for row in 0..hd {
                let r_slice = &s_mat[row * hd..(row + 1) * hd];
                sk[row] = alpha * dot_f32(r_slice, kh);
            }

            // S_t = alpha * S_{t-1} + beta * (v_t - sk) @ k_t^T
            // 同時に o_t = S_t @ q_t を計算
            let oh = &mut attn_out[off..off + hd];
            for row in 0..hd {
                let delta = beta * (vh[row] - sk[row]);
                let r_slice = &mut s_mat[row * hd..(row + 1) * hd];
                let mut acc = 0.0f32;
                for col in 0..hd {
                    let updated = alpha * r_slice[col] + delta * kh[col];
                    r_slice[col] = updated;
                    acc += updated * qh[col];
                }
                oh[row] = acc * silu(gate_raw[off + row]);
            }
        }

        let proj = self.o_proj.matvec_new(&attn_out);
        let mut h1 = vec![0.0f32; d];
        for i in 0..d {
            h1[i] = x[i] + proj[i];
        }

        // SwiGLU FFN
        let h1n = rms_norm_new(&h1, &self.norm2, NORM_EPS);
        let fg = self.ffn_gate.matvec_new(&h1n);
        let fu = self.ffn_up.matvec_new(&h1n);
        let mut f_mid = vec![0.0f32; fg.len()];
        for i in 0..fg.len() {
            f_mid[i] = silu(fg[i]) * fu[i];
        }
        let f_out = self.ffn_down.matvec_new(&f_mid);
        let mut out = vec![0.0f32; d];
        for i in 0..d {
            out[i] = h1[i] + f_out[i];
        }
        out
    }
}

/// 最大 4,000 字・順不同 OK な広域文脈エンコーダ（Depthwise Conv + Perceiver Topic Slots）。
#[derive(Debug, Clone)]
pub struct SlowGlobalEncoder {
    pub d_model: usize,
    pub n_slots: usize,
    /// Depthwise Conv1D (kernel=3) `[d_model * 3]`
    pub conv_w: Vec<f32>,
    pub conv_b: Vec<f32>,
    /// チャンク内 Attentive Pooling クエリ `[d_model]`
    pub pool_q: Vec<f32>,
    /// 位置埋め込みなしトピッククエリ `[n_slots * d_model]`
    pub slot_queries: Vec<f32>,
    pub slot_k_proj: LinearWeight,
    pub slot_v_proj: LinearWeight,
    pub slot_o_proj: LinearWeight,
    pub no_global: Vec<f32>,
}

impl SlowGlobalEncoder {
    pub fn init_deterministic(cfg: &ModelConfig, rng: &mut DeterministicRng) -> Self {
        let d = cfg.d_model;
        let scale = (1.0 / d as f32).sqrt();
        Self {
            d_model: d,
            n_slots: cfg.n_global_slots,
            conv_w: rng.vec(d * 3, (1.0 / 3.0f32).sqrt()),
            conv_b: vec![0.0; d],
            pool_q: rng.vec(d, scale),
            slot_queries: rng.vec(cfg.n_global_slots * d, scale),
            slot_k_proj: rng.linear_weight(d, d, false),
            slot_v_proj: rng.linear_weight(d, d, false),
            slot_o_proj: rng.linear_weight(d, d, false),
            no_global: rng.vec(d, scale),
        }
    }

    pub fn from_archive(cfg: &ModelConfig, ar: &ModelArchive) -> io::Result<Self> {
        let d = cfg.d_model;
        Ok(Self {
            d_model: d,
            n_slots: cfg.n_global_slots,
            conv_w: ar.take_f32("global.conv_w", d * 3)?,
            conv_b: ar.take_f32("global.conv_b", d)?,
            pool_q: ar.take_f32("global.pool_q", d)?,
            slot_queries: ar.take_f32("global.slot_queries", cfg.n_global_slots * d)?,
            slot_k_proj: ar.take_linear("global.slot_k_proj", d, d, false)?,
            slot_v_proj: ar.take_linear("global.slot_v_proj", d, d, false)?,
            slot_o_proj: ar.take_linear("global.slot_o_proj", d, d, false)?,
            no_global: ar.take_f32("global.no_global", d)?,
        })
    }

    pub fn write_to_archive(&self, ar: &mut ModelArchive) {
        let d = self.d_model;
        ar.insert_f32("global.conv_w", vec![d, 3], self.conv_w.clone());
        ar.insert_f32("global.conv_b", vec![d], self.conv_b.clone());
        ar.insert_f32("global.pool_q", vec![d], self.pool_q.clone());
        ar.insert_f32(
            "global.slot_queries",
            vec![self.n_slots, d],
            self.slot_queries.clone(),
        );
        ar.insert_linear("global.slot_k_proj", &self.slot_k_proj);
        ar.insert_linear("global.slot_v_proj", &self.slot_v_proj);
        ar.insert_linear("global.slot_o_proj", &self.slot_o_proj);
        ar.insert_f32("global.no_global", vec![d], self.no_global.clone());
    }

    pub fn estimated_bytes(&self) -> usize {
        (self.conv_w.len()
            + self.conv_b.len()
            + self.pool_q.len()
            + self.slot_queries.len()
            + self.no_global.len())
            * 4
            + self.slot_k_proj.estimated_bytes()
            + self.slot_v_proj.estimated_bytes()
            + self.slot_o_proj.estimated_bytes()
    }

    /// 1 チャンク分のトークン埋め込み列 `[T, d_model]` を単一チャンクベクトル `[d_model]` へ圧縮する。
    pub fn encode_chunk(&self, token_embeds: &[Vec<f32>]) -> Vec<f32> {
        let t = token_embeds.len();
        let d = self.d_model;
        if t == 0 {
            return self.no_global.clone();
        }
        let mut conv_out = vec![vec![0.0f32; d]; t];
        for i in 0..t {
            for c in 0..d {
                let w = &self.conv_w[c * 3..(c + 1) * 3];
                let left = if i > 0 { token_embeds[i - 1][c] } else { 0.0 };
                let mid = token_embeds[i][c];
                let right = if i + 1 < t {
                    token_embeds[i + 1][c]
                } else {
                    0.0
                };
                conv_out[i][c] = silu(left * w[0] + mid * w[1] + right * w[2] + self.conv_b[c]);
            }
        }
        attentive_pool(&conv_out, &self.pool_q)
    }

    /// チャンクベクトル集合 `{g_j}` を `n_slots` 個の個別トピックスロット列 `[n_slots, d_model]` と
    /// その平均ベクトル `h_slow: [d_model]` へ集約する。
    pub fn aggregate_chunks_with_slots(&self, chunk_vecs: &[Vec<f32>]) -> (Vec<f32>, Vec<Vec<f32>>) {
        if chunk_vecs.is_empty() {
            return (self.no_global.clone(), Vec::new());
        }
        let d = self.d_model;
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();
        let keys: Vec<Vec<f32>> = chunk_vecs
            .iter()
            .map(|g| self.slot_k_proj.matvec_new(g))
            .collect();
        let vals: Vec<Vec<f32>> = chunk_vecs
            .iter()
            .map(|g| self.slot_v_proj.matvec_new(g))
            .collect();

        let mut slot_mean = vec![0.0f32; d];
        let mut slots = Vec::with_capacity(self.n_slots);
        let mut weights = vec![0.0f32; chunk_vecs.len()];
        for s in 0..self.n_slots {
            let q = &self.slot_queries[s * d..(s + 1) * d];
            for (j, k) in keys.iter().enumerate() {
                weights[j] = dot_f32(q, k) * inv_sqrt_d;
            }
            softmax_in_place(&mut weights);
            let mut slot_vec = vec![0.0f32; d];
            for (j, v) in vals.iter().enumerate() {
                let w = weights[j];
                for c in 0..d {
                    slot_vec[c] += w * v[c];
                }
            }
            let proj = self.slot_o_proj.matvec_new(&slot_vec);
            for c in 0..d {
                slot_mean[c] += proj[c];
            }
            slots.push(proj);
        }
        let inv_s = 1.0 / (self.n_slots.max(1) as f32);
        for c in &mut slot_mean {
            *c *= inv_s;
        }
        (slot_mean, slots)
    }

    pub fn aggregate_chunks(&self, chunk_vecs: &[Vec<f32>]) -> Vec<f32> {
        self.aggregate_chunks_with_slots(chunk_vecs).0
    }
}

/// 右文脈（カーソル直後テキスト）専用の独立軽量エンコーダ。
/// 右文脈が存在しない通常の IME 入力時は学習済み `no_right` ベクトルを返し、左 `h_fast` を一切汚染しない。
#[derive(Debug, Clone)]
pub struct RightEncoder {
    pub d_model: usize,
    pub conv_w: Vec<f32>,
    pub conv_b: Vec<f32>,
    pub pool_q: Vec<f32>,
    pub no_right: Vec<f32>,
}

impl RightEncoder {
    pub fn init_deterministic(d_model: usize, rng: &mut DeterministicRng) -> Self {
        let scale = (1.0 / d_model as f32).sqrt();
        Self {
            d_model,
            conv_w: rng.vec(d_model * 3, (1.0 / 3.0f32).sqrt()),
            conv_b: vec![0.0; d_model],
            pool_q: rng.vec(d_model, scale),
            no_right: rng.vec(d_model, scale),
        }
    }

    pub fn from_archive(d_model: usize, ar: &ModelArchive) -> io::Result<Self> {
        Ok(Self {
            d_model,
            conv_w: ar.take_f32("right.conv_w", d_model * 3)?,
            conv_b: ar.take_f32("right.conv_b", d_model)?,
            pool_q: ar.take_f32("right.pool_q", d_model)?,
            no_right: ar.take_f32("right.no_right", d_model)?,
        })
    }

    pub fn write_to_archive(&self, ar: &mut ModelArchive) {
        let d = self.d_model;
        ar.insert_f32("right.conv_w", vec![d, 3], self.conv_w.clone());
        ar.insert_f32("right.conv_b", vec![d], self.conv_b.clone());
        ar.insert_f32("right.pool_q", vec![d], self.pool_q.clone());
        ar.insert_f32("right.no_right", vec![d], self.no_right.clone());
    }

    pub fn estimated_bytes(&self) -> usize {
        (self.conv_w.len() + self.conv_b.len() + self.pool_q.len() + self.no_right.len()) * 4
    }

    pub fn encode(&self, token_embeds: &[Vec<f32>]) -> Vec<f32> {
        let t = token_embeds.len();
        let d = self.d_model;
        if t == 0 {
            return self.no_right.clone();
        }
        let mut conv_out = vec![vec![0.0f32; d]; t];
        for i in 0..t {
            for c in 0..d {
                let w = &self.conv_w[c * 3..(c + 1) * 3];
                let left = if i > 0 { token_embeds[i - 1][c] } else { 0.0 };
                let mid = token_embeds[i][c];
                let right = if i + 1 < t {
                    token_embeds[i + 1][c]
                } else {
                    0.0
                };
                conv_out[i][c] = silu(left * w[0] + mid * w[1] + right * w[2] + self.conv_b[c]);
            }
        }
        attentive_pool(&conv_out, &self.pool_q)
    }
}

/// 読みトークン列の順序を保持する軽量 Query Encoder（Depthwise Conv1D k=3 + Attentive Pooling）。
#[derive(Debug, Clone)]
pub struct QueryEncoder {
    pub d_model: usize,
    pub conv_w: Vec<f32>,
    pub conv_b: Vec<f32>,
    pub pool_q: Vec<f32>,
}

impl QueryEncoder {
    pub fn init_deterministic(d_model: usize, rng: &mut DeterministicRng) -> Self {
        let scale = (1.0 / d_model as f32).sqrt();
        Self {
            d_model,
            conv_w: rng.vec(d_model * 3, (1.0 / 3.0f32).sqrt()),
            conv_b: vec![0.0; d_model],
            pool_q: rng.vec(d_model, scale),
        }
    }

    pub fn from_archive(d_model: usize, ar: &ModelArchive) -> io::Result<Self> {
        Ok(Self {
            d_model,
            conv_w: ar.take_f32("query.conv_w", d_model * 3)?,
            conv_b: ar.take_f32("query.conv_b", d_model)?,
            pool_q: ar.take_f32("query.pool_q", d_model)?,
        })
    }

    pub fn write_to_archive(&self, ar: &mut ModelArchive) {
        let d = self.d_model;
        ar.insert_f32("query.conv_w", vec![d, 3], self.conv_w.clone());
        ar.insert_f32("query.conv_b", vec![d], self.conv_b.clone());
        ar.insert_f32("query.pool_q", vec![d], self.pool_q.clone());
    }

    pub fn estimated_bytes(&self) -> usize {
        (self.conv_w.len() + self.conv_b.len() + self.pool_q.len()) * 4
    }

    pub fn encode(&self, token_embeds: &[Vec<f32>]) -> Vec<f32> {
        let t = token_embeds.len();
        let d = self.d_model;
        if t == 0 {
            return vec![0.0f32; d];
        }
        let mut conv_out = vec![vec![0.0f32; d]; t];
        for i in 0..t {
            for c in 0..d {
                let w = &self.conv_w[c * 3..(c + 1) * 3];
                let left = if i > 0 { token_embeds[i - 1][c] } else { 0.0 };
                let mid = token_embeds[i][c];
                let right = if i + 1 < t {
                    token_embeds[i + 1][c]
                } else {
                    0.0
                };
                conv_out[i][c] = silu(left * w[0] + mid * w[1] + right * w[2] + self.conv_b[c]);
            }
        }
        attentive_pool(&conv_out, &self.pool_q)
    }
}

/// クエリベクトルとの内積 Softmax による Attentive Pooling。
pub fn attentive_pool(seq: &[Vec<f32>], query: &[f32]) -> Vec<f32> {
    let d = query.len();
    if seq.is_empty() {
        return vec![0.0f32; d];
    }
    let scale = 1.0 / (d as f32).sqrt();
    let mut scores: Vec<f32> = seq.iter().map(|v| dot_f32(v, query) * scale).collect();
    softmax_in_place(&mut scores);
    let mut out = vec![0.0f32; d];
    for (v, &w) in seq.iter().zip(scores.iter()) {
        for c in 0..d {
            out[c] += w * v[c];
        }
    }
    out
}
