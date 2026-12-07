//! Pure-Rust `SuzuriDeltaLM` (v5 / `SZNN0005`):
//! Gated DeltaNet + Causal Depthwise Conv1d (k=4) + SwiGLU + Weight-Tied LM Head.
//!
//! 特徴:
//! - KV キャッシュゼロ・固定小状態 (`O(1)`、8 層合計 ~430 KiB)
//! - 増分プレフィックスキャッシュ + 巻き戻しリング（境界トークン結合でも O(1) 復帰）
//! - 候補サフィックス Trie による重複ステップゼロの厳密自己回帰対数確率採点
//! - 右文脈 2-pass / 広域文脈 State Prefill 対応

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;
use std::sync::OnceLock;

fn configured_lse_rows(vocab_size: usize) -> usize {
    static CACHED: OnceLock<Option<usize>> = OnceLock::new();
    let opt = *CACHED.get_or_init(|| {
        std::env::var("SUZURI_LSE_ROWS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
    });
    opt.unwrap_or(vocab_size).clamp(256, vocab_size)
}

use crate::model::format::{DELTA_LM_MAGIC, RawTensor, read_tensors_from};
use crate::model::ops::{
    LinearWeight, Q8Vec, WeightData, delta_head_step, l2_normalize_in_place, rms_norm, sigmoid,
    silu,
};
use crate::tokenizer::{TOKEN_BOS, Tokenizer};

const NORM_EPS: f32 = 1e-5;
const MAX_CHECKPOINTS: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaLmConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub ffn_hidden: usize,
    pub conv_kernel: usize,
    pub max_ctx_tokens: usize,
}

impl DeltaLmConfig {
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }
}

#[derive(Debug, Clone)]
pub struct CausalConv1d {
    pub d: usize,
    pub k: usize,
    /// `[d, k]` 行優先
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl CausalConv1d {
    pub fn estimated_bytes(&self) -> usize {
        (self.w.len() + self.b.len()) * 4
    }

    /// 1 トークン分を厳密因果畳み込みし、`hist` (`[(k-1) * d]`) を更新する。
    #[inline]
    pub fn step(&self, x: &[f32], hist: &mut [f32], out: &mut [f32]) {
        let d = self.d;
        let k = self.k;
        let h_slots = k - 1;
        debug_assert_eq!(x.len(), d);
        debug_assert_eq!(out.len(), d);
        debug_assert_eq!(hist.len(), h_slots * d);

        if k == 4 {
            let h0 = &hist[0..d];
            let h1 = &hist[d..2 * d];
            let h2 = &hist[2 * d..3 * d];
            for c in 0..d {
                let w = &self.w[c * 4..c * 4 + 4];
                out[c] = w[0] * h0[c] + w[1] * h1[c] + w[2] * h2[c] + w[3] * x[c] + self.b[c];
            }
            hist.copy_within(d..3 * d, 0);
            hist[2 * d..3 * d].copy_from_slice(x);
        } else {
            for c in 0..d {
                let mut acc = self.b[c];
                let w = &self.w[c * k..(c + 1) * k];
                for s in 0..h_slots {
                    acc += w[s] * hist[s * d + c];
                }
                acc += w[h_slots] * x[c];
                out[c] = acc;
            }
            if h_slots > 1 {
                hist.copy_within(d..h_slots * d, 0);
            }
            if h_slots >= 1 {
                hist[(h_slots - 1) * d..h_slots * d].copy_from_slice(x);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct CausalDeltaNetBlock {
    pub n_heads: usize,
    pub head_dim: usize,
    pub norm1: Vec<f32>,
    pub q_proj: LinearWeight,
    pub k_proj: LinearWeight,
    pub v_proj: LinearWeight,
    pub q_conv: CausalConv1d,
    pub k_conv: CausalConv1d,
    pub v_conv: CausalConv1d,
    pub alpha_proj: LinearWeight,
    pub beta_proj: LinearWeight,
    pub gate_proj: LinearWeight,
    pub o_proj: LinearWeight,
    pub norm2: Vec<f32>,
    pub ffn_gate: LinearWeight,
    pub ffn_up: LinearWeight,
    pub ffn_down: LinearWeight,
}

#[derive(Debug, Clone)]
pub struct LayerState {
    pub q_hist: Vec<f32>,
    pub k_hist: Vec<f32>,
    pub v_hist: Vec<f32>,
    /// `[n_heads * head_dim * head_dim]`
    pub delta_s: Vec<f32>,
}

impl LayerState {
    pub fn new(cfg: &DeltaLmConfig) -> Self {
        let hist_len = cfg.conv_kernel.saturating_sub(1) * cfg.d_model;
        let hd = cfg.head_dim();
        Self {
            q_hist: vec![0.0; hist_len],
            k_hist: vec![0.0; hist_len],
            v_hist: vec![0.0; hist_len],
            delta_s: vec![0.0; cfg.n_heads * hd * hd],
        }
    }

    pub fn reset(&mut self) {
        self.q_hist.fill(0.0);
        self.k_hist.fill(0.0);
        self.v_hist.fill(0.0);
        self.delta_s.fill(0.0);
    }
}

#[derive(Debug, Clone)]
pub struct DeltaLmState {
    pub layers: Vec<LayerState>,
}

impl DeltaLmState {
    pub fn new(cfg: &DeltaLmConfig) -> Self {
        Self {
            layers: (0..cfg.n_layers).map(|_| LayerState::new(cfg)).collect(),
        }
    }

    pub fn reset(&mut self) {
        for l in &mut self.layers {
            l.reset();
        }
    }
}

impl CausalDeltaNetBlock {
    pub fn estimated_bytes(&self) -> usize {
        (self.norm1.len() + self.norm2.len()) * 4
            + self.q_proj.estimated_bytes()
            + self.k_proj.estimated_bytes()
            + self.v_proj.estimated_bytes()
            + self.q_conv.estimated_bytes()
            + self.k_conv.estimated_bytes()
            + self.v_conv.estimated_bytes()
            + self.alpha_proj.estimated_bytes()
            + self.beta_proj.estimated_bytes()
            + self.gate_proj.estimated_bytes()
            + self.o_proj.estimated_bytes()
            + self.ffn_gate.estimated_bytes()
            + self.ffn_up.estimated_bytes()
            + self.ffn_down.estimated_bytes()
    }

    /// ゼロ割当で 1 トークン分をステップし、`out` (`[d]`) に書き込む。
    pub fn step_into(&self, x: &[f32], st: &mut LayerState, scratch: &mut StepScratch, out: &mut [f32]) {
        let d = self.norm1.len();
        let h = self.n_heads;
        let hd = self.head_dim;

        rms_norm(x, &self.norm1, NORM_EPS, &mut scratch.xn);
        scratch.xn_q8.quantize_from(&scratch.xn);

        self.q_proj.matvec_q8(&scratch.xn_q8, &scratch.xn, &mut scratch.q_pre);
        self.k_proj.matvec_q8(&scratch.xn_q8, &scratch.xn, &mut scratch.k_pre);
        self.v_proj.matvec_q8(&scratch.xn_q8, &scratch.xn, &mut scratch.v_pre);

        self.q_conv.step(&scratch.q_pre, &mut st.q_hist, &mut scratch.q);
        self.k_conv.step(&scratch.k_pre, &mut st.k_hist, &mut scratch.k);
        self.v_conv.step(&scratch.v_pre, &mut st.v_hist, &mut scratch.v);

        for v in &mut scratch.q {
            *v = silu(*v);
        }
        for v in &mut scratch.k {
            *v = silu(*v);
        }
        for v in &mut scratch.v {
            *v = silu(*v);
        }
        for head in 0..h {
            let s = head * hd;
            let e = s + hd;
            l2_normalize_in_place(&mut scratch.q[s..e], NORM_EPS);
            l2_normalize_in_place(&mut scratch.k[s..e], NORM_EPS);
        }

        self.alpha_proj.matvec(&scratch.xn, &mut scratch.alpha);
        self.beta_proj.matvec(&scratch.xn, &mut scratch.beta);
        self.gate_proj.matvec_q8(&scratch.xn_q8, &scratch.xn, &mut scratch.gate);
        for v in &mut scratch.alpha {
            *v = sigmoid(*v);
        }
        for v in &mut scratch.beta {
            *v = sigmoid(*v);
        }
        for v in &mut scratch.gate {
            *v = silu(*v);
        }

        let hd2 = hd * hd;
        for head in 0..h {
            let off = head * hd;
            let qh = &scratch.q[off..off + hd];
            let kh = &scratch.k[off..off + hd];
            let vh = &scratch.v[off..off + hd];
            let gh = &scratch.gate[off..off + hd];
            let a = scratch.alpha[head];
            let b = scratch.beta[head];
            let s_mat = &mut st.delta_s[head * hd2..(head + 1) * hd2];
            delta_head_step(
                s_mat,
                qh,
                kh,
                vh,
                gh,
                a,
                b,
                &mut scratch.attn_out[off..off + hd],
            );
        }

        self.o_proj.matvec(&scratch.attn_out, &mut scratch.h1);
        for i in 0..d {
            scratch.h1[i] += x[i];
        }

        rms_norm(&scratch.h1, &self.norm2, NORM_EPS, &mut scratch.h1n);
        scratch.h1n_q8.quantize_from(&scratch.h1n);
        self.ffn_gate.matvec_q8(&scratch.h1n_q8, &scratch.h1n, &mut scratch.ffn_g);
        self.ffn_up.matvec_q8(&scratch.h1n_q8, &scratch.h1n, &mut scratch.ffn_u);
        for i in 0..scratch.ffn_g.len() {
            scratch.ffn_g[i] = silu(scratch.ffn_g[i]) * scratch.ffn_u[i];
        }
        self.ffn_down.matvec(&scratch.ffn_g, out);
        for i in 0..d {
            out[i] += scratch.h1[i];
        }
    }

    pub fn step(&self, x: &[f32], st: &mut LayerState, scratch: &mut StepScratch) -> Vec<f32> {
        let mut out = vec![0.0f32; self.norm1.len()];
        self.step_into(x, st, scratch, &mut out);
        out
    }

    /// `batch` トークンを同時ステップし、全射影行列のメモリ読込を最大 4× 共有する（BFS Trie 専用）。
    /// `xs` / `outs` は `[batch * d]`、`states` は長さ `batch` の各分岐層状態への可変参照配列。
    pub fn step_batch_into(
        &self,
        xs: &[f32],
        states: &mut [&mut LayerState],
        scratch: &mut BatchStepScratch,
        outs: &mut [f32],
    ) {
        let batch = states.len();
        if batch == 0 {
            return;
        }
        let d = self.norm1.len();
        let h = self.n_heads;
        let hd = self.head_dim;
        let hd2 = hd * hd;
        let ff = self.ffn_gate.rows;
        scratch.ensure(batch, d, h, ff);

        for b in 0..batch {
            rms_norm(
                &xs[b * d..(b + 1) * d],
                &self.norm1,
                NORM_EPS,
                &mut scratch.xn[b * d..(b + 1) * d],
            );
            scratch.xn_q8[b].quantize_from(&scratch.xn[b * d..(b + 1) * d]);
        }

        self.q_proj
            .matmul_q8_batch(&scratch.xn_q8[..batch], &scratch.xn[..batch * d], &mut scratch.q_pre[..batch * d], d);
        self.k_proj
            .matmul_q8_batch(&scratch.xn_q8[..batch], &scratch.xn[..batch * d], &mut scratch.k_pre[..batch * d], d);
        self.v_proj
            .matmul_q8_batch(&scratch.xn_q8[..batch], &scratch.xn[..batch * d], &mut scratch.v_pre[..batch * d], d);
        self.gate_proj
            .matmul_q8_batch(&scratch.xn_q8[..batch], &scratch.xn[..batch * d], &mut scratch.gate[..batch * d], d);

        for b in 0..batch {
            let st = &mut *states[b];
            let off_d = b * d;
            let off_h = b * h;
            let q_slice = &mut scratch.q[off_d..off_d + d];
            let k_slice = &mut scratch.k[off_d..off_d + d];
            let v_slice = &mut scratch.v[off_d..off_d + d];
            let g_slice = &mut scratch.gate[off_d..off_d + d];
            let a_slice = &mut scratch.alpha[off_h..off_h + h];
            let b_slice = &mut scratch.beta[off_h..off_h + h];
            let attn_slice = &mut scratch.attn_out[off_d..off_d + d];

            self.q_conv.step(&scratch.q_pre[off_d..off_d + d], &mut st.q_hist, q_slice);
            self.k_conv.step(&scratch.k_pre[off_d..off_d + d], &mut st.k_hist, k_slice);
            self.v_conv.step(&scratch.v_pre[off_d..off_d + d], &mut st.v_hist, v_slice);

            for v in q_slice.iter_mut() {
                *v = silu(*v);
            }
            for v in k_slice.iter_mut() {
                *v = silu(*v);
            }
            for v in v_slice.iter_mut() {
                *v = silu(*v);
            }
            for head in 0..h {
                let s = head * hd;
                let e = s + hd;
                l2_normalize_in_place(&mut q_slice[s..e], NORM_EPS);
                l2_normalize_in_place(&mut k_slice[s..e], NORM_EPS);
            }

            self.alpha_proj.matvec(&scratch.xn[off_d..off_d + d], a_slice);
            self.beta_proj.matvec(&scratch.xn[off_d..off_d + d], b_slice);
            for v in a_slice.iter_mut() {
                *v = sigmoid(*v);
            }
            for v in b_slice.iter_mut() {
                *v = sigmoid(*v);
            }
            for v in g_slice.iter_mut() {
                *v = silu(*v);
            }

            for head in 0..h {
                let off = head * hd;
                let s_mat = &mut st.delta_s[head * hd2..(head + 1) * hd2];
                delta_head_step(
                    s_mat,
                    &q_slice[off..off + hd],
                    &k_slice[off..off + hd],
                    &v_slice[off..off + hd],
                    &g_slice[off..off + hd],
                    a_slice[head],
                    b_slice[head],
                    &mut attn_slice[off..off + hd],
                );
            }
        }

        self.o_proj
            .matmul_f32_batch(&scratch.attn_out[..batch * d], batch, &mut scratch.h1[..batch * d], d);
        for i in 0..batch * d {
            scratch.h1[i] += xs[i];
        }

        for b in 0..batch {
            rms_norm(
                &scratch.h1[b * d..(b + 1) * d],
                &self.norm2,
                NORM_EPS,
                &mut scratch.h1n[b * d..(b + 1) * d],
            );
            scratch.h1n_q8[b].quantize_from(&scratch.h1n[b * d..(b + 1) * d]);
        }
        self.ffn_gate.matmul_q8_batch(
            &scratch.h1n_q8[..batch],
            &scratch.h1n[..batch * d],
            &mut scratch.ffn_g[..batch * ff],
            ff,
        );
        self.ffn_up.matmul_q8_batch(
            &scratch.h1n_q8[..batch],
            &scratch.h1n[..batch * d],
            &mut scratch.ffn_u[..batch * ff],
            ff,
        );
        for i in 0..batch * ff {
            scratch.ffn_g[i] = silu(scratch.ffn_g[i]) * scratch.ffn_u[i];
        }
        self.ffn_down
            .matmul_f32_batch(&scratch.ffn_g[..batch * ff], batch, &mut outs[..batch * d], d);
        for i in 0..batch * d {
            outs[i] += scratch.h1[i];
        }
    }
}

/// BFS バッチステップ用の再利用ワークバッファ。
pub struct BatchStepScratch {
    cap: usize,
    xn: Vec<f32>,
    xn_q8: Vec<Q8Vec>,
    h1n: Vec<f32>,
    h1n_q8: Vec<Q8Vec>,
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
    q_pre: Vec<f32>,
    k_pre: Vec<f32>,
    v_pre: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    gate: Vec<f32>,
    attn_out: Vec<f32>,
    h1: Vec<f32>,
    ffn_g: Vec<f32>,
    ffn_u: Vec<f32>,
}

impl BatchStepScratch {
    pub fn new() -> Self {
        Self {
            cap: 0,
            xn: Vec::new(),
            xn_q8: Vec::new(),
            h1n: Vec::new(),
            h1n_q8: Vec::new(),
            buf_a: Vec::new(),
            buf_b: Vec::new(),
            q_pre: Vec::new(),
            k_pre: Vec::new(),
            v_pre: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            alpha: Vec::new(),
            beta: Vec::new(),
            gate: Vec::new(),
            attn_out: Vec::new(),
            h1: Vec::new(),
            ffn_g: Vec::new(),
            ffn_u: Vec::new(),
        }
    }

    fn ensure(&mut self, batch: usize, d: usize, h: usize, ff: usize) {
        if batch <= self.cap {
            return;
        }
        self.cap = batch;
        self.xn.resize(batch * d, 0.0);
        while self.xn_q8.len() < batch {
            self.xn_q8.push(Q8Vec::new(d));
        }
        self.h1n.resize(batch * d, 0.0);
        while self.h1n_q8.len() < batch {
            self.h1n_q8.push(Q8Vec::new(d));
        }
        self.buf_a.resize(batch * d, 0.0);
        self.buf_b.resize(batch * d, 0.0);
        self.q_pre.resize(batch * d, 0.0);
        self.k_pre.resize(batch * d, 0.0);
        self.v_pre.resize(batch * d, 0.0);
        self.q.resize(batch * d, 0.0);
        self.k.resize(batch * d, 0.0);
        self.v.resize(batch * d, 0.0);
        self.alpha.resize(batch * h, 0.0);
        self.beta.resize(batch * h, 0.0);
        self.gate.resize(batch * d, 0.0);
        self.attn_out.resize(batch * d, 0.0);
        self.h1.resize(batch * d, 0.0);
        self.ffn_g.resize(batch * ff, 0.0);
        self.ffn_u.resize(batch * ff, 0.0);
    }
}

pub struct StepScratch {
    xn: Vec<f32>,
    xn_q8: Q8Vec,
    h1n: Vec<f32>,
    h1n_q8: Q8Vec,
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
    q_pre: Vec<f32>,
    k_pre: Vec<f32>,
    v_pre: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    gate: Vec<f32>,
    attn_out: Vec<f32>,
    h1: Vec<f32>,
    ffn_g: Vec<f32>,
    ffn_u: Vec<f32>,
}

impl StepScratch {
    pub fn new(cfg: &DeltaLmConfig) -> Self {
        let d = cfg.d_model;
        let h = cfg.n_heads;
        let ff = cfg.ffn_hidden;
        Self {
            xn: vec![0.0; d],
            xn_q8: Q8Vec::new(d),
            h1n: vec![0.0; d],
            h1n_q8: Q8Vec::new(d),
            buf_a: vec![0.0; d],
            buf_b: vec![0.0; d],
            q_pre: vec![0.0; d],
            k_pre: vec![0.0; d],
            v_pre: vec![0.0; d],
            q: vec![0.0; d],
            k: vec![0.0; d],
            v: vec![0.0; d],
            alpha: vec![0.0; h],
            beta: vec![0.0; h],
            gate: vec![0.0; d],
            attn_out: vec![0.0; d],
            h1: vec![0.0; d],
            ffn_g: vec![0.0; ff],
            ffn_u: vec![0.0; ff],
        }
    }
}

/// 増分プレフィックスキャッシュ（チェックポイントリング付き）。
#[derive(Debug, Clone)]
pub struct DeltaLmPrefixCache {
    pub tokens: Vec<u32>,
    pub state: DeltaLmState,
    pub last_hidden: Vec<f32>,
    pub(crate) checkpoints: VecDeque<(usize, DeltaLmState, Vec<f32>)>,
    pub cached_lp_tokens: Vec<u32>,
    pub cached_log_probs: Vec<f32>,
}

impl DeltaLmPrefixCache {
    pub fn new(cfg: &DeltaLmConfig) -> Self {
        Self {
            tokens: Vec::new(),
            state: DeltaLmState::new(cfg),
            last_hidden: vec![0.0; cfg.d_model],
            checkpoints: VecDeque::with_capacity(MAX_CHECKPOINTS),
            cached_lp_tokens: Vec::new(),
            cached_log_probs: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.tokens.clear();
        self.state.reset();
        self.last_hidden.fill(0.0);
        self.checkpoints.clear();
        self.cached_lp_tokens.clear();
        self.cached_log_probs.clear();
    }
}

/// Pure-Rust `SuzuriDeltaLM` (`SZNN0005`) 本体。
#[derive(Debug, Clone)]
pub struct SuzuriDeltaLm {
    pub config: DeltaLmConfig,
    pub vocab_fingerprint: u64,
    /// 重み共有 Embedding 兼 LM Head (`[vocab_size, d_model]`, INT8 行量子化)
    pub tok_embed: LinearWeight,
    pub layers: Vec<CausalDeltaNetBlock>,
    pub final_norm: Vec<f32>,
    pub freq_scale: f32,
    pub rank_scale: f32,
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn take_f32_map(
    tensors: &HashMap<String, RawTensor>,
    name: &str,
    expected_len: usize,
) -> io::Result<Vec<f32>> {
    match tensors.get(name) {
        Some(RawTensor::F32 { data, .. }) if data.len() == expected_len => Ok(data.clone()),
        Some(RawTensor::F32 { data, .. }) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("tensor {name} len mismatch: expected {expected_len}, got {}", data.len()),
        )),
        Some(_) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("tensor {name} is not f32"),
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
        Some(_) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("linear {w_name} shape mismatch: expected [{rows}, {cols}]"),
        )),
        None => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("missing linear {w_name}"),
        )),
    }
}

impl SuzuriDeltaLm {
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let f = File::open(path)?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != DELTA_LM_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected magic {:?}, expected SZNN0005", magic),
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
        let _reserved = read_u32(&mut r)?;

        if d_model == 0 || n_heads == 0 || d_model % n_heads != 0 || conv_kernel == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid DeltaLM config in SZNN0005",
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
        let freq_scale = take_f32_map(&tensors, "prior.freq_scale", 1)
            .map(|v| v[0])
            .unwrap_or(1.0);
        let rank_scale = take_f32_map(&tensors, "prior.rank_scale", 1)
            .map(|v| v[0])
            .unwrap_or(0.25);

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

        Ok(Self {
            config,
            vocab_fingerprint,
            tok_embed,
            layers,
            final_norm,
            freq_scale,
            rank_scale,
        })
    }

    pub fn estimated_memory_bytes(&self) -> usize {
        self.tok_embed.estimated_bytes()
            + self.final_norm.len() * 4
            + self.layers.iter().map(|l| l.estimated_bytes()).sum::<usize>()
    }

    /// 語彙 ID の埋め込みベクトルを取り出す。
    pub fn embed_token(&self, token_id: u32) -> Vec<f32> {
        let d = self.config.d_model;
        let id = (token_id as usize).min(self.config.vocab_size.saturating_sub(1));
        if id == 0 {
            return vec![0.0f32; d];
        }
        let off = id * d;
        match &self.tok_embed.data {
            WeightData::F32(data) => data[off..off + d].to_vec(),
            WeightData::I8Row { data, scales, .. } => {
                let s = scales[id];
                data[off..off + d].iter().map(|&q| q as f32 * s).collect()
            }
        }
    }

    /// 1 トークン進めて正規化済み最終隠れ状態 `out` (`[d_model]`) をゼロ割当で計算する（先頭 `n_layers` 層のみ）。
    pub fn step_token_into_n_layers(
        &self,
        n_layers: usize,
        token_id: u32,
        state: &mut DeltaLmState,
        scratch: &mut StepScratch,
        out: &mut [f32],
    ) {
        let d = self.config.d_model;
        let id = (token_id as usize).min(self.config.vocab_size.saturating_sub(1));
        if id == 0 {
            scratch.buf_a.fill(0.0);
        } else {
            self.tok_embed.copy_row_f32(id, &mut scratch.buf_a);
        }
        let nl = n_layers.min(self.layers.len());
        let mut use_a = true;
        for l in 0..nl {
            if use_a {
                // buf_a -> buf_b
                let tmp_in = std::mem::take(&mut scratch.buf_a);
                let mut tmp_out = std::mem::take(&mut scratch.buf_b);
                self.layers[l].step_into(&tmp_in, &mut state.layers[l], scratch, &mut tmp_out);
                scratch.buf_a = tmp_in;
                scratch.buf_b = tmp_out;
            } else {
                let tmp_in = std::mem::take(&mut scratch.buf_b);
                let mut tmp_out = std::mem::take(&mut scratch.buf_a);
                self.layers[l].step_into(&tmp_in, &mut state.layers[l], scratch, &mut tmp_out);
                scratch.buf_b = tmp_in;
                scratch.buf_a = tmp_out;
            }
            use_a = !use_a;
        }
        let final_in = if use_a { &scratch.buf_a } else { &scratch.buf_b };
        debug_assert_eq!(out.len(), d);
        rms_norm(final_in, &self.final_norm, NORM_EPS, out);
    }

    /// 1 トークン進めて正規化済み最終隠れ状態 `h` (`[d_model]`) を返す。
    pub fn step_token(
        &self,
        token_id: u32,
        state: &mut DeltaLmState,
        scratch: &mut StepScratch,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; self.config.d_model];
        self.step_token_into_n_layers(self.layers.len(), token_id, state, scratch, &mut out);
        out
    }

    /// 正規化済み隠れ状態 `h` から全語彙 `log_softmax` (`[vocab_size]`) を並列計算する。
    pub fn compute_log_probs(&self, h: &[f32]) -> Vec<f32> {
        let v = self.config.vocab_size;
        let d = self.config.d_model;
        let mut logits = vec![0.0f32; v];
        let n_threads = std::env::var("SUZURI_INNER_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get().min(4))
                    .unwrap_or(1)
            });

        if n_threads > 1 && v >= 2048 {
            let chunk = (v + n_threads - 1) / n_threads;
            match &self.tok_embed.data {
                WeightData::I8Row { data, scales, .. } => {
                    std::thread::scope(|s| {
                        for (t_idx, out_slice) in logits.chunks_mut(chunk).enumerate() {
                            let row_start = t_idx * chunk;
                            let len = out_slice.len();
                            let d_slice = &data[row_start * d..(row_start + len) * d];
                            let sc_slice = &scales[row_start..row_start + len];
                            s.spawn(move || {
                                for r in 0..len {
                                    let w = &d_slice[r * d..(r + 1) * d];
                                    let mut acc0 = 0.0f32;
                                    let mut acc1 = 0.0f32;
                                    let mut acc2 = 0.0f32;
                                    let mut acc3 = 0.0f32;
                                    let mut i = 0usize;
                                    while i + 4 <= d {
                                        acc0 += w[i] as f32 * h[i];
                                        acc1 += w[i + 1] as f32 * h[i + 1];
                                        acc2 += w[i + 2] as f32 * h[i + 2];
                                        acc3 += w[i + 3] as f32 * h[i + 3];
                                        i += 4;
                                    }
                                    let mut sum = (acc0 + acc1) + (acc2 + acc3);
                                    while i < d {
                                        sum += w[i] as f32 * h[i];
                                        i += 1;
                                    }
                                    out_slice[r] = sum * sc_slice[r];
                                }
                            });
                        }
                    });
                }
                WeightData::F32(data) => {
                    std::thread::scope(|s| {
                        for (t_idx, out_slice) in logits.chunks_mut(chunk).enumerate() {
                            let row_start = t_idx * chunk;
                            let len = out_slice.len();
                            let d_slice = &data[row_start * d..(row_start + len) * d];
                            s.spawn(move || {
                                for r in 0..len {
                                    let w = &d_slice[r * d..(r + 1) * d];
                                    let mut sum = 0.0f32;
                                    for i in 0..d {
                                        sum += w[i] * h[i];
                                    }
                                    out_slice[r] = sum;
                                }
                            });
                        }
                    });
                }
            }
        } else {
            let mut hq = Q8Vec::new(d);
            hq.quantize_from(h);
            self.tok_embed.matvec_q8(&hq, h, &mut logits);
        }

        let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let cutoff = max_v - 14.0;
        let mut sum_exp = 0.0f64;
        for &lv in &logits {
            if lv > cutoff {
                sum_exp += ((lv - max_v) as f64).exp();
            }
        }
        let lse = max_v + (sum_exp.ln() as f32);
        for lv in &mut logits {
            *lv -= lse;
        }
        logits
    }

    /// ゼロ割当で正規化済み隠れ状態 `h` から厳密（または先頭 `SUZURI_LSE_ROWS` 頻出語彙＋対象子トークン）
    /// `lse = logsumexp(W @ h)` と指定子トークン群の `log P` を計算する。
    pub fn compute_child_log_probs(
        &self,
        h: &[f32],
        child_toks: &[u32],
        hq: &mut Q8Vec,
        logits_buf: &mut [f32],
    ) -> Vec<f32> {
        let v = self.config.vocab_size;
        let lse_rows = configured_lse_rows(v);

        hq.quantize_from(h);
        self.tok_embed.matvec_q8_rows(hq, h, lse_rows, logits_buf);

        let mut max_v = f32::NEG_INFINITY;
        for &lv in &logits_buf[..lse_rows] {
            if lv > max_v {
                max_v = lv;
            }
        }
        let mut child_logits = Vec::with_capacity(child_toks.len());
        let mut extra_tail = Vec::new();
        for &tid in child_toks {
            let idx = tid as usize;
            let lv = if idx < lse_rows {
                logits_buf[idx]
            } else if idx < v {
                let val = self.tok_embed.dot_row(idx, h);
                extra_tail.push(val);
                if val > max_v {
                    max_v = val;
                }
                val
            } else {
                -20.0
            };
            child_logits.push(lv);
        }

        let cutoff = max_v - 14.0;
        let mut sum_exp = 0.0f64;
        for &lv in &logits_buf[..lse_rows] {
            if lv > cutoff {
                sum_exp += ((lv - max_v) as f64).exp();
            }
        }
        for &lv in &extra_tail {
            if lv > cutoff {
                sum_exp += ((lv - max_v) as f64).exp();
            }
        }
        let lse = max_v + (sum_exp.ln() as f32);
        child_logits.into_iter().map(|lv| lv - lse).collect()
    }

    /// 増分キャッシュを使って `prefix_ids` 末尾の `(state, hidden, log_probs)` を取得する。
    fn advance_prefix_cache<'a>(
        &self,
        prefix_ids: &[u32],
        cache: &'a mut DeltaLmPrefixCache,
        scratch: &mut StepScratch,
    ) -> (&'a DeltaLmState, &'a [f32]) {
        if cache.cached_lp_tokens == prefix_ids && !cache.cached_log_probs.is_empty() {
            return (&cache.state, &cache.cached_log_probs);
        }

        // 1. 共通プレフィックス長を計算
        let mut common = 0usize;
        let min_len = cache.tokens.len().min(prefix_ids.len());
        while common < min_len && cache.tokens[common] == prefix_ids[common] {
            common += 1;
        }

        if common == cache.tokens.len() && prefix_ids.len() >= cache.tokens.len() {
            // そのまま前方拡張（通常打鍵の O(1) ホットパス）
            for &tok_id in &prefix_ids[common..] {
                let h = self.step_token(tok_id, &mut cache.state, scratch);
                cache.tokens.push(tok_id);
                cache.last_hidden = h;
                if cache.checkpoints.len() >= MAX_CHECKPOINTS {
                    cache.checkpoints.pop_front();
                }
                cache
                    .checkpoints
                    .push_back((cache.tokens.len(), cache.state.clone(), cache.last_hidden.clone()));
            }
        } else {
            // チェックポイントリング内に巻き戻せる位置があるか探索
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
            for (idx, &tok_id) in prefix_ids[restored_len..].iter().enumerate() {
                let abs_pos = restored_len + idx + 1;
                let h = self.step_token(tok_id, &mut cache.state, scratch);
                cache.tokens.push(tok_id);
                cache.last_hidden = h;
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

        cache.cached_log_probs = self.compute_log_probs(&cache.last_hidden);
        cache.cached_lp_tokens.clear();
        cache.cached_lp_tokens.extend_from_slice(prefix_ids);
        (&cache.state, &cache.cached_log_probs)
    }

    /// 候補群を厳密サフィックス Trie で一括採点し、各候補の対数確率を返す。
    ///
    /// - `shortlist_k`: 多トークン候補の深さ >= 1 展開を行う上限件数（先頭トークン + prior 上位）。
    ///   `cands.len() <= shortlist_k` なら全候補を 100% 厳密展開する。
    pub fn score_candidates(
        &self,
        tok: &Tokenizer,
        prefix_text: &str,
        right_text: Option<&str>,
        surfaces: &[&str],
        priors: &[f32],
        shortlist_k: usize,
        cache: &mut DeltaLmPrefixCache,
    ) -> Vec<f32> {
        let k_all = surfaces.len();
        if k_all == 0 {
            return Vec::new();
        }

        let left_trim: String = {
            let chars: Vec<char> = prefix_text.chars().collect();
            let start = chars.len().saturating_sub(200);
            chars[start..].iter().collect()
        };
        let right_trim: String = right_text
            .unwrap_or("")
            .chars()
            .take(8)
            .collect();

        let max_body = self.config.max_ctx_tokens.saturating_sub(1);
        let mut full_seqs: Vec<Vec<u32>> = Vec::with_capacity(k_all);
        let mut min_len = usize::MAX;
        for &surf in surfaces {
            let mut combined = String::with_capacity(left_trim.len() + surf.len() + right_trim.len());
            combined.push_str(&left_trim);
            combined.push_str(surf);
            combined.push_str(&right_trim);
            let mut raw = tok.encode(&combined, 2048);
            if raw.len() > max_body {
                raw.drain(0..(raw.len() - max_body));
            }
            let mut seq = Vec::with_capacity(raw.len() + 1);
            seq.push(TOKEN_BOS);
            seq.extend_from_slice(&raw);
            min_len = min_len.min(seq.len());
            full_seqs.push(seq);
        }

        // 全候補の共通接頭辞長 lcp (>= 1, かつ min_len - 1 以下)
        let mut lcp = 1usize;
        while lcp + 1 < min_len {
            let ref_tok = full_seqs[0][lcp];
            if full_seqs.iter().all(|s| s[lcp] == ref_tok) {
                lcp += 1;
            } else {
                break;
            }
        }

        let mut scratch = StepScratch::new(&self.config);
        let prefix_slice = &full_seqs[0][..lcp];
        let (base_state, base_lp) = self.advance_prefix_cache(prefix_slice, cache, &mut scratch);
        let base_state_clone = base_state.clone();

        // Depth 0: 全候補の先頭サフィックストークンを採点
        let mut scores = vec![0.0f32; k_all];
        let mut t0_counts: HashMap<u32, usize> = HashMap::new();
        for seq in &full_seqs {
            if seq.len() > lcp + 1 {
                *t0_counts.entry(seq[lcp]).or_insert(0) += 1;
            }
        }

        // 境界トークン結合で lcp が 1 トークン手前に巻き戻った場合、大多数が同じ t0（例: "の"）を共有する。
        // その共有 t0 を 1 回だけ先にステップしておくと、全候補の真の先頭文字 logP が正確に比較できる。
        let mut root_extra_states: HashMap<u32, (DeltaLmState, Vec<f32>, f32)> = HashMap::new();
        for (&tid, &cnt) in &t0_counts {
            if cnt >= 6 {
                let lp0 = base_lp.get(tid as usize).copied().unwrap_or(-20.0);
                let mut st1 = base_state_clone.clone();
                let h1 = self.step_token(tid, &mut st1, &mut scratch);
                let lp1 = self.compute_log_probs(&h1);
                root_extra_states.insert(tid, (st1, lp1, lp0));
            }
        }

        let mut need_expand: Vec<(usize, f32, usize)> = Vec::new(); // (cand_idx, sort_key, start_offset_from_lcp)
        for idx in 0..k_all {
            let t0 = full_seqs[idx][lcp];
            let lp0 = base_lp.get(t0 as usize).copied().unwrap_or(-20.0);
            if full_seqs[idx].len() == lcp + 1 {
                scores[idx] = lp0;
            } else if let Some((_, lp1, _)) = root_extra_states.get(&t0) {
                let t1 = full_seqs[idx][lcp + 1] as usize;
                let s01 = lp0 + lp1.get(t1).copied().unwrap_or(-20.0);
                scores[idx] = s01;
                if full_seqs[idx].len() > lcp + 2 {
                    let key = s01 + priors.get(idx).copied().unwrap_or(0.0);
                    need_expand.push((idx, key, 1));
                }
            } else {
                scores[idx] = lp0;
                let key = lp0 + priors.get(idx).copied().unwrap_or(0.0);
                need_expand.push((idx, key, 0));
            }
        }

        if need_expand.is_empty() {
            return scores;
        }

        // 候補数が多い場合は shortlist_k 件だけ多トークン展開。
        // 未展開の多トークン候補が誤って 1 位へ浮上しないよう十分に低いスコア (-40.0) を付ける。
        if need_expand.len() > shortlist_k {
            need_expand.sort_by(|a, b| b.1.total_cmp(&a.1));
            for &(idx, _, _) in &need_expand[shortlist_k..] {
                scores[idx] -= 40.0;
            }
            need_expand.truncate(shortlist_k);
        }

        // サフィックス Trie を構築し、共有接頭辞を 1 回だけステップして厳密採点
        #[derive(Default)]
        struct TrieNode {
            children: HashMap<u32, TrieNode>,
            terminals: Vec<usize>,
        }

        #[allow(clippy::too_many_arguments)]
        fn dfs_expand(
            model: &SuzuriDeltaLm,
            node: &TrieNode,
            mut state: DeltaLmState,
            child_lps: &[(u32, f32)],
            acc_score: f32,
            scores: &mut [f32],
            scratch: &mut StepScratch,
            hq: &mut Q8Vec,
            logits_buf: &mut [f32],
            h_buf: &mut [f32],
        ) {
            let mut expand_list: Vec<(u32, &TrieNode, f32)> = Vec::new();
            for &(tok_id, lp_t) in child_lps {
                if let Some(child) = node.children.get(&tok_id) {
                    let next_score = acc_score + lp_t;
                    for &cand_idx in &child.terminals {
                        scores[cand_idx] = next_score;
                    }
                    if !child.children.is_empty() {
                        expand_list.push((tok_id, child, next_score));
                    }
                }
            }
            if expand_list.is_empty() {
                return;
            }
            let last_i = expand_list.len() - 1;
            let nl = model.layers.len();
            for (ei, (tok_id, child, next_score)) in expand_list.into_iter().enumerate() {
                let next_toks: Vec<u32> = child.children.keys().copied().collect();
                if ei == last_i {
                    // 最後の展開子は state を clone せず in-place 更新！
                    model.step_token_into_n_layers(nl, tok_id, &mut state, scratch, h_buf);
                    let lps = model.compute_child_log_probs(h_buf, &next_toks, hq, logits_buf);
                    let pairs: Vec<(u32, f32)> = next_toks.into_iter().zip(lps).collect();
                    dfs_expand(
                        model, child, state, &pairs, next_score, scores, scratch, hq, logits_buf,
                        h_buf,
                    );
                    return;
                } else {
                    let mut next_state = state.clone();
                    model.step_token_into_n_layers(nl, tok_id, &mut next_state, scratch, h_buf);
                    let lps = model.compute_child_log_probs(h_buf, &next_toks, hq, logits_buf);
                    let pairs: Vec<(u32, f32)> = next_toks.into_iter().zip(lps).collect();
                    dfs_expand(
                        model, child, next_state, &pairs, next_score, scores, scratch, hq,
                        logits_buf, h_buf,
                    );
                }
            }
        }

        // depth 0 から展開するグループ
        let mut root0 = TrieNode::default();
        let mut sub_roots: HashMap<u32, TrieNode> = HashMap::new();
        for &(idx, _, start_off) in &need_expand {
            if start_off == 0 {
                let mut cur = &mut root0;
                for &tid in &full_seqs[idx][lcp..] {
                    cur = cur.children.entry(tid).or_default();
                }
                cur.terminals.push(idx);
            } else {
                let t0 = full_seqs[idx][lcp];
                let mut cur = sub_roots.entry(t0).or_default();
                for &tid in &full_seqs[idx][lcp + 1..] {
                    cur = cur.children.entry(tid).or_default();
                }
                cur.terminals.push(idx);
            }
        }

        let mut hq = Q8Vec::new(self.config.d_model);
        let mut logits_buf = vec![0.0f32; self.config.vocab_size];
        let mut h_buf = vec![0.0f32; self.config.d_model];

        if !root0.children.is_empty() {
            let init_pairs: Vec<(u32, f32)> = root0
                .children
                .keys()
                .map(|&t| (t, base_lp.get(t as usize).copied().unwrap_or(-20.0)))
                .collect();
            dfs_expand(
                self,
                &root0,
                base_state_clone,
                &init_pairs,
                0.0,
                &mut scores,
                &mut scratch,
                &mut hq,
                &mut logits_buf,
                &mut h_buf,
            );
        }
        for (t0, sub_root) in &sub_roots {
            if let Some((st1, lp1, lp0)) = root_extra_states.get(t0) {
                let init_pairs: Vec<(u32, f32)> = sub_root
                    .children
                    .keys()
                    .map(|&t| (t, lp1.get(t as usize).copied().unwrap_or(-20.0)))
                    .collect();
                dfs_expand(
                    self,
                    sub_root,
                    st1.clone(),
                    &init_pairs,
                    *lp0,
                    &mut scores,
                    &mut scratch,
                    &mut hq,
                    &mut logits_buf,
                    &mut h_buf,
                );
            }
        }

        scores
    }

    /// 増分キャッシュを `prefix_ids` 末尾まで進め（log_probs 計算なし）、`(state, last_hidden)` を返す。
    fn advance_prefix_hidden(
        &self,
        prefix_ids: &[u32],
        cache: &mut DeltaLmPrefixCache,
        scratch: &mut StepScratch,
    ) -> (DeltaLmState, Vec<f32>) {
        if cache.tokens == prefix_ids && !cache.last_hidden.is_empty() {
            return (cache.state.clone(), cache.last_hidden.clone());
        }
        let mut common = 0usize;
        let min_len = cache.tokens.len().min(prefix_ids.len());
        while common < min_len && cache.tokens[common] == prefix_ids[common] {
            common += 1;
        }
        let nl = self.layers.len();
        let d = self.config.d_model;
        let mut h_tmp = vec![0.0f32; d];

        if common == cache.tokens.len() && prefix_ids.len() >= cache.tokens.len() {
            for &tid in &prefix_ids[common..] {
                self.step_token_into_n_layers(nl, tid, &mut cache.state, scratch, &mut h_tmp);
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
                self.step_token_into_n_layers(nl, tid, &mut cache.state, scratch, &mut h_tmp);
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
        (cache.state.clone(), cache.last_hidden.clone())
    }

    /// 確定済み左文脈を事前にプレフィックスキャッシュへ読み込む（IME 確定時 O(Δ) 更新）。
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
        let mut scratch = StepScratch::new(&self.config);
        let _ = self.advance_prefix_hidden(&prefix_ids, cache, &mut scratch);
    }

    /// `batch` 個の分岐トークンを層ごとに一括ステップし、重み行列の読込を最大 4× 共有する。
    /// `outs_flat` は `[batch * d_model]`。
    pub fn step_tokens_batch_into(
        &self,
        n_layers: usize,
        token_ids: &[u32],
        states: &mut [DeltaLmState],
        scratch: &mut BatchStepScratch,
        outs_flat: &mut [f32],
    ) {
        let batch = token_ids.len();
        if batch == 0 {
            return;
        }
        debug_assert_eq!(states.len(), batch);
        let d = self.config.d_model;
        let nl = n_layers.min(self.layers.len());
        scratch.ensure(batch, d, self.config.n_heads, self.config.ffn_hidden);

        for b in 0..batch {
            let id = (token_ids[b] as usize).min(self.config.vocab_size.saturating_sub(1));
            let dst = &mut scratch.buf_a[b * d..(b + 1) * d];
            if id == 0 {
                dst.fill(0.0);
            } else {
                self.tok_embed.copy_row_f32(id, dst);
            }
        }

        let mut use_a = true;
        for l in 0..nl {
            let mut layer_refs: Vec<&mut LayerState> =
                states.iter_mut().map(|st| &mut st.layers[l]).collect();
            if use_a {
                let tmp_in = std::mem::take(&mut scratch.buf_a);
                let mut tmp_out = std::mem::take(&mut scratch.buf_b);
                self.layers[l].step_batch_into(
                    &tmp_in[..batch * d],
                    &mut layer_refs,
                    scratch,
                    &mut tmp_out[..batch * d],
                );
                scratch.buf_a = tmp_in;
                scratch.buf_b = tmp_out;
            } else {
                let tmp_in = std::mem::take(&mut scratch.buf_b);
                let mut tmp_out = std::mem::take(&mut scratch.buf_a);
                self.layers[l].step_batch_into(
                    &tmp_in[..batch * d],
                    &mut layer_refs,
                    scratch,
                    &mut tmp_out[..batch * d],
                );
                scratch.buf_b = tmp_in;
                scratch.buf_a = tmp_out;
            }
            use_a = !use_a;
        }

        let final_in = if use_a {
            &scratch.buf_a[..batch * d]
        } else {
            &scratch.buf_b[..batch * d]
        };
        for b in 0..batch {
            rms_norm(
                &final_in[b * d..(b + 1) * d],
                &self.final_norm,
                NORM_EPS,
                &mut outs_flat[b * d..(b + 1) * d],
            );
        }
    }

    /// v6 Stage 2 専用：BFS 層別バッチ Trie（重み行列 4× 共有 + AVX-VNNI + 葉 step ゼロ）で厳密採点する。
    /// `lse_rows_override` が `None` のときは環境変数 `SUZURI_LSE_ROWS`（未設定なら全語彙）を使う。
    pub fn score_candidates_v6_with_lse(
        &self,
        tok: &Tokenizer,
        left_ctx: &str,
        surfaces: &[&str],
        cache: Option<&mut DeltaLmPrefixCache>,
        lse_rows_override: Option<usize>,
    ) -> Vec<f32> {
        let k = surfaces.len();
        if k == 0 {
            return Vec::new();
        }
        let left_trim: String = {
            let chars: Vec<char> = left_ctx.chars().collect();
            let start = chars.len().saturating_sub(200);
            chars[start..].iter().collect()
        };
        let max_body = self.config.max_ctx_tokens.saturating_sub(1);
        let mut seqs: Vec<Vec<u32>> = Vec::with_capacity(k);
        let mut min_len = usize::MAX;
        for &surf in surfaces {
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
        let v = self.config.vocab_size;
        let nl = self.layers.len();
        let lse_rows = lse_rows_override
            .map(|r| r.clamp(256, v))
            .unwrap_or_else(|| configured_lse_rows(v));

        let mut scratch = StepScratch::new(&self.config);
        let (base_state, h_lcp) = if let Some(c) = cache {
            self.advance_prefix_hidden(&seqs[0][..lcp], c, &mut scratch)
        } else {
            let mut st = DeltaLmState::new(&self.config);
            let mut h_out = vec![0.0f32; d];
            for &tid in &seqs[0][..lcp] {
                self.step_token_into_n_layers(nl, tid, &mut st, &mut scratch, &mut h_out);
            }
            (st, h_out)
        };

        struct TrieArenaNode {
            children: Vec<(u32, usize)>,
            terminals: Vec<usize>,
        }
        let mut nodes: Vec<TrieArenaNode> = vec![TrieArenaNode {
            children: Vec::new(),
            terminals: Vec::new(),
        }];
        for (j, seq) in seqs.iter().enumerate() {
            let mut cur = 0usize;
            for &tid in &seq[lcp..] {
                let next_idx = if let Some(&(_, ci)) = nodes[cur].children.iter().find(|(t, _)| *t == tid) {
                    ci
                } else {
                    let ni = nodes.len();
                    nodes.push(TrieArenaNode {
                        children: Vec::new(),
                        terminals: Vec::new(),
                    });
                    nodes[cur].children.push((tid, ni));
                    ni
                };
                cur = next_idx;
            }
            nodes[cur].terminals.push(j);
        }

        let mut scores = vec![0.0f32; k];
        let mut batch_scratch = BatchStepScratch::new();
        let mut hqs: Vec<Q8Vec> = Vec::new();
        let mut hs_flat: Vec<f32> = Vec::new();
        let mut logits_batch: Vec<f32> = Vec::new();

        // BFS フロンティア: (node_idx, state, acc_score) + 対応する hs_flat[bi*d..(bi+1)*d]
        let mut front_nodes: Vec<usize> = vec![0];
        let mut front_states: Vec<DeltaLmState> = vec![base_state];
        let mut front_acc: Vec<f32> = vec![0.0];
        hs_flat.extend_from_slice(&h_lcp);

        while !front_nodes.is_empty() {
            let b_len = front_nodes.len();
            while hqs.len() < b_len {
                hqs.push(Q8Vec::new(d));
            }
            for bi in 0..b_len {
                hqs[bi].quantize_from(&hs_flat[bi * d..(bi + 1) * d]);
            }
            logits_batch.resize(b_len * lse_rows, 0.0);
            self.tok_embed.matmul_q8_rows_batch(
                &hqs[..b_len],
                &hs_flat[..b_len * d],
                lse_rows,
                &mut logits_batch[..b_len * lse_rows],
                lse_rows,
            );

            // 各フロンティアノードの子 logP を計算し、次段の展開リストを構築
            let mut per_parent_expand: Vec<Vec<(usize, u32, f32)>> = vec![Vec::new(); b_len];
            let mut total_next = 0usize;

            for bi in 0..b_len {
                let node = &nodes[front_nodes[bi]];
                if node.children.is_empty() {
                    continue;
                }
                let h_slice = &hs_flat[bi * d..(bi + 1) * d];
                let lb = &logits_batch[bi * lse_rows..(bi + 1) * lse_rows];

                let mut max_v = f32::NEG_INFINITY;
                for &lv in lb {
                    if lv > max_v {
                        max_v = lv;
                    }
                }
                let mut child_logits: Vec<f32> = Vec::with_capacity(node.children.len());
                let mut extra_tail: Vec<f32> = Vec::new();
                for &(tid, _) in &node.children {
                    let idx = tid as usize;
                    let lv = if idx < lse_rows {
                        lb[idx]
                    } else if idx < v {
                        let val = self.tok_embed.dot_row(idx, h_slice);
                        extra_tail.push(val);
                        if val > max_v {
                            max_v = val;
                        }
                        val
                    } else {
                        -20.0
                    };
                    child_logits.push(lv);
                }
                let cutoff = max_v - 14.0;
                let mut sum_exp = 0.0f64;
                for &lv in lb {
                    if lv > cutoff {
                        sum_exp += ((lv - max_v) as f64).exp();
                    }
                }
                for &lv in &extra_tail {
                    if lv > cutoff {
                        sum_exp += ((lv - max_v) as f64).exp();
                    }
                }
                let lse = max_v + (sum_exp.ln() as f32);
                let base_acc = front_acc[bi];

                for (&(tid, child_idx), &lv) in node.children.iter().zip(child_logits.iter()) {
                    let ns = base_acc + (lv - lse);
                    let child = &nodes[child_idx];
                    for &ci in &child.terminals {
                        scores[ci] = ns;
                    }
                    if !child.children.is_empty() {
                        per_parent_expand[bi].push((child_idx, tid, ns));
                        total_next += 1;
                    }
                }
            }

            if total_next == 0 {
                break;
            }

            // 最後の展開子へは親 state をムーブ（ゼロコピー）し、分岐時のみ clone
            let prev_states = std::mem::take(&mut front_states);
            let mut next_nodes: Vec<usize> = Vec::with_capacity(total_next);
            let mut next_toks: Vec<u32> = Vec::with_capacity(total_next);
            let mut next_states: Vec<DeltaLmState> = Vec::with_capacity(total_next);
            let mut next_acc: Vec<f32> = Vec::with_capacity(total_next);

            for (st, exp_list) in prev_states.into_iter().zip(per_parent_expand.into_iter()) {
                let m = exp_list.len();
                if m == 0 {
                    continue;
                }
                for (ei, (c_idx, tid, ns)) in exp_list.into_iter().enumerate() {
                    next_nodes.push(c_idx);
                    next_toks.push(tid);
                    next_acc.push(ns);
                    if ei + 1 == m {
                        next_states.push(st);
                        break;
                    } else {
                        next_states.push(st.clone());
                    }
                }
            }

            hs_flat.resize(total_next * d, 0.0);
            if total_next == 1 {
                self.step_token_into_n_layers(
                    nl,
                    next_toks[0],
                    &mut next_states[0],
                    &mut scratch,
                    &mut hs_flat[..d],
                );
            } else {
                self.step_tokens_batch_into(
                    nl,
                    &next_toks,
                    &mut next_states,
                    &mut batch_scratch,
                    &mut hs_flat[..total_next * d],
                );
            }

            front_nodes = next_nodes;
            front_states = next_states;
            front_acc = next_acc;
        }
        scores
    }

    /// v6 Stage 2 専用：BFS 層別バッチ Trie 採点（`SUZURI_LSE_ROWS` または全語彙を使用）。
    pub fn score_candidates_v6(
        &self,
        tok: &Tokenizer,
        left_ctx: &str,
        surfaces: &[&str],
        cache: Option<&mut DeltaLmPrefixCache>,
    ) -> Vec<f32> {
        self.score_candidates_v6_with_lse(tok, left_ctx, surfaces, cache, None)
    }
}
