//! Pure-Rust Zero-Dep INT8 `SuzuriV6Lattice` (`SZNN0006`) 推論・厳密異表記 Lazy A* K-Best デコーダ。
//!
//! PyTorch 側 `suzuri_train/v6_lattice.py` (`SuzuriV6LatticeModel`, `mode="trans"`) と 100% 同一演算:
//! - 16k サブワード埋込（行単位 INT8）
//! - 2層 Left Context Encoder (`d=128`, 4 heads, SwiGLU) -> 先頭2要約トークン `[mean, last]`
//! - 2層双方向読み Encoder (`d=128`, 4 heads, SwiGLU) -> 読み全体（左＋右の読み）を1パス符号化
//! - 候補辺スコアラー `U(e)` + 低ランク出力隣接遷移 `T(prev, e) = v_out·v_in + W_cls + sparse bigram`
//! - 厳密後ろ向き Viterbi ＋ 前方 Lazy A*（異表記 K-Best）

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

use crate::lattice::{ConnClass, EdgeOrigin, LatticeGraph, normalize_width};

#[inline]
fn is_counter_prefix(surf: &str) -> bool {
    let Some(ch) = surf.chars().next() else {
        return false;
    };
    matches!(
        ch,
        '年' | '月' | '日' | '時' | '分' | '秒' | '週' | '回' | '度' | '歳' | '才' | '人' | '名'
            | '個' | '本' | '枚' | '台' | '匹' | '頭' | '羽' | '冊' | '杯' | '件' | '位' | '番'
            | '階' | '円' | '億' | '万' | '千' | '百' | '割' | '倍' | '％' | '%' | '点' | '種'
            | '社' | '校' | '駅' | '線' | '号' | '章' | '節' | '条' | '項' | '段' | '級' | '組'
            | '話' | '巻' | '曲' | '戦' | '勝' | '敗' | '軒' | '棟' | '戸' | '通' | '問' | '票'
            | '着' | '発' | '脚' | '足' | '隻' | '機' | '両' | '坪' | '畳' | '泊' | '期' | '代'
            | '世' | '版' | '型' | '系' | '次' | '重' | '層' | '柱' | '基' | '門' | '束' | '袋'
            | '箱' | '缶' | '瓶' | '皿' | '玉' | '粒' | '滴' | '筋' | '口' | '品' | '対'
            | '部' | '編' | '篇' | '句' | '行' | '字' | '語' | '文' | '・' | '〜'
            | '-' | '/' | ':' | '.' | 'm' | 'g' | 'k' | 'c' | 'L' | 'W' | 'V' | 'G' | 'M' | 'K'
            | 'T' | 'H' | 'A' | 'B' | 'C' | 'D'
    ) || surf.starts_with("パーセント")
        || surf.starts_with("キロ")
        || surf.starts_with("センチ")
        || surf.starts_with("ミリ")
        || surf.starts_with("メートル")
        || surf.starts_with("グラム")
        || surf.starts_with("リットル")
        || surf.starts_with("バイト")
        || surf.starts_with("ヘルツ")
        || surf.starts_with("ワット")
        || surf.starts_with("ボルト")
        || surf.starts_with("ドル")
        || surf.starts_with("ユーロ")
        || surf.starts_with("時間")
        || surf.starts_with("年間")
        || surf.starts_with("ヶ月")
        || surf.starts_with("か月")
        || surf.starts_with("週間")
        || surf.starts_with("周年")
        || surf.starts_with("番目")
        || surf.starts_with("段階")
}
use crate::model::ops::{LinearWeight, dot_f32};
use crate::ngram::{
    NgramDecodeConfig, SurfaceNgram, bos_hash, eos_hash, hash_surface, num_class_hash,
};
use crate::tokenizer::Tokenizer;

const V6_MAGIC: &[u8; 8] = b"SZNN0006";
const READ_VOCAB_SIZE: usize = 137;
const NUM_ORIGINS: usize = 7;
const NUM_CLASSES: usize = 9;
const MAX_LEFT_TOKS: usize = 64;
const MAX_SURF_TOKS: usize = 8;
const NORM_EPS: f32 = 1e-5;

/// 読み文字（ひらがな・長音・主要記号・ASCII）を 0..137 の決定的 ID へ写像（`build_v6_dag_data.rs` と完全一致）。
#[inline]
pub fn reading_char_to_id(c: char) -> u8 {
    let u = c as u32;
    if (0x3041..=0x3096).contains(&u) {
        return (u - 0x3041 + 1) as u8;
    }
    match c {
        'ー' => 87,
        '、' | '，' | ',' => 88,
        '。' | '．' | '.' => 89,
        '「' => 90,
        '」' => 91,
        '（' | '(' => 92,
        '）' | ')' => 93,
        '・' => 94,
        '！' | '!' => 95,
        '？' | '?' => 96,
        '『' => 97,
        '』' => 98,
        '…' => 99,
        '0'..='9' => (100 + (u - '0' as u32)) as u8,
        'a'..='z' => (110 + (u - 'a' as u32)) as u8,
        'A'..='Z' => (110 + (u - 'A' as u32)) as u8,
        _ => 136,
    }
}

#[inline]
fn origin_to_idx(o: EdgeOrigin) -> usize {
    match o {
        EdgeOrigin::SkkNasi => 0,
        EdgeOrigin::SkkOkuri => 1,
        EdgeOrigin::HiraPass => 2,
        EdgeOrigin::KataPass => 3,
        EdgeOrigin::ArabicNum => 4,
        EdgeOrigin::AsciiLetter => 5,
        EdgeOrigin::RawCopy => 6,
    }
}

#[inline]
fn is_ascii_digits_only(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

#[inline]
fn rmsnorm_into(x: &[f32], w: &[f32], out: &mut [f32]) {
    let d = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / d as f32 + NORM_EPS).sqrt();
    for i in 0..d {
        out[i] = x[i] * inv * w[i];
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[derive(Debug, Clone)]
struct BiTransformerBlock {
    norm1: Vec<f32>,
    qkv: LinearWeight,
    o_proj: LinearWeight,
    norm2: Vec<f32>,
    w_gate: LinearWeight,
    w_up: LinearWeight,
    w_down: LinearWeight,
}

impl BiTransformerBlock {
    fn estimated_bytes(&self) -> usize {
        (self.norm1.len() + self.norm2.len()) * 4
            + self.qkv.estimated_bytes()
            + self.o_proj.estimated_bytes()
            + self.w_gate.estimated_bytes()
            + self.w_up.estimated_bytes()
            + self.w_down.estimated_bytes()
    }

    fn forward_seq(&self, x: &mut [f32], seq_len: usize, d_model: usize, n_heads: usize, d_ff: usize) {
        let head_dim = d_model / n_heads;
        let inv_sqrt_hd = 1.0 / (head_dim as f32).sqrt();

        // 1. Pre-RMSNorm + batched QKV projection for all tokens (4× AVX-VNNI weight reuse)
        let mut norm_all = vec![0.0f32; seq_len * d_model];
        for t in 0..seq_len {
            let xt = &x[t * d_model..(t + 1) * d_model];
            rmsnorm_into(xt, &self.norm1, &mut norm_all[t * d_model..(t + 1) * d_model]);
        }
        let mut qkv_all = vec![0.0f32; seq_len * 3 * d_model];
        self.qkv.matmul_f32_batch(&norm_all, seq_len, &mut qkv_all, 3 * d_model);

        let mut q_all = vec![0.0f32; seq_len * d_model];
        let mut k_all = vec![0.0f32; seq_len * d_model];
        let mut v_all = vec![0.0f32; seq_len * d_model];
        for t in 0..seq_len {
            let qkv_t = &qkv_all[t * 3 * d_model..(t + 1) * 3 * d_model];
            q_all[t * d_model..(t + 1) * d_model].copy_from_slice(&qkv_t[0..d_model]);
            k_all[t * d_model..(t + 1) * d_model].copy_from_slice(&qkv_t[d_model..2 * d_model]);
            v_all[t * d_model..(t + 1) * d_model].copy_from_slice(&qkv_t[2 * d_model..3 * d_model]);
        }

        // 2. Bidirectional Full Multi-Head Self-Attention
        let mut attn_out = vec![0.0f32; seq_len * d_model];
        let mut scores = vec![0.0f32; seq_len];

        for head in 0..n_heads {
            let h_off = head * head_dim;
            for t in 0..seq_len {
                let qt = &q_all[t * d_model + h_off..t * d_model + h_off + head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for s in 0..seq_len {
                    let ks = &k_all[s * d_model + h_off..s * d_model + h_off + head_dim];
                    let sc = dot_f32(qt, ks) * inv_sqrt_hd;
                    scores[s] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in 0..seq_len {
                    let e = (scores[s] - max_s).exp();
                    scores[s] = e;
                    sum_e += e;
                }
                let inv_sum = 1.0 / sum_e;
                let dst = &mut attn_out[t * d_model + h_off..t * d_model + h_off + head_dim];
                for s in 0..seq_len {
                    let w = scores[s] * inv_sum;
                    let vs = &v_all[s * d_model + h_off..s * d_model + h_off + head_dim];
                    for d in 0..head_dim {
                        dst[d] += w * vs[d];
                    }
                }
            }
        }

        // 3. Batched Output projection + residual + SwiGLU FFN + residual (4× AVX-VNNI weight reuse)
        let mut o_all = vec![0.0f32; seq_len * d_model];
        self.o_proj.matmul_f32_batch(&attn_out, seq_len, &mut o_all, d_model);
        for i in 0..seq_len * d_model {
            x[i] += o_all[i];
        }

        for t in 0..seq_len {
            let xt = &x[t * d_model..(t + 1) * d_model];
            rmsnorm_into(xt, &self.norm2, &mut norm_all[t * d_model..(t + 1) * d_model]);
        }
        let mut gate_all = vec![0.0f32; seq_len * d_ff];
        let mut up_all = vec![0.0f32; seq_len * d_ff];
        self.w_gate.matmul_f32_batch(&norm_all, seq_len, &mut gate_all, d_ff);
        self.w_up.matmul_f32_batch(&norm_all, seq_len, &mut up_all, d_ff);
        for i in 0..seq_len * d_ff {
            gate_all[i] = silu(gate_all[i]) * up_all[i];
        }
        self.w_down.matmul_f32_batch(&gate_all, seq_len, &mut o_all, d_model);
        for i in 0..seq_len * d_model {
            x[i] += o_all[i];
        }
    }
}

/// 行単位 INT8 量子化済み埋込テーブル（`[vocab, d]`）。
#[derive(Debug, Clone)]
struct I8Embedding {
    rows: usize,
    cols: usize,
    scales: Vec<f32>,
    data: Vec<i8>,
}

impl I8Embedding {
    #[inline]
    fn add_row_into(&self, id: usize, dst: &mut [f32]) {
        if id >= self.rows {
            return;
        }
        let sc = self.scales[id];
        let row = &self.data[id * self.cols..(id + 1) * self.cols];
        for i in 0..self.cols {
            dst[i] += row[i] as f32 * sc;
        }
    }

    #[inline]
    fn copy_row_into(&self, id: usize, dst: &mut [f32]) {
        if id >= self.rows {
            dst.fill(0.0);
            return;
        }
        let sc = self.scales[id];
        let row = &self.data[id * self.cols..(id + 1) * self.cols];
        for i in 0..self.cols {
            dst[i] = row[i] as f32 * sc;
        }
    }

    fn estimated_bytes(&self) -> usize {
        self.data.len() + self.scales.len() * 4
    }
}

#[derive(Debug, Clone)]
pub struct V6Config {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub n_read_layers: usize,
    pub n_ctx_layers: usize,
    pub d_edge_hidden: usize,
    pub d_trans: usize,
}

/// Pure-Rust INT8 `SuzuriV6Lattice` (`SZNN0006`)。
#[derive(Debug, Clone)]
pub struct SuzuriV6Lattice {
    pub config: V6Config,
    tok_embed: I8Embedding,
    ctx_pos_embed: Vec<f32>,
    empty_ctx_vec: Vec<f32>,
    ctx_blocks: Vec<BiTransformerBlock>,
    ctx_norm: Vec<f32>,

    read_embed: Vec<f32>,
    read_pos_embed: Vec<f32>,
    read_blocks: Vec<BiTransformerBlock>,
    read_norm: Vec<f32>,

    bos_read_vec: Vec<f32>,
    eos_read_vec: Vec<f32>,
    orig_embed: Vec<f32>,
    cls_embed: Vec<f32>,
    edge_fc1: LinearWeight,
    edge_norm: Vec<f32>,
    edge_u_w: Vec<f32>,
    edge_u_b: f32,

    pub w_uni: f32,
    pub w_extra: f32,
    pub w_bi_scale: f32,
    pub w_backoff: f32,
    pub w_eos_bi: f32,
    pub w_eos_backoff: f32,

    w_cls_trans: Vec<f32>, // [10 * 10]
    trans_out_w: Vec<f32>, // [d_trans * d_edge_hidden]
    trans_in_w: Vec<f32>,  // [d_trans * d_edge_hidden]
    bos_trans_out: Vec<f32>,
    eos_trans_in: Vec<f32>,
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_f32_vec<R: Read>(r: &mut R) -> io::Result<Vec<f32>> {
    let n = read_u32(r)? as usize;
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(n);
    for ch in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(out)
}

fn read_i8_matrix<R: Read>(r: &mut R) -> io::Result<(usize, usize, Vec<f32>, Vec<i8>)> {
    let rows = read_u32(r)? as usize;
    let cols = read_u32(r)? as usize;
    let mut s_raw = vec![0u8; rows * 4];
    r.read_exact(&mut s_raw)?;
    let mut scales = Vec::with_capacity(rows);
    for ch in s_raw.chunks_exact(4) {
        scales.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    let mut q_raw = vec![0u8; rows * cols];
    r.read_exact(&mut q_raw)?;
    let data: Vec<i8> = q_raw.into_iter().map(|b| b as i8).collect();
    Ok((rows, cols, scales, data))
}

fn read_i8_linear<R: Read>(r: &mut R, bias: Option<Vec<f32>>) -> io::Result<LinearWeight> {
    let (rows, cols, scales, data) = read_i8_matrix(r)?;
    Ok(LinearWeight::from_i8_row(rows, cols, data, scales, bias))
}

fn read_block<R: Read>(r: &mut R) -> io::Result<BiTransformerBlock> {
    let norm1 = read_f32_vec(r)?;
    let qkv = read_i8_linear(r, None)?;
    let o_proj = read_i8_linear(r, None)?;
    let norm2 = read_f32_vec(r)?;
    let w_gate = read_i8_linear(r, None)?;
    let w_up = read_i8_linear(r, None)?;
    let w_down = read_i8_linear(r, None)?;
    Ok(BiTransformerBlock {
        norm1,
        qkv,
        o_proj,
        norm2,
        w_gate,
        w_up,
        w_down,
    })
}

#[derive(Clone, Copy)]
struct AStarNode {
    parent: u32,
    eid: u32,
    g: f64,
}

#[derive(Clone, Copy)]
struct HeapItem {
    f: f64,
    node_id: u32,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.f.to_bits() == other.f.to_bits() && self.node_id == other.node_id
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap on f
        self.f
            .total_cmp(&other.f)
            .then_with(|| other.node_id.cmp(&self.node_id))
    }
}

pub struct ScoredPrunedGraph {
    pub u_scores: Vec<f32>,
    pub v_out: Vec<f32>, // [E * d_trans]
    pub v_in: Vec<f32>,  // [E * d_trans]
    pub flat_pos: Vec<usize>,
    pub flat_end: Vec<usize>,
    pub flat_cls: Vec<usize>,
    pub flat_uni_raw: Vec<f32>,
    pub flat_surfs: Vec<String>,
    pub bi_map: HashMap<(usize, usize), f32>,
}

impl SuzuriV6Lattice {
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let f = File::open(path)?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != V6_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid SZNN0006 magic",
            ));
        }
        let config = V6Config {
            vocab_size: read_u32(&mut r)? as usize,
            d_model: read_u32(&mut r)? as usize,
            n_heads: read_u32(&mut r)? as usize,
            d_ff: read_u32(&mut r)? as usize,
            n_read_layers: read_u32(&mut r)? as usize,
            n_ctx_layers: read_u32(&mut r)? as usize,
            d_edge_hidden: read_u32(&mut r)? as usize,
            d_trans: read_u32(&mut r)? as usize,
        };

        let (tr, tc, ts, td) = read_i8_matrix(&mut r)?;
        let tok_embed = I8Embedding {
            rows: tr,
            cols: tc,
            scales: ts,
            data: td,
        };
        let ctx_pos_embed = read_f32_vec(&mut r)?;
        let empty_ctx_vec = read_f32_vec(&mut r)?;
        let mut ctx_blocks = Vec::with_capacity(config.n_ctx_layers);
        for _ in 0..config.n_ctx_layers {
            ctx_blocks.push(read_block(&mut r)?);
        }
        let ctx_norm = read_f32_vec(&mut r)?;

        let read_embed = read_f32_vec(&mut r)?;
        let read_pos_embed = read_f32_vec(&mut r)?;
        let mut read_blocks = Vec::with_capacity(config.n_read_layers);
        for _ in 0..config.n_read_layers {
            read_blocks.push(read_block(&mut r)?);
        }
        let read_norm = read_f32_vec(&mut r)?;

        let bos_read_vec = read_f32_vec(&mut r)?;
        let eos_read_vec = read_f32_vec(&mut r)?;
        let orig_embed = read_f32_vec(&mut r)?;
        let cls_embed = read_f32_vec(&mut r)?;
        let (fr, fc, fs, fd) = read_i8_matrix(&mut r)?;
        let fc1_bias = read_f32_vec(&mut r)?;
        let fc_pad = fc.div_ceil(32) * 32;
        let fd_pad = if fc_pad == fc {
            fd
        } else {
            let mut padded = vec![0i8; fr * fc_pad];
            for row in 0..fr {
                padded[row * fc_pad..row * fc_pad + fc]
                    .copy_from_slice(&fd[row * fc..(row + 1) * fc]);
            }
            padded
        };
        let edge_fc1 = LinearWeight::from_i8_row(fr, fc_pad, fd_pad, fs, Some(fc1_bias));
        let edge_norm = read_f32_vec(&mut r)?;
        let edge_u_w = read_f32_vec(&mut r)?;
        let edge_u_b_vec = read_f32_vec(&mut r)?;
        let edge_u_b = edge_u_b_vec[0];

        let scalars = read_f32_vec(&mut r)?;
        let w_cls_trans = read_f32_vec(&mut r)?;
        let trans_out_w = read_f32_vec(&mut r)?;
        let trans_in_w = read_f32_vec(&mut r)?;
        let bos_trans_out = read_f32_vec(&mut r)?;
        let eos_trans_in = read_f32_vec(&mut r)?;

        Ok(Self {
            config,
            tok_embed,
            ctx_pos_embed,
            empty_ctx_vec,
            ctx_blocks,
            ctx_norm,
            read_embed,
            read_pos_embed,
            read_blocks,
            read_norm,
            bos_read_vec,
            eos_read_vec,
            orig_embed,
            cls_embed,
            edge_fc1,
            edge_norm,
            edge_u_w,
            edge_u_b,
            w_uni: scalars[0],
            w_extra: scalars[1],
            w_bi_scale: scalars[2],
            w_backoff: scalars[3],
            w_eos_bi: scalars[4],
            w_eos_backoff: scalars[5],
            w_cls_trans,
            trans_out_w,
            trans_in_w,
            bos_trans_out,
            eos_trans_in,
        })
    }

    pub fn estimated_memory_bytes(&self) -> usize {
        let mut tot = self.tok_embed.estimated_bytes()
            + self.edge_fc1.estimated_bytes()
            + (self.ctx_pos_embed.len()
                + self.empty_ctx_vec.len()
                + self.ctx_norm.len()
                + self.read_embed.len()
                + self.read_pos_embed.len()
                + self.read_norm.len()
                + self.bos_read_vec.len()
                + self.eos_read_vec.len()
                + self.orig_embed.len()
                + self.cls_embed.len()
                + self.edge_norm.len()
                + self.edge_u_w.len()
                + self.w_cls_trans.len()
                + self.trans_out_w.len()
                + self.trans_in_w.len()
                + self.bos_trans_out.len()
                + self.eos_trans_in.len())
                * 4;
        for b in &self.ctx_blocks {
            tot += b.estimated_bytes();
        }
        for b in &self.read_blocks {
            tot += b.estimated_bytes();
        }
        tot
    }

    /// 左文脈 + 双方向読み Encoder を実行し、`H_read [L * d_model]` を返す。
    pub fn encode_reading(&self, read_ids: &[u8], left_toks: &[u32]) -> Vec<f32> {
        let d = self.config.d_model;
        let l_read = read_ids.len();

        // 1. 左文脈要約 [2 * d]
        let mut ctx_pair = vec![0.0f32; 2 * d];
        if !left_toks.is_empty() {
            let c_len = left_toks.len().min(MAX_LEFT_TOKS);
            let mut hc = vec![0.0f32; c_len * d];
            for (t, &tid) in left_toks[..c_len].iter().enumerate() {
                let dst = &mut hc[t * d..(t + 1) * d];
                self.tok_embed.copy_row_into(tid as usize, dst);
                let pos_off = t * d;
                for i in 0..d {
                    dst[i] += self.ctx_pos_embed[pos_off + i];
                }
            }
            for blk in &self.ctx_blocks {
                blk.forward_seq(&mut hc, c_len, d, self.config.n_heads, self.config.d_ff);
            }
            let mut norm_buf = vec![0.0f32; d];
            for t in 0..c_len {
                rmsnorm_into(&hc[t * d..(t + 1) * d], &self.ctx_norm, &mut norm_buf);
                for i in 0..d {
                    ctx_pair[i] += norm_buf[i];
                }
                if t + 1 == c_len {
                    ctx_pair[d..2 * d].copy_from_slice(&norm_buf);
                }
            }
            let inv_c = 1.0 / c_len as f32;
            for i in 0..d {
                ctx_pair[i] *= inv_c;
            }
        } else {
            ctx_pair.copy_from_slice(&self.empty_ctx_vec[..2 * d]);
        }

        // 2. 双方向読み Encoder: [ctx_mean, ctx_last, read_0..read_{L-1}]
        let seq_len = l_read + 2;
        let mut x = vec![0.0f32; seq_len * d];
        x[0..2 * d].copy_from_slice(&ctx_pair);
        for (i, &rid) in read_ids.iter().enumerate() {
            let rid_idx = (rid as usize).min(READ_VOCAB_SIZE - 1);
            x[(i + 2) * d..(i + 3) * d]
                .copy_from_slice(&self.read_embed[rid_idx * d..(rid_idx + 1) * d]);
        }
        for t in 0..seq_len {
            let p_off = t * d;
            let dst = &mut x[t * d..(t + 1) * d];
            for i in 0..d {
                dst[i] += self.read_pos_embed[p_off + i];
            }
        }
        for blk in &self.read_blocks {
            blk.forward_seq(&mut x, seq_len, d, self.config.n_heads, self.config.d_ff);
        }
        let mut h_read = vec![0.0f32; l_read * d];
        for i in 0..l_read {
            rmsnorm_into(
                &x[(i + 2) * d..(i + 3) * d],
                &self.read_norm,
                &mut h_read[i * d..(i + 1) * d],
            );
        }
        h_read
    }

    /// 枝刈り済みラティスの全辺を採点し、`U(e)`, `v_out`, `v_in`, 疎 Bigram マップを返す。
    #[allow(clippy::too_many_arguments)]
    pub fn score_pruned_graph(
        &self,
        graph: &LatticeGraph,
        regrets: &[Vec<f32>],
        prune_margin: f32,
        ngram: &SurfaceNgram,
        ng_cfg: &NgramDecodeConfig,
        tok: &Tokenizer,
        left_ctx: &str,
    ) -> ScoredPrunedGraph {
        let d = self.config.d_model;
        let dh = self.config.d_edge_hidden;
        let r_dim = self.config.d_trans;
        let n = graph.len();

        let read_ids: Vec<u8> = graph
            .hira_chars
            .iter()
            .map(|&c| reading_char_to_id(c))
            .collect();
        let left_toks = tok.encode_tail(left_ctx, MAX_LEFT_TOKS);
        let h_read = self.encode_reading(&read_ids, &left_toks);

        // Prefix sum for O(1) span mean pool
        let mut csum = vec![0.0f32; (n + 1) * d];
        for i in 0..n {
            for k in 0..d {
                csum[(i + 1) * d + k] = csum[i * d + k] + h_read[i * d + k];
            }
        }

        let total_e = graph.total_edges();
        let mut u_scores = Vec::with_capacity(total_e);
        let mut v_out = Vec::with_capacity(total_e * r_dim);
        let mut v_in = Vec::with_capacity(total_e * r_dim);
        let mut flat_pos = Vec::with_capacity(total_e);
        let mut flat_end = Vec::with_capacity(total_e);
        let mut flat_cls = Vec::with_capacity(total_e);
        let mut flat_uni_raw = Vec::with_capacity(total_e);
        let mut flat_surfs = Vec::with_capacity(total_e);
        let mut flat_hash = Vec::with_capacity(total_e);
        let mut flat_alt_hash = Vec::with_capacity(total_e);
        let mut out_ranges = Vec::with_capacity(n);
        let mut incoming: Vec<Vec<usize>> = vec![Vec::new(); n + 1];

        let num_h = num_class_hash();
        let bos_h = bos_hash();
        let eos_h = eos_hash();
        let oov = ngram.default_oov_cost;

        let edge_in_dim = 7 * d + 16 + 16 + 8;
        let edge_in_pad = edge_in_dim.div_ceil(32) * 32;
        let mut x_edges_all = vec![0.0f32; total_e * edge_in_pad];
        let mut u_bases = Vec::with_capacity(total_e);
        let mut h_edge = vec![0.0f32; dh];
        let mut surf_mean = vec![0.0f32; d];
        let mut surf_first = vec![0.0f32; d];
        let trans_scale = 1.0 / (r_dim as f32).sqrt();

        for pos in 0..n {
            let s_id = flat_pos.len();
            for (ei, e) in graph.edges[pos].iter().enumerate() {
                let reg = regrets[pos][ei];
                let h = hash_surface(&e.surface);
                let is_num = e.origin == EdgeOrigin::ArabicNum || is_ascii_digits_only(&e.surface);
                let alt_h = if is_num { num_h } else { 0 };
                let len = (e.end - pos) as f32;
                let uni_opt = ngram.uni_cost(h);
                let is_oov = if uni_opt.is_none() { 1.0f32 } else { 0.0f32 };
                let uni_cost = match uni_opt {
                    Some(u) => u,
                    None => match e.origin {
                        EdgeOrigin::RawCopy => 2.5,
                        EdgeOrigin::ArabicNum => {
                            let base_num = ngram.uni_cost(num_h).unwrap_or(7.5);
                            if len >= 3.0 {
                                base_num + 0.5
                            } else if len >= 2.0 {
                                base_num + 2.5
                            } else {
                                base_num + 4.5
                            }
                        }
                        EdgeOrigin::AsciiLetter => oov + 0.8,
                        EdgeOrigin::KataPass => {
                            if e.surface.contains('ー') && len >= 2.0 {
                                6.5 + 3.6 * len
                            } else if len >= 2.0 {
                                8.5 + 4.5 * len
                            } else {
                                oov + 3.5
                            }
                        }
                        EdgeOrigin::HiraPass => 7.0 + 4.2 * len,
                        EdgeOrigin::SkkOkuri => oov - 1.5 * e.dict_prior + 0.8 * len,
                        EdgeOrigin::SkkNasi => oov - 1.2 * e.dict_prior + 0.8 * len,
                    },
                };

                let mut extra = ng_cfg.boundary_pen;
                if e.origin == EdgeOrigin::RawCopy {
                    extra = 0.05;
                }
                if e.freq_prior > 0.0 {
                    extra -= ng_cfg.cond_freq_weight * e.freq_prior;
                }
                if e.cls == ConnClass::SingleKanji && uni_opt.is_none() {
                    extra += 2.5;
                } else if e.cls == ConnClass::SingleKanji && len <= 1.0 {
                    extra += 0.9;
                }
                if e.origin == EdgeOrigin::ArabicNum && len <= 1.0 {
                    extra += 3.5;
                } else if e.origin == EdgeOrigin::ArabicNum && e.surface.len() == 1 {
                    // 1桁算用数字（例: はち->8）が助数詞・単位・数字を伴わずに一般語へ繋がる誤発火（8ガス等）を抑制
                    let next_has_counter = if e.end < n {
                        graph.edges[e.end].iter().any(|ne| {
                            ne.origin == EdgeOrigin::ArabicNum
                                || ne.origin == EdgeOrigin::RawCopy
                                || is_counter_prefix(&ne.surface)
                        })
                    } else {
                        true
                    };
                    let prev_has_num_prefix = pos > 0
                        && graph.edges[pos - 1].iter().any(|pe| {
                            pe.end == pos
                                && (pe.origin == EdgeOrigin::ArabicNum
                                    || matches!(pe.surface.as_str(), "第" | "約" | "全" | "計" | "・" | "−" | "-"))
                        });
                    if !next_has_counter && !prev_has_num_prefix {
                        extra += 3.2;
                    }
                } else if e.origin == EdgeOrigin::AsciiLetter && e.surface.len() == 1 {
                    // 単独 1 文字英字（例: えー->A が「えーと」を潰す誤発火）を、隣接英字が無い場合のみ抑制
                    let adj_next_ascii = e.end < n
                        && graph.edges[e.end].iter().any(|ne| {
                            ne.origin == EdgeOrigin::AsciiLetter
                                || ne.surface.chars().next().is_some_and(|c| c.is_ascii_alphanumeric())
                        });
                    let adj_prev_ascii = (0..pos).any(|p0| {
                        graph.edges[p0].iter().any(|pe| {
                            pe.end == pos
                                && (pe.origin == EdgeOrigin::AsciiLetter
                                    || pe.surface.chars().last().is_some_and(|c| c.is_ascii_alphanumeric()))
                        })
                    });
                    if !adj_next_ascii && !adj_prev_ascii {
                        extra += 3.2;
                    }
                }

                // Build x_edge
                let eid = flat_pos.len();
                let x_edge = &mut x_edges_all[eid * edge_in_pad..eid * edge_in_pad + edge_in_dim];
                let mut off = 0usize;
                // 1. h_start
                x_edge[off..off + d].copy_from_slice(&h_read[pos * d..(pos + 1) * d]);
                off += d;
                // 2. h_end
                let end_m1 = e.end.saturating_sub(1);
                x_edge[off..off + d].copy_from_slice(&h_read[end_m1 * d..(end_m1 + 1) * d]);
                off += d;
                // 3. h_mean
                let inv_l = 1.0 / len.max(1.0);
                for k in 0..d {
                    x_edge[off + k] = (csum[e.end * d + k] - csum[pos * d + k]) * inv_l;
                }
                off += d;
                // 4. h_prev
                if pos > 0 {
                    x_edge[off..off + d].copy_from_slice(&h_read[(pos - 1) * d..pos * d]);
                } else {
                    x_edge[off..off + d].copy_from_slice(&self.bos_read_vec);
                }
                off += d;
                // 5. h_next
                if e.end < n {
                    x_edge[off..off + d].copy_from_slice(&h_read[e.end * d..(e.end + 1) * d]);
                } else {
                    x_edge[off..off + d].copy_from_slice(&self.eos_read_vec);
                }
                off += d;

                // 6-7. surf_mean, surf_first
                let stoks = tok.encode(&e.surface, MAX_SURF_TOKS);
                surf_mean.fill(0.0);
                if stoks.is_empty() {
                    surf_first.fill(0.0);
                } else {
                    self.tok_embed.copy_row_into(stoks[0] as usize, &mut surf_first);
                    for &t in &stoks {
                        self.tok_embed.add_row_into(t as usize, &mut surf_mean);
                    }
                    let inv_st = 1.0 / stoks.len() as f32;
                    for k in 0..d {
                        surf_mean[k] *= inv_st;
                    }
                }
                x_edge[off..off + d].copy_from_slice(&surf_mean);
                off += d;
                x_edge[off..off + d].copy_from_slice(&surf_first);
                off += d;

                // 8-9. orig_emb, cls_emb
                let o_idx = origin_to_idx(e.origin).min(NUM_ORIGINS - 1);
                x_edge[off..off + 16].copy_from_slice(&self.orig_embed[o_idx * 16..(o_idx + 1) * 16]);
                off += 16;
                let c_idx = (e.cls as usize).min(NUM_CLASSES - 1);
                x_edge[off..off + 16].copy_from_slice(&self.cls_embed[c_idx * 16..(c_idx + 1) * 16]);
                off += 16;

                // 10. 8 scalar features
                let surf_clen = e.surface.chars().count() as f32;
                let feats = [
                    uni_cost / 20.0,
                    is_oov,
                    e.freq_prior,
                    e.dict_prior,
                    (reg / prune_margin).min(1.5),
                    len / 10.0,
                    surf_clen / 10.0,
                    extra / 5.0,
                ];
                x_edge[off..off + 8].copy_from_slice(&feats);
                u_bases.push(-self.w_uni * uni_cost - self.w_extra * extra);

                flat_pos.push(pos);
                flat_end.push(e.end);
                flat_cls.push(c_idx);
                flat_uni_raw.push(uni_cost);
                flat_surfs.push(e.surface.clone());
                flat_hash.push(h);
                flat_alt_hash.push(alt_h);
                incoming[e.end].push(eid);
            }
            out_ranges.push((s_id, flat_pos.len()));
        }

        // 全辺一括 edge_fc1 バッチ AVX-VNNI 行列積（重み 4× 再利用）
        let e_tot = flat_pos.len();
        let mut h1_all = vec![0.0f32; e_tot * dh];
        self.edge_fc1
            .matmul_f32_batch(&x_edges_all, e_tot, &mut h1_all, dh);

        for eid in 0..e_tot {
            let h1_e = &h1_all[eid * dh..(eid + 1) * dh];
            rmsnorm_into(h1_e, &self.edge_norm, &mut h_edge);
            for v in &mut h_edge {
                *v = silu(*v);
            }
            let u_neural = dot_f32(&self.edge_u_w, &h_edge) + self.edge_u_b;
            u_scores.push(u_neural + u_bases[eid]);

            for r in 0..r_dim {
                let vo = dot_f32(&self.trans_out_w[r * dh..(r + 1) * dh], &h_edge) * trans_scale;
                let vi = dot_f32(&self.trans_in_w[r * dh..(r + 1) * dh], &h_edge) * trans_scale;
                v_out.push(vo);
                v_in.push(vi);
            }
        }

        // 疎 Bigram マップ構築
        let bos_eid = e_tot;
        let eos_eid = e_tot + 1;
        let mut bi_map: HashMap<(usize, usize), f32> = HashMap::with_capacity(e_tot);

        if n > 0 {
            let (s0, e0) = out_ranges[0];
            for ne in s0..e0 {
                let nh = flat_hash[ne];
                let na = flat_alt_hash[ne];
                if let Some(c) = ngram
                    .bi_cost(bos_h, nh)
                    .or_else(|| if na != 0 { ngram.bi_cost(bos_h, na) } else { None })
                {
                    bi_map.insert((bos_eid, ne), c);
                }
            }
            for pos in 1..n {
                let (os, oe) = out_ranges[pos];
                for &pe in &incoming[pos] {
                    let ph = flat_hash[pe];
                    let pa = flat_alt_hash[pe];
                    for ne in os..oe {
                        let nh = flat_hash[ne];
                        let na = flat_alt_hash[ne];
                        let bi = ngram
                            .bi_cost(ph, nh)
                            .or_else(|| if na != 0 { ngram.bi_cost(ph, na) } else { None })
                            .or_else(|| if pa != 0 { ngram.bi_cost(pa, nh) } else { None });
                        if let Some(c) = bi {
                            bi_map.insert((pe, ne), c);
                        }
                    }
                }
            }
            for &pe in &incoming[n] {
                if let Some(c) = ngram.bi_cost(flat_hash[pe], eos_h) {
                    bi_map.insert((pe, eos_eid), c);
                }
            }
        }

        ScoredPrunedGraph {
            u_scores,
            v_out,
            v_in,
            flat_pos,
            flat_end,
            flat_cls,
            flat_uni_raw,
            flat_surfs,
            bi_map,
        }
    }

    /// 採点済みラティス上で厳密後ろ向き Viterbi ＋ 前方 Lazy A*（異表記 K-Best）を実行する。
    pub fn k_best_from_scored(
        &self,
        sg: &ScoredPrunedGraph,
        read_len: usize,
        k: usize,
        max_pops: usize,
    ) -> Vec<(String, f32)> {
        let e_tot = sg.u_scores.len();
        if read_len == 0 || e_tot == 0 || k == 0 {
            return Vec::new();
        }
        let r_dim = self.config.d_trans;
        let cls_stride = NUM_CLASSES + 1;
        let bos_eid = e_tot;
        let eos_eid = e_tot + 1;

        let mut out_by_pos: Vec<Vec<usize>> = vec![Vec::new(); read_len];
        let mut in_by_pos: Vec<Vec<usize>> = vec![Vec::new(); read_len + 1];
        for eid in 0..e_tot {
            out_by_pos[sg.flat_pos[eid]].push(eid);
            in_by_pos[sg.flat_end[eid]].push(eid);
        }

        const NEG_INF: f64 = -1e18;
        let mut bwd = vec![NEG_INF; e_tot + 1];

        // EOS
        for &eid in &in_by_pos[read_len] {
            let vo = &sg.v_out[eid * r_dim..(eid + 1) * r_dim];
            let eos_dot = dot_f32(vo, &self.eos_trans_in) as f64;
            let eos_c = self.w_cls_trans[sg.flat_cls[eid] * cls_stride + NUM_CLASSES] as f64;
            let eos_b = match sg.bi_map.get(&(eid, eos_eid)) {
                Some(&bc) => (-self.w_eos_bi * bc) as f64,
                None => (-self.w_eos_backoff) as f64,
            };
            bwd[eid] = eos_dot + eos_c + eos_b;
        }

        // 位置別遷移キャッシュ（行=in_by_pos[p], 列=out_by_pos[p]）
        let mut trans_cache: Vec<Vec<f64>> = vec![Vec::new(); read_len];
        let mut in_local_idx = vec![0usize; e_tot];

        for p in (1..read_len).rev() {
            let in_e = &in_by_pos[p];
            let out_e = &out_by_pos[p];
            if in_e.is_empty() || out_e.is_empty() {
                continue;
            }
            let k_in = in_e.len();
            let k_out = out_e.len();
            let mut tm = vec![NEG_INF; k_in * k_out];
            for (i, &pe) in in_e.iter().enumerate() {
                in_local_idx[pe] = i;
                let vo = &sg.v_out[pe * r_dim..(pe + 1) * r_dim];
                let pc_row = sg.flat_cls[pe] * cls_stride;
                let mut best_in = NEG_INF;
                for (j, &ne) in out_e.iter().enumerate() {
                    let vi = &sg.v_in[ne * r_dim..(ne + 1) * r_dim];
                    let dot = dot_f32(vo, vi) as f64;
                    let c_sc = self.w_cls_trans[pc_row + sg.flat_cls[ne]] as f64;
                    let b_sc = match sg.bi_map.get(&(pe, ne)) {
                        Some(&bc) => {
                            (-self.w_bi_scale * bc + self.w_uni * sg.flat_uni_raw[ne]) as f64
                        }
                        None => (-self.w_backoff) as f64,
                    };
                    let step = sg.u_scores[ne] as f64 + dot + c_sc + b_sc;
                    tm[i * k_out + j] = step;
                    let cand = step + bwd[ne];
                    if cand > best_in {
                        best_in = cand;
                    }
                }
                bwd[pe] = best_in;
            }
            trans_cache[p] = tm;
        }

        // BOS -> pos=0
        let out0 = &out_by_pos[0];
        if out0.is_empty() {
            return Vec::new();
        }
        let mut bos_step = Vec::with_capacity(out0.len());
        let mut best_bos = NEG_INF;
        for &eid in out0 {
            let vi = &sg.v_in[eid * r_dim..(eid + 1) * r_dim];
            let dot = dot_f32(&self.bos_trans_out, vi) as f64;
            let c_sc = self.w_cls_trans[sg.flat_cls[eid]] as f64;
            let b_sc = match sg.bi_map.get(&(bos_eid, eid)) {
                Some(&bc) => (-self.w_bi_scale * bc + self.w_uni * sg.flat_uni_raw[eid]) as f64,
                None => (-self.w_backoff) as f64,
            };
            let step = sg.u_scores[eid] as f64 + dot + c_sc + b_sc;
            bos_step.push(step);
            let cand = step + bwd[eid];
            if cand > best_bos {
                best_bos = cand;
            }
        }
        bwd[bos_eid] = best_bos;
        if best_bos < NEG_INF * 0.5 {
            return Vec::new();
        }

        // 前方 Lazy A*（異表記重複排除）
        let mut arena: Vec<AStarNode> = Vec::with_capacity(k * 24);
        arena.push(AStarNode {
            parent: u32::MAX,
            eid: bos_eid as u32,
            g: 0.0,
        });
        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(k * 24);
        heap.push(HeapItem {
            f: best_bos,
            node_id: 0,
        });

        let mut seen: HashSet<String> = HashSet::with_capacity(k * 2);
        let mut out: Vec<(String, f32)> = Vec::with_capacity(k);
        let mut eid_pops = vec![0u16; e_tot + 1];
        let per_eid_cap = ((k * 4).max(32)).min(u16::MAX as usize) as u16;
        let mut pops = 0usize;
        let mut seg_buf: Vec<&str> = Vec::with_capacity(read_len);

        while let Some(item) = heap.pop() {
            pops += 1;
            if pops > max_pops {
                break;
            }
            let node = arena[item.node_id as usize];
            let eid = node.eid as usize;
            let pos = if eid == bos_eid { 0 } else { sg.flat_end[eid] };

            if pos == read_len {
                seg_buf.clear();
                let mut cur = item.node_id;
                while cur != u32::MAX {
                    let nd = arena[cur as usize];
                    if nd.eid as usize != bos_eid {
                        seg_buf.push(&sg.flat_surfs[nd.eid as usize]);
                    }
                    cur = nd.parent;
                }
                seg_buf.reverse();
                let surf = seg_buf.concat();
                let norm_key = normalize_width(&surf);
                if seen.insert(norm_key) {
                    out.push((surf, item.f as f32));
                    if out.len() >= k {
                        break;
                    }
                }
                continue;
            }

            if eid_pops[eid] >= per_eid_cap {
                continue;
            }
            eid_pops[eid] += 1;

            if eid == bos_eid {
                for (j, &ne) in out0.iter().enumerate() {
                    let h = bwd[ne];
                    if h < NEG_INF * 0.5 {
                        continue;
                    }
                    let ng = node.g + bos_step[j];
                    let nf = ng + h;
                    let nid = arena.len() as u32;
                    arena.push(AStarNode {
                        parent: item.node_id,
                        eid: ne as u32,
                        g: ng,
                    });
                    heap.push(HeapItem { f: nf, node_id: nid });
                }
            } else {
                let tm = &trans_cache[pos];
                if tm.is_empty() {
                    continue;
                }
                let out_e = &out_by_pos[pos];
                let k_out = out_e.len();
                let row_off = in_local_idx[eid] * k_out;
                for (j, &ne) in out_e.iter().enumerate() {
                    let h = bwd[ne];
                    if h < NEG_INF * 0.5 {
                        continue;
                    }
                    let ng = node.g + tm[row_off + j];
                    let nf = ng + h;
                    let nid = arena.len() as u32;
                    arena.push(AStarNode {
                        parent: item.node_id,
                        eid: ne as u32,
                        g: ng,
                    });
                    heap.push(HeapItem { f: nf, node_id: nid });
                }
            }
        }

        out
    }
}
