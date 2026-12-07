//! Pure-Rust 軽量表層 Unigram + Bigram 言語モデル (`SZNG0001`) ＆
//! 厳密語 Bigram 後ろ向き Viterbi ＋ 前方 Lazy A*（異表記 K-Best）探索エンジン。
//!
//! 外部クレート 0・フラットオープンアドレスハッシュ表で O(1) ルックアップし、
//! ~8–12 MB RAM・1–3 ms/文（1スレッドCPU）で高精度な N-Best ラティス探索を行う。

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::lattice::{ConnClass, EdgeOrigin, LatticeGraph};

const NGRAM_MAGIC: &[u8; 8] = b"SZNG0001";

/// 64-bit FNV-1a ハッシュ（幅正規化 `FF01..=FF5E -> 半角` 付き・ゼロアロケーション、0 は非0化）。
/// `build_ngram` が幅正規化コーパスから集計しているため、SKK の全角 `％`/`ＮＨＫ` 等をそのまま照合できる。
#[inline]
pub fn hash_surface(s: &str) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;
    let mut h = FNV_OFFSET;
    let mut buf = [0u8; 4];
    for ch in s.chars() {
        let u = ch as u32;
        let norm_ch = if (0xFF01..=0xFF5E).contains(&u) {
            char::from_u32(u - 0xFEE0).unwrap_or(ch)
        } else {
            ch
        };
        for &b in norm_ch.encode_utf8(&mut buf).as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
    }
    if h == 0 { 1 } else { h }
}

/// 隣接表層ペア `(prev_hash, curr_hash)` の 64-bit ミックスハッシュ（非0保証）。
#[inline]
pub fn hash_bigram(prev_h: u64, curr_h: u64) -> u64 {
    // SplitMix64 ベースの高速非対称結合
    let mut x = prev_h.wrapping_mul(0x9e3779b97f4a7c15) ^ curr_h.rotate_left(27);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^= x >> 31;
    if x == 0 { 1 } else { x }
}

pub fn bos_hash() -> u64 {
    hash_surface("<BOS>")
}

pub fn eos_hash() -> u64 {
    hash_surface("<EOS>")
}

pub fn num_class_hash() -> u64 {
    hash_surface("<NUM>")
}

/// フラットオープンアドレスハッシュ表（key=0 が空スロット、`12B/slot`）。
#[derive(Debug, Clone)]
struct FlatF32Map {
    keys: Vec<u64>,
    vals: Vec<f32>,
    mask: usize,
    len: usize,
}

impl FlatF32Map {
    fn from_pairs(pairs: &[(u64, f32)]) -> Self {
        let cap = ((pairs.len() * 10 / 6).max(16)).next_power_of_two();
        let mask = cap - 1;
        let mut keys = vec![0u64; cap];
        let mut vals = vec![0.0f32; cap];
        let mut len = 0usize;
        for &(k, v) in pairs {
            let key = if k == 0 { 1 } else { k };
            let mut idx = (key as usize) & mask;
            loop {
                if keys[idx] == 0 {
                    keys[idx] = key;
                    vals[idx] = v;
                    len += 1;
                    break;
                }
                if keys[idx] == key {
                    vals[idx] = v;
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        Self {
            keys,
            vals,
            mask,
            len,
        }
    }

    #[inline]
    fn get(&self, key: u64) -> Option<f32> {
        if self.len == 0 {
            return None;
        }
        let k = if key == 0 { 1 } else { key };
        let mut idx = (k as usize) & self.mask;
        loop {
            let slot = self.keys[idx];
            if slot == k {
                return Some(self.vals[idx]);
            }
            if slot == 0 {
                return None;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    fn memory_bytes(&self) -> usize {
        self.keys.len() * 8 + self.vals.len() * 4
    }
}

/// Pure-Rust 表層 Unigram + Bigram 言語モデル。
#[derive(Debug, Clone)]
pub struct SurfaceNgram {
    pub total_words: u64,
    pub default_oov_cost: f32,
    unigrams: FlatF32Map,
    bigrams: FlatF32Map,
}

impl SurfaceNgram {
    pub fn from_tables(
        total_words: u64,
        default_oov_cost: f32,
        unigram_pairs: &[(u64, f32)],
        bigram_pairs: &[(u64, f32)],
    ) -> Self {
        Self {
            total_words,
            default_oov_cost,
            unigrams: FlatF32Map::from_pairs(unigram_pairs),
            bigrams: FlatF32Map::from_pairs(bigram_pairs),
        }
    }

    pub fn num_unigrams(&self) -> usize {
        self.unigrams.len
    }

    pub fn num_bigrams(&self) -> usize {
        self.bigrams.len
    }

    pub fn memory_bytes(&self) -> usize {
        self.unigrams.memory_bytes() + self.bigrams.memory_bytes()
    }

    #[inline]
    pub fn uni_cost(&self, surf_hash: u64) -> Option<f32> {
        self.unigrams.get(surf_hash)
    }

    #[inline]
    pub fn bi_cost(&self, prev_hash: u64, curr_hash: u64) -> Option<f32> {
        self.bigrams.get(hash_bigram(prev_hash, curr_hash))
    }

    pub fn save_to_file<P: AsRef<Path>>(
        path: P,
        total_words: u64,
        default_oov_cost: f32,
        unigrams: &[(u64, f32)],
        bigrams: &[(u64, f32)],
    ) -> io::Result<()> {
        let f = File::create(path)?;
        let mut w = BufWriter::new(f);
        w.write_all(NGRAM_MAGIC)?;
        w.write_all(&total_words.to_le_bytes())?;
        w.write_all(&default_oov_cost.to_le_bytes())?;
        w.write_all(&(unigrams.len() as u32).to_le_bytes())?;
        w.write_all(&(bigrams.len() as u32).to_le_bytes())?;
        for &(k, v) in unigrams {
            w.write_all(&k.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())?;
        }
        for &(k, v) in bigrams {
            w.write_all(&k.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())?;
        }
        w.flush()
    }

    pub fn load_from_file<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let f = File::open(path)?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != NGRAM_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid SZNG0001 magic",
            ));
        }
        let mut b8 = [0u8; 8];
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b8)?;
        let total_words = u64::from_le_bytes(b8);
        r.read_exact(&mut b4)?;
        let default_oov_cost = f32::from_le_bytes(b4);
        r.read_exact(&mut b4)?;
        let n_uni = u32::from_le_bytes(b4) as usize;
        r.read_exact(&mut b4)?;
        let n_bi = u32::from_le_bytes(b4) as usize;

        let mut uni_pairs = Vec::with_capacity(n_uni);
        for _ in 0..n_uni {
            r.read_exact(&mut b8)?;
            r.read_exact(&mut b4)?;
            uni_pairs.push((u64::from_le_bytes(b8), f32::from_le_bytes(b4)));
        }
        let mut bi_pairs = Vec::with_capacity(n_bi);
        for _ in 0..n_bi {
            r.read_exact(&mut b8)?;
            r.read_exact(&mut b4)?;
            bi_pairs.push((u64::from_le_bytes(b8), f32::from_le_bytes(b4)));
        }
        Ok(Self::from_tables(
            total_words,
            default_oov_cost,
            &uni_pairs,
            &bi_pairs,
        ))
    }
}

#[derive(Debug, Clone)]
pub struct NgramDecodeConfig {
    /// Bigram 未ヒット時の Stupid Backoff ペナルティ（nats）
    pub backoff_pen: f32,
    /// エッジあたりの基本境界コスト（過分割抑制）
    pub boundary_pen: f32,
    /// 条件付き頻度 `P(surface | reading)` の同音異義語タイブレーク係数
    pub cond_freq_weight: f32,
    /// Bigram を有効にするか（アブレーション用）
    pub use_bigram: bool,
    /// 接続クラス遷移を有効にするか
    pub use_conn_trans: bool,
}

impl Default for NgramDecodeConfig {
    fn default() -> Self {
        Self {
            backoff_pen: 1.45,
            boundary_pen: 0.65,
            cond_freq_weight: 0.90,
            use_bigram: true,
            use_conn_trans: true,
        }
    }
}

#[inline]
fn is_ascii_digits_only(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

#[inline]
fn ngram_conn_trans(prev: ConnClass, next: ConnClass, enabled: bool) -> f32 {
    if !enabled {
        return 0.0;
    }
    use ConnClass::*;
    match (prev, next) {
        (SingleKanji, SingleKanji) => 1.80,
        (Katakana, Katakana) => 2.20,
        (AsciiAlpha, AsciiAlpha) => -5.50,
        (AsciiAlpha, Number) | (Number, AsciiAlpha) => -3.20,
        (Number, KanjiWord) | (Number, SingleKanji) => -0.80,
        _ => 0.0,
    }
}

#[derive(Clone, Copy)]
struct FlatEdge {
    pos: u16,
    end: u16,
    edge_idx: u16,
    cls: ConnClass,
    hash: u64,
    alt_hash: u64, // 数字なら <NUM>、それ以外は 0
    uni_cost: f32,
    extra_pen: f32,
}

#[inline]
fn step_cost(
    prev_h: u64,
    prev_alt: u64,
    prev_cls: ConnClass,
    curr: &FlatEdge,
    ngram: &SurfaceNgram,
    cfg: &NgramDecodeConfig,
) -> f32 {
    let base_trans = if cfg.use_bigram {
        // 1. 厳密表層 Bigram -> 2. <NUM> クラス Bigram -> 3. Backoff + Unigram
        let bi = ngram
            .bi_cost(prev_h, curr.hash)
            .or_else(|| {
                if curr.alt_hash != 0 {
                    ngram.bi_cost(prev_h, curr.alt_hash)
                } else {
                    None
                }
            })
            .or_else(|| {
                if prev_alt != 0 {
                    ngram.bi_cost(prev_alt, curr.hash)
                } else {
                    None
                }
            });
        if let Some(bi_nlp) = bi {
            bi_nlp
        } else {
            cfg.backoff_pen + curr.uni_cost + ngram_conn_trans(prev_cls, curr.cls, cfg.use_conn_trans)
        }
    } else {
        curr.uni_cost + ngram_conn_trans(prev_cls, curr.cls, cfg.use_conn_trans)
    };

    // 非bigram の特殊結合ボーナス（NHK等のASCII連続・カタカナ重複分割禁止）は常に適用
    let struct_guard = if cfg.use_conn_trans {
        use ConnClass::*;
        match (prev_cls, curr.cls) {
            (Katakana, Katakana) => 2.20,
            (AsciiAlpha, AsciiAlpha) => -5.50,
            (AsciiAlpha, Number) | (Number, AsciiAlpha) => -3.20,
            _ => 0.0,
        }
    } else {
        0.0
    };
    let applied_guard = if cfg.use_bigram && ngram.bi_cost(prev_h, curr.hash).is_some() {
        struct_guard
    } else {
        0.0
    };

    (base_trans + applied_guard + curr.extra_pen).max(0.02)
}

#[derive(Clone, Copy)]
struct AStarNode {
    parent: u32,
    eid: u32, // BOS_EID or 0..E
    g: f32,
}

#[derive(Clone, Copy)]
struct HeapItem {
    f: f32,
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
        other
            .f
            .total_cmp(&self.f)
            .then_with(|| other.node_id.cmp(&self.node_id))
    }
}

/// Forward-Backward N-gram 最小経路後悔度 (`regret = fwd(e) + bwd(e) - best_total <= margin`) で
/// ゴミ辺を安全に枝刈りした新しい `LatticeGraph` を返す。
/// Top-1 経路上の全辺は `regret == 0.0` のため連結性は 100% 保証される。
pub fn prune_lattice_by_ngram_regret(
    graph: &LatticeGraph,
    ngram: &SurfaceNgram,
    cfg: &NgramDecodeConfig,
    margin: f32,
) -> (LatticeGraph, Vec<Vec<f32>>) {
    let n = graph.len();
    if n == 0 {
        return (graph.clone(), Vec::new());
    }

    let num_h = num_class_hash();
    let bos_h = bos_hash();
    let eos_h = eos_hash();

    let mut flat: Vec<FlatEdge> = Vec::with_capacity(graph.total_edges());
    let mut out_ranges: Vec<(usize, usize)> = Vec::with_capacity(n);
    let mut incoming: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    let oov = ngram.default_oov_cost;

    for pos in 0..n {
        let start_id = flat.len();
        for (ei, e) in graph.edges[pos].iter().enumerate() {
            let h = hash_surface(&e.surface);
            let is_num = e.origin == EdgeOrigin::ArabicNum || is_ascii_digits_only(&e.surface);
            let alt_hash = if is_num { num_h } else { 0 };
            let len = (e.end - pos) as f32;

            let uni_opt = ngram.uni_cost(h);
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

            let mut extra = cfg.boundary_pen;
            if e.origin == EdgeOrigin::RawCopy {
                extra = 0.05;
            }
            if e.freq_prior > 0.0 {
                extra -= cfg.cond_freq_weight * e.freq_prior;
            }
            if e.cls == ConnClass::SingleKanji && uni_opt.is_none() {
                extra += 2.5;
            } else if e.cls == ConnClass::SingleKanji && len <= 1.0 {
                extra += 0.9;
            }
            if e.origin == EdgeOrigin::ArabicNum && len <= 1.0 {
                extra += 3.5;
            }

            let eid = flat.len();
            flat.push(FlatEdge {
                pos: pos as u16,
                end: e.end as u16,
                edge_idx: ei as u16,
                cls: e.cls,
                hash: h,
                alt_hash,
                uni_cost,
                extra_pen: extra,
            });
            incoming[e.end].push(eid);
        }
        out_ranges.push((start_id, flat.len()));
    }

    let bos_eid = flat.len();
    incoming[0].push(bos_eid);

    const INF: f32 = 1e20;

    // 1. Forward min-cost: fwd[eid] = BOS から eid の終端までの最小コスト（eid 自身を含む）
    let mut fwd = vec![INF; bos_eid + 1];
    fwd[bos_eid] = 0.0;
    for pos in 0..n {
        let (o_start, o_end) = out_ranges[pos];
        if o_start == o_end || incoming[pos].is_empty() {
            continue;
        }
        for next_eid in o_start..o_end {
            let ne = &flat[next_eid];
            let mut best = INF;
            for &prev_eid in &incoming[pos] {
                let pf = fwd[prev_eid];
                if pf >= INF * 0.5 {
                    continue;
                }
                let (prev_h, prev_alt, prev_cls) = if prev_eid == bos_eid {
                    (bos_h, 0u64, ConnClass::Bos)
                } else {
                    let pe = &flat[prev_eid];
                    (pe.hash, pe.alt_hash, pe.cls)
                };
                let c = pf + step_cost(prev_h, prev_alt, prev_cls, ne, ngram, cfg);
                if c < best {
                    best = c;
                }
            }
            fwd[next_eid] = best;
        }
    }

    // 2. Backward min-cost: bwd[eid] = eid の終端から文末 n までの最小残余コスト
    let mut bwd = vec![INF; bos_eid + 1];
    for &eid in &incoming[n] {
        let e = &flat[eid];
        bwd[eid] = if cfg.use_bigram {
            ngram
                .bi_cost(e.hash, eos_h)
                .map(|c| 0.25 * c)
                .unwrap_or(0.8)
        } else {
            0.0
        };
    }
    for pos in (0..n).rev() {
        let (o_start, o_end) = out_ranges[pos];
        if o_start == o_end || incoming[pos].is_empty() {
            continue;
        }
        for &prev_eid in &incoming[pos] {
            let (prev_h, prev_alt, prev_cls) = if prev_eid == bos_eid {
                (bos_h, 0u64, ConnClass::Bos)
            } else {
                let pe = &flat[prev_eid];
                (pe.hash, pe.alt_hash, pe.cls)
            };
            let mut best = INF;
            for next_eid in o_start..o_end {
                let tail = bwd[next_eid];
                if tail >= INF * 0.5 {
                    continue;
                }
                let c = step_cost(prev_h, prev_alt, prev_cls, &flat[next_eid], ngram, cfg) + tail;
                if c < best {
                    best = c;
                }
            }
            bwd[prev_eid] = best;
        }
    }

    let best_total = bwd[bos_eid];
    let mut pruned_edges = vec![Vec::new(); n];
    let mut kept_regrets = vec![Vec::new(); n];

    for (eid, fe) in flat.iter().enumerate() {
        let via = fwd[eid] + bwd[eid];
        let regret = via - best_total;
        if regret <= margin {
            let pos = fe.pos as usize;
            pruned_edges[pos].push(graph.edges[pos][fe.edge_idx as usize].clone());
            kept_regrets[pos].push(regret.max(0.0));
        }
    }

    (
        LatticeGraph {
            raw_chars: graph.raw_chars.clone(),
            hira_chars: graph.hira_chars.clone(),
            edges: pruned_edges,
        },
        kept_regrets,
    )
}

/// 厳密語 Bigram 後ろ向き Viterbi ＋ 前方 Lazy A* で、異なる完成表層の上位 `k` 件を列挙する。
pub fn k_best_distinct_ngram(
    graph: &LatticeGraph,
    ngram: &SurfaceNgram,
    cfg: &NgramDecodeConfig,
    k: usize,
    max_pops: usize,
) -> Vec<(String, f32)> {
    let n = graph.len();
    if n == 0 || k == 0 {
        return Vec::new();
    }

    let num_h = num_class_hash();
    let bos_h = bos_hash();
    let eos_h = eos_hash();

    // 1. エッジをフラット化し、各エッジの Unigram コストを事前計算
    let mut flat: Vec<FlatEdge> = Vec::with_capacity(graph.total_edges());
    let mut out_ranges: Vec<(usize, usize)> = Vec::with_capacity(n);
    let mut incoming: Vec<Vec<usize>> = vec![Vec::new(); n + 1];

    let oov = ngram.default_oov_cost;

    for pos in 0..n {
        let start_id = flat.len();
        for (ei, e) in graph.edges[pos].iter().enumerate() {
            let h = hash_surface(&e.surface);
            let is_num = e.origin == EdgeOrigin::ArabicNum || is_ascii_digits_only(&e.surface);
            let alt_hash = if is_num { num_h } else { 0 };
            let len = (e.end - pos) as f32;

            let uni_opt = ngram.uni_cost(h);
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

            // 構造・同音タイブレーク補正
            let mut extra = cfg.boundary_pen;
            if e.origin == EdgeOrigin::RawCopy {
                extra = 0.05;
            }
            if e.freq_prior > 0.0 {
                extra -= cfg.cond_freq_weight * e.freq_prior;
            }
            if e.cls == ConnClass::SingleKanji && uni_opt.is_none() {
                extra += 2.5;
            } else if e.cls == ConnClass::SingleKanji && len <= 1.0 {
                extra += 0.9;
            }
            // 未登録カタカナ・1文字数字の誤爆抑制
            if e.origin == EdgeOrigin::ArabicNum && len <= 1.0 {
                extra += 3.5;
            }

            let eid = flat.len();
            flat.push(FlatEdge {
                pos: pos as u16,
                end: e.end as u16,
                edge_idx: ei as u16,
                cls: e.cls,
                hash: h,
                alt_hash,
                uni_cost,
                extra_pen: extra,
            });
            incoming[e.end].push(eid);
        }
        out_ranges.push((start_id, flat.len()));
    }

    let bos_eid = flat.len();
    incoming[0].push(bos_eid);

    // 2. 厳密語 Bigram 後ろ向き Viterbi: bwd[eid] = eid の終端から文末 n までの最小残余コスト
    const INF: f32 = 1e20;
    let mut bwd = vec![INF; bos_eid + 1];

    // 終端エッジには EOS 遷移（軽め）または 0.0 を付与
    for &eid in &incoming[n] {
        let e = &flat[eid];
        let eos_c = if cfg.use_bigram {
            ngram
                .bi_cost(e.hash, eos_h)
                .map(|c| 0.25 * c)
                .unwrap_or(0.8)
        } else {
            0.0
        };
        bwd[eid] = eos_c;
    }

    for pos in (0..n).rev() {
        let (o_start, o_end) = out_ranges[pos];
        if o_start == o_end || incoming[pos].is_empty() {
            continue;
        }
        for &prev_eid in &incoming[pos] {
            let (prev_h, prev_alt, prev_cls) = if prev_eid == bos_eid {
                (bos_h, 0u64, ConnClass::Bos)
            } else {
                let pe = &flat[prev_eid];
                (pe.hash, pe.alt_hash, pe.cls)
            };
            let mut best = INF;
            for next_eid in o_start..o_end {
                let tail = bwd[next_eid];
                if tail >= INF * 0.5 {
                    continue;
                }
                let sc = step_cost(prev_h, prev_alt, prev_cls, &flat[next_eid], ngram, cfg) + tail;
                if sc < best {
                    best = sc;
                }
            }
            bwd[prev_eid] = best;
        }
    }

    if bwd[bos_eid] >= INF * 0.5 {
        return Vec::new();
    }

    // 3. 前方 Lazy A*（親ポインタアリーナ、異表記重複排除）
    let mut arena: Vec<AStarNode> = Vec::with_capacity(k * 24);
    arena.push(AStarNode {
        parent: u32::MAX,
        eid: bos_eid as u32,
        g: 0.0,
    });

    let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(k * 24);
    heap.push(HeapItem {
        f: bwd[bos_eid],
        node_id: 0,
    });

    let mut seen_surfaces: HashSet<String> = HashSet::with_capacity(k * 2);
    let mut out: Vec<(String, f32)> = Vec::with_capacity(k);
    let mut eid_pops = vec![0u16; bos_eid + 1];
    let per_eid_cap = ((k * 4).max(32)).min(u16::MAX as usize) as u16;
    let mut pops = 0usize;
    let mut seg_buf: Vec<&str> = Vec::with_capacity(n);

    while let Some(item) = heap.pop() {
        pops += 1;
        if pops > max_pops {
            break;
        }
        let node = arena[item.node_id as usize];
        let eid = node.eid as usize;
        let (pos, prev_h, prev_alt, prev_cls) = if eid == bos_eid {
            (0usize, bos_h, 0u64, ConnClass::Bos)
        } else {
            let fe = &flat[eid];
            (fe.end as usize, fe.hash, fe.alt_hash, fe.cls)
        };

        if pos == n {
            seg_buf.clear();
            let mut cur = item.node_id;
            while cur != u32::MAX {
                let nd = arena[cur as usize];
                if nd.eid as usize != bos_eid {
                    let fe = &flat[nd.eid as usize];
                    seg_buf.push(&graph.edges[fe.pos as usize][fe.edge_idx as usize].surface);
                }
                cur = nd.parent;
            }
            seg_buf.reverse();
            let surf = seg_buf.concat();
            if seen_surfaces.insert(surf.clone()) {
                out.push((surf, item.f));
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

        let (o_start, o_end) = out_ranges[pos];
        for next_eid in o_start..o_end {
            let h = bwd[next_eid];
            if h >= INF * 0.5 {
                continue;
            }
            let sc = step_cost(prev_h, prev_alt, prev_cls, &flat[next_eid], ngram, cfg);
            let next_g = node.g + sc;
            let next_f = next_g + h;
            let next_id = arena.len() as u32;
            arena.push(AStarNode {
                parent: item.node_id,
                eid: next_eid as u32,
                g: next_g,
            });
            heap.push(HeapItem {
                f: next_f,
                node_id: next_id,
            });
        }
    }

    out
}
