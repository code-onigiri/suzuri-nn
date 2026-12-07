//! Step C-0: No-Softmax 1行内積 + logZ_mlp + 単一子 in-place Trie DFS + AVX2 最適化後の
//! 1-thread CPU 実測レイテンシ（8L / 6L / 4L × K=8,12,16）を GPU 課金ゼロで事前確定する。

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

use suzuri_nn::SuzuriEngine;
use suzuri_nn::candidate_gen::SkkDictStore;
use suzuri_nn::lattice::{LatticePolicy, build_lattice};
use suzuri_nn::model::delta_lm::{DeltaLmConfig, DeltaLmState, StepScratch, SuzuriDeltaLm};
use suzuri_nn::model::ops::{DeterministicRng, LinearWeight, silu};
use suzuri_nn::model::v6_lattice::SuzuriV6Lattice;
use suzuri_nn::ngram::{NgramDecodeConfig, SurfaceNgram, prune_lattice_by_ngram_regret};
use suzuri_nn::tokenizer::TOKEN_BOS;
use suzuri_nn::types::EngineConfig;

#[derive(Debug)]
enum JsonVal {
    Null,
    Bool,
    Num,
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(HashMap<String, JsonVal>),
}

impl JsonVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }
    fn as_obj(&self) -> Option<&HashMap<String, JsonVal>> {
        match self {
            JsonVal::Obj(m) => Some(m),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}
impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self { bytes: s.as_bytes(), pos: 0 }
    }
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t') {
            self.pos += 1;
        }
    }
    fn parse_val(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        match self.bytes[self.pos] {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(JsonVal::Str),
            b't' => { self.pos += 4; Ok(JsonVal::Bool) }
            b'f' => { self.pos += 5; Ok(JsonVal::Bool) }
            b'n' => { self.pos += 4; Ok(JsonVal::Null) }
            _ => {
                while self.pos < self.bytes.len()
                    && !matches!(self.bytes[self.pos], b',' | b']' | b'}' | b' ' | b'\n' | b'\r' | b'\t')
                {
                    self.pos += 1;
                }
                Ok(JsonVal::Num)
            }
        }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                match self.bytes[self.pos] {
                    b'"' => { out.push('"'); self.pos += 1; }
                    b'\\' => { out.push('\\'); self.pos += 1; }
                    b'/' => { out.push('/'); self.pos += 1; }
                    b'n' => { out.push('\n'); self.pos += 1; }
                    b'r' => { out.push('\r'); self.pos += 1; }
                    b't' => { out.push('\t'); self.pos += 1; }
                    b'u' => {
                        let hex = std::str::from_utf8(&self.bytes[self.pos + 1..self.pos + 5]).unwrap();
                        let code = u32::from_str_radix(hex, 16).unwrap_or(0);
                        self.pos += 5;
                        if let Some(ch) = char::from_u32(code) { out.push(ch); }
                    }
                    other => { out.push(other as char); self.pos += 1; }
                }
            } else {
                let s = std::str::from_utf8(&self.bytes[self.pos..]).unwrap();
                let ch = s.chars().next().unwrap();
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("eof".into())
    }
    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut arr = Vec::new();
        loop {
            self.skip_ws();
            if self.bytes[self.pos] == b']' { self.pos += 1; return Ok(JsonVal::Arr(arr)); }
            arr.push(self.parse_val()?);
            self.skip_ws();
            if self.bytes[self.pos] == b',' { self.pos += 1; }
            else { self.pos += 1; return Ok(JsonVal::Arr(arr)); }
        }
    }
    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut map = HashMap::new();
        loop {
            self.skip_ws();
            if self.bytes[self.pos] == b'}' { self.pos += 1; return Ok(JsonVal::Obj(map)); }
            let k = self.parse_str()?;
            self.skip_ws();
            self.pos += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            self.skip_ws();
            if self.bytes[self.pos] == b',' { self.pos += 1; }
            else { self.pos += 1; return Ok(JsonVal::Obj(map)); }
        }
    }
}

struct TrieNode {
    children: Vec<(u32, TrieNode)>,
    terminals: Vec<usize>,
}

impl TrieNode {
    fn new() -> Self {
        Self { children: Vec::new(), terminals: Vec::new() }
    }
    fn child_mut(&mut self, tok: u32) -> &mut TrieNode {
        if let Some(pos) = self.children.iter().position(|(t, _)| *t == tok) {
            return &mut self.children[pos].1;
        }
        self.children.push((tok, TrieNode::new()));
        &mut self.children.last_mut().unwrap().1
    }
}

struct DummyHeads {
    z_w1: LinearWeight, // 64 x 384
    z_w2: LinearWeight, // 1 x 64
    d_w1: LinearWeight, // 64 x (384*2 + 2)
    d_w2: LinearWeight, // 1 x 64
}

impl DummyHeads {
    fn new(d: usize) -> Self {
        let mut rng = DeterministicRng::new(42);
        Self {
            z_w1: rng.linear_weight(64, d, true),
            z_w2: rng.linear_weight(1, 64, true),
            d_w1: rng.linear_weight(64, d * 2 + 2, true),
            d_w2: rng.linear_weight(1, 64, true),
        }
    }
    #[inline]
    fn pred_logz(&self, h: &[f32], mid: &mut [f32]) -> f32 {
        self.z_w1.matvec(h, mid);
        for v in mid.iter_mut() { *v = silu(*v); }
        let mut out = [0.0f32; 1];
        self.z_w2.matvec(mid, &mut out);
        out[0]
    }
    #[inline]
    fn pred_disc(&self, h_parent: &[f32], e_leaf: &[f32], v6_margin: f32, tok_len: f32, feat: &mut [f32], mid: &mut [f32]) -> f32 {
        let d = h_parent.len();
        feat[..d].copy_from_slice(h_parent);
        feat[d..2 * d].copy_from_slice(e_leaf);
        feat[2 * d] = v6_margin;
        feat[2 * d + 1] = tok_len;
        self.d_w1.matvec(feat, mid);
        for v in mid.iter_mut() { *v = silu(*v); }
        let mut out = [0.0f32; 1];
        self.d_w2.matvec(mid, &mut out);
        out[0]
    }
}

fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let idx = ((v.len() as f64 - 1.0) * p).round().clamp(0.0, (v.len() - 1) as f64) as usize;
    v[idx]
}

#[allow(clippy::too_many_arguments)]
fn dfs_nosoftmax(
    lm: &SuzuriDeltaLm,
    n_layers: usize,
    heads: &DummyHeads,
    node: &TrieNode,
    mut state: DeltaLmState,
    h_parent: &[f32],
    acc_score: f32,
    v6_margins: &[f32],
    tok_lens: &[f32],
    scores: &mut [f32],
    scratch: &mut StepScratch,
    z_mid: &mut [f32],
    d_feat: &mut [f32],
    d_mid: &mut [f32],
    e_leaf: &mut [f32],
    step_count: &mut usize,
    clone_count: &mut usize,
) {
    // 親ノードで logZ_mlp を 1 回だけ計算し、全兄弟で共有！
    let z_parent = heads.pred_logz(h_parent, z_mid);

    // 展開が必要な子（さらに子を持つノード）の数を数え、最後の展開子は state を in-place ムーブ！
    let expand_indices: Vec<usize> = node
        .children
        .iter()
        .enumerate()
        .filter(|(_, (_, ch))| !ch.children.is_empty())
        .map(|(i, _)| i)
        .collect();
    let last_expand_idx = expand_indices.last().copied();

    // まず全子の 1行厳密内積 u_t - z_parent を計算し、葉（終端）はその場で採点（step_token 不要！）
    let mut child_scores: Vec<f32> = Vec::with_capacity(node.children.len());
    for &(tok_id, ref child) in &node.children {
        let tid = (tok_id as usize).min(lm.config.vocab_size - 1);
        let u_t = lm.tok_embed.dot_row(tid, h_parent);
        let next_sc = acc_score + (u_t - z_parent);
        child_scores.push(next_sc);
        if !child.terminals.is_empty() {
            lm.tok_embed.copy_row_f32(tid, e_leaf);
            for &ci in &child.terminals {
                let d_sc = heads.pred_disc(h_parent, e_leaf, v6_margins[ci], tok_lens[ci], d_feat, d_mid);
                scores[ci] = next_sc + d_sc;
            }
        }
    }

    let d = lm.config.d_model;
    let mut next_h = vec![0.0f32; d];
    for &ci_pos in &expand_indices {
        let (tok_id, ref child) = node.children[ci_pos];
        let next_sc = child_scores[ci_pos];
        if Some(ci_pos) == last_expand_idx {
            // 最後の展開子: state を clone せず in-place 更新！
            lm.step_token_into_n_layers(n_layers, tok_id, &mut state, scratch, &mut next_h);
            *step_count += 1;
            dfs_nosoftmax(
                lm, n_layers, heads, child, state, &next_h, next_sc,
                v6_margins, tok_lens, scores, scratch, z_mid, d_feat, d_mid, e_leaf,
                step_count, clone_count,
            );
            return;
        } else {
            let mut st_clone = state.clone();
            *clone_count += 1;
            lm.step_token_into_n_layers(n_layers, tok_id, &mut st_clone, scratch, &mut next_h);
            *step_count += 1;
            dfs_nosoftmax(
                lm, n_layers, heads, child, st_clone, &next_h, next_sc,
                v6_margins, tok_lens, scores, scratch, z_mid, d_feat, d_mid, e_leaf,
                step_count, clone_count,
            );
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let v5_dir = args.get(1).map(String::as_str).unwrap_or("artifacts/v5_g1");
    let v6_path = args.get(2).map(String::as_str).unwrap_or("artifacts/v6_ab/v6_lattice.sznn");
    let skk_path = args.get(3).map(String::as_str).unwrap_or("artifacts/skk_dicts/merged.utf8.skk");
    let ngram_path = args.get(4).map(String::as_str).unwrap_or("artifacts/v5_g1/ngram_120m.szng");
    let dataset_path = args.get(5).map(String::as_str).unwrap_or("../suzuri-bench/ajimee_v2/JWTD_v2/v2/dev.json");

    let base = Path::new(v5_dir);
    let engine = SuzuriEngine::load(
        base.join("model.sznn"),
        base.join("tokenizer.sztk"),
        Some(base.join("dict.szdc")),
        None::<&Path>,
        EngineConfig::default(),
    ).expect("load v5");
    let v6 = SuzuriV6Lattice::load_from_file(v6_path).expect("load v6");
    let skk = SkkDictStore::load_utf8(Path::new(skk_path)).expect("load skk");
    let ngram = SurfaceNgram::load_from_file(ngram_path).expect("load ngram");
    let lm = engine.delta_lm.as_ref().expect("delta_lm");
    let tok = &engine.tokenizer;

    let raw = fs::read_to_string(dataset_path).expect("read dataset");
    let val = JsonParser::new(&raw).parse_val().expect("parse");
    let items: Vec<(String, String)> = val.as_arr().unwrap().iter().map(|v| {
        let obj = v.as_obj().unwrap();
        let ctx = obj.get("context_text").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let inp = obj.get("input").and_then(|x| x.as_str()).unwrap_or("").to_string();
        (ctx, inp)
    }).collect();

    let pol = LatticePolicy::step0b_full_c16();
    let ng_cfg = NgramDecodeConfig::default();

    // 1. Stage 1 計時 & Top-16 取得
    let mut stage1_ms = Vec::with_capacity(items.len());
    let mut all_nb: Vec<Vec<(String, f32)>> = Vec::with_capacity(items.len());
    for (ctx, inp) in &items {
        let t0 = Instant::now();
        let g = build_lattice(inp, &skk, &engine.dict_cache, &pol);
        let (pg, reg) = prune_lattice_by_ngram_regret(&g, &ngram, &ng_cfg, 16.0);
        let scored = v6.score_pruned_graph(&pg, &reg, 16.0, &ngram, &ng_cfg, tok, ctx);
        let nb = v6.k_best_from_scored(&scored, pg.len(), 16, 25_000);
        stage1_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        all_nb.push(nb);
    }
    let mut s1_sorted = stage1_ms.clone();
    println!(
        "=== Step C-0 Pure-Rust 1-Thread Speed Profile ({}, n={}) ===",
        dataset_path, items.len()
    );
    println!(
        "Stage 1 (with 4-row AVX2 matvec): p50={:.2}ms / p95={:.2}ms",
        percentile(&mut s1_sorted, 0.50),
        percentile(&mut s1_sorted, 0.95)
    );

    let heads = DummyHeads::new(lm.config.d_model);
    let d = lm.config.d_model;
    println!("Config        | Stage2(p50/p95) | TOTAL(p50/p95) | avg_steps | avg_clones");
    println!("--------------------------------------------------------------------------");

    for &n_layers in &[8usize, 6, 4] {
        let mut cfg_nl: DeltaLmConfig = lm.config.clone();
        cfg_nl.n_layers = n_layers;
        for &k_lim in &[8usize, 12, 16] {
            let mut s2_ms = Vec::with_capacity(items.len());
            let mut tot_ms = Vec::with_capacity(items.len());
            let mut tot_steps = 0usize;
            let mut tot_clones = 0usize;

            let mut scratch = StepScratch::new(&lm.config);
            let mut z_mid = vec![0.0f32; 64];
            let mut d_feat = vec![0.0f32; d * 2 + 2];
            let mut d_mid = vec![0.0f32; 64];
            let mut e_leaf = vec![0.0f32; d];
            let mut h_lcp = vec![0.0f32; d];

            for (idx, (ctx, _)) in items.iter().enumerate() {
                let nb = &all_nb[idx];
                let k = nb.len().min(k_lim);
                if k == 0 {
                    s2_ms.push(0.0);
                    tot_ms.push(stage1_ms[idx]);
                    continue;
                }
                let t0 = Instant::now();
                let left_trim: String = {
                    let chars: Vec<char> = ctx.chars().collect();
                    let start = chars.len().saturating_sub(200);
                    chars[start..].iter().collect()
                };
                let max_body = lm.config.max_ctx_tokens.saturating_sub(1);
                let mut seqs: Vec<Vec<u32>> = Vec::with_capacity(k);
                let mut min_len = usize::MAX;
                let top_v6 = nb[0].1;
                let mut v6_margins = Vec::with_capacity(k);
                let mut tok_lens = Vec::with_capacity(k);

                for j in 0..k {
                    let surf = &nb[j].0;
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
                    v6_margins.push(nb[j].1 - top_v6);
                    tok_lens.push(tok.encode(surf, 256).len() as f32);
                }

                let mut lcp = 1usize;
                while lcp + 1 < min_len {
                    let ref_t = seqs[0][lcp];
                    if seqs.iter().all(|s| s[lcp] == ref_t) { lcp += 1; } else { break; }
                }

                // Cold prefix step (same as eval_v6_pipeline!)
                let mut base_state = DeltaLmState::new(&cfg_nl);
                let mut steps = 0usize;
                let mut clones = 0usize;
                for &tid in &seqs[0][..lcp] {
                    lm.step_token_into_n_layers(n_layers, tid, &mut base_state, &mut scratch, &mut h_lcp);
                    steps += 1;
                }

                // Build Trie over seq[lcp..]
                let mut root = TrieNode::new();
                for (j, seq) in seqs.iter().enumerate() {
                    let mut cur = &mut root;
                    for &tid in &seq[lcp..] {
                        cur = cur.child_mut(tid);
                    }
                    cur.terminals.push(j);
                }

                let mut scores = vec![0.0f32; k];
                dfs_nosoftmax(
                    lm, n_layers, &heads, &root, base_state, &h_lcp, 0.0,
                    &v6_margins, &tok_lens, &mut scores, &mut scratch,
                    &mut z_mid, &mut d_feat, &mut d_mid, &mut e_leaf,
                    &mut steps, &mut clones,
                );
                std::hint::black_box(&scores);

                let ms2 = t0.elapsed().as_secs_f64() * 1000.0;
                s2_ms.push(ms2);
                tot_ms.push(stage1_ms[idx] + ms2);
                tot_steps += steps;
                tot_clones += clones;
            }
            let p50_2 = percentile(&mut s2_ms.clone(), 0.50);
            let p95_2 = percentile(&mut s2_ms.clone(), 0.95);
            let p50_t = percentile(&mut tot_ms.clone(), 0.50);
            let p95_t = percentile(&mut tot_ms.clone(), 0.95);
            println!(
                "{}L K={:<2} (cold)| {:5.2}/{:6.2}ms  | {:5.2}/{:6.2}ms | {:9.1} | {:10.1}",
                n_layers, k_lim, p50_2, p95_2, p50_t, p95_t,
                tot_steps as f64 / items.len() as f64,
                tot_clones as f64 / items.len() as f64,
            );
        }
    }
}
