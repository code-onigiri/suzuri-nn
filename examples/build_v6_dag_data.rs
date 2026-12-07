//! Step 1-A.2: 推論と完全同一の凍結ラティス (`s0b_4_freq_c16` + `ngram_120m` 後悔度枝刈り `m=16.0`) から
//! v6 学習・評価用バイナリ DAG データセット (`SZDG0001`) をマルチスレッド生成する。
//!
//! 特徴:
//! - 推論と 100% 同一の辺集合・N-gram特徴・sparse Bigram特徴・トークンIDを書き出し（train/infer skew 0）
//! - 正解表層との厳密交差サブDAG (`gold_arcs`) を保存し、全正解分割上の `logsumexp` 学習を可能に（ゴミアラインメント 0）
//! - 8スレッド並列で 20万文をローカルCPU ~30〜60秒・$0 で処理
//!
//! 使い方:
//!   cargo run --release --example build_v6_dag_data -- \
//!     artifacts/v5_g1 artifacts/skk_dicts/merged.utf8.skk artifacts/v5_g1/ngram_120m.szng \
//!     --k2k artifacts/data_v6/k2k_annotated.jsonl \
//!     --out-train artifacts/data_v6/v6_train.szdg \
//!     --out-val artifacts/data_v6/v6_val.szdg \
//!     --eval-json ../suzuri-bench/ajimee_v2/JWTD_v2/v2/dev.json \
//!     --out-eval artifacts/data_v6/v6_eval_dev.szdg \
//!     --eval-json2 ../suzuri-bench/ajimee_v2/JWTD_v2/v2/legacy_v1.json \
//!     --out-eval2 artifacts/data_v6/v6_eval_legacy_v1.szdg

use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use suzuri_nn::SuzuriEngine;
use suzuri_nn::candidate_gen::SkkDictStore;
use suzuri_nn::dict_cache::DictEmbeddingCache;
use suzuri_nn::lattice::{
    ConnClass, EdgeOrigin, LatticePolicy, build_lattice, normalize_width,
};
use suzuri_nn::ngram::{
    NgramDecodeConfig, SurfaceNgram, bos_hash, eos_hash, hash_surface, num_class_hash,
    prune_lattice_by_ngram_regret,
};
use suzuri_nn::tokenizer::Tokenizer;
use suzuri_nn::types::EngineConfig;

const DAG_MAGIC: &[u8; 8] = b"SZDG0001";
const PRUNE_MARGIN: f32 = 16.0;
const MAX_EDGES: usize = 600;
const MAX_READ_LEN: usize = 128;
const MAX_LEFT_TOKS: usize = 64;
const MAX_SURF_TOKS: usize = 8;

/// 読み文字（ひらがな・長音・主要記号・ASCII）を 0..137 の決定的 ID へ写像する（Python側と完全一致）。
pub fn reading_char_to_id(c: char) -> u8 {
    let u = c as u32;
    if (0x3041..=0x3096).contains(&u) {
        return (u - 0x3041 + 1) as u8; // 1..=86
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
        '0'..='9' => (100 + (u - '0' as u32)) as u8, // 100..=109
        'a'..='z' => (110 + (u - 'a' as u32)) as u8, // 110..=135
        'A'..='Z' => (110 + (u - 'A' as u32)) as u8,
        _ => 136,
    }
}

fn origin_to_u8(o: EdgeOrigin) -> u8 {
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

fn is_ascii_digits_only(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

struct BuiltSample {
    bytes: Vec<u8>,
}

/// 1文を凍結ラティス + 後悔度枝刈り + 正解交差サブDAG へ変換し、SZDG0001 レコードバイト列を生成する。
#[allow(clippy::too_many_arguments)]
fn build_sample_record(
    split: u8,
    left_ctx: &str,
    reading: &str,
    gold_refs: &[String],
    eval_index: Option<&str>,
    require_reachable: bool,
    skk: &SkkDictStore,
    dict_cache: &DictEmbeddingCache,
    ngram: &SurfaceNgram,
    tok: &Tokenizer,
    pol: &LatticePolicy,
    ng_cfg: &NgramDecodeConfig,
) -> Option<BuiltSample> {
    let g_raw = build_lattice(reading, skk, dict_cache, pol);
    let n = g_raw.len();
    if n == 0 || n > MAX_READ_LEN {
        return None;
    }

    let (mut pg, mut regrets) = prune_lattice_by_ngram_regret(&g_raw, ngram, ng_cfg, PRUNE_MARGIN);

    // 辺数が MAX_EDGES を超える超長文のみ、regret 昇順で MAX_EDGES 件に安全制限
    if pg.total_edges() > MAX_EDGES {
        let mut all_r: Vec<f32> = regrets.iter().flat_map(|v| v.iter().copied()).collect();
        all_r.sort_by(|a, b| a.total_cmp(b));
        let cutoff = all_r[MAX_EDGES - 1];
        let mut kept = 0usize;
        for pos in 0..n {
            let mut new_e = Vec::new();
            let mut new_r = Vec::new();
            for (e, r) in pg.edges[pos].drain(..).zip(regrets[pos].drain(..)) {
                if (r < cutoff || (r == cutoff && kept < MAX_EDGES)) && kept < MAX_EDGES {
                    new_e.push(e);
                    new_r.push(r);
                    kept += 1;
                }
            }
            pg.edges[pos] = new_e;
            regrets[pos] = new_r;
        }
    }

    // フラット辺テーブルを構築
    let mut flat_pos: Vec<u16> = Vec::with_capacity(pg.total_edges());
    let mut flat_end: Vec<u16> = Vec::with_capacity(pg.total_edges());
    let mut flat_orig: Vec<u8> = Vec::with_capacity(pg.total_edges());
    let mut flat_cls: Vec<u8> = Vec::with_capacity(pg.total_edges());
    let mut flat_hash: Vec<u64> = Vec::with_capacity(pg.total_edges());
    let mut flat_alt_hash: Vec<u64> = Vec::with_capacity(pg.total_edges());
    let mut flat_feats: Vec<[f32; 8]> = Vec::with_capacity(pg.total_edges());
    let mut flat_toks: Vec<Vec<u16>> = Vec::with_capacity(pg.total_edges());
    let mut flat_surfs: Vec<&str> = Vec::with_capacity(pg.total_edges());
    let mut out_ranges: Vec<(usize, usize)> = Vec::with_capacity(n);
    let mut incoming: Vec<Vec<usize>> = vec![Vec::new(); n + 1];

    let num_h = num_class_hash();
    let bos_h = bos_hash();
    let eos_h = eos_hash();
    let oov = ngram.default_oov_cost;

    for pos in 0..n {
        let s_id = flat_pos.len();
        for (ei, e) in pg.edges[pos].iter().enumerate() {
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
            }

            let toks_u32 = tok.encode(&e.surface, MAX_SURF_TOKS);
            let toks_u16: Vec<u16> = toks_u32.into_iter().map(|t| t as u16).collect();
            let surf_clen = e.surface.chars().count() as f32;

            let eid = flat_pos.len();
            flat_pos.push(pos as u16);
            flat_end.push(e.end as u16);
            flat_orig.push(origin_to_u8(e.origin));
            flat_cls.push(e.cls as u8);
            flat_hash.push(h);
            flat_alt_hash.push(alt_h);
            flat_feats.push([
                uni_cost / 20.0,
                is_oov,
                e.freq_prior,
                e.dict_prior,
                (reg / PRUNE_MARGIN).min(1.5),
                len / 10.0,
                surf_clen / 10.0,
                extra / 5.0,
            ]);
            flat_toks.push(toks_u16);
            flat_surfs.push(e.surface.as_str());
            incoming[e.end].push(eid);
        }
        out_ranges.push((s_id, flat_pos.len()));
    }

    let n_edges = flat_pos.len();
    if n_edges == 0 {
        return None;
    }

    // 正解表層との厳密交差サブDAGを構築（全正解分割パスをそのまま保持）
    let mut gold_nodes_count: u16 = 0;
    let mut gold_arcs: Vec<(u16, u16, u16)> = Vec::new();
    if let Some(gold_ref) = gold_refs.first() {
        let norm_ref = normalize_width(gold_ref);
        let ref_chars: Vec<char> = norm_ref.chars().collect();
        let m = ref_chars.len();

        let edge_norm_chars: Vec<Vec<char>> = flat_surfs
            .iter()
            .map(|s| normalize_width(s).chars().collect())
            .collect();

        let mut fwd = vec![vec![false; m + 1]; n + 1];
        fwd[0][0] = true;
        for pos in 0..n {
            let (s_id, e_id) = out_ranges[pos];
            for j in 0..=m {
                if !fwd[pos][j] {
                    continue;
                }
                for eid in s_id..e_id {
                    let ec = &edge_norm_chars[eid];
                    let elen = ec.len();
                    if j + elen <= m && ref_chars[j..j + elen] == ec[..] {
                        fwd[flat_end[eid] as usize][j + elen] = true;
                    }
                }
            }
        }

        if fwd[n][m] {
            let mut bwd = vec![vec![false; m + 1]; n + 1];
            bwd[n][m] = true;
            for pos in (0..n).rev() {
                let (s_id, e_id) = out_ranges[pos];
                for eid in s_id..e_id {
                    let ec = &edge_norm_chars[eid];
                    let elen = ec.len();
                    if elen > m {
                        continue;
                    }
                    let end = flat_end[eid] as usize;
                    for j in 0..=(m - elen) {
                        if bwd[end][j + elen] && ref_chars[j..j + elen] == ec[..] {
                            bwd[pos][j] = true;
                        }
                    }
                }
            }

            // 到達可能かつ終端へ至る (pos, j) 状態に連番を振る（0 が始点、末尾が終点）
            let mut node_id_map: HashMap<(usize, usize), u16> = HashMap::new();
            for pos in 0..=n {
                for j in 0..=m {
                    if fwd[pos][j] && bwd[pos][j] {
                        let nid = node_id_map.len() as u16;
                        node_id_map.insert((pos, j), nid);
                    }
                }
            }
            gold_nodes_count = node_id_map.len() as u16;
            for pos in 0..n {
                let (s_id, e_id) = out_ranges[pos];
                for j in 0..=m {
                    let Some(&u_nid) = node_id_map.get(&(pos, j)) else {
                        continue;
                    };
                    for eid in s_id..e_id {
                        let ec = &edge_norm_chars[eid];
                        let elen = ec.len();
                        let end = flat_end[eid] as usize;
                        if j + elen <= m && ref_chars[j..j + elen] == ec[..] {
                            if let Some(&v_nid) = node_id_map.get(&(end, j + elen)) {
                                gold_arcs.push((u_nid, v_nid, eid as u16));
                            }
                        }
                    }
                }
            }
        } else if require_reachable {
            return None;
        }
    } else if require_reachable {
        return None;
    }

    // 疎な隣接 Bigram エッジを抽出（prev_eid = n_edges が BOS、curr_eid = n_edges + 1 が EOS）
    let bos_eid = n_edges as u16;
    let eos_eid = (n_edges + 1) as u16;
    let mut bi_edges: Vec<(u16, u16, f32)> = Vec::new();

    // BOS -> pos=0
    let (s0, e0) = out_ranges[0];
    for next_eid in s0..e0 {
        let nh = flat_hash[next_eid];
        let na = flat_alt_hash[next_eid];
        if let Some(c) = ngram
            .bi_cost(bos_h, nh)
            .or_else(|| if na != 0 { ngram.bi_cost(bos_h, na) } else { None })
        {
            bi_edges.push((bos_eid, next_eid as u16, c));
        }
    }
    // 内部隣接 (prev_eid -> next_eid)
    for pos in 1..n {
        let (os, oe) = out_ranges[pos];
        for &prev_eid in &incoming[pos] {
            let ph = flat_hash[prev_eid];
            let pa = flat_alt_hash[prev_eid];
            for next_eid in os..oe {
                let nh = flat_hash[next_eid];
                let na = flat_alt_hash[next_eid];
                let bi = ngram
                    .bi_cost(ph, nh)
                    .or_else(|| if na != 0 { ngram.bi_cost(ph, na) } else { None })
                    .or_else(|| if pa != 0 { ngram.bi_cost(pa, nh) } else { None });
                if let Some(c) = bi {
                    bi_edges.push((prev_eid as u16, next_eid as u16, c));
                }
            }
        }
    }
    // end=n -> EOS
    for &prev_eid in &incoming[n] {
        if let Some(c) = ngram.bi_cost(flat_hash[prev_eid], eos_h) {
            bi_edges.push((prev_eid as u16, eos_eid, c));
        }
    }

    // バイナリシリアライズ
    let read_ids: Vec<u8> = pg.hira_chars.iter().map(|&c| reading_char_to_id(c)).collect();
    let left_toks_u32 = tok.encode_tail(left_ctx, MAX_LEFT_TOKS);
    let left_toks: Vec<u16> = left_toks_u32.into_iter().map(|t| t as u16).collect();

    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    buf.push(split);
    buf.extend_from_slice(&(read_ids.len() as u16).to_le_bytes());
    buf.extend_from_slice(&read_ids);
    buf.extend_from_slice(&(left_toks.len() as u16).to_le_bytes());
    for &t in &left_toks {
        buf.extend_from_slice(&t.to_le_bytes());
    }
    buf.extend_from_slice(&(n_edges as u16).to_le_bytes());
    for eid in 0..n_edges {
        buf.extend_from_slice(&flat_pos[eid].to_le_bytes());
        buf.extend_from_slice(&flat_end[eid].to_le_bytes());
        buf.push(flat_orig[eid]);
        buf.push(flat_cls[eid]);
        let st = &flat_toks[eid];
        buf.push(st.len() as u8);
        for &t in st {
            buf.extend_from_slice(&t.to_le_bytes());
        }
        for &fv in &flat_feats[eid] {
            buf.extend_from_slice(&fv.to_le_bytes());
        }
    }
    buf.extend_from_slice(&(bi_edges.len() as u32).to_le_bytes());
    for &(u, v, c) in &bi_edges {
        buf.extend_from_slice(&u.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
        buf.extend_from_slice(&c.to_le_bytes());
    }
    buf.extend_from_slice(&gold_nodes_count.to_le_bytes());
    buf.extend_from_slice(&(gold_arcs.len() as u16).to_le_bytes());
    for &(u, v, eid) in &gold_arcs {
        buf.extend_from_slice(&u.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
        buf.extend_from_slice(&eid.to_le_bytes());
    }

    if let Some(idx_str) = eval_index {
        buf.push(1u8); // has_eval_meta = 1
        let ib = idx_str.as_bytes();
        buf.extend_from_slice(&(ib.len() as u16).to_le_bytes());
        buf.extend_from_slice(ib);
        // 各辺の UTF-8 表層文字列（Python 評価での完全復元用）
        for &s in &flat_surfs {
            let sb = s.as_bytes();
            buf.extend_from_slice(&(sb.len() as u16).to_le_bytes());
            buf.extend_from_slice(sb);
        }
        buf.extend_from_slice(&(gold_refs.len() as u16).to_le_bytes());
        for r in gold_refs {
            let rb = r.as_bytes();
            buf.extend_from_slice(&(rb.len() as u16).to_le_bytes());
            buf.extend_from_slice(rb);
        }
    } else {
        buf.push(0u8);
    }

    Some(BuiltSample { bytes: buf })
}

// ---- 軽量 JSON パーサ（1行 JSONL ＆ AJIMEE 配列用） ----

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
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1;
        }
    }
    fn parse_val(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return Err("EOF".into());
        }
        match self.bytes[self.pos] {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(JsonVal::Str),
            b't' => {
                self.pos += 4;
                Ok(JsonVal::Bool)
            }
            b'f' => {
                self.pos += 5;
                Ok(JsonVal::Bool)
            }
            b'n' => {
                self.pos += 4;
                Ok(JsonVal::Null)
            }
            _ => {
                while self.pos < self.bytes.len()
                    && !matches!(
                        self.bytes[self.pos],
                        b',' | b']' | b'}' | b' ' | b'\n' | b'\r' | b'\t'
                    )
                {
                    self.pos += 1;
                }
                Ok(JsonVal::Num)
            }
        }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        if self.bytes[self.pos] != b'"' {
            return Err("expected '\"'".into());
        }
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
                    b'"' => {
                        out.push('"');
                        self.pos += 1;
                    }
                    b'\\' => {
                        out.push('\\');
                        self.pos += 1;
                    }
                    b'/' => {
                        out.push('/');
                        self.pos += 1;
                    }
                    b'n' => {
                        out.push('\n');
                        self.pos += 1;
                    }
                    b'r' => {
                        out.push('\r');
                        self.pos += 1;
                    }
                    b't' => {
                        out.push('\t');
                        self.pos += 1;
                    }
                    b'u' => {
                        let hex = std::str::from_utf8(&self.bytes[self.pos + 1..self.pos + 5])
                            .map_err(|e| e.to_string())?;
                        let code = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                        self.pos += 5;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    other => {
                        out.push(other as char);
                        self.pos += 1;
                    }
                }
            } else {
                let s = std::str::from_utf8(&self.bytes[self.pos..]).map_err(|e| e.to_string())?;
                let ch = s.chars().next().ok_or("utf8")?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated".into())
    }
    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut arr = Vec::new();
        loop {
            self.skip_ws();
            if self.bytes[self.pos] == b']' {
                self.pos += 1;
                return Ok(JsonVal::Arr(arr));
            }
            arr.push(self.parse_val()?);
            self.skip_ws();
            if self.bytes[self.pos] == b',' {
                self.pos += 1;
            } else if self.bytes[self.pos] == b']' {
                self.pos += 1;
                return Ok(JsonVal::Arr(arr));
            } else {
                return Err("expected ',' or ']'".into());
            }
        }
    }
    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut map = HashMap::new();
        loop {
            self.skip_ws();
            if self.bytes[self.pos] == b'}' {
                self.pos += 1;
                return Ok(JsonVal::Obj(map));
            }
            let k = self.parse_str()?;
            self.skip_ws();
            if self.bytes[self.pos] != b':' {
                return Err("expected ':'".into());
            }
            self.pos += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            self.skip_ws();
            if self.bytes[self.pos] == b',' {
                self.pos += 1;
            } else if self.bytes[self.pos] == b'}' {
                self.pos += 1;
                return Ok(JsonVal::Obj(map));
            } else {
                return Err("expected ',' or '}'".into());
            }
        }
    }
}

fn write_szdg(path: &str, samples: &[BuiltSample]) {
    if let Some(p) = Path::new(path).parent() {
        let _ = fs::create_dir_all(p);
    }
    let mut w = BufWriter::new(File::create(path).expect("create szdg"));
    w.write_all(DAG_MAGIC).unwrap();
    w.write_all(&(samples.len() as u32).to_le_bytes()).unwrap();
    for s in samples {
        w.write_all(&s.bytes).unwrap();
    }
    w.flush().unwrap();
    let mb = fs::metadata(path).map(|m| m.len() as f64 / 1048576.0).unwrap_or(0.0);
    eprintln!("[build_v6_dag] Wrote {} ({} samples, {:.2} MB)", path, samples.len(), mb);
}

#[allow(clippy::too_many_arguments)]
fn export_ajimee_eval(
    json_path: &str,
    out_path: &str,
    skk: &SkkDictStore,
    dict_cache: &DictEmbeddingCache,
    ngram: &SurfaceNgram,
    tok: &Tokenizer,
    pol: &LatticePolicy,
    ng_cfg: &NgramDecodeConfig,
) {
    let raw = fs::read_to_string(json_path).expect("read eval json");
    let root = JsonParser::new(&raw).parse_val().expect("parse eval json");
    let arr = root.as_arr().expect("eval root arr");
    let mut samples = Vec::with_capacity(arr.len());
    for (i, v) in arr.iter().enumerate() {
        let obj = v.as_obj().unwrap();
        let idx = obj
            .get("index")
            .and_then(|x| x.as_str())
            .map(String::from)
            .unwrap_or_else(|| i.to_string());
        let lctx = obj
            .get("context_text")
            .and_then(|x| x.as_str())
            .unwrap_or("");
        let input = obj.get("input").and_then(|x| x.as_str()).unwrap_or("");
        let refs: Vec<String> = obj
            .get("expected_output")
            .and_then(|x| x.as_arr())
            .map(|a| a.iter().filter_map(|e| e.as_str().map(String::from)).collect())
            .unwrap_or_default();
        if let Some(s) = build_sample_record(
            2,
            lctx,
            input,
            &refs,
            Some(&idx),
            false,
            skk,
            dict_cache,
            ngram,
            tok,
            pol,
            ng_cfg,
        ) {
            samples.push(s);
        }
    }
    write_szdg(out_path, &samples);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let art_dir = args.get(1).map(String::as_str).unwrap_or("artifacts/v5_g1");
    let skk_path = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("artifacts/skk_dicts/merged.utf8.skk");
    let ngram_path = args
        .get(3)
        .map(String::as_str)
        .unwrap_or("artifacts/v5_g1/ngram_120m.szng");

    let mut k2k_path = "artifacts/data_v6/k2k_annotated.jsonl".to_string();
    let mut out_train = "artifacts/data_v6/v6_train.szdg".to_string();
    let mut out_val = "artifacts/data_v6/v6_val.szdg".to_string();
    let mut eval_pairs: Vec<(String, String)> = Vec::new();
    let mut workers: usize = 8;

    let mut i = 4;
    while i < args.len() {
        match args[i].as_str() {
            "--k2k" => {
                k2k_path = args[i + 1].clone();
                i += 1;
            }
            "--out-train" => {
                out_train = args[i + 1].clone();
                i += 1;
            }
            "--out-val" => {
                out_val = args[i + 1].clone();
                i += 1;
            }
            "--eval" => {
                eval_pairs.push((args[i + 1].clone(), args[i + 2].clone()));
                i += 2;
            }
            "--workers" => {
                workers = args[i + 1].parse().unwrap_or(8);
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }

    let t0 = Instant::now();
    let base = Path::new(art_dir);
    let engine = SuzuriEngine::load(
        base.join("model.sznn"),
        base.join("tokenizer.sztk"),
        Some(base.join("dict.szdc")),
        None::<&Path>,
        EngineConfig::default(),
    )
    .expect("load engine");
    let skk = SkkDictStore::load_utf8(Path::new(skk_path)).expect("load skk");
    let ngram = SurfaceNgram::load_from_file(ngram_path).expect("load ngram");
    let pol = LatticePolicy::step0b_full_c16();
    let ng_cfg = NgramDecodeConfig::default();

    eprintln!(
        "[build_v6_dag] Loaded SKK/dict/ngram in {:.2}s",
        t0.elapsed().as_secs_f64()
    );

    // 1. Eval DAGs (dev / legacy_v1)
    for (ep, op) in &eval_pairs {
        export_ajimee_eval(
            ep,
            op,
            &skk,
            &engine.dict_cache,
            &ngram,
            &engine.tokenizer,
            &pol,
            &ng_cfg,
        );
    }

    // 2. K2K Train/Val DAGs（並列構築）
    let t1 = Instant::now();
    let lines: Vec<String> = BufReader::new(File::open(&k2k_path).expect("open k2k"))
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .collect();
    let n_lines = lines.len();
    let next_idx = AtomicUsize::new(0);
    let dropped_cnt = AtomicUsize::new(0);

    let mut per_worker: Vec<(Vec<BuiltSample>, Vec<BuiltSample>)> = Vec::with_capacity(workers);
    thread::scope(|s| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            let lines_ref = &lines;
            let next_ref = &next_idx;
            let drop_ref = &dropped_cnt;
            let skk_ref = &skk;
            let dc_ref = &engine.dict_cache;
            let ng_ref = &ngram;
            let tok_ref = &engine.tokenizer;
            let pol_ref = &pol;
            let cfg_ref = &ng_cfg;
            handles.push(s.spawn(move || {
                let mut tr = Vec::new();
                let mut va = Vec::new();
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= lines_ref.len() {
                        break;
                    }
                    let Ok(val) = JsonParser::new(&lines_ref[idx]).parse_val() else {
                        drop_ref.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    let Some(obj) = val.as_obj() else {
                        drop_ref.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    let split_str = obj.get("split").and_then(|x| x.as_str()).unwrap_or("train");
                    let split_u8 = if split_str == "val" { 1u8 } else { 0u8 };
                    let left = obj.get("left").and_then(|x| x.as_str()).unwrap_or("");
                    let surf = obj.get("surface").and_then(|x| x.as_str()).unwrap_or("");
                    let read = obj.get("reading").and_then(|x| x.as_str()).unwrap_or("");
                    let refs = vec![surf.to_string()];
                    if let Some(sample) = build_sample_record(
                        split_u8,
                        left,
                        read,
                        &refs,
                        None,
                        true,
                        skk_ref,
                        dc_ref,
                        ng_ref,
                        tok_ref,
                        pol_ref,
                        cfg_ref,
                    ) {
                        if split_u8 == 1 {
                            va.push(sample);
                        } else {
                            tr.push(sample);
                        }
                    } else {
                        drop_ref.fetch_add(1, Ordering::Relaxed);
                    }
                }
                (tr, va)
            }));
        }
        for h in handles {
            per_worker.push(h.join().unwrap());
        }
    });

    let mut train_samples = Vec::new();
    let mut val_samples = Vec::new();
    for (mut tr, mut va) in per_worker {
        train_samples.append(&mut tr);
        val_samples.append(&mut va);
    }
    let dropped = dropped_cnt.load(Ordering::Relaxed);
    eprintln!(
        "[build_v6_dag] Built {} train + {} val DAGs (dropped {} / {} = {:.1}% unreachable) in {:.1}s",
        train_samples.len(),
        val_samples.len(),
        dropped,
        n_lines,
        100.0 * dropped as f64 / n_lines.max(1) as f64,
        t1.elapsed().as_secs_f64()
    );
    write_szdg(&out_train, &train_samples);
    write_szdg(&out_val, &val_samples);
}
