//! Step C-1: ローカル Pure-Rust 8スレッドで `v6_lattice.sznn` (INT8) を使い、
//! 推論と 100.00% 完全一致する `v6:trans` Top-16 異表記候補リスト + 正確な Rust トークン列を
//! train (80k) / val (~5.6k) / dev (298) / legacy_v1 (200) について高速生成する ($0, ~35秒)。
//!
//! 使い方:
//!   cargo run --release --example build_v6_rerank_data -- \
//!     artifacts/v5_g1 artifacts/v6_ab/v6_lattice.sznn \
//!     artifacts/skk_dicts/merged.utf8.skk artifacts/v5_g1/ngram_120m.szng \
//!     artifacts/data_v6/k2k_annotated.jsonl \
//!     artifacts/data_v6/rerank_v6

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use suzuri_nn::SuzuriEngine;
use suzuri_nn::candidate_gen::SkkDictStore;
use suzuri_nn::lattice::{LatticePolicy, build_lattice, normalize_width};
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
        match self { JsonVal::Str(s) => Some(s.as_str()), _ => None }
    }
    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self { JsonVal::Arr(v) => Some(v.as_slice()), _ => None }
    }
    fn as_obj(&self) -> Option<&HashMap<String, JsonVal>> {
        match self { JsonVal::Obj(m) => Some(m), _ => None }
    }
}

struct JsonParser<'a> { bytes: &'a [u8], pos: usize }
impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self { Self { bytes: s.as_bytes(), pos: 0 } }
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t') {
            self.pos += 1;
        }
    }
    fn parse_val(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        if self.pos >= self.bytes.len() { return Err("eof".into()); }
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
                { self.pos += 1; }
                Ok(JsonVal::Num)
            }
        }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' { self.pos += 1; return Ok(out); }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() { return Err("esc".into()); }
                match self.bytes[self.pos] {
                    b'"' => { out.push('"'); self.pos += 1; }
                    b'\\' => { out.push('\\'); self.pos += 1; }
                    b'/' => { out.push('/'); self.pos += 1; }
                    b'n' => { out.push('\n'); self.pos += 1; }
                    b'r' => { out.push('\r'); self.pos += 1; }
                    b't' => { out.push('\t'); self.pos += 1; }
                    b'u' => {
                        let hex = std::str::from_utf8(&self.bytes[self.pos + 1..self.pos + 5]).map_err(|e| e.to_string())?;
                        let code = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                        self.pos += 5;
                        if let Some(ch) = char::from_u32(code) { out.push(ch); }
                    }
                    other => { out.push(other as char); self.pos += 1; }
                }
            } else {
                let s = std::str::from_utf8(&self.bytes[self.pos..]).map_err(|e| e.to_string())?;
                let ch = s.chars().next().ok_or("utf8")?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterm".into())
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

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

struct InputItem {
    id: String,
    split: String,
    left: String,
    reading: String,
    refs: Vec<String>,
}

fn load_ajimee(path: &str, split_name: &str) -> Vec<InputItem> {
    let raw = fs::read_to_string(path).expect("read ajimee");
    let val = JsonParser::new(&raw).parse_val().expect("parse ajimee");
    val.as_arr().unwrap().iter().enumerate().map(|(i, v)| {
        let obj = v.as_obj().unwrap();
        let id = obj.get("index").and_then(|x| x.as_str()).map(String::from).unwrap_or_else(|| format!("{i}"));
        let left = obj.get("context_text").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let reading = obj.get("input").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let refs = obj.get("expected_output").and_then(|x| x.as_arr())
            .map(|a| a.iter().filter_map(|e| e.as_str().map(String::from)).collect())
            .unwrap_or_default();
        InputItem { id, split: split_name.to_string(), left, reading, refs }
    }).collect()
}

/// 推論と 100.00% 完全一致する Rust トークン列＋共通接頭辞長 lcp を生成し JSON 1行へ直列化する。
fn process_item(
    it: &InputItem,
    k_best: usize,
    v6: &SuzuriV6Lattice,
    skk: &SkkDictStore,
    ngram: &SurfaceNgram,
    engine: &SuzuriEngine,
    pol: &LatticePolicy,
    ng_cfg: &NgramDecodeConfig,
) -> Option<(String, bool, bool)> {
    let rlen = it.reading.chars().count();
    if rlen == 0 || rlen > 128 {
        return None;
    }
    let g = build_lattice(&it.reading, skk, &engine.dict_cache, pol);
    if g.is_empty() {
        return None;
    }
    let (pg, reg) = prune_lattice_by_ngram_regret(&g, ngram, ng_cfg, 16.0);
    let tok = &engine.tokenizer;
    let scored = v6.score_pruned_graph(&pg, &reg, 16.0, ngram, ng_cfg, tok, &it.left);
    let nb = v6.k_best_from_scored(&scored, pg.len(), k_best, 25_000);
    if nb.is_empty() {
        return None;
    }

    let left_trim: String = {
        let chars: Vec<char> = it.left.chars().collect();
        let start = chars.len().saturating_sub(200);
        chars[start..].iter().collect()
    };
    let max_body = engine.delta_lm.as_ref().map(|m| m.config.max_ctx_tokens.saturating_sub(1)).unwrap_or(511);

    let mut seqs: Vec<Vec<u32>> = Vec::with_capacity(nb.len());
    let mut tok_lens: Vec<usize> = Vec::with_capacity(nb.len());
    let mut min_len = usize::MAX;
    for (surf, _) in &nb {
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
        tok_lens.push(tok.encode(surf, 256).len());
    }

    let mut lcp = 1usize;
    while lcp + 1 < min_len {
        let ref_t = seqs[0][lcp];
        if seqs.iter().all(|s| s[lcp] == ref_t) { lcp += 1; } else { break; }
    }

    let refs_norm: HashSet<String> = it.refs.iter().map(|s| normalize_width(s)).collect();
    let mut gold_indices: Vec<usize> = Vec::new();
    for (j, (surf, _)) in nb.iter().enumerate() {
        if refs_norm.contains(&normalize_width(surf)) {
            gold_indices.push(j);
        }
    }
    let has_gold = !gold_indices.is_empty();
    let top1_hit = gold_indices.contains(&0);

    // Compact JSON line: prefix shared ONCE, each cand stores suffix_ids = seq[lcp..]!
    let mut line = String::with_capacity(1024);
    line.push_str("{\"id\":");
    line.push_str(&json_escape(&it.id));
    line.push_str(",\"left\":");
    line.push_str(&json_escape(&left_trim));
    line.push_str(",\"reading\":");
    line.push_str(&json_escape(&it.reading));
    line.push_str(",\"refs\":[");
    for (i, r) in it.refs.iter().enumerate() {
        if i > 0 { line.push(','); }
        line.push_str(&json_escape(r));
    }
    line.push_str("],\"prefix_ids\":[");
    for (i, &tid) in seqs[0][..lcp].iter().enumerate() {
        if i > 0 { line.push(','); }
        line.push_str(&tid.to_string());
    }
    line.push_str("],\"gold_indices\":[");
    for (i, &gi) in gold_indices.iter().enumerate() {
        if i > 0 { line.push(','); }
        line.push_str(&gi.to_string());
    }
    line.push_str("],\"cands\":[");
    for (j, (surf, v6_sc)) in nb.iter().enumerate() {
        if j > 0 { line.push(','); }
        line.push_str("{\"s\":");
        line.push_str(&json_escape(surf));
        line.push_str(&format!(",\"v6\":{:.5},\"tl\":{},\"suf\":[", v6_sc, tok_lens[j]));
        for (ti, &tid) in seqs[j][lcp..].iter().enumerate() {
            if ti > 0 { line.push(','); }
            line.push_str(&tid.to_string());
        }
        line.push_str("]}");
    }
    line.push_str("]}\n");
    Some((line, has_gold, top1_hit))
}

fn run_parallel_dump(
    name: &str,
    items: &[InputItem],
    k_best: usize,
    out_path: &Path,
    v6: &SuzuriV6Lattice,
    skk: &SkkDictStore,
    ngram: &SurfaceNgram,
    engine: &SuzuriEngine,
    n_threads: usize,
) {
    let t0 = Instant::now();
    let total = items.len();
    let next_idx = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let hit_gold = AtomicUsize::new(0);
    let hit_top1 = AtomicUsize::new(0);
    let pol = LatticePolicy::step0b_full_c16();
    let ng_cfg = NgramDecodeConfig::default();

    let mut buckets: Vec<Vec<(usize, String)>> = (0..n_threads).map(|_| Vec::new()).collect();
    thread::scope(|s| {
        for bucket in &mut buckets {
            let next_ref = &next_idx;
            let done_ref = &done;
            let hg_ref = &hit_gold;
            let ht_ref = &hit_top1;
            let pol_ref = &pol;
            let ng_ref = &ng_cfg;
            s.spawn(move || {
                loop {
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= total { break; }
                    if let Some((line, hg, ht)) = process_item(&items[i], k_best, v6, skk, ngram, engine, pol_ref, ng_ref) {
                        if hg { hg_ref.fetch_add(1, Ordering::Relaxed); }
                        if ht { ht_ref.fetch_add(1, Ordering::Relaxed); }
                        bucket.push((i, line));
                    }
                    let d = done_ref.fetch_add(1, Ordering::Relaxed) + 1;
                    if d % 10000 == 0 || d == total {
                        eprintln!(
                            "[{name}] {d}/{total} ({:.1}s, R@{k_best}={:.2}%, Top1={:.2}%)",
                            t0.elapsed().as_secs_f64(),
                            100.0 * hg_ref.load(Ordering::Relaxed) as f64 / d as f64,
                            100.0 * ht_ref.load(Ordering::Relaxed) as f64 / d as f64,
                        );
                    }
                }
            });
        }
    });

    let mut all: Vec<(usize, String)> = buckets.into_iter().flatten().collect();
    all.sort_by_key(|(i, _)| *i);

    if let Some(p) = out_path.parent() { let _ = fs::create_dir_all(p); }
    let mut w = BufWriter::new(File::create(out_path).expect("create out"));
    for (_, line) in &all {
        w.write_all(line.as_bytes()).unwrap();
    }
    w.flush().unwrap();
    let n_kept = all.len();
    println!(
        "[DONE {name}] wrote {} items to {} in {:.1}s | R@{k_best}={:.2}% | Top1={:.2}%",
        n_kept,
        out_path.display(),
        t0.elapsed().as_secs_f64(),
        100.0 * hit_gold.load(Ordering::Relaxed) as f64 / n_kept.max(1) as f64,
        100.0 * hit_top1.load(Ordering::Relaxed) as f64 / n_kept.max(1) as f64,
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let v5_dir = args.get(1).map(String::as_str).unwrap_or("artifacts/v5_g1");
    let v6_path = args.get(2).map(String::as_str).unwrap_or("artifacts/v6_ab/v6_lattice.sznn");
    let skk_path = args.get(3).map(String::as_str).unwrap_or("artifacts/skk_dicts/merged.utf8.skk");
    let ngram_path = args.get(4).map(String::as_str).unwrap_or("artifacts/v5_g1/ngram_120m.szng");
    let k2k_path = args.get(5).map(String::as_str).unwrap_or("artifacts/data_v6/k2k_annotated.jsonl");
    let out_dir = Path::new(args.get(6).map(String::as_str).unwrap_or("artifacts/data_v6/rerank_v6"));
    let max_train: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(80_000);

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

    let dev_items = load_ajimee("../suzuri-bench/ajimee_v2/JWTD_v2/v2/dev.json", "dev");
    let leg_items = load_ajimee("../suzuri-bench/ajimee_v2/JWTD_v2/v2/legacy_v1.json", "legacy");

    // リーク防止: dev / legacy の入力読み・参照出力を念のため再フィルタ
    let mut banned_readings: HashSet<String> = HashSet::new();
    let mut banned_surfs: HashSet<String> = HashSet::new();
    for it in dev_items.iter().chain(leg_items.iter()) {
        banned_readings.insert(it.reading.clone());
        for r in &it.refs {
            banned_surfs.insert(normalize_width(r));
        }
    }

    let mut raw_train: Vec<InputItem> = Vec::new();
    let mut val_items: Vec<InputItem> = Vec::new();
    let f = BufReader::new(File::open(k2k_path).expect("open k2k"));
    for (line_no, line_res) in f.lines().enumerate() {
        let line = match line_res { Ok(l) if !l.trim().is_empty() => l, _ => continue };
        let val = match JsonParser::new(&line).parse_val() { Ok(v) => v, Err(_) => continue };
        let obj = match val.as_obj() { Some(o) => o, None => continue };
        let split = obj.get("split").and_then(|x| x.as_str()).unwrap_or("train");
        let left = obj.get("left").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let surf = obj.get("surface").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let reading = obj.get("reading").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let rlen = reading.chars().count();
        if rlen < 3 || rlen > 128 || surf.is_empty() { continue; }
        if banned_readings.contains(&reading) || banned_surfs.contains(&normalize_width(&surf)) {
            continue;
        }
        let item = InputItem {
            id: format!("{split}_{line_no}"),
            split: split.to_string(),
            left,
            reading,
            refs: vec![surf],
        };
        if split == "val" {
            val_items.push(item);
        } else {
            raw_train.push(item);
        }
    }

    // 均等ストライド間引きで max_train 件を選択（コーパス全ソースから均等にサンプル）
    let train_items: Vec<InputItem> = if raw_train.len() > max_train {
        let n = raw_train.len();
        (0..max_train)
            .map(|i| {
                let idx = (i as u128 * n as u128 / max_train as u128) as usize;
                let it = &raw_train[idx];
                InputItem {
                    id: it.id.clone(),
                    split: it.split.clone(),
                    left: it.left.clone(),
                    reading: it.reading.clone(),
                    refs: it.refs.clone(),
                }
            })
            .collect()
    } else {
        raw_train
    };

    let n_threads = std::thread::available_parallelism().map(|n| n.get().min(12)).unwrap_or(8);
    println!(
        "[build_v6_rerank_data] threads={n_threads} | train={} (from k2k), val={}, dev={}, legacy={}",
        train_items.len(), val_items.len(), dev_items.len(), leg_items.len()
    );

    run_parallel_dump("dev", &dev_items, 32, &out_dir.join("dev_k32.jsonl"), &v6, &skk, &ngram, &engine, n_threads);
    run_parallel_dump("legacy", &leg_items, 32, &out_dir.join("legacy_k32.jsonl"), &v6, &skk, &ngram, &engine, n_threads);
    run_parallel_dump("val", &val_items, 16, &out_dir.join("val_k16.jsonl"), &v6, &skk, &ngram, &engine, n_threads);
    run_parallel_dump("train", &train_items, 16, &out_dir.join("train_80k_k16.jsonl"), &v6, &skk, &ngram, &engine, n_threads);
}
