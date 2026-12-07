//! Step D: suzuri-nn v6 最終 Pure-Rust INT8 エンドツーエンド検証ハーネス
//! (`v6_lattice.sznn` [SZNN0006] + `v6_rerank.sznn` [SZNN0007] + Flat-Arena SKK + 120M N-gram)
//!
//! - v5-G1 (25MB) は一切ロードしない真の出荷構成で VmHWM (<=200MB) を実測
//! - PyTorch FP32 <-> Pure-Rust INT8 パリティ検証 (`--parity`)
//! - 1-thread CPU cold / warm 両方の p50 / p95 レイテンシ・Acc@1・MinCER を計測
//! - 公式 `run_eval.py --normalize-width` 用予測 JSON を書き出し (`--out-pred`)

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use suzuri_nn::candidate_gen::SkkDictStore;
use suzuri_nn::dict_cache::DictEmbeddingCache;
use suzuri_nn::lattice::{LatticePolicy, build_lattice, min_cer_refs, normalize_width};
use suzuri_nn::model::v6_lattice::SuzuriV6Lattice;
use suzuri_nn::model::v6_reranker::SuzuriV6Reranker;
use suzuri_nn::ngram::{NgramDecodeConfig, SurfaceNgram, prune_lattice_by_ngram_regret};
use suzuri_nn::tokenizer::Tokenizer;

#[derive(Debug)]
enum JsonVal {
    Null,
    Bool,
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(HashMap<String, JsonVal>),
}

impl JsonVal {
    fn as_str(&self) -> Option<&str> {
        match self { JsonVal::Str(s) => Some(s.as_str()), _ => None }
    }
    fn as_f64(&self) -> Option<f64> {
        match self { JsonVal::Num(v) => Some(*v), _ => None }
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
        match self.bytes[self.pos] {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(JsonVal::Str),
            b't' => { self.pos += 4; Ok(JsonVal::Bool) }
            b'f' => { self.pos += 5; Ok(JsonVal::Bool) }
            b'n' => { self.pos += 4; Ok(JsonVal::Null) }
            _ => {
                let s = self.pos;
                while self.pos < self.bytes.len()
                    && !matches!(self.bytes[self.pos], b',' | b']' | b'}' | b' ' | b'\n' | b'\r' | b'\t')
                { self.pos += 1; }
                let ns = std::str::from_utf8(&self.bytes[s..self.pos]).unwrap_or("0");
                Ok(JsonVal::Num(ns.parse().unwrap_or(0.0)))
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
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn read_vm_hwm_mb() -> f64 {
    if let Ok(s) = fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb: f64 = rest.split_whitespace().next().and_then(|x| x.parse().ok()).unwrap_or(0.0);
                return kb / 1024.0;
            }
        }
    }
    0.0
}

fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let idx = ((v.len() as f64 - 1.0) * p).round().clamp(0.0, (v.len() - 1) as f64) as usize;
    v[idx]
}

struct Item {
    index: String,
    context_text: String,
    input: String,
    expected: Vec<String>,
    expected_norm: HashSet<String>,
}

fn load_items(path: &str) -> Vec<Item> {
    let raw = fs::read_to_string(path).expect("read dataset");
    let val = JsonParser::new(&raw).parse_val().expect("parse dataset");
    val.as_arr().unwrap().iter().enumerate().map(|(i, v)| {
        let obj = v.as_obj().unwrap();
        let index = obj.get("index").and_then(|x| x.as_str()).map(String::from).unwrap_or_else(|| format!("{i}"));
        let context_text = obj.get("context_text").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let input = obj.get("input").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let expected: Vec<String> = obj.get("expected_output").and_then(|x| x.as_arr())
            .map(|a| a.iter().filter_map(|e| e.as_str().map(String::from)).collect())
            .unwrap_or_default();
        let expected_norm = expected.iter().map(|s| normalize_width(s)).collect();
        Item { index, context_text, input, expected, expected_norm }
    }).collect()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let tok_path = args.get(1).map(String::as_str).unwrap_or("artifacts/v5_g1/tokenizer.sztk");
    let dict_cache_path = args.get(2).map(String::as_str).unwrap_or("artifacts/v5_g1/dict.szdc");
    let v6_lat_path = args.get(3).map(String::as_str).unwrap_or("artifacts/v6_ab/v6_lattice.sznn");
    let v6_rr_path = args.get(4).map(String::as_str).unwrap_or("artifacts/v6_rerank/v6_rerank_4L.sznn");
    let skk_path = args.get(5).map(String::as_str).unwrap_or("artifacts/skk_dicts/merged.utf8.skk");
    let ngram_path = args.get(6).map(String::as_str).unwrap_or("artifacts/v5_g1/ngram_120m.szng");
    let dataset_path = args.get(7).map(String::as_str).unwrap_or("../suzuri-bench/ajimee_v2/JWTD_v2/v2/dev.json");

    let mut parity_path: Option<String> = None;
    let mut out_dir: Option<String> = None;
    let mut k_only: Option<usize> = None;
    let mut max_steps: Option<usize> = None;
    let mut do_sweep = false;

    let mut i = 8;
    while i < args.len() {
        match args[i].as_str() {
            "--parity" => { parity_path = args.get(i + 1).cloned(); i += 1; }
            "--out-dir" => { out_dir = args.get(i + 1).cloned(); i += 1; }
            "--k" => { k_only = args.get(i + 1).and_then(|s| s.parse().ok()); i += 1; }
            "--max-steps" => { max_steps = args.get(i + 1).and_then(|s| s.parse().ok()); i += 1; }
            "--sweep" => { do_sweep = true; }
            _ => {}
        }
        i += 1;
    }

    let t0 = Instant::now();
    let tok = Tokenizer::read_from(std::io::BufReader::new(fs::File::open(tok_path).expect("open tok"))).expect("load tok");
    let dict_cache = DictEmbeddingCache::load_from_file(dict_cache_path).expect("load dict.szdc");
    let v6 = SuzuriV6Lattice::load_from_file(v6_lat_path).expect("load v6_lattice");
    let rr = SuzuriV6Reranker::load_from_file(v6_rr_path).expect("load v6_rerank");
    let skk = SkkDictStore::load_utf8(Path::new(skk_path)).expect("load skk");
    let ngram = SurfaceNgram::load_from_file(ngram_path).expect("load ngram");
    let items = load_items(dataset_path);

    println!(
        "[v6 Final] Loaded v6_lat({:.2}MB) + v6_rr({:.2}MB, {}L) + SKK({:.2}MB) + Ngram({:.2}MB) in {:.2}s | VmHWM={:.1}MB",
        v6.estimated_memory_bytes() as f64 / 1048576.0,
        rr.estimated_memory_bytes() as f64 / 1048576.0,
        rr.config.n_layers,
        skk.estimated_memory_bytes() as f64 / 1048576.0,
        ngram.memory_bytes() as f64 / 1048576.0,
        t0.elapsed().as_secs_f64(),
        read_vm_hwm_mb(),
    );

    // 1. PyTorch FP32 <-> Pure-Rust INT8 パリティ検証
    if let Some(ref p_path) = parity_path {
        let raw_p = fs::read_to_string(p_path).expect("read parity");
        let arr = JsonParser::new(&raw_p).parse_val().unwrap();
        let recs = arr.as_arr().unwrap();
        let mut top1_ok = 0usize;
        let mut max_dfinal = 0.0f32;
        let mut max_dclm = 0.0f32;
        for rec in recs {
            let obj = rec.as_obj().unwrap();
            let left = obj["left"].as_str().unwrap_or("");
            let expected_top1 = obj["top1_surface"].as_str().unwrap_or("");
            let c_arr = obj["cands"].as_arr().unwrap();
            let cands: Vec<(String, f32)> = c_arr.iter().map(|c| {
                let co = c.as_obj().unwrap();
                (co["s"].as_str().unwrap().to_string(), co["v6"].as_f64().unwrap() as f32)
            }).collect();
            let rs = rr.score_candidates(&tok, left, &cands, None, None);
            let best_j = rs.final_scores.iter().enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1)).map(|(idx, _)| idx).unwrap_or(0);
            if cands[best_j].0 == expected_top1 { top1_ok += 1; }
            for (j, c) in c_arr.iter().enumerate() {
                let co = c.as_obj().unwrap();
                let py_f = co["final"].as_f64().unwrap() as f32;
                let py_c = co["s_clm"].as_f64().unwrap() as f32;
                max_dfinal = max_dfinal.max((rs.final_scores[j] - py_f).abs());
                max_dclm = max_dclm.max((rs.s_clm[j] - py_c).abs());
            }
        }
        println!(
            "[PARITY SZNN0007 PyTorch FP32 <-> Rust INT8] Top-1 match = {}/{} | max|Δs_clm| = {:.4} | max|Δfinal| = {:.4}",
            top1_ok, recs.len(), max_dclm, max_dfinal
        );
    }

    // 2. Stage 1
    let pol = LatticePolicy::step0b_full_c16();
    let ng_cfg = NgramDecodeConfig::default();
    let mut s1_ms = Vec::with_capacity(items.len());
    let mut all_nb: Vec<Vec<(String, f32)>> = Vec::with_capacity(items.len());
    let max_k = k_only.unwrap_or(16).max(16);

    for it in &items {
        let ts = Instant::now();
        let g = build_lattice(&it.input, &skk, &dict_cache, &pol);
        let (pg, reg) = prune_lattice_by_ngram_regret(&g, &ngram, &ng_cfg, 16.0);
        let sg = v6.score_pruned_graph(&pg, &reg, 16.0, &ngram, &ng_cfg, &tok, &it.context_text);
        let nb = v6.k_best_from_scored(&sg, pg.len(), max_k, 25_000);
        s1_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
        all_nb.push(nb);
    }
    let mut s1_s = s1_ms.clone();
    println!(
        "Stage 1 (v6:trans INT8, n={}): p50={:.2}ms / p95={:.2}ms",
        items.len(), percentile(&mut s1_s, 0.50), percentile(&mut s1_s, 0.95)
    );

    let ks: Vec<usize> = match k_only {
        Some(k) => vec![k],
        None => vec![8, 12, 16],
    };

    println!("Config          |   Acc@1(norm)  | MinCER | Cold(p50/p95) | Warm(p50/p95) | avg_st");
    println!("------------------------------------------------------------------------------------");

    for &k_lim in &ks {
        let mut hits = 0usize;
        let mut tot_cer = 0.0f64;
        let mut cold_tot = Vec::with_capacity(items.len());
        let mut warm_tot = Vec::with_capacity(items.len());
        let mut tot_steps_cold = 0usize;
        let mut hyps = Vec::with_capacity(items.len());
        let mut all_pure: Vec<Vec<(f32, f32, f32)>> = Vec::with_capacity(items.len());

        for (idx, it) in items.iter().enumerate() {
            let nb = &all_nb[idx];
            let k = nb.len().min(k_lim);
            if k == 0 {
                hyps.push(it.input.clone());
                cold_tot.push(s1_ms[idx]);
                warm_tot.push(s1_ms[idx]);
                all_pure.push(Vec::new());
                continue;
            }
            let slice = &nb[..k];

            // Cold 計測
            let tc = Instant::now();
            let rs_c = rr.score_candidates(&tok, &it.context_text, slice, None, max_steps);
            let ms_c = tc.elapsed().as_secs_f64() * 1000.0;
            cold_tot.push(s1_ms[idx] + ms_c);
            tot_steps_cold += rs_c.steps;
            if do_sweep {
                let mut v = Vec::with_capacity(k);
                for j in 0..k {
                    let tl = tok.encode(&slice[j].0, 256).len() as f32;
                    v.push((rs_c.s_clm[j] + rs_c.s_disc[j], slice[j].1, tl));
                }
                all_pure.push(v);
            }

            // Warm 計測（IME で左文脈確定済みキャッシュを事前に構築してから候補採点のみ計時）
            let mut cache = rr.new_prefix_cache();
            if !it.context_text.is_empty() {
                rr.warm_left_context(&tok, &it.context_text, &mut cache);
            }
            let tw = Instant::now();
            let rs_w = rr.score_candidates(&tok, &it.context_text, slice, Some(&mut cache), max_steps);
            let ms_w = tw.elapsed().as_secs_f64() * 1000.0;
            warm_tot.push(s1_ms[idx] + ms_w);

            // Cold と Warm の top-1 一致チェック
            let best_c = rs_c.final_scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(j, _)| j).unwrap_or(0);
            let best_w = rs_w.final_scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(j, _)| j).unwrap_or(0);
            if best_c != best_w && max_steps.is_none() {
                eprintln!("[WARN] cold/warm top1 mismatch at idx={idx}: {best_c} vs {best_w}");
            }

            let hyp = slice[best_c].0.clone();
            if it.expected_norm.contains(&normalize_width(&hyp)) {
                hits += 1;
            }
            tot_cer += min_cer_refs(&it.expected, &hyp);
            hyps.push(hyp);
        }

        let n = items.len();
        println!(
            "{}L K={:<2} ms={:<4} | {:5.2}%({:3}/{:3}) | {:5.2}% | {:5.1}/{:6.1}ms | {:5.1}/{:6.1}ms | {:6.1}",
            rr.config.n_layers,
            k_lim,
            max_steps.map(|x| x.to_string()).unwrap_or_else(|| "inf".into()),
            100.0 * hits as f64 / n as f64, hits, n,
            100.0 * tot_cer / n as f64,
            percentile(&mut cold_tot.clone(), 0.50), percentile(&mut cold_tot.clone(), 0.95),
            percentile(&mut warm_tot.clone(), 0.50), percentile(&mut warm_tot.clone(), 0.95),
            tot_steps_cold as f64 / n as f64,
        );
        if do_sweep {
            print!("  [sweep K={k_lim}] ");
            for &wv in &[0.0f32, 0.2, 0.35, 0.5, 0.7, 0.9] {
                let mut sh = 0usize;
                for (idx, it) in items.iter().enumerate() {
                    let pv = &all_pure[idx];
                    if pv.is_empty() { continue; }
                    let bj = pv.iter().enumerate()
                        .max_by(|a, b| (a.1.0 + wv * a.1.1 + 0.2 * a.1.2).total_cmp(&(b.1.0 + wv * b.1.1 + 0.2 * b.1.2)))
                        .map(|(j, _)| j).unwrap_or(0);
                    if it.expected_norm.contains(&normalize_width(&all_nb[idx][bj].0)) { sh += 1; }
                }
                print!("wv={wv:.2}:{:.2}% ", 100.0 * sh as f64 / n as f64);
            }
            println!();
        }

        if let Some(ref od) = out_dir {
            let p = Path::new(od).join(format!("v6_rr{}L_K{}_preds.json", rr.config.n_layers, k_lim));
            if let Some(par) = p.parent() { let _ = fs::create_dir_all(par); }
            let mut f = fs::File::create(&p).expect("create preds");
            writeln!(f, "[").unwrap();
            for (j, (it, hyp)) in items.iter().zip(hyps.iter()).enumerate() {
                let comma = if j + 1 < n { "," } else { "" };
                writeln!(f, "  {{\"index\": {}, \"hypothesis\": {}}}{}", json_escape(&it.index), json_escape(hyp), comma).unwrap();
            }
            writeln!(f, "]").unwrap();
        }
    }
    println!("Final Peak RSS (VmHWM) = {:.1} MB", read_vm_hwm_mb());
}
