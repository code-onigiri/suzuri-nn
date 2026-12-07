//! Step D (Final): suzuri-nn v6 Pure-Rust INT8 エンドツーエンド検証ハーネス
//! (`v6_lattice.sznn` [SZNN0006] + `v6_exact_*L.sznn` [SZNN0005] + Flat-Arena SKK + 120M N-gram)
//!
//! 使い方:
//!   SUZURI_INNER_THREADS=1 SUZURI_LSE_ROWS=2048 ./target/release/examples/eval_v6_exact \
//!     artifacts/v5_g1/tokenizer.sztk artifacts/v5_g1/dict.szdc \
//!     artifacts/v6_ab/v6_lattice.sznn artifacts/v6_exact_kd/v6_exact_8L.sznn \
//!     artifacts/skk_dicts/merged.utf8.skk artifacts/v5_g1/ngram_120m.szng \
//!     ../suzuri-bench/ajimee_v2/JWTD_v2/v2/dev.json \
//!     --ks 6,7,8,10,12,16 --wv6 0.45 --wlen 0.20 --out-dir ../suzuri-bench/results/v6_final_dev

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::io::{BufReader, Write};
use std::path::Path;
use std::time::Instant;

use suzuri_nn::candidate_gen::SkkDictStore;
use suzuri_nn::dict_cache::DictEmbeddingCache;
use suzuri_nn::lattice::{LatticePolicy, build_lattice, min_cer_refs, normalize_width};
use suzuri_nn::model::delta_lm::{DeltaLmPrefixCache, SuzuriDeltaLm};
use suzuri_nn::model::v6_lattice::SuzuriV6Lattice;
use suzuri_nn::ngram::{NgramDecodeConfig, SurfaceNgram, prune_lattice_by_ngram_regret};
use suzuri_nn::tokenizer::Tokenizer;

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
    let lm_path = args.get(4).map(String::as_str).unwrap_or("artifacts/v6_exact_kd/v6_exact_8L.sznn");
    let skk_path = args.get(5).map(String::as_str).unwrap_or("artifacts/skk_dicts/merged.utf8.skk");
    let ngram_path = args.get(6).map(String::as_str).unwrap_or("artifacts/v5_g1/ngram_120m.szng");
    let dataset_path = args.get(7).map(String::as_str).unwrap_or("../suzuri-bench/ajimee_v2/JWTD_v2/v2/dev.json");

    let mut ks: Vec<usize> = vec![6, 8, 10, 12, 16];
    let mut w_v6: f32 = 0.45;
    let mut w_len: f32 = 0.20;
    let mut out_dir: Option<String> = None;

    let mut i = 8;
    while i < args.len() {
        match args[i].as_str() {
            "--ks" => {
                if let Some(s) = args.get(i + 1) {
                    ks = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                }
                i += 1;
            }
            "--wv6" => { w_v6 = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(0.45); i += 1; }
            "--wlen" => { w_len = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(0.20); i += 1; }
            "--out-dir" => { out_dir = args.get(i + 1).cloned(); i += 1; }
            _ => {}
        }
        i += 1;
    }

    let t0 = Instant::now();
    let tok = Tokenizer::read_from(BufReader::new(fs::File::open(tok_path).expect("open tok"))).expect("load tok");
    let dict_cache = DictEmbeddingCache::load_from_file(dict_cache_path).expect("load dict.szdc");
    let v6 = SuzuriV6Lattice::load_from_file(v6_lat_path).expect("load v6_lattice");
    let lm = SuzuriDeltaLm::load_from_file(lm_path).expect("load SZNN0005");
    let skk = SkkDictStore::load_utf8(Path::new(skk_path)).expect("load skk");
    let ngram = SurfaceNgram::load_from_file(ngram_path).expect("load ngram");
    let items = load_items(dataset_path);

    let lse_env = env::var("SUZURI_LSE_ROWS").unwrap_or_else(|_| "16384".into());
    println!(
        "[v6 Exact] Loaded v6_lat({:.2}MB) + lm({:.2}MB, {}L) + SKK({:.2}MB) + Ngram({:.2}MB) in {:.2}s | LSE={} | VmHWM={:.1}MB",
        v6.estimated_memory_bytes() as f64 / 1048576.0,
        lm.estimated_memory_bytes() as f64 / 1048576.0,
        lm.config.n_layers,
        skk.estimated_memory_bytes() as f64 / 1048576.0,
        ngram.memory_bytes() as f64 / 1048576.0,
        t0.elapsed().as_secs_f64(),
        lse_env,
        read_vm_hwm_mb(),
    );

    let pol = LatticePolicy::step0b_full_c16();
    let ng_cfg = NgramDecodeConfig::default();
    let max_k = ks.iter().copied().max().unwrap_or(16).max(16);
    let mut s1_ms = Vec::with_capacity(items.len());
    let mut all_nb: Vec<Vec<(String, f32)>> = Vec::with_capacity(items.len());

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
        "Stage 1 (v6:trans INT8, {}, n={}): p50={:.2}ms / p95={:.2}ms",
        dataset_path, items.len(), percentile(&mut s1_s, 0.50), percentile(&mut s1_s, 0.95)
    );
    println!("Config (w_v6={w_v6:.2}, w_len={w_len:.2}) |   Acc@1(norm)  | MinCER | Cold(p50/p95) | Warm(p50/p95)");
    println!("-------------------------------------------------------------------------------------------");

    for &k_lim in &ks {
        let mut hits = 0usize;
        let mut tot_cer = 0.0f64;
        let mut cold_tot = Vec::with_capacity(items.len());
        let mut warm_tot = Vec::with_capacity(items.len());
        let mut hyps = Vec::with_capacity(items.len());

        for (idx, it) in items.iter().enumerate() {
            let nb = &all_nb[idx];
            let k = nb.len().min(k_lim);
            if k == 0 {
                hyps.push(it.input.clone());
                cold_tot.push(s1_ms[idx]);
                warm_tot.push(s1_ms[idx]);
                continue;
            }
            let surfs: Vec<&str> = nb[..k].iter().map(|(s, _)| s.as_str()).collect();
            let tlens: Vec<f32> = surfs.iter().map(|s| tok.encode(s, 256).len() as f32).collect();

            // Cold
            let tc = Instant::now();
            let lm_c = lm.score_candidates_v6(&tok, &it.context_text, &surfs, None);
            let ms_c = tc.elapsed().as_secs_f64() * 1000.0;
            cold_tot.push(s1_ms[idx] + ms_c);

            // Warm
            let mut cache = DeltaLmPrefixCache::new(&lm.config);
            if !it.context_text.is_empty() {
                lm.warm_left_context(&tok, &it.context_text, &mut cache);
            }
            let tw = Instant::now();
            let lm_w = lm.score_candidates_v6(&tok, &it.context_text, &surfs, Some(&mut cache));
            let ms_w = tw.elapsed().as_secs_f64() * 1000.0;
            warm_tot.push(s1_ms[idx] + ms_w);

            let best_j = (0..k)
                .max_by(|&a, &b| {
                    let sa = lm_c[a] + w_v6 * nb[a].1 + w_len * tlens[a];
                    let sb = lm_c[b] + w_v6 * nb[b].1 + w_len * tlens[b];
                    sa.total_cmp(&sb)
                })
                .unwrap_or(0);
            let best_w = (0..k)
                .max_by(|&a, &b| {
                    let sa = lm_w[a] + w_v6 * nb[a].1 + w_len * tlens[a];
                    let sb = lm_w[b] + w_v6 * nb[b].1 + w_len * tlens[b];
                    sa.total_cmp(&sb)
                })
                .unwrap_or(0);
            if best_j != best_w {
                eprintln!("[WARN] cold/warm mismatch at idx={idx}: {best_j} vs {best_w}");
            }

            let hyp = nb[best_j].0.clone();
            if it.expected_norm.contains(&normalize_width(&hyp)) {
                hits += 1;
            }
            tot_cer += min_cer_refs(&it.expected, &hyp);
            hyps.push(hyp);
        }

        let n = items.len();
        println!(
            "{}L K={:<2} LSE={:<5}          | {:5.2}%({:3}/{:3}) | {:5.2}% | {:5.1}/{:6.1}ms | {:5.1}/{:6.1}ms",
            lm.config.n_layers, k_lim, lse_env,
            100.0 * hits as f64 / n as f64, hits, n,
            100.0 * tot_cer / n as f64,
            percentile(&mut cold_tot.clone(), 0.50), percentile(&mut cold_tot.clone(), 0.95),
            percentile(&mut warm_tot.clone(), 0.50), percentile(&mut warm_tot.clone(), 0.95),
        );

        if let Some(ref od) = out_dir {
            let p = Path::new(od).join(format!("v6_exact_{}L_K{}_LSE{}_preds.json", lm.config.n_layers, k_lim, lse_env));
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
