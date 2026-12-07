//! Step B: Pure-Rust INT8 `SuzuriV6Lattice` (`SZNN0006`) パリティ検証 ＆
//! 1スレッド実機 CPU エンドツーエンド計時・融合評価ハーネス（辞書→prune→v6 INT8→Lazy A*→v5-G1 融合）。
//!
//! 使い方:
//!   SUZURI_INNER_THREADS=1 ./target/release/examples/eval_v6_pipeline \
//!     artifacts/v5_g1 artifacts/v6_ab/v6_lattice.sznn \
//!     artifacts/skk_dicts/merged.utf8.skk artifacts/v5_g1/ngram_120m.szng \
//!     ../suzuri-bench/ajimee_v2/JWTD_v2/v2/dev.json \
//!     --parity artifacts/v6_ab/v6_parity_ref.json \
//!     --out-dir ../suzuri-bench/results/v6_rust_dev

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use suzuri_nn::SuzuriEngine;
use suzuri_nn::candidate_gen::SkkDictStore;
use suzuri_nn::lattice::{LatticePolicy, build_lattice, min_cer_refs, normalize_width};
use suzuri_nn::model::delta_lm::DeltaLmPrefixCache;
use suzuri_nn::model::v6_lattice::SuzuriV6Lattice;
use suzuri_nn::ngram::{NgramDecodeConfig, SurfaceNgram, prune_lattice_by_ngram_regret};
use suzuri_nn::types::EngineConfig;

// ---- 軽量 JSON パーサ ----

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
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Num(v) => Some(*v),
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
                let s = self.pos;
                while self.pos < self.bytes.len()
                    && !matches!(
                        self.bytes[self.pos],
                        b',' | b']' | b'}' | b' ' | b'\n' | b'\r' | b'\t'
                    )
                {
                    self.pos += 1;
                }
                let num_s = std::str::from_utf8(&self.bytes[s..self.pos]).unwrap_or("0");
                Ok(JsonVal::Num(num_s.parse().unwrap_or(0.0)))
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
            self.pos += 1; // ':'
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

fn write_official_preds(path: &Path, items: &[Item], hyps: &[String]) {
    if let Some(p) = path.parent() {
        let _ = fs::create_dir_all(p);
    }
    let mut f = fs::File::create(path).expect("create preds");
    writeln!(f, "[").unwrap();
    for (i, (it, h)) in items.iter().zip(hyps.iter()).enumerate() {
        let comma = if i + 1 < items.len() { "," } else { "" };
        writeln!(
            f,
            "  {{\"index\": {}, \"hypothesis\": {}}}{}",
            json_escape(&it.index),
            json_escape(h),
            comma
        )
        .unwrap();
    }
    writeln!(f, "]").unwrap();
}

struct Item {
    index: String,
    context_text: String,
    input: String,
    expected: Vec<String>,
    expected_norm: HashSet<String>,
}

fn read_vm_hwm_mb() -> f64 {
    if let Ok(text) = fs::read_to_string("/proc/self/status") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb: f64 = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0.0);
                return kb / 1024.0;
            }
        }
    }
    0.0
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn load_items(path: &str) -> Vec<Item> {
    let raw = fs::read_to_string(path).expect("read dataset");
    let root = JsonParser::new(&raw).parse_val().expect("parse json");
    let arr = root.as_arr().expect("root array");
    arr.iter()
        .enumerate()
        .map(|(i, v)| {
            let obj = v.as_obj().unwrap();
            let index = obj
                .get("index")
                .and_then(|x| x.as_str())
                .map(String::from)
                .unwrap_or_else(|| i.to_string());
            let context_text = obj
                .get("context_text")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let input = obj
                .get("input")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let expected: Vec<String> = obj
                .get("expected_output")
                .and_then(|x| x.as_arr())
                .map(|a| a.iter().filter_map(|e| e.as_str().map(String::from)).collect())
                .unwrap_or_default();
            let expected_norm = expected.iter().map(|s| normalize_width(s)).collect();
            Item {
                index,
                context_text,
                input,
                expected,
                expected_norm,
            }
        })
        .collect()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let v5_dir = args.get(1).map(String::as_str).unwrap_or("artifacts/v5_g1");
    let v6_path = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("artifacts/v6_ab/v6_lattice.sznn");
    let skk_path = args
        .get(3)
        .map(String::as_str)
        .unwrap_or("artifacts/skk_dicts/merged.utf8.skk");
    let ngram_path = args
        .get(4)
        .map(String::as_str)
        .unwrap_or("artifacts/v5_g1/ngram_120m.szng");
    let dataset_path = args
        .get(5)
        .map(String::as_str)
        .unwrap_or("../suzuri-bench/ajimee_v2/JWTD_v2/v2/dev.json");

    let mut parity_path: Option<String> = None;
    let mut out_dir: Option<String> = None;
    let mut skip_v5 = false;

    let mut i = 6;
    while i < args.len() {
        match args[i].as_str() {
            "--parity" => {
                parity_path = args.get(i + 1).cloned();
                i += 1;
            }
            "--out-dir" => {
                out_dir = args.get(i + 1).cloned();
                i += 1;
            }
            "--skip-v5" => skip_v5 = true,
            _ => {}
        }
        i += 1;
    }

    let t0 = Instant::now();
    let base = Path::new(v5_dir);
    let engine = SuzuriEngine::load(
        base.join("model.sznn"),
        base.join("tokenizer.sztk"),
        Some(base.join("dict.szdc")),
        None::<&Path>,
        EngineConfig::default(),
    )
    .expect("load v5 engine");
    let v6 = SuzuriV6Lattice::load_from_file(v6_path).expect("load v6_lattice.sznn");
    let skk = SkkDictStore::load_utf8(Path::new(skk_path)).expect("load skk");
    let ngram = SurfaceNgram::load_from_file(ngram_path).expect("load ngram");
    let items = load_items(dataset_path);

    println!(
        "[Step B] Loaded v6({:.2} MB) + v5({:.2} MB) + SKK({:.2} MB) + N-gram({:.2} MB) in {:.2}s | VmHWM={:.1} MB",
        v6.estimated_memory_bytes() as f64 / 1048576.0,
        engine.estimated_memory_bytes() as f64 / 1048576.0,
        skk.estimated_memory_bytes() as f64 / 1048576.0,
        ngram.memory_bytes() as f64 / 1048576.0,
        t0.elapsed().as_secs_f64(),
        read_vm_hwm_mb()
    );

    let pol = LatticePolicy::step0b_full_c16();
    let ng_cfg = NgramDecodeConfig::default();
    let tok = &engine.tokenizer;
    let dict_cache = &engine.dict_cache;
    let prune_margin = 16.0f32;

    // 1. Stage 1 (v6 INT8) 全件実行＋内訳計時
    let n = items.len();
    let mut t_prune_ms = Vec::with_capacity(n);
    let mut t_v6_ms = Vec::with_capacity(n);
    let mut t_stage1_ms = Vec::with_capacity(n);
    let mut all_nb: Vec<Vec<(String, f32)>> = Vec::with_capacity(n);
    let mut first8_u: Vec<Vec<f32>> = Vec::new();

    for (idx, it) in items.iter().enumerate() {
        let ts0 = Instant::now();
        let g = build_lattice(&it.input, &skk, dict_cache, &pol);
        let (pg, regrets) = prune_lattice_by_ngram_regret(&g, &ngram, &ng_cfg, prune_margin);
        let ms_prune = ts0.elapsed().as_secs_f64() * 1000.0;

        let ts1 = Instant::now();
        let sg = v6.score_pruned_graph(
            &pg,
            &regrets,
            prune_margin,
            &ngram,
            &ng_cfg,
            tok,
            &it.context_text,
        );
        let nb = v6.k_best_from_scored(&sg, pg.len(), 32, 25_000);
        let ms_v6 = ts1.elapsed().as_secs_f64() * 1000.0;

        if idx < 8 {
            first8_u.push(sg.u_scores.iter().take(10).copied().collect());
        }
        t_prune_ms.push(ms_prune);
        t_v6_ms.push(ms_v6);
        t_stage1_ms.push(ms_prune + ms_v6);
        all_nb.push(nb);
    }

    // PyTorch FP32 <-> Pure-Rust INT8 パリティ照合
    if let Some(ref p_path) = parity_path {
        let raw_p = fs::read_to_string(p_path).expect("read parity json");
        let root_p = JsonParser::new(&raw_p).parse_val().expect("parse parity json");
        let arr_p = root_p.as_arr().unwrap();
        let mut top1_match = 0usize;
        let mut max_du = 0.0f32;
        for (i, v) in arr_p.iter().enumerate() {
            let obj = v.as_obj().unwrap();
            let u_ref: Vec<f32> = obj["u_first10"]
                .as_arr()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let top5_ref = obj["top5"].as_arr().unwrap();
            let top1_ref = top5_ref[0].as_arr().unwrap()[0].as_str().unwrap();
            let top1_rust = all_nb[i].first().map(|x| x.0.as_str()).unwrap_or("");
            if top1_ref == top1_rust {
                top1_match += 1;
            }
            for (a, b) in u_ref.iter().zip(first8_u[i].iter()) {
                max_du = max_du.max((a - b).abs());
            }
        }
        println!(
            "[PARITY PyTorch FP32 <-> Rust INT8] Top-1 match = {}/{} | max|Δu| = {:.4}",
            top1_match,
            arr_p.len(),
            max_du
        );
    }

    // Stage 1 精度 & レイテンシ
    let mut s1_p = t_prune_ms.clone();
    let mut s1_v = t_v6_ms.clone();
    let mut s1_t = t_stage1_ms.clone();
    s1_p.sort_by(|a, b| a.total_cmp(b));
    s1_v.sort_by(|a, b| a.total_cmp(b));
    s1_t.sort_by(|a, b| a.total_cmp(b));

    let mut r1 = 0usize;
    let mut r8 = 0usize;
    let mut r16 = 0usize;
    let mut r32 = 0usize;
    let mut cer1 = 0.0f64;
    for (it, nb) in items.iter().zip(all_nb.iter()) {
        if let Some((s, _)) = nb.first() {
            if it.expected_norm.contains(&normalize_width(s)) {
                r1 += 1;
            }
            cer1 += min_cer_refs(&it.expected, s);
        }
        if nb.iter().take(8).any(|(s, _)| it.expected_norm.contains(&normalize_width(s))) {
            r8 += 1;
        }
        if nb.iter().take(16).any(|(s, _)| it.expected_norm.contains(&normalize_width(s))) {
            r16 += 1;
        }
        if nb.iter().take(32).any(|(s, _)| it.expected_norm.contains(&normalize_width(s))) {
            r32 += 1;
        }
    }
    println!(
        "\n=== Stage 1 Pure-Rust INT8 v6:trans ({}, n={}) ===",
        dataset_path, n
    );
    println!(
        "  Acc@1={:.2}% ({}/{}) | MinCER={:.2}% | R@8={:.2}% R@16={:.2}% R@32={:.2}%",
        100.0 * r1 as f64 / n as f64,
        r1,
        n,
        100.0 * cer1 / n as f64,
        100.0 * r8 as f64 / n as f64,
        100.0 * r16 as f64 / n as f64,
        100.0 * r32 as f64 / n as f64,
    );
    println!(
        "  Latency (1-thread): prune p50={:.2}/p95={:.2}ms | v6+A* p50={:.2}/p95={:.2}ms | TOTAL p50={:.2}/p95={:.2}ms | VmHWM={:.1} MB",
        percentile(&s1_p, 0.50),
        percentile(&s1_p, 0.95),
        percentile(&s1_v, 0.50),
        percentile(&s1_v, 0.95),
        percentile(&s1_t, 0.50),
        percentile(&s1_t, 0.95),
        read_vm_hwm_mb()
    );

    if skip_v5 {
        return;
    }

    // 2. Stage 1 + Stage 2 (v5-G1 Prefix-Trie 融合) 実機1スレッド計時 (K=4, 8, 12, 16)
    let delta_lm = engine.delta_lm.as_ref().expect("v5 DeltaLM");
    println!(
        "\n=== Stage 1 + Stage 2 Pure-Rust (v6 INT8 + v5-G1 INT8 Fusion, w_v6=0.4, w_len=0.2) ==="
    );
    println!(
        "{:<14} | {:>13} | {:>7} | {:>13} | {:>13} | {:>7}",
        "Config", "Acc@1(norm)", "MinCER", "v5 (p50/p95)", "TOT(p50/p95)", "v5_call"
    );
    println!("{}", "-".repeat(86));

    let configs: &[(&str, usize, f32, f32, f32)] = &[
        ("K=4  all", 4, 1e9, 0.4, 0.2),
        ("K=8  all", 8, 1e9, 0.4, 0.2),
        ("K=8  tau=2.0", 8, 2.0, 0.4, 0.2),
        ("K=8  tau=3.0", 8, 3.0, 0.4, 0.2),
        ("K=12 all", 12, 1e9, 0.4, 0.2),
        ("K=12 tau=2.0", 12, 2.0, 0.4, 0.2),
        ("K=16 all", 16, 1e9, 0.4, 0.2),
    ];

    for &(label, k_take, tau, w_v6, w_len) in configs {
        let mut hits = 0usize;
        let mut cer_sum = 0.0f64;
        let mut called = 0usize;
        let mut v5_ms = Vec::with_capacity(n);
        let mut tot_ms = Vec::with_capacity(n);
        let mut hyps = Vec::with_capacity(n);

        for (idx, it) in items.iter().enumerate() {
            let nb = &all_nb[idx];
            let kt = k_take.min(nb.len());
            let margin = if nb.len() >= 2 {
                nb[0].1 - nb[1].1
            } else {
                1e9
            };
            let (hyp, ms2) = if margin < tau && kt >= 2 {
                called += 1;
                let surfs: Vec<&str> = nb[..kt].iter().map(|(s, _)| s.as_str()).collect();
                let priors: Vec<f32> = nb[..kt].iter().map(|(_, c)| *c).collect();
                let mut pcache = DeltaLmPrefixCache::new(&delta_lm.config);
                let t2 = Instant::now();
                let lm_sc = delta_lm.score_candidates(
                    tok,
                    &it.context_text,
                    None,
                    &surfs,
                    &priors,
                    kt,
                    &mut pcache,
                );
                let ms = t2.elapsed().as_secs_f64() * 1000.0;
                let mut best_j = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for j in 0..kt {
                    let tlen = tok.encode(surfs[j], 256).len() as f32;
                    let v = lm_sc[j] + w_v6 * nb[j].1 + w_len * tlen;
                    if v > best_v {
                        best_v = v;
                        best_j = j;
                    }
                }
                (nb[best_j].0.clone(), ms)
            } else {
                (nb.first().map(|x| x.0.clone()).unwrap_or_default(), 0.0)
            };
            if it.expected_norm.contains(&normalize_width(&hyp)) {
                hits += 1;
            }
            cer_sum += min_cer_refs(&it.expected, &hyp);
            v5_ms.push(ms2);
            tot_ms.push(t_stage1_ms[idx] + ms2);
            hyps.push(hyp);
        }

        v5_ms.sort_by(|a, b| a.total_cmp(b));
        tot_ms.sort_by(|a, b| a.total_cmp(b));
        println!(
            "{:<14} | {:>5.2}%({:>3}/{:>3}) | {:>6.2}% | {:>5.1}/{:>6.1}ms | {:>5.1}/{:>6.1}ms | {:>6.1}%",
            label,
            100.0 * hits as f64 / n as f64,
            hits,
            n,
            100.0 * cer_sum / n as f64,
            percentile(&v5_ms, 0.50),
            percentile(&v5_ms, 0.95),
            percentile(&tot_ms, 0.50),
            percentile(&tot_ms, 0.95),
            100.0 * called as f64 / n as f64
        );

        if let Some(ref od) = out_dir {
            let safe = label.replace(' ', "_").replace('=', "");
            write_official_preds(&Path::new(od).join(format!("{safe}.json")), &items, &hyps);
        }
    }
    println!("Final Peak RSS (VmHWM) = {:.1} MB", read_vm_hwm_mb());
}
