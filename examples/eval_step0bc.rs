//! Step 0-B & Step 0-C 統合ベンチマークハーネス（$0・ローカル1スレッド純正計測）。
//!
//! - Step 0-B: 辞書・規則修正（送り仮名・数詞v2・ASCII 26字・2字カタカナ/混在キー・頻度優先c16）を
//!   1段ずつ適用し、Oracle / DAG MinCER / 辺数 / 異表記 R@1・R@10・R@50・R@100 / Oracle MinCER@50 / p50・p95 ms を計測。
//! - Step 0-C: 固定した Cheap N-Best（上位 K 異表記）を既存 `v5-G1` prefix-trie で再採点し、
//!   Acc@1 / MinCER / 条件付き精度 Q / 長さ別 Acc / 1スレッド p50・p95 ms / Peak RSS を計測。
//!
//! 使い方:
//!   SUZURI_INNER_THREADS=1 ./target/release/examples/eval_step0bc \
//!     artifacts/v5_g1 artifacts/skk_dicts/merged.utf8.skk \
//!     ../suzuri-bench/ajimee_v2/JWTD_v2/v2/dev.json \
//!     --ablation --rerank 32 \
//!     --out-cheap ../suzuri-bench/results/step0c_cheap_dev_preds.json \
//!     --out-rerank ../suzuri-bench/results/step0c_v5rerank_dev_preds.json

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use suzuri_nn::SuzuriEngine;
use suzuri_nn::candidate_gen::SkkDictStore;
use suzuri_nn::dict_cache::DictEmbeddingCache;
use suzuri_nn::lattice::{
    CheapCostConfig, LatticePolicy, build_lattice, check_reachable_any, dag_oracle_min_cer,
    k_best_distinct, min_cer_refs, normalize_width,
};
use suzuri_nn::model::delta_lm::DeltaLmPrefixCache;
use suzuri_nn::ngram::{
    NgramDecodeConfig, SurfaceNgram, k_best_distinct_ngram, prune_lattice_by_ngram_regret,
};
use suzuri_nn::types::EngineConfig;

// ---- 軽量 JSON パーサ ----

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
            return Err("unexpected EOF".into());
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
        Err("unterminated str".into())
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

fn write_preds_json(path: &str, preds: &[String]) {
    if let Some(parent) = Path::new(path).parent() {
        let _ = fs::create_dir_all(parent);
    }
    let mut f = fs::File::create(path).expect("create preds json");
    writeln!(f, "[").unwrap();
    for (i, p) in preds.iter().enumerate() {
        let comma = if i + 1 < preds.len() { "," } else { "" };
        writeln!(f, "  {}{}", json_escape(p), comma).unwrap();
    }
    writeln!(f, "]").unwrap();
}

struct Item {
    index: String,
    context_text: String,
    right_context_text: String,
    input: String,
    expected: Vec<String>,
    expected_norm: HashSet<String>,
}

fn len_bucket(len: usize) -> usize {
    match len {
        0..=16 => 0,
        17..=32 => 1,
        33..=64 => 2,
        _ => 3,
    }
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

fn load_items(dataset_path: &str) -> Vec<Item> {
    let raw_json = fs::read_to_string(dataset_path).expect("read dataset");
    let val = JsonParser::new(&raw_json).parse_val().expect("parse json");
    let arr = val.as_arr().expect("root array");
    let mut items = Vec::with_capacity(arr.len());
    for (i, v) in arr.iter().enumerate() {
        let obj = v.as_obj().expect("item obj");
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
        let right_context_text = obj
            .get("right_context_text")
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
            .map(|a| {
                a.iter()
                    .filter_map(|e| e.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        let expected_norm: HashSet<String> = expected.iter().map(|s| normalize_width(s)).collect();
        items.push(Item {
            index,
            context_text,
            right_context_text,
            input,
            expected,
            expected_norm,
        });
    }
    items
}

fn eval_policy_cheap(
    items: &[Item],
    skk: &SkkDictStore,
    dict_cache: &DictEmbeddingCache,
    pol: &LatticePolicy,
    cost_cfg: &CheapCostConfig,
    k_max: usize,
    compute_dag_cer: bool,
) -> (Vec<Vec<(String, f32)>>, Vec<(String, String, String, String)>) {
    let n = items.len();
    let mut hit_oracle = 0usize;
    let mut dag_cer_sum = 0.0f64;
    let mut r1 = 0usize;
    let mut r10 = 0usize;
    let mut r50 = 0usize;
    let mut r100 = 0usize;
    let mut top1_cer_sum = 0.0f64;
    let mut min_cer50_sum = 0.0f64;
    let mut min_cer100_sum = 0.0f64;
    let mut edges_v = Vec::with_capacity(n);
    let mut ms_v = Vec::with_capacity(n);
    let mut all_nbest: Vec<Vec<(String, f32)>> = Vec::with_capacity(n);
    let mut unreachable_samples: Vec<(String, String, String, String)> = Vec::new();

    for it in items {
        let t0 = Instant::now();
        let g = build_lattice(&it.input, skk, dict_cache, pol);
        let kb = k_best_distinct(&g, cost_cfg, k_max, 25_000);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        ms_v.push(ms);
        edges_v.push(g.total_edges() as f64);

        let d_norm = check_reachable_any(&g, &it.expected, true);
        if d_norm.reachable {
            hit_oracle += 1;
        } else {
            unreachable_samples.push((
                it.index.clone(),
                d_norm.missing_reading,
                d_norm.missing_surface,
                it.expected.first().cloned().unwrap_or_default(),
            ));
        }

        if compute_dag_cer {
            let d_raw = check_reachable_any(&g, &it.expected, false);
            if !d_raw.reachable {
                dag_cer_sum += dag_oracle_min_cer(&g, &it.expected);
            }
        }

        let mut best_rank: Option<usize> = None;
        let mut best_cer_50 = f64::INFINITY;
        let mut best_cer_100 = f64::INFINITY;
        for (idx, (surf, _)) in kb.iter().enumerate() {
            if best_rank.is_none() && it.expected_norm.contains(&normalize_width(surf)) {
                best_rank = Some(idx);
            }
            let cer = min_cer_refs(&it.expected, surf);
            if idx == 0 {
                top1_cer_sum += cer;
            }
            if idx < 50 && cer < best_cer_50 {
                best_cer_50 = cer;
            }
            if idx < 100 && cer < best_cer_100 {
                best_cer_100 = cer;
            }
        }
        if kb.is_empty() {
            top1_cer_sum += 1.0;
            best_cer_50 = 1.0;
            best_cer_100 = 1.0;
        }
        if let Some(rk) = best_rank {
            if rk == 0 {
                r1 += 1;
            }
            if rk < 10 {
                r10 += 1;
            }
            if rk < 50 {
                r50 += 1;
            }
            if rk < 100 {
                r100 += 1;
            }
        }
        min_cer50_sum += best_cer_50;
        min_cer100_sum += best_cer_100;
        all_nbest.push(kb);
    }

    edges_v.sort_by(|a, b| a.total_cmp(b));
    ms_v.sort_by(|a, b| a.total_cmp(b));
    let avg_e = edges_v.iter().sum::<f64>() / n as f64;
    let p95_e = percentile(&edges_v, 0.95);
    let p50_ms = percentile(&ms_v, 0.50);
    let p95_ms = percentile(&ms_v, 0.95);

    let dag_str = if compute_dag_cer {
        format!("{:>6.2}%", 100.0 * dag_cer_sum / n as f64)
    } else {
        "   -   ".to_string()
    };

    println!(
        "{:<15} | {:>5.2}%({:>3}) | {} | {:>4.0}/{:>5.0} | {:>5.2}%({:>3}) | {:>5.2}% | {:>5.2}% | {:>5.2}% | {:>5.2}%/{:>5.2}% | {:>4.2}/{:>5.2}ms",
        pol.name,
        100.0 * hit_oracle as f64 / n as f64,
        hit_oracle,
        dag_str,
        avg_e,
        p95_e,
        100.0 * r1 as f64 / n as f64,
        r1,
        100.0 * r10 as f64 / n as f64,
        100.0 * r50 as f64 / n as f64,
        100.0 * r100 as f64 / n as f64,
        100.0 * top1_cer_sum / n as f64,
        100.0 * min_cer50_sum / n as f64,
        p50_ms,
        p95_ms,
    );

    let _ = min_cer100_sum;
    (all_nbest, unreachable_samples)
}

fn eval_policy_ngram(
    items: &[Item],
    skk: &SkkDictStore,
    dict_cache: &DictEmbeddingCache,
    pol: &LatticePolicy,
    ngram: &SurfaceNgram,
    ng_cfg: &NgramDecodeConfig,
    label: &str,
    k_max: usize,
) -> Vec<Vec<(String, f32)>> {
    let n = items.len();
    let mut r1 = 0usize;
    let mut r10 = 0usize;
    let mut r50 = 0usize;
    let mut r100 = 0usize;
    let mut top1_cer_sum = 0.0f64;
    let mut min_cer50_sum = 0.0f64;
    let mut min_cer100_sum = 0.0f64;
    let mut b_hit = [0usize; 4];
    let mut b_tot = [0usize; 4];
    let mut ms_v = Vec::with_capacity(n);
    let mut all_nbest: Vec<Vec<(String, f32)>> = Vec::with_capacity(n);

    for it in items {
        let t0 = Instant::now();
        let g = build_lattice(&it.input, skk, dict_cache, pol);
        let kb = k_best_distinct_ngram(&g, ngram, ng_cfg, k_max, 30_000);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        ms_v.push(ms);

        let b = len_bucket(it.input.chars().count());
        b_tot[b] += 1;

        let mut best_rank: Option<usize> = None;
        let mut best_cer_50 = f64::INFINITY;
        let mut best_cer_100 = f64::INFINITY;
        for (idx, (surf, _)) in kb.iter().enumerate() {
            if best_rank.is_none() && it.expected_norm.contains(&normalize_width(surf)) {
                best_rank = Some(idx);
            }
            let cer = min_cer_refs(&it.expected, surf);
            if idx == 0 {
                top1_cer_sum += cer;
            }
            if idx < 50 && cer < best_cer_50 {
                best_cer_50 = cer;
            }
            if idx < 100 && cer < best_cer_100 {
                best_cer_100 = cer;
            }
        }
        if kb.is_empty() {
            top1_cer_sum += 1.0;
            best_cer_50 = 1.0;
            best_cer_100 = 1.0;
        }
        if let Some(rk) = best_rank {
            if rk == 0 {
                r1 += 1;
                b_hit[b] += 1;
            }
            if rk < 10 {
                r10 += 1;
            }
            if rk < 50 {
                r50 += 1;
            }
            if rk < 100 {
                r100 += 1;
            }
        }
        min_cer50_sum += best_cer_50;
        min_cer100_sum += best_cer_100;
        all_nbest.push(kb);
    }

    ms_v.sort_by(|a, b| a.total_cmp(b));
    let b_str = (0..4)
        .map(|b| {
            if b_tot[b] == 0 {
                "-".to_string()
            } else {
                format!("{:.1}%({}/{})", 100.0 * b_hit[b] as f64 / b_tot[b] as f64, b_hit[b], b_tot[b])
            }
        })
        .collect::<Vec<_>>()
        .join(" | ");

    println!(
        "{:<18} | Top1={:>5.2}%({:>3}/{:>3}) | R@10={:>5.2}% R@50={:>5.2}% R@100={:>5.2}% | CER T1={:>5.2}% O@50={:>4.2}% O@100={:>4.2}% | p50={:>4.2} p95={:>5.2}ms | {}",
        label,
        100.0 * r1 as f64 / n as f64,
        r1,
        n,
        100.0 * r10 as f64 / n as f64,
        100.0 * r50 as f64 / n as f64,
        100.0 * r100 as f64 / n as f64,
        100.0 * top1_cer_sum / n as f64,
        100.0 * min_cer50_sum / n as f64,
        100.0 * min_cer100_sum / n as f64,
        percentile(&ms_v, 0.50),
        percentile(&ms_v, 0.95),
        b_str
    );

    all_nbest
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let art_dir = args.get(1).map(String::as_str).unwrap_or("artifacts/v5_g1");
    let skk_path = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("artifacts/skk_dicts/merged.utf8.skk");
    let dataset_path = args
        .get(3)
        .map(String::as_str)
        .unwrap_or("../suzuri-bench/ajimee_v2/JWTD_v2/v2/dev.json");

    let mut do_ablation = false;
    let mut do_prune_sweep = false;
    let mut rerank_k: usize = 32;
    let mut use_right_ctx = false;
    let mut ngram_path: Option<String> = None;
    let mut out_cheap_path: Option<String> = None;
    let mut out_rerank_path: Option<String> = None;

    let mut i = 4;
    while i < args.len() {
        match args[i].as_str() {
            "--ablation" => do_ablation = true,
            "--prune-sweep" => do_prune_sweep = true,
            "--use-right-ctx" => use_right_ctx = true,
            "--ngram" => {
                ngram_path = args.get(i + 1).cloned();
                i += 1;
            }
            "--rerank" => {
                if let Some(v) = args.get(i + 1) {
                    rerank_k = v.parse().unwrap_or(32);
                    i += 1;
                }
            }
            "--out-cheap" => {
                out_cheap_path = args.get(i + 1).cloned();
                i += 1;
            }
            "--out-rerank" => {
                out_rerank_path = args.get(i + 1).cloned();
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }

    let base = Path::new(art_dir);
    let t0 = Instant::now();
    let engine = SuzuriEngine::load(
        base.join("model.sznn"),
        base.join("tokenizer.sztk"),
        Some(base.join("dict.szdc")),
        None::<&Path>,
        EngineConfig::default(),
    )
    .expect("load SuzuriEngine");
    let skk = SkkDictStore::load_utf8(Path::new(skk_path)).expect("load skk");
    let dict_cache = &engine.dict_cache;
    let items = load_items(dataset_path);
    eprintln!(
        "[Step 0-B/C] Loaded model+SKK({}) + {} items in {:.2}s | VmHWM={:.1} MB",
        skk.total_entries,
        items.len(),
        t0.elapsed().as_secs_f64(),
        read_vm_hwm_mb()
    );

    let cost_cfg = CheapCostConfig::default();

    let mut final_nbest = Vec::new();
    let mut final_unreach = Vec::new();

    if let Some(ref ng_p) = ngram_path {
        let t_ng = Instant::now();
        let ngram = SurfaceNgram::load_from_file(ng_p).expect("load ngram.szng");
        eprintln!(
            "[Step 0-C] Loaded {} ({:.2} MB RAM): {} uni, {} bi in {:.2}s | VmHWM={:.1} MB",
            ng_p,
            ngram.memory_bytes() as f64 / 1048576.0,
            ngram.num_unigrams(),
            ngram.num_bigrams(),
            t_ng.elapsed().as_secs_f64(),
            read_vm_hwm_mb()
        );
        let pol = LatticePolicy::step0b_full_c16();
        if do_prune_sweep {
            let c_bi = NgramDecodeConfig::default();
            println!(
                "\n=== Forward-Backward N-gram Regret Pruning Sweep ({}, n={}) ===",
                dataset_path,
                items.len()
            );
            println!(
                "{:<10} | {:>13} | {:>12} | {:>12}",
                "margin", "Oracle(norm)", "Edges(a/p95)", "Lat(p50/p95)"
            );
            println!("{}", "-".repeat(60));
            for &margin in &[6.0f32, 8.0, 10.0, 12.0, 15.0, 18.0, 22.0, 1e6] {
                let mut hits = 0usize;
                let mut ec = Vec::with_capacity(items.len());
                let mut ms = Vec::with_capacity(items.len());
                for it in &items {
                    let t0 = Instant::now();
                    let g = build_lattice(&it.input, &skk, dict_cache, &pol);
                    let (pg, _) = if margin > 1e5 {
                        (g, Vec::new())
                    } else {
                        prune_lattice_by_ngram_regret(&g, &ngram, &c_bi, margin)
                    };
                    ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                    ec.push(pg.total_edges() as f64);
                    if check_reachable_any(&pg, &it.expected, true).reachable {
                        hits += 1;
                    }
                }
                ec.sort_by(|a, b| a.total_cmp(b));
                ms.sort_by(|a, b| a.total_cmp(b));
                let avg_e = ec.iter().sum::<f64>() / items.len() as f64;
                let lbl = if margin > 1e5 {
                    "unpruned".to_string()
                } else {
                    format!("m={margin:.1}")
                };
                println!(
                    "{:<10} | {:>5.2}%({:>3}/{:>3}) | {:>5.1}/{:>6.0} | {:>4.2}/{:>5.2}ms",
                    lbl,
                    100.0 * hits as f64 / items.len() as f64,
                    hits,
                    items.len(),
                    avg_e,
                    percentile(&ec, 0.95),
                    percentile(&ms, 0.50),
                    percentile(&ms, 0.95)
                );
            }
            return;
        }
        println!(
            "\n=== Step 0-C Surface Unigram -> ConnClass -> Word Bigram N-Best ({}, n={}) ===",
            dataset_path,
            items.len()
        );
        if do_ablation {
            let mut c_uni = NgramDecodeConfig::default();
            c_uni.use_bigram = false;
            c_uni.use_conn_trans = false;
            let _ = eval_policy_ngram(&items, &skk, dict_cache, &pol, &ngram, &c_uni, "1_unigram_only", 100);

            let mut c_conn = NgramDecodeConfig::default();
            c_conn.use_bigram = false;
            c_conn.use_conn_trans = true;
            let _ = eval_policy_ngram(&items, &skk, dict_cache, &pol, &ngram, &c_conn, "2_uni+conn", 100);
        }
        let c_bi = NgramDecodeConfig::default();
        final_nbest = eval_policy_ngram(&items, &skk, dict_cache, &pol, &ngram, &c_bi, "3_uni+conn+bigram", 100);
    } else {
        println!(
            "\n=== Step 0-B Incremental Ablation & Cheap Lazy A* K-Best: {} (n={}) ===",
            dataset_path,
            items.len()
        );
        println!(
            "{:<15} | {:>11} | {:>7} | {:>10} | {:>11} | {:>6} | {:>6} | {:>6} | {:>13} | {:>12}",
            "Policy", "Oracle(nrm)", "DAG-CER", "Edges(a/95)", "Top1(norm)", "R@10", "R@50", "R@100", "CER(T1/O@50)", "Lat(p50/p95)"
        );
        println!("{}", "-".repeat(126));

        let policies = if do_ablation {
            vec![
                LatticePolicy::current_exact_caps(),
                LatticePolicy::step0b_num_v2(),
                LatticePolicy::step0b_ascii(),
                LatticePolicy::step0b_kata_mixed(),
                LatticePolicy::step0b_full_c16(),
            ]
        } else {
            vec![LatticePolicy::step0b_full_c16()]
        };

        for (pi, pol) in policies.iter().enumerate() {
            let is_last = pi + 1 == policies.len();
            let (nb, unr) = eval_policy_cheap(&items, &skk, dict_cache, pol, &cost_cfg, 100, is_last);
            if is_last {
                final_nbest = nb;
                final_unreach = unr;
            }
        }

        if do_ablation {
            let mut no_trans_cfg = CheapCostConfig::default();
            no_trans_cfg.use_conn_trans = false;
            let mut no_trans_pol = LatticePolicy::step0b_full_c16();
            no_trans_pol.name = "s0b_4_notrans";
            let _ = eval_policy_cheap(&items, &skk, dict_cache, &no_trans_pol, &no_trans_cfg, 100, false);
        }

        println!("\n--- Remaining Unreachable under s0b_4_freq_c16 ({}/{}) ---", final_unreach.len(), items.len());
        for (idx, mr, ms, gold) in &final_unreach {
            println!("  [#{idx}] missing: '{mr}' -> '{ms}'   (ref: {gold})");
        }
    }

    if let Some(ref p) = out_cheap_path {
        let cheap_preds: Vec<String> = final_nbest
            .iter()
            .map(|kb| kb.first().map(|x| x.0.clone()).unwrap_or_default())
            .collect();
        write_preds_json(p, &cheap_preds);
        println!("Wrote Cheap Top-1 predictions to {}", p);
    }

    // ---- Step 0-C: 既存 v5-G1 Prefix-Trie 再採点 ----
    if rerank_k > 0 {
        let delta_lm = engine.delta_lm.as_ref().expect("v5-G1 DeltaLM required");
        let tok = &engine.tokenizer;
        let n = items.len();

        let mut lm_scores_all: Vec<Vec<f32>> = Vec::with_capacity(n);
        let mut rr_ms = Vec::with_capacity(n);
        let mut rk_hits = 0usize;

        let t_rr = Instant::now();
        for (idx, it) in items.iter().enumerate() {
            let kb = &final_nbest[idx];
            let k_take = rerank_k.min(kb.len());
            let surfs: Vec<&str> = kb[..k_take].iter().map(|(s, _)| s.as_str()).collect();
            let priors: Vec<f32> = kb[..k_take].iter().map(|(_, c)| -*c).collect();
            if surfs.iter().any(|s| it.expected_norm.contains(&normalize_width(s))) {
                rk_hits += 1;
            }
            let right_opt = if use_right_ctx && !it.right_context_text.is_empty() {
                Some(it.right_context_text.as_str())
            } else {
                None
            };
            let mut pcache = DeltaLmPrefixCache::new(&delta_lm.config);
            let ts = Instant::now();
            let scores = delta_lm.score_candidates(
                tok,
                &it.context_text,
                right_opt,
                &surfs,
                &priors,
                k_take,
                &mut pcache,
            );
            rr_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
            lm_scores_all.push(scores);
        }
        rr_ms.sort_by(|a, b| a.total_cmp(b));

        println!(
            "\n=== Step 0-C: v5-G1 Prefix-Trie Rerank (K={}, right_ctx={}) | Total {:.1}s | p50={:.1}ms p95={:.1}ms | R@K={:.2}% ({}/{}) ===",
            rerank_k,
            use_right_ctx,
            t_rr.elapsed().as_secs_f64(),
            percentile(&rr_ms, 0.50),
            percentile(&rr_ms, 0.95),
            100.0 * rk_hits as f64 / n as f64,
            rk_hits,
            n
        );
        println!(
            "{:<10} | {:>13} | {:>9} | {:>9} | 1-16 / 17-32 / 33-64 / 65+",
            "alpha", "Acc@1(norm)", "Q=Acc/R@K", "MinCER"
        );
        println!("{}", "-".repeat(92));

        let mut best_alpha = 0.0f32;
        let mut best_acc = 0usize;
        let mut best_preds: Vec<String> = Vec::new();

        for &alpha in &[0.0f32, 0.15, 0.30, 0.50, 0.80, 1.20] {
            let mut acc = 0usize;
            let mut cer_sum = 0.0f64;
            let mut b_hit = [0usize; 4];
            let mut b_tot = [0usize; 4];
            let mut preds = Vec::with_capacity(n);

            for (idx, it) in items.iter().enumerate() {
                let kb = &final_nbest[idx];
                let k_take = rerank_k.min(kb.len());
                let lm_sc = &lm_scores_all[idx];
                let mut best_j = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for j in 0..k_take {
                    let v = lm_sc[j] - alpha * kb[j].1;
                    if v > best_v {
                        best_v = v;
                        best_j = j;
                    }
                }
                let pred = kb.get(best_j).map(|x| x.0.clone()).unwrap_or_default();
                let b = len_bucket(it.input.chars().count());
                b_tot[b] += 1;
                if it.expected_norm.contains(&normalize_width(&pred)) {
                    acc += 1;
                    b_hit[b] += 1;
                }
                cer_sum += min_cer_refs(&it.expected, &pred);
                preds.push(pred);
            }

            let q = if rk_hits > 0 {
                100.0 * acc as f64 / rk_hits as f64
            } else {
                0.0
            };
            let b_str = (0..4)
                .map(|b| {
                    if b_tot[b] == 0 {
                        "-".to_string()
                    } else {
                        format!("{:.1}%({}/{})", 100.0 * b_hit[b] as f64 / b_tot[b] as f64, b_hit[b], b_tot[b])
                    }
                })
                .collect::<Vec<_>>()
                .join(" | ");

            println!(
                "alpha={:<4.2} | {:>5.2}%({:>3}/{:>3}) | {:>8.2}% | {:>8.3}% | {}",
                alpha,
                100.0 * acc as f64 / n as f64,
                acc,
                n,
                q,
                100.0 * cer_sum / n as f64,
                b_str
            );

            if acc > best_acc {
                best_acc = acc;
                best_alpha = alpha;
                best_preds = preds;
            }
        }

        if let Some(ref p) = out_rerank_path {
            write_preds_json(p, &best_preds);
            println!("Wrote best v5-G1 rerank (alpha={:.2}) predictions to {}", best_alpha, p);
        }
    }

    println!("Peak RSS (VmHWM) = {:.1} MB", read_vm_hwm_mb());
}
