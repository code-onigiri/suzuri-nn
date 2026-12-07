//! Step 0-A: Pure-Rust ラティス Oracle DP ＆ 欠落段ウォーターフォール診断ハーネス（$0・ローカル1スレッド計測）。
//!
//! 使い方:
//!   cargo run --release --example eval_lattice_oracle -- \
//!     artifacts/v5_g1/dict.szdc \
//!     artifacts/skk_dicts/merged.utf8.skk \
//!     ../suzuri-bench/ajimee_v2/JWTD_v2/v2/dev.json \
//!     ../suzuri-bench/results/step0a_oracle_dev.tsv

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use suzuri_nn::candidate_gen::SkkDictStore;
use suzuri_nn::dict_cache::DictEmbeddingCache;
use suzuri_nn::lattice::{
    LatticePolicy, build_lattice, check_reachable_any, dag_oracle_min_cer,
};

// ---- 軽量 JSON パーサ（eval_ajimee_v2.rs 互換） ----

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

struct Item {
    index: String,
    input: String,
    expected: Vec<String>,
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

fn main() {
    let args: Vec<String> = env::args().collect();
    let dict_cache_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("artifacts/v5_g1/dict.szdc");
    let skk_path = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("artifacts/skk_dicts/merged.utf8.skk");
    let dataset_path = args
        .get(3)
        .map(String::as_str)
        .unwrap_or("../suzuri-bench/ajimee_v2/JWTD_v2/v2/dev.json");
    let out_tsv_path = args
        .get(4)
        .map(String::as_str)
        .unwrap_or("../suzuri-bench/results/step0a_oracle_dev.tsv");

    let t0 = Instant::now();
    let dict_cache = DictEmbeddingCache::load_from_file(Path::new(dict_cache_path)).expect("load dict.szdc");
    let skk = SkkDictStore::load_utf8(Path::new(skk_path)).expect("load skk");
    eprintln!(
        "[Step 0-A] Loaded SKK={} entries, dict_cache={} freqs in {:.2}s | VmHWM={:.1} MB",
        skk.total_entries,
        dict_cache.freq_len(),
        t0.elapsed().as_secs_f64(),
        read_vm_hwm_mb()
    );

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
        items.push(Item {
            index,
            input,
            expected,
        });
    }

    let policies = vec![
        LatticePolicy::full_rules_unlimited(),
        LatticePolicy::dict_copy_unlimited(),
        LatticePolicy::current_rules_unlimited(),
        LatticePolicy::current_len10_only(),
        LatticePolicy::current_len10_cap32(),
        LatticePolicy::current_exact_caps(),
    ];
    let np = policies.len();
    let n_items = items.len();

    let mut hit_norm = vec![0usize; np];
    let mut hit_raw = vec![0usize; np];
    let mut bucket_hit = vec![[0usize; 4]; np];
    let mut bucket_tot = [0usize; 4];
    let mut cer_sum = vec![0.0f64; np];
    let mut edge_counts: Vec<Vec<f64>> = vec![Vec::with_capacity(n_items); np];
    let mut build_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(n_items); np];

    let mut stage_counts: HashMap<&'static str, usize> = HashMap::new();
    let mut samples_by_stage: HashMap<&'static str, Vec<(String, String, String, String)>> =
        HashMap::new();

    if let Some(parent) = Path::new(out_tsv_path).parent() {
        let _ = fs::create_dir_all(parent);
    }
    let mut tsv = fs::File::create(out_tsv_path).expect("create tsv");
    writeln!(
        tsv,
        "index\tlen\trefs\treach_full\treach_dict_copy\treach_curr_unlim\treach_len10\treach_cap32\treach_cap8\tfirst_loss_stage\tdag_cer_full\tdag_cer_cap8\tmissing_reading\tmissing_surface"
    )
    .unwrap();

    for it in &items {
        let in_len = it.input.chars().count();
        let b = len_bucket(in_len);
        bucket_tot[b] += 1;

        let mut row_reach_norm = vec![false; np];
        let mut row_diag = Vec::with_capacity(np);
        let mut row_cer = vec![0.0f64; np];

        for (pi, pol) in policies.iter().enumerate() {
            let tb = Instant::now();
            let g = build_lattice(&it.input, &skk, &dict_cache, pol);
            let ms = tb.elapsed().as_secs_f64() * 1000.0;
            build_ms[pi].push(ms);
            edge_counts[pi].push(g.total_edges() as f64);

            let d_norm = check_reachable_any(&g, &it.expected, true);
            let d_raw = check_reachable_any(&g, &it.expected, false);
            if d_norm.reachable {
                hit_norm[pi] += 1;
                bucket_hit[pi][b] += 1;
            }
            if d_raw.reachable {
                hit_raw[pi] += 1;
            }
            row_reach_norm[pi] = d_norm.reachable;

            // 全ポリシーの正確な DAG Oracle MinCER（生文字列）を計算
            let cer = if d_raw.reachable {
                0.0
            } else {
                dag_oracle_min_cer(&g, &it.expected)
            };
            cer_sum[pi] += cer;
            row_cer[pi] = cer;
            row_diag.push(d_norm);
        }

        // 最初に落とした段を分類
        // pi: 0=full, 1=dict_copy, 2=curr_unlim, 3=len10, 4=cap32, 5=cap8
        let (stage, diag_idx): (&'static str, usize) = if row_reach_norm[5] {
            ("reachable_in_curr_cap8", 5)
        } else if row_reach_norm[4] {
            ("lost_by_cap8", 5)
        } else if row_reach_norm[3] {
            ("lost_by_cap32", 4)
        } else if row_reach_norm[2] {
            ("lost_by_len10", 3)
        } else if row_reach_norm[0] {
            ("lost_by_kata_or_mixed", 2)
        } else {
            ("unreachable_even_full", 0)
        };

        *stage_counts.entry(stage).or_insert(0) += 1;
        let d = &row_diag[diag_idx];
        if stage != "reachable_in_curr_cap8" {
            samples_by_stage.entry(stage).or_default().push((
                it.index.clone(),
                d.missing_reading.clone(),
                d.missing_surface.clone(),
                it.expected.first().cloned().unwrap_or_default(),
            ));
        }

        let refs_joined = it.expected.join(" | ").replace('\t', " ");
        writeln!(
            tsv,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.5}\t{:.5}\t{}\t{}",
            it.index,
            in_len,
            refs_joined,
            u8::from(row_reach_norm[0]),
            u8::from(row_reach_norm[1]),
            u8::from(row_reach_norm[2]),
            u8::from(row_reach_norm[3]),
            u8::from(row_reach_norm[4]),
            u8::from(row_reach_norm[5]),
            stage,
            row_cer[0],
            row_cer[5],
            d.missing_reading.replace('\t', " "),
            d.missing_surface.replace('\t', " "),
        )
        .unwrap();
    }

    println!("\n=== Step 0-A Lattice Oracle Summary: {} (n={}) ===", dataset_path, n_items);
    println!(
        "{:<18} | {:>13} | {:>13} | {:>9} | {:>12} | {:>11} | 1-16 / 17-32 / 33-64 / 65+",
        "Policy", "Oracle(norm)", "Oracle(raw)", "DAGMinCER", "Edges(av/95)", "Build(ms95)"
    );
    println!("{}", "-".repeat(118));
    for (pi, pol) in policies.iter().enumerate() {
        let mut ec = edge_counts[pi].clone();
        ec.sort_by(|a, b| a.total_cmp(b));
        let avg_e = ec.iter().sum::<f64>() / n_items as f64;
        let p95_e = percentile(&ec, 0.95);

        let mut bm = build_ms[pi].clone();
        bm.sort_by(|a, b| a.total_cmp(b));
        let avg_ms = bm.iter().sum::<f64>() / n_items as f64;
        let p95_ms = percentile(&bm, 0.95);

        let b_str = (0..4)
            .map(|b| {
                if bucket_tot[b] == 0 {
                    "-".to_string()
                } else {
                    format!(
                        "{:.1}%({}/{})",
                        100.0 * bucket_hit[pi][b] as f64 / bucket_tot[b] as f64,
                        bucket_hit[pi][b],
                        bucket_tot[b]
                    )
                }
            })
            .collect::<Vec<_>>()
            .join(" | ");

        println!(
            "{:<18} | {:>5.2}%({:>3}/{:>3}) | {:>5.2}%({:>3}/{:>3}) | {:>8.3}% | {:>5.0}/{:>6.0} | {:>4.2}/{:>5.2} | {}",
            pol.name,
            100.0 * hit_norm[pi] as f64 / n_items as f64,
            hit_norm[pi],
            n_items,
            100.0 * hit_raw[pi] as f64 / n_items as f64,
            hit_raw[pi],
            n_items,
            100.0 * cer_sum[pi] / n_items as f64,
            avg_e,
            p95_e,
            avg_ms,
            p95_ms,
            b_str
        );
    }

    println!("\n--- First-Loss Stage Waterfall (norm_width) ---");
    for stage in [
        "reachable_in_curr_cap8",
        "lost_by_cap8",
        "lost_by_cap32",
        "lost_by_len10",
        "lost_by_kata_or_mixed",
        "unreachable_even_full",
    ] {
        let cnt = *stage_counts.get(stage).unwrap_or(&0);
        println!(
            "  {:<24}: {:>3} / {:>3} ({:>5.2}%)",
            stage,
            cnt,
            n_items,
            100.0 * cnt as f64 / n_items as f64
        );
        if let Some(samples) = samples_by_stage.get(stage) {
            for (idx, mr, ms, gold) in samples.iter().take(15) {
                println!(
                    "      [#{idx}] missing: '{mr}' -> '{ms}'   (ref: {gold})"
                );
            }
            if samples.len() > 15 {
                println!("      ... (+{} more in {})", samples.len() - 15, out_tsv_path);
            }
        }
    }
    println!(
        "\nSaved full per-item table to {} | Peak RSS (VmHWM) = {:.1} MB",
        out_tsv_path,
        read_vm_hwm_mb()
    );
}
