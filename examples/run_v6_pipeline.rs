//! `suzuri-nn` v6 出荷パイプライン (`SuzuriV6Pipeline` + `SuzuriV6Config::default()`) 評価バイナリ。
//!
//! 使い方:
//!   SUZURI_INNER_THREADS=1 ./target/release/examples/run_v6_pipeline \
//!     ../suzuri-bench/ajimee_v2/JWTD_v2/v2/dev.json \
//!     ../suzuri-bench/results/v6_ship_dev_preds.json

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::Write;
use std::time::Instant;

use suzuri_nn::v6::{SuzuriV6Config, SuzuriV6Pipeline};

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
                        let hex =
                            std::str::from_utf8(&self.bytes[self.pos + 1..self.pos + 5]).unwrap();
                        let code = u32::from_str_radix(hex, 16).unwrap_or(0);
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
            if self.bytes[self.pos] == b']' {
                self.pos += 1;
                return Ok(JsonVal::Arr(arr));
            }
            arr.push(self.parse_val()?);
            self.skip_ws();
            if self.bytes[self.pos] == b',' {
                self.pos += 1;
            } else {
                self.pos += 1;
                return Ok(JsonVal::Arr(arr));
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
            self.pos += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            self.skip_ws();
            if self.bytes[self.pos] == b',' {
                self.pos += 1;
            } else {
                self.pos += 1;
                return Ok(JsonVal::Obj(map));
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

fn read_vm_hwm_mb() -> f64 {
    if let Ok(s) = fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb: f64 = rest
                    .split_whitespace()
                    .next()
                    .and_then(|x| x.parse().ok())
                    .unwrap_or(0.0);
                return kb / 1024.0;
            }
        }
    }
    0.0
}

fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let idx = ((v.len() as f64 - 1.0) * p)
        .round()
        .clamp(0.0, (v.len() - 1) as f64) as usize;
    v[idx]
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let dataset_path = args
        .get(1)
        .map(String::as_str)
        .expect("usage: run_v6_pipeline <dataset.json> <out_preds.json> [--lattice ...] [--lm ...] [--skk ...] [--ngram ...] [--k N] [--w-v6 F] [--w-len F] [--lse N]");
    let out_path = args
        .get(2)
        .map(String::as_str)
        .expect("usage: run_v6_pipeline <dataset.json> <out_preds.json>");

    let mut lattice_path = "artifacts/v6_ab/v6_lattice.sznn".to_string();
    let mut lm_path = "artifacts/v6_clm_g2/v6_clm_g2.sznn".to_string();
    let mut skk_path = "artifacts/skk_dicts/merged.utf8.skk".to_string();
    let mut ngram_path = "artifacts/v5_g1/ngram_120m.szng".to_string();
    let mut cfg = SuzuriV6Config::default();

    let mut ai = 3;
    while ai < args.len() {
        match args[ai].as_str() {
            "--lattice" if ai + 1 < args.len() => { lattice_path = args[ai + 1].clone(); ai += 2; }
            "--lm" if ai + 1 < args.len() => { lm_path = args[ai + 1].clone(); ai += 2; }
            "--skk" if ai + 1 < args.len() => { skk_path = args[ai + 1].clone(); ai += 2; }
            "--ngram" if ai + 1 < args.len() => { ngram_path = args[ai + 1].clone(); ai += 2; }
            "--k" if ai + 1 < args.len() => { cfg.k_rerank = args[ai + 1].parse().unwrap_or(cfg.k_rerank); ai += 2; }
            "--w-v6" if ai + 1 < args.len() => { cfg.w_v6 = args[ai + 1].parse().unwrap_or(cfg.w_v6); ai += 2; }
            "--w-len" if ai + 1 < args.len() => { cfg.w_len = args[ai + 1].parse().unwrap_or(cfg.w_len); ai += 2; }
            "--lse" if ai + 1 < args.len() => {
                let v: usize = args[ai + 1].parse().unwrap_or(4096);
                cfg.lse_rows = if v == 0 { None } else { Some(v) };
                ai += 2;
            }
            _ => { ai += 1; }
        }
    }

    let t0 = Instant::now();
    let mut pipe = SuzuriV6Pipeline::load_from_paths(
        "artifacts/v5_g1/tokenizer.sztk",
        "artifacts/v5_g1/dict.szdc",
        &lattice_path,
        &lm_path,
        &skk_path,
        &ngram_path,
        cfg.clone(),
    )
    .expect("load SuzuriV6Pipeline");

    println!(
        "[SuzuriV6Pipeline] Loaded in {:.2}s | cfg={:?} | est={:.2}MB | VmHWM={:.1}MB | SUZURI_INNER_THREADS={}",
        t0.elapsed().as_secs_f64(),
        cfg,
        pipe.estimated_memory_bytes() as f64 / 1_048_576.0,
        read_vm_hwm_mb(),
        env::var("SUZURI_INNER_THREADS").unwrap_or_else(|_| "auto".into()),
    );

    let raw = fs::read_to_string(dataset_path).expect("read dataset");
    let val = JsonParser::new(&raw).parse_val().expect("parse dataset");
    let arr = val.as_arr().unwrap();

    let mut cold_ms = Vec::with_capacity(arr.len());
    let mut warm_ms = Vec::with_capacity(arr.len());
    let mut cold_warm_mismatch = 0usize;
    let mut preds: Vec<(String, String)> = Vec::with_capacity(arr.len());

    for (i, item) in arr.iter().enumerate() {
        let obj = item.as_obj().unwrap();
        let index = obj
            .get("index")
            .and_then(|x| x.as_str())
            .map(String::from)
            .unwrap_or_else(|| format!("{i}"));
        let ctx = obj
            .get("context_text")
            .and_then(|x| x.as_str())
            .unwrap_or("");
        let inp = obj.get("input").and_then(|x| x.as_str()).unwrap_or("");

        // Cold timing (fresh cleared context)
        pipe.clear_context();
        let tc = Instant::now();
        let hyp_cold = pipe.convert(ctx, inp);
        cold_ms.push(tc.elapsed().as_secs_f64() * 1000.0);

        // Warm timing (left context pre-warmed as in live IME commit flow)
        pipe.clear_context();
        if !ctx.is_empty() {
            pipe.warm_left_context(ctx);
        }
        let tw = Instant::now();
        let hyp_warm = pipe.convert(ctx, inp);
        warm_ms.push(tw.elapsed().as_secs_f64() * 1000.0);

        if hyp_cold != hyp_warm {
            cold_warm_mismatch += 1;
        }
        preds.push((index, hyp_cold));
    }

    if let Some(parent) = std::path::Path::new(out_path).parent() {
        fs::create_dir_all(parent).ok();
    }
    let mut f = fs::File::create(out_path).expect("create out_path");
    writeln!(f, "[").unwrap();
    for (i, (idx, hyp)) in preds.iter().enumerate() {
        let comma = if i + 1 == preds.len() { "" } else { "," };
        writeln!(
            f,
            "  {{\"index\": {}, \"hypothesis\": {}}}{comma}",
            json_escape(idx),
            json_escape(hyp)
        )
        .unwrap();
    }
    writeln!(f, "]").unwrap();

    let mut c_s = cold_ms.clone();
    let mut w_s = warm_ms.clone();
    println!(
        "[SuzuriV6Pipeline] n={} | Cold p50={:.2}ms / p95={:.2}ms | Warm p50={:.2}ms / p95={:.2}ms | cold==warm mismatches={} | Final VmHWM={:.1}MB",
        arr.len(),
        percentile(&mut c_s, 0.50),
        percentile(&mut c_s, 0.95),
        percentile(&mut w_s, 0.50),
        percentile(&mut w_s, 0.95),
        cold_warm_mismatch,
        read_vm_hwm_mb(),
    );
}
