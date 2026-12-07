//! 公式 `AJIMEE-Bench v2` (`nyanko3141592/AJIMEE-Bench`) ベタ打ち連文節かな漢字変換評価ハーネス。
//!
//! 外部クレート 0・スレッド共有ゼロコピー (`&SuzuriDeltaLm`, `&SkkDictStore`) で
//! 8 並列デコードし、公式 `scripts/run_eval.py` 互換の予測 JSON を出力する。
//!
//! 使い方:
//!   SUZURI_INNER_THREADS=1 cargo run --release --example eval_ajimee_v2 -- \
//!     artifacts/v5_g1 artifacts/skk_dicts/merged.utf8.skk \
//!     ../suzuri-bench/ajimee_v2/JWTD_v2/v2/dev.json \
//!     ../suzuri-bench/results/v5_g1_ajimee_v2_dev_preds.json [--no-context] [--beam 6]

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use suzuri_nn::candidate_gen::SkkDictStore;
use suzuri_nn::decoder::{DecodeConfig, decode_sentence_delta_lm};
use suzuri_nn::types::EngineConfig;
use suzuri_nn::SuzuriEngine;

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
                    && !matches!(self.bytes[self.pos], b',' | b']' | b'}' | b' ' | b'\n' | b'\r' | b'\t')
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

struct Item {
    index: String,
    context_text: String,
    input: String,
    expected: Vec<String>,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let art_dir = args.get(1).map(String::as_str).unwrap_or("artifacts/v5_g1");
    let dict_path = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("artifacts/skk_dicts/merged.utf8.skk");
    let items_path = args
        .get(3)
        .map(String::as_str)
        .unwrap_or("../suzuri-bench/ajimee_v2/JWTD_v2/v2/dev.json");
    let out_preds = args
        .get(4)
        .map(String::as_str)
        .unwrap_or("../suzuri-bench/results/v5_g1_preds.json");

    let no_context = args.iter().any(|a| a == "--no-context");
    let beam_width: usize = args
        .windows(2)
        .find(|w| w[0] == "--beam")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(6);

    let base = Path::new(art_dir);
    let t_load = Instant::now();
    let engine = SuzuriEngine::load(
        base.join("model.sznn"),
        base.join("tokenizer.sztk"),
        Some(base.join("dict.szdc")),
        None::<&Path>,
        EngineConfig::default(),
    )
    .expect("load suzuri-nn v5 engine");
    let dlm = engine.delta_lm.as_ref().expect("requires v5 SZNN0005 model");
    let skk = SkkDictStore::load_utf8(Path::new(dict_path)).expect("load SKK dict");
    println!(
        "Loaded {} + {} ({} entries) in {:.1} ms (engine mem: {:.2} MB, beam={}, no_context={})",
        art_dir,
        dict_path,
        skk.total_entries,
        t_load.elapsed().as_secs_f64() * 1000.0,
        engine.estimated_memory_bytes() as f64 / (1024.0 * 1024.0),
        beam_width,
        no_context
    );

    let raw = fs::read_to_string(items_path).expect("read AJIMEE items json");
    let root = JsonParser::new(&raw).parse_val().expect("parse json");
    let arr = root.as_arr().expect("root array");
    let mut items: Vec<Item> = Vec::with_capacity(arr.len());
    for row in arr {
        let obj = row.as_obj().expect("item obj");
        let index = obj
            .get("index")
            .and_then(|v| v.as_str())
            .unwrap_or("?")
            .to_string();
        let context_text = if no_context {
            String::new()
        } else {
            obj.get("context_text")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string()
        };
        let input = obj
            .get("input")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let expected = obj
            .get("expected_output")
            .and_then(|v| v.as_arr())
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        items.push(Item {
            index,
            context_text,
            input,
            expected,
        });
    }

    let n = items.len();
    let cfg = DecodeConfig {
        beam_width,
        ..DecodeConfig::default()
    };

    let n_workers = std::thread::available_parallelism()
        .map(|p| p.get().min(8))
        .unwrap_or(4);
    let next_idx = AtomicUsize::new(0);
    let done_cnt = AtomicUsize::new(0);
    let t_start = Instant::now();

    let mut hyps: Vec<(String, f64)> = vec![(String::new(), 0.0); n];
    let hyps_slots: Vec<std::sync::Mutex<(String, f64)>> =
        (0..n).map(|_| std::sync::Mutex::new((String::new(), 0.0))).collect();

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            let next_idx = &next_idx;
            let done_cnt = &done_cnt;
            let items = &items;
            let hyps_slots = &hyps_slots;
            let skk = &skk;
            let dlm = dlm;
            let tok = &engine.tokenizer;
            let dcache = &engine.dict_cache;
            let cfg = &cfg;
            s.spawn(move || {
                loop {
                    let i = next_idx.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let it = &items[i];
                    let t0 = Instant::now();
                    let (hyp, _sc) = decode_sentence_delta_lm(
                        dlm,
                        tok,
                        skk,
                        dcache,
                        &it.context_text,
                        &it.input,
                        cfg,
                    );
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    *hyps_slots[i].lock().unwrap() = (hyp, ms);
                    let d = done_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                    if d % 50 == 0 || d == n {
                        eprintln!(
                            "  ... decoded {d}/{n} items ({:.1}s wall)",
                            t_start.elapsed().as_secs_f64()
                        );
                    }
                }
            });
        }
    });

    for (i, slot) in hyps_slots.into_iter().enumerate() {
        hyps[i] = slot.into_inner().unwrap();
    }

    let mut exact = 0usize;
    let mut total_ms = 0.0f64;
    let mut total_chars = 0usize;
    let mut json_rows = Vec::with_capacity(n);
    let mut sample_misses = Vec::new();
    for (it, (hyp, ms)) in items.iter().zip(hyps.iter()) {
        total_ms += *ms;
        total_chars += it.input.chars().count();
        let hit = it.expected.iter().any(|e| e == hyp);
        if hit {
            exact += 1;
        } else if sample_misses.len() < 15 {
            sample_misses.push((
                it.index.as_str(),
                it.input.as_str(),
                it.expected.first().map(|s| s.as_str()).unwrap_or(""),
                hyp.as_str(),
            ));
        }
        json_rows.push(format!(
            "  {{\"index\": {}, \"hypothesis\": {}}}",
            json_escape(&it.index),
            json_escape(hyp)
        ));
    }

    if let Some(parent) = Path::new(out_preds).parent() {
        let _ = fs::create_dir_all(parent);
    }
    let body = format!("[\n{}\n]\n", json_rows.join(",\n"));
    fs::write(out_preds, body).expect("write predictions json");

    let wall_s = t_start.elapsed().as_secs_f64();
    println!(
        "\nDecoded {} items in {:.1}s wall ({} threads) | Raw Exact@1 = {}/{} ({:.2}%) | avg = {:.1} ms/item ({:.1} ms/char)",
        n,
        wall_s,
        n_workers,
        exact,
        n,
        exact as f64 * 100.0 / n.max(1) as f64,
        total_ms / n.max(1) as f64,
        total_ms / total_chars.max(1) as f64
    );
    println!("Wrote predictions -> {}", out_preds);
    println!("\nSample misses (first {}):", sample_misses.len());
    for (idx, inp, exp, hyp) in sample_misses {
        println!("  [{idx}] in={inp}");
        println!("       exp={exp}");
        println!("       hyp={hyp}");
    }
}
