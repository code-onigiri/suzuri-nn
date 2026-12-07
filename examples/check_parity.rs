//! PyTorch FP32 (`parity_ref.json`) と Rust INT8 (`SuzuriEngine`) の推論パリティ自動検証ツール。
//!
//! 使い方:
//!   cargo run --release --example check_parity -- artifacts/smoke_v3

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;

use suzuri_nn::types::{
    Candidate, CandidateKind, CandidateSource, ContextInput, EngineConfig,
};
use suzuri_nn::SuzuriEngine;

#[derive(Debug)]
enum JsonVal {
    Null,
    Bool(bool),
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
            JsonVal::Num(x) => Some(*x),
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
        while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t') {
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
                Ok(JsonVal::Bool(true))
            }
            b'f' => {
                self.pos += 5;
                Ok(JsonVal::Bool(false))
            }
            b'n' => {
                self.pos += 4;
                Ok(JsonVal::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("unexpected byte {} at {}", c as char, self.pos)),
        }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        self.pos += 1; // skip '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                            .map_err(|e| e.to_string())?;
                        let code = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                        self.pos += 4;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    _ => out.push(esc as char),
                }
            } else {
                let s = std::str::from_utf8(&self.bytes[self.pos..]).map_err(|e| e.to_string())?;
                let ch = s.chars().next().ok_or("eof in str")?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated string".into())
    }
    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        while self.pos < self.bytes.len()
            && matches!(
                self.bytes[self.pos],
                b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E'
            )
        {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())?;
        let x: f64 = s.parse().map_err(|e| format!("bad num '{s}': {e}"))?;
        Ok(JsonVal::Num(x))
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
            }
        }
    }
}

fn kind_from_u32(k: u32) -> CandidateKind {
    match k {
        1 => CandidateKind::SingleKanji,
        2 => CandidateKind::OkuriAri,
        3 => CandidateKind::ProperNoun,
        4 => CandidateKind::AutoMemory,
        _ => CandidateKind::Word,
    }
}

fn main() {
    let dir = env::args()
        .nth(1)
        .unwrap_or_else(|| "artifacts/smoke_v3".to_string());
    let base = Path::new(&dir);
    let model_path = base.join("model.sznn");
    let tok_path = base.join("tokenizer.sztk");
    let cache_path = base.join("dict.szdc");
    let parity_path = base.join("parity_ref.json");

    let mut cfg = EngineConfig::default();
    cfg.enable_stage2 = true;
    cfg.inject_memory_candidates = false;

    let mut engine = SuzuriEngine::load(
        &model_path,
        &tok_path,
        Some(&cache_path),
        None::<&Path>,
        cfg,
    )
    .expect("load v3 engine");

    let raw = fs::read_to_string(&parity_path).expect("read parity_ref.json");
    let root = JsonParser::new(&raw).parse_val().expect("parse parity_ref.json");
    let cases = root.as_arr().expect("root array");

    let mut max_s1_diff = 0.0f32;
    let mut max_d2_diff = 0.0f32;
    let mut max_tot_diff = 0.0f32;
    let mut top1_matches = 0usize;

    for case in cases {
        let obj = case.as_obj().expect("case obj");
        let name = obj["name"].as_str().unwrap_or("?");
        let left = obj["local_left"].as_str().unwrap_or("");
        let right = obj["local_right"].as_str().unwrap_or("");
        let reading = obj["reading"].as_str().unwrap_or("");
        let g_owned: Vec<String> = obj["global_chunks"]
            .as_arr()
            .unwrap_or(&[])
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect();
        let g_refs: Vec<&str> = g_owned.iter().map(|s| s.as_str()).collect();

        let cand_objs = obj["candidates"].as_arr().expect("candidates arr");
        struct OwnedCand {
            surface: String,
            okuri: Option<String>,
            kind: CandidateKind,
            annotation: Option<String>,
            rank_prior: f32,
            freq_prior: f32,
            py_s1: f32,
            py_d2: f32,
            py_final: f32,
        }
        let mut owned = Vec::with_capacity(cand_objs.len());
        for co in cand_objs {
            let m = co.as_obj().expect("cand obj");
            owned.push(OwnedCand {
                surface: m["surface"].as_str().unwrap_or("").to_string(),
                okuri: m.get("okuri").and_then(|v| v.as_str()).map(|s| s.to_string()),
                kind: kind_from_u32(m["kind"].as_f64().unwrap_or(0.0) as u32),
                annotation: m.get("annotation").and_then(|v| v.as_str()).map(|s| s.to_string()),
                rank_prior: m["rank_prior"].as_f64().unwrap_or(0.0) as f32,
                freq_prior: m["freq_prior"].as_f64().unwrap_or(0.0) as f32,
                py_s1: m["py_stage1"].as_f64().unwrap_or(0.0) as f32,
                py_d2: m["py_stage2_delta"].as_f64().unwrap_or(0.0) as f32,
                py_final: m["py_final"].as_f64().unwrap_or(0.0) as f32,
            });
        }

        let cands: Vec<Candidate<'_>> = owned
            .iter()
            .map(|c| Candidate {
                surface: &c.surface,
                okuri: c.okuri.as_deref(),
                reading: Some(reading),
                annotation: c.annotation.as_deref(),
                prior_score: c.rank_prior,
                freq_prior: Some(c.freq_prior),
                source: CandidateSource::External,
                kind: c.kind,
            })
            .collect();

        engine.reset_local_context();
        let ctx = ContextInput {
            local_left: if left.is_empty() { None } else { Some(left) },
            local_right: if right.is_empty() { None } else { Some(right) },
            global_chunks: &g_refs,
            query_reading: reading,
        };
        let scored = engine.rerank(&ctx, &cands, 0);

        let py_top1 = owned
            .iter()
            .max_by(|a, b| a.py_final.total_cmp(&b.py_final))
            .map(|c| c.surface.as_str())
            .unwrap_or("");
        let rs_top1 = scored.first().map(|c| c.surface.as_str()).unwrap_or("");
        if py_top1 == rs_top1 {
            top1_matches += 1;
        }

        let mut case_s1 = 0.0f32;
        let mut case_d2 = 0.0f32;
        let mut case_tot = 0.0f32;
        for sc in &scored {
            if let Some(oc) = owned.iter().find(|o| o.surface == sc.surface) {
                case_s1 = case_s1.max((sc.stage1_score - oc.py_s1).abs());
                case_d2 = case_d2.max((sc.stage2_delta - oc.py_d2).abs());
                case_tot = case_tot.max((sc.total_score - oc.py_final).abs());
            }
        }
        max_s1_diff = max_s1_diff.max(case_s1);
        max_d2_diff = max_d2_diff.max(case_d2);
        max_tot_diff = max_tot_diff.max(case_tot);

        println!(
            "  [{:<17}] py_top1={} rs_top1={} | max|Δs1|={:.4} max|Δs2|={:.4} max|Δtotal|={:.4}",
            name, py_top1, rs_top1, case_s1, case_d2, case_tot
        );
    }

    println!(
        "\nParity summary: top1_match={}/{}, max|Δs1|={:.4}, max|Δs2|={:.4}, max|Δtotal|={:.4}",
        top1_matches,
        cases.len(),
        max_s1_diff,
        max_d2_diff,
        max_tot_diff
    );
    // INT8 量子化誤差を含め、バグがないこと（大幅乖離なし）を検証
    assert!(
        max_tot_diff < 0.60,
        "PyTorch vs Rust INT8 divergence too large: {max_tot_diff:.4}"
    );
}
