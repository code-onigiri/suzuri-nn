//! AJIMEE-Bench (`azooKey/AJIMEE-Bench` / JWTD_v2) Semi-SKK 文脈リランク評価ハーネス。
//!
//! 公式 `utils.py` と同一の `MinCER`（文字単位 Levenshtein 距離 / 正解長）および `Accuracy@1`、
//! さらに語単位のリランク `Top-1 / Top-3 / MRR`（文脈あり 100 問 / 文脈なし 100 問 / 全体 200 問）を
//! 1) Prior のみ / 2) Stage 1 のみ / 3) Stage 1 + Stage 2 (Full) の 3 条件で並列計測する。
//!
//! 使い方:
//!   cargo run --release --example eval_ajimee -- artifacts/v3 artifacts/skk_dicts/merged.utf8.skk artifacts/ajimee_bench/JWTD_v2/v1/evaluation_items.json

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

use suzuri_nn::candidate_gen::SkkDictStore;
use suzuri_nn::types::{Candidate, CandidateSource, ContextInput, EngineConfig};
use suzuri_nn::SuzuriEngine;

// ---- 軽量 JSON パーサ（外部クレート不使用） ----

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
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("unexpected byte {} at {}", c as char, self.pos)),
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

// ---- 文字・読み変換＆公式 MinCER ----

fn katakana_to_hiragana(s: &str) -> String {
    s.chars()
        .map(|c| {
            let u = c as u32;
            if (0x30A1..=0x30F6).contains(&u) {
                char::from_u32(u - 0x60).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

fn is_hiragana(c: char) -> bool {
    matches!(c as u32, 0x3041..=0x3096 | 0x30FC)
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x3005)
}

fn levenshtein_chars(a: &str, b: &str) -> usize {
    let av: Vec<char> = a.chars().collect();
    let bv: Vec<char> = b.chars().collect();
    let n = av.len();
    let m = bv.len();
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut curr = vec![0usize; m + 1];
    for i in 1..=n {
        curr[0] = i;
        for j in 1..=m {
            let cost = if av[i - 1] == bv[j - 1] { 0 } else { 1 };
            curr[j] = (prev[j] + 1)
                .min(curr[j - 1] + 1)
                .min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[m]
}

fn calculate_min_cer(references: &[String], hypothesis: &str) -> f64 {
    references
        .iter()
        .map(|r| {
            let len = r.chars().count();
            if len == 0 {
                f64::INFINITY
            } else {
                levenshtein_chars(r, hypothesis) as f64 / len as f64
            }
        })
        .fold(f64::INFINITY, f64::min)
}

// ---- Semi-SKK アライメント: (expected_output[0], input_hiragana) -> Segment 列 ----

#[derive(Debug, Clone)]
enum Segment {
    Literal(String),
    Convert { reading: String, gold: String },
}

/// かな・記号アンカーで (surface, reading) を粗アライメントする DP。
fn align_surface_and_reading(surface: &str, reading: &str) -> Option<Vec<(bool, String, String)>> {
    let sc: Vec<char> = surface.chars().collect();
    let rc: Vec<char> = reading.chars().collect();
    let n = sc.len();
    let m = rc.len();

    // 漢字/カタカナ/英数字を含まない文字は読みと直接一致可能
    let is_anchor = |c: char| !is_cjk(c) && !matches!(c as u32, 0x30A1..=0x30F6) && !c.is_ascii_alphanumeric();

    // dp[i][j] = (コスト, 遷移種別: 1=アンカー一致, 2=非アンカー塊をスパン消費)
    const INF: u32 = 1_000_000;
    let mut dp = vec![vec![INF; m + 1]; n + 1];
    let mut back: Vec<Vec<(usize, usize, bool)>> = vec![vec![(0, 0, false); m + 1]; n + 1];
    dp[0][0] = 0;

    for i in 0..n {
        // i から始まる非アンカー塊の終端
        let mut blk_end = i;
        while blk_end < n && !is_anchor(sc[blk_end]) {
            blk_end += 1;
        }
        for j in 0..=m {
            let cur = dp[i][j];
            if cur >= INF {
                continue;
            }
            if is_anchor(sc[i]) {
                if j < m && sc[i] == rc[j] && cur < dp[i + 1][j + 1] {
                    dp[i + 1][j + 1] = cur;
                    back[i + 1][j + 1] = (i, j, true);
                }
                // 例外: 全角記号・長音などの微差に備え 1 文字置換を低優先で許可
                if j < m && cur + 20 < dp[i + 1][j + 1] {
                    dp[i + 1][j + 1] = cur + 20;
                    back[i + 1][j + 1] = (i, j, true);
                }
            } else if i == 0 || is_anchor(sc[i - 1]) {
                // 非アンカー塊 [i..blk_end]（長さ L）を読み [j..j2] に対応付け
                let blk_len = blk_end - i;
                let min_r = blk_len;
                let max_r = (blk_len * 5 + 2).min(m.saturating_sub(j));
                for r_len in min_r..=max_r {
                    let j2 = j + r_len;
                    let cost = cur + 1;
                    if cost < dp[blk_end][j2] {
                        dp[blk_end][j2] = cost;
                        back[blk_end][j2] = (i, j, false);
                    }
                }
            }
        }
    }

    if dp[n][m] >= INF {
        return None;
    }

    let mut raw: Vec<(bool, String, String)> = Vec::new();
    let (mut ci, mut cj) = (n, m);
    while ci > 0 || cj > 0 {
        let (pi, pj, is_lit) = back[ci][cj];
        let s_seg: String = sc[pi..ci].iter().collect();
        let r_seg: String = rc[pj..cj].iter().collect();
        raw.push((is_lit, s_seg, r_seg));
        ci = pi;
        cj = pj;
    }
    raw.reverse();

    // 連続する Literal を結合
    let mut merged: Vec<(bool, String, String)> = Vec::new();
    for (is_lit, s, r) in raw {
        if is_lit {
            if let Some(last) = merged.last_mut() {
                if last.0 {
                    last.1.push_str(&s);
                    last.2.push_str(&r);
                    continue;
                }
            }
        }
        merged.push((is_lit, s, r));
    }
    Some(merged)
}

/// 複合漢字塊 `(surf, read)` を最小個数の SKK 辞書登録語へ分解（DP）。
fn split_compound_with_skk(
    skk: &SkkDictStore,
    surf: &str,
    read: &str,
    cache: &mut HashMap<(String, String), bool>,
) -> Option<Vec<(String, String)>> {
    let sc: Vec<char> = surf.chars().collect();
    let rc: Vec<char> = read.chars().collect();
    let n = sc.len();
    let m = rc.len();

    let mut has_cand = |s: &str, r: &str| -> bool {
        let key = (s.to_string(), r.to_string());
        if let Some(&v) = cache.get(&key) {
            return v;
        }
        let found = skk
            .generate_candidates(r, 48)
            .iter()
            .any(|c| c.surface == s);
        cache.insert(key, found);
        found
    };

    if has_cand(surf, read) {
        return Some(vec![(surf.to_string(), read.to_string())]);
    }

    const INF: u16 = 1000;
    let mut dp = vec![vec![INF; m + 1]; n + 1];
    let mut back = vec![vec![(0usize, 0usize); m + 1]; n + 1];
    dp[0][0] = 0;

    for i in 0..n {
        for j in 0..m {
            let cur = dp[i][j];
            if cur >= INF {
                continue;
            }
            let max_s = (n - i).min(8);
            for sl in 1..=max_s {
                let s_sub: String = sc[i..i + sl].iter().collect();
                let min_r = sl;
                let max_r = (sl * 4 + 2).min(m - j);
                for rl in min_r..=max_r {
                    let r_sub: String = rc[j..j + rl].iter().collect();
                    if has_cand(&s_sub, &r_sub) && cur + 1 < dp[i + sl][j + rl] {
                        dp[i + sl][j + rl] = cur + 1;
                        back[i + sl][j + rl] = (i, j);
                    }
                }
            }
        }
    }
    if dp[n][m] >= INF {
        return None;
    }
    let mut parts = Vec::new();
    let (mut ci, mut cj) = (n, m);
    while ci > 0 || cj > 0 {
        let (pi, pj) = back[ci][cj];
        let s_sub: String = sc[pi..ci].iter().collect();
        let r_sub: String = rc[pj..cj].iter().collect();
        parts.push((s_sub, r_sub));
        ci = pi;
        cj = pj;
    }
    parts.reverse();
    Some(parts)
}

/// アライメント結果へ送り仮名結合（例: `描` + `く` -> `描く`）＆複合語分解を適用し Segment 列を得る。
fn build_semi_skk_segments(
    skk: &SkkDictStore,
    surface: &str,
    reading: &str,
    cache: &mut HashMap<(String, String), bool>,
) -> Option<Vec<Segment>> {
    let blocks = align_surface_and_reading(surface, reading)?;
    let mut segs: Vec<Segment> = Vec::new();
    let mut idx = 0;

    while idx < blocks.len() {
        let (is_lit, ref s, ref r) = blocks[idx];
        if is_lit {
            segs.push(Segment::Literal(s.clone()));
            idx += 1;
            continue;
        }

        // 漢字語幹 + 直後の送り仮名（最大 3 文字: く/いた/いて/った/かった 等）を優先チェック
        let mut attached_okuri = false;
        if idx + 1 < blocks.len() && blocks[idx + 1].0 && s.chars().any(is_cjk) {
            let next_lit = &blocks[idx + 1].1;
            let lit_chars: Vec<char> = next_lit.chars().collect();
            let max_ok = lit_chars
                .iter()
                .take(3)
                .take_while(|&&c| is_hiragana(c))
                .count();
            for ok_len in (1..=max_ok).rev() {
                let ok_str: String = lit_chars[..ok_len].iter().collect();
                let comb_s = format!("{s}{ok_str}");
                let comb_r = format!("{r}{ok_str}");
                let key = (comb_s.clone(), comb_r.clone());
                let hit = if let Some(&v) = cache.get(&key) {
                    v
                } else {
                    let f = skk
                        .generate_candidates(&comb_r, 48)
                        .iter()
                        .any(|c| c.surface == comb_s);
                    cache.insert(key, f);
                    f
                };
                if hit {
                    segs.push(Segment::Convert {
                        reading: comb_r,
                        gold: comb_s,
                    });
                    let rest: String = lit_chars[ok_len..].iter().collect();
                    if !rest.is_empty() {
                        segs.push(Segment::Literal(rest));
                    }
                    idx += 2;
                    attached_okuri = true;
                    break;
                }
            }
        }
        if attached_okuri {
            continue;
        }

        // 通常の単語 / 複合語分解
        if s.chars().any(is_cjk) {
            if let Some(parts) = split_compound_with_skk(skk, s, r, cache) {
                for (ps, pr) in parts {
                    segs.push(Segment::Convert {
                        reading: pr,
                        gold: ps,
                    });
                }
            } else {
                // SKK 辞書外（OOV: 固有名詞等）はそのまま Convert として記録
                segs.push(Segment::Convert {
                    reading: r.clone(),
                    gold: s.clone(),
                });
            }
        } else {
            // カタカナ・英数字等も辞書に複数候補があれば変換対象にする
            let key = (s.clone(), r.clone());
            let hit = if let Some(&v) = cache.get(&key) {
                v
            } else {
                let f = skk
                    .generate_candidates(r, 48)
                    .iter()
                    .any(|c| c.surface == *s);
                cache.insert(key, f);
                f
            };
            if hit {
                segs.push(Segment::Convert {
                    reading: r.clone(),
                    gold: s.clone(),
                });
            } else {
                segs.push(Segment::Literal(s.clone()));
            }
        }
        idx += 1;
    }
    Some(segs)
}

#[derive(Clone, Copy)]
enum EvalMode {
    PriorOnly,
    RuntimePriorOnly,
    EmptyCtxFull,
    Stage1Only,
    FullStage2,
}

impl EvalMode {
    fn label(self) -> &'static str {
        match self {
            EvalMode::PriorOnly => "1. SKK-Rank-Only",
            EvalMode::RuntimePriorOnly => "2. Runtime-Prior-Only (freq + rank, no NN)",
            EvalMode::EmptyCtxFull => "3. Empty-Ctx Full v3 (no left_ctx)",
            EvalMode::Stage1Only => "4. Stage1-Only (Bi-Enc + Freq/Rank)",
            EvalMode::FullStage2 => "5. Full v3 (Stage1 + Stage2)",
        }
    }
}

struct BenchItem {
    index: String,
    context_text: String,
    expected_output: Vec<String>,
    segments: Vec<Segment>,
}

struct ModeStats {
    items_all: usize,
    cer_all: f64,
    em_all: usize,
    items_ctx: usize,
    cer_ctx: f64,
    em_ctx: usize,
    items_noctx: usize,
    cer_noctx: f64,
    em_noctx: usize,
    spans_eval: usize,
    spans_oov: usize,
    span_top1: usize,
    span_top3: usize,
    span_top8: usize,
    span_top16: usize,
    span_top24: usize,
    span_mrr: f64,
    mistakes_repeat_in_left: usize,
    total_ms: f64,
    mistakes: Vec<(String, String, String, String, usize)>, // (left_tail, reading, gold, pred, rank)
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

fn evaluate_mode(
    mode: EvalMode,
    items: &[BenchItem],
    skk: &SkkDictStore,
    engine: &mut SuzuriEngine,
    mut trace_out: Option<&mut Vec<String>>,
) -> ModeStats {
    engine.config.enable_stage2 = matches!(mode, EvalMode::FullStage2 | EvalMode::EmptyCtxFull);
    let freq_scale = engine.model.freq_scale();
    let rank_scale = engine.model.rank_scale();

    let mut st = ModeStats {
        items_all: 0,
        cer_all: 0.0,
        em_all: 0,
        items_ctx: 0,
        cer_ctx: 0.0,
        em_ctx: 0,
        items_noctx: 0,
        cer_noctx: 0.0,
        em_noctx: 0,
        spans_eval: 0,
        spans_oov: 0,
        span_top1: 0,
        span_top3: 0,
        span_top8: 0,
        span_top16: 0,
        span_top24: 0,
        span_mrr: 0.0,
        mistakes_repeat_in_left: 0,
        total_ms: 0.0,
        mistakes: Vec::new(),
    };

    for (item_i, item) in items.iter().enumerate() {
        engine.reset_local_context();
        let mut committed = item.context_text.clone();
        let mut hyp = String::new();
        let mut trace_segs: Vec<String> = Vec::new();

        for seg in &item.segments {
            match seg {
                Segment::Literal(lit) => {
                    committed.push_str(lit);
                    hyp.push_str(lit);
                    if trace_out.is_some() {
                        trace_segs.push(format!("{{\"type\":\"lit\",\"text\":{}}}", json_escape(lit)));
                    }
                }
                Segment::Convert { reading, gold } => {
                    let generated = skk.generate_candidates(reading, 48);
                    let in_dict = generated.iter().any(|c| c.surface == *gold);
                    if !in_dict {
                        st.spans_oov += 1;
                        committed.push_str(gold);
                        hyp.push_str(gold);
                        if trace_out.is_some() {
                            trace_segs.push(format!("{{\"type\":\"oov\",\"text\":{}}}", json_escape(gold)));
                        }
                        continue;
                    }
                    if generated.len() < 2 {
                        committed.push_str(gold);
                        hyp.push_str(gold);
                        if trace_out.is_some() {
                            trace_segs.push(format!("{{\"type\":\"single\",\"text\":{}}}", json_escape(gold)));
                        }
                        continue;
                    }

                    st.spans_eval += 1;
                    let t0 = Instant::now();
                    let ranked_surfaces: Vec<String> = match mode {
                        EvalMode::PriorOnly => {
                            let mut idx_p: Vec<(usize, f32)> = generated
                                .iter()
                                .enumerate()
                                .map(|(i, c)| (i, c.prior_score))
                                .collect();
                            idx_p.sort_by(|a, b| b.1.total_cmp(&a.1));
                            idx_p
                                .into_iter()
                                .map(|(i, _)| generated[i].surface.clone())
                                .collect()
                        }
                        EvalMode::RuntimePriorOnly => {
                            let mut idx_p: Vec<(usize, f32)> = generated
                                .iter()
                                .enumerate()
                                .map(|(i, c)| {
                                    let rp = c.prior_score.clamp(0.0, 1.0);
                                    let fp = engine
                                        .dict_cache
                                        .get_freq_prior(reading, &c.surface)
                                        .unwrap_or(rp * 0.25);
                                    (i, freq_scale * fp + rank_scale * rp)
                                })
                                .collect();
                            idx_p.sort_by(|a, b| b.1.total_cmp(&a.1));
                            idx_p
                                .into_iter()
                                .map(|(i, _)| generated[i].surface.clone())
                                .collect()
                        }
                        EvalMode::EmptyCtxFull | EvalMode::Stage1Only | EvalMode::FullStage2 => {
                            let cands: Vec<Candidate<'_>> = generated
                                .iter()
                                .map(|c| Candidate {
                                    surface: &c.surface,
                                    okuri: c.okuri.as_deref(),
                                    reading: Some(reading.as_str()),
                                    annotation: c.annotation.as_deref(),
                                    prior_score: c.prior_score,
                                    freq_prior: None,
                                    source: CandidateSource::External,
                                    kind: c.kind,
                                })
                                .collect();
                            let use_left = !matches!(mode, EvalMode::EmptyCtxFull) && !committed.is_empty();
                            let ctx = ContextInput {
                                local_left: if use_left { Some(&committed) } else { None },
                                local_right: None,
                                global_chunks: &[],
                                query_reading: reading,
                            };
                            engine
                                .rerank(&ctx, &cands, 0)
                                .into_iter()
                                .map(|s| s.surface)
                                .collect()
                        }
                    };
                    st.total_ms += t0.elapsed().as_secs_f64() * 1000.0;

                    let rank = ranked_surfaces
                        .iter()
                        .position(|s| s == gold)
                        .map(|p| p + 1)
                        .unwrap_or(ranked_surfaces.len() + 1);
                    if rank == 1 {
                        st.span_top1 += 1;
                    } else {
                        if !committed.is_empty() && committed.contains(gold.as_str()) {
                            st.mistakes_repeat_in_left += 1;
                        }
                        if st.mistakes.len() < 20 {
                            let tail: String = committed
                                .chars()
                                .rev()
                                .take(18)
                                .collect::<Vec<_>>()
                                .into_iter()
                                .rev()
                                .collect();
                            st.mistakes.push((
                                tail,
                                reading.clone(),
                                gold.clone(),
                                ranked_surfaces.first().cloned().unwrap_or_default(),
                                rank,
                            ));
                        }
                    }
                    if rank <= 3 {
                        st.span_top3 += 1;
                    }
                    if rank <= 8 {
                        st.span_top8 += 1;
                    }
                    if rank <= 16 {
                        st.span_top16 += 1;
                    }
                    if rank <= 24 {
                        st.span_top24 += 1;
                    }
                    st.span_mrr += 1.0 / rank as f64;

                    let pred = ranked_surfaces
                        .first()
                        .map(|s| s.as_str())
                        .unwrap_or(gold.as_str());

                    if trace_out.is_some() {
                        let mut c_parts = Vec::with_capacity(generated.len());
                        for c in &generated {
                            let rp = c.prior_score.clamp(0.0, 1.0);
                            let fp = engine
                                .dict_cache
                                .get_freq_prior(reading, &c.surface)
                                .unwrap_or(rp * 0.25);
                            c_parts.push(format!(
                                "[{},{:.4},{:.4}]",
                                json_escape(&c.surface),
                                rp,
                                fp
                            ));
                        }
                        trace_segs.push(format!(
                            "{{\"type\":\"conv\",\"reading\":{},\"gold\":{},\"v3_left\":{},\"v3_pred\":{},\"v3_rank\":{},\"cands\":[{}]}}",
                            json_escape(reading),
                            json_escape(gold),
                            json_escape(&committed),
                            json_escape(pred),
                            rank,
                            c_parts.join(",")
                        ));
                    }

                    committed.push_str(pred);
                    hyp.push_str(pred);
                }
            }
        }

        if let Some(ref mut out_vec) = trace_out {
            let exp_arr: Vec<String> = item.expected_output.iter().map(|s| json_escape(s)).collect();
            out_vec.push(format!(
                "{{\"item_i\":{},\"index\":{},\"context_text\":{},\"expected_output\":[{}],\"segments\":[{}]}}",
                item_i,
                json_escape(&item.index),
                json_escape(&item.context_text),
                exp_arr.join(","),
                trace_segs.join(",")
            ));
        }

        let cer = calculate_min_cer(&item.expected_output, &hyp);
        let em = usize::from(item.expected_output.iter().any(|r| r == &hyp));
        st.items_all += 1;
        st.cer_all += cer;
        st.em_all += em;
        if item.context_text.is_empty() {
            st.items_noctx += 1;
            st.cer_noctx += cer;
            st.em_noctx += em;
        } else {
            st.items_ctx += 1;
            st.cer_ctx += cer;
            st.em_ctx += em;
        }
    }
    st
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let art_dir = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("artifacts/v3");
    let dict_path = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("artifacts/skk_dicts/merged.utf8.skk");
    let bench_path = args
        .get(3)
        .map(String::as_str)
        .unwrap_or("artifacts/ajimee_bench/JWTD_v2/v1/evaluation_items.json");

    let base = Path::new(art_dir);
    let mut cfg = EngineConfig::default();
    cfg.inject_memory_candidates = false;

    let t_load = Instant::now();
    let mut engine = SuzuriEngine::load(
        base.join("model.sznn"),
        base.join("tokenizer.sztk"),
        Some(base.join("dict.szdc")),
        None::<&Path>,
        cfg,
    )
    .expect("load suzuri-nn engine");
    let skk = SkkDictStore::load_utf8(Path::new(dict_path)).expect("load SKK dict");
    println!(
        "Loaded {} + {} ({} entries) in {:.1} ms (engine mem: {:.2} MB)",
        art_dir,
        dict_path,
        skk.total_entries,
        t_load.elapsed().as_secs_f64() * 1000.0,
        engine.estimated_memory_bytes() as f64 / (1024.0 * 1024.0)
    );

    let raw = fs::read_to_string(bench_path).expect("read AJIMEE evaluation_items.json");
    let root = JsonParser::new(&raw)
        .parse_val()
        .expect("parse evaluation_items.json");
    let arr = root.as_arr().expect("root array");

    let mut skk_cache: HashMap<(String, String), bool> = HashMap::new();
    let mut items: Vec<BenchItem> = Vec::with_capacity(arr.len());
    let mut aligned_ok = 0usize;

    for row in arr {
        let obj = row.as_obj().expect("item obj");
        let index = obj["index"].as_str().unwrap_or("?").to_string();
        let context_text = obj["context_text"].as_str().unwrap_or("").to_string();
        let input_hira = katakana_to_hiragana(obj["input"].as_str().unwrap_or(""));
        let expected: Vec<String> = obj["expected_output"]
            .as_arr()
            .unwrap_or(&[])
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect();
        if expected.is_empty() {
            continue;
        }
        if let Some(segs) = build_semi_skk_segments(&skk, &expected[0], &input_hira, &mut skk_cache)
        {
            aligned_ok += 1;
            items.push(BenchItem {
                index,
                context_text,
                expected_output: expected,
                segments: segs,
            });
        }
    }

    println!(
        "AJIMEE-Bench (JWTD_v2): aligned {}/{} items into semi-SKK spans\n",
        aligned_ok,
        arr.len()
    );

    let trace_path = args.get(4).map(String::as_str);

    let mut trace_lines: Vec<String> = Vec::new();
    for mode in [
        EvalMode::PriorOnly,
        EvalMode::RuntimePriorOnly,
        EvalMode::EmptyCtxFull,
        EvalMode::Stage1Only,
        EvalMode::FullStage2,
    ] {
        let capture = trace_path.is_some() && matches!(mode, EvalMode::FullStage2);
        let st = evaluate_mode(
            mode,
            &items,
            &skk,
            &mut engine,
            if capture { Some(&mut trace_lines) } else { None },
        );
        let n_all = st.items_all.max(1) as f64;
        let n_ctx = st.items_ctx.max(1) as f64;
        let n_noctx = st.items_noctx.max(1) as f64;
        let n_sp = st.spans_eval.max(1) as f64;

        println!("=== {} ===", mode.label());
        println!(
            "  Overall ({:3} items): MinCER = {:.4} ({:.2}%) | Exact@1 = {:3}/{} ({:.1}%)",
            st.items_all,
            st.cer_all / n_all,
            (st.cer_all / n_all) * 100.0,
            st.em_all,
            st.items_all,
            (st.em_all as f64 / n_all) * 100.0
        );
        println!(
            "  WithCtx ({:3} items): MinCER = {:.4} ({:.2}%) | Exact@1 = {:3}/{} ({:.1}%)",
            st.items_ctx,
            st.cer_ctx / n_ctx,
            (st.cer_ctx / n_ctx) * 100.0,
            st.em_ctx,
            st.items_ctx,
            (st.em_ctx as f64 / n_ctx) * 100.0
        );
        println!(
            "  NoCtx   ({:3} items): MinCER = {:.4} ({:.2}%) | Exact@1 = {:3}/{} ({:.1}%)",
            st.items_noctx,
            st.cer_noctx / n_noctx,
            (st.cer_noctx / n_noctx) * 100.0,
            st.em_noctx,
            st.items_noctx,
            (st.em_noctx as f64 / n_noctx) * 100.0
        );
        println!(
            "  Spans (eval={}, oov={}): Top-1 = {:.2}% ({}/{}) | R@3 = {:.2}% | R@8 = {:.2}% | R@16 = {:.2}% | R@24 = {:.2}% | MRR = {:.4} | avg = {:.2} ms/span",
            st.spans_eval,
            st.spans_oov,
            (st.span_top1 as f64 / n_sp) * 100.0,
            st.span_top1,
            st.spans_eval,
            (st.span_top3 as f64 / n_sp) * 100.0,
            (st.span_top8 as f64 / n_sp) * 100.0,
            (st.span_top16 as f64 / n_sp) * 100.0,
            (st.span_top24 as f64 / n_sp) * 100.0,
            st.span_mrr / n_sp,
            st.total_ms / n_sp
        );
        let n_miss = st.spans_eval - st.span_top1;
        let n_rank23 = st.span_top3 - st.span_top1;
        println!(
            "  Error diagnostics: misses={}, rank2-3_near_miss={}, gold_already_in_left_ctx={}\n",
            n_miss, n_rank23, st.mistakes_repeat_in_left
        );

        if matches!(mode, EvalMode::FullStage2) && !st.mistakes.is_empty() {
            println!("  Sample mistakes (Full v3, first 12):");
            for (left, reading, gold, pred, rank) in st.mistakes.iter().take(12) {
                println!(
                    "    ...「{}」+ [{}] : gold={}(#{}) / pred={}",
                    left, reading, gold, rank, pred
                );
            }
            println!();
        }
    }

    if let Some(tp) = trace_path {
        let content = trace_lines.join("\n") + "\n";
        fs::write(tp, content).expect("write trace jsonl");
        println!("Wrote {} AJIMEE item traces -> {}", trace_lines.len(), tp);
    }
    let _ = items.first().map(|it| &it.index);
}
