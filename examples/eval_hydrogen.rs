//! Hydrogen 10,000 件・多ジャンル日本語同音異義語ベンチマーク評価ハーネス（外部クレート 0）。
//!
//! 入力 JSONL 各行:
//!   {"genre":"...","left":"直前","right":"直後","reading":"よみ","answer":"正解","distractor":"紛らわしい候補"}
//!
//! 評価条件:
//!   1. SKK-Rank-Only (辞書登録順のみ)
//!   2. Runtime-Prior-Only (freq_prior + rank_prior, NN なし)
//!   3. Stage1-Only (IME: left のみ)
//!   4. Full IME (Stage1 + Stage2, left のみ)
//!   5. Full Bi-Ctx (Stage1 + Stage2, left + right)
//!   6. 2-Way Forced Choice (answer vs distractor の直接対決, IME left のみ)
//!
//! 使い方:
//!   cargo run --release --example eval_hydrogen -- artifacts/v4a artifacts/skk_dicts/merged.utf8.skk artifacts/hydrogen_bench/hydrogen_bench_10k.jsonl

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

use suzuri_nn::candidate_gen::SkkDictStore;
use suzuri_nn::types::{Candidate, CandidateSource, ContextInput, EngineConfig};
use suzuri_nn::SuzuriEngine;

#[derive(Debug)]
struct BenchRow {
    genre: String,
    global_context: Vec<String>,
    left: String,
    right: String,
    reading: String,
    answer: String,
    acceptable: Vec<String>,
    distractor: String,
}

fn parse_json_str(bytes: &[u8], pos: &mut usize) -> Result<String, String> {
    if *pos >= bytes.len() || bytes[*pos] != b'"' {
        return Err("expected '\"'".into());
    }
    *pos += 1;
    let mut out = String::new();
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b == b'"' {
            *pos += 1;
            return Ok(out);
        }
        if b == b'\\' {
            *pos += 1;
            if *pos >= bytes.len() {
                return Err("unterminated escape".into());
            }
            match bytes[*pos] {
                b'"' => {
                    out.push('"');
                    *pos += 1;
                }
                b'\\' => {
                    out.push('\\');
                    *pos += 1;
                }
                b'/' => {
                    out.push('/');
                    *pos += 1;
                }
                b'n' => {
                    out.push('\n');
                    *pos += 1;
                }
                b'r' => {
                    out.push('\r');
                    *pos += 1;
                }
                b't' => {
                    out.push('\t');
                    *pos += 1;
                }
                b'b' => {
                    out.push('\u{0008}');
                    *pos += 1;
                }
                b'f' => {
                    out.push('\u{000C}');
                    *pos += 1;
                }
                b'u' => {
                    if *pos + 4 >= bytes.len() {
                        return Err("short \\u escape".into());
                    }
                    let hex = std::str::from_utf8(&bytes[*pos + 1..*pos + 5])
                        .map_err(|e| e.to_string())?;
                    let code = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                    *pos += 5;
                    if let Some(ch) = char::from_u32(code) {
                        out.push(ch);
                    }
                }
                other => {
                    out.push(other as char);
                    *pos += 1;
                }
            }
        } else {
            let s = std::str::from_utf8(&bytes[*pos..]).map_err(|e| e.to_string())?;
            let ch = s.chars().next().ok_or_else(|| "utf8 char".to_string())?;
            out.push(ch);
            *pos += ch.len_utf8();
        }
    }
    Err("unterminated string".into())
}

fn skip_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && matches!(bytes[*pos], b' ' | b'\t' | b'\r' | b'\n') {
        *pos += 1;
    }
}

fn parse_json_str_array(bytes: &[u8], pos: &mut usize) -> Result<Vec<String>, String> {
    if *pos >= bytes.len() || bytes[*pos] != b'[' {
        return Err("expected '['".into());
    }
    *pos += 1;
    let mut out = Vec::new();
    loop {
        skip_ws(bytes, pos);
        if *pos >= bytes.len() {
            return Err("unterminated array".into());
        }
        if bytes[*pos] == b']' {
            *pos += 1;
            return Ok(out);
        }
        if bytes[*pos] == b'"' {
            out.push(parse_json_str(bytes, pos)?);
        } else {
            while *pos < bytes.len() && !matches!(bytes[*pos], b',' | b']') {
                *pos += 1;
            }
        }
        skip_ws(bytes, pos);
        if *pos < bytes.len() && bytes[*pos] == b',' {
            *pos += 1;
        } else if *pos < bytes.len() && bytes[*pos] == b']' {
            *pos += 1;
            return Ok(out);
        } else {
            return Err("expected ',' or ']'".into());
        }
    }
}

fn parse_bench_row(line: &str) -> Result<BenchRow, String> {
    let bytes = line.as_bytes();
    let mut pos = 0usize;
    skip_ws(bytes, &mut pos);
    if pos >= bytes.len() || bytes[pos] != b'{' {
        return Err("expected '{'".into());
    }
    pos += 1;
    let mut map: HashMap<String, String> = HashMap::new();
    let mut global_context: Vec<String> = Vec::new();
    let mut acceptable: Vec<String> = Vec::new();
    loop {
        skip_ws(bytes, &mut pos);
        if pos >= bytes.len() {
            return Err("unexpected EOF".into());
        }
        if bytes[pos] == b'}' {
            break;
        }
        let key = parse_json_str(bytes, &mut pos)?;
        skip_ws(bytes, &mut pos);
        if pos >= bytes.len() || bytes[pos] != b':' {
            return Err("expected ':'".into());
        }
        pos += 1;
        skip_ws(bytes, &mut pos);
        if pos < bytes.len() && bytes[pos] == b'"' {
            let val = parse_json_str(bytes, &mut pos)?;
            map.insert(key, val);
        } else if pos < bytes.len() && bytes[pos] == b'[' {
            let arr = parse_json_str_array(bytes, &mut pos)?;
            if key == "global_context" {
                global_context = arr;
            } else if key == "acceptable" {
                acceptable = arr;
            }
        } else {
            while pos < bytes.len() && !matches!(bytes[pos], b',' | b'}') {
                pos += 1;
            }
        }
        skip_ws(bytes, &mut pos);
        if pos < bytes.len() && bytes[pos] == b',' {
            pos += 1;
        } else if pos < bytes.len() && bytes[pos] == b'}' {
            break;
        } else {
            return Err("expected ',' or '}'".into());
        }
    }
    let answer = map.remove("answer").unwrap_or_default();
    if acceptable.is_empty() && !answer.is_empty() {
        acceptable.push(answer.clone());
    }
    Ok(BenchRow {
        genre: map.remove("genre").unwrap_or_else(|| "unknown".into()),
        global_context,
        left: map.remove("left").unwrap_or_default(),
        right: map.remove("right").unwrap_or_default(),
        reading: map.remove("reading").unwrap_or_default(),
        answer,
        acceptable,
        distractor: map.remove("distractor").unwrap_or_default(),
    })
}

#[derive(Default, Clone)]
struct ModeAcc {
    n: usize,
    top1: usize,
    top3: usize,
    r16: usize,
    mrr: f64,
}

impl ModeAcc {
    fn record(&mut self, rank: usize) {
        self.n += 1;
        if rank == 1 {
            self.top1 += 1;
        }
        if rank <= 3 {
            self.top3 += 1;
        }
        if rank <= 16 {
            self.r16 += 1;
        }
        self.mrr += 1.0 / (rank as f64);
    }
    fn pct1(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.top1 as f64 * 100.0 / self.n as f64
        }
    }
    fn pct3(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.top3 as f64 * 100.0 / self.n as f64
        }
    }
    fn pctr16(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.r16 as f64 * 100.0 / self.n as f64
        }
    }
    fn mrr_val(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.mrr / self.n as f64
        }
    }
}

#[derive(Default, Clone)]
struct GenreAcc {
    n: usize,
    skk_top1: usize,
    prior_top1: usize,
    s1_ime_top1: usize,
    full_ime_top1: usize,
    full_bi_top1: usize,
    pair_n: usize,
    pair_prior_win: usize,
    pair_ime_win: usize,
    pair_bi_win: usize,
}

fn rank_of_by<T, F>(items: &[T], answer: &str, surface_fn: impl Fn(&T) -> &str, score_fn: F) -> usize
where
    F: Fn(&T) -> f32,
{
    let mut order: Vec<(usize, f32)> = items
        .iter()
        .enumerate()
        .map(|(i, x)| (i, score_fn(x)))
        .collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1));
    order
        .iter()
        .position(|(i, _)| surface_fn(&items[*i]) == answer)
        .map(|p| p + 1)
        .unwrap_or(items.len() + 1)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let art_dir = args.get(1).map(String::as_str).unwrap_or("artifacts/v4a");
    let dict_path = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("artifacts/skk_dicts/merged.utf8.skk");
    let bench_path = args
        .get(3)
        .map(String::as_str)
        .unwrap_or("artifacts/hydrogen_bench/hydrogen_bench_10k.jsonl");

    let base = Path::new(art_dir);
    let mut cfg = EngineConfig::default();
    cfg.inject_memory_candidates = false;
    cfg.enable_stage2 = true;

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

    let file = File::open(bench_path).expect("open hydrogen bench jsonl");
    let reader = BufReader::new(file);
    let mut rows: Vec<BenchRow> = Vec::new();
    let mut parse_err = 0usize;
    for line in reader.lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => continue,
        };
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        match parse_bench_row(t) {
            Ok(row) => {
                if !row.reading.is_empty() && !row.answer.is_empty() {
                    rows.push(row);
                }
            }
            Err(_) => parse_err += 1,
        }
    }
    println!(
        "Loaded {} rows from {} (parse_err={})",
        rows.len(),
        bench_path,
        parse_err
    );

    let mut skk_acc = ModeAcc::default();
    let mut prior_acc = ModeAcc::default();
    let mut s1_ime_acc = ModeAcc::default();
    let mut full_ime_acc = ModeAcc::default();
    let mut s1_bi_acc = ModeAcc::default();
    let mut full_bi_acc = ModeAcc::default();

    let mut pair_n = 0usize;
    let mut pair_prior_win = 0usize;
    let mut pair_s1_ime_win = 0usize;
    let mut pair_full_ime_win = 0usize;
    let mut pair_full_bi_win = 0usize;

    let mut oov_answer = 0usize;
    let mut single_cand = 0usize;
    let mut by_genre: BTreeMap<String, GenreAcc> = BTreeMap::new();
    let mut mistakes: Vec<(String, String, String, String, String, String, usize)> = Vec::new();

    let mut full_ime_lenient = 0usize;
    let mut full_bi_lenient = 0usize;
    let mut global_only_n = 0usize;
    let mut global_only_top1 = 0usize;
    let mut global_only_lenient = 0usize;

    let mut ime_ms = 0.0f64;
    let mut bi_ms = 0.0f64;
    let t_eval = Instant::now();

    for (idx, row) in rows.iter().enumerate() {
        let gen_cands = skk.generate_candidates(&row.reading, 48);
        if gen_cands.len() < 2 {
            single_cand += 1;
            continue;
        }
        let skk_rank = match gen_cands.iter().position(|c| c.surface == row.answer) {
            Some(p) => p + 1,
            None => {
                oov_answer += 1;
                continue;
            }
        };

        let cands: Vec<Candidate> = gen_cands
            .iter()
            .map(|c| Candidate {
                surface: &c.surface,
                okuri: c.okuri.as_deref(),
                reading: Some(&row.reading),
                annotation: c.annotation.as_deref(),
                prior_score: c.prior_score,
                freq_prior: None,
                source: CandidateSource::External,
                kind: c.kind,
            })
            .collect();

        let global_refs: Vec<&str> = row.global_context.iter().map(|s| s.as_str()).collect();

        // 1. IME (left + global, right=None)
        let ctx_ime = ContextInput {
            local_left: if row.left.is_empty() {
                None
            } else {
                Some(&row.left)
            },
            local_right: None,
            global_chunks: &global_refs,
            query_reading: &row.reading,
        };
        let t0 = Instant::now();
        let scored_ime = engine.rerank(&ctx_ime, &cands, 0);
        ime_ms += t0.elapsed().as_secs_f64() * 1000.0;

        // 2. Bi-Ctx (left + right + global)
        let ctx_bi = ContextInput {
            local_left: if row.left.is_empty() {
                None
            } else {
                Some(&row.left)
            },
            local_right: if row.right.is_empty() {
                None
            } else {
                Some(&row.right)
            },
            global_chunks: &global_refs,
            query_reading: &row.reading,
        };
        let t1 = Instant::now();
        let scored_bi = engine.rerank(&ctx_bi, &cands, 0);
        bi_ms += t1.elapsed().as_secs_f64() * 1000.0;

        // 3. Global-Only (local_left=None, global_context 非空行のみ)
        if !global_refs.is_empty() {
            let ctx_g = ContextInput {
                local_left: None,
                local_right: None,
                global_chunks: &global_refs,
                query_reading: &row.reading,
            };
            let scored_g = engine.rerank(&ctx_g, &cands, 0);
            global_only_n += 1;
            if let Some(top) = scored_g.first() {
                if top.surface == row.answer {
                    global_only_top1 += 1;
                }
                if row.acceptable.iter().any(|a| a == &top.surface) {
                    global_only_lenient += 1;
                }
            }
        }

        if let Some(top) = scored_ime.first() {
            if row.acceptable.iter().any(|a| a == &top.surface) {
                full_ime_lenient += 1;
            }
        }
        if let Some(top) = scored_bi.first() {
            if row.acceptable.iter().any(|a| a == &top.surface) {
                full_bi_lenient += 1;
            }
        }

        let prior_rank = rank_of_by(
            &scored_ime,
            &row.answer,
            |s| s.surface.as_str(),
            |s| s.prior_contrib,
        );
        let s1_ime_rank = rank_of_by(
            &scored_ime,
            &row.answer,
            |s| s.surface.as_str(),
            |s| s.stage1_score + s.prior_contrib,
        );
        let full_ime_rank = scored_ime
            .iter()
            .position(|s| s.surface == row.answer)
            .map(|p| p + 1)
            .unwrap_or(scored_ime.len() + 1);
        let s1_bi_rank = rank_of_by(
            &scored_bi,
            &row.answer,
            |s| s.surface.as_str(),
            |s| s.stage1_score + s.prior_contrib,
        );
        let full_bi_rank = scored_bi
            .iter()
            .position(|s| s.surface == row.answer)
            .map(|p| p + 1)
            .unwrap_or(scored_bi.len() + 1);

        skk_acc.record(skk_rank);
        prior_acc.record(prior_rank);
        s1_ime_acc.record(s1_ime_rank);
        full_ime_acc.record(full_ime_rank);
        s1_bi_acc.record(s1_bi_rank);
        full_bi_acc.record(full_bi_rank);

        let g = by_genre.entry(row.genre.clone()).or_default();
        g.n += 1;
        if skk_rank == 1 {
            g.skk_top1 += 1;
        }
        if prior_rank == 1 {
            g.prior_top1 += 1;
        }
        if s1_ime_rank == 1 {
            g.s1_ime_top1 += 1;
        }
        if full_ime_rank == 1 {
            g.full_ime_top1 += 1;
        }
        if full_bi_rank == 1 {
            g.full_bi_top1 += 1;
        }

        // 2-Way Forced Choice: answer vs distractor (both present in SKK candidates)
        if !row.distractor.is_empty() && row.distractor != row.answer {
            let a_ime = scored_ime.iter().find(|s| s.surface == row.answer);
            let d_ime = scored_ime.iter().find(|s| s.surface == row.distractor);
            let a_bi = scored_bi.iter().find(|s| s.surface == row.answer);
            let d_bi = scored_bi.iter().find(|s| s.surface == row.distractor);
            if let (Some(ai), Some(di), Some(ab), Some(db)) = (a_ime, d_ime, a_bi, d_bi) {
                pair_n += 1;
                g.pair_n += 1;
                if ai.prior_contrib > di.prior_contrib {
                    pair_prior_win += 1;
                    g.pair_prior_win += 1;
                }
                if (ai.stage1_score + ai.prior_contrib) > (di.stage1_score + di.prior_contrib) {
                    pair_s1_ime_win += 1;
                }
                if ai.total_score > di.total_score {
                    pair_full_ime_win += 1;
                    g.pair_ime_win += 1;
                }
                if ab.total_score > db.total_score {
                    pair_full_bi_win += 1;
                    g.pair_bi_win += 1;
                }
            }
        }

        if full_ime_rank > 1 && mistakes.len() < 20 {
            let pred = scored_ime
                .first()
                .map(|s| s.surface.clone())
                .unwrap_or_default();
            mistakes.push((
                row.genre.clone(),
                row.left.clone(),
                row.right.clone(),
                row.reading.clone(),
                row.answer.clone(),
                pred,
                full_ime_rank,
            ));
        }

        if (idx + 1) % 2000 == 0 {
            eprintln!(
                "  ... evaluated {}/{} rows (valid={}, {:.1}s)",
                idx + 1,
                rows.len(),
                full_ime_acc.n,
                t_eval.elapsed().as_secs_f64()
            );
        }
    }

    let n = full_ime_acc.n.max(1);
    println!("\n=====================================================================");
    println!(
        "Hydrogen Multi-Genre Benchmark: evaluated={} (oov_answer={}, single_cand={}) in {:.1}s",
        full_ime_acc.n,
        oov_answer,
        single_cand,
        t_eval.elapsed().as_secs_f64()
    );
    println!("=====================================================================");
    println!(
        "  1. SKK-Rank-Only      : Top-1 = {:6.2}% ({:5}/{}) | Top-3 = {:6.2}% | R@16 = {:6.2}% | MRR = {:.4}",
        skk_acc.pct1(),
        skk_acc.top1,
        skk_acc.n,
        skk_acc.pct3(),
        skk_acc.pctr16(),
        skk_acc.mrr_val()
    );
    println!(
        "  2. Runtime-Prior-Only : Top-1 = {:6.2}% ({:5}/{}) | Top-3 = {:6.2}% | R@16 = {:6.2}% | MRR = {:.4}",
        prior_acc.pct1(),
        prior_acc.top1,
        prior_acc.n,
        prior_acc.pct3(),
        prior_acc.pctr16(),
        prior_acc.mrr_val()
    );
    println!(
        "  3. Stage1-Only (IME)  : Top-1 = {:6.2}% ({:5}/{}) | Top-3 = {:6.2}% | R@16 = {:6.2}% | MRR = {:.4}",
        s1_ime_acc.pct1(),
        s1_ime_acc.top1,
        s1_ime_acc.n,
        s1_ime_acc.pct3(),
        s1_ime_acc.pctr16(),
        s1_ime_acc.mrr_val()
    );
    println!(
        "  4. Full IME (left)    : Top-1 = {:6.2}% ({:5}/{}) | Top-3 = {:6.2}% | R@16 = {:6.2}% | MRR = {:.4} | avg = {:.2} ms",
        full_ime_acc.pct1(),
        full_ime_acc.top1,
        full_ime_acc.n,
        full_ime_acc.pct3(),
        full_ime_acc.pctr16(),
        full_ime_acc.mrr_val(),
        ime_ms / n as f64
    );
    println!(
        "  5. Stage1-Only (Bi)   : Top-1 = {:6.2}% ({:5}/{}) | Top-3 = {:6.2}% | R@16 = {:6.2}% | MRR = {:.4}",
        s1_bi_acc.pct1(),
        s1_bi_acc.top1,
        s1_bi_acc.n,
        s1_bi_acc.pct3(),
        s1_bi_acc.pctr16(),
        s1_bi_acc.mrr_val()
    );
    println!(
        "  6. Full Bi-Ctx (L+R)  : Top-1 = {:6.2}% ({:5}/{}) | Top-3 = {:6.2}% | R@16 = {:6.2}% | MRR = {:.4} | avg = {:.2} ms",
        full_bi_acc.pct1(),
        full_bi_acc.top1,
        full_bi_acc.n,
        full_bi_acc.pct3(),
        full_bi_acc.pctr16(),
        full_bi_acc.mrr_val(),
        bi_ms / n as f64
    );
    println!(
        "  Lenient Top-1 (acceptable): Full-IME = {:6.2}% ({}/{}) | Full-BiCtx = {:6.2}% ({}/{})",
        full_ime_lenient as f64 * 100.0 / n as f64,
        full_ime_lenient,
        full_ime_acc.n,
        full_bi_lenient as f64 * 100.0 / n as f64,
        full_bi_lenient,
        full_bi_acc.n
    );
    if global_only_n > 0 {
        println!(
            "  Global-Only (left=None, n={}): Strict Top-1 = {:6.2}% ({}/{}) | Lenient = {:6.2}% ({}/{})",
            global_only_n,
            global_only_top1 as f64 * 100.0 / global_only_n as f64,
            global_only_top1,
            global_only_n,
            global_only_lenient as f64 * 100.0 / global_only_n as f64,
            global_only_lenient,
            global_only_n
        );
    }

    if pair_n > 0 {
        println!("\n--- 2-Way Forced Choice (answer vs distractor, n={}) ---", pair_n);
        println!(
            "  Prior={:5.2}% | S1-IME={:5.2}% | Full-IME={:5.2}% | Full-BiCtx={:5.2}%",
            pair_prior_win as f64 * 100.0 / pair_n as f64,
            pair_s1_ime_win as f64 * 100.0 / pair_n as f64,
            pair_full_ime_win as f64 * 100.0 / pair_n as f64,
            pair_full_bi_win as f64 * 100.0 / pair_n as f64
        );
    }

    println!("\n--- Per-Genre Breakdown (Top-1 %) ---");
    println!(
        "  {:20} {:>5} | {:>6} {:>6} {:>6} {:>6} {:>6} | {:>9}",
        "genre", "n", "SKK", "Prior", "S1-IME", "FullIM", "FullBi", "2Way-IME"
    );
    for (genre, g) in &by_genre {
        let nf = g.n.max(1) as f64;
        let pf = g.pair_n.max(1) as f64;
        println!(
            "  {:20} {:>5} | {:5.1}% {:5.1}% {:5.1}% {:5.1}% {:5.1}% | {:5.1}% ({})",
            genre,
            g.n,
            g.skk_top1 as f64 * 100.0 / nf,
            g.prior_top1 as f64 * 100.0 / nf,
            g.s1_ime_top1 as f64 * 100.0 / nf,
            g.full_ime_top1 as f64 * 100.0 / nf,
            g.full_bi_top1 as f64 * 100.0 / nf,
            if g.pair_n > 0 {
                g.pair_ime_win as f64 * 100.0 / pf
            } else {
                0.0
            },
            g.pair_n
        );
    }

    println!("\n--- Sample Mistakes (Full IME, first {}) ---", mistakes.len());
    for (genre, left, right, reading, ans, pred, rk) in &mistakes {
        println!(
            "  [{genre}] 「{left}」+[{reading}]+「{right}」 -> gold={ans}(#{rk}) / pred={pred}"
        );
    }
}
