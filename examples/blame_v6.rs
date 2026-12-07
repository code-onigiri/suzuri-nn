//! `suzuri-nn v6` 誤答の犯人分解 (`blame`) ツール。
//!
//! 各誤答を以下の 6 カテゴリへ厳密に分類し、タグ別内訳・代表例・辞書欠落ペアを出力する:
//!   [A] NOT_IN_RAW_LATTICE       : 未枝刈り SKK+数詞ラティス上に正解経路が存在しない（辞書/数詞/分割の穴）
//!   [B] PRUNED_BY_NGRAM          : 生ラティスには存在したが Stage 0 N-gram 後悔値枝刈り (m=16) で落とされた
//!   [C] OUTSIDE_TOP12_STAGE1     : 枝刈り後ラティスには残ったが Stage 1 (v6:trans) で Top-12 外に落ちた (13..32位 / >32位)
//!   [D] CRUSHED_BY_STAGE1_WEIGHT : Top-12 内にあり純 Stage 2 LM (lm+0.2*tl) は正解 1 位だったが、+0.45*v6 に潰された
//!   [E] OVERTURNED_BY_STAGE2     : Top-12 内にあり Stage 1 (v6:trans) 1 位は正解だったが、Stage 2 が誤答へ覆した
//!   [F] BOTH_STAGE1_AND_STAGE2   : Top-12 内にあるが Stage 1 も純 Stage 2 も誤答を 1 位にした（純 LM 知識不足/表記差）

use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs;
use std::io::BufReader;
use std::path::Path;

use suzuri_nn::candidate_gen::SkkDictStore;
use suzuri_nn::dict_cache::DictEmbeddingCache;
use suzuri_nn::lattice::{LatticePolicy, build_lattice, check_reachable_any, normalize_width};
use suzuri_nn::model::delta_lm::SuzuriDeltaLm;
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
        Self { bytes: s.as_bytes(), pos: 0 }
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
            b't' => { self.pos += 4; Ok(JsonVal::Bool) }
            b'f' => { self.pos += 5; Ok(JsonVal::Bool) }
            b'n' => { self.pos += 4; Ok(JsonVal::Null) }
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

fn hira_count(s: &str) -> usize {
    s.chars().filter(|&c| ('\u{3041}'..='\u{309F}').contains(&c)).count()
}
fn kanji_count(s: &str) -> usize {
    s.chars().filter(|&c| ('\u{4E00}'..='\u{9FFF}').contains(&c)).count()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let dataset_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("../suzuri-bench/ajimee_v2/JWTD_v2/v2/dev.json");
    let k_ship: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(12);

    let tok = Tokenizer::read_from(BufReader::new(
        fs::File::open("artifacts/v5_g1/tokenizer.sztk").unwrap(),
    ))
    .unwrap();
    let dict_cache = DictEmbeddingCache::load_from_file("artifacts/v5_g1/dict.szdc").unwrap();
    let mut lattice_path = "artifacts/v6_ab/v6_lattice.sznn".to_string();
    let mut lm_path = "artifacts/v6_clm_g2/v6_clm_g2.sznn".to_string();
    let mut skk_path = "artifacts/skk_dicts/merged.utf8.skk".to_string();
    let mut ngram_path = "artifacts/v5_g1/ngram_120m.szng".to_string();
    let mut w_v6 = 0.45f32;
    let mut w_len = 0.20f32;
    let mut ai = 3;
    while ai < args.len() {
        match args[ai].as_str() {
            "--lattice" if ai + 1 < args.len() => { lattice_path = args[ai + 1].clone(); ai += 2; }
            "--lm" if ai + 1 < args.len() => { lm_path = args[ai + 1].clone(); ai += 2; }
            "--skk" if ai + 1 < args.len() => { skk_path = args[ai + 1].clone(); ai += 2; }
            "--ngram" if ai + 1 < args.len() => { ngram_path = args[ai + 1].clone(); ai += 2; }
            "--w-v6" if ai + 1 < args.len() => { w_v6 = args[ai + 1].parse().unwrap_or(w_v6); ai += 2; }
            "--w-len" if ai + 1 < args.len() => { w_len = args[ai + 1].parse().unwrap_or(w_len); ai += 2; }
            _ => { ai += 1; }
        }
    }

    let v6 = SuzuriV6Lattice::load_from_file(&lattice_path).unwrap();
    let lm = SuzuriDeltaLm::load_from_file(&lm_path).unwrap();
    let skk = SkkDictStore::load_utf8(Path::new(&skk_path)).unwrap();
    let ngram = SurfaceNgram::load_from_file(&ngram_path).unwrap();

    let raw = fs::read_to_string(dataset_path).unwrap();
    let val = JsonParser::new(&raw).parse_val().unwrap();
    let arr = val.as_arr().unwrap();

    let pol = LatticePolicy::step0b_full_c16();
    let ng_cfg = NgramDecodeConfig::default();

    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut by_tag: BTreeMap<String, BTreeMap<&'static str, usize>> = BTreeMap::new();
    let mut examples: BTreeMap<&'static str, Vec<String>> = BTreeMap::new();
    let mut c_rank13_32 = 0usize;
    let mut c_rank_gt32 = 0usize;
    let mut f_kana_drift = 0usize;
    let mut f_kanji_over = 0usize;
    let mut f_kanji_kanji = 0usize;
    let mut f_other = 0usize;
    let mut n_correct = 0usize;

    for (i, item) in arr.iter().enumerate() {
        let obj = item.as_obj().unwrap();
        let idx = obj.get("index").and_then(|x| x.as_str()).unwrap_or("?");
        let ctx = obj.get("context_text").and_then(|x| x.as_str()).unwrap_or("");
        let inp = obj.get("input").and_then(|x| x.as_str()).unwrap_or("");
        let refs: Vec<String> = obj
            .get("expected_output")
            .and_then(|x| x.as_arr())
            .map(|a| a.iter().filter_map(|e| e.as_str().map(String::from)).collect())
            .unwrap_or_default();
        let tags: Vec<String> = obj
            .get("tags")
            .and_then(|x| x.as_arr())
            .map(|a| a.iter().filter_map(|e| e.as_str().map(String::from)).collect())
            .unwrap_or_default();
        let ref_norm: HashSet<String> = refs.iter().map(|r| normalize_width(r)).collect();

        let g_raw = build_lattice(inp, &skk, &dict_cache, &pol);
        let (pg, reg) = prune_lattice_by_ngram_regret(&g_raw, &ngram, &ng_cfg, 16.0);
        let sg = v6.score_pruned_graph(&pg, &reg, 16.0, &ngram, &ng_cfg, &tok, ctx);
        let nb32 = v6.k_best_from_scored(&sg, pg.len(), 32, 25_000);

        let k = nb32.len().min(k_ship);
        let surfs: Vec<&str> = nb32[..k].iter().map(|(s, _)| s.as_str()).collect();
        let tlens: Vec<f32> = surfs.iter().map(|s| tok.encode(s, 256).len() as f32).collect();
        let lm_sc = lm.score_candidates_v6_with_lse(&tok, ctx, &surfs, None, Some(4096));

        let mut ranked: Vec<(usize, f32, f32, f32)> = (0..k)
            .map(|j| {
                let tot = lm_sc[j] + w_v6 * nb32[j].1 + w_len * tlens[j];
                let pure_lm = lm_sc[j] + w_len * tlens[j];
                (j, tot, pure_lm, nb32[j].1)
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let pred_j = ranked[0].0;
        let hyp = &nb32[pred_j].0;

        if ref_norm.contains(&normalize_width(hyp)) {
            n_correct += 1;
            continue;
        }

        // Determine blame bucket
        let gold_in_k = (0..k).find(|&j| ref_norm.contains(&normalize_width(&nb32[j].0)));
        let gold_in_32 = (0..nb32.len()).find(|&j| ref_norm.contains(&normalize_width(&nb32[j].0)));

        let bucket: &'static str = if let Some(gj) = gold_in_k {
            // Pure Stage 2 LM top-1 (with same length term)
            let lm_best = (0..k)
                .max_by(|&a, &b| {
                    (lm_sc[a] + w_len * tlens[a]).total_cmp(&(lm_sc[b] + w_len * tlens[b]))
                })
                .unwrap_or(0);
            let lm_hit = ref_norm.contains(&normalize_width(&nb32[lm_best].0));
            let s1_hit = ref_norm.contains(&normalize_width(&nb32[0].0));

            let b = if lm_hit && !s1_hit {
                "D_CRUSHED_BY_S1"
            } else if s1_hit && !lm_hit {
                "E_OVERTURNED_BY_S2"
            } else {
                // Sub-classify F
                let r0 = &refs[0];
                if hira_count(hyp) > hira_count(r0) && kanji_count(hyp) < kanji_count(r0) {
                    f_kana_drift += 1;
                } else if kanji_count(hyp) > kanji_count(r0) && hira_count(hyp) < hira_count(r0) {
                    f_kanji_over += 1;
                } else if kanji_count(hyp) > 0 && kanji_count(r0) > 0 {
                    f_kanji_kanji += 1;
                } else {
                    f_other += 1;
                }
                "F_BOTH_WRONG"
            };
            let d_lm = lm_sc[gj] - lm_sc[pred_j];
            let d_v6 = nb32[gj].1 - nb32[pred_j].1;
            let ex = format!(
                "  #{idx} [{:?}] in=\"{inp}\" | hyp=\"{hyp}\" vs gold=\"{}\" (s1_rank={}, Δlm={d_lm:+.2}, Δv6={d_v6:+.2})",
                tags, refs[0], gj + 1
            );
            examples.entry(b).or_default().push(ex);
            b
        } else {
            let reach_raw = check_reachable_any(&g_raw, &refs, true);
            let reach_pruned = if reach_raw.reachable {
                check_reachable_any(&pg, &refs, true)
            } else {
                reach_raw.clone()
            };
            if !reach_raw.reachable {
                let ex = format!(
                    "  #{idx} [{:?}] in=\"{inp}\" | hyp=\"{hyp}\" vs gold=\"{}\" | missing=({} -> {})",
                    tags, refs[0], reach_raw.missing_reading, reach_raw.missing_surface
                );
                examples.entry("A_NOT_IN_RAW_LATTICE").or_default().push(ex);
                "A_NOT_IN_RAW_LATTICE"
            } else if !reach_pruned.reachable {
                let ex = format!(
                    "  #{idx} [{:?}] in=\"{inp}\" | hyp=\"{hyp}\" vs gold=\"{}\" | pruned=({} -> {})",
                    tags, refs[0], reach_pruned.missing_reading, reach_pruned.missing_surface
                );
                examples.entry("B_PRUNED_BY_NGRAM").or_default().push(ex);
                "B_PRUNED_BY_NGRAM"
            } else {
                let r_str = if let Some(r32) = gold_in_32 {
                    c_rank13_32 += 1;
                    format!("rank={}", r32 + 1)
                } else {
                    c_rank_gt32 += 1;
                    "rank>32".to_string()
                };
                let ex = format!(
                    "  #{idx} [{:?}] in=\"{inp}\" | hyp=\"{hyp}\" vs gold=\"{}\" ({r_str})",
                    tags, refs[0]
                );
                examples.entry("C_OUTSIDE_TOP12_S1").or_default().push(ex);
                "C_OUTSIDE_TOP12_S1"
            }
        };

        *counts.entry(bucket).or_insert(0) += 1;
        for t in &tags {
            *by_tag.entry(t.clone()).or_default().entry(bucket).or_insert(0) += 1;
        }
        let _ = i;
    }

    let n = arr.len();
    let n_miss = n - n_correct;
    println!("=== BLAME DECOMPOSITION ({dataset_path}, n={n}, K={k_ship}, LSE=4096) ===");
    println!(
        "Correct = {n_correct}/{n} ({:.2}%) | Misses = {n_miss}/{n} ({:.2}%)\n",
        100.0 * n_correct as f64 / n as f64,
        100.0 * n_miss as f64 / n as f64,
    );
    for (k_name, cnt) in &counts {
        println!(
            "  {k_name:24}: {:3} / {n_miss} misses ({:5.1}% of misses | {:5.2}% of all)",
            cnt,
            100.0 * *cnt as f64 / n_miss.max(1) as f64,
            100.0 * *cnt as f64 / n as f64,
        );
    }
    println!(
        "\n  [C breakdown] rank 13..32 = {c_rank13_32}, rank >32 = {c_rank_gt32}"
    );
    println!(
        "  [F breakdown] kanji-kanji={f_kanji_kanji}, kana_drift={f_kana_drift}, kanji_over={f_kanji_over}, other={f_other}"
    );

    println!("\n=== BY TAG (miss counts) ===");
    for (tag, map) in &by_tag {
        let tot: usize = map.values().sum();
        let a = map.get("A_NOT_IN_RAW_LATTICE").copied().unwrap_or(0);
        let b = map.get("B_PRUNED_BY_NGRAM").copied().unwrap_or(0);
        let c = map.get("C_OUTSIDE_TOP12_S1").copied().unwrap_or(0);
        let d = map.get("D_CRUSHED_BY_S1").copied().unwrap_or(0);
        let e = map.get("E_OVERTURNED_BY_S2").copied().unwrap_or(0);
        let f = map.get("F_BOTH_WRONG").copied().unwrap_or(0);
        println!(
            "  {tag:22}: miss={tot:3} | A(raw)={a:2} B(ng)={b:2} C(>K12)={c:2} | D(crushed)={d:2} E(overturn)={e:2} F(both)={f:2}"
        );
    }

    println!("\n=== REPRESENTATIVE EXAMPLES (up to 10 per bucket) ===");
    for (b, list) in &examples {
        println!("\n--- {b} ({} items) ---", list.len());
        for line in list.iter().take(10) {
            println!("{line}");
        }
    }
}
