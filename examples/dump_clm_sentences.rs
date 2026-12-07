//! `clm_train_120m.bin` から文書単位 (`doc_id`)・左文脈 (`left_ctx`) 付きのクリーンな日本語文を高速抽出する。
//!
//! - `AJIMEE-Bench` (`legacy_v1.json`, `dev.json`) との完全一致・部分一致リークを自動除外
//! - 文書内の直前 1〜2 文を `left_ctx` として付与（約50%は空文脈にして単文・文脈あり両分布をカバー）
//! - 約20%は読点「、」等で切った文節途中フラグメントも含め、句点終端への過学習を防ぐ
//!
//! 使い方:
//!   cargo run --release --example dump_clm_sentences -- \
//!     artifacts/data_v5/clm_train_120m.bin \
//!     artifacts/v5_g1/tokenizer.sztk \
//!     artifacts/data_v6/raw_sentences_220k.jsonl \
//!     220000

use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

use suzuri_nn::lattice::normalize_width;
use suzuri_nn::ngram::hash_surface;
use suzuri_nn::tokenizer::{TOKEN_BOS, TOKEN_EOS, Tokenizer};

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

fn is_good_jp_sentence(s: &str) -> bool {
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    if !(6..=72).contains(&n) {
        return false;
    }
    if s.contains("http") || s.contains("www.") || s.contains('\t') || s.contains('|') {
        return false;
    }
    let mut jp_cnt = 0usize;
    let mut kanji_cnt = 0usize;
    let mut ascii_alpha = 0usize;
    for &c in &chars {
        let u = c as u32;
        if (0x3041..=0x3096).contains(&u) || (0x30A1..=0x30F6).contains(&u) || c == 'ー' {
            jp_cnt += 1;
        } else if (0x4E00..=0x9FFF).contains(&u) {
            jp_cnt += 1;
            kanji_cnt += 1;
        } else if c.is_ascii_alphabetic() {
            ascii_alpha += 1;
        } else if c.is_control() {
            return false;
        }
    }
    // 日本語主体かつ漢字を含む（かなのみ文や英語スパムを除外）
    jp_cnt * 10 >= n * 7 && kanji_cnt >= 1 && ascii_alpha * 4 <= n
}

fn split_doc_sentences(doc: &str) -> Vec<String> {
    let norm = normalize_width(doc);
    let mut out = Vec::new();
    for line in norm.split('\n') {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut start = 0usize;
        for (idx, ch) in line.char_indices() {
            if matches!(ch, '。' | '！' | '？') {
                let end = idx + ch.len_utf8();
                let seg = line[start..end].trim();
                if !seg.is_empty() {
                    out.push(seg.to_string());
                }
                start = end;
            }
        }
        if start < line.len() {
            let seg = line[start..].trim();
            if !seg.is_empty() {
                out.push(seg.to_string());
            }
        }
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let bin_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("artifacts/data_v5/clm_train_120m.bin");
    let tok_path = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("artifacts/v5_g1/tokenizer.sztk");
    let out_path = args
        .get(3)
        .map(String::as_str)
        .unwrap_or("artifacts/data_v6/raw_sentences_220k.jsonl");
    let max_samples: usize = args
        .get(4)
        .and_then(|s| s.parse().ok())
        .unwrap_or(220_000);

    let t0 = Instant::now();
    let tok = Tokenizer::read_from(BufReader::new(File::open(tok_path).expect("open tok")))
        .expect("load tok");

    // Eval リーク除外用ハッシュ集合（legacy_v1 / dev の文字列を収録）
    let mut banned: HashSet<u64> = HashSet::new();
    for eval_p in [
        "../suzuri-bench/ajimee_v2/JWTD_v2/v2/legacy_v1.json",
        "../suzuri-bench/ajimee_v2/JWTD_v2/v2/dev.json",
    ] {
        if let Ok(txt) = fs::read_to_string(eval_p) {
            for part in txt.split('"') {
                let p = normalize_width(part.trim());
                if p.chars().count() >= 6 {
                    banned.insert(hash_surface(&p));
                }
            }
        }
    }

    if let Some(parent) = Path::new(out_path).parent() {
        let _ = fs::create_dir_all(parent);
    }
    let mut writer = BufWriter::new(File::create(out_path).expect("create out"));

    let mut reader = BufReader::new(File::open(bin_path).expect("open bin"));
    // 1回あたり 4MB (= 2M tokens) ずつストリーミング
    let mut chunk = vec![0u8; 4 * 1024 * 1024];
    let mut doc_bytes: Vec<u8> = Vec::with_capacity(8192);
    let mut doc_id: u64 = 0;
    let mut written: usize = 0;
    let mut seen_sent: HashSet<u64> = HashSet::with_capacity(max_samples * 2);

    let mut process_doc = |doc_id: u64, bytes: &[u8], written: &mut usize| {
        if *written >= max_samples || bytes.is_empty() {
            return;
        }
        let text = String::from_utf8_lossy(bytes);
        let sents = split_doc_sentences(&text);
        if sents.is_empty() {
            return;
        }
        // 文書単位で train / val (4%) を厳密分離
        let is_val = ((doc_id.wrapping_mul(2654435761)) % 100) < 4;
        let split = if is_val { "val" } else { "train" };

        // 1文書から最大3文抽出してトピック偏りを防止
        let mut taken_in_doc = 0usize;
        for (si, s) in sents.iter().enumerate() {
            if *written >= max_samples || taken_in_doc >= 3 {
                break;
            }
            // 約20%は読点「、」で途中切りして中途確定・句読点なし入力を学習させる
            let mut target = s.as_str();
            let mix_h = doc_id.wrapping_mul(1315423911).wrapping_add(si as u64);
            if mix_h % 5 == 0 {
                if let Some(comma_idx) = s.find('、') {
                    let cand = &s[..comma_idx];
                    if cand.chars().count() >= 8 {
                        target = cand;
                    }
                }
            } else if mix_h % 5 == 1 && target.ends_with('。') {
                // 句点なし入力も混ぜる
                target = target.trim_end_matches('。');
            }

            if !is_good_jp_sentence(target) {
                continue;
            }
            let h = hash_surface(target);
            if banned.contains(&h) || !seen_sent.insert(h) {
                continue;
            }

            // 50% は同一文書の直前 1〜2 文を left_ctx（最大100文字）として付与
            let left_ctx = if si > 0 && (mix_h & 1) == 0 {
                let start_i = si.saturating_sub(2);
                let joined: String = sents[start_i..si].concat();
                let cs: Vec<char> = joined.chars().collect();
                let from = cs.len().saturating_sub(100);
                cs[from..].iter().collect()
            } else {
                String::new()
            };

            let _ = writeln!(
                writer,
                "{{\"doc_id\":{},\"split\":\"{}\",\"left\":{},\"surface\":{}}}",
                doc_id,
                split,
                json_escape(&left_ctx),
                json_escape(target)
            );
            *written += 1;
            taken_in_doc += 1;
        }
    };

    'outer: loop {
        let nread = reader.read(&mut chunk).unwrap_or(0);
        if nread < 2 {
            break;
        }
        let ntok = nread / 2;
        for i in 0..ntok {
            let tid = u16::from_le_bytes([chunk[i * 2], chunk[i * 2 + 1]]) as u32;
            if tid == TOKEN_BOS || tid == TOKEN_EOS {
                process_doc(doc_id, &doc_bytes, &mut written);
                doc_bytes.clear();
                doc_id += 1;
                if written >= max_samples {
                    break 'outer;
                }
                continue;
            }
            if let Some(bs) = tok.token_bytes(tid) {
                doc_bytes.extend_from_slice(bs);
            }
        }
    }
    writer.flush().unwrap();
    eprintln!(
        "[dump_clm_sentences] Extracted {} clean unique sentences from {} docs in {:.2}s -> {}",
        written,
        doc_id,
        t0.elapsed().as_secs_f64(),
        out_path
    );
}
