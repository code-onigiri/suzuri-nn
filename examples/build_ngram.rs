//! 120Mトークン学習コーパス (`clm_train_120m.bin`) から Pure-Rust 表層 Unigram + Bigram (`SZNG0001`) を構築する。
//!
//! 2パス方式（$0・ローカルCPU ~15秒）:
//! - Pass 1: SKK 全語彙（送りなし＋送りあり活用展開）＋サブワード語彙の Bloom-guarded 高速出現頻度集計
//! - Pass 2: Pass 1 の Unigram Viterbi でコーパスを綺麗に単語分割し、真の分割済み Unigram + Bigram（＋`<NUM>`クラス）を集計
//!
//! 使い方:
//!   RUSTFLAGS="-C target-cpu=native" cargo run --release --example build_ngram -- \
//!     artifacts/data_v5/clm_train_120m.bin \
//!     artifacts/v5_g1/tokenizer.sztk \
//!     artifacts/skk_dicts/merged.utf8.skk \
//!     artifacts/v5_g1/ngram.szng \
//!     40000000

use std::collections::HashMap;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::time::Instant;

use suzuri_nn::candidate_gen::SkkDictStore;
use suzuri_nn::lattice::normalize_width;
use suzuri_nn::ngram::{SurfaceNgram, bos_hash, eos_hash, hash_bigram, hash_surface, num_class_hash};
use suzuri_nn::tokenizer::{TOKEN_BOS, TOKEN_EOS, Tokenizer};

const BLOOM_WORDS: usize = 1 << 21; // 2M * 64 bits = 128M bits = 16 MB
const BLOOM_MASK: usize = (BLOOM_WORDS * 64) - 1;

struct Bloom {
    bits: Vec<u64>,
}

impl Bloom {
    fn new() -> Self {
        Self {
            bits: vec![0u64; BLOOM_WORDS],
        }
    }
    #[inline]
    fn insert(&mut self, h: u64) {
        let i1 = (h as usize) & BLOOM_MASK;
        let i2 = ((h >> 23).wrapping_mul(0x9e3779b9) as usize) & BLOOM_MASK;
        self.bits[i1 >> 6] |= 1u64 << (i1 & 63);
        self.bits[i2 >> 6] |= 1u64 << (i2 & 63);
    }
    #[inline]
    fn maybe_contains(&self, h: u64) -> bool {
        let i1 = (h as usize) & BLOOM_MASK;
        if (self.bits[i1 >> 6] & (1u64 << (i1 & 63))) == 0 {
            return false;
        }
        let i2 = ((h >> 23).wrapping_mul(0x9e3779b9) as usize) & BLOOM_MASK;
        (self.bits[i2 >> 6] & (1u64 << (i2 & 63))) != 0
    }
}

#[inline]
fn hash_chars_step(mut h: u64, ch: char) -> u64 {
    const FNV_PRIME: u64 = 0x100000001b3;
    let mut buf = [0u8; 4];
    let s = ch.encode_utf8(&mut buf);
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

#[inline]
fn finalize_hash(h: u64) -> u64 {
    if h == 0 { 1 } else { h }
}

const FNV_OFFSET: u64 = 0xcbf29ce484222325;

fn build_vocab_hashes(skk: &SkkDictStore, tok: &Tokenizer) -> (HashMap<u64, u32>, Bloom) {
    let mut map: HashMap<u64, u32> = HashMap::with_capacity(800_000);
    let mut bloom = Bloom::new();

    let mut add = |s: &str| {
        let clen = s.chars().count();
        if clen == 0 || clen > 10 {
            return;
        }
        let h = hash_surface(s);
        if map.insert(h, 0).is_none() {
            bloom.insert(h);
        }
    };

    // 1. SKK 送りなし語彙
    skk.for_each_nasi_surface(|s| add(s));

    // 2. SKK 送りあり語幹 + 主要活用語尾（音便・意志形・仮定形・受身/使役まで網羅）
    const OKURI_ENDINGS: &[&str] = &[
        "い", "く", "き", "け", "こ", "さ", "し", "す", "せ", "そ",
        "ざ", "じ", "ず", "ぜ", "ぞ", "た", "ち", "つ", "て", "と",
        "だ", "で", "ど", "な", "に", "ぬ", "ね", "の", "ば", "び",
        "ぶ", "べ", "ぼ", "ま", "み", "む", "め", "も", "ら", "り",
        "る", "れ", "ろ", "わ", "う", "え", "お", "っ", "ん",
        "いた", "いて", "いたら", "いたり", "いだ", "いで", "いだら", "いだり",
        "った", "って", "ったら", "ったり", "んだ", "んで", "んだら", "んだり",
        "した", "して", "したら", "じた", "じて", "じる", "じれば",
        "たす", "たした", "たして", "たせば", "かす", "かした", "かして",
        "ける", "けた", "けて", "げる", "げた", "げて", "てる", "てた", "てて",
        "でる", "でた", "でて", "ねる", "ねた", "ねて", "べる", "べた", "べて",
        "める", "めた", "めて", "れる", "れた", "れて", "れば",
        "こう", "そう", "とう", "のう", "ぼう", "もう", "ろう", "おう",
        "けば", "げば", "せば", "てば", "ねば", "べば", "めば", "えば",
        "かった", "くて", "くない", "ければ", "なく", "なかった",
        "わない", "かない", "がない", "さない", "たない", "ばない", "まない", "らない", "じない", "でない",
        "ます", "きます", "ぎます", "します", "ちます", "にます", "びます", "みます", "ります", "じます", "でます",
        "られる", "らせる", "せる", "させる", "ちゃっ", "じゃっ",
    ];
    let mut buf = String::with_capacity(32);
    skk.for_each_ari_stem(|stem_surf| {
        if stem_surf.chars().count() > 6 {
            return;
        }
        for &ok in OKURI_ENDINGS {
            buf.clear();
            buf.push_str(stem_surf);
            buf.push_str(ok);
            add(&buf);
        }
    });

    // 3. Tokenizer 全サブワード語彙（頻出ひらがな機能語・カタカナ語・熟語を網羅）
    for piece in tok.subword_pieces() {
        if let Ok(s) = std::str::from_utf8(piece) {
            add(s);
        }
    }

    // 4. 基本ひらがな・記号・アルファベット1文字
    for cp in 0x3041u32..=0x3096 {
        if let Some(c) = char::from_u32(cp) {
            let mut s = [0u8; 4];
            add(c.encode_utf8(&mut s));
        }
    }
    for s in ["、", "。", "「", "」", "（", "）", "・", "！", "？", "ー", "%", "°", "℃", "+", "-", "/", ":", "!", "?"] {
        add(s);
    }

    (map, bloom)
}

fn load_sentences_from_bin(
    bin_path: &Path,
    tok: &Tokenizer,
    max_tokens: usize,
) -> Vec<String> {
    let f = File::open(bin_path).expect("open clm bin");
    let mut r = BufReader::new(f);
    let mut raw_bytes = vec![0u8; max_tokens * 2];
    let n_bytes = {
        let mut total = 0usize;
        while total < raw_bytes.len() {
            let k = r.read(&mut raw_bytes[total..]).unwrap_or(0);
            if k == 0 {
                break;
            }
            total += k;
        }
        total
    };
    let n_tok = n_bytes / 2;
    let mut sentences: Vec<String> = Vec::with_capacity(n_tok / 16);
    let mut cur_bytes: Vec<u8> = Vec::with_capacity(512);

    let flush_buf = |buf: &mut Vec<u8>, out: &mut Vec<String>| {
        if buf.is_empty() {
            return;
        }
        let text = String::from_utf8_lossy(buf);
        let norm = normalize_width(&text);
        for line in norm.split('\n') {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            // 「。」で文分割しつつ句点も保持
            let mut start = 0usize;
            for (idx, ch) in line.char_indices() {
                if ch == '。' {
                    let end = idx + ch.len_utf8();
                    let seg = &line[start..end];
                    if !seg.is_empty() && seg.chars().count() <= 200 {
                        out.push(seg.to_string());
                    }
                    start = end;
                }
            }
            if start < line.len() {
                let seg = &line[start..];
                if !seg.is_empty() && seg.chars().count() <= 200 {
                    out.push(seg.to_string());
                }
            }
        }
        buf.clear();
    };

    for i in 0..n_tok {
        let tid = u16::from_le_bytes([raw_bytes[i * 2], raw_bytes[i * 2 + 1]]) as u32;
        if tid == TOKEN_BOS || tid == TOKEN_EOS {
            flush_buf(&mut cur_bytes, &mut sentences);
            continue;
        }
        if let Some(bs) = tok.token_bytes(tid) {
            cur_bytes.extend_from_slice(bs);
        }
    }
    flush_buf(&mut cur_bytes, &mut sentences);
    sentences
}

fn load_sentences_from_txt(txt_path: &Path, max_sents: usize) -> Vec<String> {
    let f = File::open(txt_path).expect("open txt");
    let reader = BufReader::new(f);
    let mut out = Vec::with_capacity(max_sents.min(4_000_000));
    for line in reader.lines().map_while(Result::ok) {
        let s = normalize_width(line.trim());
        let cl = s.chars().count();
        if (2..=200).contains(&cl) {
            out.push(s);
            if out.len() >= max_sents {
                break;
            }
        }
    }
    out
}

fn is_kata_char(c: char) -> bool {
    matches!(c as u32, 0x30A1..=0x30F6 | 0x30FC)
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
    let skk_path = args
        .get(3)
        .map(String::as_str)
        .unwrap_or("artifacts/skk_dicts/merged.utf8.skk");
    let out_path = args
        .get(4)
        .map(String::as_str)
        .unwrap_or("artifacts/v5_g1/ngram.szng");
    let max_tokens: usize = args
        .get(5)
        .and_then(|s| s.parse().ok())
        .unwrap_or(40_000_000);
    let max_uni: usize = args
        .get(6)
        .and_then(|s| s.parse().ok())
        .unwrap_or(300_000);
    let max_bi: usize = args
        .get(7)
        .and_then(|s| s.parse().ok())
        .unwrap_or(750_000);

    let t0 = Instant::now();
    let tok = Tokenizer::read_from(BufReader::new(File::open(tok_path).expect("open tokenizer")))
        .expect("load tokenizer");
    let skk = SkkDictStore::load_utf8(Path::new(skk_path)).expect("load skk");
    let (mut seed_counts, bloom) = build_vocab_hashes(&skk, &tok);
    eprintln!(
        "[build_ngram] Vocab={} hashes built in {:.2}s",
        seed_counts.len(),
        t0.elapsed().as_secs_f64()
    );

    let t1 = Instant::now();
    let sentences = if bin_path.ends_with(".txt") {
        load_sentences_from_txt(Path::new(bin_path), max_tokens)
    } else {
        load_sentences_from_bin(Path::new(bin_path), &tok, max_tokens)
    };
    let total_chars: usize = sentences.iter().map(|s| s.chars().count()).sum();
    eprintln!(
        "[build_ngram] Decoded {} tokens -> {} sentences ({:.1}M chars) in {:.2}s",
        max_tokens,
        sentences.len(),
        total_chars as f64 / 1e6,
        t1.elapsed().as_secs_f64()
    );

    // ---- Pass 1: 高速部分文字列頻度集計 ----
    let t2 = Instant::now();
    let mut seed_total: u64 = 0;
    let mut chars_buf: Vec<char> = Vec::with_capacity(256);
    for sent in &sentences {
        chars_buf.clear();
        chars_buf.extend(sent.chars());
        let n = chars_buf.len();
        for i in 0..n {
            let max_l = 10usize.min(n - i);
            let mut h = FNV_OFFSET;
            for l in 0..max_l {
                h = hash_chars_step(h, chars_buf[i + l]);
                let fh = finalize_hash(h);
                if bloom.maybe_contains(fh)
                    && let Some(cnt) = seed_counts.get_mut(&fh)
                {
                    *cnt = cnt.saturating_add(1);
                    seed_total += 1;
                }
            }
        }
    }
    let seed_denom = (seed_total as f64) + 1.0;
    let mut seed_cost: HashMap<u64, f32> = HashMap::with_capacity(seed_counts.len() / 2);
    for (h, cnt) in seed_counts {
        if cnt > 0 {
            let nlp = -((cnt as f64 + 0.5) / seed_denom).ln() as f32;
            seed_cost.insert(h, nlp);
        }
    }
    eprintln!(
        "[build_ngram] Pass 1 done in {:.2}s: {} attested vocab entries",
        t2.elapsed().as_secs_f64(),
        seed_cost.len()
    );

    // ---- Pass 2: Unigram Viterbi 分割 → 真の分割済み Unigram + Bigram 集計 ----
    let t3 = Instant::now();
    let bos_h = bos_hash();
    let eos_h = eos_hash();
    let num_h = num_class_hash();

    let mut uni_cnt: HashMap<u64, u32> = HashMap::with_capacity(400_000);
    let mut bi_cnt: HashMap<(u64, u64), u32> = HashMap::with_capacity(2_500_000);
    let mut total_words: u64 = 0;

    let mut dp_cost: Vec<f32> = Vec::with_capacity(256);
    let mut dp_prev: Vec<usize> = Vec::with_capacity(256);
    let mut dp_hash: Vec<u64> = Vec::with_capacity(256);
    let mut dp_is_num: Vec<bool> = Vec::with_capacity(256);
    let mut word_seq: Vec<(u64, bool)> = Vec::with_capacity(128);

    const INF: f32 = 1e20;
    const BOUNDARY_PEN: f32 = 1.4;

    for sent in &sentences {
        chars_buf.clear();
        chars_buf.extend(sent.chars());
        let n = chars_buf.len();
        if n == 0 {
            continue;
        }
        dp_cost.clear();
        dp_cost.resize(n + 1, INF);
        dp_prev.clear();
        dp_prev.resize(n + 1, 0);
        dp_hash.clear();
        dp_hash.resize(n + 1, 0);
        dp_is_num.clear();
        dp_is_num.resize(n + 1, false);
        dp_cost[0] = 0.0;

        for i in 0..n {
            let base = dp_cost[i];
            if base >= INF * 0.5 {
                continue;
            }
            // 1. 連続算用数字を1語にまとめる（<NUM> クラス兼用）
            if chars_buf[i].is_ascii_digit() {
                let mut j = i + 1;
                while j < n && chars_buf[j].is_ascii_digit() && j - i < 12 {
                    j += 1;
                }
                let mut h = FNV_OFFSET;
                for &c in &chars_buf[i..j] {
                    h = hash_chars_step(h, c);
                }
                let fh = finalize_hash(h);
                let c = base + 8.5 + BOUNDARY_PEN;
                if c < dp_cost[j] {
                    dp_cost[j] = c;
                    dp_prev[j] = i;
                    dp_hash[j] = fh;
                    dp_is_num[j] = true;
                }
            }

            // 2. 語彙マッチ（len 1..=10）
            let max_l = 10usize.min(n - i);
            let mut h = FNV_OFFSET;
            let mut matched_1 = false;
            for l in 0..max_l {
                h = hash_chars_step(h, chars_buf[i + l]);
                let fh = finalize_hash(h);
                if bloom.maybe_contains(fh)
                    && let Some(&sc) = seed_cost.get(&fh)
                {
                    // 複数文字語を軽く優先して単漢字・1字分解を抑制
                    let c = base + sc + BOUNDARY_PEN;
                    let end = i + l + 1;
                    if c < dp_cost[end] {
                        dp_cost[end] = c;
                        dp_prev[end] = i;
                        dp_hash[end] = fh;
                        dp_is_num[end] = false;
                    }
                    if l == 0 {
                        matched_1 = true;
                    }
                }
            }

            // 3. 未登録カタカナ連続（外来語）
            if is_kata_char(chars_buf[i]) {
                let mut j = i + 1;
                while j < n && is_kata_char(chars_buf[j]) && j - i < 12 {
                    j += 1;
                }
                if j - i >= 2 {
                    let mut kh = FNV_OFFSET;
                    for &c in &chars_buf[i..j] {
                        kh = hash_chars_step(kh, c);
                    }
                    let fh = finalize_hash(kh);
                    let c = base + 12.5 + BOUNDARY_PEN;
                    if c < dp_cost[j] {
                        dp_cost[j] = c;
                        dp_prev[j] = i;
                        dp_hash[j] = fh;
                        dp_is_num[j] = false;
                    }
                }
            }

            // 4. 1文字フォールバック
            if !matched_1 {
                let fh = finalize_hash(hash_chars_step(FNV_OFFSET, chars_buf[i]));
                let c = base + 16.5 + BOUNDARY_PEN;
                if c < dp_cost[i + 1] {
                    dp_cost[i + 1] = c;
                    dp_prev[i + 1] = i;
                    dp_hash[i + 1] = fh;
                    dp_is_num[i + 1] = false;
                }
            }
        }

        // バックトラックして単語列復元
        word_seq.clear();
        let mut cur = n;
        while cur > 0 {
            word_seq.push((dp_hash[cur], dp_is_num[cur]));
            cur = dp_prev[cur];
        }
        word_seq.reverse();

        // Unigram + Bigram カウント
        let mut prev_h = bos_h;
        let mut prev_is_num = false;
        *uni_cnt.entry(bos_h).or_insert(0) += 1;
        for &(wh, is_num) in &word_seq {
            total_words += 1;
            *uni_cnt.entry(wh).or_insert(0) += 1;
            *bi_cnt.entry((prev_h, wh)).or_insert(0) += 1;
            if is_num {
                *uni_cnt.entry(num_h).or_insert(0) += 1;
                *bi_cnt.entry((prev_h, num_h)).or_insert(0) += 1;
            }
            if prev_is_num {
                *bi_cnt.entry((num_h, wh)).or_insert(0) += 1;
            }
            prev_h = wh;
            prev_is_num = is_num;
        }
        *bi_cnt.entry((prev_h, eos_h)).or_insert(0) += 1;

        // メモリ膨張防止: 低頻度 bigram が増えすぎたら途中刈り込み
        if bi_cnt.len() > 5_000_000 {
            bi_cnt.retain(|_, v| *v >= 2);
        }
    }
    eprintln!(
        "[build_ngram] Pass 2 done in {:.2}s: total_words={:.1}M, raw_uni={}, raw_bi={}",
        t3.elapsed().as_secs_f64(),
        total_words as f64 / 1e6,
        uni_cnt.len(),
        bi_cnt.len()
    );

    // ---- Unigram / Bigram 確率化・枝刈り・保存 ----
    let v_size = uni_cnt.len() as f64;
    let uni_denom = (total_words as f64) + 0.5 * v_size;
    let default_oov_cost = -((0.5) / uni_denom).ln() as f32;

    let mut uni_vec: Vec<(u64, u32)> = uni_cnt
        .iter()
        .filter(|&(_, &c)| c >= 2)
        .map(|(&h, &c)| (h, c))
        .collect();
    uni_vec.sort_by(|a, b| b.1.cmp(&a.1));
    uni_vec.truncate(max_uni);
    let uni_pairs: Vec<(u64, f32)> = uni_vec
        .iter()
        .map(|&(h, c)| {
            let nlp = -((c as f64 + 0.5) / uni_denom).ln() as f32;
            (h, nlp)
        })
        .collect();

    let mut bi_vec: Vec<((u64, u64), u32)> = bi_cnt
        .into_iter()
        .filter(|&(_, c)| c >= 4)
        .collect();
    bi_vec.sort_by(|a, b| b.1.cmp(&a.1));
    bi_vec.truncate(max_bi);

    let bi_pairs: Vec<(u64, f32)> = bi_vec
        .into_iter()
        .filter_map(|((ph, ch), bc)| {
            let pc = *uni_cnt.get(&ph)? as f64;
            if pc < 1.0 {
                return None;
            }
            let nlp = -((bc as f64 + 0.1) / (pc + 1.0)).ln() as f32;
            Some((hash_bigram(ph, ch), nlp))
        })
        .collect();

    SurfaceNgram::save_to_file(out_path, total_words, default_oov_cost, &uni_pairs, &bi_pairs)
        .expect("save ngram.szng");
    let file_mb = std::fs::metadata(out_path).map(|m| m.len() as f64 / 1048576.0).unwrap_or(0.0);
    eprintln!(
        "[build_ngram] Saved {} ({:.2} MB): {} unigrams, {} bigrams, oov={:.2} nats | total {:.2}s",
        out_path,
        file_mb,
        uni_pairs.len(),
        bi_pairs.len(),
        default_oov_cost,
        t0.elapsed().as_secs_f64()
    );
}
