//! Pure-Rust かな漢字変換ラティス構築・到達性(Oracle) DP・安価コスト後ろ向きViterbi＋前方Lazy A* K-Best。
//!
//! ニューラル推論やトークナイズをラティス構築から完全に切り離し、
//! - 厳密到達性 DP (Oracle / 最小欠落区間)
//! - DAG Oracle MinCER
//! - 接続クラス＋辞書頻度＋構造コストによる高速後ろ向き Viterbi ＋ 前方 Lazy A*（異表記 K-Best）
//! を 1–3 ms/文・外部クレート 0 で実行する。

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

use crate::candidate_gen::SkkDictStore;
use crate::decoder::{hiragana_to_katakana, is_hiragana_or_prolong, katakana_to_hiragana, try_kana_to_arabic};
use crate::dict_cache::DictEmbeddingCache;
use crate::types::is_cjk_ideograph;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeOrigin {
    SkkNasi,
    SkkOkuri,
    HiraPass,
    KataPass,
    ArabicNum,
    AsciiLetter,
    RawCopy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ConnClass {
    Bos = 0,
    KanjiWord = 1,
    SingleKanji = 2,
    VerbAdjOkuri = 3,
    HiraFunc = 4,
    Katakana = 5,
    Number = 6,
    AsciiAlpha = 7,
    Punct = 8,
}

pub const NUM_CONN_CLASSES: usize = 9;

#[derive(Debug, Clone)]
pub struct RawLatticeEdge {
    pub end: usize,
    pub surface: String,
    pub origin: EdgeOrigin,
    pub cls: ConnClass,
    pub skk_rank: Option<usize>,
    pub freq_prior: f32,
    pub dict_prior: f32,
}

#[derive(Debug, Clone)]
pub struct LatticeGraph {
    pub raw_chars: Vec<char>,
    pub hira_chars: Vec<char>,
    pub edges: Vec<Vec<RawLatticeEdge>>,
}

impl LatticeGraph {
    pub fn len(&self) -> usize {
        self.hira_chars.len()
    }

    pub fn is_empty(&self) -> bool {
        self.hira_chars.is_empty()
    }

    pub fn total_edges(&self) -> usize {
        self.edges.iter().map(|v| v.len()).sum()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KataMode {
    /// カタカナ自動転写なし（辞書由来のみ）
    None,
    /// 現行 `decoder.rs` 規約（`'ー'`含み len 2..=8、または len 3..=6）
    CurrentHeuristic,
    /// 2..=12文字カタカナ（外来語・2文字カタカナ対応）＋1文字フォールバック
    Full1CharAndRuns,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumMode {
    None,
    LegacyV1,
    StrictV2,
}

#[derive(Debug, Clone)]
pub struct LatticePolicy {
    pub name: &'static str,
    pub max_word_chars: usize,
    pub skk_gen_cap: usize,
    pub span_cand_cap: usize,
    pub allow_hira_max_len: usize,
    pub kata_mode: KataMode,
    pub num_mode: NumMode,
    pub allow_ascii_letter: bool,
    pub allow_mixed_skk: bool,
}

impl LatticePolicy {
    pub fn dict_copy_unlimited() -> Self {
        Self {
            name: "dict_copy_unlim",
            max_word_chars: usize::MAX,
            skk_gen_cap: usize::MAX,
            span_cand_cap: usize::MAX,
            allow_hira_max_len: 1,
            kata_mode: KataMode::None,
            num_mode: NumMode::None,
            allow_ascii_letter: false,
            allow_mixed_skk: false,
        }
    }

    pub fn current_rules_unlimited() -> Self {
        Self {
            name: "curr_rules_unlim",
            max_word_chars: usize::MAX,
            skk_gen_cap: usize::MAX,
            span_cand_cap: usize::MAX,
            allow_hira_max_len: 4,
            kata_mode: KataMode::CurrentHeuristic,
            num_mode: NumMode::LegacyV1,
            allow_ascii_letter: false,
            allow_mixed_skk: false,
        }
    }

    pub fn full_rules_unlimited() -> Self {
        Self {
            name: "full_rules_unlim",
            max_word_chars: usize::MAX,
            skk_gen_cap: usize::MAX,
            span_cand_cap: usize::MAX,
            allow_hira_max_len: 4,
            kata_mode: KataMode::Full1CharAndRuns,
            num_mode: NumMode::StrictV2,
            allow_ascii_letter: true,
            allow_mixed_skk: true,
        }
    }

    pub fn current_len10_only() -> Self {
        Self {
            name: "curr_len10",
            max_word_chars: 10,
            skk_gen_cap: usize::MAX,
            span_cand_cap: usize::MAX,
            allow_hira_max_len: 4,
            kata_mode: KataMode::CurrentHeuristic,
            num_mode: NumMode::LegacyV1,
            allow_ascii_letter: false,
            allow_mixed_skk: false,
        }
    }

    pub fn current_len10_cap32() -> Self {
        Self {
            name: "curr_len10_c32",
            max_word_chars: 10,
            skk_gen_cap: 32,
            span_cand_cap: usize::MAX,
            allow_hira_max_len: 4,
            kata_mode: KataMode::CurrentHeuristic,
            num_mode: NumMode::LegacyV1,
            allow_ascii_letter: false,
            allow_mixed_skk: false,
        }
    }

    pub fn current_exact_caps() -> Self {
        Self {
            name: "curr_exact_c8",
            max_word_chars: 10,
            skk_gen_cap: 32,
            span_cand_cap: 8,
            allow_hira_max_len: 4,
            kata_mode: KataMode::CurrentHeuristic,
            num_mode: NumMode::LegacyV1,
            allow_ascii_letter: false,
            allow_mixed_skk: false,
        }
    }

    // ---- Step 0-B 段階アブレーション用ポリシー ----

    pub fn step0b_num_v2() -> Self {
        Self {
            name: "s0b_1_numv2",
            num_mode: NumMode::StrictV2,
            ..Self::current_exact_caps()
        }
    }

    pub fn step0b_ascii() -> Self {
        Self {
            name: "s0b_2_ascii",
            allow_ascii_letter: true,
            ..Self::step0b_num_v2()
        }
    }

    pub fn step0b_kata_mixed() -> Self {
        Self {
            name: "s0b_3_kata_mix",
            kata_mode: KataMode::Full1CharAndRuns,
            allow_mixed_skk: true,
            ..Self::step0b_ascii()
        }
    }

    /// Step 0-B 推奨凍結ポリシー（SKK全候補頻度ソート後 top-16・最長16文字・全規則有効）
    pub fn step0b_full_c16() -> Self {
        Self {
            name: "s0b_4_freq_c16",
            max_word_chars: 16,
            skk_gen_cap: usize::MAX,
            span_cand_cap: 16,
            ..Self::step0b_kata_mixed()
        }
    }
}

/// 公式 `AJIMEE-Bench/utils.py:normalize_width` と完全一致する幅正規化（`FF01..=FF5E` → 半角）。
pub fn normalize_width(s: &str) -> String {
    s.chars()
        .map(|c| {
            let u = c as u32;
            if (0xFF01..=0xFF5E).contains(&u) {
                char::from_u32(u - 0xFEE0).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

fn parse_single_digit(sub: &str) -> Option<u64> {
    match sub {
        "ぜろ" | "れい" => Some(0),
        "いち" | "いっ" => Some(1),
        "に" => Some(2),
        "さん" => Some(3),
        "よん" | "し" | "よ" => Some(4),
        "ご" => Some(5),
        "ろく" | "ろっ" => Some(6),
        "なな" | "しち" => Some(7),
        "はち" | "はっ" => Some(8),
        "きゅう" | "く" => Some(9),
        _ => None,
    }
}

/// 厳密降順検査付きかな数詞パーサ v2（0〜9999万・4桁年号・`ひゃっ`促音・1文字数字対応、`じゅうじゅう`等を拒否）。
pub fn try_kana_to_arabic_v2(sub: &str) -> Option<String> {
    let char_len = sub.chars().count();
    if char_len == 0 || char_len > 24 {
        return None;
    }
    if let Some(d) = parse_single_digit(sub) {
        return Some(d.to_string());
    }

    // 万で最大2ブロック分割
    if let Some((hi_s, lo_s)) = sub.split_once("まん") {
        let hi = if hi_s.is_empty() {
            1u64
        } else {
            parse_single_digit(hi_s)
                .filter(|&d| d > 0)
                .or_else(|| parse_under_10000(hi_s))?
        };
        let lo = if lo_s.is_empty() {
            0u64
        } else {
            parse_single_digit(lo_s).or_else(|| parse_under_10000(lo_s))?
        };
        let total = hi.checked_mul(10_000)?.checked_add(lo)?;
        return Some(total.to_string());
    }

    let val = parse_under_10000(sub)?;
    if val == 0 {
        return None;
    }
    Some(val.to_string())
}

fn parse_under_10000(mut s: &str) -> Option<u64> {
    if s.is_empty() {
        return None;
    }
    let digits: [(&str, u64); 16] = [
        ("きゅう", 9),
        ("いち", 1),
        ("いっ", 1),
        ("さん", 3),
        ("よん", 4),
        ("ろく", 6),
        ("ろっ", 6),
        ("なな", 7),
        ("しち", 7),
        ("はち", 8),
        ("はっ", 8),
        ("に", 2),
        ("し", 4),
        ("よ", 4),
        ("ご", 5),
        ("く", 9),
    ];
    let units: [(&str, u64); 11] = [
        ("せん", 1000),
        ("ぜん", 1000),
        ("ひゃく", 100),
        ("びゃく", 100),
        ("ぴゃく", 100),
        ("ひゃっ", 100),
        ("びゃっ", 100),
        ("ぴゃっ", 100),
        ("じゅう", 10),
        ("じゅっ", 10),
        ("じっ", 10),
    ];

    let mut total: u64 = 0;
    let mut cur: Option<u64> = None;
    let mut last_unit: u64 = u64::MAX; // 厳密降順ガード（1000 -> 100 -> 10）
    let mut matched_unit = false;

    while !s.is_empty() {
        let mut progressed = false;
        for &(u_str, u_val) in &units {
            if let Some(rest) = s.strip_prefix(u_str) {
                if u_val >= last_unit {
                    return None; // 単位の重複・逆順（例: じゅうじゅう）を拒否
                }
                // 促音終わり単位（ひゃっ/じゅっ）は末尾のみ許可
                if u_str.ends_with('っ') && !rest.is_empty() {
                    return None;
                }
                let mul = cur.take().unwrap_or(1);
                total = total.checked_add(mul.checked_mul(u_val)?)?;
                last_unit = u_val;
                matched_unit = true;
                s = rest;
                progressed = true;
                break;
            }
        }
        if progressed {
            continue;
        }
        if cur.is_none() {
            for &(d_str, d_val) in &digits {
                if let Some(rest) = s.strip_prefix(d_str) {
                    // 促音数字（いっ/ろっ/はっ）は末尾の助数詞音便（18歳=じゅうはっさい等）または単位直前を許可
                    cur = Some(d_val);
                    s = rest;
                    progressed = true;
                    break;
                }
            }
        }
        if !progressed {
            return None;
        }
    }

    if !matched_unit {
        return None;
    }
    if let Some(d) = cur {
        total = total.checked_add(d)?;
    }
    Some(total)
}

/// 標準的な英語アルファベット26文字＋英語数字のかな読み（決定論的テーブル、ハルシネーション0）。
pub fn try_kana_to_ascii(sub: &str) -> Option<&'static str> {
    match sub {
        "えー" | "えい" => Some("A"),
        "びー" => Some("B"),
        "しー" => Some("C"),
        "でぃー" => Some("D"),
        "いー" => Some("E"),
        "えふ" => Some("F"),
        "じー" => Some("G"),
        "えいち" => Some("H"),
        "あい" => Some("I"),
        "じぇー" | "じぇい" => Some("J"),
        "けー" | "けい" => Some("K"),
        "える" => Some("L"),
        "えむ" => Some("M"),
        "えぬ" => Some("N"),
        "おー" => Some("O"),
        "ぴー" => Some("P"),
        "きゅー" => Some("Q"),
        "あーる" => Some("R"),
        "えす" => Some("S"),
        "てぃー" => Some("T"),
        "ゆー" => Some("U"),
        "ぶい" | "ゔぃー" => Some("V"),
        "だぶりゅー" | "だぶりゅう" => Some("W"),
        "えっくす" => Some("X"),
        "わい" => Some("Y"),
        "ぜっと" | "ぜっど" => Some("Z"),
        "わん" => Some("1"),
        "つー" => Some("2"),
        "すりー" => Some("3"),
        "ふぉー" => Some("4"),
        "ふぁいぶ" => Some("5"),
        "しっくす" => Some("6"),
        "せぶん" => Some("7"),
        "えいと" => Some("8"),
        "ないん" => Some("9"),
        _ => None,
    }
}

pub fn classify_edge(surface: &str, origin: EdgeOrigin) -> ConnClass {
    match origin {
        EdgeOrigin::SkkOkuri => ConnClass::VerbAdjOkuri,
        EdgeOrigin::HiraPass => ConnClass::HiraFunc,
        EdgeOrigin::KataPass => ConnClass::Katakana,
        EdgeOrigin::ArabicNum => ConnClass::Number,
        EdgeOrigin::AsciiLetter => {
            if surface.chars().all(|c| c.is_ascii_digit()) {
                ConnClass::Number
            } else {
                ConnClass::AsciiAlpha
            }
        }
        EdgeOrigin::RawCopy => {
            if surface.chars().all(|c| c.is_ascii_digit()) {
                ConnClass::Number
            } else if surface.chars().all(|c| c.is_ascii_alphabetic()) {
                ConnClass::AsciiAlpha
            } else {
                ConnClass::Punct
            }
        }
        EdgeOrigin::SkkNasi => {
            let mut chars = surface.chars();
            let first = chars.next();
            let second = chars.next();
            if let (Some(c), None) = (first, second)
                && is_cjk_ideograph(c)
            {
                return ConnClass::SingleKanji;
            }
            if surface
                .chars()
                .all(|c| matches!(c as u32, 0x3041..=0x3096 | 0x30FC))
            {
                return ConnClass::HiraFunc;
            }
            if surface
                .chars()
                .all(|c| matches!(c as u32, 0x30A1..=0x30F6 | 0x30FC | 0x30FB))
            {
                return ConnClass::Katakana;
            }
            if surface
                .chars()
                .all(|c| c.is_ascii_digit() || matches!(c as u32, 0xFF10..=0xFF19))
            {
                return ConnClass::Number;
            }
            if surface.chars().all(|c| {
                c.is_ascii_alphanumeric()
                    || matches!(c as u32, 0xFF21..=0xFF3A | 0xFF41..=0xFF5A)
            }) {
                return ConnClass::AsciiAlpha;
            }
            ConnClass::KanjiWord
        }
    }
}

pub fn build_lattice(
    input_kana: &str,
    skk: &SkkDictStore,
    dict_cache: &DictEmbeddingCache,
    policy: &LatticePolicy,
) -> LatticeGraph {
    let raw_chars: Vec<char> = input_kana.chars().collect();
    let hira = katakana_to_hiragana(input_kana);
    let hira_chars: Vec<char> = hira.chars().collect();
    let n = hira_chars.len();
    let mut edges: Vec<Vec<RawLatticeEdge>> = vec![Vec::new(); n];

    for pos in 0..n {
        let mut seen_span: HashSet<(usize, String)> = HashSet::new();

        if !is_hiragana_or_prolong(hira_chars[pos]) {
            let surf: String = std::iter::once(raw_chars[pos]).collect();
            if seen_span.insert((pos + 1, surf.clone())) {
                let cls = classify_edge(&surf, EdgeOrigin::RawCopy);
                edges[pos].push(RawLatticeEdge {
                    end: pos + 1,
                    surface: surf,
                    origin: EdgeOrigin::RawCopy,
                    cls,
                    skk_rank: None,
                    freq_prior: 0.0,
                    dict_prior: 0.0,
                });
            }
            if !policy.allow_mixed_skk {
                continue;
            }
        }

        // 数詞 v2 は 1999 (17字) 等も拾うため、SKK の max_word_chars とは独立に最大24文字まで走査
        let num_scan_limit = if policy.num_mode == NumMode::StrictV2 {
            24usize.min(n - pos)
        } else {
            0
        };
        let skk_max_len = policy.max_word_chars.min(n - pos);
        let loop_max_len = skk_max_len.max(num_scan_limit);

        for len in 1..=loop_max_len {
            let end = pos + len;
            let all_hira = hira_chars[pos..end]
                .iter()
                .all(|&c| is_hiragana_or_prolong(c));

            if !all_hira && !policy.allow_mixed_skk {
                break;
            }
            if !all_hira && len > 16 {
                break;
            }

            let sub: String = hira_chars[pos..end].iter().collect();

            // 1. SKK 辞書候補
            if len <= skk_max_len {
                let mut skk_cands = skk.generate_candidates(&sub, policy.skk_gen_cap);
                if !skk_cands.is_empty() {
                    if policy.span_cand_cap < usize::MAX {
                        let mut ranked: Vec<(f32, f32, f32, EdgeOrigin, usize, String)> = skk_cands
                            .drain(..)
                            .enumerate()
                            .map(|(idx, c)| {
                                let fp = dict_cache
                                    .get_freq_prior(&sub, &c.surface)
                                    .unwrap_or(0.0);
                                let key = 2.5 * fp + 0.5 * c.prior_score;
                                let orig = if c.okuri.is_some() {
                                    EdgeOrigin::SkkOkuri
                                } else {
                                    EdgeOrigin::SkkNasi
                                };
                                (key, fp, c.prior_score, orig, idx, c.surface)
                            })
                            .collect();
                        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
                        let cap = if len == 1 {
                            policy.span_cand_cap.min(12)
                        } else {
                            policy.span_cand_cap
                        };
                        for (_, fp, dp, orig, idx, surf) in ranked.into_iter().take(cap) {
                            if seen_span.insert((end, surf.clone())) {
                                let cls = classify_edge(&surf, orig);
                                edges[pos].push(RawLatticeEdge {
                                    end,
                                    surface: surf,
                                    origin: orig,
                                    cls,
                                    skk_rank: Some(idx),
                                    freq_prior: fp,
                                    dict_prior: dp,
                                });
                            }
                        }
                    } else {
                        for (idx, c) in skk_cands.drain(..).enumerate() {
                            let fp = dict_cache
                                .get_freq_prior(&sub, &c.surface)
                                .unwrap_or(0.0);
                            let orig = if c.okuri.is_some() {
                                EdgeOrigin::SkkOkuri
                            } else {
                                EdgeOrigin::SkkNasi
                            };
                            if seen_span.insert((end, c.surface.clone())) {
                                let cls = classify_edge(&c.surface, orig);
                                edges[pos].push(RawLatticeEdge {
                                    end,
                                    surface: c.surface,
                                    origin: orig,
                                    cls,
                                    skk_rank: Some(idx),
                                    freq_prior: fp,
                                    dict_prior: c.prior_score,
                                });
                            }
                        }
                    }
                }
            }

            if !all_hira {
                continue;
            }

            // 2. ひらがなパススルー
            if len <= policy.allow_hira_max_len && seen_span.insert((end, sub.clone())) {
                edges[pos].push(RawLatticeEdge {
                    end,
                    surface: sub.clone(),
                    origin: EdgeOrigin::HiraPass,
                    cls: ConnClass::HiraFunc,
                    skk_rank: None,
                    freq_prior: 0.0,
                    dict_prior: 0.0,
                });
            }

            // 3. カタカナパススルー
            let emit_kata = match policy.kata_mode {
                KataMode::None => false,
                KataMode::CurrentHeuristic => {
                    (len >= 2 && len <= 8 && sub.contains('ー')) || (len >= 3 && len <= 6)
                }
                KataMode::Full1CharAndRuns => len == 1 || (len >= 2 && len <= 12),
            };
            if emit_kata {
                let kata = hiragana_to_katakana(&sub);
                if seen_span.insert((end, kata.clone())) {
                    edges[pos].push(RawLatticeEdge {
                        end,
                        surface: kata,
                        origin: EdgeOrigin::KataPass,
                        cls: ConnClass::Katakana,
                        skk_rank: None,
                        freq_prior: 0.0,
                        dict_prior: 0.0,
                    });
                }
            }

            // 4. 算用数字変換候補
            let num_opt = match policy.num_mode {
                NumMode::None => None,
                NumMode::LegacyV1 => {
                    if len >= 2 && len <= skk_max_len {
                        try_kana_to_arabic(&sub)
                    } else {
                        None
                    }
                }
                NumMode::StrictV2 => try_kana_to_arabic_v2(&sub),
            };
            if let Some(num) = num_opt
                && seen_span.insert((end, num.clone()))
            {
                edges[pos].push(RawLatticeEdge {
                    end,
                    surface: num,
                    origin: EdgeOrigin::ArabicNum,
                    cls: ConnClass::Number,
                    skk_rank: None,
                    freq_prior: 0.0,
                    dict_prior: 0.0,
                });
            }

            // 5. アルファベットかな読み
            if policy.allow_ascii_letter && len <= 6 {
                if let Some(ascii) = try_kana_to_ascii(&sub) {
                    let s = ascii.to_string();
                    if seen_span.insert((end, s.clone())) {
                        let cls = classify_edge(&s, EdgeOrigin::AsciiLetter);
                        edges[pos].push(RawLatticeEdge {
                            end,
                            surface: s,
                            origin: EdgeOrigin::AsciiLetter,
                            cls,
                            skk_rank: None,
                            freq_prior: 0.0,
                            dict_prior: 0.0,
                        });
                    }
                }
            }
        }
    }

    LatticeGraph {
        raw_chars,
        hira_chars,
        edges,
    }
}

// ============================================================================
// 安価コストモデル（Unigram + 接続クラス + 構造コスト）＋ 後ろ向きViterbi ＋ Lazy A* K-Best
// ============================================================================

fn is_common_hira_func(s: &str) -> bool {
    matches!(
        s,
        "の" | "が" | "を" | "に" | "は" | "て" | "で" | "と" | "も" | "へ" | "や" | "か"
            | "な" | "だ" | "た" | "し" | "れ" | "さ" | "ら" | "る" | "い" | "く" | "ず" | "ん"
            | "よ" | "ね" | "わ" | "ぞ" | "ぜ" | "ば" | "け" | "す" | "っ"
            | "から" | "まで" | "より" | "ので" | "のに" | "けど" | "って" | "ない" | "たい"
            | "ます" | "です" | "した" | "して" | "ある" | "いる" | "する" | "なる" | "こと"
            | "もの" | "ため" | "よう" | "これ" | "それ" | "あれ" | "この" | "その" | "あの"
            | "など" | "また" | "ただ" | "まだ" | "もう" | "よく" | "すぐ" | "ほぼ" | "まず"
            | "なお" | "かつ" | "では" | "には" | "とは" | "でも" | "にも" | "とも" | "への"
            | "での" | "との" | "かも" | "しか" | "だけ" | "ほど" | "くらい" | "ぐらい"
            | "ながら" | "ばかり" | "として" | "という" | "による" | "により" | "につい"
            | "ている" | "ていた" | "ており" | "された" | "される" | "られる" | "られた"
            | "ました" | "ません" | "でした" | "だった" | "だろう" | "ほしい"
            | "しかし" | "そして" | "ただし" | "さらに" | "ところ" | "ことが" | "ことを"
            | "ことは" | "ことに" | "もので" | "ものが" | "ものを" | "ために" | "ように"
            | "ような" | "てきた" | "ていく" | "てある"
            | "なった" | "なって" | "あった" | "いない" | "しない" | "できない"
            | "できる" | "おける" | "おいて" | "ついて" | "よって"
            | "といった" | "すべて" | "とても" | "かなり" | "すでに"
    )
}

#[derive(Debug, Clone)]
pub struct CheapCostConfig {
    pub boundary_base: f32,
    pub use_conn_trans: bool,
}

impl Default for CheapCostConfig {
    fn default() -> Self {
        Self {
            boundary_base: 2.2,
            use_conn_trans: true,
        }
    }
}

pub fn cheap_edge_cost(pos: usize, e: &RawLatticeEdge, cfg: &CheapCostConfig) -> f32 {
    let len = (e.end - pos) as f32;
    let base = cfg.boundary_base;
    match e.origin {
        EdgeOrigin::RawCopy => 0.1,
        EdgeOrigin::SkkNasi => {
            let single_kanji_pen = if e.cls == ConnClass::SingleKanji {
                if len <= 1.0 { 1.6 } else { 0.85 }
            } else {
                0.0
            };
            if e.freq_prior > 0.0 {
                // コーパス頻度あり辞書語: 境界コスト + 低単価/文字 - 頻度報酬
                (base * 0.80 + 0.25 * len - 2.6 * e.freq_prior - 0.35 * e.dict_prior + single_kanji_pen)
                    .max(0.10)
            } else {
                (base + 0.45 * len - 0.90 * e.dict_prior + single_kanji_pen).max(0.25)
            }
        }
        EdgeOrigin::SkkOkuri => {
            if e.freq_prior > 0.0 {
                (base * 0.82 + 0.30 * len - 2.4 * e.freq_prior - 0.55 * e.dict_prior).max(0.15)
            } else {
                (base * 0.88 + 0.40 * len - 0.85 * e.dict_prior).max(0.30)
            }
        }
        EdgeOrigin::HiraPass => {
            if is_common_hira_func(&e.surface) {
                0.55 + 0.45 * len
            } else {
                1.50 + 0.95 * len
            }
        }
        EdgeOrigin::KataPass => {
            if e.surface.contains('ー') && len >= 2.0 {
                1.70 + 0.62 * len
            } else if len >= 2.0 {
                2.10 + 0.88 * len
            } else {
                3.80
            }
        }
        EdgeOrigin::ArabicNum => {
            if len >= 3.0 {
                1.30 + 0.25 * len
            } else if len >= 2.0 {
                2.10 + 0.35 * len
            } else {
                2.80
            }
        }
        EdgeOrigin::AsciiLetter => 2.90 + 0.28 * len,
    }
}

pub fn cheap_trans_cost(prev: ConnClass, next: ConnClass, use_trans: bool) -> f32 {
    if !use_trans {
        return 0.0;
    }
    use ConnClass::*;
    match (prev, next) {
        (SingleKanji, SingleKanji) => 1.50,
        (SingleKanji, KanjiWord) => 0.25,
        (Katakana, Katakana) => 1.60,
        (HiraFunc, HiraFunc) => 0.25,
        (AsciiAlpha, AsciiAlpha) => -2.35,
        (AsciiAlpha, Number) | (Number, AsciiAlpha) => -1.50,
        (Number, KanjiWord) | (Number, SingleKanji) => -0.50,
        (VerbAdjOkuri, HiraFunc) => -0.20,
        (KanjiWord, HiraFunc) => -0.15,
        _ => 0.0,
    }
}

#[derive(Clone, Copy)]
struct AStarNode {
    parent: u32,
    pos: u16,
    edge_idx: u16,
    cls: u8,
    g: f32,
}

#[derive(Clone, Copy)]
struct HeapItem {
    f: f32,
    node_id: u32,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.f.to_bits() == other.f.to_bits() && self.node_id == other.node_id
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap on f
        other
            .f
            .total_cmp(&self.f)
            .then_with(|| other.node_id.cmp(&self.node_id))
    }
}

/// 後ろ向き Viterbi + 前方 Lazy A* で、異なる完成表層文字列の上位 `k` 件を厳密列挙する。
pub fn k_best_distinct(
    graph: &LatticeGraph,
    cfg: &CheapCostConfig,
    k: usize,
    max_pops: usize,
) -> Vec<(String, f32)> {
    let n = graph.len();
    if n == 0 || k == 0 {
        return Vec::new();
    }

    // 1. エッジ単体コストを事前計算
    let edge_costs: Vec<Vec<f32>> = (0..n)
        .map(|pos| {
            graph.edges[pos]
                .iter()
                .map(|e| cheap_edge_cost(pos, e, cfg))
                .collect()
        })
        .collect();

    // 2. 後ろ向き Viterbi: bwd[pos][prev_cls] = pos から終端 n までの最小残余コスト
    const INF: f32 = 1e20;
    let mut bwd = vec![[INF; NUM_CONN_CLASSES]; n + 1];
    bwd[n] = [0.0; NUM_CONN_CLASSES];

    for pos in (0..n).rev() {
        for prev_c in 0..NUM_CONN_CLASSES {
            let prev_cls = match prev_c {
                0 => ConnClass::Bos,
                1 => ConnClass::KanjiWord,
                2 => ConnClass::SingleKanji,
                3 => ConnClass::VerbAdjOkuri,
                4 => ConnClass::HiraFunc,
                5 => ConnClass::Katakana,
                6 => ConnClass::Number,
                7 => ConnClass::AsciiAlpha,
                _ => ConnClass::Punct,
            };
            let mut best = INF;
            for (ei, e) in graph.edges[pos].iter().enumerate() {
                let tail = bwd[e.end][e.cls as usize];
                if tail >= INF * 0.5 {
                    continue;
                }
                let t = cheap_trans_cost(prev_cls, e.cls, cfg.use_conn_trans);
                let cand = edge_costs[pos][ei] + t + tail;
                if cand < best {
                    best = cand;
                }
            }
            bwd[pos][prev_c] = best;
        }
    }

    if bwd[0][ConnClass::Bos as usize] >= INF * 0.5 {
        return Vec::new();
    }

    // 3. 前方 Lazy A*（親ポインタアリーナで文字列コピーゼロ）
    let mut arena: Vec<AStarNode> = Vec::with_capacity(k * 32);
    arena.push(AStarNode {
        parent: u32::MAX,
        pos: 0,
        edge_idx: u16::MAX,
        cls: ConnClass::Bos as u8,
        g: 0.0,
    });

    let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(k * 32);
    heap.push(HeapItem {
        f: bwd[0][ConnClass::Bos as usize],
        node_id: 0,
    });

    let mut seen_surfaces: HashSet<String> = HashSet::with_capacity(k * 2);
    let mut out: Vec<(String, f32)> = Vec::with_capacity(k);
    let mut pos_cls_pops = vec![[0usize; NUM_CONN_CLASSES]; n + 1];
    let per_state_cap = (k * 6).max(64);
    let mut pops = 0usize;

    let mut seg_buf: Vec<&str> = Vec::with_capacity(n);

    while let Some(item) = heap.pop() {
        pops += 1;
        if pops > max_pops {
            break;
        }
        let node = arena[item.node_id as usize];
        let pos = node.pos as usize;
        let cls_idx = node.cls as usize;

        if pos == n {
            // 完成表層を復元して異表記重複排除
            seg_buf.clear();
            let mut cur = item.node_id;
            while cur != u32::MAX {
                let nd = arena[cur as usize];
                if nd.parent != u32::MAX {
                    let p_pos = arena[nd.parent as usize].pos as usize;
                    seg_buf.push(&graph.edges[p_pos][nd.edge_idx as usize].surface);
                }
                cur = nd.parent;
            }
            seg_buf.reverse();
            let surf: String = seg_buf.concat();
            if seen_surfaces.insert(surf.clone()) {
                out.push((surf, node.g));
                if out.len() >= k {
                    break;
                }
            }
            continue;
        }

        pos_cls_pops[pos][cls_idx] += 1;
        if pos_cls_pops[pos][cls_idx] > per_state_cap {
            continue;
        }

        let prev_cls = match cls_idx {
            0 => ConnClass::Bos,
            1 => ConnClass::KanjiWord,
            2 => ConnClass::SingleKanji,
            3 => ConnClass::VerbAdjOkuri,
            4 => ConnClass::HiraFunc,
            5 => ConnClass::Katakana,
            6 => ConnClass::Number,
            7 => ConnClass::AsciiAlpha,
            _ => ConnClass::Punct,
        };

        for (ei, e) in graph.edges[pos].iter().enumerate() {
            let h = bwd[e.end][e.cls as usize];
            if h >= INF * 0.5 {
                continue;
            }
            let t = cheap_trans_cost(prev_cls, e.cls, cfg.use_conn_trans);
            let next_g = node.g + edge_costs[pos][ei] + t;
            let next_f = next_g + h;
            let next_id = arena.len() as u32;
            arena.push(AStarNode {
                parent: item.node_id,
                pos: e.end as u16,
                edge_idx: ei as u16,
                cls: e.cls as u8,
                g: next_g,
            });
            heap.push(HeapItem {
                f: next_f,
                node_id: next_id,
            });
        }
    }

    out
}

/// 文字列間の Levenshtein CER（公式 `utils.py:calculate_CER` 準拠）。
pub fn levenshtein_cer(reference: &str, hypothesis: &str) -> f64 {
    let r: Vec<char> = reference.chars().collect();
    let h: Vec<char> = hypothesis.chars().collect();
    let m = r.len();
    if m == 0 {
        return f64::INFINITY;
    }
    let mut prev: Vec<u32> = (0..=m as u32).collect();
    let mut cur = vec![0u32; m + 1];
    for &hc in &h {
        cur[0] = prev[0] + 1;
        for j in 1..=m {
            let sub = prev[j - 1] + u32::from(r[j - 1] != hc);
            let ins = prev[j] + 1;
            let del = cur[j - 1] + 1;
            cur[j] = sub.min(ins).min(del);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    (prev[m] as f64) / (m as f64)
}

pub fn min_cer_refs(refs: &[String], hypothesis: &str) -> f64 {
    refs.iter()
        .map(|r| levenshtein_cer(r, hypothesis))
        .fold(f64::INFINITY, f64::min)
}

// ============================================================================
// 到達性(Oracle) DP・DAG Oracle MinCER
// ============================================================================

#[derive(Debug, Clone)]
pub struct ReachDiag {
    pub reachable: bool,
    pub best_ref_idx: usize,
    pub missing_reading: String,
    pub missing_surface: String,
    pub gap_cost: usize,
}

/// 単一正解文字列に対して `(読み位置 i, 正解文字位置 j)` の厳密到達性 DP を解く。
pub fn check_reachable_single(
    graph: &LatticeGraph,
    ref_str: &str,
    norm_width: bool,
) -> ReachDiag {
    let n = graph.len();
    let ref_norm = if norm_width {
        normalize_width(ref_str)
    } else {
        ref_str.to_string()
    };
    let ref_chars: Vec<char> = ref_norm.chars().collect();
    let m = ref_chars.len();

    let edge_chars: Vec<Vec<(usize, Vec<char>)>> = graph
        .edges
        .iter()
        .map(|es| {
            es.iter()
                .map(|e| {
                    let s = if norm_width {
                        normalize_width(&e.surface)
                    } else {
                        e.surface.clone()
                    };
                    (e.end, s.chars().collect())
                })
                .collect()
        })
        .collect();

    let mut fwd = vec![vec![false; m + 1]; n + 1];
    fwd[0][0] = true;
    for i in 0..n {
        for j in 0..=m {
            if !fwd[i][j] {
                continue;
            }
            for (end, ec) in &edge_chars[i] {
                let elen = ec.len();
                if j + elen <= m && ref_chars[j..j + elen] == ec[..] {
                    fwd[*end][j + elen] = true;
                }
            }
        }
    }

    if fwd[n][m] {
        return ReachDiag {
            reachable: true,
            best_ref_idx: 0,
            missing_reading: String::new(),
            missing_surface: String::new(),
            gap_cost: 0,
        };
    }

    let mut bwd = vec![vec![false; m + 1]; n + 1];
    bwd[n][m] = true;
    for i in (0..n).rev() {
        for (end, ec) in &edge_chars[i] {
            let elen = ec.len();
            if elen > m {
                continue;
            }
            for j in 0..=(m - elen) {
                if bwd[*end][j + elen] && ref_chars[j..j + elen] == ec[..] {
                    bwd[i][j] = true;
                }
            }
        }
    }

    let mut fwd_pts: Vec<(usize, usize)> = Vec::new();
    let mut bwd_pts: Vec<(usize, usize)> = Vec::new();
    for i in 0..=n {
        for j in 0..=m {
            if fwd[i][j] {
                fwd_pts.push((i, j));
            }
            if bwd[i][j] {
                bwd_pts.push((i, j));
            }
        }
    }

    let mut best_gap = usize::MAX;
    let mut best_pair = (0usize, 0usize, n, m);
    for &(i0, j0) in &fwd_pts {
        for &(i1, j1) in &bwd_pts {
            if i0 <= i1 && j0 <= j1 && (i0 < i1 || j0 < j1) {
                let cost = (i1 - i0) + (j1 - j0);
                if cost < best_gap {
                    best_gap = cost;
                    best_pair = (i0, j0, i1, j1);
                }
            }
        }
    }

    let (i0, j0, i1, j1) = best_pair;
    let missing_reading: String = graph.hira_chars[i0..i1].iter().collect();
    let missing_surface: String = ref_chars[j0..j1].iter().collect();

    ReachDiag {
        reachable: false,
        best_ref_idx: 0,
        missing_reading,
        missing_surface,
        gap_cost: best_gap,
    }
}

pub fn check_reachable_any(
    graph: &LatticeGraph,
    refs: &[String],
    norm_width: bool,
) -> ReachDiag {
    let mut best: Option<ReachDiag> = None;
    for (idx, r) in refs.iter().enumerate() {
        let mut d = check_reachable_single(graph, r, norm_width);
        d.best_ref_idx = idx;
        if d.reachable {
            return d;
        }
        if best.as_ref().is_none_or(|b| d.gap_cost < b.gap_cost) {
            best = Some(d);
        }
    }
    best.unwrap_or(ReachDiag {
        reachable: false,
        best_ref_idx: 0,
        missing_reading: String::new(),
        missing_surface: String::new(),
        gap_cost: usize::MAX,
    })
}

/// DAG 上の全経路に対する厳密な最小 Levenshtein CER（生文字列）。
pub fn dag_oracle_min_cer(graph: &LatticeGraph, refs: &[String]) -> f64 {
    let n = graph.len();
    let mut best_cer = f64::INFINITY;
    let edge_chars: Vec<Vec<(usize, Vec<char>)>> = graph
        .edges
        .iter()
        .map(|es| {
            es.iter()
                .map(|e| (e.end, e.surface.chars().collect()))
                .collect()
        })
        .collect();

    const INF: u32 = 1_000_000;

    for r in refs {
        let ref_chars: Vec<char> = r.chars().collect();
        let m = ref_chars.len();
        if m == 0 {
            continue;
        }
        let mut dp = vec![vec![INF; m + 1]; n + 1];
        for j in 0..=m {
            dp[0][j] = j as u32;
        }

        let mut cur = vec![INF; m + 1];
        let mut nxt = vec![INF; m + 1];

        for i in 0..n {
            if dp[i].iter().all(|&v| v >= INF) {
                continue;
            }
            for (end, ec) in &edge_chars[i] {
                cur.copy_from_slice(&dp[i]);
                for &ch in ec {
                    nxt[0] = cur[0].saturating_add(1);
                    for j in 1..=m {
                        let sub = cur[j - 1] + u32::from(ref_chars[j - 1] != ch);
                        let ins = cur[j].saturating_add(1);
                        let del = nxt[j - 1].saturating_add(1);
                        nxt[j] = sub.min(ins).min(del);
                    }
                    std::mem::swap(&mut cur, &mut nxt);
                }
                let dst = &mut dp[*end];
                for j in 0..=m {
                    if cur[j] < dst[j] {
                        dst[j] = cur[j];
                    }
                }
            }
        }

        let cer = (dp[n][m] as f64) / (m as f64);
        if cer < best_cer {
            best_cer = cer;
        }
    }

    best_cer
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oracle_dp_numeral_v2_and_k_best_distinct_work() {
        // Numeral v2: 降順チェック & 4桁年号 & 促音
        assert_eq!(try_kana_to_arabic_v2("じゅうじゅう"), None);
        assert_eq!(try_kana_to_arabic_v2("せんきゅうひゃくきゅうじゅうきゅう").as_deref(), Some("1999"));
        assert_eq!(try_kana_to_arabic_v2("はっせんごひゃっ").as_deref(), Some("8500"));
        assert_eq!(try_kana_to_arabic_v2("ご").as_deref(), Some("5"));
        assert_eq!(try_kana_to_arabic_v2("ぜろ").as_deref(), Some("0"));
        assert_eq!(try_kana_to_arabic_v2("にまんさんぜん").as_deref(), Some("23000"));

        let skk = SkkDictStore::from_str_skk(
            "\
;; okuri-ari entries.
いk /行/
;; okuri-nasi entries.
がっこう /学校/
へ /へ/
",
        );
        let dict_cache = DictEmbeddingCache::empty(0, 0);
        let g = build_lattice(
            "ガッコウヘイッタ",
            &skk,
            &dict_cache,
            &LatticePolicy::step0b_full_c16(),
        );
        let refs = vec!["学校へ行った".to_string()];
        let d = check_reachable_any(&g, &refs, true);
        assert!(d.reachable, "should reach 学校へ行った: {d:?}");
        let cer = dag_oracle_min_cer(&g, &refs);
        assert!((cer - 0.0).abs() < 1e-9);

        let kb = k_best_distinct(&g, &CheapCostConfig::default(), 10, 5_000);
        assert!(!kb.is_empty());
        assert_eq!(kb[0].0, "学校へ行った", "top1 was: {:?}", kb);
        // 異表記のみ（重複なし）
        let uniq: HashSet<&str> = kb.iter().map(|(s, _)| s.as_str()).collect();
        assert_eq!(uniq.len(), kb.len());

        // NHK アルファベット遷移テスト
        let g_nhk = build_lattice(
            "エヌエイチケー",
            &skk,
            &dict_cache,
            &LatticePolicy::step0b_full_c16(),
        );
        let d_nhk = check_reachable_any(&g_nhk, &["NHK".to_string()], true);
        assert!(d_nhk.reachable, "NHK should be reachable");
    }
}
