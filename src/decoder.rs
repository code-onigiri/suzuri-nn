//! Pure-Rust ベタ打ち連文節かな漢字変換デコーダ（SKK 辞書ラティス + `SuzuriDeltaLM` Beam Search）。
//!
//! 外部 SKK 辞書（499k 語・送り仮名自動展開）から候補 DAG（ラティス）を構築し、
//! `SuzuriDeltaLM` の O(1) Gated DeltaNet 状態を使った左→右 Beam Search と
//! 最終トップ B 文の完全トークナイズ再採点により、ハルシネーションゼロの連文節変換を行う。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::candidate_gen::SkkDictStore;
use crate::dict_cache::DictEmbeddingCache;
use crate::model::delta_lm::{DeltaLmState, StepScratch, SuzuriDeltaLm};
use crate::tokenizer::{TOKEN_BOS, Tokenizer};

#[derive(Debug, Clone)]
pub struct DecodeConfig {
    /// 各文字位置で保持するビーム幅
    pub beam_width: usize,
    /// 各ビーム仮説から多トークン展開する上位エッジ数
    pub expand_per_hyp: usize,
    /// SKK 辞書から引く最長読み文字数
    pub max_word_chars: usize,
    /// 1 語（pos..end）あたりの最大辞書候補数
    pub max_cands_per_span: usize,
    /// 末尾の完全トークナイズ再採点を行うか
    pub final_rescore: bool,
    /// 辞書頻度 prior の文字長あたり微小ボーナス係数（0.0 で純粋 CLM）
    pub prior_per_char: f32,
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self {
            beam_width: 4,
            expand_per_hyp: 4,
            max_word_chars: 10,
            max_cands_per_span: 8,
            final_rescore: true,
            prior_per_char: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
struct LatticeEdge {
    end: usize,
    surface: String,
    tokens: Vec<u32>,
    prior_bonus: f32,
}

#[derive(Clone)]
struct BeamHyp {
    text: String,
    state: DeltaLmState,
    lp: Arc<Vec<f32>>,
    score: f32,
}

/// 待避中の未確定仮説（beam[end] へ入る前に top-B 選抜し、生き残った分だけ最終トークンを進める）
struct PendingHyp {
    parent_idx: usize,
    text: String,
    /// 親状態から進める残トークン列（長さ >= 1。すでに途中まで進めた場合は `pre_state` を持つ）
    pre_state: Option<DeltaLmState>,
    rem_tokens: Vec<u32>,
    score: f32,
}

pub fn katakana_to_hiragana(s: &str) -> String {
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

pub(crate) fn hiragana_to_katakana(s: &str) -> String {
    s.chars()
        .map(|c| {
            let u = c as u32;
            if (0x3041..=0x3096).contains(&u) {
                char::from_u32(u + 0x60).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

pub(crate) fn is_hiragana_or_prolong(c: char) -> bool {
    let u = c as u32;
    (0x3041..=0x3096).contains(&u) || c == 'ー'
}

/// かな漢数字表現（例: "じゅう", "さんびゃく", "にせんにじゅうろく"）を算用数字へ変換試行する。
pub(crate) fn try_kana_to_arabic(sub: &str) -> Option<String> {
    // 単純な 1〜9999 の読み解析（高速・安全）
    let mut s = sub;
    if s.is_empty() || s.chars().count() > 14 {
        return None;
    }
    let digits: [(&str, u64); 16] = [
        ("いち", 1),
        ("いっ", 1),
        ("に", 2),
        ("さん", 3),
        ("よん", 4),
        ("し", 4),
        ("よ", 4),
        ("ご", 5),
        ("ろく", 6),
        ("ろっ", 6),
        ("なな", 7),
        ("しち", 7),
        ("はち", 8),
        ("はっ", 8),
        ("きゅう", 9),
        ("く", 9),
    ];
    let units: [(&str, u64); 8] = [
        ("せん", 1000),
        ("ぜん", 1000),
        ("ひゃく", 100),
        ("びゃく", 100),
        ("ぴゃく", 100),
        ("じゅう", 10),
        ("じゅっ", 10),
        ("じっ", 10),
    ];
    let mut total: u64 = 0;
    let mut cur: Option<u64> = None;
    let mut matched_unit = false;
    let mut consumed_any = false;

    while !s.is_empty() {
        let mut progressed = false;
        for &(u_str, u_val) in &units {
            if let Some(rest) = s.strip_prefix(u_str) {
                let mul = cur.take().unwrap_or(1);
                total = total.checked_add(mul.checked_mul(u_val)?)?;
                s = rest;
                matched_unit = true;
                consumed_any = true;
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
                    cur = Some(d_val);
                    s = rest;
                    consumed_any = true;
                    progressed = true;
                    break;
                }
            }
        }
        if !progressed {
            return None;
        }
    }
    if !consumed_any {
        return None;
    }
    if let Some(d) = cur {
        total = total.checked_add(d)?;
    }
    // 1 文字だけの「し」「く」「よ」「に」誤爆を避け、桁付き or 2文字以上の明確な数字読みに限定
    if !matched_unit && sub.chars().count() < 2 {
        return None;
    }
    if total == 0 {
        return None;
    }
    Some(total.to_string())
}

fn build_lattice(
    hira_chars: &[char],
    skk: &SkkDictStore,
    dict_cache: &DictEmbeddingCache,
    tok: &Tokenizer,
    cfg: &DecodeConfig,
) -> Vec<Vec<LatticeEdge>> {
    let n = hira_chars.len();
    let mut edges: Vec<Vec<LatticeEdge>> = vec![Vec::new(); n];

    for pos in 0..n {
        if !is_hiragana_or_prolong(hira_chars[pos]) {
            let surf: String = std::iter::once(hira_chars[pos]).collect();
            let toks = tok.encode(&surf, 16);
            if !toks.is_empty() {
                edges[pos].push(LatticeEdge {
                    end: pos + 1,
                    surface: surf,
                    tokens: toks,
                    prior_bonus: 0.0,
                });
            }
            continue;
        }

        let max_len = cfg.max_word_chars.min(n - pos);
        let mut seen_span: HashSet<(usize, String)> = HashSet::new();

        for len in 1..=max_len {
            let end = pos + len;
            // 非ひらがな（句読点等）を跨ぐスパンは作らない
            if !is_hiragana_or_prolong(hira_chars[end - 1]) {
                break;
            }
            let sub: String = hira_chars[pos..end].iter().collect();

            // 1. SKK 辞書候補（okuri_nasi + okuri_ari 自動展開）
            let mut skk_cands = skk.generate_candidates(&sub, 32);
            if !skk_cands.is_empty() {
                // コーパス頻度優先でソートして上位 max_cands_per_span 件を採用
                let mut ranked: Vec<(f32, String)> = skk_cands
                    .drain(..)
                    .map(|c| {
                        let fp = dict_cache
                            .get_freq_prior(&sub, &c.surface)
                            .unwrap_or(c.prior_score * 0.25);
                        let key = 2.0 * fp + 0.5 * c.prior_score;
                        (key, c.surface)
                    })
                    .collect();
                ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
                let cap = if len == 1 {
                    cfg.max_cands_per_span.min(8)
                } else {
                    cfg.max_cands_per_span
                };
                for (pkey, surf) in ranked.into_iter().take(cap) {
                    if seen_span.insert((end, surf.clone())) {
                        let toks = tok.encode(&surf, 32);
                        if !toks.is_empty() {
                            edges[pos].push(LatticeEdge {
                                end,
                                surface: surf,
                                tokens: toks,
                                prior_bonus: cfg.prior_per_char * (len as f32) * pkey.min(2.5),
                            });
                        }
                    }
                }
            }

            // 2. ひらがなパススルー（助詞・付属語・かな開き語、len <= 4）
            if len <= 4 && seen_span.insert((end, sub.clone())) {
                let toks = tok.encode(&sub, 16);
                if !toks.is_empty() {
                    edges[pos].push(LatticeEdge {
                        end,
                        surface: sub.clone(),
                        tokens: toks,
                        prior_bonus: 0.0,
                    });
                }
            }

            // 3. カタカナパススルー（外来語: 'ー' を含むか len 2..=8 のカタカナ表現）
            if (len >= 2 && len <= 8 && sub.contains('ー')) || (len >= 3 && len <= 6) {
                let kata = hiragana_to_katakana(&sub);
                if seen_span.insert((end, kata.clone())) {
                    let toks = tok.encode(&kata, 24);
                    if !toks.is_empty() {
                        edges[pos].push(LatticeEdge {
                            end,
                            surface: kata,
                            tokens: toks,
                            prior_bonus: 0.0,
                        });
                    }
                }
            }

            // 4. 算用数字変換候補（"さんびゃく" -> "300", "じゅう" -> "10" 等）
            if len >= 2 {
                if let Some(num) = try_kana_to_arabic(&sub) {
                    if seen_span.insert((end, num.clone())) {
                        let toks = tok.encode(&num, 16);
                        if !toks.is_empty() {
                            edges[pos].push(LatticeEdge {
                                end,
                                surface: num,
                                tokens: toks,
                                prior_bonus: 0.0,
                            });
                        }
                    }
                }
            }
        }
    }

    edges
}

/// 左文脈 + ベタ打ちかな入力を SKK ラティス＋`SuzuriDeltaLM` Beam Search で連文節変換する。
pub fn decode_sentence_delta_lm(
    model: &SuzuriDeltaLm,
    tok: &Tokenizer,
    skk: &SkkDictStore,
    dict_cache: &DictEmbeddingCache,
    context_text: &str,
    input_kana: &str,
    cfg: &DecodeConfig,
) -> (String, f32) {
    let hira = katakana_to_hiragana(input_kana);
    let hira_chars: Vec<char> = hira.chars().collect();
    let n = hira_chars.len();
    if n == 0 {
        return (String::new(), 0.0);
    }

    let edges = build_lattice(&hira_chars, skk, dict_cache, tok, cfg);

    // 初期状態: [BOS] + context_text[-200..] を進める
    let ctx_trim: String = {
        let cs: Vec<char> = context_text.chars().collect();
        let st = cs.len().saturating_sub(200);
        cs[st..].iter().collect()
    };
    let mut init_ids = Vec::with_capacity(256);
    init_ids.push(TOKEN_BOS);
    if !ctx_trim.is_empty() {
        let mut c_toks = tok.encode(&ctx_trim, 300);
        let max_ctx = model.config.max_ctx_tokens.saturating_sub(128);
        if c_toks.len() > max_ctx {
            c_toks.drain(0..(c_toks.len() - max_ctx));
        }
        init_ids.extend_from_slice(&c_toks);
    }

    let mut scratch = StepScratch::new(&model.config);
    let mut init_state = DeltaLmState::new(&model.config);
    let mut init_h = vec![0.0f32; model.config.d_model];
    for &tid in &init_ids {
        init_h = model.step_token(tid, &mut init_state, &mut scratch);
    }
    let init_lp = Arc::new(model.compute_log_probs(&init_h));

    let mut beams: Vec<Vec<BeamHyp>> = (0..=n).map(|_| Vec::new()).collect();
    let mut pending: Vec<Vec<PendingHyp>> = (0..=n).map(|_| Vec::new()).collect();
    beams[0].push(BeamHyp {
        text: String::new(),
        state: init_state,
        lp: init_lp,
        score: 0.0,
    });

    for pos in 0..n {
        // 1. pos に到達した PendingHyp を上位 beam_width 件だけ確定し、残トークンを実体化
        if pos > 0 && !pending[pos].is_empty() {
            let mut cands = std::mem::take(&mut pending[pos]);
            cands.sort_by(|a, b| b.score.total_cmp(&a.score));
            let mut seen_txt: HashSet<String> = HashSet::new();
            let mut chosen = Vec::with_capacity(cfg.beam_width);
            for p in cands {
                if seen_txt.insert(p.text.clone()) {
                    chosen.push(p);
                    if chosen.len() >= cfg.beam_width {
                        break;
                    }
                }
            }
            for p in chosen {
                let mut st = p.pre_state.expect("pre_state attached");
                let mut h = vec![0.0f32; model.config.d_model];
                for &tid in &p.rem_tokens {
                    h = model.step_token(tid, &mut st, &mut scratch);
                }
                let lp = Arc::new(model.compute_log_probs(&h));
                beams[pos].push(BeamHyp {
                    text: p.text,
                    state: st,
                    lp,
                    score: p.score,
                });
            }
        }

        if beams[pos].is_empty() || edges[pos].is_empty() {
            continue;
        }

        // 2. beams[pos] の各仮説から外向きエッジを展開
        let cur_beam = std::mem::take(&mut beams[pos]);
        for (b_idx, hyp) in cur_beam.iter().enumerate() {
            // 先頭トークン log_prob + prior で高速事前フィルタ
            let mut scored_edges: Vec<(usize, f32)> = Vec::with_capacity(edges[pos].len());
            for (e_idx, edge) in edges[pos].iter().enumerate() {
                let t0 = edge.tokens[0] as usize;
                let lp0 = hyp.lp.get(t0).copied().unwrap_or(-20.0);
                // 長いエッジほど 1-tok ヒューリスティックだけで切られないよう、終了位置ごとに少し残す
                scored_edges.push((e_idx, lp0 + edge.prior_bonus));
            }
            scored_edges.sort_by(|a, b| b.1.total_cmp(&a.1));

            // 1 トークンエッジは追加計算ゼロなので多めに通し、多トークンエッジは上位 expand_per_hyp に絞る
            let mut multi_kept = 0usize;
            let mut single_kept = 0usize;
            let mut t0_state_cache: HashMap<u32, (DeltaLmState, Vec<f32>, f32)> = HashMap::new();

            for &(e_idx, _) in &scored_edges {
                let edge = &edges[pos][e_idx];
                let t0 = edge.tokens[0];
                let lp0 = hyp.lp.get(t0 as usize).copied().unwrap_or(-20.0);

                if edge.tokens.len() == 1 {
                    if single_kept >= 12 {
                        continue;
                    }
                    single_kept += 1;
                    let mut next_text = String::with_capacity(hyp.text.len() + edge.surface.len());
                    next_text.push_str(&hyp.text);
                    next_text.push_str(&edge.surface);
                    pending[edge.end].push(PendingHyp {
                        parent_idx: b_idx,
                        text: next_text,
                        pre_state: Some(hyp.state.clone()),
                        rem_tokens: vec![t0],
                        score: hyp.score + lp0 + edge.prior_bonus,
                    });
                } else {
                    if multi_kept >= cfg.expand_per_hyp {
                        continue;
                    }
                    multi_kept += 1;
                    // t0 のステップ結果を同仮説内で共有キャッシュ
                    let (st1, lp1, _) = t0_state_cache.entry(t0).or_insert_with(|| {
                        let mut st = hyp.state.clone();
                        let h1 = model.step_token(t0, &mut st, &mut scratch);
                        let lp = model.compute_log_probs(&h1);
                        (st, lp, lp0)
                    });

                    let mut acc = hyp.score + lp0 + edge.prior_bonus;
                    let mut cur_st = st1.clone();
                    let t1 = edge.tokens[1] as usize;
                    acc += lp1.get(t1).copied().unwrap_or(-20.0);

                    if edge.tokens.len() == 2 {
                        let mut next_text =
                            String::with_capacity(hyp.text.len() + edge.surface.len());
                        next_text.push_str(&hyp.text);
                        next_text.push_str(&edge.surface);
                        pending[edge.end].push(PendingHyp {
                            parent_idx: b_idx,
                            text: next_text,
                            pre_state: Some(cur_st),
                            rem_tokens: vec![edge.tokens[1]],
                            score: acc,
                        });
                    } else {
                        // 3 トークン以上は最終トークン手前までステップして厳密スコア算出
                        let h2 = model.step_token(edge.tokens[1], &mut cur_st, &mut scratch);
                        let mut cur_lp = model.compute_log_probs(&h2);
                        let last_i = edge.tokens.len() - 1;
                        for &tid in &edge.tokens[2..last_i] {
                            acc += cur_lp.get(tid as usize).copied().unwrap_or(-20.0);
                            let hn = model.step_token(tid, &mut cur_st, &mut scratch);
                            cur_lp = model.compute_log_probs(&hn);
                        }
                        let t_last = edge.tokens[last_i];
                        acc += cur_lp.get(t_last as usize).copied().unwrap_or(-20.0);
                        let mut next_text =
                            String::with_capacity(hyp.text.len() + edge.surface.len());
                        next_text.push_str(&hyp.text);
                        next_text.push_str(&edge.surface);
                        pending[edge.end].push(PendingHyp {
                            parent_idx: b_idx,
                            text: next_text,
                            pre_state: Some(cur_st),
                            rem_tokens: vec![t_last],
                            score: acc,
                        });
                    }
                }
            }
        }
    }

    // 3. 最終位置 n の候補を集約し、上位 beam_width 件を完全トークナイズ再採点して 1 位決定
    let mut finals = std::mem::take(&mut pending[n]);
    finals.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut top_hyps: Vec<(String, f32)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for p in finals {
        if seen.insert(p.text.clone()) {
            top_hyps.push((p.text, p.score));
            if top_hyps.len() >= cfg.beam_width {
                break;
            }
        }
    }
    if top_hyps.is_empty() {
        return (hira, -1e9);
    }

    if !cfg.final_rescore || top_hyps.len() == 1 {
        return top_hyps.remove(0);
    }

    let surfs: Vec<&str> = top_hyps.iter().map(|(s, _)| s.as_str()).collect();
    let zeros = vec![0.0f32; surfs.len()];
    let mut rescore_cache = crate::model::delta_lm::DeltaLmPrefixCache::new(&model.config);
    let rescored = model.score_candidates(
        tok,
        &ctx_trim,
        None,
        &surfs,
        &zeros,
        surfs.len(),
        &mut rescore_cache,
    );
    let mut best_i = 0usize;
    let mut best_s = f32::NEG_INFINITY;
    for (i, &s) in rescored.iter().enumerate() {
        if s > best_s {
            best_s = s;
            best_i = i;
        }
    }
    (top_hyps[best_i].0.clone(), best_s)
}
