//! SKK 辞書ローダおよび送り仮名・活用込みの共通候補生成器。
//!
//! Python 側 `suzuri_train/candidate_gen.py` と同一の送り分割・音便・誤活用ガード規約を持ち、
//! 学習データ生成・評価・WebUI・IME 本体のすべてで候補集合を一致させる。

use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

use crate::types::{Candidate, CandidateKind, CandidateSource, is_cjk_ideograph};

/// フラットアリーナ上のコンパクト SKK エントリ（16 bytes/entry、ヒープ断片化ゼロ）。
#[derive(Debug, Clone, Copy)]
struct CompactEntry {
    surf_off: u32,
    surf_len: u16,
    /// `cond_okuri` は `surf_off + surf_len` の直後に格納（0 なら条件なし）
    cond_len: u16,
    /// 注釈オフセット（`u32::MAX` なら注釈なし）
    ann_off: u32,
    ann_len: u16,
    rank: u16,
}

/// 辞書見出しキー（12 bytes/key、`text_blob` 上の UTF-8 スライスで昇順ソート）。
#[derive(Debug, Clone, Copy)]
struct KeySpan {
    key_off: u32,
    key_len: u16,
    entry_count: u16,
    entry_start: u32,
}

/// 生成済み候補（所有データ版）。`as_candidate()` で `SuzuriEngine::rerank` へそのまま渡せる。
#[derive(Debug, Clone)]
pub struct GeneratedCandidate {
    pub surface: String,
    pub okuri: Option<String>,
    pub reading: String,
    pub annotation: Option<String>,
    pub prior_score: f32,
    pub source: CandidateSource,
    pub kind: CandidateKind,
}

impl GeneratedCandidate {
    pub fn as_candidate(&self) -> Candidate<'_> {
        Candidate {
            surface: &self.surface,
            okuri: self.okuri.as_deref(),
            reading: Some(&self.reading),
            annotation: self.annotation.as_deref(),
            prior_score: self.prior_score,
            freq_prior: None,
            source: self.source,
            kind: self.kind,
        }
    }
}

/// UTF-8 統合 SKK 辞書（フラットアリーナ表現・`okuri_ari` と `okuri_nasi` を厳密分離）。
/// 499k 語を ~28 MB（従来 HashMap 比 1/5 以下）に収め、二分探索で衝突ゼロ・高速検索する。
#[derive(Debug, Clone, Default)]
pub struct SkkDictStore {
    text_blob: Vec<u8>,
    ari_keys: Vec<KeySpan>,
    ari_entries: Vec<CompactEntry>,
    nasi_keys: Vec<KeySpan>,
    nasi_entries: Vec<CompactEntry>,
    pub total_entries: usize,
    pub label: String,
}

impl SkkDictStore {
    pub fn empty() -> Self {
        Self {
            label: "none".to_string(),
            ..Default::default()
        }
    }

    pub fn load_utf8(path: &Path) -> io::Result<Self> {
        let f = File::open(path)?;
        let reader = BufReader::new(f);
        let mut store = Self {
            text_blob: Vec::with_capacity(16 * 1024 * 1024),
            label: path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string()),
            ..Default::default()
        };
        store.load_from_reader(reader)?;
        Ok(store)
    }

    pub fn from_str_skk(text: &str) -> Self {
        let mut store = Self {
            label: "inline".to_string(),
            ..Default::default()
        };
        let _ = store.load_from_reader(io::Cursor::new(text.as_bytes()));
        store
    }

    #[inline]
    fn blob_str(&self, off: u32, len: u16) -> &str {
        let s = off as usize;
        let e = s + len as usize;
        // 挿入時に valid UTF-8 (&str) のみを書き込んでいるため常に valid
        std::str::from_utf8(&self.text_blob[s..e]).unwrap_or("")
    }

    #[inline]
    fn entry_surface(&self, e: &CompactEntry) -> &str {
        self.blob_str(e.surf_off, e.surf_len)
    }

    #[inline]
    fn entry_cond_okuri(&self, e: &CompactEntry) -> Option<&str> {
        if e.cond_len == 0 {
            None
        } else {
            Some(self.blob_str(e.surf_off + e.surf_len as u32, e.cond_len))
        }
    }

    #[inline]
    fn entry_annotation(&self, e: &CompactEntry) -> Option<&str> {
        if e.ann_off == u32::MAX || e.ann_len == 0 {
            None
        } else {
            Some(self.blob_str(e.ann_off, e.ann_len))
        }
    }

    #[inline]
    fn lookup_ari(&self, key: &str) -> Option<&[CompactEntry]> {
        let idx = self
            .ari_keys
            .binary_search_by(|k| self.blob_str(k.key_off, k.key_len).cmp(key))
            .ok()?;
        let sp = self.ari_keys[idx];
        let s = sp.entry_start as usize;
        Some(&self.ari_entries[s..s + sp.entry_count as usize])
    }

    #[inline]
    fn lookup_nasi(&self, key: &str) -> Option<&[CompactEntry]> {
        let idx = self
            .nasi_keys
            .binary_search_by(|k| self.blob_str(k.key_off, k.key_len).cmp(key))
            .ok()?;
        let sp = self.nasi_keys[idx];
        let s = sp.entry_start as usize;
        Some(&self.nasi_entries[s..s + sp.entry_count as usize])
    }

    pub fn for_each_nasi_surface(&self, mut f: impl FnMut(&str)) {
        for e in &self.nasi_entries {
            f(self.entry_surface(e));
        }
    }

    pub fn for_each_ari_stem(&self, mut f: impl FnMut(&str)) {
        for e in &self.ari_entries {
            f(self.entry_surface(e));
        }
    }

    fn push_str(blob: &mut Vec<u8>, s: &str) -> (u32, u16) {
        let off = blob.len() as u32;
        let bytes = s.as_bytes();
        let len = bytes.len().min(u16::MAX as usize);
        blob.extend_from_slice(&bytes[..len]);
        (off, len as u16)
    }

    fn load_from_reader<R: BufRead>(&mut self, mut reader: R) -> io::Result<()> {
        let mut raw_ari: Vec<(u32, u16, CompactEntry)> = Vec::with_capacity(64_000);
        let mut raw_nasi: Vec<(u32, u16, CompactEntry)> = Vec::with_capacity(512_000);
        let mut line_buf = String::with_capacity(512);
        let mut in_okuri_ari = false;

        loop {
            line_buf.clear();
            let nread = reader.read_line(&mut line_buf)?;
            if nread == 0 {
                break;
            }
            let line = line_buf.trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with(";;") {
                let lower = line.to_ascii_lowercase();
                if lower.contains("okuri-ari entries") {
                    in_okuri_ari = true;
                } else if lower.contains("okuri-nasi entries") {
                    in_okuri_ari = false;
                }
                continue;
            }
            let Some((reading, blob_str)) = line.split_once(' ') else {
                continue;
            };
            let reading = reading.trim();
            let blob_str = blob_str.trim();
            if reading.is_empty() || reading.len() > u16::MAX as usize || !blob_str.starts_with('/') {
                continue;
            }
            let is_ari = in_okuri_ari || is_explicit_okuri_key(reading);
            let (key_off, key_len) = Self::push_str(&mut self.text_blob, reading);
            let dst = if is_ari { &mut raw_ari } else { &mut raw_nasi };

            let mut active_cond_okuri: Option<String> = None;
            for raw_item in blob_str.trim_matches('/').split('/') {
                if raw_item.is_empty() {
                    continue;
                }
                if let Some(after_open) = raw_item.strip_prefix('[') {
                    if after_open.ends_with(']') {
                        active_cond_okuri = None;
                    } else if !after_open.is_empty() {
                        active_cond_okuri = Some(after_open.to_string());
                    }
                    continue;
                }
                let (item_str, close_after) = if active_cond_okuri.is_some() {
                    if raw_item == "]" {
                        active_cond_okuri = None;
                        continue;
                    }
                    if let Some(stripped) = raw_item.strip_suffix(']') {
                        (stripped, true)
                    } else {
                        (raw_item, false)
                    }
                } else {
                    (raw_item, false)
                };
                let cur_cond = active_cond_okuri.clone();
                if close_after {
                    active_cond_okuri = None;
                }
                let (surf, ann) = match item_str.split_once(';') {
                    Some((s, a)) => {
                        let a = a.trim();
                        (s.trim(), if a.is_empty() { None } else { Some(a) })
                    }
                    None => (item_str.trim(), None),
                };
                if surf.is_empty()
                    || surf.len() > u16::MAX as usize
                    || (surf.starts_with('(') && surf.ends_with(')'))
                {
                    continue;
                }
                let (surf_off, surf_len) = Self::push_str(&mut self.text_blob, surf);
                let cond_len = if let Some(ref c) = cur_cond {
                    let (_, cl) = Self::push_str(&mut self.text_blob, c);
                    cl
                } else {
                    0u16
                };
                let (ann_off, ann_len) = if let Some(a) = ann {
                    Self::push_str(&mut self.text_blob, a)
                } else {
                    (u32::MAX, 0u16)
                };
                dst.push((
                    key_off,
                    key_len,
                    CompactEntry {
                        surf_off,
                        surf_len,
                        cond_len,
                        ann_off,
                        ann_len,
                        rank: 0,
                    },
                ));
            }
        }

        let (ari_keys, ari_entries) = Self::compact_group(&self.text_blob, raw_ari);
        let (nasi_keys, nasi_entries) = Self::compact_group(&self.text_blob, raw_nasi);
        self.total_entries = ari_entries.len() + nasi_entries.len();
        self.ari_keys = ari_keys;
        self.ari_entries = ari_entries;
        self.nasi_keys = nasi_keys;
        self.nasi_entries = nasi_entries;
        self.text_blob.shrink_to_fit();
        Ok(())
    }

    fn compact_group(
        blob: &[u8],
        mut raw: Vec<(u32, u16, CompactEntry)>,
    ) -> (Vec<KeySpan>, Vec<CompactEntry>) {
        if raw.is_empty() {
            return (Vec::new(), Vec::new());
        }
        // 見出し文字列の辞書順で安定ソート（同一見出しの登場順 = 元の辞書順位を保持）
        raw.sort_by(|a, b| {
            let sa = &blob[a.0 as usize..a.0 as usize + a.1 as usize];
            let sb = &blob[b.0 as usize..b.0 as usize + b.1 as usize];
            sa.cmp(sb)
        });

        let mut keys: Vec<KeySpan> = Vec::with_capacity(raw.len() / 2);
        let mut entries: Vec<CompactEntry> = Vec::with_capacity(raw.len());

        let mut i = 0usize;
        while i < raw.len() {
            let (k_off, k_len, _) = raw[i];
            let k_slice = &blob[k_off as usize..k_off as usize + k_len as usize];
            let entry_start = entries.len() as u32;
            let mut j = i;
            while j < raw.len() {
                let (o2, l2, _) = raw[j];
                if &blob[o2 as usize..o2 as usize + l2 as usize] != k_slice {
                    break;
                }
                let mut e = raw[j].2;
                let es = &blob[e.surf_off as usize..e.surf_off as usize + e.surf_len as usize];
                let ec = &blob[(e.surf_off + e.surf_len as u32) as usize
                    ..(e.surf_off + e.surf_len as u32 + e.cond_len as u32) as usize];
                let dup = entries[entry_start as usize..].iter().any(|prev| {
                    let ps = &blob
                        [prev.surf_off as usize..prev.surf_off as usize + prev.surf_len as usize];
                    let pc = &blob[(prev.surf_off + prev.surf_len as u32) as usize
                        ..(prev.surf_off + prev.surf_len as u32 + prev.cond_len as u32) as usize];
                    ps == es && pc == ec
                });
                if !dup && (entries.len() - entry_start as usize) < u16::MAX as usize {
                    e.rank = (entries.len() - entry_start as usize) as u16;
                    entries.push(e);
                }
                j += 1;
            }
            let cnt = (entries.len() - entry_start as usize) as u16;
            if cnt > 0 {
                keys.push(KeySpan {
                    key_off: k_off,
                    key_len: k_len,
                    entry_count: cnt,
                    entry_start,
                });
            }
            i = j;
        }
        keys.shrink_to_fit();
        entries.shrink_to_fit();
        (keys, entries)
    }

    pub fn estimated_memory_bytes(&self) -> usize {
        self.text_blob.len()
            + (self.ari_keys.len() + self.nasi_keys.len()) * std::mem::size_of::<KeySpan>()
            + (self.ari_entries.len() + self.nasi_entries.len())
                * std::mem::size_of::<CompactEntry>()
    }

    /// 読みから候補リストを生成する（送り仮名自動展開・音便対応・誤活用ガード・重複除去）。
    ///
    /// - `はk` のような明示送りありキー → `okuri_ari` のみ引く
    /// - `はく` / `はいた` のような通常読み → `okuri_nasi` + 自動送り仮名展開 (`okuri_ari`) の両方を生成
    pub fn generate_candidates(&self, reading: &str, max_candidates: usize) -> Vec<GeneratedCandidate> {
        let reading = reading.trim();
        if reading.is_empty() || max_candidates == 0 {
            return Vec::new();
        }

        let mut out: Vec<GeneratedCandidate> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();

        // 1. 明示 SKK 送りありキー（例: "はk", "かk"）
        if is_explicit_okuri_key(reading) {
            if let Some(entries) = self.lookup_ari(reading) {
                for e in entries {
                    if e.cond_len > 0 {
                        continue;
                    }
                    let surf = self.entry_surface(e);
                    if seen.insert(surf.to_string()) {
                        out.push(GeneratedCandidate {
                            surface: surf.to_string(),
                            okuri: None,
                            reading: reading.to_string(),
                            annotation: self.entry_annotation(e).map(String::from),
                            prior_score: rank_to_prior(e.rank as usize),
                            source: CandidateSource::SystemDict,
                            kind: CandidateKind::OkuriAri,
                        });
                        if out.len() >= max_candidates {
                            break;
                        }
                    }
                }
            }
            return out;
        }

        // 2. 送りあり活用自動展開
        let mut okuri_cands: Vec<GeneratedCandidate> = Vec::new();
        for (stem, okuri, skk_key) in okuri_split_candidates(reading) {
            let Some(entries) = self.lookup_ari(&skk_key) else {
                continue;
            };
            // 明示送り条件一致（`[く/往/]`）を先に展開し、次に通常エントリを展開
            for pass in 0..2 {
                for e in entries {
                    if pass == 0 {
                        let Some(req) = self.entry_cond_okuri(e) else {
                            continue;
                        };
                        if !okuri.starts_with(req) {
                            continue;
                        }
                    } else if e.cond_len > 0 {
                        continue;
                    }
                    let stem_surf = self.entry_surface(e);
                    let ann_opt = self.entry_annotation(e);
                    if pass == 1 && annotation_conflicts_with_okuri(stem_surf, ann_opt, &okuri) {
                        continue;
                    }
                    // 語幹がすべてひらがな等の無意味展開を除外
                    if !stem_surf
                        .chars()
                        .any(|c| is_cjk_ideograph(c) || is_katakana(c))
                    {
                        continue;
                    }
                    let surface = format!("{stem_surf}{okuri}");
                    if seen.insert(surface.clone()) {
                        let stem_chars = stem.chars().count();
                        let bonus = if stem_chars >= 2 { 0.05 } else { 0.0 };
                        okuri_cands.push(GeneratedCandidate {
                            surface,
                            okuri: Some(okuri.clone()),
                            reading: reading.to_string(),
                            annotation: ann_opt.map(String::from),
                            prior_score: (rank_to_prior(e.rank as usize) + bonus).min(1.0),
                            source: CandidateSource::SystemDict,
                            kind: CandidateKind::OkuriAri,
                        });
                    }
                }
            }
        }

        // 3. 送りなし辞書（熟語・単漢字・固有名詞・専門用語）
        let mut nasi_cands: Vec<GeneratedCandidate> = Vec::new();
        if let Some(entries) = self.lookup_nasi(reading) {
            for e in entries {
                let surf = self.entry_surface(e);
                if seen.insert(surf.to_string()) {
                    let ann_opt = self.entry_annotation(e);
                    let kind = infer_nasi_kind(surf, ann_opt);
                    let source = if kind == CandidateKind::ProperNoun {
                        CandidateSource::DomainDict
                    } else {
                        CandidateSource::SystemDict
                    };
                    nasi_cands.push(GeneratedCandidate {
                        surface: surf.to_string(),
                        okuri: None,
                        reading: reading.to_string(),
                        annotation: ann_opt.map(String::from),
                        prior_score: rank_to_prior(e.rank as usize),
                        source,
                        kind,
                    });
                }
            }
        }

        // 送りあり候補と送りなし候補が両方ある場合、片方が枠を独占しないようインターリーブして上限適用
        let mut oi = 0usize;
        let mut ni = 0usize;
        while out.len() < max_candidates && (oi < okuri_cands.len() || ni < nasi_cands.len()) {
            // 熟語/一般語(2文字以上)が先頭にあれば先に、単漢字のみなら送りありと交互に入れる
            if ni < nasi_cands.len() {
                out.push(nasi_cands[ni].clone());
                ni += 1;
                if out.len() >= max_candidates {
                    break;
                }
            }
            if oi < okuri_cands.len() {
                out.push(okuri_cands[oi].clone());
                oi += 1;
            }
        }

        out
    }
}

pub fn rank_to_prior(rank: usize) -> f32 {
    1.0 / (1.0 + 0.35 * rank as f32)
}

pub fn is_explicit_okuri_key(reading: &str) -> bool {
    let mut chars = reading.chars();
    let Some(last) = chars.next_back() else {
        return false;
    };
    last.is_ascii_lowercase() && reading.chars().count() >= 2 && !reading.chars().next().unwrap().is_ascii()
}

fn is_hiragana(ch: char) -> bool {
    matches!(ch as u32, 0x3041..=0x3096 | 0x30FC)
}

fn is_katakana(ch: char) -> bool {
    matches!(ch as u32, 0x30A1..=0x30F6)
}

fn infer_nasi_kind(surface: &str, annotation: Option<&str>) -> CandidateKind {
    let mut chars = surface.chars();
    if let (Some(ch), None) = (chars.next(), chars.next())
        && is_cjk_ideograph(ch)
    {
        return CandidateKind::SingleKanji;
    }
    if let Some(ann) = annotation
        && (ann.starts_with('[') || ann.contains("人名") || ann.contains("地名") || ann.contains("駅"))
    {
        return CandidateKind::ProperNoun;
    }
    CandidateKind::Word
}

/// 注釈に `{stem_surface}{別ひらがな}` が明記されている場合に誤活用展開を弾く。
/// 例: `捌;在庫が捌ける` で `okuri = "く"` → 注釈は `捌け`（下一段）なので `捌く` をスキップ。
/// 例: `履;靴を履く` で `okuri = "く"` または `okuri = "いた"`（同じカ行五段活用）→ 許可！
fn annotation_conflicts_with_okuri(
    stem_surface: &str,
    annotation: Option<&str>,
    okuri: &str,
) -> bool {
    let Some(ann) = annotation else {
        return false;
    };
    let Some(okuri_first) = okuri.chars().next() else {
        return false;
    };
    let mut search_from = 0usize;
    while let Some(rel) = ann[search_from..].find(stem_surface) {
        let after_idx = search_from + rel + stem_surface.len();
        if let Some(next_ch) = ann[after_idx..].chars().next()
            && is_hiragana(next_ch)
        {
            // 例: 注釈が「捌ける」「溶ける」なら下一段語尾（け/ける）
            let rest = &ann[after_idx..];
            if rest.starts_with("ける")
                || rest.starts_with("げる")
                || rest.starts_with("せる")
                || rest.starts_with("てる")
                || rest.starts_with("ねる")
                || rest.starts_with("べる")
                || rest.starts_with("める")
                || rest.starts_with("れる")
            {
                // 自他対応の「溶ける↔溶かす」「明ける↔明かす」は許可し、五段終止「捌く/捌いた」等は弾く
                let is_transitive_kasu = rest.starts_with("ける")
                    && (okuri.starts_with("かす")
                        || okuri.starts_with("かし")
                        || okuri.starts_with("かさ")
                        || okuri.starts_with("かせ"));
                if !is_transitive_kasu && okuri_first != next_ch {
                    return true;
                }
            }
            if rest.starts_with("きる") && okuri_first != 'き' {
                return true;
            }
            // 形容詞活用（例: 注釈「高い」に対し「高く/高かった/高くて/高くない/高ければ/高さ」）は許可
            let is_adj_inflection = next_ch == 'い'
                && matches!(
                    okuri,
                    "い" | "く" | "かった" | "かって" | "くて" | "くない" | "ければ" | "さ"
                );
            // 上一段/下一段の語幹直結活用（例: 注釈「診る」「見る」に対し「診て/診た」）は許可
            let is_ichidan_inflection = next_ch == 'る'
                && matches!(
                    okuri,
                    "て" | "た" | "ない" | "ます" | "られる" | "させる" | "よう" | "ろ" | "よ"
                );
            // 音便・促音便（例: 履く->履いた, 行く->行った, 撮る->撮っ）は行が異なっても許可
            let is_onbin = okuri == "っ"
                || okuri == "ん"
                || okuri.starts_with("いた")
                || okuri.starts_with("いて")
                || okuri.starts_with("いだ")
                || okuri.starts_with("いで")
                || okuri.starts_with("った")
                || okuri.starts_with("って")
                || okuri.starts_with("んだ")
                || okuri.starts_with("んで");
            if !is_adj_inflection
                && !is_ichidan_inflection
                && !is_onbin
                && let (Some(ann_row), Some(ok_row)) =
                    (kana_to_okuri_head(next_ch), kana_to_okuri_head(okuri_first))
                && ann_row != ok_row
            {
                return true;
            }
        }
        search_from = after_idx;
        if search_from >= ann.len() {
            break;
        }
    }
    false
}

/// ひらがな 1 文字を SKK 送り仮名頭文字 (a-z) へ変換する。
pub fn kana_to_okuri_head(ch: char) -> Option<char> {
    match ch {
        'あ' | 'い' | 'う' | 'え' | 'お' => Some('a'), // 形容詞/ワ行は別途展開
        'か' | 'き' | 'く' | 'け' | 'こ' => Some('k'),
        'が' | 'ぎ' | 'ぐ' | 'げ' | 'ご' => Some('g'),
        'さ' | 'し' | 'す' | 'せ' | 'そ' => Some('s'),
        'ざ' | 'じ' | 'ず' | 'ぜ' | 'ぞ' => Some('z'),
        'た' | 'ち' | 'つ' | 'て' | 'と' => Some('t'),
        'だ' | 'ぢ' | 'づ' | 'で' | 'ど' => Some('d'),
        'な' | 'に' | 'ぬ' | 'ね' | 'の' => Some('n'),
        'は' | 'ひ' | 'ふ' | 'へ' | 'ほ' => Some('h'),
        'ば' | 'び' | 'ぶ' | 'べ' | 'ぼ' => Some('b'),
        'ま' | 'み' | 'む' | 'め' | 'も' => Some('m'),
        'や' | 'ゆ' | 'よ' => Some('y'),
        'ら' | 'り' | 'る' | 'れ' | 'ろ' => Some('r'),
        'わ' | 'を' => Some('w'),
        _ => None,
    }
}

/// 日本語の有効な送り仮名語尾と対応する SKK 送り頭文字リストを返す（Python 側と完全一致）。
pub fn okuri_split_candidates(reading: &str) -> Vec<(String, String, String)> {
    let chars: Vec<char> = reading.chars().collect();
    if chars.len() < 2 || !chars.iter().all(|&c| is_hiragana(c)) {
        return Vec::new();
    }

    let mut results: Vec<(String, String, String)> = Vec::new();
    let mut seen: HashSet<(String, String)> = HashSet::new();

    // 送り長さ 1..=4 文字を走査（語幹は 1..=5 文字）
    let max_okuri_len = 4usize.min(chars.len() - 1);
    for okuri_len in 1..=max_okuri_len {
        let stem_len = chars.len() - okuri_len;
        if stem_len == 0 || stem_len > 5 {
            continue;
        }
        let stem: String = chars[..stem_len].iter().collect();
        let okuri: String = chars[stem_len..].iter().collect();

        for head in valid_okuri_heads(&stem, &okuri) {
            let skk_key = format!("{stem}{head}");
            if seen.insert((skk_key.clone(), okuri.clone())) {
                results.push((stem.clone(), okuri.clone(), skk_key));
            }
        }
    }
    results
}

fn valid_okuri_heads(stem: &str, okuri: &str) -> Vec<char> {
    let is_iku_stem = stem == "い" || stem == "ゆ";
    // 1. 音便・形容詞・主要活用語尾の明示ルール
    match okuri {
        // カ行五段イ音便 (吐いた/履いた/書いた/描いて)
        "いた" | "いて" | "いたり" | "いたら" => return vec!['k', 'i'],
        // ガ行五段イ音便 (泳いだ/急いで)
        "いだ" | "いで" | "いだり" | "いだら" => return vec!['g'],
        // タ行・ラ行・ワ行五段促音便 (+ 行く/往く のみ 'k' を許可し「書った」を防止)
        "った" | "って" | "ったり" | "ったら" | "っ" => {
            return if is_iku_stem {
                vec!['r', 't', 'w', 'k']
            } else {
                vec!['r', 't', 'w']
            };
        }
        // ナ行・バ行・マ行五段撥音便 (読んだ/飛んだ/死んだ/目論ん)
        "んだ" | "んで" | "んだり" | "んだら" | "ん" => return vec!['m', 'b', 'n'],
        // 形容詞活用 (高い/高く/高かった/高ければ/高くない) + サ行未然「さ」(浸さ/倒さ/流さ)
        "い" => return vec!['i', 'w', 'u'],
        "く" => return vec!['k', 'i'],
        "さ" => return vec!['s', 'i', 'k'],
        "かった" | "かって" | "ければ" | "くない" | "くて" => return vec!['i', 'k'],
        // ワ行五段 (買う/買わ/買い/買え/買お)
        "う" | "わ" | "わない" | "えば" | "おう" => return vec!['w', 'u'],
        // 一般的な 2〜4 文字活用語尾
        "かす" | "かした" | "かして" | "ける" | "けた" | "けて" | "かない" | "きます" | "けば" | "こう" => {
            return vec!['k'];
        }
        "げる" | "げた" | "げて" | "がない" | "ぎます" | "げば" => return vec!['g'],
        "した" | "して" | "さない" | "します" | "せば" | "そう" | "せる" => return vec!['s'],
        "じた" | "じて" | "じる" | "じない" | "じます" | "じれば" => return vec!['z'],
        "たす" | "たした" | "たして" | "たせば" | "たさない" | "たします" => return vec!['t'],
        "てる" | "てた" | "てて" | "たない" | "ちます" | "てば" => return vec!['t'],
        "でる" | "でた" | "でて" | "でない" | "でます" | "でれば" => return vec!['d'],
        "ねる" | "ねた" | "ねて" | "なない" | "にます" => return vec!['n'],
        "べる" | "べた" | "べて" | "ばない" | "びます" => return vec!['b'],
        "める" | "めた" | "めて" | "まない" | "みます" | "めば" => return vec!['m'],
        "れる" | "れた" | "れて" | "らない" | "ります" | "れば" | "ろう" | "る" => return vec!['r'],
        _ => {}
    }

    // 2. 1 文字送り（基本の活用語尾のみ許可）
    if okuri.chars().count() == 1 {
        let ch = okuri.chars().next().unwrap();
        let short_stem = stem.chars().count() <= 2;
        match ch {
            'か' | 'き' | 'け' | 'こ' => return vec!['k'],
            'が' | 'ぎ' | 'ぐ' | 'げ' | 'ご' => return vec!['g'],
            'さ' | 'し' | 'す' | 'せ' | 'そ' => return vec!['s'],
            'ざ' | 'じ' | 'ず' | 'ぜ' | 'ぞ' => return vec!['z'],
            // 上一段1〜2字語幹（診て/見て/着て/似た）の連用「て」「た」を 'r' へ許可
            'て' | 'た' => return if short_stem { vec!['t', 'r'] } else { vec!['t'] },
            'ち' | 'つ' | 'と' => return vec!['t'],
            'だ' | 'ぢ' | 'づ' | 'で' | 'ど' => return vec!['d'],
            'な' | 'に' | 'ぬ' | 'ね' | 'の' => return vec!['n'],
            'ば' | 'び' | 'ぶ' | 'べ' | 'ぼ' => return vec!['b'],
            'ま' | 'み' | 'む' | 'め' | 'も' => return vec!['m'],
            'ら' | 'り' | 'れ' | 'ろ' => return vec!['r'],
            'え' | 'お' => return vec!['w', 'e'],
            _ => {}
        }
    }

    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn haku_and_haita_expand_okuri_and_guard_wrong_conjugation() {
        let skk_text = "\
;; okuri-ari entries.
はk /掃/吐/捌;在庫が捌ける/履;靴を履く/穿;ズボンを穿く/
;; okuri-nasi entries.
はく /箔;金箔/拍;脈拍/白/泊;宿泊/粕;酒粕/
はいた /排他/歯痛/
";
        let dict = SkkDictStore::from_str_skk(skk_text);

        let haku = dict.generate_candidates("はく", 32);
        let surfaces: Vec<&str> = haku.iter().map(|c| c.surface.as_str()).collect();
        assert!(surfaces.contains(&"吐く"), "吐く missing: {surfaces:?}");
        assert!(surfaces.contains(&"履く"), "履く missing: {surfaces:?}");
        assert!(surfaces.contains(&"掃く"), "掃く missing: {surfaces:?}");
        assert!(surfaces.contains(&"白"), "白 missing: {surfaces:?}");
        assert!(!surfaces.contains(&"捌く"), "捌く should be guarded: {surfaces:?}");

        let haku_verb = haku.iter().find(|c| c.surface == "吐く").unwrap();
        assert_eq!(haku_verb.kind, CandidateKind::OkuriAri);
        assert_eq!(haku_verb.okuri.as_deref(), Some("く"));

        let shiro = haku.iter().find(|c| c.surface == "白").unwrap();
        assert_eq!(shiro.kind, CandidateKind::SingleKanji);

        let haita = dict.generate_candidates("はいた", 32);
        let h_surfs: Vec<&str> = haita.iter().map(|c| c.surface.as_str()).collect();
        assert!(h_surfs.contains(&"排他"));
        assert!(h_surfs.contains(&"吐いた"));
        assert!(h_surfs.contains(&"履いた"));
        assert!(h_surfs.contains(&"掃いた"));

        // 形容詞「高い -> 高く」および特別促音便「行く -> 行った」が正しく展開されること
        let skk_adj = "\
;; okuri-ari entries.
たかi /高;値段が高い/
いk /行;学校へ行く/[く/往/]/
";
        let dict2 = SkkDictStore::from_str_skk(skk_adj);
        let takaku: Vec<String> = dict2
            .generate_candidates("たかく", 16)
            .into_iter()
            .map(|c| c.surface)
            .collect();
        assert!(takaku.contains(&"高く".to_string()), "高く missing: {takaku:?}");

        let itta: Vec<String> = dict2
            .generate_candidates("いった", 16)
            .into_iter()
            .map(|c| c.surface)
            .collect();
        assert!(itta.contains(&"行った".to_string()), "行った missing: {itta:?}");
        assert!(!itta.iter().any(|s| s.contains('[') || s.contains(']')));

        // Step 0-B: 条件付きブロック [く/往/]・書った防止・さ行未然・z行・たす・上一段て・溶かす・促音/撥音終端
        let iku: Vec<String> = dict2
            .generate_candidates("いく", 16)
            .into_iter()
            .map(|c| c.surface)
            .collect();
        assert!(iku.contains(&"行く".to_string()), "行く missing: {iku:?}");
        assert!(iku.contains(&"往く".to_string()), "往く missing from [く/往/]: {iku:?}");
        // 条件付き [く/往/] は「いった」には出ないこと
        assert!(!itta.contains(&"往った".to_string()), "往った should not match [く/往/]: {itta:?}");

        let skk3 = "\
;; okuri-ari entries.
かk /書/
とk /溶;水に溶ける/
ひたs /浸/
とz /閉/
はt /果/
みr /診;患者を診る/
とr /撮;写真を-/
もくろm /目論/
";
        let dict3 = SkkDictStore::from_str_skk(skk3);
        let c = |r: &str| -> Vec<String> {
            dict3.generate_candidates(r, 32).into_iter().map(|x| x.surface).collect()
        };
        assert!(!c("かった").contains(&"書った".to_string()), "書った should be blocked");
        assert!(c("とかす").contains(&"溶かす".to_string()), "溶かす missing");
        assert!(c("ひたさ").contains(&"浸さ".to_string()), "浸さ missing");
        assert!(c("とじた").contains(&"閉じた".to_string()), "閉じた missing");
        assert!(c("はたした").contains(&"果たした".to_string()), "果たした missing");
        assert!(c("みて").contains(&"診て".to_string()), "診て missing");
        assert!(c("とっ").contains(&"撮っ".to_string()), "撮っ missing");
        assert!(c("もくろん").contains(&"目論ん".to_string()), "目論ん missing");
    }
}
