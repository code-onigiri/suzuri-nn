//! `<UNK>` ゼロの Byte-Fallback Subword トークナイザ (`SZTK0002`)。
//!
//! ID 割り当て（Python 学習側と完全一致）:
//! - `0`: `<PAD>`
//! - `1`: `<BOS>`
//! - `2`: `<EOS>`
//! - `3`: `<SEP_OKURI>` (表記 / 送り仮名区切り)
//! - `4`: `<SEP_ANN>` (注釈区切り)
//! - `5`: `<BREAK>` (文脈断絶・左右境界)
//! - `6`: `<KIND_WORD>` (一般熟語・名詞)
//! - `7`: `<KIND_SINGLE_KANJI>` (1文字単漢字)
//! - `8`: `<KIND_OKURI_ARI>` (送りあり動詞・形容詞)
//! - `9`: `<KIND_PROPER>` (固有名詞・専門語)
//! - `10`: `<KIND_MEMORY>` (自動記憶・未知語)
//! - `11..=266`: Raw UTF-8 bytes (`0x00..=0xFF`)
//! - `267..`: 学習済みサブワード（UTF-8 バイト列、最長一致でトークン化）

use std::collections::HashMap;
use std::io::{self, Read, Write};

use crate::types::CandidateKind;

pub const TOKEN_PAD: u32 = 0;
pub const TOKEN_BOS: u32 = 1;
pub const TOKEN_EOS: u32 = 2;
pub const TOKEN_SEP_OKURI: u32 = 3;
pub const TOKEN_SEP_ANN: u32 = 4;
pub const TOKEN_BREAK: u32 = 5;
pub const TOKEN_KIND_WORD: u32 = 6;
pub const TOKEN_KIND_SINGLE_KANJI: u32 = 7;
pub const TOKEN_KIND_OKURI_ARI: u32 = 8;
pub const TOKEN_KIND_PROPER: u32 = 9;
pub const TOKEN_KIND_MEMORY: u32 = 10;
pub const BYTE_TOKEN_OFFSET: u32 = 11;
pub const SUBWORD_TOKEN_OFFSET: u32 = 267;

const TOK_MAGIC: &[u8; 8] = b"SZTK0003";

pub fn kind_to_token(kind: CandidateKind) -> u32 {
    match kind {
        CandidateKind::Word => TOKEN_KIND_WORD,
        CandidateKind::SingleKanji => TOKEN_KIND_SINGLE_KANJI,
        CandidateKind::OkuriAri => TOKEN_KIND_OKURI_ARI,
        CandidateKind::ProperNoun => TOKEN_KIND_PROPER,
        CandidateKind::AutoMemory => TOKEN_KIND_MEMORY,
    }
}

#[derive(Debug, Default, Clone)]
struct TrieNode {
    token_id: Option<u32>,
    children: HashMap<u8, usize>,
}

/// 最長一致 Trie + UTF-8 バイトフォールバックトークナイザ。
#[derive(Debug, Clone)]
pub struct Tokenizer {
    vocab_size: usize,
    nodes: Vec<TrieNode>,
    pieces: Vec<Vec<u8>>,
    fingerprint: u64,
}

impl Tokenizer {
    pub fn byte_only(vocab_size: usize) -> Self {
        Self::from_subwords(Vec::new(), vocab_size)
    }

    pub fn from_subwords(subwords: Vec<Vec<u8>>, vocab_size: usize) -> Self {
        let max_subwords = vocab_size.saturating_sub(SUBWORD_TOKEN_OFFSET as usize);
        let pieces: Vec<Vec<u8>> = subwords
            .into_iter()
            .filter(|p| p.len() >= 2)
            .take(max_subwords)
            .collect();
        let actual_vocab = vocab_size.max(SUBWORD_TOKEN_OFFSET as usize + pieces.len());
        let fingerprint = compute_vocab_fingerprint(actual_vocab, &pieces);
        let mut tok = Self {
            vocab_size: actual_vocab,
            nodes: vec![TrieNode::default()],
            pieces,
            fingerprint,
        };
        tok.rebuild_trie();
        tok
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    pub fn estimated_memory_bytes(&self) -> usize {
        self.pieces.iter().map(|p| p.len() + 24).sum::<usize>() + self.nodes.len() * 64
    }

    /// トークン ID に対応する生の UTF-8 バイト列を返す（特殊トークンは `None`）。
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        static SINGLE_BYTES: [u8; 256] = {
            let mut arr = [0u8; 256];
            let mut i = 0usize;
            while i < 256 {
                arr[i] = i as u8;
                i += 1;
            }
            arr
        };
        if (BYTE_TOKEN_OFFSET..SUBWORD_TOKEN_OFFSET).contains(&id) {
            let b = (id - BYTE_TOKEN_OFFSET) as usize;
            Some(&SINGLE_BYTES[b..b + 1])
        } else if id >= SUBWORD_TOKEN_OFFSET {
            self.pieces
                .get((id - SUBWORD_TOKEN_OFFSET) as usize)
                .map(|v| v.as_slice())
        } else {
            None
        }
    }

    pub fn subword_pieces(&self) -> &[Vec<u8>] {
        &self.pieces
    }

    fn rebuild_trie(&mut self) {
        self.nodes.clear();
        self.nodes.push(TrieNode::default());
        for (idx, piece) in self.pieces.iter().enumerate() {
            let mut cur = 0usize;
            for &b in piece {
                let next = if let Some(&n) = self.nodes[cur].children.get(&b) {
                    n
                } else {
                    let new_idx = self.nodes.len();
                    self.nodes.push(TrieNode::default());
                    self.nodes[cur].children.insert(b, new_idx);
                    new_idx
                };
                cur = next;
            }
            self.nodes[cur].token_id = Some(SUBWORD_TOKEN_OFFSET + idx as u32);
        }
    }

    /// 文字列の先頭から最大 `max_tokens` までエンコードする。
    pub fn encode_into(&self, text: &str, max_tokens: usize, out: &mut Vec<u32>) {
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let limit = out.len().saturating_add(max_tokens);
        while pos < bytes.len() && out.len() < limit {
            let mut cur = 0usize;
            let mut best_id: Option<u32> = None;
            let mut best_len = 0usize;
            let mut i = pos;
            while i < bytes.len() {
                if let Some(&next) = self.nodes[cur].children.get(&bytes[i]) {
                    cur = next;
                    i += 1;
                    if let Some(tid) = self.nodes[cur].token_id {
                        best_id = Some(tid);
                        best_len = i - pos;
                    }
                } else {
                    break;
                }
            }
            if let Some(tid) = best_id {
                out.push(tid);
                pos += best_len;
            } else {
                out.push(BYTE_TOKEN_OFFSET + bytes[pos] as u32);
                pos += 1;
            }
        }
    }

    pub fn encode(&self, text: &str, max_tokens: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len().min(max_tokens));
        self.encode_into(text, max_tokens, &mut out);
        out
    }

    /// カーソル直前（左文脈）向け: 文字末尾側を優先保持してから `max_tokens` トークンを返す。
    /// 長文が渡されてもカーソル直前が絶対に欠落しない。
    pub fn encode_tail(&self, text: &str, max_tokens: usize) -> Vec<u32> {
        if max_tokens == 0 || text.is_empty() {
            return Vec::new();
        }
        // 末尾から最大 `max_tokens * 2` 文字（日本語文字境界安全）を切り出してからエンコード
        let char_budget = max_tokens.saturating_mul(2).max(64);
        let tail_slice = tail_chars(text, char_budget);
        let full = self.encode(tail_slice, tail_slice.len().max(max_tokens));
        if full.len() > max_tokens {
            full[full.len() - max_tokens..].to_vec()
        } else {
            full
        }
    }

    /// 候補を `[KIND] [surface(<=24)] (<SEP_OKURI> [okuri(<=8)]) (<SEP_ANN> [annotation(<=28)])`
    /// 形式でエンコードする（読みショートカット廃止・フィールド境界明示・予算独立）。
    pub fn encode_candidate(
        &self,
        surface: &str,
        okuri: Option<&str>,
        kind: CandidateKind,
        annotation: Option<&str>,
        max_tokens: usize,
    ) -> Vec<u32> {
        let mut out = Vec::with_capacity(max_tokens.min(64));
        if max_tokens == 0 {
            return out;
        }
        out.push(kind_to_token(kind));
        let surf_budget = 24usize.min(max_tokens.saturating_sub(out.len()));
        self.encode_into(surface, surf_budget, &mut out);

        if let Some(ok) = okuri
            && !ok.is_empty()
            && out.len() + 1 < max_tokens
        {
            out.push(TOKEN_SEP_OKURI);
            let ok_budget = 8usize.min(max_tokens.saturating_sub(out.len()));
            self.encode_into(ok, ok_budget, &mut out);
        }
        if let Some(ann) = annotation
            && !ann.is_empty()
            && out.len() + 1 < max_tokens
        {
            out.push(TOKEN_SEP_ANN);
            let ann_budget = 28usize.min(max_tokens.saturating_sub(out.len()));
            self.encode_into(ann, ann_budget, &mut out);
        }
        out
    }

    /// バイナリ形式 (`SZTK0002`) へ書き出す。
    pub fn write_to<W: Write>(&self, mut w: W) -> io::Result<()> {
        w.write_all(TOK_MAGIC)?;
        w.write_all(&(self.vocab_size as u32).to_le_bytes())?;
        w.write_all(&self.fingerprint.to_le_bytes())?;
        w.write_all(&(self.pieces.len() as u32).to_le_bytes())?;
        for piece in &self.pieces {
            let len = u16::try_from(piece.len())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "piece too long"))?;
            w.write_all(&len.to_le_bytes())?;
            w.write_all(piece)?;
        }
        w.flush()
    }

    /// バイナリ形式 (`SZTK0002`) から読み込む。
    pub fn read_from<R: Read>(mut r: R) -> io::Result<Self> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != TOK_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid tokenizer magic (expected SZTK0003)",
            ));
        }
        let mut b4 = [0u8; 4];
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b4)?;
        let vocab_size = u32::from_le_bytes(b4) as usize;
        r.read_exact(&mut b8)?;
        let stored_fp = u64::from_le_bytes(b8);
        r.read_exact(&mut b4)?;
        let count = u32::from_le_bytes(b4) as usize;
        if count > 262_144 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "tokenizer piece count too large",
            ));
        }
        let mut pieces = Vec::with_capacity(count);
        for _ in 0..count {
            let mut b2 = [0u8; 2];
            r.read_exact(&mut b2)?;
            let len = u16::from_le_bytes(b2) as usize;
            let mut bytes = vec![0u8; len];
            r.read_exact(&mut bytes)?;
            pieces.push(bytes);
        }
        let tok = Self::from_subwords(pieces, vocab_size);
        if tok.fingerprint != stored_fp {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "tokenizer fingerprint mismatch (corrupted file)",
            ));
        }
        Ok(tok)
    }
}

/// 候補注釈に含まれる漢字（単漢字および漢字バイグラム）が文脈（左文脈 / 広域）に
/// 出現する重なり度合い `[0.0, 1.0]` を高速に計算する（Python 側と完全一致）。
///
/// 例: `履;靴を履く` の注釈にある `"靴"` が左文脈 `"新しい靴を"` に出現 → 正のオーバーラップ。
pub fn compute_annotation_overlap(
    annotation: Option<&str>,
    surface: &str,
    local_left: Option<&str>,
    global_chunks: &[&str],
) -> f32 {
    let Some(ann) = annotation else {
        return 0.0;
    };
    if ann.is_empty() {
        return 0.0;
    }
    let surf_kanji: Vec<char> = surface
        .chars()
        .filter(|&c| crate::types::is_cjk_ideograph(c))
        .collect();
    let ann_kanji: Vec<char> = ann
        .chars()
        .filter(|&c| crate::types::is_cjk_ideograph(c) && !surf_kanji.contains(&c))
        .collect();
    if ann_kanji.is_empty() {
        return 0.0;
    }

    // 文脈側の漢字集合を構築
    let mut ctx_kanji: std::collections::HashSet<char> = std::collections::HashSet::new();
    let mut ctx_bigrams: std::collections::HashSet<(char, char)> = std::collections::HashSet::new();
    let mut collect_text = |text: &str| {
        let mut prev: Option<char> = None;
        for ch in text.chars() {
            if crate::types::is_cjk_ideograph(ch) {
                ctx_kanji.insert(ch);
                if let Some(p) = prev {
                    ctx_bigrams.insert((p, ch));
                }
                prev = Some(ch);
            } else {
                prev = None;
            }
        }
    };
    if let Some(left) = local_left {
        collect_text(tail_chars(left, 128));
    }
    for &ch in global_chunks.iter().take(64) {
        collect_text(ch);
    }
    if ctx_kanji.is_empty() {
        return 0.0;
    }

    let mut hits = 0.0f32;
    let mut total = 0.0f32;
    // 単漢字一致（重み 1.0）
    let mut seen_u: std::collections::HashSet<char> = std::collections::HashSet::new();
    for &c in &ann_kanji {
        if seen_u.insert(c) {
            total += 1.0;
            if ctx_kanji.contains(&c) {
                hits += 1.0;
            }
        }
    }
    // 漢字バイグラム一致（重み 2.0）
    for win in ann_kanji.windows(2) {
        total += 2.0;
        if ctx_bigrams.contains(&(win[0], win[1])) {
            hits += 2.0;
        }
    }
    if total > 0.0 {
        (hits / total).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// 候補表記が直前文脈または広域文脈に既出かどうかを近接度に応じた `[0.0, 1.0]` で返す。
/// Python `tokenizer::compute_doc_repeat` と 100% 一致する。
pub fn compute_doc_repeat(
    surface: &str,
    local_left: Option<&str>,
    global_chunks: &[&str],
) -> f32 {
    if surface.is_empty() {
        return 0.0;
    }
    let char_len = surface.chars().count();
    let has_cjk_or_kata = surface
        .chars()
        .any(|c| crate::types::is_cjk_ideograph(c) || matches!(c as u32, 0x30A1..=0x30F6));
    if !has_cjk_or_kata {
        return 0.0;
    }
    if char_len >= 2 {
        if let Some(left) = local_left {
            if !left.is_empty() {
                if tail_chars(left, 48).contains(surface) {
                    return 1.0;
                }
                if tail_chars(left, 200).contains(surface) {
                    return 0.7;
                }
            }
        }
        for &ch in global_chunks.iter().take(64) {
            if ch.contains(surface) {
                return 0.45;
            }
        }
        0.0
    } else {
        if let Some(left) = local_left {
            if !left.is_empty() && tail_chars(left, 64).contains(surface) {
                return 0.35;
            }
        }
        0.0
    }
}

pub fn tail_chars(text: &str, max_chars: usize) -> &str {
    let mut count = 0usize;
    for (byte_idx, _) in text.char_indices().rev() {
        count += 1;
        if count >= max_chars {
            return &text[byte_idx..];
        }
    }
    text
}

pub fn compute_vocab_fingerprint(vocab_size: usize, pieces: &[Vec<u8>]) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;
    let mut h = FNV_OFFSET;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
    };
    feed(&(vocab_size as u32).to_le_bytes());
    feed(&(pieces.len() as u32).to_le_bytes());
    for p in pieces {
        feed(&(p.len() as u16).to_le_bytes());
        feed(p);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subword_byte_fallback_and_tail_preserve_cursor() {
        let subwords = vec!["排他".as_bytes().to_vec(), "制御".as_bytes().to_vec()];
        let tok = Tokenizer::from_subwords(subwords, 4096);

        let long_left = format!("{}カーソル直前の排他制御", "あいうえお".repeat(200));
        let tail = tok.encode_tail(&long_left, 16);
        assert!(tail.ends_with(&[SUBWORD_TOKEN_OFFSET, SUBWORD_TOKEN_OFFSET + 1]));

        let cand = tok.encode_candidate("吐く", Some("く"), CandidateKind::OkuriAri, Some("息を吐く"), 64);
        assert_eq!(cand[0], TOKEN_KIND_OKURI_ARI);
        assert!(cand.contains(&TOKEN_SEP_OKURI));
        assert!(cand.contains(&TOKEN_SEP_ANN));

        let mut blob = Vec::new();
        tok.write_to(&mut blob).unwrap();
        let restored = Tokenizer::read_from(blob.as_slice()).unwrap();
        assert_eq!(tok.fingerprint(), restored.fingerprint());
        assert_eq!(cand, restored.encode_candidate("吐く", Some("く"), CandidateKind::OkuriAri, Some("息を吐く"), 64));
    }
}
