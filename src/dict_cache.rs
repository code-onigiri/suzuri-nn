//! 事前計算済み辞書ベクトルキャッシュ (`.szdc`, `SZDC0003`) と実行時キャッシュ。
//!
//! v3 追加機能:
//! - 各エントリにコーパス頻度事前確率 `freq_u8: u8` (`0` = 未集計/バックオフ, `1..=255` = `(v-1)/254.0`) を格納
//! - `reading` + `surface` 単位の条件付き頻度テーブル (`freq_table`: `(reading_surface_hash -> f32)`) も同ファイルに同梱可能

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

use crate::types::CandidateKind;

const CACHE_MAGIC: &[u8; 8] = b"SZDC0003";
const MAX_CACHE_ENTRIES: usize = 5_000_000;

/// 候補埋め込みの 64-bit FNV-1a ハッシュ `(kind, surface, okuri, annotation)`。
pub fn candidate_key_hash(
    surface: &str,
    okuri: Option<&str>,
    kind: CandidateKind,
    annotation: Option<&str>,
) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;
    let mut h = FNV_OFFSET;
    let feed = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= b as u64;
            *h = h.wrapping_mul(FNV_PRIME);
        }
    };
    feed(&mut h, &[kind as u8, 0x1f]);
    feed(&mut h, surface.as_bytes());
    feed(&mut h, &[0x1f]);
    if let Some(ok) = okuri {
        feed(&mut h, ok.as_bytes());
    }
    feed(&mut h, &[0x1f]);
    if let Some(a) = annotation {
        feed(&mut h, a.as_bytes());
    }
    h
}

/// コーパス条件付き頻度 `P(surface | reading)` ルックアップ用 64-bit FNV-1a ハッシュ。
pub fn reading_surface_hash(reading: &str, surface: &str) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;
    let mut h = FNV_OFFSET;
    let feed = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= b as u64;
            *h = h.wrapping_mul(FNV_PRIME);
        }
    };
    feed(&mut h, reading.as_bytes());
    feed(&mut h, &[0x1e]);
    feed(&mut h, surface.as_bytes());
    h
}

/// 1 候補の INT8 量子化済み埋め込み。
#[derive(Debug, Clone)]
pub struct QuantizedVec {
    pub scale: f32,
    pub data: Vec<i8>,
}

impl QuantizedVec {
    pub fn quantize(v: &[f32]) -> Self {
        let max_abs = v.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()));
        let scale = if max_abs > 1e-8 { max_abs / 127.0 } else { 1.0 };
        let inv = 1.0 / scale;
        let data = v
            .iter()
            .map(|&x| (x * inv).round().clamp(-127.0, 127.0) as i8)
            .collect();
        Self { scale, data }
    }

    pub fn dequantize_into(&self, out: &mut Vec<f32>) {
        out.clear();
        out.reserve(self.data.len());
        for &q in &self.data {
            out.push(q as f32 * self.scale);
        }
    }
}

/// 静的辞書キャッシュ（ソート済み二分探索）＋ コーパス条件付き頻度テーブル ＋ 実行時キャッシュ。
#[derive(Debug, Clone)]
pub struct DictEmbeddingCache {
    d_embed: usize,
    vocab_fingerprint: u64,
    keys: Vec<(u64, f32)>,
    slab: Vec<i8>,
    /// ソート済み `(reading_surface_hash, freq_u8)` (`freq_u8 / 255.0`)
    freq_entries: Vec<(u64, u8)>,
    runtime: HashMap<u64, QuantizedVec>,
    runtime_capacity: usize,
}

impl DictEmbeddingCache {
    pub fn empty(d_embed: usize, vocab_fingerprint: u64) -> Self {
        Self {
            d_embed,
            vocab_fingerprint,
            keys: Vec::new(),
            slab: Vec::new(),
            freq_entries: Vec::new(),
            runtime: HashMap::new(),
            runtime_capacity: 16_384,
        }
    }

    pub fn d_embed(&self) -> usize {
        self.d_embed
    }

    pub fn vocab_fingerprint(&self) -> u64 {
        self.vocab_fingerprint
    }

    pub fn static_len(&self) -> usize {
        self.keys.len()
    }

    pub fn freq_len(&self) -> usize {
        self.freq_entries.len()
    }

    pub fn runtime_len(&self) -> usize {
        self.runtime.len()
    }

    pub fn estimated_memory_bytes(&self) -> usize {
        self.keys.len() * std::mem::size_of::<(u64, f32)>()
            + self.slab.len()
            + self.freq_entries.len() * std::mem::size_of::<(u64, u8)>()
            + self.runtime.len() * (32 + self.d_embed)
    }

    pub fn from_entries(
        d_embed: usize,
        vocab_fingerprint: u64,
        mut entries: Vec<(u64, QuantizedVec)>,
        mut freq_entries: Vec<(u64, u8)>,
    ) -> Self {
        entries.sort_unstable_by_key(|(k, _)| *k);
        entries.dedup_by_key(|(k, _)| *k);
        freq_entries.sort_unstable_by_key(|(k, _)| *k);
        freq_entries.dedup_by_key(|(k, _)| *k);
        let mut keys = Vec::with_capacity(entries.len());
        let mut slab = Vec::with_capacity(entries.len() * d_embed);
        for (k, qv) in entries {
            assert_eq!(qv.data.len(), d_embed);
            keys.push((k, qv.scale));
            slab.extend_from_slice(&qv.data);
        }
        Self {
            d_embed,
            vocab_fingerprint,
            keys,
            slab,
            freq_entries,
            runtime: HashMap::new(),
            runtime_capacity: 16_384,
        }
    }

    pub fn get(&self, key_hash: u64) -> Option<(f32, &[i8])> {
        if let Ok(idx) = self.keys.binary_search_by_key(&key_hash, |&(k, _)| k) {
            let start = idx * self.d_embed;
            return Some((self.keys[idx].1, &self.slab[start..start + self.d_embed]));
        }
        self.runtime
            .get(&key_hash)
            .map(|qv| (qv.scale, qv.data.as_slice()))
    }

    /// `(reading, surface)` のコーパス条件付き頻度スコア `[0.0, 1.0]` を引く。
    pub fn get_freq_prior(&self, reading: &str, surface: &str) -> Option<f32> {
        if self.freq_entries.is_empty() || reading.is_empty() || surface.is_empty() {
            return None;
        }
        let h = reading_surface_hash(reading, surface);
        self.freq_entries
            .binary_search_by_key(&h, |&(k, _)| k)
            .ok()
            .map(|idx| self.freq_entries[idx].1 as f32 / 255.0)
    }

    pub fn insert_runtime(&mut self, key_hash: u64, vec_f32: &[f32]) {
        if vec_f32.len() != self.d_embed {
            return;
        }
        if self.runtime.len() >= self.runtime_capacity {
            let target = self.runtime_capacity / 2;
            let keys_to_drop: Vec<u64> = self
                .runtime
                .keys()
                .take(self.runtime.len() - target)
                .copied()
                .collect();
            for k in keys_to_drop {
                self.runtime.remove(&k);
            }
        }
        self.runtime.insert(key_hash, QuantizedVec::quantize(vec_f32));
    }

    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        let f = File::create(path)?;
        let mut bw = io::BufWriter::new(f);
        self.write_to(&mut bw)?;
        bw.flush()
    }

    pub fn write_to<W: Write>(&self, mut w: W) -> io::Result<()> {
        w.write_all(CACHE_MAGIC)?;
        w.write_all(&self.vocab_fingerprint.to_le_bytes())?;
        w.write_all(&(self.d_embed as u16).to_le_bytes())?;
        w.write_all(&(self.keys.len() as u32).to_le_bytes())?;
        w.write_all(&(self.freq_entries.len() as u32).to_le_bytes())?;
        w.write_all(&0u16.to_le_bytes())?; // flags
        for &(k, scale) in &self.keys {
            w.write_all(&k.to_le_bytes())?;
            w.write_all(&scale.to_le_bytes())?;
        }
        let raw_slab: &[u8] =
            unsafe { std::slice::from_raw_parts(self.slab.as_ptr() as *const u8, self.slab.len()) };
        w.write_all(raw_slab)?;
        for &(fk, fv) in &self.freq_entries {
            w.write_all(&fk.to_le_bytes())?;
            w.write_all(&[fv])?;
        }
        w.flush()
    }

    pub fn load_from_file<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let f = File::open(path)?;
        Self::read_from(io::BufReader::new(f))
    }

    pub fn read_from<R: Read>(mut r: R) -> io::Result<Self> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != CACHE_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid dict cache magic (expected SZDC0003)",
            ));
        }
        let mut b2 = [0u8; 2];
        let mut b4 = [0u8; 4];
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b8)?;
        let vocab_fingerprint = u64::from_le_bytes(b8);
        r.read_exact(&mut b2)?;
        let d_embed = u16::from_le_bytes(b2) as usize;
        r.read_exact(&mut b4)?;
        let count = u32::from_le_bytes(b4) as usize;
        r.read_exact(&mut b4)?;
        let freq_count = u32::from_le_bytes(b4) as usize;
        r.read_exact(&mut b2)?;
        let flags = u16::from_le_bytes(b2);
        if flags != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported dict cache flags: {flags}"),
            ));
        }
        if d_embed == 0 || d_embed > 2048 || count > MAX_CACHE_ENTRIES || freq_count > MAX_CACHE_ENTRIES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid dict cache header: d_embed={d_embed}, count={count}, freq={freq_count}"),
            ));
        }

        let mut keys = Vec::with_capacity(count);
        let mut prev_k: Option<u64> = None;
        for _ in 0..count {
            r.read_exact(&mut b8)?;
            let k = u64::from_le_bytes(b8);
            if let Some(pk) = prev_k
                && k <= pk
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "dict cache keys are not strictly sorted",
                ));
            }
            prev_k = Some(k);
            r.read_exact(&mut b4)?;
            let scale = f32::from_le_bytes(b4);
            if !scale.is_finite() || scale < 0.0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid non-finite or negative scale in dict cache",
                ));
            }
            keys.push((k, scale));
        }
        let slab_bytes = count
            .checked_mul(d_embed)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "slab overflow"))?;
        let mut slab_u8 = vec![0u8; slab_bytes];
        r.read_exact(&mut slab_u8)?;
        let slab = slab_u8.into_iter().map(|b| b as i8).collect();

        let mut freq_entries = Vec::with_capacity(freq_count);
        let mut prev_fk: Option<u64> = None;
        let mut b1 = [0u8; 1];
        for _ in 0..freq_count {
            r.read_exact(&mut b8)?;
            let fk = u64::from_le_bytes(b8);
            if let Some(pk) = prev_fk
                && fk <= pk
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "dict cache freq keys are not strictly sorted",
                ));
            }
            prev_fk = Some(fk);
            r.read_exact(&mut b1)?;
            freq_entries.push((fk, b1[0]));
        }

        Ok(Self {
            d_embed,
            vocab_fingerprint,
            keys,
            slab,
            freq_entries,
            runtime: HashMap::new(),
            runtime_capacity: 16_384,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_roundtrip_and_freq_lookup() {
        let k1 = candidate_key_hash("吐く", Some("く"), CandidateKind::OkuriAri, Some("息を吐く"));
        let k2 = candidate_key_hash("白", None, CandidateKind::SingleKanji, None);
        let q1 = QuantizedVec::quantize(&[0.5, -0.25, 0.75, 0.0]);
        let q2 = QuantizedVec::quantize(&[-1.0, 0.2, 0.3, 0.4]);
        let f1 = (reading_surface_hash("はく", "履く"), 200u8);
        let cache = DictEmbeddingCache::from_entries(4, 0x1234, vec![(k1, q1), (k2, q2)], vec![f1]);

        let mut buf = Vec::new();
        cache.write_to(&mut buf).unwrap();
        let loaded = DictEmbeddingCache::read_from(buf.as_slice()).unwrap();

        assert_eq!(loaded.static_len(), 2);
        assert_eq!(loaded.freq_len(), 1);
        assert!((loaded.get_freq_prior("はく", "履く").unwrap() - 200.0 / 255.0).abs() < 1e-4);
        assert!(loaded.get_freq_prior("はく", "粕").is_none());
    }
}
