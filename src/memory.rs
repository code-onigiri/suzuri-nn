//! 自動記憶ストア (`AutoMemory`)。
//!
//! 特徴:
//! - 「多く選択した時高めに出る」対数頻度 + 緩やかな時間減衰（暴走防止）
//! - 1 単語あたり最大 4 個の代表文脈プロトタイプ（普段の話題 vs 専門話題の使い分け）
//! - 外部辞書にない未知語を確定すると自動で記録し、次回から同じ読みで候補注入
//! - エントリ上限による自動エビクション（600 MB 予算厳守）

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

use crate::dict_cache::QuantizedVec;

const MEM_MAGIC: &[u8; 8] = b"SZMM0001";
const MAX_PROTOTYPES: usize = 4;
const PROTOTYPE_MERGE_COSINE: f32 = 0.72;

/// 1 つの代表文脈プロトタイプ（INT8 量子化）。
#[derive(Debug, Clone)]
pub struct ContextPrototype {
    pub vec: QuantizedVec,
    pub weight: f32,
}

/// 1 つの `(reading, surface)` に対する記憶エントリ。
#[derive(Debug, Clone)]
pub struct MemoryEntry {
    pub surface: String,
    pub annotation: Option<String>,
    /// 時間減衰済みの累積選択回数
    pub decayed_count: f32,
    /// 最終確定 UNIX 時刻（秒）
    pub last_used_secs: u64,
    /// 代表文脈プロトタイプ（最大 4 個）
    pub prototypes: Vec<ContextPrototype>,
}

/// 自動記憶スコアの内訳（Stage 2 リランカーの特徴量にも利用する）。
#[derive(Debug, Clone, Copy, Default)]
pub struct MemoryScore {
    /// 頻度由来のスコア寄与
    pub freq_term: f32,
    /// 文脈類似度由来のスコア寄与
    pub context_term: f32,
    /// 合計ボーナス
    pub total: f32,
    /// 現在の減衰済み選択回数
    pub effective_count: f32,
}

/// 読みごとの自動記憶ストア。
#[derive(Debug, Clone)]
pub struct AutoMemory {
    d_embed: usize,
    half_life_secs: f64,
    max_entries: usize,
    total_entries: usize,
    by_reading: HashMap<String, Vec<MemoryEntry>>,
}

impl AutoMemory {
    pub fn new(d_embed: usize, half_life_secs: f64, max_entries: usize) -> Self {
        Self {
            d_embed,
            half_life_secs: half_life_secs.max(60.0),
            max_entries: max_entries.max(64),
            total_entries: 0,
            by_reading: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.total_entries
    }

    pub fn is_empty(&self) -> bool {
        self.total_entries == 0
    }

    /// 推定メモリ使用量（バイト）。
    pub fn estimated_memory_bytes(&self) -> usize {
        self.total_entries * (96 + MAX_PROTOTYPES * (self.d_embed + 16))
    }

    fn decay_factor(&self, last_secs: u64, now_secs: u64) -> f32 {
        if now_secs <= last_secs {
            return 1.0;
        }
        let dt = (now_secs - last_secs) as f64;
        (0.5f64).powf(dt / self.half_life_secs) as f32
    }

    /// ユーザー確定を記録する。未知語であってもそのまま自動登録される。
    pub fn record_commit(
        &mut self,
        reading: &str,
        surface: &str,
        annotation: Option<&str>,
        context_vec: &[f32],
        now_secs: u64,
    ) {
        if reading.is_empty() || surface.is_empty() {
            return;
        }
        let decay_half_life = self.half_life_secs;
        let d_embed = self.d_embed;

        let list = self.by_reading.entry(reading.to_string()).or_default();
        if let Some(entry) = list.iter_mut().find(|e| e.surface == surface) {
            let decay = if now_secs > entry.last_used_secs {
                (0.5f64).powf((now_secs - entry.last_used_secs) as f64 / decay_half_life) as f32
            } else {
                1.0
            };
            entry.decayed_count = entry.decayed_count * decay + 1.0;
            entry.last_used_secs = now_secs.max(entry.last_used_secs);
            for p in &mut entry.prototypes {
                p.weight *= decay;
            }
            if entry.annotation.is_none()
                && let Some(ann) = annotation
            {
                entry.annotation = Some(ann.to_string());
            }
            if context_vec.len() == d_embed {
                update_prototypes(&mut entry.prototypes, context_vec);
            }
            return;
        }

        // 新規登録（未知語・初出表記）
        let mut prototypes = Vec::new();
        if context_vec.len() == d_embed {
            prototypes.push(ContextPrototype {
                vec: QuantizedVec::quantize(context_vec),
                weight: 1.0,
            });
        }
        list.push(MemoryEntry {
            surface: surface.to_string(),
            annotation: annotation.map(|s| s.to_string()),
            decayed_count: 1.0,
            last_used_secs: now_secs,
            prototypes,
        });
        self.total_entries += 1;

        if self.total_entries > self.max_entries {
            self.evict_weakest(now_secs);
        }
    }

    /// 誤変換確定の取り消し（Backspace 訂正時など）: カウントを減算し 0 以下なら除去する。
    pub fn undo_commit(&mut self, reading: &str, surface: &str) {
        if let Some(list) = self.by_reading.get_mut(reading) {
            if let Some(pos) = list.iter().position(|e| e.surface == surface) {
                list[pos].decayed_count -= 1.0;
                if list[pos].decayed_count <= 0.05 {
                    list.swap_remove(pos);
                    self.total_entries = self.total_entries.saturating_sub(1);
                }
            }
            if list.is_empty() {
                self.by_reading.remove(reading);
            }
        }
    }

    /// 指定 `(reading, surface)` の自動記憶スコアを計算する。
    pub fn score(
        &self,
        reading: &str,
        surface: &str,
        context_vec: &[f32],
        now_secs: u64,
        alpha_freq: f32,
        beta_ctx: f32,
    ) -> MemoryScore {
        let Some(list) = self.by_reading.get(reading) else {
            return MemoryScore::default();
        };
        let Some(entry) = list.iter().find(|e| e.surface == surface) else {
            return MemoryScore::default();
        };
        self.score_entry(entry, context_vec, now_secs, alpha_freq, beta_ctx)
    }

    /// ある読みに紐づく自動記憶エントリ一覧を返す（未知語の自動候補注入に使用）。
    pub fn entries_for_reading(&self, reading: &str) -> &[MemoryEntry] {
        self.by_reading
            .get(reading)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn score_entry(
        &self,
        entry: &MemoryEntry,
        context_vec: &[f32],
        now_secs: u64,
        alpha_freq: f32,
        beta_ctx: f32,
    ) -> MemoryScore {
        let eff = entry.decayed_count * self.decay_factor(entry.last_used_secs, now_secs);
        let freq_term = alpha_freq * (1.0 + eff).ln();
        let best_sim = if context_vec.len() == self.d_embed && !entry.prototypes.is_empty() {
            entry
                .prototypes
                .iter()
                .map(|p| cosine_f32_q8(context_vec, &p.vec))
                .fold(0.0f32, f32::max)
        } else {
            0.0
        };
        // 1 回の偶然選択で文脈項が暴走しないよう、回数に応じて 0..1 へランプアップ
        let confidence = (eff / 3.0).min(1.0);
        let context_term = beta_ctx * best_sim * confidence;
        MemoryScore {
            freq_term,
            context_term,
            total: freq_term + context_term,
            effective_count: eff,
        }
    }

    /// 上限超過時に最も弱いエントリ群（約 10%）を削除する。
    fn evict_weakest(&mut self, now_secs: u64) {
        let drop_target = (self.max_entries / 10).max(1);
        let mut ranked: Vec<(f32, String, usize)> = Vec::with_capacity(self.total_entries);
        for (reading, entries) in &self.by_reading {
            for (idx, e) in entries.iter().enumerate() {
                let eff = e.decayed_count * self.decay_factor(e.last_used_secs, now_secs);
                ranked.push((eff, reading.clone(), idx));
            }
        }
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut to_remove: HashMap<String, Vec<usize>> = HashMap::new();
        for (_, reading, idx) in ranked.into_iter().take(drop_target) {
            to_remove.entry(reading).or_default().push(idx);
        }
        for (reading, mut indices) in to_remove {
            indices.sort_unstable_by(|a, b| b.cmp(a));
            if let Some(list) = self.by_reading.get_mut(&reading) {
                for idx in indices {
                    if idx < list.len() {
                        list.swap_remove(idx);
                        self.total_entries = self.total_entries.saturating_sub(1);
                    }
                }
                if list.is_empty() {
                    self.by_reading.remove(&reading);
                }
            }
        }
    }

    /// バイナリ形式でディスクへ保存する（明示 flush 付き）。
    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        let f = File::create(path)?;
        let mut bw = io::BufWriter::new(f);
        self.write_to(&mut bw)?;
        bw.flush()
    }

    pub fn write_to<W: Write>(&self, mut w: W) -> io::Result<()> {
        w.write_all(MEM_MAGIC)?;
        w.write_all(&(self.d_embed as u16).to_le_bytes())?;
        w.write_all(&self.half_life_secs.to_le_bytes())?;
        w.write_all(&(self.max_entries as u32).to_le_bytes())?;
        w.write_all(&(self.by_reading.len() as u32).to_le_bytes())?;

        for (reading, entries) in &self.by_reading {
            write_str(&mut w, reading)?;
            w.write_all(&(entries.len() as u32).to_le_bytes())?;
            for e in entries {
                write_str(&mut w, &e.surface)?;
                write_str(&mut w, e.annotation.as_deref().unwrap_or(""))?;
                w.write_all(&e.decayed_count.to_le_bytes())?;
                w.write_all(&e.last_used_secs.to_le_bytes())?;
                w.write_all(&(e.prototypes.len() as u8).to_le_bytes())?;
                for p in &e.prototypes {
                    w.write_all(&p.weight.to_le_bytes())?;
                    w.write_all(&p.vec.scale.to_le_bytes())?;
                    let raw: &[u8] = unsafe {
                        std::slice::from_raw_parts(p.vec.data.as_ptr() as *const u8, p.vec.data.len())
                    };
                    w.write_all(raw)?;
                }
            }
        }
        Ok(())
    }

    /// バイナリファイルから自動記憶を復元する。
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let f = File::open(path)?;
        Self::read_from(io::BufReader::new(f))
    }

    pub fn read_from<R: Read>(mut r: R) -> io::Result<Self> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != MEM_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid memory magic",
            ));
        }
        let d_embed = read_u16(&mut r)? as usize;
        let half_life_secs = read_f64(&mut r)?;
        let max_entries = read_u32(&mut r)? as usize;
        let num_readings = read_u32(&mut r)? as usize;

        let mut by_reading = HashMap::with_capacity(num_readings);
        let mut total_entries = 0usize;
        for _ in 0..num_readings {
            let reading = read_str(&mut r)?;
            let count = read_u32(&mut r)? as usize;
            let mut entries = Vec::with_capacity(count);
            for _ in 0..count {
                let surface = read_str(&mut r)?;
                let ann = read_str(&mut r)?;
                let annotation = if ann.is_empty() { None } else { Some(ann) };
                let decayed_count = read_f32(&mut r)?;
                let last_used_secs = read_u64(&mut r)?;
                let mut b1 = [0u8; 1];
                r.read_exact(&mut b1)?;
                let n_proto = b1[0] as usize;
                let mut prototypes = Vec::with_capacity(n_proto);
                for _ in 0..n_proto {
                    let weight = read_f32(&mut r)?;
                    let scale = read_f32(&mut r)?;
                    let mut raw = vec![0u8; d_embed];
                    r.read_exact(&mut raw)?;
                    let data = raw.into_iter().map(|b| b as i8).collect();
                    prototypes.push(ContextPrototype {
                        vec: QuantizedVec { scale, data },
                        weight,
                    });
                }
                entries.push(MemoryEntry {
                    surface,
                    annotation,
                    decayed_count,
                    last_used_secs,
                    prototypes,
                });
                total_entries += 1;
            }
            by_reading.insert(reading, entries);
        }
        Ok(Self {
            d_embed,
            half_life_secs,
            max_entries,
            total_entries,
            by_reading,
        })
    }
}

fn update_prototypes(prototypes: &mut Vec<ContextPrototype>, ctx: &[f32]) {
    let mut best_idx = None;
    let mut best_sim = -1.0f32;
    for (i, p) in prototypes.iter().enumerate() {
        let sim = cosine_f32_q8(ctx, &p.vec);
        if sim > best_sim {
            best_sim = sim;
            best_idx = Some(i);
        }
    }

    if let Some(idx) = best_idx
        && best_sim >= PROTOTYPE_MERGE_COSINE
    {
        // 既存プロトタイプへ移動平均マージ
        let p = &mut prototypes[idx];
        let mut merged = Vec::with_capacity(ctx.len());
        p.vec.dequantize_into(&mut merged);
        let alpha = 1.0 / (p.weight + 1.0).min(10.0);
        for (m, &c) in merged.iter_mut().zip(ctx.iter()) {
            *m = *m * (1.0 - alpha) + c * alpha;
        }
        normalize_in_place(&mut merged);
        p.vec = QuantizedVec::quantize(&merged);
        p.weight += 1.0;
        return;
    }

    let new_proto = ContextPrototype {
        vec: QuantizedVec::quantize(ctx),
        weight: 1.0,
    };
    if prototypes.len() < MAX_PROTOTYPES {
        prototypes.push(new_proto);
    } else if let Some((weak_idx, _)) = prototypes
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.weight.total_cmp(&b.1.weight))
    {
        prototypes[weak_idx] = new_proto;
    }
}

fn cosine_f32_q8(a: &[f32], b: &QuantizedVec) -> f32 {
    if a.len() != b.data.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &q) in a.iter().zip(b.data.iter()) {
        let y = q as f32 * b.scale;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom > 1e-8 { dot / denom } else { 0.0 }
}

fn normalize_in_place(v: &mut [f32]) {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

fn write_str<W: Write>(w: &mut W, s: &str) -> io::Result<()> {
    let bytes = s.as_bytes();
    let len = u16::try_from(bytes.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "string too long"))?;
    w.write_all(&len.to_le_bytes())?;
    w.write_all(bytes)
}

fn read_str<R: Read>(r: &mut R) -> io::Result<String> {
    let len = read_u16(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn read_u16<R: Read>(r: &mut R) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32<R: Read>(r: &mut R) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_f64<R: Read>(r: &mut R) -> io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_selection_increases_score_and_persists() {
        let mut mem = AutoMemory::new(4, 30.0 * 86400.0, 100);
        let ctx_it = [1.0, 0.0, 0.0, 0.0];
        let ctx_other = [0.0, 1.0, 0.0, 0.0];

        // 未知語「硯NN」を IT 文脈で 4 回選択
        for t in 0..4 {
            mem.record_commit("すずり", "硯NN", Some("IME"), &ctx_it, 1000 + t * 60);
        }

        let s_it = mem.score("すずり", "硯NN", &ctx_it, 2000, 0.45, 0.35);
        let s_other = mem.score("すずり", "硯NN", &ctx_other, 2000, 0.45, 0.35);
        assert!(s_it.total > s_other.total);
        assert!(s_other.freq_term > 0.5);

        let mut blob = Vec::new();
        mem.write_to(&mut blob).unwrap();
        let restored = AutoMemory::read_from(blob.as_slice()).unwrap();
        let s_restored = restored.score("すずり", "硯NN", &ctx_it, 2000, 0.45, 0.35);
        assert!((s_restored.total - s_it.total).abs() < 1e-4);
    }
}
