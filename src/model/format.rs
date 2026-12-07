//! `.sznn` モデル重みバイナリフォーマット (`SZNN0002`) の読み書きと整合性検証。
//!
//! 構造:
//! - Magic: `b"SZNN0002"` (8B)
//! - `vocab_fingerprint: u64` (8B — 対応する `SZTK0002` トークナイザとの厳格照合用)
//! - `ModelConfig`: 12 個の `u32` (48B)
//! - `tensor_count: u32` (4B)
//! - Tensor entries (count 個):
//!   - `name_len: u16`, `name_utf8: [u8; name_len]`
//!   - `dtype: u8` (`0` = F32, `1` = I8Row)
//!   - `rank: u8`, `dims: [u32; rank]`
//!   - `data_len: u32`, `data_bytes`

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

use crate::model::ops::{LinearWeight, WeightData};
use crate::types::ModelConfig;

const MODEL_MAGIC: &[u8; 8] = b"SZNN0004";
pub const DELTA_LM_MAGIC: &[u8; 8] = b"SZNN0005";
const MAX_TENSORS: usize = 4096;
const MAX_TENSOR_BYTES: usize = 256 * 1024 * 1024;

pub fn peek_model_magic<P: AsRef<Path>>(path: P) -> io::Result<[u8; 8]> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    Ok(magic)
}

pub(crate) fn read_tensors_from<R: Read>(r: &mut R) -> io::Result<HashMap<String, RawTensor>> {
    let n_tensors = read_u32(r)? as usize;
    if n_tensors > MAX_TENSORS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("too many tensors in .sznn: {n_tensors}"),
        ));
    }
    let mut tensors = HashMap::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name_len = read_u16(r)? as usize;
        if name_len == 0 || name_len > 256 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid tensor name length",
            ));
        }
        let mut nb = vec![0u8; name_len];
        r.read_exact(&mut nb)?;
        let name = String::from_utf8(nb)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let mut meta = [0u8; 2];
        r.read_exact(&mut meta)?;
        let dtype = meta[0];
        let rank = meta[1] as usize;
        if rank == 0 || rank > 4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid tensor rank {rank} for {name}"),
            ));
        }
        let mut shape = Vec::with_capacity(rank);
        let mut numel: usize = 1;
        for _ in 0..rank {
            let dim = read_u32(r)? as usize;
            numel = numel
                .checked_mul(dim)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "shape overflow"))?;
            shape.push(dim);
        }
        let data_len = read_u32(r)? as usize;
        if data_len > MAX_TENSOR_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("tensor {name} exceeds max bytes"),
            ));
        }
        let mut raw = vec![0u8; data_len];
        r.read_exact(&mut raw)?;

        let tensor = match dtype {
            0 => {
                if data_len != numel.saturating_mul(4) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("f32 tensor {name} shape/byte length mismatch"),
                    ));
                }
                let data: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                if data.iter().any(|v| !v.is_finite()) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("non-finite value in f32 tensor {name}"),
                    ));
                }
                RawTensor::F32 { shape, data }
            }
            1 => {
                if shape.len() != 2 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "i8_row tensor must be rank 2",
                    ));
                }
                let rows = shape[0];
                let cols = shape[1];
                let expected = rows
                    .checked_mul(cols)
                    .and_then(|rc| rows.checked_mul(4).and_then(|s| rc.checked_add(s)))
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "i8_row size overflow")
                    })?;
                if data_len != expected {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "i8_row byte length mismatch",
                    ));
                }
                let data = raw[..rows * cols].iter().map(|&b| b as i8).collect();
                let scales: Vec<f32> = raw[rows * cols..]
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                if scales.iter().any(|v| !v.is_finite()) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("non-finite scale in i8 tensor {name}"),
                    ));
                }
                RawTensor::I8Row {
                    shape,
                    data,
                    scales,
                }
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unknown tensor dtype {dtype} for {name}"),
                ));
            }
        };
        tensors.insert(name, tensor);
    }
    Ok(tensors)
}

#[derive(Debug, Clone)]
pub enum RawTensor {
    F32 {
        shape: Vec<usize>,
        data: Vec<f32>,
    },
    I8Row {
        shape: Vec<usize>,
        data: Vec<i8>,
        scales: Vec<f32>,
    },
}

/// 名前付きテンソル辞書 + モデル設定 + トークナイザ指紋。
#[derive(Debug, Clone)]
pub struct ModelArchive {
    pub config: ModelConfig,
    pub vocab_fingerprint: u64,
    pub tensors: HashMap<String, RawTensor>,
}

impl ModelArchive {
    pub fn new(config: ModelConfig, vocab_fingerprint: u64) -> Self {
        Self {
            config,
            vocab_fingerprint,
            tensors: HashMap::new(),
        }
    }

    pub fn insert_f32(&mut self, name: impl Into<String>, shape: Vec<usize>, data: Vec<f32>) {
        self.tensors
            .insert(name.into(), RawTensor::F32 { shape, data });
    }

    pub fn insert_linear(&mut self, prefix: &str, w: &LinearWeight) {
        match &w.data {
            WeightData::F32(data) => {
                self.insert_f32(format!("{prefix}.weight"), vec![w.rows, w.cols], data.clone());
            }
            WeightData::I8Row { data, scales, .. } => {
                self.tensors.insert(
                    format!("{prefix}.weight"),
                    RawTensor::I8Row {
                        shape: vec![w.rows, w.cols],
                        data: data.clone(),
                        scales: scales.clone(),
                    },
                );
            }
        }
        if let Some(ref b) = w.bias {
            self.insert_f32(format!("{prefix}.bias"), vec![w.rows], b.clone());
        }
    }

    pub fn take_f32(&self, name: &str, expected_len: usize) -> io::Result<Vec<f32>> {
        match self.tensors.get(name) {
            Some(RawTensor::F32 { data, .. }) if data.len() == expected_len => Ok(data.clone()),
            Some(RawTensor::F32 { data, .. }) => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "tensor {name} length mismatch: expected {expected_len}, got {}",
                    data.len()
                ),
            )),
            Some(_) => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("tensor {name} is not f32"),
            )),
            None => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("missing tensor {name}"),
            )),
        }
    }

    pub fn take_linear(
        &self,
        prefix: &str,
        rows: usize,
        cols: usize,
        has_bias: bool,
    ) -> io::Result<LinearWeight> {
        let w_name = format!("{prefix}.weight");
        let bias = if has_bias {
            Some(self.take_f32(&format!("{prefix}.bias"), rows)?)
        } else {
            None
        };
        match self.tensors.get(&w_name) {
            Some(RawTensor::F32 { shape, data }) if shape == &[rows, cols] => {
                Ok(LinearWeight::from_f32(rows, cols, data.clone(), bias))
            }
            Some(RawTensor::I8Row {
                shape,
                data,
                scales,
            }) if shape == &[rows, cols] && scales.len() == rows => Ok(LinearWeight::from_i8_row(
                rows,
                cols,
                data.clone(),
                scales.clone(),
                bias,
            )),
            Some(_) => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("linear weight {w_name} shape mismatch: expected [{rows}, {cols}]"),
            )),
            None => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("missing linear weight {w_name}"),
            )),
        }
    }

    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        let f = File::create(path)?;
        let mut bw = io::BufWriter::new(f);
        self.write_to(&mut bw)?;
        bw.flush()
    }

    pub fn write_to<W: Write>(&self, mut w: W) -> io::Result<()> {
        w.write_all(MODEL_MAGIC)?;
        w.write_all(&self.vocab_fingerprint.to_le_bytes())?;
        let cfg = &self.config;
        let cfg_fields: [u32; 14] = [
            cfg.vocab_size as u32,
            cfg.d_model as u32,
            cfg.d_embed as u32,
            cfg.n_fast_layers as u32,
            cfg.n_fast_heads as u32,
            cfg.n_global_slots as u32,
            cfg.n_cand_layers as u32,
            cfg.n_rerank_layers as u32,
            cfg.max_global_chunks as u32,
            cfg.max_chunk_tokens as u32,
            cfg.max_cand_tokens as u32,
            cfg.stage1_topk as u32,
            cfg.max_local_mem_tokens as u32,
            cfg.n_cross_heads as u32,
        ];
        for v in cfg_fields {
            w.write_all(&v.to_le_bytes())?;
        }

        let mut names: Vec<&String> = self.tensors.keys().collect();
        names.sort();
        w.write_all(&(names.len() as u32).to_le_bytes())?;
        for name in names {
            let t = &self.tensors[name];
            let nb = name.as_bytes();
            w.write_all(&(nb.len() as u16).to_le_bytes())?;
            w.write_all(nb)?;
            match t {
                RawTensor::F32 { shape, data } => {
                    w.write_all(&[0u8, shape.len() as u8])?;
                    for &d in shape {
                        w.write_all(&(d as u32).to_le_bytes())?;
                    }
                    w.write_all(&((data.len() * 4) as u32).to_le_bytes())?;
                    for &v in data {
                        w.write_all(&v.to_le_bytes())?;
                    }
                }
                RawTensor::I8Row {
                    shape,
                    data,
                    scales,
                } => {
                    w.write_all(&[1u8, shape.len() as u8])?;
                    for &d in shape {
                        w.write_all(&(d as u32).to_le_bytes())?;
                    }
                    let byte_len = data.len() + scales.len() * 4;
                    w.write_all(&(byte_len as u32).to_le_bytes())?;
                    let raw: &[u8] = unsafe {
                        std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len())
                    };
                    w.write_all(raw)?;
                    for &s in scales {
                        w.write_all(&s.to_le_bytes())?;
                    }
                }
            }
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
        if &magic != MODEL_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid .sznn model magic (expected SZNN0003)",
            ));
        }
        let vocab_fingerprint = read_u64(&mut r)?;
        let mut cfg_u32 = [0u32; 14];
        for slot in &mut cfg_u32 {
            *slot = read_u32(&mut r)?;
        }
        let config = ModelConfig {
            vocab_size: cfg_u32[0] as usize,
            d_model: cfg_u32[1] as usize,
            d_embed: cfg_u32[2] as usize,
            n_fast_layers: cfg_u32[3] as usize,
            n_fast_heads: cfg_u32[4] as usize,
            n_global_slots: cfg_u32[5] as usize,
            n_cand_layers: cfg_u32[6] as usize,
            n_rerank_layers: cfg_u32[7] as usize,
            max_global_chunks: cfg_u32[8] as usize,
            max_chunk_tokens: cfg_u32[9] as usize,
            max_cand_tokens: cfg_u32[10] as usize,
            stage1_topk: cfg_u32[11] as usize,
            max_local_mem_tokens: cfg_u32[12] as usize,
            n_cross_heads: cfg_u32[13] as usize,
        };
        config
            .validate()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let n_tensors = read_u32(&mut r)? as usize;
        if n_tensors > MAX_TENSORS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("too many tensors in .sznn: {n_tensors}"),
            ));
        }
        let mut tensors = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name_len = read_u16(&mut r)? as usize;
            if name_len == 0 || name_len > 256 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid tensor name length",
                ));
            }
            let mut nb = vec![0u8; name_len];
            r.read_exact(&mut nb)?;
            let name = String::from_utf8(nb)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let mut meta = [0u8; 2];
            r.read_exact(&mut meta)?;
            let dtype = meta[0];
            let rank = meta[1] as usize;
            if rank == 0 || rank > 4 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid tensor rank {rank} for {name}"),
                ));
            }
            let mut shape = Vec::with_capacity(rank);
            let mut numel: usize = 1;
            for _ in 0..rank {
                let dim = read_u32(&mut r)? as usize;
                numel = numel
                    .checked_mul(dim)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "shape overflow"))?;
                shape.push(dim);
            }
            let data_len = read_u32(&mut r)? as usize;
            if data_len > MAX_TENSOR_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("tensor {name} exceeds max bytes"),
                ));
            }
            let mut raw = vec![0u8; data_len];
            r.read_exact(&mut raw)?;

            let tensor = match dtype {
                0 => {
                    if data_len != numel.saturating_mul(4) {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("f32 tensor {name} shape/byte length mismatch"),
                        ));
                    }
                    let data: Vec<f32> = raw
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    if data.iter().any(|v| !v.is_finite()) {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("non-finite value in f32 tensor {name}"),
                        ));
                    }
                    RawTensor::F32 { shape, data }
                }
                1 => {
                    if shape.len() != 2 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "i8_row tensor must be rank 2",
                        ));
                    }
                    let rows = shape[0];
                    let cols = shape[1];
                    let expected = rows
                        .checked_mul(cols)
                        .and_then(|rc| rows.checked_mul(4).and_then(|s| rc.checked_add(s)))
                        .ok_or_else(|| {
                            io::Error::new(io::ErrorKind::InvalidData, "i8_row size overflow")
                        })?;
                    if data_len != expected {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "i8_row byte length mismatch",
                        ));
                    }
                    let data = raw[..rows * cols].iter().map(|&b| b as i8).collect();
                    let scales: Vec<f32> = raw[rows * cols..]
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    if scales.iter().any(|v| !v.is_finite()) {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("non-finite scale in i8_row tensor {name}"),
                        ));
                    }
                    RawTensor::I8Row {
                        shape,
                        data,
                        scales,
                    }
                }
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("unknown tensor dtype {dtype}"),
                    ));
                }
            };
            if tensors.insert(name.clone(), tensor).is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("duplicate tensor name in .sznn: {name}"),
                ));
            }
        }
        Ok(Self {
            config,
            vocab_fingerprint,
            tensors,
        })
    }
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
