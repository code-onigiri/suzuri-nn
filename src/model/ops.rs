//! 軽量推論向け基本演算カーネル（FP32 / 行単位 INT8 量子化対応）。
//!
//! 外部依存ゼロでビルドでき、Phase 4 で `std::arch::x86_64` の AVX2 / AVX-VNNI
//! SIMD 実装を差し替えやすいように演算境界をここに集約している。

/// 行列重みの格納形式（FP32 または行単位対称 INT8 量子化）。
#[derive(Debug, Clone)]
pub enum WeightData {
    F32(Vec<f32>),
    /// `data.len() == rows * cols`, `scales.len() == rows`,
    /// `row_sums_128[r] == 128 * sum_c(data[r * cols + c] as i32)`（AVX-VNNI オフセット補正用）。
    I8Row {
        data: Vec<i8>,
        scales: Vec<f32>,
        row_sums_128: Vec<i32>,
    },
}

/// 1 ベクトル丸ごとの対称 INT8 量子化バッファ（RMSNorm 直後の滑らかな入力を複数射影で再利用）。
#[derive(Debug, Clone)]
pub struct Q8Vec {
    pub q: Vec<i8>,
    /// AVX-VNNI `vpdpbusd` 向け符号なしオフセット表現 `u[i] = (q[i] as i16 + 128) as u8`（`[1..255]`）。
    pub u: Vec<u8>,
    pub scale: f32,
}

impl Q8Vec {
    pub fn new(len: usize) -> Self {
        Self {
            q: vec![0i8; len],
            u: vec![128u8; len],
            scale: 0.0,
        }
    }

    #[inline]
    pub fn quantize_from(&mut self, x: &[f32]) {
        debug_assert_eq!(self.q.len(), x.len());
        let mut amax = 0.0f32;
        for &v in x {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax < 1e-12 {
            self.scale = 0.0;
            self.q.fill(0);
            self.u.fill(128);
        } else {
            self.scale = amax / 127.0;
            let inv = 127.0 / amax;
            for ((dq, du), &v) in self.q.iter_mut().zip(self.u.iter_mut()).zip(x.iter()) {
                let qi = (v * inv).round().clamp(-127.0, 127.0) as i8;
                *dq = qi;
                *du = (qi as i16 + 128) as u8;
            }
        }
    }
}

/// 2 次元重み行列 `[rows, cols]`（行優先）。
#[derive(Debug, Clone)]
pub struct LinearWeight {
    pub rows: usize,
    pub cols: usize,
    pub data: WeightData,
    pub bias: Option<Vec<f32>>,
}

impl LinearWeight {
    pub fn from_f32(rows: usize, cols: usize, data: Vec<f32>, bias: Option<Vec<f32>>) -> Self {
        assert_eq!(data.len(), rows * cols);
        if let Some(ref b) = bias {
            assert_eq!(b.len(), rows);
        }
        Self {
            rows,
            cols,
            data: WeightData::F32(data),
            bias,
        }
    }

    pub fn from_i8_row(
        rows: usize,
        cols: usize,
        data: Vec<i8>,
        scales: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Self {
        assert_eq!(data.len(), rows * cols);
        assert_eq!(scales.len(), rows);
        let mut row_sums_128 = Vec::with_capacity(rows);
        for r in 0..rows {
            let row = &data[r * cols..(r + 1) * cols];
            let s: i32 = row.iter().map(|&v| v as i32).sum();
            row_sums_128.push(s.wrapping_mul(128));
        }
        Self {
            rows,
            cols,
            data: WeightData::I8Row {
                data,
                scales,
                row_sums_128,
            },
            bias,
        }
    }

    pub fn estimated_bytes(&self) -> usize {
        let w_bytes = match &self.data {
            WeightData::F32(v) => v.len() * 4,
            WeightData::I8Row {
                data,
                scales,
                row_sums_128,
            } => data.len() + scales.len() * 4 + row_sums_128.len() * 4,
        };
        let b_bytes = self.bias.as_ref().map(|b| b.len() * 4).unwrap_or(0);
        w_bytes + b_bytes
    }

    /// `out = W * x (+ bias)` を計算する。`x.len() == cols`, `out.len() == rows`。
    #[inline]
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        match &self.data {
            WeightData::F32(w) => {
                #[cfg(target_arch = "x86_64")]
                {
                    if self.cols >= 16
                        && std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                    {
                        unsafe { matvec_f32_avx2(w, self.rows, self.cols, x, out) };
                    } else {
                        for r in 0..self.rows {
                            let row = &w[r * self.cols..(r + 1) * self.cols];
                            out[r] = dot_f32_scalar(row, x);
                        }
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    for r in 0..self.rows {
                        let row = &w[r * self.cols..(r + 1) * self.cols];
                        out[r] = dot_f32_scalar(row, x);
                    }
                }
            }
            WeightData::I8Row { data, scales, .. } => {
                #[cfg(target_arch = "x86_64")]
                {
                    if self.rows >= 32
                        && self.cols >= 64
                        && self.cols % 32 == 0
                        && self.cols <= 2048
                        && std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                    {
                        if std::arch::is_x86_feature_detected!("avxvnni") {
                            unsafe {
                                matvec_i8_q8_block32_vnni(
                                    data, scales, self.rows, self.cols, x, out,
                                )
                            };
                        } else {
                            unsafe {
                                matvec_i8_q8_avx2(data, scales, self.rows, self.cols, x, out)
                            };
                        }
                    } else if self.cols >= 16
                        && std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                    {
                        unsafe { matvec_i8_avx2(data, scales, self.rows, self.cols, x, out) };
                    } else {
                        for r in 0..self.rows {
                            let row = &data[r * self.cols..(r + 1) * self.cols];
                            out[r] = dot_i8_f32_scalar(row, x) * scales[r];
                        }
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    for r in 0..self.rows {
                        let row = &data[r * self.cols..(r + 1) * self.cols];
                        out[r] = dot_i8_f32_scalar(row, x) * scales[r];
                    }
                }
            }
        }
        if let Some(ref bias) = self.bias {
            for (o, &b) in out.iter_mut().zip(bias.iter()) {
                *o += b;
            }
        }
    }

    /// 1 行 `row_idx` のみと `x` の内積（行スケール・バイアス込み）を計算する。
    #[inline]
    pub fn dot_row(&self, row_idx: usize, x: &[f32]) -> f32 {
        debug_assert!(row_idx < self.rows);
        debug_assert_eq!(x.len(), self.cols);
        let mut v = match &self.data {
            WeightData::F32(w) => {
                let row = &w[row_idx * self.cols..(row_idx + 1) * self.cols];
                dot_f32(row, x)
            }
            WeightData::I8Row { data, scales, .. } => {
                let row = &data[row_idx * self.cols..(row_idx + 1) * self.cols];
                dot_i8_f32(row, x) * scales[row_idx]
            }
        };
        if let Some(ref bias) = self.bias {
            v += bias[row_idx];
        }
        v
    }

    /// 1 行 `row_idx` を FP32 として `dst` へ展開コピーする（ゼロ割当）。
    #[inline]
    pub fn copy_row_f32(&self, row_idx: usize, dst: &mut [f32]) {
        debug_assert!(row_idx < self.rows);
        debug_assert_eq!(dst.len(), self.cols);
        let off = row_idx * self.cols;
        match &self.data {
            WeightData::F32(w) => dst.copy_from_slice(&w[off..off + self.cols]),
            WeightData::I8Row { data, scales, .. } => {
                let s = scales[row_idx];
                let row = &data[off..off + self.cols];
                for i in 0..self.cols {
                    dst[i] = (row[i] as f32) * s;
                }
            }
        }
    }

    pub fn matvec_new(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows];
        self.matvec(x, &mut out);
        out
    }

    /// 事前量子化済み `Q8Vec` に対する先頭 `n_rows` 行のみの超高速整数累積 matvec（AVX-VNNI / AVX2）。
    #[inline]
    pub fn matvec_q8_rows(&self, xq: &Q8Vec, x_f32: &[f32], n_rows: usize, out: &mut [f32]) {
        let nr = n_rows.min(self.rows);
        debug_assert_eq!(xq.q.len(), self.cols);
        debug_assert!(out.len() >= nr);
        match &self.data {
            WeightData::I8Row {
                data,
                scales,
                row_sums_128,
            } => {
                #[cfg(target_arch = "x86_64")]
                {
                    if self.cols >= 32 && self.cols % 32 == 0 {
                        if std::arch::is_x86_feature_detected!("avx2")
                            && std::arch::is_x86_feature_detected!("avxvnni")
                        {
                            unsafe {
                                matvec_i8_q8_single_vnni(
                                    data,
                                    scales,
                                    row_sums_128,
                                    nr,
                                    self.cols,
                                    &xq.u,
                                    xq.scale,
                                    &mut out[..nr],
                                )
                            };
                            if let Some(ref bias) = self.bias {
                                for r in 0..nr {
                                    out[r] += bias[r];
                                }
                            }
                            return;
                        } else if std::arch::is_x86_feature_detected!("avx2") {
                            unsafe {
                                matvec_i8_q8_single_avx2(
                                    data,
                                    scales,
                                    nr,
                                    self.cols,
                                    &xq.q,
                                    xq.scale,
                                    &mut out[..nr],
                                )
                            };
                            if let Some(ref bias) = self.bias {
                                for r in 0..nr {
                                    out[r] += bias[r];
                                }
                            }
                            return;
                        }
                    }
                }
                for r in 0..nr {
                    let row = &data[r * self.cols..(r + 1) * self.cols];
                    out[r] = dot_i8_f32_scalar(row, x_f32) * scales[r];
                }
            }
            WeightData::F32(w) => {
                for r in 0..nr {
                    let row = &w[r * self.cols..(r + 1) * self.cols];
                    out[r] = dot_f32(row, x_f32);
                }
            }
        }
        if let Some(ref bias) = self.bias {
            for r in 0..nr {
                out[r] += bias[r];
            }
        }
    }

    /// 事前量子化済み `Q8Vec` に対する超高速整数累積 matvec（post-RMSNorm 入力向け）。
    #[inline]
    pub fn matvec_q8(&self, xq: &Q8Vec, x_f32: &[f32], out: &mut [f32]) {
        self.matvec_q8_rows(xq, x_f32, self.rows, out);
    }

    /// `batch` 本の事前量子化済み `Q8Vec` に対し、先頭 `n_rows` 行を一括計算する（重み読込を最大 4× 共有）。
    /// `xs_f32` は `[batch * cols]`、`outs` は `[batch * out_stride]` (`out_stride >= n_rows`)。
    pub fn matmul_q8_rows_batch(
        &self,
        xqs: &[Q8Vec],
        xs_f32: &[f32],
        n_rows: usize,
        outs: &mut [f32],
        out_stride: usize,
    ) {
        let b_len = xqs.len();
        if b_len == 0 {
            return;
        }
        let nr = n_rows.min(self.rows);
        debug_assert!(out_stride >= nr);
        debug_assert!(outs.len() >= b_len * out_stride);
        if b_len == 1 {
            self.matvec_q8_rows(&xqs[0], &xs_f32[..self.cols], nr, &mut outs[..nr]);
            return;
        }
        match &self.data {
            WeightData::I8Row {
                data,
                scales,
                row_sums_128,
            } => {
                #[cfg(target_arch = "x86_64")]
                {
                    if self.cols >= 32 && self.cols % 32 == 0 {
                        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
                        let has_vnni = has_avx2 && std::arch::is_x86_feature_detected!("avxvnni");
                        if has_vnni || has_avx2 {
                            let mut b0 = 0usize;
                            while b0 + 4 <= b_len {
                                let (o0, o1, o2, o3) = {
                                    let s = &mut outs[b0 * out_stride..(b0 + 4) * out_stride];
                                    let (s0, rest) = s.split_at_mut(out_stride);
                                    let (s1, rest) = rest.split_at_mut(out_stride);
                                    let (s2, s3) = rest.split_at_mut(out_stride);
                                    (&mut s0[..nr], &mut s1[..nr], &mut s2[..nr], &mut s3[..nr])
                                };
                                if has_vnni {
                                    unsafe {
                                        matmul_i8_q8_batch4_vnni(
                                            data,
                                            scales,
                                            row_sums_128,
                                            nr,
                                            self.cols,
                                            [
                                                &xqs[b0].u,
                                                &xqs[b0 + 1].u,
                                                &xqs[b0 + 2].u,
                                                &xqs[b0 + 3].u,
                                            ],
                                            [
                                                xqs[b0].scale,
                                                xqs[b0 + 1].scale,
                                                xqs[b0 + 2].scale,
                                                xqs[b0 + 3].scale,
                                            ],
                                            [o0, o1, o2, o3],
                                        );
                                    }
                                } else {
                                    unsafe {
                                        matmul_i8_q8_batch4_avx2(
                                            data,
                                            scales,
                                            nr,
                                            self.cols,
                                            [
                                                &xqs[b0].q,
                                                &xqs[b0 + 1].q,
                                                &xqs[b0 + 2].q,
                                                &xqs[b0 + 3].q,
                                            ],
                                            [
                                                xqs[b0].scale,
                                                xqs[b0 + 1].scale,
                                                xqs[b0 + 2].scale,
                                                xqs[b0 + 3].scale,
                                            ],
                                            [o0, o1, o2, o3],
                                        );
                                    }
                                }
                                b0 += 4;
                            }
                            while b0 + 2 <= b_len {
                                let (o0, o1) = {
                                    let s = &mut outs[b0 * out_stride..(b0 + 2) * out_stride];
                                    let (s0, s1) = s.split_at_mut(out_stride);
                                    (&mut s0[..nr], &mut s1[..nr])
                                };
                                if has_vnni {
                                    unsafe {
                                        matmul_i8_q8_batch2_vnni(
                                            data,
                                            scales,
                                            row_sums_128,
                                            nr,
                                            self.cols,
                                            [&xqs[b0].u, &xqs[b0 + 1].u],
                                            [xqs[b0].scale, xqs[b0 + 1].scale],
                                            [o0, o1],
                                        );
                                    }
                                } else {
                                    unsafe {
                                        matvec_i8_q8_single_avx2(
                                            data,
                                            scales,
                                            nr,
                                            self.cols,
                                            &xqs[b0].q,
                                            xqs[b0].scale,
                                            o0,
                                        );
                                        matvec_i8_q8_single_avx2(
                                            data,
                                            scales,
                                            nr,
                                            self.cols,
                                            &xqs[b0 + 1].q,
                                            xqs[b0 + 1].scale,
                                            o1,
                                        );
                                    }
                                }
                                b0 += 2;
                            }
                            if b0 < b_len {
                                let o = &mut outs[b0 * out_stride..b0 * out_stride + nr];
                                if has_vnni {
                                    unsafe {
                                        matvec_i8_q8_single_vnni(
                                            data,
                                            scales,
                                            row_sums_128,
                                            nr,
                                            self.cols,
                                            &xqs[b0].u,
                                            xqs[b0].scale,
                                            o,
                                        );
                                    }
                                } else {
                                    unsafe {
                                        matvec_i8_q8_single_avx2(
                                            data,
                                            scales,
                                            nr,
                                            self.cols,
                                            &xqs[b0].q,
                                            xqs[b0].scale,
                                            o,
                                        );
                                    }
                                }
                            }
                            if let Some(ref bias) = self.bias {
                                for b in 0..b_len {
                                    let o = &mut outs[b * out_stride..b * out_stride + nr];
                                    for r in 0..nr {
                                        o[r] += bias[r];
                                    }
                                }
                            }
                            return;
                        }
                    }
                }
                for b in 0..b_len {
                    self.matvec_q8_rows(
                        &xqs[b],
                        &xs_f32[b * self.cols..(b + 1) * self.cols],
                        nr,
                        &mut outs[b * out_stride..b * out_stride + nr],
                    );
                }
            }
            WeightData::F32(_) => {
                for b in 0..b_len {
                    self.matvec_q8_rows(
                        &xqs[b],
                        &xs_f32[b * self.cols..(b + 1) * self.cols],
                        nr,
                        &mut outs[b * out_stride..b * out_stride + nr],
                    );
                }
            }
        }
    }

    #[inline]
    pub fn matmul_q8_batch(
        &self,
        xqs: &[Q8Vec],
        xs_f32: &[f32],
        outs: &mut [f32],
        out_stride: usize,
    ) {
        self.matmul_q8_rows_batch(xqs, xs_f32, self.rows, outs, out_stride);
    }

    /// `batch` 本の FP32 入力に対する 32要素 Q8_0 ブロック量子化一括行列積（`o_proj` / `ffn_down` 向け、重み 4× 再利用）。
    /// `xs` は `[batch * cols]`、`outs` は `[batch * out_stride]` (`out_stride >= rows`)。
    pub fn matmul_f32_batch(
        &self,
        xs: &[f32],
        batch: usize,
        outs: &mut [f32],
        out_stride: usize,
    ) {
        if batch == 0 {
            return;
        }
        debug_assert!(out_stride >= self.rows);
        if batch == 1 {
            self.matvec(&xs[..self.cols], &mut outs[..self.rows]);
            return;
        }
        match &self.data {
            WeightData::I8Row { data, scales, .. } => {
                #[cfg(target_arch = "x86_64")]
                {
                    if self.rows >= 32
                        && self.cols >= 64
                        && self.cols % 32 == 0
                        && self.cols <= 2048
                        && std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                    {
                        let has_vnni = std::arch::is_x86_feature_detected!("avxvnni");
                        let n_blocks = self.cols / 32;
                        let mut qx_all = vec![0i8; batch * self.cols];
                        let mut xs_all = vec![0.0f32; batch * n_blocks];
                        for b in 0..batch {
                            quantize_block32(
                                &xs[b * self.cols..(b + 1) * self.cols],
                                &mut qx_all[b * self.cols..(b + 1) * self.cols],
                                &mut xs_all[b * n_blocks..(b + 1) * n_blocks],
                            );
                        }
                        let mut b0 = 0usize;
                        while b0 + 4 <= batch {
                            let s = &mut outs[b0 * out_stride..(b0 + 4) * out_stride];
                            let (s0, rest) = s.split_at_mut(out_stride);
                            let (s1, rest) = rest.split_at_mut(out_stride);
                            let (s2, s3) = rest.split_at_mut(out_stride);
                            let qps = [
                                &qx_all[b0 * self.cols..(b0 + 1) * self.cols],
                                &qx_all[(b0 + 1) * self.cols..(b0 + 2) * self.cols],
                                &qx_all[(b0 + 2) * self.cols..(b0 + 3) * self.cols],
                                &qx_all[(b0 + 3) * self.cols..(b0 + 4) * self.cols],
                            ];
                            let sps = [
                                &xs_all[b0 * n_blocks..(b0 + 1) * n_blocks],
                                &xs_all[(b0 + 1) * n_blocks..(b0 + 2) * n_blocks],
                                &xs_all[(b0 + 2) * n_blocks..(b0 + 3) * n_blocks],
                                &xs_all[(b0 + 3) * n_blocks..(b0 + 4) * n_blocks],
                            ];
                            let ops = [
                                &mut s0[..self.rows],
                                &mut s1[..self.rows],
                                &mut s2[..self.rows],
                                &mut s3[..self.rows],
                            ];
                            if has_vnni {
                                unsafe {
                                    matmul_i8_q8_block32_batch4_vnni(
                                        data, scales, self.rows, self.cols, qps, sps, ops,
                                    );
                                }
                            } else {
                                unsafe {
                                    matmul_i8_q8_block32_batch4_avx2(
                                        data, scales, self.rows, self.cols, qps, sps, ops,
                                    );
                                }
                            }
                            b0 += 4;
                        }
                        while b0 < batch {
                            self.matvec(
                                &xs[b0 * self.cols..(b0 + 1) * self.cols],
                                &mut outs[b0 * out_stride..b0 * out_stride + self.rows],
                            );
                            b0 += 1;
                        }
                        if let Some(ref bias) = self.bias {
                            // NOTE: `b0` remainder above already added bias inside `self.matvec`;
                            // add bias ONLY for the batch4 portion [0..(batch/4)*4].
                            let b4_end = (batch / 4) * 4;
                            for b in 0..b4_end {
                                let o = &mut outs[b * out_stride..b * out_stride + self.rows];
                                for r in 0..self.rows {
                                    o[r] += bias[r];
                                }
                            }
                        }
                        return;
                    }
                }
                for b in 0..batch {
                    self.matvec(
                        &xs[b * self.cols..(b + 1) * self.cols],
                        &mut outs[b * out_stride..b * out_stride + self.rows],
                    );
                }
            }
            WeightData::F32(_) => {
                for b in 0..batch {
                    self.matvec(
                        &xs[b * self.cols..(b + 1) * self.cols],
                        &mut outs[b * out_stride..b * out_stride + self.rows],
                    );
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn quantize_block32(x: &[f32], qx: &mut [i8], x_scales: &mut [f32]) {
    let n_blocks = x.len() / 32;
    for b in 0..n_blocks {
        let base = b * 32;
        let mut amax = 0.0f32;
        for j in 0..32 {
            let v = x[base + j].abs();
            if v > amax {
                amax = v;
            }
        }
        if amax < 1e-12 {
            x_scales[b] = 0.0;
            qx[base..base + 32].fill(0);
        } else {
            x_scales[b] = amax / 127.0;
            let inv = 127.0 / amax;
            for j in 0..32 {
                qx[base + j] = (x[base + j] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
}

/// 高速 FP32 内積（x86_64 AVX2+FMA 実行時ディスパッチ + スカラー 4 アンロールフォールバック）。
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_f32 length mismatch");
    #[cfg(target_arch = "x86_64")]
    {
        if a.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: 長さ一致を assert_eq! で保証し、AVX2+FMA の存在を実行時検証済み
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let chunks = n / 4;
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    for i in 0..chunks {
        let k = i * 4;
        s0 += a[k] * b[k];
        s1 += a[k + 1] * b[k + 1];
        s2 += a[k + 2] * b[k + 2];
        s3 += a[k + 3] * b[k + 3];
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..n {
        acc += a[i] * b[i];
    }
    acc
}

/// INT8 重み行と FP32 入力の内積（x86_64 AVX2+FMA 実行時ディスパッチ）。
#[inline]
pub fn dot_i8_f32(w: &[i8], x: &[f32]) -> f32 {
    assert_eq!(w.len(), x.len(), "dot_i8_f32 length mismatch");
    #[cfg(target_arch = "x86_64")]
    {
        if w.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: 長さ一致を assert_eq! で保証し、AVX2+FMA の存在を実行時検証済み
            return unsafe { dot_i8_f32_avx2(w, x) };
        }
    }
    dot_i8_f32_scalar(w, x)
}

#[inline]
pub fn dot_i8_f32_scalar(w: &[i8], x: &[f32]) -> f32 {
    let n = w.len();
    let chunks = n / 4;
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    for i in 0..chunks {
        let k = i * 4;
        s0 += (w[k] as f32) * x[k];
        s1 += (w[k + 1] as f32) * x[k + 1];
        s2 += (w[k + 2] as f32) * x[k + 2];
        s3 += (w[k + 3] as f32) * x[k + 3];
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..n {
        acc += (w[i] as f32) * x[i];
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let low = _mm256_castps256_ps128(v);
    let high = _mm256_extractf128_ps(v, 1);
    let sum128 = _mm_add_ps(low, high);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    unsafe {
        while i + 16 <= n {
            let va0 = _mm256_loadu_ps(pa.add(i));
            let vb0 = _mm256_loadu_ps(pb.add(i));
            acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
            let va1 = _mm256_loadu_ps(pa.add(i + 8));
            let vb1 = _mm256_loadu_ps(pb.add(i + 8));
            acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
            i += 16;
        }
        while i + 8 <= n {
            let va = _mm256_loadu_ps(pa.add(i));
            let vb = _mm256_loadu_ps(pb.add(i));
            acc0 = _mm256_fmadd_ps(va, vb, acc0);
            i += 8;
        }
        let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
        while i < n {
            sum += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_i8_f32_avx2(w: &[i8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = w.len();
    let pw = w.as_ptr();
    let px = x.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    unsafe {
        while i + 16 <= n {
            let w8_0 = _mm_loadl_epi64(pw.add(i) as *const __m128i);
            let wf_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8_0));
            let vx_0 = _mm256_loadu_ps(px.add(i));
            acc0 = _mm256_fmadd_ps(wf_0, vx_0, acc0);

            let w8_1 = _mm_loadl_epi64(pw.add(i + 8) as *const __m128i);
            let wf_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8_1));
            let vx_1 = _mm256_loadu_ps(px.add(i + 8));
            acc1 = _mm256_fmadd_ps(wf_1, vx_1, acc1);
            i += 16;
        }
        while i + 8 <= n {
            let w8 = _mm_loadl_epi64(pw.add(i) as *const __m128i);
            let wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8));
            let vx = _mm256_loadu_ps(px.add(i));
            acc0 = _mm256_fmadd_ps(wf, vx, acc0);
            i += 8;
        }
        let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
        while i < n {
            sum += (*pw.add(i) as f32) * *px.add(i);
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_epi32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let low = _mm256_castsi256_si128(v);
    let high = _mm256_extracti128_si256(v, 1);
    let s128 = _mm_add_epi32(low, high);
    let hi64 = _mm_unpackhi_epi64(s128, s128);
    let s64 = _mm_add_epi32(s128, hi64);
    let hi32 = _mm_shuffle_epi32(s64, 1);
    _mm_cvtsi128_si32(_mm_add_epi32(s64, hi32))
}

/// 単一スケール事前量子化 `Q8Vec` に対する AVX-VNNI (`vpdpbusd`) 4行ブロック matvec（内側ループ 1 命令/行）。
/// `ux[i] = (qx[i] + 128) as u8`, `row_sums_128[r] = 128 * sum_c(w[r, c])` により i16 飽和ゼロで厳密整数累積。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "avxvnni")]
unsafe fn matvec_i8_q8_single_vnni(
    data: &[i8],
    scales: &[f32],
    row_sums_128: &[i32],
    rows: usize,
    cols: usize,
    ux: &[u8],
    x_scale: f32,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let pux = ux.as_ptr();
    let pd = data.as_ptr();
    let mut r = 0usize;
    unsafe {
        while r + 4 <= rows {
            let p0 = pd.add(r * cols);
            let p1 = pd.add((r + 1) * cols);
            let p2 = pd.add((r + 2) * cols);
            let p3 = pd.add((r + 3) * cols);
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            let mut off = 0usize;
            while off < cols {
                let vu = _mm256_loadu_si256(pux.add(off) as *const __m256i);
                a0 = _mm256_dpbusd_avx_epi32(a0, vu, _mm256_loadu_si256(p0.add(off) as *const __m256i));
                a1 = _mm256_dpbusd_avx_epi32(a1, vu, _mm256_loadu_si256(p1.add(off) as *const __m256i));
                a2 = _mm256_dpbusd_avx_epi32(a2, vu, _mm256_loadu_si256(p2.add(off) as *const __m256i));
                a3 = _mm256_dpbusd_avx_epi32(a3, vu, _mm256_loadu_si256(p3.add(off) as *const __m256i));
                off += 32;
            }
            out[r] = (hsum256_epi32(a0) - row_sums_128[r]) as f32 * (x_scale * scales[r]);
            out[r + 1] =
                (hsum256_epi32(a1) - row_sums_128[r + 1]) as f32 * (x_scale * scales[r + 1]);
            out[r + 2] =
                (hsum256_epi32(a2) - row_sums_128[r + 2]) as f32 * (x_scale * scales[r + 2]);
            out[r + 3] =
                (hsum256_epi32(a3) - row_sums_128[r + 3]) as f32 * (x_scale * scales[r + 3]);
            r += 4;
        }
        while r < rows {
            let p0 = pd.add(r * cols);
            let mut a0 = _mm256_setzero_si256();
            let mut off = 0usize;
            while off < cols {
                let vu = _mm256_loadu_si256(pux.add(off) as *const __m256i);
                a0 = _mm256_dpbusd_avx_epi32(a0, vu, _mm256_loadu_si256(p0.add(off) as *const __m256i));
                off += 32;
            }
            out[r] = (hsum256_epi32(a0) - row_sums_128[r]) as f32 * (x_scale * scales[r]);
            r += 1;
        }
    }
}

/// 4 トークン同時 × 2 行レジスタブロッキング AVX-VNNI 行列積（重み読込を 1/4 に削減）。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "avxvnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_i8_q8_batch4_vnni(
    data: &[i8],
    scales: &[f32],
    row_sums_128: &[i32],
    rows: usize,
    cols: usize,
    uxs: [&[u8]; 4],
    x_scales: [f32; 4],
    outs: [&mut [f32]; 4],
) {
    use std::arch::x86_64::*;
    let pu0 = uxs[0].as_ptr();
    let pu1 = uxs[1].as_ptr();
    let pu2 = uxs[2].as_ptr();
    let pu3 = uxs[3].as_ptr();
    let pd = data.as_ptr();
    let [o0, o1, o2, o3] = outs;
    let [xs0, xs1, xs2, xs3] = x_scales;
    let mut r = 0usize;
    unsafe {
        while r + 2 <= rows {
            let pr0 = pd.add(r * cols);
            let pr1 = pd.add((r + 1) * cols);
            let mut a00 = _mm256_setzero_si256();
            let mut a01 = _mm256_setzero_si256();
            let mut a02 = _mm256_setzero_si256();
            let mut a03 = _mm256_setzero_si256();
            let mut a10 = _mm256_setzero_si256();
            let mut a11 = _mm256_setzero_si256();
            let mut a12 = _mm256_setzero_si256();
            let mut a13 = _mm256_setzero_si256();
            let mut off = 0usize;
            while off < cols {
                let vw0 = _mm256_loadu_si256(pr0.add(off) as *const __m256i);
                let vw1 = _mm256_loadu_si256(pr1.add(off) as *const __m256i);
                let vu0 = _mm256_loadu_si256(pu0.add(off) as *const __m256i);
                let vu1 = _mm256_loadu_si256(pu1.add(off) as *const __m256i);
                let vu2 = _mm256_loadu_si256(pu2.add(off) as *const __m256i);
                let vu3 = _mm256_loadu_si256(pu3.add(off) as *const __m256i);

                a00 = _mm256_dpbusd_avx_epi32(a00, vu0, vw0);
                a01 = _mm256_dpbusd_avx_epi32(a01, vu1, vw0);
                a02 = _mm256_dpbusd_avx_epi32(a02, vu2, vw0);
                a03 = _mm256_dpbusd_avx_epi32(a03, vu3, vw0);

                a10 = _mm256_dpbusd_avx_epi32(a10, vu0, vw1);
                a11 = _mm256_dpbusd_avx_epi32(a11, vu1, vw1);
                a12 = _mm256_dpbusd_avx_epi32(a12, vu2, vw1);
                a13 = _mm256_dpbusd_avx_epi32(a13, vu3, vw1);
                off += 32;
            }
            let rs0 = row_sums_128[r];
            let sc0 = scales[r];
            o0[r] = (hsum256_epi32(a00) - rs0) as f32 * (xs0 * sc0);
            o1[r] = (hsum256_epi32(a01) - rs0) as f32 * (xs1 * sc0);
            o2[r] = (hsum256_epi32(a02) - rs0) as f32 * (xs2 * sc0);
            o3[r] = (hsum256_epi32(a03) - rs0) as f32 * (xs3 * sc0);

            let rs1 = row_sums_128[r + 1];
            let sc1 = scales[r + 1];
            o0[r + 1] = (hsum256_epi32(a10) - rs1) as f32 * (xs0 * sc1);
            o1[r + 1] = (hsum256_epi32(a11) - rs1) as f32 * (xs1 * sc1);
            o2[r + 1] = (hsum256_epi32(a12) - rs1) as f32 * (xs2 * sc1);
            o3[r + 1] = (hsum256_epi32(a13) - rs1) as f32 * (xs3 * sc1);
            r += 2;
        }
        while r < rows {
            let pr0 = pd.add(r * cols);
            let mut a00 = _mm256_setzero_si256();
            let mut a01 = _mm256_setzero_si256();
            let mut a02 = _mm256_setzero_si256();
            let mut a03 = _mm256_setzero_si256();
            let mut off = 0usize;
            while off < cols {
                let vw0 = _mm256_loadu_si256(pr0.add(off) as *const __m256i);
                a00 = _mm256_dpbusd_avx_epi32(a00, _mm256_loadu_si256(pu0.add(off) as *const __m256i), vw0);
                a01 = _mm256_dpbusd_avx_epi32(a01, _mm256_loadu_si256(pu1.add(off) as *const __m256i), vw0);
                a02 = _mm256_dpbusd_avx_epi32(a02, _mm256_loadu_si256(pu2.add(off) as *const __m256i), vw0);
                a03 = _mm256_dpbusd_avx_epi32(a03, _mm256_loadu_si256(pu3.add(off) as *const __m256i), vw0);
                off += 32;
            }
            let rs0 = row_sums_128[r];
            let sc0 = scales[r];
            o0[r] = (hsum256_epi32(a00) - rs0) as f32 * (xs0 * sc0);
            o1[r] = (hsum256_epi32(a01) - rs0) as f32 * (xs1 * sc0);
            o2[r] = (hsum256_epi32(a02) - rs0) as f32 * (xs2 * sc0);
            o3[r] = (hsum256_epi32(a03) - rs0) as f32 * (xs3 * sc0);
            r += 1;
        }
    }
}

/// 2 トークン同時 × 4 行ブロッキング AVX-VNNI 行列積。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "avxvnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_i8_q8_batch2_vnni(
    data: &[i8],
    scales: &[f32],
    row_sums_128: &[i32],
    rows: usize,
    cols: usize,
    uxs: [&[u8]; 2],
    x_scales: [f32; 2],
    outs: [&mut [f32]; 2],
) {
    use std::arch::x86_64::*;
    let pu0 = uxs[0].as_ptr();
    let pu1 = uxs[1].as_ptr();
    let pd = data.as_ptr();
    let [o0, o1] = outs;
    let [xs0, xs1] = x_scales;
    let mut r = 0usize;
    unsafe {
        while r + 4 <= rows {
            let p0 = pd.add(r * cols);
            let p1 = pd.add((r + 1) * cols);
            let p2 = pd.add((r + 2) * cols);
            let p3 = pd.add((r + 3) * cols);
            let mut a00 = _mm256_setzero_si256();
            let mut a01 = _mm256_setzero_si256();
            let mut a10 = _mm256_setzero_si256();
            let mut a11 = _mm256_setzero_si256();
            let mut a20 = _mm256_setzero_si256();
            let mut a21 = _mm256_setzero_si256();
            let mut a30 = _mm256_setzero_si256();
            let mut a31 = _mm256_setzero_si256();
            let mut off = 0usize;
            while off < cols {
                let vu0 = _mm256_loadu_si256(pu0.add(off) as *const __m256i);
                let vu1 = _mm256_loadu_si256(pu1.add(off) as *const __m256i);
                let vw0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
                let vw1 = _mm256_loadu_si256(p1.add(off) as *const __m256i);
                let vw2 = _mm256_loadu_si256(p2.add(off) as *const __m256i);
                let vw3 = _mm256_loadu_si256(p3.add(off) as *const __m256i);
                a00 = _mm256_dpbusd_avx_epi32(a00, vu0, vw0);
                a01 = _mm256_dpbusd_avx_epi32(a01, vu1, vw0);
                a10 = _mm256_dpbusd_avx_epi32(a10, vu0, vw1);
                a11 = _mm256_dpbusd_avx_epi32(a11, vu1, vw1);
                a20 = _mm256_dpbusd_avx_epi32(a20, vu0, vw2);
                a21 = _mm256_dpbusd_avx_epi32(a21, vu1, vw2);
                a30 = _mm256_dpbusd_avx_epi32(a30, vu0, vw3);
                a31 = _mm256_dpbusd_avx_epi32(a31, vu1, vw3);
                off += 32;
            }
            for (k, (ak0, ak1)) in [(a00, a01), (a10, a11), (a20, a21), (a30, a31)].into_iter().enumerate() {
                let rs = row_sums_128[r + k];
                let sc = scales[r + k];
                o0[r + k] = (hsum256_epi32(ak0) - rs) as f32 * (xs0 * sc);
                o1[r + k] = (hsum256_epi32(ak1) - rs) as f32 * (xs1 * sc);
            }
            r += 4;
        }
        while r < rows {
            let p0 = pd.add(r * cols);
            let mut a00 = _mm256_setzero_si256();
            let mut a01 = _mm256_setzero_si256();
            let mut off = 0usize;
            while off < cols {
                let vw0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
                a00 = _mm256_dpbusd_avx_epi32(a00, _mm256_loadu_si256(pu0.add(off) as *const __m256i), vw0);
                a01 = _mm256_dpbusd_avx_epi32(a01, _mm256_loadu_si256(pu1.add(off) as *const __m256i), vw0);
                off += 32;
            }
            let rs = row_sums_128[r];
            let sc = scales[r];
            o0[r] = (hsum256_epi32(a00) - rs) as f32 * (xs0 * sc);
            o1[r] = (hsum256_epi32(a01) - rs) as f32 * (xs1 * sc);
            r += 1;
        }
    }
}

/// 4 トークン同時 AVX2（非 VNNI 環境向けフォールバック、重み読込 + `abs(vw)` を 1/4 に削減）。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_i8_q8_batch4_avx2(
    data: &[i8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    qxs: [&[i8]; 4],
    x_scales: [f32; 4],
    outs: [&mut [f32]; 4],
) {
    use std::arch::x86_64::*;
    let pq0 = qxs[0].as_ptr();
    let pq1 = qxs[1].as_ptr();
    let pq2 = qxs[2].as_ptr();
    let pq3 = qxs[3].as_ptr();
    let pd = data.as_ptr();
    let [o0, o1, o2, o3] = outs;
    let [xs0, xs1, xs2, xs3] = x_scales;
    let ones16 = _mm256_set1_epi16(1);
    let mut r = 0usize;
    unsafe {
        while r < rows {
            let pr = pd.add(r * cols);
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            let mut off = 0usize;
            while off < cols {
                let vw = _mm256_loadu_si256(pr.add(off) as *const __m256i);
                let aw = _mm256_abs_epi8(vw);
                let vx0 = _mm256_loadu_si256(pq0.add(off) as *const __m256i);
                let vx1 = _mm256_loadu_si256(pq1.add(off) as *const __m256i);
                let vx2 = _mm256_loadu_si256(pq2.add(off) as *const __m256i);
                let vx3 = _mm256_loadu_si256(pq3.add(off) as *const __m256i);
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx0, vw)), ones16));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx1, vw)), ones16));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx2, vw)), ones16));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx3, vw)), ones16));
                off += 32;
            }
            let sc = scales[r];
            o0[r] = hsum256_epi32(a0) as f32 * (xs0 * sc);
            o1[r] = hsum256_epi32(a1) as f32 * (xs1 * sc);
            o2[r] = hsum256_epi32(a2) as f32 * (xs2 * sc);
            o3[r] = hsum256_epi32(a3) as f32 * (xs3 * sc);
            r += 1;
        }
    }
}

/// 単一ベクトル 32要素 Q8_0 ブロック動的量子化 + AVX-VNNI (`vpdpbusd`) 4行ブロック matvec。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "avxvnni")]
unsafe fn matvec_i8_q8_block32_vnni(
    data: &[i8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let n_blocks = cols / 32;
    let mut qx = [0i8; 2048];
    let mut x_scales = [0.0f32; 64];
    quantize_block32(x, &mut qx[..cols], &mut x_scales[..n_blocks]);

    let pqx = qx.as_ptr();
    let pd = data.as_ptr();
    let zero = _mm256_setzero_si256();
    let mut r = 0usize;
    unsafe {
        while r + 4 <= rows {
            let p0 = pd.add(r * cols);
            let p1 = pd.add((r + 1) * cols);
            let p2 = pd.add((r + 2) * cols);
            let p3 = pd.add((r + 3) * cols);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            for b in 0..n_blocks {
                let off = b * 32;
                let vs = _mm256_set1_ps(x_scales[b]);
                let vx = _mm256_loadu_si256(pqx.add(off) as *const __m256i);

                let vw0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
                let p32_0 = _mm256_dpbusd_avx_epi32(zero, _mm256_abs_epi8(vw0), _mm256_sign_epi8(vx, vw0));
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32_0), vs, a0);

                let vw1 = _mm256_loadu_si256(p1.add(off) as *const __m256i);
                let p32_1 = _mm256_dpbusd_avx_epi32(zero, _mm256_abs_epi8(vw1), _mm256_sign_epi8(vx, vw1));
                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32_1), vs, a1);

                let vw2 = _mm256_loadu_si256(p2.add(off) as *const __m256i);
                let p32_2 = _mm256_dpbusd_avx_epi32(zero, _mm256_abs_epi8(vw2), _mm256_sign_epi8(vx, vw2));
                a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32_2), vs, a2);

                let vw3 = _mm256_loadu_si256(p3.add(off) as *const __m256i);
                let p32_3 = _mm256_dpbusd_avx_epi32(zero, _mm256_abs_epi8(vw3), _mm256_sign_epi8(vx, vw3));
                a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32_3), vs, a3);
            }
            out[r] = hsum256_ps(a0) * scales[r];
            out[r + 1] = hsum256_ps(a1) * scales[r + 1];
            out[r + 2] = hsum256_ps(a2) * scales[r + 2];
            out[r + 3] = hsum256_ps(a3) * scales[r + 3];
            r += 4;
        }
        while r < rows {
            let p0 = pd.add(r * cols);
            let mut a0 = _mm256_setzero_ps();
            for b in 0..n_blocks {
                let off = b * 32;
                let vs = _mm256_set1_ps(x_scales[b]);
                let vx = _mm256_loadu_si256(pqx.add(off) as *const __m256i);
                let vw0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
                let p32_0 = _mm256_dpbusd_avx_epi32(zero, _mm256_abs_epi8(vw0), _mm256_sign_epi8(vx, vw0));
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32_0), vs, a0);
            }
            out[r] = hsum256_ps(a0) * scales[r];
            r += 1;
        }
    }
}

/// 4 トークン同時 32要素 Q8_0 ブロック AVX-VNNI 行列積（`o_proj` / `ffn_down` 重み 4× 共有）。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "avxvnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_i8_q8_block32_batch4_vnni(
    data: &[i8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    qxs: [&[i8]; 4],
    x_scales: [&[f32]; 4],
    outs: [&mut [f32]; 4],
) {
    use std::arch::x86_64::*;
    let n_blocks = cols / 32;
    let pq0 = qxs[0].as_ptr();
    let pq1 = qxs[1].as_ptr();
    let pq2 = qxs[2].as_ptr();
    let pq3 = qxs[3].as_ptr();
    let pd = data.as_ptr();
    let [o0, o1, o2, o3] = outs;
    let [s0, s1, s2, s3] = x_scales;
    let zero = _mm256_setzero_si256();
    unsafe {
        for r in 0..rows {
            let pr = pd.add(r * cols);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            for b in 0..n_blocks {
                let off = b * 32;
                let vw = _mm256_loadu_si256(pr.add(off) as *const __m256i);
                let aw = _mm256_abs_epi8(vw);

                let p0 = _mm256_dpbusd_avx_epi32(zero, aw, _mm256_sign_epi8(_mm256_loadu_si256(pq0.add(off) as *const __m256i), vw));
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(s0[b]), a0);

                let p1 = _mm256_dpbusd_avx_epi32(zero, aw, _mm256_sign_epi8(_mm256_loadu_si256(pq1.add(off) as *const __m256i), vw));
                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(s1[b]), a1);

                let p2 = _mm256_dpbusd_avx_epi32(zero, aw, _mm256_sign_epi8(_mm256_loadu_si256(pq2.add(off) as *const __m256i), vw));
                a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_set1_ps(s2[b]), a2);

                let p3 = _mm256_dpbusd_avx_epi32(zero, aw, _mm256_sign_epi8(_mm256_loadu_si256(pq3.add(off) as *const __m256i), vw));
                a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), _mm256_set1_ps(s3[b]), a3);
            }
            let sc = scales[r];
            o0[r] = hsum256_ps(a0) * sc;
            o1[r] = hsum256_ps(a1) * sc;
            o2[r] = hsum256_ps(a2) * sc;
            o3[r] = hsum256_ps(a3) * sc;
        }
    }
}

/// 4 トークン同時 32要素 Q8_0 ブロック AVX2 フォールバック行列積。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_i8_q8_block32_batch4_avx2(
    data: &[i8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    qxs: [&[i8]; 4],
    x_scales: [&[f32]; 4],
    outs: [&mut [f32]; 4],
) {
    use std::arch::x86_64::*;
    let n_blocks = cols / 32;
    let pq0 = qxs[0].as_ptr();
    let pq1 = qxs[1].as_ptr();
    let pq2 = qxs[2].as_ptr();
    let pq3 = qxs[3].as_ptr();
    let pd = data.as_ptr();
    let [o0, o1, o2, o3] = outs;
    let [s0, s1, s2, s3] = x_scales;
    let ones16 = _mm256_set1_epi16(1);
    unsafe {
        for r in 0..rows {
            let pr = pd.add(r * cols);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            for b in 0..n_blocks {
                let off = b * 32;
                let vw = _mm256_loadu_si256(pr.add(off) as *const __m256i);
                let aw = _mm256_abs_epi8(vw);

                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(pq0.add(off) as *const __m256i), vw)), ones16);
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(s0[b]), a0);

                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(pq1.add(off) as *const __m256i), vw)), ones16);
                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(s1[b]), a1);

                let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(pq2.add(off) as *const __m256i), vw)), ones16);
                a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_set1_ps(s2[b]), a2);

                let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256(pq3.add(off) as *const __m256i), vw)), ones16);
                a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), _mm256_set1_ps(s3[b]), a3);
            }
            let sc = scales[r];
            o0[r] = hsum256_ps(a0) * sc;
            o1[r] = hsum256_ps(a1) * sc;
            o2[r] = hsum256_ps(a2) * sc;
            o3[r] = hsum256_ps(a3) * sc;
            }
    }
}

/// 単一スケール事前量子化 `Q8Vec` に対する純整数累積 4行ブロック AVX2 matvec（内側ループ 5 命令・FP変換ゼロ）。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_i8_q8_single_avx2(
    data: &[i8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    qx: &[i8],
    x_scale: f32,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let pqx = qx.as_ptr();
    let pd = data.as_ptr();
    let ones16 = _mm256_set1_epi16(1);
    let mut r = 0usize;
    unsafe {
        while r + 4 <= rows {
            let p0 = pd.add(r * cols);
            let p1 = pd.add((r + 1) * cols);
            let p2 = pd.add((r + 2) * cols);
            let p3 = pd.add((r + 3) * cols);
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();

            let mut off = 0usize;
            while off < cols {
                let vx = _mm256_loadu_si256(pqx.add(off) as *const __m256i);

                let vw0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
                let p16_0 = _mm256_maddubs_epi16(_mm256_abs_epi8(vw0), _mm256_sign_epi8(vx, vw0));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(p16_0, ones16));

                let vw1 = _mm256_loadu_si256(p1.add(off) as *const __m256i);
                let p16_1 = _mm256_maddubs_epi16(_mm256_abs_epi8(vw1), _mm256_sign_epi8(vx, vw1));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(p16_1, ones16));

                let vw2 = _mm256_loadu_si256(p2.add(off) as *const __m256i);
                let p16_2 = _mm256_maddubs_epi16(_mm256_abs_epi8(vw2), _mm256_sign_epi8(vx, vw2));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(p16_2, ones16));

                let vw3 = _mm256_loadu_si256(p3.add(off) as *const __m256i);
                let p16_3 = _mm256_maddubs_epi16(_mm256_abs_epi8(vw3), _mm256_sign_epi8(vx, vw3));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(p16_3, ones16));

                off += 32;
            }
            out[r] = hsum256_epi32(a0) as f32 * (x_scale * scales[r]);
            out[r + 1] = hsum256_epi32(a1) as f32 * (x_scale * scales[r + 1]);
            out[r + 2] = hsum256_epi32(a2) as f32 * (x_scale * scales[r + 2]);
            out[r + 3] = hsum256_epi32(a3) as f32 * (x_scale * scales[r + 3]);
            r += 4;
        }
        while r < rows {
            let p0 = pd.add(r * cols);
            let mut a0 = _mm256_setzero_si256();
            let mut off = 0usize;
            while off < cols {
                let vx = _mm256_loadu_si256(pqx.add(off) as *const __m256i);
                let vw0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
                let p16_0 = _mm256_maddubs_epi16(_mm256_abs_epi8(vw0), _mm256_sign_epi8(vx, vw0));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(p16_0, ones16));
                off += 32;
            }
            out[r] = hsum256_epi32(a0) as f32 * (x_scale * scales[r]);
            r += 1;
        }
    }
}

/// 32要素 Q8_0 ブロック動的量子化 + AVX2 INT8×INT8 (`_mm256_maddubs_epi16`) 4行ブロック matvec。
///
/// `aw = abs(w) in [0..128]`, `sx = sign(q_x, w) in [-127..127]` のため
/// 隣接ペア積和は常に `[-32512, +32512]` に収まり `i16` 飽和ゼロかつ高精度（SwiGLU 外れ値耐性あり）。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn matvec_i8_q8_avx2(
    data: &[i8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let n_blocks = cols / 32;
    let mut qx = [0i8; 2048];
    let mut x_scales = [0.0f32; 64];

    for b in 0..n_blocks {
        let base = b * 32;
        let mut amax = 0.0f32;
        for j in 0..32 {
            let v = x[base + j].abs();
            if v > amax {
                amax = v;
            }
        }
        if amax < 1e-12 {
            x_scales[b] = 0.0;
            for j in 0..32 {
                qx[base + j] = 0;
            }
        } else {
            let sc = amax / 127.0;
            let inv = 127.0 / amax;
            x_scales[b] = sc;
            for j in 0..32 {
                qx[base + j] = (x[base + j] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }

    let pqx = qx.as_ptr();
    let pd = data.as_ptr();
    let ones16 = _mm256_set1_epi16(1);
    let mut r = 0usize;
    unsafe {
        while r + 4 <= rows {
            let p0 = pd.add(r * cols);
            let p1 = pd.add((r + 1) * cols);
            let p2 = pd.add((r + 2) * cols);
            let p3 = pd.add((r + 3) * cols);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();

            for b in 0..n_blocks {
                let off = b * 32;
                let vs = _mm256_set1_ps(x_scales[b]);
                let vx = _mm256_loadu_si256(pqx.add(off) as *const __m256i);

                let vw0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
                let p16_0 = _mm256_maddubs_epi16(_mm256_abs_epi8(vw0), _mm256_sign_epi8(vx, vw0));
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16_0, ones16)), vs, a0);

                let vw1 = _mm256_loadu_si256(p1.add(off) as *const __m256i);
                let p16_1 = _mm256_maddubs_epi16(_mm256_abs_epi8(vw1), _mm256_sign_epi8(vx, vw1));
                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16_1, ones16)), vs, a1);

                let vw2 = _mm256_loadu_si256(p2.add(off) as *const __m256i);
                let p16_2 = _mm256_maddubs_epi16(_mm256_abs_epi8(vw2), _mm256_sign_epi8(vx, vw2));
                a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16_2, ones16)), vs, a2);

                let vw3 = _mm256_loadu_si256(p3.add(off) as *const __m256i);
                let p16_3 = _mm256_maddubs_epi16(_mm256_abs_epi8(vw3), _mm256_sign_epi8(vx, vw3));
                a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16_3, ones16)), vs, a3);
            }

            out[r] = hsum256_ps(a0) * scales[r];
            out[r + 1] = hsum256_ps(a1) * scales[r + 1];
            out[r + 2] = hsum256_ps(a2) * scales[r + 2];
            out[r + 3] = hsum256_ps(a3) * scales[r + 3];
            r += 4;
        }
        while r < rows {
            let p0 = pd.add(r * cols);
            let mut a0 = _mm256_setzero_ps();
            for b in 0..n_blocks {
                let off = b * 32;
                let vs = _mm256_set1_ps(x_scales[b]);
                let vx = _mm256_loadu_si256(pqx.add(off) as *const __m256i);
                let vw0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
                let p16_0 = _mm256_maddubs_epi16(_mm256_abs_epi8(vw0), _mm256_sign_epi8(vx, vw0));
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16_0, ones16)), vs, a0);
            }
            out[r] = hsum256_ps(a0) * scales[r];
            r += 1;
        }
    }
}

/// 4行ブロック AVX2+FMA `out = W_i8 * x`（入力 `x` のロードを 1/4 に削減 + FMA レイテンシ隠蔽）。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn matvec_i8_avx2(
    data: &[i8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let px = x.as_ptr();
    let pd = data.as_ptr();
    let mut r = 0usize;
    unsafe {
        while r + 4 <= rows {
            let p0 = pd.add(r * cols);
            let p1 = pd.add((r + 1) * cols);
            let p2 = pd.add((r + 2) * cols);
            let p3 = pd.add((r + 3) * cols);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= cols {
                let vx = _mm256_loadu_ps(px.add(i));
                let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    p0.add(i) as *const __m128i
                )));
                let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    p1.add(i) as *const __m128i
                )));
                let w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    p2.add(i) as *const __m128i
                )));
                let w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    p3.add(i) as *const __m128i
                )));
                a0 = _mm256_fmadd_ps(w0, vx, a0);
                a1 = _mm256_fmadd_ps(w1, vx, a1);
                a2 = _mm256_fmadd_ps(w2, vx, a2);
                a3 = _mm256_fmadd_ps(w3, vx, a3);
                i += 8;
            }
            let mut s0 = hsum256_ps(a0);
            let mut s1 = hsum256_ps(a1);
            let mut s2 = hsum256_ps(a2);
            let mut s3 = hsum256_ps(a3);
            while i < cols {
                let xv = *px.add(i);
                s0 += (*p0.add(i) as f32) * xv;
                s1 += (*p1.add(i) as f32) * xv;
                s2 += (*p2.add(i) as f32) * xv;
                s3 += (*p3.add(i) as f32) * xv;
                i += 1;
            }
            out[r] = s0 * scales[r];
            out[r + 1] = s1 * scales[r + 1];
            out[r + 2] = s2 * scales[r + 2];
            out[r + 3] = s3 * scales[r + 3];
            r += 4;
        }
        while r < rows {
            let row = &data[r * cols..(r + 1) * cols];
            out[r] = dot_i8_f32_avx2(row, x) * scales[r];
            r += 1;
        }
    }
}

/// 4行ブロック AVX2+FMA `out = W_f32 * x`。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn matvec_f32_avx2(
    data: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let px = x.as_ptr();
    let pd = data.as_ptr();
    let mut r = 0usize;
    unsafe {
        while r + 4 <= rows {
            let p0 = pd.add(r * cols);
            let p1 = pd.add((r + 1) * cols);
            let p2 = pd.add((r + 2) * cols);
            let p3 = pd.add((r + 3) * cols);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= cols {
                let vx = _mm256_loadu_ps(px.add(i));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(i)), vx, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(i)), vx, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(i)), vx, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(i)), vx, a3);
                i += 8;
            }
            let mut s0 = hsum256_ps(a0);
            let mut s1 = hsum256_ps(a1);
            let mut s2 = hsum256_ps(a2);
            let mut s3 = hsum256_ps(a3);
            while i < cols {
                let xv = *px.add(i);
                s0 += *p0.add(i) * xv;
                s1 += *p1.add(i) * xv;
                s2 += *p2.add(i) * xv;
                s3 += *p3.add(i) * xv;
                i += 1;
            }
            out[r] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
            r += 4;
        }
        while r < rows {
            let row = &data[r * cols..(r + 1) * cols];
            out[r] = dot_f32_avx2(row, x);
            r += 1;
        }
    }
}

/// Gated DeltaNet 1ヘッド状態更新 `S = a*S + b*(v - a*S*k) k^T; out = (S*q) * g`（AVX2+FMA 対応）。
#[inline]
pub fn delta_head_step(
    s_mat: &mut [f32],
    qh: &[f32],
    kh: &[f32],
    vh: &[f32],
    gh: &[f32],
    a: f32,
    b: f32,
    out: &mut [f32],
) {
    let hd = qh.len();
    debug_assert_eq!(s_mat.len(), hd * hd);
    #[cfg(target_arch = "x86_64")]
    {
        if hd >= 16
            && hd % 8 == 0
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe { delta_head_step_avx2(s_mat, qh, kh, vh, gh, a, b, out) };
            return;
        }
    }
    for r in 0..hd {
        let row = &mut s_mat[r * hd..(r + 1) * hd];
        let mut sk = 0.0f32;
        for c in 0..hd {
            sk += row[c] * kh[c];
        }
        let delta_r = b * (vh[r] - a * sk);
        let mut sq = 0.0f32;
        for c in 0..hd {
            let nv = a * row[c] + delta_r * kh[c];
            row[c] = nv;
            sq += nv * qh[c];
        }
        out[r] = sq * gh[r];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn delta_head_step_avx2(
    s_mat: &mut [f32],
    qh: &[f32],
    kh: &[f32],
    vh: &[f32],
    gh: &[f32],
    a: f32,
    b: f32,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let hd = qh.len();
    let va = _mm256_set1_ps(a);
    let pk = kh.as_ptr();
    let pq = qh.as_ptr();
    let ps = s_mat.as_mut_ptr();
    unsafe {
        for r in 0..hd {
            let pr = ps.add(r * hd);
            let mut acc_sk = _mm256_setzero_ps();
            let mut c = 0usize;
            while c < hd {
                acc_sk = _mm256_fmadd_ps(_mm256_loadu_ps(pr.add(c)), _mm256_loadu_ps(pk.add(c)), acc_sk);
                c += 8;
            }
            let sk = hsum256_ps(acc_sk);
            let delta_r = b * (vh[r] - a * sk);
            let vd = _mm256_set1_ps(delta_r);
            let mut acc_sq = _mm256_setzero_ps();
            c = 0;
            while c < hd {
                let vr = _mm256_loadu_ps(pr.add(c));
                let vk = _mm256_loadu_ps(pk.add(c));
                let vq = _mm256_loadu_ps(pq.add(c));
                let nv = _mm256_fmadd_ps(vd, vk, _mm256_mul_ps(va, vr));
                _mm256_storeu_ps(pr.add(c), nv);
                acc_sq = _mm256_fmadd_ps(nv, vq, acc_sq);
                c += 8;
            }
            out[r] = hsum256_ps(acc_sq) * gh[r];
        }
    }
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
pub fn rms_norm(x: &[f32], gamma: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), gamma.len());
    debug_assert_eq!(x.len(), out.len());
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len().max(1) as f32);
    let inv = 1.0 / (mean_sq + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * gamma[i];
    }
}

pub fn rms_norm_new(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    rms_norm(x, gamma, eps, &mut out);
    out
}

/// PyTorch `F.normalize(x, p=2, dim=-1, eps=eps)` と完全一致する `x / max(||x||, eps)`。
#[inline]
pub fn l2_normalize_in_place(v: &mut [f32], eps: f32) {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    let inv = 1.0 / norm.max(eps);
    for x in v.iter_mut() {
        *x *= inv;
    }
}

pub fn softmax_in_place(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in logits.iter_mut() {
        *v = (*v - max_v).exp();
        sum += *v;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for v in logits.iter_mut() {
        *v *= inv;
    }
}

/// 決定論的 Xorshift64 擬似乱数（テスト・プロトタイプ重み初期化用）。
pub struct DeterministicRng(u64);

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e3779b97f4a7c15 } else { seed })
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// `[-scale, scale]` の一様分布値。
    pub fn uniform(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    pub fn linear_weight(&mut self, rows: usize, cols: usize, with_bias: bool) -> LinearWeight {
        let scale = (1.0 / (cols.max(1) as f32)).sqrt();
        let data = (0..rows * cols).map(|_| self.uniform(scale)).collect();
        let bias = if with_bias {
            Some(vec![0.0f32; rows])
        } else {
            None
        };
        LinearWeight::from_f32(rows, cols, data, bias)
    }

    pub fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.uniform(scale)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_dot_matches_scalar_across_lengths() {
        let mut rng = DeterministicRng::new(12345);
        for len in [1usize, 7, 15, 16, 17, 32, 63, 64, 128, 256, 261] {
            let a = rng.vec(len, 1.5);
            let b = rng.vec(len, 1.5);
            let w: Vec<i8> = (0..len)
                .map(|_| (rng.uniform(127.0)).round().clamp(-127.0, 127.0) as i8)
                .collect();

            let df_fast = dot_f32(&a, &b);
            let df_ref = dot_f32_scalar(&a, &b);
            assert!(
                (df_fast - df_ref).abs() < 1e-3,
                "dot_f32 mismatch at len={len}: {df_fast} vs {df_ref}"
            );

            let di_fast = dot_i8_f32(&w, &b);
            let di_ref = dot_i8_f32_scalar(&w, &b);
            assert!(
                (di_fast - di_ref).abs() < 1e-2,
                "dot_i8_f32 mismatch at len={len}: {di_fast} vs {di_ref}"
            );
        }
    }

    #[test]
    fn vnni_and_batched_q8_match_scalar() {
        let mut rng = DeterministicRng::new(987654);
        for &(rows, cols, with_bias) in &[(39usize, 384usize, false), (65, 384, true), (48, 1024, false)] {
            let data: Vec<i8> = (0..rows * cols)
                .map(|_| rng.uniform(127.0).round().clamp(-128.0, 127.0) as i8)
                .collect();
            let scales: Vec<f32> = (0..rows).map(|_| rng.uniform(0.05).abs() + 0.005).collect();
            let bias = if with_bias {
                Some(rng.vec(rows, 0.5))
            } else {
                None
            };
            let w = LinearWeight::from_i8_row(rows, cols, data.clone(), scales.clone(), bias.clone());

            for batch in [1usize, 2, 3, 4, 5, 7, 8] {
                let mut xs = vec![0.0f32; batch * cols];
                let mut xqs = Vec::with_capacity(batch);
                for b in 0..batch {
                    let xv = rng.vec(cols, 1.2);
                    xs[b * cols..(b + 1) * cols].copy_from_slice(&xv);
                    let mut xq = Q8Vec::new(cols);
                    xq.quantize_from(&xv);
                    xqs.push(xq);
                }

                // 1. Single-scale Q8 batched vs exact integer dot reference
                let out_stride = rows + 3;
                let mut outs_q8 = vec![0.0f32; batch * out_stride];
                w.matmul_q8_rows_batch(&xqs, &xs, rows, &mut outs_q8, out_stride);
                for b in 0..batch {
                    let mut single = vec![0.0f32; rows];
                    w.matvec_q8(&xqs[b], &xs[b * cols..(b + 1) * cols], &mut single);
                    for r in 0..rows {
                        let ref_i32: i32 = (0..cols)
                            .map(|c| (data[r * cols + c] as i32) * (xqs[b].q[c] as i32))
                            .sum();
                        let mut ref_v = ref_i32 as f32 * (xqs[b].scale * scales[r]);
                        if let Some(ref bv) = bias {
                            ref_v += bv[r];
                        }
                        let got_b = outs_q8[b * out_stride + r];
                        let got_s = single[r];
                        assert!(
                            (got_b - ref_v).abs() < 1e-3,
                            "matmul_q8 mismatch ({rows}x{cols} b={batch}[{b}] r={r}): got={got_b} ref={ref_v}"
                        );
                        assert!(
                            (got_s - ref_v).abs() < 1e-3,
                            "matvec_q8 mismatch ({rows}x{cols} b={batch}[{b}] r={r}): got={got_s} ref={ref_v}"
                        );
                    }
                }

                // 2. Block32 batched vs single matvec
                let mut outs_f32 = vec![0.0f32; batch * out_stride];
                w.matmul_f32_batch(&xs, batch, &mut outs_f32, out_stride);
                for b in 0..batch {
                    let mut single = vec![0.0f32; rows];
                    w.matvec(&xs[b * cols..(b + 1) * cols], &mut single);
                    for r in 0..rows {
                        let got_b = outs_f32[b * out_stride + r];
                        let got_s = single[r];
                        assert!(
                            (got_b - got_s).abs() < 1e-3,
                            "matmul_f32_batch mismatch ({rows}x{cols} b={batch}[{b}] r={r}): got={got_b} single={got_s}"
                        );
                    }
                }
            }
        }
    }
}
