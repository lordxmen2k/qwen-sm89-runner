use half::f16;

use quant::{dequantize, GgmlType};

use crate::{
    gemm_gather_layout, gemm_layout, gemv_at_layout, weighted_sum_rows_layout, Backend,
    KernelError, KvDType, RopeParams,
};

/// A plain byte buffer. Every backend buffer is byte-addressed: f32 arrays are
/// len * 4 bytes in little-endian order, quantized weights are raw block bytes,
/// and the KV cache is f16 bytes. This keeps the CPU reference free of unsafe
/// casts and makes upload and download symmetric.
#[derive(Clone)]
pub struct CpuBuf {
    bytes: Vec<u8>,
}

impl CpuBuf {
    pub fn new(bytes: usize) -> Self {
        CpuBuf {
            bytes: vec![0u8; bytes],
        }
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn f32_at(&self, i: usize) -> f32 {
        let at = i * 4;
        f32::from_le_bytes([
            self.bytes[at],
            self.bytes[at + 1],
            self.bytes[at + 2],
            self.bytes[at + 3],
        ])
    }

    pub fn set_f32(&mut self, i: usize, v: f32) {
        let at = i * 4;
        self.bytes[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn need(&self, name: &'static str, want: usize) -> Result<(), KernelError> {
        if self.bytes.len() < want {
            Err(KernelError::BadSize {
                name,
                got: self.bytes.len(),
                want,
            })
        } else {
            Ok(())
        }
    }
}

fn kv_at(buf: &CpuBuf, index: usize, dtype: KvDType) -> f32 {
    match dtype {
        KvDType::F32 => buf.f32_at(index),
        KvDType::F16 => {
            let at = index * 2;
            f16::from_le_bytes([buf.as_bytes()[at], buf.as_bytes()[at + 1]]).to_f32()
        }
    }
}

pub struct CpuRefBackend;

impl CpuRefBackend {
    pub fn new() -> Self {
        CpuRefBackend
    }

    /// Rotate the pairs of every head in place.
    ///
    /// The normal convention pairs element `2i` with `2i+1`; the NeoX
    /// convention pairs element `i` with `i + rope_dim/2`.
    fn rope_pairs(&self, x: &mut CpuBuf, p: RopeParams, normal: bool) -> Result<(), KernelError> {
        if !p.check()? {
            return Ok(());
        }
        x.need("rope x", p.bytes()?)?;
        let half = p.rope_dim / 2;
        for h in 0..p.heads {
            let off = h * p.head_dim;
            for i in 0..half {
                let freq = 1.0 / p.base.powf((2 * i) as f32 / p.rope_dim as f32);
                let angle = p.pos as f32 * freq * p.freq_scale;
                let (s, c) = (angle.sin() * p.mscale, angle.cos() * p.mscale);
                let (a_at, b_at) = if normal {
                    (off + 2 * i, off + 2 * i + 1)
                } else {
                    (off + i, off + i + half)
                };
                let a = x.f32_at(a_at);
                let b = x.f32_at(b_at);
                x.set_f32(a_at, a * c - b * s);
                x.set_f32(b_at, a * s + b * c);
            }
        }
        Ok(())
    }
}

impl Default for CpuRefBackend {
    fn default() -> Self {
        Self::new()
    }
}

/// The attention of one token: the query of that token is the row of `q` that
/// starts at `q_at`, and the answer is written into the row of `out` that
/// starts at `out_at`.
#[allow(clippy::too_many_arguments)]
fn attention_cells_at(
    q: &CpuBuf,
    q_at: usize,
    k_cache: &CpuBuf,
    v_cache: &CpuBuf,
    list: &[usize],
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    out: &mut CpuBuf,
    out_at: usize,
) {
    let kv_dim = kv_heads * head_dim;
    let group = (q_heads / kv_heads).max(1);
    let scale = 1.0 / (head_dim as f32).sqrt();
    for h in 0..q_heads {
        let kv_h = h / group;
        let mut weights = Vec::with_capacity(list.len());
        for cell in list {
            let at = cell * kv_dim + kv_h * head_dim;
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q.f32_at(q_at + h * head_dim + d) * k_cache.f32_at(at + d);
            }
            weights.push(dot * scale);
        }

        // The softmax is over the kept cells alone, and the largest score is
        // taken out first so the exponentials cannot overflow.
        let max = weights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for weight in weights.iter_mut() {
            *weight = (*weight - max).exp();
            sum += *weight;
        }

        for d in 0..head_dim {
            let mut acc = 0.0f32;
            for (weight, cell) in weights.iter().zip(list.iter()) {
                let at = cell * kv_dim + kv_h * head_dim + d;
                acc += weight / sum * v_cache.f32_at(at);
            }
            out.set_f32(out_at + h * head_dim + d, acc);
        }
    }
}

impl Backend for CpuRefBackend {
    type Buf = CpuBuf;

    fn alloc(&self, bytes: usize) -> Result<CpuBuf, KernelError> {
        Ok(CpuBuf::new(bytes))
    }

    fn upload(&self, dst: &mut CpuBuf, src: &[u8]) -> Result<(), KernelError> {
        if dst.bytes.len() != src.len() {
            return Err(KernelError::BadSize {
                name: "upload",
                got: src.len(),
                want: dst.bytes.len(),
            });
        }
        dst.bytes.copy_from_slice(src);
        Ok(())
    }

    fn upload_into(&self, dst: &mut CpuBuf, src: &[u8]) -> Result<(), KernelError> {
        if dst.bytes.len() != src.len() {
            return Err(KernelError::BadSize {
                name: "upload_into",
                got: src.len(),
                want: dst.bytes.len(),
            });
        }
        dst.bytes.copy_from_slice(src);
        Ok(())
    }

    fn upload_at(&self, dst: &mut CpuBuf, offset: usize, src: &[u8]) -> Result<(), KernelError> {
        let len = dst.bytes.len();
        let end = offset.checked_add(src.len()).ok_or(KernelError::BadSize {
            name: "upload_at",
            got: src.len(),
            want: len,
        })?;
        let target = dst.bytes.get_mut(offset..end).ok_or(KernelError::BadSize {
            name: "upload_at",
            got: end,
            want: len,
        })?;
        target.copy_from_slice(src);
        Ok(())
    }

    fn download(&self, src: &CpuBuf, dst: &mut [u8]) -> Result<(), KernelError> {
        if dst.len() != src.len() {
            return Err(KernelError::BadSize {
                name: "download",
                got: dst.len(),
                want: src.len(),
            });
        }
        dst.copy_from_slice(src.as_bytes());
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv_at(
        &self,
        ty: GgmlType,
        w: &CpuBuf,
        offset: usize,
        rows: usize,
        cols: usize,
        x: &CpuBuf,
        y: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        let layout = gemv_at_layout(ty, w.len(), offset, rows, cols, x.len(), y.len())?;

        // The weight block is a window into the tensor, not a copy of it: the
        // host bytes are sliced at the byte offset, exactly the way the CUDA
        // backend takes a device view over the same range.
        let src = w.as_bytes();
        let mut row = vec![0.0f32; cols];
        for r in 0..rows {
            let at = offset + r * layout.row_bytes;
            dequantize(ty, &src[at..at + layout.row_bytes], &mut row)?;
            let mut acc = 0.0f32;
            for c in 0..cols {
                acc += row[c] * x.f32_at(c);
            }
            y.set_f32(r, acc);
        }
        Ok(())
    }

    /// The gathered form: one matrix per offset, each against its own vector.
    #[allow(clippy::too_many_arguments)]
    fn gemv_gather(
        &self,
        ty: GgmlType,
        w: &CpuBuf,
        offsets: &[u64],
        rows: usize,
        cols: usize,
        count: usize,
        x_stride: usize,
        x: &CpuBuf,
        y: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        if count == 0 {
            return Ok(());
        }
        if offsets.len() < count {
            return Err(KernelError::BadSize {
                name: "gemv_gather offsets",
                got: offsets.len(),
                want: count,
            });
        }
        y.need("gemv_gather y", count * rows * 4)?;
        // Matrix `e` reads its vector from element `e * x_stride`, so the last
        // one reads up to `cols + (count - 1) * x_stride`.
        let x_want = cols
            .checked_add(
                (count - 1)
                    .checked_mul(x_stride)
                    .ok_or(KernelError::BadSize {
                        name: "gemv_gather x",
                        got: x.len(),
                        want: usize::MAX,
                    })?,
            )
            .ok_or(KernelError::BadSize {
                name: "gemv_gather x",
                got: x.len(),
                want: usize::MAX,
            })?;
        x.need("gemv_gather x", x_want * 4)?;
        let row_bytes = quant::byte_len(ty.id(), cols as u64)?;
        let src = w.as_bytes();
        let mut row = vec![0.0f32; cols];
        for e in 0..count {
            let offset = offsets[e] as usize;
            // A matrix that does not lie inside the buffer is refused here,
            // before a single byte of it is read.
            let end = offset
                .checked_add(rows * row_bytes)
                .ok_or(KernelError::BadSize {
                    name: "gemv_gather weights",
                    got: w.len(),
                    want: usize::MAX,
                })?;
            if end > w.len() {
                return Err(KernelError::BadSize {
                    name: "gemv_gather weights",
                    got: w.len(),
                    want: end,
                });
            }
            let x_at = e * x_stride;
            for r in 0..rows {
                let at = offset + r * row_bytes;
                dequantize(ty, &src[at..at + row_bytes], &mut row)?;
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += row[c] * x.f32_at(x_at + c);
                }
                y.set_f32(e * rows + r, acc);
            }
        }
        Ok(())
    }

    /// The batched form: one pass over the weights, `batch` vectors.
    ///
    /// The row is dequantized once and dotted with every vector of the batch,
    /// in the order the plain reference dots it, so a row of this answer and
    /// the same row of a `gemv` are the same sum.
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        ty: GgmlType,
        w: &CpuBuf,
        rows: usize,
        cols: usize,
        batch: usize,
        x: &CpuBuf,
        y: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        if batch == 0 || rows == 0 || cols == 0 {
            return Ok(());
        }
        let layout = gemm_layout(ty, w.len(), rows, cols, batch, x.len(), y.len())?;
        let src = w.as_bytes();
        let mut row = vec![0.0f32; cols];
        for r in 0..rows {
            let at = r * layout.row_bytes;
            dequantize(ty, &src[at..at + layout.row_bytes], &mut row)?;
            for b in 0..batch {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += row[c] * x.f32_at(b * cols + c);
                }
                y.set_f32(b * rows + r, acc);
            }
        }
        Ok(())
    }

    /// The gathered batched form: every matrix against the tokens routed to
    /// it, one pass over each row for the whole group.
    ///
    /// The row is dequantized once and dotted with every token of its group, in
    /// the order the plain reference dots it, so a row of this answer and the
    /// same row of a gathered GEMV are the same sum.
    #[allow(clippy::too_many_arguments)]
    fn gemm_gather(
        &self,
        ty: GgmlType,
        w: &CpuBuf,
        offsets: &[u64],
        rows: usize,
        cols: usize,
        count: usize,
        starts: &[u32],
        tokens: &[u32],
        x: &CpuBuf,
        y: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        if count == 0 || rows == 0 || cols == 0 || tokens.is_empty() {
            return Ok(());
        }
        let _matrix_bytes = gemm_gather_layout(
            ty,
            w.len(),
            offsets,
            rows,
            cols,
            count,
            starts,
            tokens,
            tokens,
            x.len(),
            y.len(),
        )?;
        let row_bytes = quant::byte_len(ty.id(), cols as u64)?;
        let src = w.as_bytes();
        let mut row = vec![0.0f32; cols];
        for e in 0..count {
            let offset = offsets[e] as usize;
            let group = &tokens[starts[e] as usize..starts[e + 1] as usize];
            for r in 0..rows {
                let at = offset + r * row_bytes;
                dequantize(ty, &src[at..at + row_bytes], &mut row)?;
                for t in group {
                    let t = *t as usize;
                    let mut acc = 0.0f32;
                    for c in 0..cols {
                        acc += row[c] * x.f32_at(t * cols + c);
                    }
                    y.set_f32(t * rows + r, acc);
                }
            }
        }
        Ok(())
    }

    /// The same product with the row of the activation and the row of the
    /// answer named apart.
    #[allow(clippy::too_many_arguments)]
    fn gemm_gather_pairs(
        &self,
        ty: GgmlType,
        w: &CpuBuf,
        offsets: &[u64],
        rows: usize,
        cols: usize,
        count: usize,
        starts: &[u32],
        x_rows: &[u32],
        y_rows: &[u32],
        x: &CpuBuf,
        y: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        if count == 0 || rows == 0 || cols == 0 || x_rows.is_empty() || y_rows.is_empty() {
            return Ok(());
        }
        let _matrix_bytes = gemm_gather_layout(
            ty,
            w.len(),
            offsets,
            rows,
            cols,
            count,
            starts,
            x_rows,
            y_rows,
            x.len(),
            y.len(),
        )?;
        let row_bytes = quant::byte_len(ty.id(), cols as u64)?;
        let src = w.as_bytes();
        let mut row = vec![0.0f32; cols];
        for e in 0..count {
            let offset = offsets[e] as usize;
            let from = starts[e] as usize;
            let to = starts[e + 1] as usize;
            for r in 0..rows {
                let at = offset + r * row_bytes;
                dequantize(ty, &src[at..at + row_bytes], &mut row)?;
                for i in from..to {
                    let xt = x_rows[i] as usize;
                    let yt = y_rows[i] as usize;
                    let mut acc = 0.0f32;
                    for c in 0..cols {
                        acc += row[c] * x.f32_at(xt * cols + c);
                    }
                    y.set_f32(yt * rows + r, acc);
                }
            }
        }
        Ok(())
    }

    fn weighted_sum(
        &self,
        inputs: &CpuBuf,
        weights: &CpuBuf,
        len: usize,
        count: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        let want = len
            .checked_mul(count)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| {
                KernelError::Backend("weighted_sum: the length does not fit in a usize".into())
            })?;
        inputs.need("weighted_sum inputs", want)?;
        weights.need("weighted_sum weights", count * 4)?;
        out.need("weighted_sum out", len * 4)?;
        for i in 0..len {
            let mut acc = 0.0f32;
            for e in 0..count {
                acc += weights.f32_at(e) * inputs.f32_at(e * len + i);
            }
            out.set_f32(i, acc);
        }
        Ok(())
    }

    fn weighted_sum_rows(
        &self,
        inputs: &CpuBuf,
        weights: &CpuBuf,
        first: &[u32],
        counts: &[u32],
        _first_of: &mut CpuBuf,
        _count_of: &mut CpuBuf,
        rows: usize,
        len: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        if len == 0 || rows == 0 {
            return Ok(());
        }
        weighted_sum_rows_layout(
            inputs.len(),
            weights.len(),
            first,
            counts,
            rows,
            len,
            out.len(),
        )?;
        for t in 0..rows {
            let f = first[t] as usize;
            let n = counts[t] as usize;
            for i in 0..len {
                let mut acc = 0.0f32;
                for e in 0..n {
                    acc += weights.f32_at(f + e) * inputs.f32_at((f + e) * len + i);
                }
                out.set_f32(t * len + i, acc);
            }
        }
        Ok(())
    }

    fn axpy(&self, alpha: f32, x: &CpuBuf, y: &mut CpuBuf, len: usize) -> Result<(), KernelError> {
        let want = len.checked_mul(4).ok_or_else(|| {
            KernelError::Backend("axpy: the length does not fit in a usize".into())
        })?;
        x.need("axpy x", want)?;
        y.need("axpy y", want)?;
        for i in 0..len {
            y.set_f32(i, y.f32_at(i) + alpha * x.f32_at(i));
        }
        Ok(())
    }

    fn scale(
        &self,
        alpha: f32,
        x: &CpuBuf,
        len: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        let want = len.checked_mul(4).ok_or_else(|| {
            KernelError::Backend("scale: the length does not fit in a usize".into())
        })?;
        x.need("scale x", want)?;
        out.need("scale out", want)?;
        // One element at a time, so `out` may be the same buffer as `x`.
        for i in 0..len {
            out.set_f32(i, alpha * x.f32_at(i));
        }
        Ok(())
    }

    fn gather_row(
        &self,
        ty: GgmlType,
        table: &CpuBuf,
        rows: usize,
        cols: usize,
        row: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        let row_bytes = quant::byte_len(ty.id(), cols as u64)?;
        table.need("gather table", rows * row_bytes)?;
        out.need("gather out", cols * 4)?;
        if row >= rows {
            return Err(KernelError::Backend(format!(
                "gather_row: row {row} is outside a table of {rows} rows"
            )));
        }
        let at = row * row_bytes;
        let mut vals = vec![0.0f32; cols];
        dequantize(ty, &table.as_bytes()[at..at + row_bytes], &mut vals)?;
        for i in 0..cols {
            out.set_f32(i, vals[i]);
        }
        Ok(())
    }

    fn rmsnorm(
        &self,
        x: &CpuBuf,
        weight: &CpuBuf,
        len: usize,
        eps: f32,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        x.need("rmsnorm x", len * 4)?;
        weight.need("rmsnorm weight", len * 4)?;
        out.need("rmsnorm out", len * 4)?;

        let mut sum_sq = 0.0f32;
        for i in 0..len {
            let v = x.f32_at(i);
            sum_sq += v * v;
        }
        let inv = 1.0 / (sum_sq / len as f32 + eps).sqrt();
        for i in 0..len {
            out.set_f32(i, x.f32_at(i) * inv * weight.f32_at(i));
        }
        Ok(())
    }

    fn rmsnorm_heads(
        &self,
        x: &mut CpuBuf,
        weight: &CpuBuf,
        heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<(), KernelError> {
        x.need("qk norm x", heads * head_dim * 4)?;
        weight.need("qk norm weight", head_dim * 4)?;
        for h in 0..heads {
            let off = h * head_dim;
            let mut sum_sq = 0.0f32;
            for d in 0..head_dim {
                let v = x.f32_at(off + d);
                sum_sq += v * v;
            }
            let inv = 1.0 / (sum_sq / head_dim as f32 + eps).sqrt();
            for d in 0..head_dim {
                x.set_f32(off + d, x.f32_at(off + d) * inv * weight.f32_at(d));
            }
        }
        Ok(())
    }

    fn rope_norm(&self, x: &mut CpuBuf, p: RopeParams) -> Result<(), KernelError> {
        self.rope_pairs(x, p, true)
    }

    fn rope_neox(&self, x: &mut CpuBuf, p: RopeParams) -> Result<(), KernelError> {
        self.rope_pairs(x, p, false)
    }

    fn attention_decode(
        &self,
        q: &CpuBuf,
        k: &CpuBuf,
        v: &CpuBuf,
        kv_dtype: KvDType,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        pos: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        q.need("attention q", q_heads * head_dim * 4)?;
        out.need("attention out", q_heads * head_dim * 4)?;

        let group = (q_heads / kv_heads.max(1)).max(1);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let kv_stride = kv_heads * head_dim;

        for h in 0..q_heads {
            let kv_h = h / group;
            let mut scores = Vec::with_capacity(pos + 1);
            for t in 0..=pos {
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    let kval = kv_at(k, t * kv_stride + kv_h * head_dim + d, kv_dtype);
                    dot += q.f32_at(h * head_dim + d) * kval;
                }
                scores.push(dot * scale);
            }
            let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for t in 0..=pos {
                    let vval = kv_at(v, t * kv_stride + kv_h * head_dim + d, kv_dtype);
                    acc += exps[t] / sum * vval;
                }
                out.set_f32(h * head_dim + d, acc);
            }
        }
        Ok(())
    }

    fn kv_write(
        &self,
        k_cache: &mut CpuBuf,
        v_cache: &mut CpuBuf,
        k: &CpuBuf,
        v: &CpuBuf,
        kv_heads: usize,
        key_length: usize,
        value_length: usize,
        pos: usize,
    ) -> Result<(), KernelError> {
        k.need("kv_write k", kv_heads * key_length * 4)?;
        v.need("kv_write v", kv_heads * value_length * 4)?;
        let k_at = pos * kv_heads * key_length * 2;
        let v_at = pos * kv_heads * value_length * 2;
        k_cache.need("kv_write k_cache", k_at + kv_heads * key_length * 2)?;
        v_cache.need("kv_write v_cache", v_at + kv_heads * value_length * 2)?;

        for i in 0..kv_heads * key_length {
            let bytes = f16::from_f32(k.f32_at(i)).to_le_bytes();
            let at = k_at + i * 2;
            k_cache.bytes[at..at + 2].copy_from_slice(&bytes);
        }
        for i in 0..kv_heads * value_length {
            let bytes = f16::from_f32(v.f32_at(i)).to_le_bytes();
            let at = v_at + i * 2;
            v_cache.bytes[at..at + 2].copy_from_slice(&bytes);
        }
        Ok(())
    }

    fn attention_cells(
        &self,
        q: &CpuBuf,
        k_cache: &CpuBuf,
        v_cache: &CpuBuf,
        cells: &[u32],
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        if q_heads == 0 || kv_heads == 0 || head_dim == 0 {
            return Err(KernelError::Backend(format!(
                "attention_cells: an attention needs heads, key heads and a head width, and this \
                 one states {q_heads} heads, {kv_heads} key heads and a width of {head_dim}"
            )));
        }
        // A head reads the key head `head / group`, so a head count that does
        // not divide into whole groups would read a key head that is not there.
        let group = (q_heads / kv_heads).max(1);
        if q_heads > group * kv_heads {
            return Err(KernelError::Backend(format!(
                "attention_cells: {q_heads} heads do not share {kv_heads} key heads evenly, so a \
                 head would read a key head that is not there"
            )));
        }
        q.need("attention_cells q", q_heads * head_dim * 4)?;
        out.need("attention_cells out", q_heads * head_dim * 4)?;

        let kv_dim = kv_heads * head_dim;
        let row_bytes = kv_dim * 4;
        if k_cache.len() != v_cache.len() || k_cache.len() % row_bytes != 0 {
            return Err(KernelError::Backend(format!(
                "attention_cells: the cache holds {} key bytes and {} value bytes, and a row of \
                 {row_bytes} bytes needs both to be the same whole number of rows",
                k_cache.len(),
                v_cache.len()
            )));
        }
        let rows = k_cache.len() / row_bytes;

        // The list is read in the order it is written: a cell named twice is
        // read twice, because the list is the sequence and not a set.
        let list: Vec<usize> = cells.iter().map(|cell| *cell as usize).collect();
        if let Some(cell) = list.iter().find(|cell| **cell >= rows) {
            return Err(KernelError::Backend(format!(
                "attention_cells: cell {cell} is not inside a cache of {rows} rows"
            )));
        }

        attention_cells_at(
            q, 0, k_cache, v_cache, &list, q_heads, kv_heads, head_dim, out, 0,
        );
        Ok(())
    }

    fn attention_cells_rows(
        &self,
        q: &CpuBuf,
        k_cache: &CpuBuf,
        v_cache: &CpuBuf,
        cells: &[u32],
        offsets: &[u32],
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        if q_heads == 0 || kv_heads == 0 || head_dim == 0 {
            return Err(KernelError::Backend(format!(
                "attention_cells_rows: an attention needs heads, key heads and a head width, and \
                 this one states {q_heads} heads, {kv_heads} key heads and a width of {head_dim}"
            )));
        }
        let group = (q_heads / kv_heads).max(1);
        if q_heads > group * kv_heads {
            return Err(KernelError::Backend(format!(
                "attention_cells_rows: {q_heads} heads do not share {kv_heads} key heads evenly, \
                 so a head would read a key head that is not there"
            )));
        }
        let tokens = offsets.len().saturating_sub(1);
        let row = q_heads * head_dim;
        q.need("attention_cells_rows q", tokens * row * 4)?;
        out.need("attention_cells_rows out", tokens * row * 4)?;

        let kv_dim = kv_heads * head_dim;
        let row_bytes = kv_dim * 4;
        if k_cache.len() != v_cache.len() || k_cache.len() % row_bytes != 0 {
            return Err(KernelError::Backend(format!(
                "attention_cells_rows: the cache holds {} key bytes and {} value bytes, and a row \
                 of {row_bytes} bytes needs both to be the same whole number of rows",
                k_cache.len(),
                v_cache.len()
            )));
        }
        let cache_rows = k_cache.len() / row_bytes;

        // The offsets are the shape of the window, so a list that does not
        // start at nothing, or that ends somewhere other than the end of the
        // cells, or that goes down, is refused before a row is read.
        if offsets.is_empty() || offsets[0] != 0 {
            return Err(KernelError::Backend(format!(
                "attention_cells_rows: a window of {tokens} tokens needs its first offset to be \
                 0 and this one starts at {:?}",
                offsets.first()
            )));
        }
        let last = *offsets.last().unwrap_or(&0) as usize;
        if last != cells.len() {
            return Err(KernelError::Backend(format!(
                "attention_cells_rows: the last offset is {last} and the list holds {} cells",
                cells.len()
            )));
        }
        if offsets.windows(2).any(|pair| pair[1] < pair[0]) {
            return Err(KernelError::Backend(
                "attention_cells_rows: an offset goes down, so a token would read a list that \
                 ends before it starts"
                    .into(),
            ));
        }

        for token in 0..tokens {
            let list: Vec<usize> = cells[offsets[token] as usize..offsets[token + 1] as usize]
                .iter()
                .map(|cell| *cell as usize)
                .collect();
            if let Some(cell) = list.iter().find(|cell| **cell >= cache_rows) {
                return Err(KernelError::Backend(format!(
                    "attention_cells_rows: cell {cell} of token {token} is not inside a cache of \
                     {cache_rows} rows"
                )));
            }
            attention_cells_at(
                q,
                token * row,
                k_cache,
                v_cache,
                &list,
                q_heads,
                kv_heads,
                head_dim,
                out,
                token * row,
            );
        }
        Ok(())
    }

    /// The CPU reference keeps its scores in a vector it allocates per call, so
    /// there is nothing to reserve and nothing that could be recorded.
    fn reserve_attention_cells(&self, _cells: usize, _q_heads: usize) -> Result<(), KernelError> {
        Ok(())
    }

    fn softmax_inplace(&self, x: &mut CpuBuf, len: usize) -> Result<(), KernelError> {
        x.need("softmax x", len * 4)?;
        let mut max = f32::NEG_INFINITY;
        for i in 0..len {
            max = max.max(x.f32_at(i));
        }
        let mut sum = 0.0f32;
        for i in 0..len {
            let e = (x.f32_at(i) - max).exp();
            x.set_f32(i, e);
            sum += e;
        }
        for i in 0..len {
            x.set_f32(i, x.f32_at(i) / sum);
        }
        Ok(())
    }

    fn silu_mul(
        &self,
        gate: &CpuBuf,
        up: &CpuBuf,
        len: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        gate.need("silu gate", len * 4)?;
        up.need("silu up", len * 4)?;
        out.need("silu out", len * 4)?;
        for i in 0..len {
            let g = gate.f32_at(i);
            let silu = g / (1.0 + (-g).exp());
            out.set_f32(i, silu * up.f32_at(i));
        }
        Ok(())
    }

    fn add(&self, a: &CpuBuf, b: &CpuBuf, len: usize, out: &mut CpuBuf) -> Result<(), KernelError> {
        a.need("add a", len * 4)?;
        b.need("add b", len * 4)?;
        out.need("add out", len * 4)?;
        for i in 0..len {
            out.set_f32(i, a.f32_at(i) + b.f32_at(i));
        }
        Ok(())
    }

    fn argmax(&self, x: &CpuBuf, len: usize) -> Result<u32, KernelError> {
        x.need("argmax x", len * 4)?;
        let mut best = 0usize;
        for i in 1..len {
            if x.f32_at(i) > x.f32_at(best) {
                best = i;
            }
        }
        Ok(best as u32)
    }

    fn sync(&self) -> Result<(), KernelError> {
        Ok(())
    }

    fn rmsnorm_grouped(
        &self,
        x: &CpuBuf,
        weight: &CpuBuf,
        groups: usize,
        group_len: usize,
        eps: f32,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        let total = groups
            .checked_mul(group_len)
            .ok_or_else(|| KernelError::Backend("rmsnorm_grouped: the sizes overflow".into()))?;
        x.need("rmsnorm_grouped x", total * 4)?;
        weight.need("rmsnorm_grouped weight", total * 4)?;
        out.need("rmsnorm_grouped out", total * 4)?;
        if group_len == 0 {
            return Ok(());
        }
        for g in 0..groups {
            let off = g * group_len;
            let mut sum_sq = 0.0f32;
            for i in 0..group_len {
                let v = x.f32_at(off + i);
                sum_sq += v * v;
            }
            let inv = 1.0 / (sum_sq / group_len as f32 + eps).sqrt();
            for i in 0..group_len {
                out.set_f32(off + i, x.f32_at(off + i) * inv * weight.f32_at(off + i));
            }
        }
        Ok(())
    }

    fn rmsnorm_grouped_rows(
        &self,
        x: &CpuBuf,
        weight: &CpuBuf,
        groups: usize,
        group_len: usize,
        rows: usize,
        eps: f32,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        let one = groups.checked_mul(group_len).ok_or_else(|| {
            KernelError::Backend("rmsnorm_grouped_rows: the sizes overflow".into())
        })?;
        let total = one.checked_mul(rows).ok_or_else(|| {
            KernelError::Backend("rmsnorm_grouped_rows: the sizes overflow".into())
        })?;
        x.need("rmsnorm_grouped_rows x", total * 4)?;
        weight.need("rmsnorm_grouped_rows weight", one * 4)?;
        out.need("rmsnorm_grouped_rows out", total * 4)?;
        if group_len == 0 {
            return Ok(());
        }
        for t in 0..rows {
            for g in 0..groups {
                let off = t * one + g * group_len;
                let woff = g * group_len;
                let mut sum_sq = 0.0f32;
                for i in 0..group_len {
                    let v = x.f32_at(off + i);
                    sum_sq += v * v;
                }
                let inv = 1.0 / (sum_sq / group_len as f32 + eps).sqrt();
                for i in 0..group_len {
                    out.set_f32(off + i, x.f32_at(off + i) * inv * weight.f32_at(woff + i));
                }
            }
        }
        Ok(())
    }

    fn sigmoid_mul(
        &self,
        x: &CpuBuf,
        y: &CpuBuf,
        len: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        x.need("sigmoid_mul x", len * 4)?;
        y.need("sigmoid_mul y", len * 4)?;
        out.need("sigmoid_mul out", len * 4)?;
        for i in 0..len {
            let g = y.f32_at(i);
            out.set_f32(i, x.f32_at(i) / (1.0 + (-g).exp()));
        }
        Ok(())
    }

    fn silu(&self, x: &CpuBuf, len: usize, out: &mut CpuBuf) -> Result<(), KernelError> {
        x.need("silu x", len * 4)?;
        out.need("silu out", len * 4)?;
        for i in 0..len {
            let v = x.f32_at(i);
            out.set_f32(i, v / (1.0 + (-v).exp()));
        }
        Ok(())
    }

    fn mix_split_silu(
        &self,
        merged: &CpuBuf,
        scale: f32,
        low_rank: usize,
        streams: usize,
        low_activated: &mut CpuBuf,
        inject: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        merged.need("mix_split_silu merged", (low_rank + streams) * 4)?;
        low_activated.need("mix_split_silu low_activated", low_rank * 4)?;
        inject.need("mix_split_silu inject", streams * 4)?;
        for i in 0..low_rank {
            let v = merged.f32_at(i) * scale;
            low_activated.set_f32(i, v / (1.0 + (-v).exp()));
        }
        for i in 0..streams {
            inject.set_f32(i, merged.f32_at(low_rank + i) * scale);
        }
        Ok(())
    }

    fn mix_gate_mean(
        &self,
        normed: &CpuBuf,
        gate: &CpuBuf,
        streams: usize,
        stream_len: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        normed.need("mix_gate_mean normed", streams * stream_len * 4)?;
        gate.need("mix_gate_mean gate", streams * stream_len * 4)?;
        out.need("mix_gate_mean out", stream_len * 4)?;
        for i in 0..stream_len {
            let mut acc = 0.0f32;
            for s in 0..streams {
                let at = s * stream_len + i;
                let g = gate.f32_at(at);
                acc += normed.f32_at(at) / (1.0 + (-g).exp());
            }
            out.set_f32(i, acc * (1.0 / streams as f32));
        }
        Ok(())
    }

    fn mix_split_silu_rows(
        &self,
        merged: &CpuBuf,
        scale: f32,
        low_rank: usize,
        streams: usize,
        rows: usize,
        low_activated: &mut CpuBuf,
        inject: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        let width = low_rank + streams;
        merged.need("mix_split_silu_rows merged", rows * width * 4)?;
        low_activated.need("mix_split_silu_rows low_activated", rows * low_rank * 4)?;
        inject.need("mix_split_silu_rows inject", rows * streams * 4)?;
        for t in 0..rows {
            for i in 0..low_rank {
                let v = merged.f32_at(t * width + i) * scale;
                low_activated.set_f32(t * low_rank + i, v / (1.0 + (-v).exp()));
            }
            for i in 0..streams {
                inject.set_f32(
                    t * streams + i,
                    merged.f32_at(t * width + low_rank + i) * scale,
                );
            }
        }
        Ok(())
    }

    fn mix_gate_mean_rows(
        &self,
        normed: &CpuBuf,
        gate: &CpuBuf,
        streams: usize,
        stream_len: usize,
        rows: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        let one = streams * stream_len;
        normed.need("mix_gate_mean_rows normed", rows * one * 4)?;
        gate.need("mix_gate_mean_rows gate", rows * one * 4)?;
        out.need("mix_gate_mean_rows out", rows * stream_len * 4)?;
        for t in 0..rows {
            for i in 0..stream_len {
                let mut acc = 0.0f32;
                for s in 0..streams {
                    let at = t * one + s * stream_len + i;
                    let g = gate.f32_at(at);
                    acc += normed.f32_at(at) / (1.0 + (-g).exp());
                }
                out.set_f32(t * stream_len + i, acc * (1.0 / streams as f32));
            }
        }
        Ok(())
    }

    fn gdn_split_silu(
        &self,
        x: &CpuBuf,
        key_dim: usize,
        value_dim: usize,
        q: &mut CpuBuf,
        k: &mut CpuBuf,
        v: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        let total = 2 * key_dim + value_dim;
        x.need("gdn_split_silu x", total * 4)?;
        q.need("gdn_split_silu q", key_dim * 4)?;
        k.need("gdn_split_silu k", key_dim * 4)?;
        v.need("gdn_split_silu v", value_dim * 4)?;
        for i in 0..key_dim {
            let a = x.f32_at(i);
            q.set_f32(i, a / (1.0 + (-a).exp()));
            let b = x.f32_at(key_dim + i);
            k.set_f32(i, b / (1.0 + (-b).exp()));
        }
        for i in 0..value_dim {
            let c = x.f32_at(2 * key_dim + i);
            v.set_f32(i, c / (1.0 + (-c).exp()));
        }
        Ok(())
    }

    fn rmsnorm_heads_scaled(
        &self,
        x: &CpuBuf,
        weight: &CpuBuf,
        heads: usize,
        head_dim: usize,
        eps: f32,
        scale: f32,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        x.need("rmsnorm_heads_scaled x", heads * head_dim * 4)?;
        weight.need("rmsnorm_heads_scaled weight", head_dim * 4)?;
        out.need("rmsnorm_heads_scaled out", heads * head_dim * 4)?;
        for h in 0..heads {
            let off = h * head_dim;
            let mut sum_sq = 0.0f32;
            for d in 0..head_dim {
                let v = x.f32_at(off + d);
                sum_sq += v * v;
            }
            let inv = 1.0 / (sum_sq / head_dim as f32 + eps).sqrt();
            for d in 0..head_dim {
                out.set_f32(off + d, x.f32_at(off + d) * inv * weight.f32_at(d) * scale);
            }
        }
        Ok(())
    }

    fn sigmoid_mul_offset(
        &self,
        x: &CpuBuf,
        y: &CpuBuf,
        y_offset: usize,
        len: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        x.need("sigmoid_mul_offset x", len * 4)?;
        y.need("sigmoid_mul_offset y", (y_offset + len) * 4)?;
        out.need("sigmoid_mul_offset out", len * 4)?;
        for i in 0..len {
            let g = y.f32_at(y_offset + i);
            out.set_f32(i, x.f32_at(i) / (1.0 + (-g).exp()));
        }
        Ok(())
    }

    fn sigmoid(&self, x: &CpuBuf, len: usize, out: &mut CpuBuf) -> Result<(), KernelError> {
        x.need("sigmoid x", len * 4)?;
        out.need("sigmoid out", len * 4)?;
        for i in 0..len {
            out.set_f32(i, 1.0 / (1.0 + (-x.f32_at(i)).exp()));
        }
        Ok(())
    }

    fn stream_mean(
        &self,
        x: &CpuBuf,
        streams: usize,
        stream_len: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        let total = streams
            .checked_mul(stream_len)
            .ok_or_else(|| KernelError::Backend("stream_mean: the sizes overflow".into()))?;
        x.need("stream_mean x", total * 4)?;
        out.need("stream_mean out", stream_len * 4)?;
        if streams == 0 || stream_len == 0 {
            return Ok(());
        }
        let scale = 1.0 / streams as f32;
        for i in 0..stream_len {
            let mut acc = 0.0f32;
            for s in 0..streams {
                acc += x.f32_at(s * stream_len + i);
            }
            out.set_f32(i, acc * scale);
        }
        Ok(())
    }

    fn stream_axpy(
        &self,
        residual: &mut CpuBuf,
        block: &CpuBuf,
        w: &CpuBuf,
        streams: usize,
        stream_len: usize,
    ) -> Result<(), KernelError> {
        let total = streams
            .checked_mul(stream_len)
            .ok_or_else(|| KernelError::Backend("stream_axpy: the sizes overflow".into()))?;
        residual.need("stream_axpy residual", total * 4)?;
        block.need("stream_axpy block", stream_len * 4)?;
        w.need("stream_axpy w", streams * 4)?;
        for s in 0..streams {
            let weight = w.f32_at(s);
            let off = s * stream_len;
            for i in 0..stream_len {
                residual.set_f32(off + i, residual.f32_at(off + i) + block.f32_at(i) * weight);
            }
        }
        Ok(())
    }

    fn stream_axpy_rows(
        &self,
        residual: &mut CpuBuf,
        block: &CpuBuf,
        w: &CpuBuf,
        rows: usize,
        streams: usize,
        stream_len: usize,
    ) -> Result<(), KernelError> {
        let total = rows
            .checked_mul(streams)
            .and_then(|n| n.checked_mul(stream_len))
            .ok_or_else(|| KernelError::Backend("stream_axpy_rows: the sizes overflow".into()))?;
        residual.need("stream_axpy_rows residual", total * 4)?;
        block.need("stream_axpy_rows block", rows * stream_len * 4)?;
        w.need("stream_axpy_rows w", rows * streams * 4)?;
        for t in 0..rows {
            for s in 0..streams {
                let weight = w.f32_at(t * streams + s);
                let off = (t * streams + s) * stream_len;
                for i in 0..stream_len {
                    residual.set_f32(
                        off + i,
                        residual.f32_at(off + i) + block.f32_at(t * stream_len + i) * weight,
                    );
                }
            }
        }
        Ok(())
    }

    fn copy_range(
        &self,
        src: &CpuBuf,
        src_start: usize,
        dst: &mut CpuBuf,
        dst_start: usize,
        len: usize,
    ) -> Result<(), KernelError> {
        let src_end = src_start
            .checked_add(len)
            .ok_or_else(|| KernelError::Backend("copy_range: the source range overflows".into()))?;
        let dst_end = dst_start
            .checked_add(len)
            .ok_or_else(|| KernelError::Backend("copy_range: the target range overflows".into()))?;
        src.need("copy_range src", src_end * 4)?;
        dst.need("copy_range dst", dst_end * 4)?;
        let bytes = len * 4;
        let from = src_start * 4;
        let to = dst_start * 4;
        // The ranges may overlap, so the copy is done through a snapshot: a
        // range that overlaps itself would otherwise read what it just wrote.
        let snapshot: Vec<u8> = src.bytes[from..from + bytes].to_vec();
        dst.bytes[to..to + bytes].copy_from_slice(&snapshot);
        Ok(())
    }

    fn split_q_gate(
        &self,
        src: &CpuBuf,
        heads: usize,
        head_dim: usize,
        q: &mut CpuBuf,
        gate: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        let total = heads
            .checked_mul(head_dim)
            .ok_or_else(|| KernelError::Backend("split_q_gate: the sizes overflow".into()))?;
        let src_len = total.checked_mul(2).ok_or_else(|| {
            KernelError::Backend("split_q_gate: the source size overflows".into())
        })?;
        src.need("split_q_gate src", src_len * 4)?;
        q.need("split_q_gate q", total * 4)?;
        gate.need("split_q_gate gate", total * 4)?;
        for head in 0..heads {
            for i in 0..head_dim {
                let from = head * 2 * head_dim + i;
                let to = head * head_dim + i;
                q.set_f32(to, src.f32_at(from));
                gate.set_f32(to, src.f32_at(from + head_dim));
            }
        }
        Ok(())
    }

    fn split_q_gate_rows(
        &self,
        src: &CpuBuf,
        heads: usize,
        head_dim: usize,
        rows: usize,
        q: &mut CpuBuf,
        gate: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        let total = heads
            .checked_mul(head_dim)
            .ok_or_else(|| KernelError::Backend("split_q_gate_rows: the sizes overflow".into()))?;
        let src_len = total.checked_mul(2).ok_or_else(|| {
            KernelError::Backend("split_q_gate_rows: the source size overflows".into())
        })?;
        let all = total
            .checked_mul(rows)
            .ok_or_else(|| KernelError::Backend("split_q_gate_rows: the sizes overflow".into()))?;
        src.need("split_q_gate_rows src", src_len * rows * 4)?;
        q.need("split_q_gate_rows q", all * 4)?;
        gate.need("split_q_gate_rows gate", all * 4)?;
        for row in 0..rows {
            for head in 0..heads {
                for i in 0..head_dim {
                    let from = row * src_len + head * 2 * head_dim + i;
                    let to = row * total + head * head_dim + i;
                    q.set_f32(to, src.f32_at(from));
                    gate.set_f32(to, src.f32_at(from + head_dim));
                }
            }
        }
        Ok(())
    }

    fn gdn_gate_beta(
        &self,
        ba: &CpuBuf,
        dt: &CpuBuf,
        a: &CpuBuf,
        v_heads: usize,
        gate: &mut CpuBuf,
        beta: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        let both = v_heads.checked_mul(2).ok_or_else(|| {
            KernelError::Backend("gdn_gate_beta: the projection size overflows".into())
        })?;
        ba.need("gdn_gate_beta ba", both * 4)?;
        dt.need("gdn_gate_beta dt", v_heads * 4)?;
        a.need("gdn_gate_beta a", v_heads * 4)?;
        gate.need("gdn_gate_beta gate", v_heads * 4)?;
        beta.need("gdn_gate_beta beta", v_heads * 4)?;
        for i in 0..v_heads {
            let alpha = ba.f32_at(v_heads + i) + dt.f32_at(i);
            let softplus = if alpha > 20.0 {
                alpha
            } else {
                alpha.exp().ln_1p()
            };
            gate.set_f32(i, (softplus * a.f32_at(i)).exp());
            beta.set_f32(i, 1.0 / (1.0 + (-ba.f32_at(i)).exp()));
        }
        Ok(())
    }

    fn sigmoid_scale(
        &self,
        scalar: &CpuBuf,
        x: &CpuBuf,
        len: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        scalar.need("sigmoid_scale scalar", 4)?;
        x.need("sigmoid_scale x", len * 4)?;
        out.need("sigmoid_scale out", len * 4)?;
        let gate = 1.0 / (1.0 + (-scalar.f32_at(0)).exp());
        for i in 0..len {
            out.set_f32(i, x.f32_at(i) * gate);
        }
        Ok(())
    }

    fn sigmoid_scale_rows(
        &self,
        scalars: &CpuBuf,
        x: &CpuBuf,
        rows: usize,
        len: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        let total = rows.checked_mul(len).ok_or_else(|| {
            KernelError::Backend("sigmoid_scale_rows rows * len overflows".into())
        })?;
        scalars.need("sigmoid_scale_rows scalars", rows * 4)?;
        x.need("sigmoid_scale_rows x", total * 4)?;
        out.need("sigmoid_scale_rows out", total * 4)?;
        for row in 0..rows {
            let gate = 1.0 / (1.0 + (-scalars.f32_at(row)).exp());
            for i in 0..len {
                let at = row * len + i;
                out.set_f32(at, x.f32_at(at) * gate);
            }
        }
        Ok(())
    }

    fn conv1d_depthwise(
        &self,
        state: &mut CpuBuf,
        x: &CpuBuf,
        kernel: &CpuBuf,
        channels: usize,
        taps: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        if taps == 0 {
            return Err(KernelError::Backend(
                "conv1d_depthwise: a kernel with no taps convolves nothing".into(),
            ));
        }
        let history = taps - 1;
        state.need("conv1d state", channels * history * 4)?;
        x.need("conv1d x", channels * 4)?;
        kernel.need("conv1d kernel", taps * channels * 4)?;
        out.need("conv1d out", channels * 4)?;

        for c in 0..channels {
            let mut acc = 0.0f32;
            // Tap 0 belongs to the oldest sample of the window.
            for t in 0..history {
                acc += state.f32_at(t * channels + c) * kernel.f32_at(t * channels + c);
            }
            acc += x.f32_at(c) * kernel.f32_at(history * channels + c);
            out.set_f32(c, acc);
        }
        // The window advances: the oldest sample leaves and the current one
        // becomes the newest of the history.
        if history > 0 {
            let mut next: Vec<f32> = Vec::with_capacity(channels * history);
            for t in 1..history {
                for c in 0..channels {
                    next.push(state.f32_at(t * channels + c));
                }
            }
            for c in 0..channels {
                next.push(x.f32_at(c));
            }
            for (i, v) in next.into_iter().enumerate() {
                state.set_f32(i, v);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_delta_rule(
        &self,
        q: &CpuBuf,
        k: &CpuBuf,
        v: &CpuBuf,
        gate: &CpuBuf,
        beta: &CpuBuf,
        state: &mut CpuBuf,
        k_heads: usize,
        v_heads: usize,
        head_dim: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        if k_heads == 0 || v_heads == 0 || head_dim == 0 {
            return Err(KernelError::Backend(
                "gdn_delta_rule: a head count or a head width of zero is not a layer".into(),
            ));
        }
        if !v_heads.is_multiple_of(k_heads) {
            return Err(KernelError::Backend(format!(
                "gdn_delta_rule: {v_heads} value heads do not divide into {k_heads} key heads"
            )));
        }
        q.need("gdn q", k_heads * head_dim * 4)?;
        k.need("gdn k", k_heads * head_dim * 4)?;
        v.need("gdn v", v_heads * head_dim * 4)?;
        gate.need("gdn gate", v_heads * 4)?;
        beta.need("gdn beta", v_heads * 4)?;
        state.need("gdn state", v_heads * head_dim * head_dim * 4)?;
        out.need("gdn out", v_heads * head_dim * 4)?;

        // The output of the reference op carries its own scale.
        let scale = 1.0 / (head_dim as f32).sqrt();
        for h in 0..v_heads {
            // The key head of a value head is its own index modulo the key
            // heads, as the reference op reads it: with 16 key heads and 32
            // value heads, value heads 0 and 16 share key head 0.
            let kh = h % k_heads;
            let base = h * head_dim * head_dim;
            let g = gate.f32_at(h);
            let b = beta.f32_at(h);

            // 1. the decay, over the whole state of the head.
            for i in 0..head_dim * head_dim {
                state.set_f32(base + i, state.f32_at(base + i) * g);
            }
            // 2-4. the prediction, the error and the correction along the key.
            for d in 0..head_dim {
                let row = base + d * head_dim;
                let mut prediction = 0.0f32;
                for e in 0..head_dim {
                    prediction += state.f32_at(row + e) * k.f32_at(kh * head_dim + e);
                }
                let delta = b * (v.f32_at(h * head_dim + d) - prediction);
                for e in 0..head_dim {
                    state.set_f32(
                        row + e,
                        state.f32_at(row + e) + delta * k.f32_at(kh * head_dim + e),
                    );
                }
            }
            // 5. the output, read with the query.
            for d in 0..head_dim {
                let row = base + d * head_dim;
                let mut acc = 0.0f32;
                for e in 0..head_dim {
                    acc += state.f32_at(row + e) * q.f32_at(kh * head_dim + e);
                }
                out.set_f32(h * head_dim + d, acc * scale);
            }
        }
        Ok(())
    }

    fn gdn_gate_beta_rows(
        &self,
        ba: &CpuBuf,
        dt: &CpuBuf,
        a: &CpuBuf,
        v_heads: usize,
        rows: usize,
        gate: &mut CpuBuf,
        beta: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        let both = v_heads.checked_mul(2).ok_or_else(|| {
            KernelError::Backend("gdn_gate_beta_rows: the projection size overflows".into())
        })?;
        let heads = v_heads.checked_mul(rows).ok_or_else(|| {
            KernelError::Backend("gdn_gate_beta_rows: the head count overflows".into())
        })?;
        let wide = both.checked_mul(rows).ok_or_else(|| {
            KernelError::Backend("gdn_gate_beta_rows: the projection size overflows".into())
        })?;
        ba.need("gdn_gate_beta_rows ba", wide * 4)?;
        dt.need("gdn_gate_beta_rows dt", v_heads * 4)?;
        a.need("gdn_gate_beta_rows a", v_heads * 4)?;
        gate.need("gdn_gate_beta_rows gate", heads * 4)?;
        beta.need("gdn_gate_beta_rows beta", heads * 4)?;
        for row in 0..rows {
            let from = row * both;
            for i in 0..v_heads {
                let to = row * v_heads + i;
                let alpha = ba.f32_at(from + v_heads + i) + dt.f32_at(i);
                let softplus = if alpha > 20.0 {
                    alpha
                } else {
                    alpha.exp().ln_1p()
                };
                gate.set_f32(to, (softplus * a.f32_at(i)).exp());
                beta.set_f32(to, 1.0 / (1.0 + (-ba.f32_at(from + i)).exp()));
            }
        }
        Ok(())
    }

    fn conv1d_depthwise_rows(
        &self,
        state: &mut CpuBuf,
        x: &CpuBuf,
        kernel: &CpuBuf,
        channels: usize,
        taps: usize,
        rows: usize,
        row_stride: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        if taps == 0 {
            return Err(KernelError::Backend(
                "conv1d_depthwise_rows: a kernel with no taps convolves nothing".into(),
            ));
        }
        if row_stride < channels {
            return Err(KernelError::Backend(format!(
                "conv1d_depthwise_rows: rows {row_stride} floats apart hold fewer than the \
                 {channels} channels the convolution reads"
            )));
        }
        let history = taps - 1;
        let total = channels.checked_mul(rows).ok_or_else(|| {
            KernelError::Backend("conv1d_depthwise_rows: the sample count overflows".into())
        })?;
        // The last row reads the furthest: it starts `rows - 1` strides in.
        let reach = match rows {
            0 => 0,
            _ => (rows - 1)
                .checked_mul(row_stride)
                .and_then(|before| before.checked_add(channels))
                .ok_or_else(|| {
                    KernelError::Backend("conv1d_depthwise_rows: the read reach overflows".into())
                })?,
        };
        state.need("conv1d_rows state", channels * history * 4)?;
        x.need("conv1d_rows x", reach * 4)?;
        kernel.need("conv1d_rows kernel", taps * channels * 4)?;
        out.need("conv1d_rows out", total * 4)?;

        for row in 0..rows {
            let at = row * row_stride;
            for c in 0..channels {
                let mut acc = 0.0f32;
                for t in 0..history {
                    acc += state.f32_at(t * channels + c) * kernel.f32_at(t * channels + c);
                }
                acc += x.f32_at(at + c) * kernel.f32_at(history * channels + c);
                out.set_f32(row * channels + c, acc);
            }
            if history > 0 {
                let mut next: Vec<f32> = Vec::with_capacity(channels * history);
                for t in 1..history {
                    for c in 0..channels {
                        next.push(state.f32_at(t * channels + c));
                    }
                }
                for c in 0..channels {
                    next.push(x.f32_at(at + c));
                }
                for (i, v) in next.into_iter().enumerate() {
                    state.set_f32(i, v);
                }
            }
        }
        Ok(())
    }

    fn gdn_split_silu_rows(
        &self,
        x: &CpuBuf,
        key_dim: usize,
        value_dim: usize,
        rows: usize,
        q: &mut CpuBuf,
        k: &mut CpuBuf,
        v: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        let width = key_dim
            .checked_mul(2)
            .and_then(|twice| twice.checked_add(value_dim))
            .ok_or_else(|| {
                KernelError::Backend("gdn_split_silu_rows: the row width overflows".into())
            })?;
        let total = width.checked_mul(rows).ok_or_else(|| {
            KernelError::Backend("gdn_split_silu_rows: the sizes overflow".into())
        })?;
        let keys = key_dim.checked_mul(rows).ok_or_else(|| {
            KernelError::Backend("gdn_split_silu_rows: the sizes overflow".into())
        })?;
        let values = value_dim.checked_mul(rows).ok_or_else(|| {
            KernelError::Backend("gdn_split_silu_rows: the sizes overflow".into())
        })?;
        x.need("gdn_split_silu_rows x", total * 4)?;
        q.need("gdn_split_silu_rows q", keys * 4)?;
        k.need("gdn_split_silu_rows k", keys * 4)?;
        v.need("gdn_split_silu_rows v", values * 4)?;
        for row in 0..rows {
            let at = row * width;
            for i in 0..key_dim {
                let a = x.f32_at(at + i);
                q.set_f32(row * key_dim + i, a / (1.0 + (-a).exp()));
                let b = x.f32_at(at + key_dim + i);
                k.set_f32(row * key_dim + i, b / (1.0 + (-b).exp()));
            }
            for i in 0..value_dim {
                let c = x.f32_at(at + 2 * key_dim + i);
                v.set_f32(row * value_dim + i, c / (1.0 + (-c).exp()));
            }
        }
        Ok(())
    }

    fn rmsnorm_heads_scaled_rows(
        &self,
        x: &CpuBuf,
        weight: &CpuBuf,
        heads: usize,
        head_dim: usize,
        rows: usize,
        eps: f32,
        scale: f32,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        let one = heads.checked_mul(head_dim).ok_or_else(|| {
            KernelError::Backend("rmsnorm_heads_scaled_rows: the sizes overflow".into())
        })?;
        let total = one.checked_mul(rows).ok_or_else(|| {
            KernelError::Backend("rmsnorm_heads_scaled_rows: the sizes overflow".into())
        })?;
        x.need("rmsnorm_heads_scaled_rows x", total * 4)?;
        weight.need("rmsnorm_heads_scaled_rows weight", head_dim * 4)?;
        out.need("rmsnorm_heads_scaled_rows out", total * 4)?;
        for row in 0..rows {
            for h in 0..heads {
                let off = row * one + h * head_dim;
                let mut sum_sq = 0.0f32;
                for d in 0..head_dim {
                    let v = x.f32_at(off + d);
                    sum_sq += v * v;
                }
                let inv = 1.0 / (sum_sq / head_dim as f32 + eps).sqrt();
                for d in 0..head_dim {
                    out.set_f32(off + d, x.f32_at(off + d) * inv * weight.f32_at(d) * scale);
                }
            }
        }
        Ok(())
    }

    fn rmsnorm_heads_rows(
        &self,
        x: &mut CpuBuf,
        weight: &CpuBuf,
        heads: usize,
        head_dim: usize,
        rows: usize,
        eps: f32,
    ) -> Result<(), KernelError> {
        let one = heads
            .checked_mul(head_dim)
            .ok_or_else(|| KernelError::Backend("rmsnorm_heads_rows: the sizes overflow".into()))?;
        let total = one
            .checked_mul(rows)
            .ok_or_else(|| KernelError::Backend("rmsnorm_heads_rows: the sizes overflow".into()))?;
        x.need("rmsnorm_heads_rows x", total * 4)?;
        weight.need("rmsnorm_heads_rows weight", head_dim * 4)?;
        for row in 0..rows {
            for h in 0..heads {
                let off = row * one + h * head_dim;
                let mut sum_sq = 0.0f32;
                for d in 0..head_dim {
                    let v = x.f32_at(off + d);
                    sum_sq += v * v;
                }
                let inv = 1.0 / (sum_sq / head_dim as f32 + eps).sqrt();
                for d in 0..head_dim {
                    x.set_f32(off + d, x.f32_at(off + d) * inv * weight.f32_at(d));
                }
            }
        }
        Ok(())
    }

    fn sigmoid_mul_offset_rows(
        &self,
        x: &CpuBuf,
        y: &CpuBuf,
        y_offset: usize,
        y_width: usize,
        len: usize,
        rows: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        let total = len.checked_mul(rows).ok_or_else(|| {
            KernelError::Backend("sigmoid_mul_offset_rows: the sizes overflow".into())
        })?;
        // The last row reads the furthest: its gate starts at
        // `y_offset` inside its own row of `y_width` floats.
        let reach = match rows {
            0 => 0,
            _ => (rows - 1)
                .checked_mul(y_width)
                .and_then(|before| before.checked_add(y_offset))
                .and_then(|start| start.checked_add(len))
                .ok_or_else(|| {
                    KernelError::Backend("sigmoid_mul_offset_rows: the gate reach overflows".into())
                })?,
        };
        x.need("sigmoid_mul_offset_rows x", total * 4)?;
        y.need("sigmoid_mul_offset_rows y", reach * 4)?;
        out.need("sigmoid_mul_offset_rows out", total * 4)?;
        for row in 0..rows {
            for i in 0..len {
                let at = row * len + i;
                let g = y.f32_at(row * y_width + y_offset + i);
                out.set_f32(at, x.f32_at(at) / (1.0 + (-g).exp()));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_delta_rule_rows(
        &self,
        q: &CpuBuf,
        k: &CpuBuf,
        v: &CpuBuf,
        gate: &CpuBuf,
        beta: &CpuBuf,
        state: &mut CpuBuf,
        k_heads: usize,
        v_heads: usize,
        head_dim: usize,
        rows: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        if k_heads == 0 || v_heads == 0 || head_dim == 0 {
            return Err(KernelError::Backend(
                "gdn_delta_rule_rows: a head count or a head width of zero is not a layer".into(),
            ));
        }
        if !v_heads.is_multiple_of(k_heads) {
            return Err(KernelError::Backend(format!(
                "gdn_delta_rule_rows: {v_heads} value heads do not divide into {k_heads} key heads"
            )));
        }
        let keys = k_heads
            .checked_mul(head_dim)
            .and_then(|one| one.checked_mul(rows))
            .ok_or_else(|| {
                KernelError::Backend("gdn_delta_rule_rows: the sizes overflow".into())
            })?;
        let values = v_heads
            .checked_mul(head_dim)
            .and_then(|one| one.checked_mul(rows))
            .ok_or_else(|| {
                KernelError::Backend("gdn_delta_rule_rows: the sizes overflow".into())
            })?;
        let heads = v_heads.checked_mul(rows).ok_or_else(|| {
            KernelError::Backend("gdn_delta_rule_rows: the head count overflows".into())
        })?;
        q.need("gdn_rows q", keys * 4)?;
        k.need("gdn_rows k", keys * 4)?;
        v.need("gdn_rows v", values * 4)?;
        gate.need("gdn_rows gate", heads * 4)?;
        beta.need("gdn_rows beta", heads * 4)?;
        state.need("gdn_rows state", v_heads * head_dim * head_dim * 4)?;
        out.need("gdn_rows out", values * 4)?;

        let scale = 1.0 / (head_dim as f32).sqrt();
        for row in 0..rows {
            for h in 0..v_heads {
                let kh = h % k_heads;
                let base = h * head_dim * head_dim;
                let g = gate.f32_at(row * v_heads + h);
                let b = beta.f32_at(row * v_heads + h);
                let q_at = row * k_heads * head_dim + kh * head_dim;
                let k_at = q_at;
                let v_at = row * v_heads * head_dim + h * head_dim;

                for i in 0..head_dim * head_dim {
                    state.set_f32(base + i, state.f32_at(base + i) * g);
                }
                for d in 0..head_dim {
                    let at = base + d * head_dim;
                    let mut prediction = 0.0f32;
                    for e in 0..head_dim {
                        prediction += state.f32_at(at + e) * k.f32_at(k_at + e);
                    }
                    let delta = b * (v.f32_at(v_at + d) - prediction);
                    for e in 0..head_dim {
                        state.set_f32(at + e, state.f32_at(at + e) + delta * k.f32_at(k_at + e));
                    }
                }
                for d in 0..head_dim {
                    let at = base + d * head_dim;
                    let mut acc = 0.0f32;
                    for e in 0..head_dim {
                        acc += state.f32_at(at + e) * q.f32_at(q_at + e);
                    }
                    out.set_f32(v_at + d, acc * scale);
                }
            }
        }
        Ok(())
    }

    fn rope_imrope(
        &self,
        x: &mut CpuBuf,
        p: RopeParams,
        sections: [i64; 4],
    ) -> Result<(), KernelError> {
        if !p.check()? {
            return Ok(());
        }
        x.need("rope_imrope x", p.bytes()?)?;
        if sections.iter().any(|s| *s < 0) {
            return Err(KernelError::Backend(format!(
                "rope_imrope: a section of {sections:?} is negative"
            )));
        }
        let sect_dims = sections.iter().sum::<i64>();
        if sect_dims <= 0 {
            return Err(KernelError::Backend(format!(
                "rope_imrope: the sections {sections:?} cover no pairs"
            )));
        }
        let half = p.rope_dim / 2;
        let theta_scale = p.base.powf(-2.0 / p.rope_dim as f32);
        for h in 0..p.heads {
            let off = h * p.head_dim;
            for i in 0..half {
                let sector = (i as i64) % sect_dims;
                let axis = if sector % 3 == 1 && sector < 3 * sections[1] {
                    1
                } else if sector % 3 == 2 && sector < 3 * sections[2] {
                    2
                } else if sector % 3 == 0 && sector < 3 * sections[0] {
                    0
                } else {
                    3
                };
                // A text token carries the position of the sequence on the
                // first three axes and zero on the fourth.
                let position = if axis == 3 { 0.0 } else { p.pos as f32 };
                let angle = position * theta_scale.powi(i as i32) * p.freq_scale;
                let (s, c) = (angle.sin() * p.mscale, angle.cos() * p.mscale);
                let (a_at, b_at) = (off + i, off + i + half);
                let a = x.f32_at(a_at);
                let b = x.f32_at(b_at);
                x.set_f32(a_at, a * c - b * s);
                x.set_f32(b_at, a * s + b * c);
            }
        }
        Ok(())
    }

    fn rope_imrope_rows(
        &self,
        x: &mut CpuBuf,
        p: RopeParams,
        rows: usize,
        sections: [i64; 4],
    ) -> Result<(), KernelError> {
        if !p.check()? {
            return Ok(());
        }
        let row_bytes = p.bytes()?;
        x.need(
            "rope_imrope_rows x",
            rows.checked_mul(row_bytes).ok_or_else(|| {
                KernelError::Backend("rope_imrope_rows: the sizes overflow".into())
            })?,
        )?;
        if sections.iter().any(|s| *s < 0) {
            return Err(KernelError::Backend(format!(
                "rope_imrope_rows: a section of {sections:?} is negative"
            )));
        }
        let sect_dims = sections.iter().sum::<i64>();
        if sect_dims <= 0 {
            return Err(KernelError::Backend(format!(
                "rope_imrope_rows: the sections {sections:?} cover no pairs"
            )));
        }
        let half = p.rope_dim / 2;
        let theta_scale = p.base.powf(-2.0 / p.rope_dim as f32);
        let row_len = p.heads * p.head_dim;
        for row in 0..rows {
            for h in 0..p.heads {
                let off = row * row_len + h * p.head_dim;
                for i in 0..half {
                    let sector = (i as i64) % sect_dims;
                    let axis = if sector % 3 == 1 && sector < 3 * sections[1] {
                        1
                    } else if sector % 3 == 2 && sector < 3 * sections[2] {
                        2
                    } else if sector % 3 == 0 && sector < 3 * sections[0] {
                        0
                    } else {
                        3
                    };
                    // A text token carries the position of the sequence on the
                    // first three axes and zero on the fourth, and the row of a
                    // window is rotated by the position of that row.
                    let pos = p.pos + row;
                    let position = if axis == 3 { 0.0 } else { pos as f32 };
                    let angle = position * theta_scale.powi(i as i32) * p.freq_scale;
                    let (s, c) = (angle.sin() * p.mscale, angle.cos() * p.mscale);
                    let (a_at, b_at) = (off + i, off + i + half);
                    let a = x.f32_at(a_at);
                    let b = x.f32_at(b_at);
                    x.set_f32(a_at, a * c - b * s);
                    x.set_f32(b_at, a * s + b * c);
                }
            }
        }
        Ok(())
    }

    fn indexer_score(
        &self,
        q: &CpuBuf,
        pooled: &CpuBuf,
        heads: usize,
        head_dim: usize,
        pools: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        let visible = vec![true; pools];
        self.indexer_score_masked(q, pooled, &visible, heads, head_dim, pools, out)
    }

    fn indexer_score_rows(
        &self,
        q: &CpuBuf,
        pooled: &CpuBuf,
        heads: usize,
        head_dim: usize,
        pools: usize,
        rows: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        if head_dim == 0 {
            return Err(KernelError::Backend(
                "indexer_score_rows: a head width of zero scores nothing".into(),
            ));
        }
        let q_len = rows
            .checked_mul(heads)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| KernelError::Backend("indexer_score_rows: the sizes overflow".into()))?;
        let out_len = rows
            .checked_mul(pools)
            .ok_or_else(|| KernelError::Backend("indexer_score_rows: the sizes overflow".into()))?;
        q.need("indexer rows q", q_len * 4)?;
        pooled.need("indexer rows pooled", pools * head_dim * 4)?;
        out.need("indexer rows out", out_len * 4)?;
        let scale = 1.0 / (head_dim as f32).sqrt();
        for row in 0..rows {
            for p in 0..pools {
                let mut acc = 0.0f32;
                for h in 0..heads {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        let at = row * heads * head_dim + h * head_dim + d;
                        dot += q.f32_at(at) * pooled.f32_at(p * head_dim + d);
                    }
                    acc += dot.max(0.0);
                }
                out.set_f32(row * pools + p, acc * scale);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn indexer_score_masked(
        &self,
        q: &CpuBuf,
        pooled: &CpuBuf,
        visible: &[bool],
        heads: usize,
        head_dim: usize,
        pools: usize,
        out: &mut CpuBuf,
    ) -> Result<(), KernelError> {
        if head_dim == 0 {
            return Err(KernelError::Backend(
                "indexer_score: a head width of zero scores nothing".into(),
            ));
        }
        if visible.len() < pools {
            return Err(KernelError::Backend(format!(
                "indexer_score: the mask holds {} entries for {pools} pools",
                visible.len()
            )));
        }
        q.need("indexer q", heads * head_dim * 4)?;
        pooled.need("indexer pooled", pools * head_dim * 4)?;
        out.need("indexer out", pools * 4)?;
        let scale = 1.0 / (head_dim as f32).sqrt();
        for (p, seen) in visible.iter().enumerate().take(pools) {
            if !seen {
                out.set_f32(p, f32::NEG_INFINITY);
                continue;
            }
            let mut acc = 0.0f32;
            for h in 0..heads {
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q.f32_at(h * head_dim + d) * pooled.f32_at(p * head_dim + d);
                }
                acc += dot.max(0.0);
            }
            out.set_f32(p, acc * scale);
        }
        Ok(())
    }
}
