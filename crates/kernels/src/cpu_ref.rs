use half::f16;

use quant::{dequantize, GgmlType};

use crate::{gemv_at_layout, Backend, KernelError, KvDType, RopeParams};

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
}
