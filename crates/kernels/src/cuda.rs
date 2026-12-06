use std::cell::Cell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use quant::GgmlType;

use crate::{Backend, KernelError, KvDType};

/// Every kernel this backend can launch. The list grows as kernels are added;
/// a name that is missing from the loaded PTX is a startup error, not a
/// mid-decode surprise.
const KERNEL_NAMES: &[&str] = &[
    "vecadd_scale",
    "gemv_f32",
    "gemv_f16",
    "gemv_q4_k",
    "gemv_q6_k",
    "gemv_iq4_xs",
];

/// A device buffer addressed in bytes. f32 arrays are len * 4 little-endian
/// bytes, quantized weights are raw block bytes, the KV cache is f16 bytes —
/// the same convention as CpuBuf, so upload and download are symmetric and no
/// unsafe casts are needed on either side.
pub struct CudaBuf {
    pub(crate) data: CudaSlice<u8>,
}

impl CudaBuf {
    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.len() == 0
    }
}

pub struct CudaBackend {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    #[allow(dead_code)]
    modules: Vec<Arc<CudaModule>>,
    funcs: HashMap<String, CudaFunction>,
    /// Monotonic count of device bytes this backend has allocated. It is never
    /// decremented, so it is an upper bound on our VRAM use. Slice 1 uploads
    /// each weight exactly once and never frees, so the bound is tight.
    allocated: Cell<usize>,
}

impl CudaBackend {
    /// Where the committed .ptx files live. QWEN_SM89_KERNELS overrides
    /// everything, which is how a regenerated kernel is tried without
    /// recompiling.
    pub fn kernel_dir() -> PathBuf {
        if let Ok(dir) = std::env::var("QWEN_SM89_KERNELS") {
            return PathBuf::from(dir);
        }
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            let mut at = exe.parent().map(Path::to_path_buf);
            while let Some(dir) = at {
                candidates.push(dir.join("kernels"));
                at = dir.parent().map(Path::to_path_buf);
            }
        }
        candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../kernels"));
        for candidate in candidates {
            if candidate.is_dir() {
                return candidate;
            }
        }
        PathBuf::from("kernels")
    }

    pub fn new() -> Result<CudaBackend, KernelError> {
        let ctx = CudaContext::new(0)
            .map_err(|e| KernelError::Backend(format!("cuda init on device 0: {e}")))?;
        let stream = ctx.default_stream();

        let dir = Self::kernel_dir();
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
            .map_err(|e| KernelError::Backend(format!("cannot read {}: {e}", dir.display())))?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().map(|x| x == "ptx").unwrap_or(false))
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(KernelError::Backend(format!(
                "no .ptx files in {}; run cargo xtask kernels or set QWEN_SM89_KERNELS",
                dir.display()
            )));
        }

        let mut modules = Vec::new();
        for file in &files {
            let text = std::fs::read_to_string(file)
                .map_err(|e| KernelError::Backend(format!("cannot read {}: {e}", file.display())))?;
            // cudarc 0.19 exposes PTX loading only through its nvrtc `Ptx`
            // type; `from_src` does not compile anything, it just carries the
            // text to cuModuleLoadData, so no nvrtc library is needed at
            // runtime.
            let module = ctx
                .load_module(Ptx::from_src(text))
                .map_err(|e| KernelError::Backend(format!("load {}: {e}", file.display())))?;
            modules.push(module);
        }

        let mut funcs: HashMap<String, CudaFunction> = HashMap::new();
        for name in KERNEL_NAMES {
            let mut loaded = false;
            for module in &modules {
                if let Ok(f) = module.load_function(name) {
                    funcs.insert((*name).to_string(), f);
                    loaded = true;
                    break;
                }
            }
            if !loaded {
                return Err(KernelError::Backend(format!(
                    "kernel {name} is not present in any .ptx under {}",
                    dir.display()
                )));
            }
        }

        Ok(CudaBackend {
            ctx,
            stream,
            modules,
            funcs,
            allocated: Cell::new(0),
        })
    }

    pub(crate) fn func(&self, name: &str) -> Result<&CudaFunction, KernelError> {
        self.funcs
            .get(name)
            .ok_or_else(|| KernelError::Backend(format!("kernel {name} is not loaded")))
    }

    pub fn device_bytes_allocated(&self) -> usize {
        self.allocated.get()
    }

    pub fn alloc_bytes(&self, bytes: usize) -> Result<CudaBuf, KernelError> {
        let data = self
            .stream
            .alloc_zeros::<u8>(bytes)
            .map_err(|e| KernelError::Backend(format!("alloc {bytes} device bytes: {e}")))?;
        self.allocated.set(self.allocated.get() + bytes);
        Ok(CudaBuf { data })
    }

    pub fn upload_bytes(&self, src: &[u8]) -> Result<CudaBuf, KernelError> {
        let data = self
            .stream
            .clone_htod(src)
            .map_err(|e| KernelError::Backend(format!("upload {} bytes: {e}", src.len())))?;
        self.allocated.set(self.allocated.get() + src.len());
        Ok(CudaBuf { data })
    }

    pub fn download_bytes(&self, src: &CudaBuf, dst: &mut [u8]) -> Result<(), KernelError> {
        let host = self
            .stream
            .clone_dtoh(&src.data)
            .map_err(|e| KernelError::Backend(format!("download: {e}")))?;
        if host.len() != dst.len() {
            return Err(KernelError::BadSize {
                name: "download",
                got: dst.len(),
                want: host.len(),
            });
        }
        dst.copy_from_slice(&host);
        Ok(())
    }

    pub fn sync_stream(&self) -> Result<(), KernelError> {
        self.stream
            .synchronize()
            .map_err(|e| KernelError::Backend(format!("stream synchronize: {e}")))
    }

    /// The M2 proof path. Kept as a permanent PTX-loading self-test.
    pub fn smoke_vecadd_scale(
        &self,
        input: &CudaBuf,
        output: &mut CudaBuf,
        n: usize,
        scale: f32,
        addend: f32,
    ) -> Result<(), KernelError> {
        let f = self.func("vecadd_scale")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let n_u32 = n as u32;
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&input.data);
        builder.arg(&mut output.data);
        builder.arg(&n_u32);
        builder.arg(&scale);
        builder.arg(&addend);
        // SAFETY: the kernel writes exactly n floats into output, and both
        // buffers hold at least n * 4 bytes.
        unsafe { builder.launch(cfg) }
            .map_err(|e| KernelError::Backend(format!("launch vecadd_scale: {e}")))?;
        self.sync_stream()
    }

    /// Device ordinal this backend opened. Useful in error messages.
    pub fn device_ordinal(&self) -> usize {
        let _ = &self.ctx;
        0
    }
}

/// The CUDA backend. Every operation is a launch of one of the committed
/// kernels, except `argmax`, which is done on the host because the engine
/// downloads the logits every step anyway.
impl Backend for CudaBackend {
    type Buf = CudaBuf;

    fn alloc(&self, bytes: usize) -> Result<CudaBuf, KernelError> {
        self.alloc_bytes(bytes)
    }

    fn upload(&self, dst: &mut CudaBuf, src: &[u8]) -> Result<(), KernelError> {
        if dst.data.len() != src.len() {
            return Err(KernelError::BadSize {
                name: "upload",
                got: src.len(),
                want: dst.data.len(),
            });
        }
        // cudarc has no in-place host-to-device copy, so the buffer is
        // replaced. The old allocation is freed when the field is
        // overwritten, so the VRAM tally must not count the copy.
        let fresh = self
            .stream
            .clone_htod(src)
            .map_err(|e| KernelError::Backend(format!("upload {} bytes: {e}", src.len())))?;
        dst.data = fresh;
        Ok(())
    }

    fn download(&self, src: &CudaBuf, dst: &mut [u8]) -> Result<(), KernelError> {
        self.download_bytes(src, dst)
    }

    fn gemv(
        &self,
        ty: GgmlType,
        w: &CudaBuf,
        rows: usize,
        cols: usize,
        x: &CudaBuf,
        y: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        let name = match ty {
            GgmlType::F32 => "gemv_f32",
            GgmlType::F16 => "gemv_f16",
            GgmlType::Q4K => "gemv_q4_k",
            GgmlType::Q6K => "gemv_q6_k",
            GgmlType::Iq4Xs => "gemv_iq4_xs",
        };
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        // The kernels read whole ggml blocks, so a column count that is not a
        // multiple of the block size is refused rather than truncated.
        let row_bytes = quant::byte_len(ty.id(), cols as u64)?;
        if w.data.len() < rows * row_bytes {
            return Err(KernelError::BadSize {
                name: "gemv weight",
                got: w.data.len(),
                want: rows * row_bytes,
            });
        }
        if x.data.len() < cols * 4 {
            return Err(KernelError::BadSize {
                name: "gemv x",
                got: x.data.len(),
                want: cols * 4,
            });
        }
        if y.data.len() < rows * 4 {
            return Err(KernelError::BadSize {
                name: "gemv y",
                got: y.data.len(),
                want: rows * 4,
            });
        }

        let f = self.func(name)?;
        let cfg = LaunchConfig::for_num_elems(rows as u32);
        // The builder keeps a pointer to each argument, so the scalars must
        // live until the launch.
        let rows_u32 = rows as u32;
        let cols_u32 = cols as u32;
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&w.data);
        builder.arg(&x.data);
        builder.arg(&mut y.data);
        builder.arg(&rows_u32);
        builder.arg(&cols_u32);
        // SAFETY: w holds rows * byte_len(ty, cols) bytes, x holds cols floats
        // and y holds rows floats; the kernel reads and writes exactly those.
        // `launch` hands back the optional event pair, which slice 1 ignores.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!("launch {name} rows={rows} cols={cols}: {e}"))
        })
    }

    fn argmax(&self, x: &CudaBuf, len: usize) -> Result<u32, KernelError> {
        if x.data.len() < len * 4 {
            return Err(KernelError::BadSize {
                name: "argmax x",
                got: x.data.len(),
                want: len * 4,
            });
        }
        // Host side on purpose: the engine downloads the logits every step
        // anyway, so a device reduction would save nothing in slice 1.
        let mut raw = vec![0u8; x.data.len()];
        self.download_bytes(x, &mut raw)?;
        let mut best = 0usize;
        for i in 1..len {
            let at = i * 4;
            let v = f32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]);
            let b = best * 4;
            let bv = f32::from_le_bytes([raw[b], raw[b + 1], raw[b + 2], raw[b + 3]]);
            if v > bv {
                best = i;
            }
        }
        Ok(best as u32)
    }

    fn sync(&self) -> Result<(), KernelError> {
        self.sync_stream()
    }

    fn gather_row(
        &self,
        _ty: GgmlType,
        _table: &CudaBuf,
        _rows: usize,
        _cols: usize,
        _row: usize,
        _out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        Err(KernelError::Backend("gather_row arrives in Task 14".into()))
    }

    fn rmsnorm(
        &self,
        _x: &CudaBuf,
        _weight: &CudaBuf,
        _len: usize,
        _eps: f32,
        _out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        Err(KernelError::Backend("rmsnorm arrives in Task 14".into()))
    }

    fn rmsnorm_heads(
        &self,
        _x: &mut CudaBuf,
        _weight: &CudaBuf,
        _heads: usize,
        _head_dim: usize,
        _eps: f32,
    ) -> Result<(), KernelError> {
        Err(KernelError::Backend(
            "rmsnorm_heads arrives in Task 14".into(),
        ))
    }

    fn rope_neox(
        &self,
        _x: &mut CudaBuf,
        _heads: usize,
        _head_dim: usize,
        _rope_dim: usize,
        _pos: usize,
        _base: f32,
    ) -> Result<(), KernelError> {
        Err(KernelError::Backend("rope_neox arrives in Task 14".into()))
    }

    fn attention_decode(
        &self,
        _q: &CudaBuf,
        _k: &CudaBuf,
        _v: &CudaBuf,
        _kv_dtype: KvDType,
        _q_heads: usize,
        _kv_heads: usize,
        _head_dim: usize,
        _pos: usize,
        _out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        Err(KernelError::Backend(
            "attention_decode arrives in Task 14".into(),
        ))
    }

    fn softmax_inplace(&self, _x: &mut CudaBuf, _len: usize) -> Result<(), KernelError> {
        Err(KernelError::Backend(
            "softmax_inplace arrives in Task 14".into(),
        ))
    }

    fn silu_mul(
        &self,
        _gate: &CudaBuf,
        _up: &CudaBuf,
        _len: usize,
        _out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        Err(KernelError::Backend("silu_mul arrives in Task 14".into()))
    }

    fn add(
        &self,
        _a: &CudaBuf,
        _b: &CudaBuf,
        _len: usize,
        _out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        Err(KernelError::Backend("add arrives in Task 14".into()))
    }

    fn kv_write(
        &self,
        _k_cache: &mut CudaBuf,
        _v_cache: &mut CudaBuf,
        _k: &CudaBuf,
        _v: &CudaBuf,
        _kv_heads: usize,
        _key_length: usize,
        _value_length: usize,
        _pos: usize,
    ) -> Result<(), KernelError> {
        Err(KernelError::Backend("kv_write arrives in Task 14".into()))
    }
}
