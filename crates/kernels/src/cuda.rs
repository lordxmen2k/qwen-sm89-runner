use std::cell::Cell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;

use crate::KernelError;

/// Every kernel this backend can launch. The list grows as kernels are added;
/// a name that is missing from the loaded PTX is a startup error, not a
/// mid-decode surprise.
const KERNEL_NAMES: &[&str] = &["vecadd_scale"];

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
