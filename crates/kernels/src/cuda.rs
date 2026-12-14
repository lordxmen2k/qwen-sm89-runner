use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use cudarc::driver::{
    sys, CudaContext, CudaFunction, CudaGraph, CudaModule, CudaSlice, CudaStream, LaunchConfig,
    PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use quant::GgmlType;

use crate::{
    download_site, gemm_gather_layout, gemm_layout, gemv_at_layout, upload_site,
    weighted_sum_rows_layout, Backend, BackendStats, DownloadSite, KernelError, KvDType,
    RopeParams, UploadSite, GEMM_MAX_BATCH, UNLABELLED_SITE,
};

/// Every kernel this backend can launch. The list grows as kernels are added;
/// a name that is missing from the loaded PTX is a startup error, not a
/// mid-decode surprise.
const KERNEL_NAMES: &[&str] = &[
    "vecadd_scale",
    "gemv_f32",
    "gemv_f16",
    "gemv_bf16",
    "gemv_q4_0",
    "gemv_q4_1",
    "gemv_q5_0",
    "gemv_q5_1",
    "gemv_q8_0",
    "gemv_q2_k",
    "gemv_q3_k",
    "gemv_q4_k",
    "gemv_q5_k",
    "gemv_q6_k",
    "gemv_iq4_nl",
    "gemv_iq4_xs",
    "gemv_iq3_xxs",
    "gemv_iq3_s",
    "gemv_q6_k_wide",
    "gemv_q5_k_wide",
    "gemv_gather_f32",
    "gemv_gather_f16",
    "gemv_gather_bf16",
    "gemv_gather_q4_0",
    "gemv_gather_q4_1",
    "gemv_gather_q5_0",
    "gemv_gather_q5_1",
    "gemv_gather_q8_0",
    "gemv_gather_q2_k",
    "gemv_gather_q3_k",
    "gemv_gather_q4_k",
    "gemv_gather_q5_k",
    "gemv_gather_q6_k",
    "gemv_gather_iq4_nl",
    "gemv_gather_iq4_xs",
    "gemv_gather_iq3_xxs",
    "gemv_gather_iq3_s",
    "gemm_f32",
    "gemm_f16",
    "gemm_bf16",
    "gemm_q4_0",
    "gemm_q4_1",
    "gemm_q5_0",
    "gemm_q5_1",
    "gemm_q8_0",
    "gemm_q2_k",
    "gemm_q3_k",
    "gemm_q4_k",
    "gemm_q5_k",
    "gemm_q6_k",
    "gemm_iq4_nl",
    "gemm_iq4_xs",
    "gemm_iq3_xxs",
    "gemm_iq3_s",
    "gemm_gather_f32",
    "gemm_gather_f16",
    "gemm_gather_bf16",
    "gemm_gather_q4_0",
    "gemm_gather_q4_1",
    "gemm_gather_q5_0",
    "gemm_gather_q5_1",
    "gemm_gather_q8_0",
    "gemm_gather_q2_k",
    "gemm_gather_q3_k",
    "gemm_gather_q4_k",
    "gemm_gather_q4_k_rows",
    "gemm_gather_q5_k",
    "gemm_gather_q6_k",
    "gemm_gather_iq4_nl",
    "gemm_gather_iq4_xs",
    "gemm_gather_iq4_xs_rows",
    "gemm_gather_iq3_xxs",
    "gemm_gather_iq3_s",
    "gather_f32",
    "gather_f16",
    "gather_bf16",
    "gather_q4_0",
    "gather_q4_1",
    "gather_q5_0",
    "gather_q5_1",
    "gather_q8_0",
    "gather_q2_k",
    "gather_q3_k",
    "gather_q4_k",
    "gather_q5_k",
    "gather_q6_k",
    "gather_iq4_nl",
    "gather_iq4_xs",
    "gather_iq3_xxs",
    "gather_iq3_s",
    "rmsnorm",
    "rmsnorm_heads",
    "rope_norm",
    "rope_neox",
    "attention_decode_f16",
    "softmax_inplace",
    "silu_mul",
    "add",
    "axpy",
    "weighted_sum",
    "kv_write_f16",
    // The operations a qwen4exp block needs.
    "rmsnorm_grouped",
    "sigmoid_mul",
    "silu",
    "mix_split_silu",
    "mix_gate_mean",
    "gdn_split_silu",
    "rmsnorm_heads_scaled",
    "sigmoid_mul_offset",
    "sigmoid",
    "stream_mean",
    "stream_axpy",
    "copy_range",
    "conv1d_depthwise",
    "gdn_delta_rule",
    "rope_imrope",
    "rope_imrope_rows",
    "indexer_score",
    "indexer_score_masked",
    "indexer_score_rows",
    "split_q_gate",
    "split_q_gate_rows",
    "gdn_gate_beta",
    "sigmoid_scale",
    "sigmoid_scale_rows",
    "weighted_sum_rows",
    "stream_axpy_rows",
    "attention_cells_f32",
    "attention_cells_f32_rows",
    "rmsnorm_grouped_rows",
    "mix_split_silu_rows",
    "mix_gate_mean_rows",
    // The gated delta net over a window of tokens.
    "gdn_gate_beta_rows",
    "conv1d_depthwise_rows",
    "gdn_split_silu_rows",
    "rmsnorm_heads_scaled_rows",
    "rmsnorm_heads_rows",
    "sigmoid_mul_offset_rows",
    "gdn_delta_rule_rows",
];

/// Block size for every kernel that uses a shared-memory tree reduction.
/// It must be a power of two.
const REDUCE_BLOCK: u32 = 256;

/// The most dynamic shared memory a block may ask for without an opt-in.
/// 48 KB is the limit on sm_89, and it caps the attention context.
const MAX_SHARED_BYTES: usize = 48 * 1024;

/// The threads that share one row of the state in the gated delta rule.
///
/// A row owned by one thread leaves the card with `v_heads * head_dim` threads,
/// which for the 35B is 128 blocks of 32: about 4% of what it can hold. It has
/// to be a power of two no larger than a warp, and `kernels/qwen4exp.cu` says
/// what it buys and what it costs.
///
/// A whole warp a row was measured in the engine, at 256 and at 512 tokens,
/// against every smaller split and against the one-thread-a-row it replaced:
///
/// | tokens | 1 (before) | 2 | 4 | 8 | 16 | 32 |
/// |---|---|---|---|---|---|---|
/// | 256 | 178.7 / 179.5 | 178.7 / 179.2 | 176.9 / 178.2 | 192.5 / 193.0 | 198.2 / 201.3 | 200.1 / 202.3 |
/// | 512 | 168.5 / 168.0 | | | | 186.8 / 186.5 | 188.8 / 189.5 |
///
/// Sixteen is within a percent and a half of thirty-two and would leave a block
/// of 512 threads, which is the only reason to prefer it; nothing else in the
/// sweep separates them, and thirty-two won all six pairings.
const GDN_SPLIT: u32 = 32;

/// The split a launch may ask for, or the reason it may not.
fn checked_gdn_split(block: u32) -> Result<u32, KernelError> {
    let split = GDN_SPLIT;
    if !split.is_power_of_two() || split > 32 || block % split != 0 {
        return Err(KernelError::Backend(format!(
            "gdn_delta_rule: {split} threads a row is not a power of two that divides a block of \
             {block}"
        )));
    }
    Ok(split)
}

/// Multiply a list of counts into a byte count. A size that cannot even be
/// computed is a caller error, so it is reported instead of overflowing.
fn byte_count(counts: &[usize], what: &str) -> Result<usize, KernelError> {
    let mut total: usize = 1;
    for c in counts {
        total = total.checked_mul(*c).ok_or_else(|| {
            KernelError::Backend(format!("{what}: the size does not fit in a usize"))
        })?;
    }
    Ok(total)
}

/// Refuse a buffer that is too small for the kernel that would read it.
fn need(buf: &CudaBuf, name: &'static str, want: usize) -> Result<(), KernelError> {
    if buf.data.len() < want {
        Err(KernelError::BadSize {
            name,
            got: buf.data.len(),
            want,
        })
    } else {
        Ok(())
    }
}

/// A count that has to fit in a kernel argument. A count that does not fit
/// would be truncated silently, so it is refused instead.
fn as_u32(count: usize, what: &str) -> Result<u32, KernelError> {
    u32::try_from(count)
        .map_err(|_| KernelError::Backend(format!("{what}: {count} does not fit in a u32")))
}

/// Whether a copy of `len` elements has to go through a snapshot to keep the
/// semantics of the host reference.
///
/// A device copy reads and writes in one kernel, so a range that overlaps
/// itself would read what another thread has already written. Two ranges in
/// different allocations can never alias, and two ranges of one allocation that
/// do not overlap cannot either, so only a copy inside one allocation whose
/// ranges overlap needs the snapshot — and pays a second launch for it.
fn needs_snapshot(
    src_allocation: u64,
    src_start: usize,
    dst_allocation: u64,
    dst_start: usize,
    len: usize,
) -> bool {
    if src_allocation != dst_allocation || len == 0 {
        return false;
    }
    let src_end = src_start.saturating_add(len);
    let dst_end = dst_start.saturating_add(len);
    src_start < dst_end && dst_start < src_end
}

/// A device buffer addressed in bytes. f32 arrays are len * 4 little-endian
/// bytes, quantized weights are raw block bytes, the KV cache is f16 bytes —
/// the same convention as CpuBuf, so upload and download are symmetric and no
/// unsafe casts are needed on either side.
///
/// The buffer owns its share of the backend's device byte counter: the bytes
/// go back to the counter when the buffer is dropped, so the number the
/// product prints is what the process actually holds.
pub struct CudaBuf {
    pub(crate) data: CudaSlice<u8>,
    /// The bytes this buffer holds on the device.
    bytes: usize,
    /// The backend's device byte counter.
    counter: Arc<AtomicUsize>,
    /// Which allocation this buffer owns. Two buffers with the same number are
    /// the same device memory, and two buffers with different numbers never
    /// are: a number is never handed out twice.
    allocation: u64,
}

impl CudaBuf {
    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.len() == 0
    }
}

impl Drop for CudaBuf {
    fn drop(&mut self) {
        // The device memory is freed when the fields are dropped, just after
        // this runs, so the counter and the allocator agree to within the
        // length of one buffer.
        self.counter.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

pub struct CudaBackend {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    #[allow(dead_code)]
    modules: Vec<Arc<CudaModule>>,
    funcs: HashMap<String, CudaFunction>,
    /// The device bytes this backend holds right now. Every `CudaBuf` holds a
    /// handle on it, so a buffer that is dropped takes its bytes back out.
    allocated: Arc<AtomicUsize>,
    /// The buffer the offsets of a gather are copied into, kept between calls.
    gather_scratch: Mutex<Option<CudaBuf>>,
    /// The buffer the offsets, the group starts and the tokens of a gathered
    /// batched product are copied into, kept between calls.
    gather_batch_scratch: Mutex<Option<CudaBuf>>,
    /// The buffer the visibility mask of the indexer is copied into, one byte
    /// per pool, kept between calls.
    mask_scratch: Mutex<Option<CudaBuf>>,
    /// The buffer a range copy is snapshotted into, kept between calls.
    copy_scratch: Mutex<Option<CudaBuf>>,
    /// The buffer the cells of a sparse attention are copied into and the
    /// buffer its scores are kept in, kept between calls.
    attention_scratch: Mutex<Option<(CudaBuf, CudaBuf)>>,
    /// The buffer the cells of a window of tokens are copied into and the
    /// buffer that says where the list of each token starts, kept between
    /// calls.
    attention_rows_scratch: Mutex<Option<(CudaBuf, CudaBuf)>>,
    /// The number handed to the next allocation, so that no two buffers ever
    /// carry the same one.
    next_allocation: AtomicU64,
    /// What this backend measured. The counters are taken, never estimated,
    /// and a reader who wants a measurement of one run calls
    /// [`Backend::reset_stats`] before it.
    stats: Mutex<Measurement>,
    /// What this backend recorded, by the slot it was recorded under.
    graphs: Mutex<HashMap<u32, GraphCell>>,
}

/// A recorded graph, kept behind a lock so a backend can hand it out behind
/// `&self`.
///
/// SAFETY: a graph is not thread safe, and this wrapper only ever moves one to
/// another thread under the lock of the map it sits in, so no two threads
/// touch a graph at a time. The backend owns one stream and records on it.
struct GraphCell(CudaGraph);

unsafe impl Send for GraphCell {}

/// What a backend measured: the counters, the launches by kernel name, and the
/// downloads by the site that made them.
///
/// All three are taken under one lock, so a reader never sees a launch counted
/// in one of them and missing from the other.
#[derive(Default)]
struct Measurement {
    /// The counters a reader asks for.
    stats: BackendStats,
    /// How many times each kernel was launched, under the name it was launched
    /// with.
    launches_by_name: BTreeMap<String, u64>,
    /// What the device-to-host copies cost, under the name of the site that
    /// made them.
    downloads_by_site: BTreeMap<&'static str, SiteCount>,
    /// What the host-to-device copies cost, under the name of the site that
    /// made them.
    uploads_by_site: BTreeMap<&'static str, SiteCount>,
}

/// What the downloads of one site cost.
#[derive(Default)]
struct SiteCount {
    calls: u64,
    bytes: u64,
    nanos: u64,
}

impl Measurement {
    /// Counts one launch of the kernel called `name`.
    ///
    /// The name is looked up before it is owned, so a kernel that has been
    /// launched once costs no allocation on the launches after it.
    fn count_launch(&mut self, name: &str) {
        self.stats.launches += 1;
        if let Some(count) = self.launches_by_name.get_mut(name) {
            *count += 1;
        } else {
            self.launches_by_name.insert(name.to_string(), 1);
        }
    }

    /// Counts one download of `bytes` bytes that took `nanos`, under the site
    /// the thread is inside.
    ///
    /// The site is read once here, so a download is counted under one name and
    /// the counts of the sites add up to the counters of the backend.
    fn count_download(&mut self, bytes: u64, nanos: u64) {
        let site = download_site().unwrap_or(UNLABELLED_SITE);
        let count = self.downloads_by_site.entry(site).or_default();
        count.calls += 1;
        count.bytes += bytes;
        count.nanos += nanos;
    }

    /// Counts one upload of `bytes` bytes that took `nanos`, under the site the
    /// thread is inside.
    ///
    /// The site is read once here, so an upload is counted under one name and
    /// the counts of the sites add up to the counters of the backend.
    fn count_upload(&mut self, bytes: u64, nanos: u64) {
        let site = upload_site().unwrap_or(UNLABELLED_SITE);
        let count = self.uploads_by_site.entry(site).or_default();
        count.calls += 1;
        count.bytes += bytes;
        count.nanos += nanos;
    }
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
        // A stream of its own, and not the default one: the legacy default
        // stream cannot be captured, so a backend that runs on it can never
        // record what it does. A stream of its own also turns on the event
        // tracking that keeps slices safe across streams, which this backend
        // does not need and which a capture cannot contain.
        //
        // SAFETY: every buffer this backend allocates is allocated on, written
        // on and read on the one stream below, and no other stream exists, so
        // there is no cross-stream use for an event to order.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx
            .new_stream()
            .map_err(|e| KernelError::Backend(format!("a stream of its own: {e}")))?;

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
            let text = std::fs::read_to_string(file).map_err(|e| {
                KernelError::Backend(format!("cannot read {}: {e}", file.display()))
            })?;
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
            allocated: Arc::new(AtomicUsize::new(0)),
            gather_scratch: Mutex::new(None),
            gather_batch_scratch: Mutex::new(None),
            mask_scratch: Mutex::new(None),
            copy_scratch: Mutex::new(None),
            attention_scratch: Mutex::new(None),
            attention_rows_scratch: Mutex::new(None),
            next_allocation: AtomicU64::new(0),
            stats: Mutex::new(Measurement::default()),
            graphs: Mutex::new(HashMap::new()),
        })
    }

    /// The number of the next allocation, which no other buffer carries.
    fn next_allocation(&self) -> u64 {
        self.next_allocation.fetch_add(1, Ordering::Relaxed)
    }

    /// Adds to the measurement.
    fn measure(&self, add: impl FnOnce(&mut Measurement)) {
        if let Ok(mut measurement) = self.stats.lock() {
            add(&mut measurement);
        }
    }

    pub(crate) fn func(&self, name: &str) -> Result<&CudaFunction, KernelError> {
        // Every launch path asks for its kernel here, so counting here counts
        // the launches of the whole backend, and the name says which kernel
        // they were spent on.
        self.measure(|measurement| measurement.count_launch(name));
        self.funcs
            .get(name)
            .ok_or_else(|| KernelError::Backend(format!("kernel {name} is not loaded")))
    }

    pub fn device_bytes_allocated(&self) -> usize {
        self.allocated.load(Ordering::Relaxed)
    }

    pub fn alloc_bytes(&self, bytes: usize) -> Result<CudaBuf, KernelError> {
        let data = self
            .stream
            .alloc_zeros::<u8>(bytes)
            .map_err(|e| KernelError::Backend(format!("alloc {bytes} device bytes: {e}")))?;
        self.allocated.fetch_add(bytes, Ordering::Relaxed);
        Ok(CudaBuf {
            data,
            bytes,
            counter: Arc::clone(&self.allocated),
            allocation: self.next_allocation(),
        })
    }

    pub fn upload_bytes(&self, src: &[u8]) -> Result<CudaBuf, KernelError> {
        let started = Instant::now();
        let data = self
            .stream
            .clone_htod(src)
            .map_err(|e| KernelError::Backend(format!("upload {} bytes: {e}", src.len())))?;
        self.measure(|measurement| {
            measurement.stats.upload_bytes += src.len() as u64;
            measurement.stats.upload_nanos += started.elapsed().as_nanos() as u64;
        });
        self.allocated.fetch_add(src.len(), Ordering::Relaxed);
        Ok(CudaBuf {
            data,
            bytes: src.len(),
            counter: Arc::clone(&self.allocated),
            allocation: self.next_allocation(),
        })
    }

    pub fn download_bytes(&self, src: &CudaBuf, dst: &mut [u8]) -> Result<(), KernelError> {
        let started = Instant::now();
        let host = self
            .stream
            .clone_dtoh(&src.data)
            .map_err(|e| KernelError::Backend(format!("download: {e}")))?;
        self.measure(|measurement| {
            // The two counters are given the same bytes and the same time, so
            // the sites add up to the counters of the backend exactly.
            let bytes = host.len() as u64;
            let nanos = started.elapsed().as_nanos() as u64;
            measurement.stats.download_bytes += bytes;
            measurement.stats.download_nanos += nanos;
            measurement.count_download(bytes, nanos);
        });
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
        let started = Instant::now();
        let outcome = self
            .stream
            .synchronize()
            .map_err(|e| KernelError::Backend(format!("stream synchronize: {e}")));
        self.measure(|measurement| {
            measurement.stats.syncs += 1;
            measurement.stats.sync_nanos += started.elapsed().as_nanos() as u64;
        });
        outcome
    }

    /// Starts recording what this stream is asked to do, instead of doing it.
    ///
    /// Nothing runs while the stream is capturing: a launch is recorded, and
    /// anything that would wait for the device or ask it for memory is an
    /// error. So a capture holds kernels, and copies into buffers that already
    /// exist, and nothing else.
    pub fn begin_capture(&self) -> Result<(), KernelError> {
        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| KernelError::Backend(format!("begin capture: {e}")))
    }

    /// Ends the recording and instantiates what was recorded, so it can be
    /// replayed with one launch.
    pub fn end_capture(&self) -> Result<CudaGraph, KernelError> {
        self.stream
            .end_capture(sys::CUgraphInstantiate_flags(0))
            .map_err(|e| KernelError::Backend(format!("end capture: {e}")))?
            .ok_or_else(|| KernelError::Backend("the capture recorded nothing".into()))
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
        let cfg = LaunchConfig::for_num_elems(as_u32(n, "kv thread count")?);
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

    /// `out[i] = in[i] * scale + addend`, the committed `vecadd_scale` kernel.
    /// The kernel reads an element before it writes it, so `out` may be the
    /// same buffer as `in`.
    fn launch_vecadd_scale(
        &self,
        input: &CudaBuf,
        out: &mut CudaBuf,
        n: usize,
        scale: f32,
        addend: f32,
    ) -> Result<(), KernelError> {
        let f = self.func("vecadd_scale")?;
        let n_u32 = as_u32(n, "vecadd_scale length")?;
        let cfg = LaunchConfig::for_num_elems(n_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&input.data);
        builder.arg(&mut out.data);
        builder.arg(&n_u32);
        builder.arg(&scale);
        builder.arg(&addend);
        // SAFETY: the kernel writes exactly n floats into out, and out holds
        // at least n * 4 bytes.
        unsafe { builder.launch(cfg) }
            .map(|_| ())
            .map_err(|e| KernelError::Backend(format!("launch vecadd_scale n={n}: {e}")))
    }

    /// Launch one of the two rotary kernels.
    ///
    /// The kernels pair the elements of a head the way the convention says and
    /// touch nothing else, so one launch path serves both: the only difference
    /// is the name of the kernel.
    fn rope_launch(&self, x: &mut CudaBuf, p: RopeParams, kernel: &str) -> Result<(), KernelError> {
        if !p.check()? {
            return Ok(());
        }
        need(x, "rope x", p.bytes()?)?;

        let f = self.func(kernel)?;
        let threads = p.pairs()?;
        let cfg = LaunchConfig::for_num_elems(as_u32(threads, "rope thread count")?);
        // The builder keeps a pointer to each argument, so the scalars must
        // live until the launch.
        let heads_u32 = as_u32(p.heads, "head count")?;
        let head_dim_u32 = as_u32(p.head_dim, "head dimension")?;
        let rope_dim_u32 = as_u32(p.rope_dim, "rope dimension")?;
        let pos_u32 = as_u32(p.pos, "position")?;
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&mut x.data);
        builder.arg(&heads_u32);
        builder.arg(&head_dim_u32);
        builder.arg(&rope_dim_u32);
        builder.arg(&pos_u32);
        builder.arg(&p.base);
        builder.arg(&p.freq_scale);
        builder.arg(&p.mscale);
        // SAFETY: the kernel touches only the first rope_dim elements of each
        // of the heads heads, all inside x.
        unsafe { builder.launch(cfg) }
            .map(|_| ())
            .map_err(|e| KernelError::Backend(format!("launch {kernel} pos={}: {e}", p.pos)))
    }
}

/// Threads of one GEMV block. Eight warps, so a block covers eight rows.
const GEMV_THREADS: u32 = 256;

/// The widest row a wide GEMV kernel takes: the activation is staged in shared
/// memory, and a block that holds more than 16 KiB of it leaves too few blocks
/// resident on a streaming multiprocessor to hide the latency of the weights.
const GEMV_WIDE_MAX_COLS: usize = 4096;

/// The wide kernel of a GEMV, when there is one for the type and the row fits.
///
/// A wide kernel reads the eight elements a lane owns of a 256-element block
/// with one 64-bit load instead of eight, and takes the activation from shared
/// memory instead of global memory. It answers exactly what the generic kernel
/// answers, so this only decides which of the two the host launches: `None`
/// means the generic kernel of the type, which reads any shape.
pub fn gemv_wide_kernel(ty: GgmlType, cols: usize) -> Option<&'static str> {
    // The kernels give eight elements of a whole 256-element block to a lane,
    // so a column count that is not a whole number of blocks is not theirs.
    if cols == 0 || !cols.is_multiple_of(256) || cols > GEMV_WIDE_MAX_COLS {
        return None;
    }
    match ty {
        GgmlType::Q6K => Some("gemv_q6_k_wide"),
        GgmlType::Q5K => Some("gemv_q5_k_wide"),
        _ => None,
    }
}

/// The launch of a GEMV of `rows` rows.
///
/// The kernels give one warp to each row, so a block of [`GEMV_THREADS`]
/// threads covers `GEMV_THREADS / 32` rows and the grid covers the rest. A
/// launch that is wider than the rows wastes warps that return at once, which
/// costs nothing but the threads: the number of warps a launch runs is the
/// number of rows whatever the block holds them, so a narrower block buys a
/// card nothing.
fn gemv_launch_config(rows: u32) -> LaunchConfig {
    let rows_per_block = GEMV_THREADS / 32;
    let blocks = rows.div_ceil(rows_per_block).max(1);
    LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (GEMV_THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// The launch of a batched product of `rows` rows.
///
/// The kernel gives one warp to each row, exactly as a GEMV does, so this is
/// the grid of [`gemv_launch_config`].
///
/// It used to take the rows a warp owns as well, and to ask a kernel that held
/// the paths of one, two and four rows behind a switch. The host always asked
/// for one, and ptxas gives a function the registers its widest path needs, so
/// the four-row path charged the one-row path for accumulators it never used:
/// 220 registers instead of 80 on q8_0, and 255 with 320 bytes of spill on
/// iq4_xs. Taking the paths out is worth 1.5x to 1.8x on the types this model
/// launches most and 2x to 3x on the unquantized ones; the table above
/// `BARRACUDA_GEMM_BODY` in `kernels/gemv.cu` has the per-type numbers, and the
/// note there says why the one-row kernel needed its loop unrolled to get them.
fn gemm_launch_config(rows: u32) -> LaunchConfig {
    gemv_launch_config(rows)
}

/// The launch of a wide GEMV: the same grid as the generic one, and shared
/// memory for the whole activation the block stages.
fn gemv_wide_launch_config(rows: u32, cols: u32) -> LaunchConfig {
    let rows_per_block = GEMV_THREADS / 32;
    let blocks = rows.div_ceil(rows_per_block).max(1);
    LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (GEMV_THREADS, 1, 1),
        shared_mem_bytes: cols * 4,
    }
}

/// The committed kernel that computes `y = W·x` for one weight type.
fn gemv_kernel(ty: GgmlType) -> &'static str {
    match ty {
        GgmlType::F32 => "gemv_f32",
        GgmlType::F16 => "gemv_f16",
        GgmlType::Bf16 => "gemv_bf16",
        GgmlType::Q4_0 => "gemv_q4_0",
        GgmlType::Q4_1 => "gemv_q4_1",
        GgmlType::Q5_0 => "gemv_q5_0",
        GgmlType::Q5_1 => "gemv_q5_1",
        GgmlType::Q8_0 => "gemv_q8_0",
        GgmlType::Q2K => "gemv_q2_k",
        GgmlType::Q3K => "gemv_q3_k",
        GgmlType::Q4K => "gemv_q4_k",
        GgmlType::Q5K => "gemv_q5_k",
        GgmlType::Q6K => "gemv_q6_k",
        GgmlType::Iq4Nl => "gemv_iq4_nl",
        GgmlType::Iq4Xs => "gemv_iq4_xs",
        GgmlType::Iq3Xxs => "gemv_iq3_xxs",
        GgmlType::Iq3S => "gemv_iq3_s",
    }
}

/// The committed kernel that computes the gathered form for one weight type.
fn gemv_gather_kernel(ty: GgmlType) -> &'static str {
    match ty {
        GgmlType::F32 => "gemv_gather_f32",
        GgmlType::F16 => "gemv_gather_f16",
        GgmlType::Bf16 => "gemv_gather_bf16",
        GgmlType::Q4_0 => "gemv_gather_q4_0",
        GgmlType::Q4_1 => "gemv_gather_q4_1",
        GgmlType::Q5_0 => "gemv_gather_q5_0",
        GgmlType::Q5_1 => "gemv_gather_q5_1",
        GgmlType::Q8_0 => "gemv_gather_q8_0",
        GgmlType::Q2K => "gemv_gather_q2_k",
        GgmlType::Q3K => "gemv_gather_q3_k",
        GgmlType::Q4K => "gemv_gather_q4_k",
        GgmlType::Q5K => "gemv_gather_q5_k",
        GgmlType::Q6K => "gemv_gather_q6_k",
        GgmlType::Iq4Nl => "gemv_gather_iq4_nl",
        GgmlType::Iq4Xs => "gemv_gather_iq4_xs",
        GgmlType::Iq3Xxs => "gemv_gather_iq3_xxs",
        GgmlType::Iq3S => "gemv_gather_iq3_s",
    }
}

/// The committed kernel that computes the batched form for one weight type.
fn gemm_kernel(ty: GgmlType) -> &'static str {
    match ty {
        GgmlType::F32 => "gemm_f32",
        GgmlType::F16 => "gemm_f16",
        GgmlType::Bf16 => "gemm_bf16",
        GgmlType::Q4_0 => "gemm_q4_0",
        GgmlType::Q4_1 => "gemm_q4_1",
        GgmlType::Q5_0 => "gemm_q5_0",
        GgmlType::Q5_1 => "gemm_q5_1",
        GgmlType::Q8_0 => "gemm_q8_0",
        GgmlType::Q2K => "gemm_q2_k",
        GgmlType::Q3K => "gemm_q3_k",
        GgmlType::Q4K => "gemm_q4_k",
        GgmlType::Q5K => "gemm_q5_k",
        GgmlType::Q6K => "gemm_q6_k",
        GgmlType::Iq4Nl => "gemm_iq4_nl",
        GgmlType::Iq4Xs => "gemm_iq4_xs",
        GgmlType::Iq3Xxs => "gemm_iq3_xxs",
        GgmlType::Iq3S => "gemm_iq3_s",
    }
}

/// The committed kernel that computes the gathered batched form for one weight
/// type and one row count, and how many rows of the matrix one of its warps
/// owns.
///
/// Two types have a wide form that gives a warp four rows and reads twenty
/// vectors a pass. It needs the row count to divide by four, because a warp
/// that owned a part of the last rows would have to carry a count through the
/// inner loop, and that was measured at 1.647 ms against 1.049 ms for the form
/// that does not: the guard costs more than the rows it saves. A row count that
/// does not divide reads the same weights with the kernel beside it.
fn gemm_gather_kernel(ty: GgmlType, rows: usize) -> (&'static str, u32) {
    let wide = rows % WIDE_GATHER_ROWS == 0;
    match ty {
        GgmlType::F32 => ("gemm_gather_f32", 1),
        GgmlType::F16 => ("gemm_gather_f16", 1),
        GgmlType::Bf16 => ("gemm_gather_bf16", 1),
        GgmlType::Q4_0 => ("gemm_gather_q4_0", 1),
        GgmlType::Q4_1 => ("gemm_gather_q4_1", 1),
        GgmlType::Q5_0 => ("gemm_gather_q5_0", 1),
        GgmlType::Q5_1 => ("gemm_gather_q5_1", 1),
        GgmlType::Q8_0 => ("gemm_gather_q8_0", 1),
        GgmlType::Q2K => ("gemm_gather_q2_k", 1),
        GgmlType::Q3K => ("gemm_gather_q3_k", 1),
        GgmlType::Q4K if wide => ("gemm_gather_q4_k", WIDE_GATHER_ROWS as u32),
        GgmlType::Q4K => ("gemm_gather_q4_k_rows", 1),
        GgmlType::Q5K => ("gemm_gather_q5_k", 1),
        GgmlType::Q6K => ("gemm_gather_q6_k", 1),
        GgmlType::Iq4Nl => ("gemm_gather_iq4_nl", 1),
        GgmlType::Iq4Xs if wide => ("gemm_gather_iq4_xs", WIDE_GATHER_ROWS as u32),
        GgmlType::Iq4Xs => ("gemm_gather_iq4_xs_rows", 1),
        GgmlType::Iq3Xxs => ("gemm_gather_iq3_xxs", 1),
        GgmlType::Iq3S => ("gemm_gather_iq3_s", 1),
    }
}

/// The rows a warp of the wide gathered kernel owns: the `RPW` of its
/// instantiation in `kernels/gemv.cu`.
const WIDE_GATHER_ROWS: usize = 2;

/// The vectors one pass of the gathered kernel carries for one weight type: the
/// `BATCH` of its instantiation in `kernels/gemv.cu`.
///
/// A reader who wants the bytes a gather streams needs this, because the kernel
/// reads a matrix once for every slice of this many tokens. A kernel that
/// changed it without this changing would make that count wrong and not the
/// answer, so the two are named in the same place.
pub fn gather_vectors_per_pass(ty: GgmlType) -> usize {
    match ty {
        GgmlType::Iq4Xs | GgmlType::Q4K => 24,
        _ => 8,
    }
}

/// The launch of a kernel that gives one thread to each of `len` elements.
fn elementwise_launch_config(len: u32) -> LaunchConfig {
    LaunchConfig::for_num_elems(len)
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
        // overwritten. The replacement holds exactly as many bytes as the
        // slice it replaces, so the device byte count does not move.
        let started = Instant::now();
        let fresh = self
            .stream
            .clone_htod(src)
            .map_err(|e| KernelError::Backend(format!("upload {} bytes: {e}", src.len())))?;
        self.measure(|measurement| {
            let nanos = started.elapsed().as_nanos() as u64;
            measurement.stats.upload_bytes += src.len() as u64;
            measurement.stats.upload_nanos += nanos;
            measurement.count_upload(src.len() as u64, nanos);
        });
        dst.data = fresh;
        dst.bytes = src.len();
        // The buffer owns a new allocation, so it carries a new number: no
        // other buffer can be mistaken for this one.
        dst.allocation = self.next_allocation();
        Ok(())
    }

    fn download(&self, src: &CudaBuf, dst: &mut [u8]) -> Result<(), KernelError> {
        self.download_bytes(src, dst)
    }

    fn upload_into(&self, dst: &mut CudaBuf, src: &[u8]) -> Result<(), KernelError> {
        if dst.data.len() != src.len() {
            return Err(KernelError::BadSize {
                name: "upload_into",
                got: src.len(),
                want: dst.data.len(),
            });
        }
        // The buffer keeps its allocation, so a launch that was recorded
        // against it still reads the memory it read when it was recorded.
        let started = Instant::now();
        self.stream
            .memcpy_htod(src, &mut dst.data)
            .map_err(|e| KernelError::Backend(format!("upload_into {} bytes: {e}", src.len())))?;
        self.measure(|measurement| {
            let nanos = started.elapsed().as_nanos() as u64;
            measurement.stats.upload_bytes += src.len() as u64;
            measurement.stats.upload_nanos += nanos;
            measurement.count_upload(src.len() as u64, nanos);
        });
        Ok(())
    }

    fn upload_at(&self, dst: &mut CudaBuf, offset: usize, src: &[u8]) -> Result<(), KernelError> {
        let len = dst.data.len();
        let end = offset.checked_add(src.len()).ok_or(KernelError::BadSize {
            name: "upload_at",
            got: src.len(),
            want: len,
        })?;
        if end > len {
            return Err(KernelError::BadSize {
                name: "upload_at",
                got: end,
                want: len,
            });
        }
        let mut view = dst
            .data
            .try_slice_mut(offset..end)
            .ok_or(KernelError::BadSize {
                name: "upload_at",
                got: end,
                want: len,
            })?;
        let started = Instant::now();
        self.stream.memcpy_htod(src, &mut view).map_err(|e| {
            KernelError::Backend(format!("upload {} bytes at {offset}: {e}", src.len()))
        })?;
        self.measure(|measurement| {
            let nanos = started.elapsed().as_nanos() as u64;
            measurement.stats.upload_bytes += src.len() as u64;
            measurement.stats.upload_nanos += nanos;
            measurement.count_upload(src.len() as u64, nanos);
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv_at(
        &self,
        ty: GgmlType,
        w: &CudaBuf,
        offset: usize,
        rows: usize,
        cols: usize,
        x: &CudaBuf,
        y: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        // A row short enough to stage takes the kernel that reads eight elements
        // of a block at a time; every other shape takes the generic one. Both
        // compute the same row.
        let wide = gemv_wide_kernel(ty, cols);
        let name = wide.unwrap_or_else(|| gemv_kernel(ty));
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let layout = gemv_at_layout(
            ty,
            w.data.len(),
            offset,
            rows,
            cols,
            x.data.len(),
            y.data.len(),
        )?;
        let end = offset + layout.need;

        // The weight block is a window into the tensor, not a copy of it: the
        // device view covers exactly the bytes the CPU reference slices on the
        // host, so both backends read the same bytes at the same offset.
        let view = w.data.try_slice(offset..end).ok_or_else(|| {
            KernelError::Backend(format!(
                "gemv_at: cannot build a view over bytes {offset}..{end} of a {}-byte weight buffer",
                w.data.len()
            ))
        })?;

        let f = self.func(name)?;
        let rows_u32 = as_u32(rows, "gemv rows")?;
        let cols_u32 = as_u32(cols, "gemv cols")?;
        let cfg = if wide.is_some() {
            gemv_wide_launch_config(rows_u32, cols_u32)
        } else {
            gemv_launch_config(rows_u32)
        };
        // The builder keeps a pointer to each argument, so the scalars must
        // live until the launch.
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&view);
        builder.arg(&x.data);
        builder.arg(&mut y.data);
        builder.arg(&rows_u32);
        builder.arg(&cols_u32);
        // SAFETY: the view covers rows * byte_len(ty, cols) bytes, x holds
        // cols floats and y holds rows floats; the kernel reads and writes
        // exactly those. `launch` hands back the optional event pair, which
        // slice 1 ignores.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch {name} rows={rows} cols={cols} offset={offset}: {e}"
            ))
        })
    }

    /// The gathered form: `count` matrices of `rows × cols` weights that live
    /// in one buffer at byte offsets of their own, each multiplied by its own
    /// vector, in one launch.
    #[allow(clippy::too_many_arguments)]
    fn gemv_gather(
        &self,
        ty: GgmlType,
        w: &CudaBuf,
        offsets: &[u64],
        rows: usize,
        cols: usize,
        count: usize,
        x_stride: usize,
        x: &CudaBuf,
        y: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        if count == 0 || rows == 0 || cols == 0 {
            return Ok(());
        }
        let name = gemv_gather_kernel(ty);
        let row_bytes = quant::byte_len(ty.id(), cols as u64)?;
        let matrix_bytes = rows
            .checked_mul(row_bytes)
            .ok_or_else(|| KernelError::Backend("gemv_gather: the matrix size overflows".into()))?;
        if offsets.len() < count {
            return Err(KernelError::BadSize {
                name: "gemv_gather offsets",
                got: offsets.len(),
                want: count,
            });
        }
        // Matrix `e` reads its vector from element `e * x_stride`, so the last
        // one reads up to `cols + (count - 1) * x_stride`.
        let x_want = cols
            .checked_add(
                (count - 1)
                    .checked_mul(x_stride)
                    .ok_or(KernelError::BadSize {
                        name: "gemv_gather x",
                        got: x.data.len(),
                        want: usize::MAX,
                    })?,
            )
            .ok_or(KernelError::BadSize {
                name: "gemv_gather x",
                got: x.data.len(),
                want: usize::MAX,
            })?;
        need(x, "gemv_gather x", x_want * 4)?;
        need(y, "gemv_gather y", count * rows * 4)?;

        // The offsets are host values, so a matrix that does not lie inside
        // the buffer is refused before the kernel is launched -- and no device
        // memory is read back to check it, which would cost a synchronisation
        // per projection.
        for offset in offsets.iter().take(count) {
            let offset = *offset as usize;
            let end = offset
                .checked_add(matrix_bytes)
                .ok_or(KernelError::BadSize {
                    name: "gemv_gather weights",
                    got: w.data.len(),
                    want: usize::MAX,
                })?;
            if end > w.data.len() {
                return Err(KernelError::BadSize {
                    name: "gemv_gather weights",
                    got: w.data.len(),
                    want: end,
                });
            }
            // A row has to start on a block boundary, or the kernel would
            // decode the wrong bytes.
            if offset % ty.type_size() != 0 {
                return Err(KernelError::Backend(format!(
                    "gemv_gather: the offset {offset} is not a multiple of the {} bytes of a {ty:?} block",
                    ty.type_size()
                )));
            }
        }

        // The offsets are a few dozen bytes, and the buffer they are copied
        // into is kept between calls: the device allocator is not asked for a
        // buffer three times a layer.
        let bytes = count * 8;
        let mut guard = self.gather_scratch.lock().map_err(|_| {
            KernelError::Backend("gemv_gather: the scratch lock is poisoned".into())
        })?;
        if guard.as_ref().is_none_or(|b| b.len() < bytes) {
            // An allocation made while the stream is recording becomes part of
            // the recording, and a recording that allocates replays once and
            // then fails. A caller that records a gather asks for the buffer
            // first, through `reserve_gather_offsets`.
            let status = self
                .stream
                .capture_status()
                .map_err(|e| KernelError::Backend(format!("gemv_gather: capture status: {e}")))?;
            if status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
                return Err(KernelError::Backend(format!(
                    "gemv_gather: the buffer for {count} offsets does not exist and cannot be \
                     allocated while the stream is recording; ask for it with \
                     reserve_gather_offsets before the recording starts"
                )));
            }
            *guard = Some(self.alloc_bytes(bytes)?);
        }
        let scratch = guard.as_mut().ok_or_else(|| {
            KernelError::Backend("gemv_gather: the scratch buffer is missing".into())
        })?;
        // The copy reads the memory of the caller's list, not a copy of it: a
        // sequence of launches that was recorded once reads these bytes again
        // when it replays, and the caller is the one that keeps them alive and
        // writes the offsets of the next token into them. A copy made here
        // would be released when this call returns, and the recording would
        // read memory that has been freed.
        //
        // SAFETY: the offsets are plain 64-bit integers, which have no padding
        // and no invalid bit patterns, so the `count * 8` bytes that follow the
        // first offset are exactly the bytes the kernel reads, in the order the
        // kernel reads them on a little-endian target; the slice is only read,
        // never written, and its length is the byte count of the `count`
        // offsets the kernel is given.
        let raw: &[u8] = unsafe { std::slice::from_raw_parts(offsets.as_ptr().cast(), bytes) };
        self.stream
            .memcpy_htod(raw, &mut scratch.data)
            .map_err(|e| KernelError::Backend(format!("gemv_gather offsets: {e}")))?;

        let f = self.func(name)?;
        let total_rows = as_u32(count * rows, "gemv_gather rows")?;
        let cfg = gemv_launch_config(total_rows);
        let rows_u32 = as_u32(rows, "gemv_gather rows")?;
        let cols_u32 = as_u32(cols, "gemv_gather cols")?;
        let count_u32 = as_u32(count, "gemv_gather count")?;
        let stride_u32 = as_u32(x_stride, "gemv_gather x_stride")?;
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&w.data);
        builder.arg(&scratch.data);
        builder.arg(&x.data);
        builder.arg(&mut y.data);
        builder.arg(&rows_u32);
        builder.arg(&cols_u32);
        builder.arg(&count_u32);
        builder.arg(&stride_u32);
        // SAFETY: the host checked that every matrix lies inside `w` on a
        // block boundary, that `x` holds `cols + (count - 1) * x_stride` floats
        // and that `y` holds `count * rows` floats; the kernel reads and writes
        // exactly those.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch {name} rows={rows} cols={cols} count={count} x_stride={x_stride}: {e}"
            ))
        })
    }

    /// `batch` vectors against the same weights in one pass over the weights.
    ///
    /// A launch computes at most [`GEMM_MAX_BATCH`] vectors, so a longer batch
    /// is split into several launches that read the same weights. The weights
    /// are therefore read `ceil(batch / GEMM_MAX_BATCH)` times, and each launch
    /// reads the slice of `x` and writes the slice of `y` that belong to it.
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        ty: GgmlType,
        w: &CudaBuf,
        rows: usize,
        cols: usize,
        batch: usize,
        x: &CudaBuf,
        y: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        if batch == 0 || rows == 0 || cols == 0 {
            return Ok(());
        }
        gemm_layout(
            ty,
            w.data.len(),
            rows,
            cols,
            batch,
            x.data.len(),
            y.data.len(),
        )?;

        let name = gemm_kernel(ty);
        let rows_u32 = as_u32(rows, "gemm rows")?;
        let cols_u32 = as_u32(cols, "gemm cols")?;
        let cfg = gemm_launch_config(rows_u32);
        let x_len = x.data.len();
        let y_len = y.data.len();
        let mut done = 0usize;
        while done < batch {
            let n = (batch - done).min(GEMM_MAX_BATCH);
            let x_start = done * cols * 4;
            let x_end = x_start + n * cols * 4;
            let y_start = done * rows * 4;
            let y_end = y_start + n * rows * 4;
            // The views are the windows of the batch this launch computes: the
            // kernel is handed a pointer and a count, so a chunk of a longer
            // batch is a window and not a copy.
            let x_view = x.data.try_slice(x_start..x_end).ok_or_else(|| {
                KernelError::Backend(format!(
                    "gemm: cannot build a view over bytes {x_start}..{x_end} of a {x_len}-byte activation buffer"
                ))
            })?;
            let mut y_view = y.data.try_slice_mut(y_start..y_end).ok_or_else(|| {
                KernelError::Backend(format!(
                    "gemm: cannot build a view over bytes {y_start}..{y_end} of a {y_len}-byte answer buffer"
                ))
            })?;

            let f = self.func(name)?;
            let n_u32 = as_u32(n, "gemm batch")?;
            let mut builder = self.stream.launch_builder(f);
            builder.arg(&w.data);
            builder.arg(&x_view);
            builder.arg(&mut y_view);
            builder.arg(&rows_u32);
            builder.arg(&cols_u32);
            builder.arg(&n_u32);
            // SAFETY: the host checked that `w` holds `rows * byte_len(ty, cols)`
            // bytes, that `x` holds `batch * cols` floats and that `y` holds
            // `batch * rows` floats; this launch reads and writes the `n * cols`
            // floats of `x` and the `n * rows` floats of `y` that its views
            // cover, and nothing else. A warp owns one row and returns when
            // that row is past `rows`, so no warp reads a row the weights do
            // not hold.
            unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
                KernelError::Backend(format!(
                    "launch {name} rows={rows} cols={cols} batch={n} at {done}: {e}"
                ))
            })?;
            done += n;
        }
        Ok(())
    }

    /// The gathered batched form: `count` matrices against the tokens routed
    /// to them, in one launch.
    ///
    /// The lists are copied into one buffer that is kept between calls, so the
    /// device allocator is not asked for memory three times a layer. An
    /// allocation made while the stream is recording becomes part of the
    /// recording, so a caller that records a gathered batched product asks for
    /// the buffer first, through [`Backend::reserve_gemm_gather`].
    #[allow(clippy::too_many_arguments)]
    fn gemm_gather(
        &self,
        ty: GgmlType,
        w: &CudaBuf,
        offsets: &[u64],
        rows: usize,
        cols: usize,
        count: usize,
        starts: &[u32],
        tokens: &[u32],
        x: &CudaBuf,
        y: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        self.gather_pairs(
            ty, w, offsets, rows, cols, count, starts, tokens, tokens, x, y,
        )
    }

    /// The same product with the row of the activation and the row of the
    /// answer named apart, in one launch over the same kernel.
    #[allow(clippy::too_many_arguments)]
    fn gemm_gather_pairs(
        &self,
        ty: GgmlType,
        w: &CudaBuf,
        offsets: &[u64],
        rows: usize,
        cols: usize,
        count: usize,
        starts: &[u32],
        x_rows: &[u32],
        y_rows: &[u32],
        x: &CudaBuf,
        y: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        self.gather_pairs(
            ty, w, offsets, rows, cols, count, starts, x_rows, y_rows, x, y,
        )
    }
    fn weighted_sum(
        &self,
        inputs: &CudaBuf,
        weights: &CudaBuf,
        len: usize,
        count: usize,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        if len == 0 {
            return Ok(());
        }
        need(inputs, "weighted_sum inputs", len * count * 4)?;
        need(weights, "weighted_sum weights", count * 4)?;
        need(out, "weighted_sum out", len * 4)?;

        let f = self.func("weighted_sum")?;
        let len_u32 = as_u32(len, "weighted_sum len")?;
        let count_u32 = as_u32(count, "weighted_sum count")?;
        let cfg = elementwise_launch_config(len_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&inputs.data);
        builder.arg(&weights.data);
        builder.arg(&mut out.data);
        builder.arg(&len_u32);
        builder.arg(&count_u32);
        // SAFETY: the host checked that the inputs hold `count * len` floats,
        // the weights `count` floats and the output `len` floats.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!("launch weighted_sum len={len} count={count}: {e}"))
        })
    }

    /// The sum of every row of a window in one launch: one thread per element
    /// of the answer, which walks the lists its row owns in the order of
    /// [`Self::weighted_sum`].
    #[allow(clippy::too_many_arguments)]
    fn weighted_sum_rows(
        &self,
        inputs: &CudaBuf,
        weights: &CudaBuf,
        first: &[u32],
        counts: &[u32],
        first_of: &mut CudaBuf,
        count_of: &mut CudaBuf,
        rows: usize,
        len: usize,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        if len == 0 || rows == 0 {
            return Ok(());
        }
        weighted_sum_rows_layout(
            inputs.data.len(),
            weights.data.len(),
            first,
            counts,
            rows,
            len,
            out.data.len(),
        )?;
        need(first_of, "weighted_sum_rows first_of", rows * 4)?;
        need(count_of, "weighted_sum_rows count_of", rows * 4)?;
        {
            let mut view = first_of
                .data
                .try_slice_mut(0..rows * 4)
                .ok_or_else(|| KernelError::Backend("weighted_sum_rows: no first window".into()))?;
            // SAFETY: `first` holds at least `rows` u32 values, which have no
            // padding and no invalid bit patterns, so these are exactly the
            // bytes the kernel reads on a little-endian target.
            let raw: &[u8] = unsafe { std::slice::from_raw_parts(first.as_ptr().cast(), rows * 4) };
            self.stream
                .memcpy_htod(raw, &mut view)
                .map_err(|e| KernelError::Backend(format!("weighted_sum_rows first: {e}")))?;
        }
        {
            let mut view = count_of
                .data
                .try_slice_mut(0..rows * 4)
                .ok_or_else(|| KernelError::Backend("weighted_sum_rows: no count window".into()))?;
            // SAFETY: as above, for `counts`.
            let raw: &[u8] =
                unsafe { std::slice::from_raw_parts(counts.as_ptr().cast(), rows * 4) };
            self.stream
                .memcpy_htod(raw, &mut view)
                .map_err(|e| KernelError::Backend(format!("weighted_sum_rows counts: {e}")))?;
        }

        let f = self.func("weighted_sum_rows")?;
        let rows_u32 = as_u32(rows, "weighted_sum_rows rows")?;
        let len_u32 = as_u32(len, "weighted_sum_rows len")?;
        let total = as_u32(rows * len, "weighted_sum_rows elements")?;
        let cfg = elementwise_launch_config(total);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&inputs.data);
        builder.arg(&weights.data);
        builder.arg(&first_of.data);
        builder.arg(&count_of.data);
        builder.arg(&mut out.data);
        builder.arg(&rows_u32);
        builder.arg(&len_u32);
        // SAFETY: the host checked that every list a row owns lies inside the
        // inputs and the weights, that the two lists hold `rows` elements each
        // and that the answer holds `rows * len` floats; a thread reads the
        // lists of its own row and writes the element of its own row that no
        // other thread writes.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch weighted_sum_rows rows={rows} len={len}: {e}"
            ))
        })
    }

    /// `y[i] += alpha * x[i]`, the committed `axpy` kernel: one launch, and
    /// `y` is read and written by the same thread, so no scratch buffer is
    /// needed and nothing is left over for the next call.
    fn axpy(
        &self,
        alpha: f32,
        x: &CudaBuf,
        y: &mut CudaBuf,
        len: usize,
    ) -> Result<(), KernelError> {
        if len == 0 {
            return Ok(());
        }
        let bytes = byte_count(&[len, 4], "axpy")?;
        need(x, "axpy x", bytes)?;
        need(y, "axpy y", bytes)?;

        let f = self.func("axpy")?;
        let len_u32 = as_u32(len, "axpy len")?;
        let cfg = elementwise_launch_config(len_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&x.data);
        builder.arg(&mut y.data);
        builder.arg(&len_u32);
        builder.arg(&alpha);
        // SAFETY: both buffers hold at least `len` floats and the kernel reads
        // and writes exactly those.
        unsafe { builder.launch(cfg) }
            .map(|_| ())
            .map_err(|e| KernelError::Backend(format!("launch axpy len={len}: {e}")))
    }

    /// `out[i] = alpha * x[i]`, the committed `vecadd_scale` kernel with an
    /// addend of zero. The kernel reads an element before it writes it, so
    /// `out` may be the same buffer as `x`.
    fn scale(
        &self,
        alpha: f32,
        x: &CudaBuf,
        len: usize,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        if len == 0 {
            return Ok(());
        }
        let bytes = byte_count(&[len, 4], "scale")?;
        need(x, "scale x", bytes)?;
        need(out, "scale out", bytes)?;
        self.launch_vecadd_scale(x, out, len, alpha, 0.0)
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

    fn device_bytes(&self) -> usize {
        self.device_bytes_allocated()
    }

    fn stats(&self) -> Option<BackendStats> {
        self.stats.lock().ok().map(|measurement| measurement.stats)
    }

    fn launch_histogram(&self) -> Option<Vec<(String, u64)>> {
        let measurement = self.stats.lock().ok()?;
        Some(
            measurement
                .launches_by_name
                .iter()
                .map(|(name, count)| (name.clone(), *count))
                .collect(),
        )
    }

    fn download_sites(&self) -> Option<Vec<DownloadSite>> {
        let measurement = self.stats.lock().ok()?;
        Some(
            measurement
                .downloads_by_site
                .iter()
                .map(|(name, count)| DownloadSite {
                    name: (*name).to_string(),
                    calls: count.calls,
                    bytes: count.bytes,
                    nanos: count.nanos,
                })
                .collect(),
        )
    }

    fn upload_sites(&self) -> Option<Vec<UploadSite>> {
        let measurement = self.stats.lock().ok()?;
        Some(
            measurement
                .uploads_by_site
                .iter()
                .map(|(name, count)| UploadSite {
                    name: (*name).to_string(),
                    calls: count.calls,
                    bytes: count.bytes,
                    nanos: count.nanos,
                })
                .collect(),
        )
    }

    fn reset_stats(&self) {
        self.measure(|measurement| *measurement = Measurement::default());
    }

    fn gather_row(
        &self,
        ty: GgmlType,
        table: &CudaBuf,
        rows: usize,
        cols: usize,
        row: usize,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        let name = match ty {
            GgmlType::F32 => "gather_f32",
            GgmlType::F16 => "gather_f16",
            GgmlType::Bf16 => "gather_bf16",
            GgmlType::Q4_0 => "gather_q4_0",
            GgmlType::Q4_1 => "gather_q4_1",
            GgmlType::Q5_0 => "gather_q5_0",
            GgmlType::Q5_1 => "gather_q5_1",
            GgmlType::Q8_0 => "gather_q8_0",
            GgmlType::Q2K => "gather_q2_k",
            GgmlType::Q3K => "gather_q3_k",
            GgmlType::Q4K => "gather_q4_k",
            GgmlType::Q5K => "gather_q5_k",
            GgmlType::Q6K => "gather_q6_k",
            GgmlType::Iq4Nl => "gather_iq4_nl",
            GgmlType::Iq4Xs => "gather_iq4_xs",
            GgmlType::Iq3Xxs => "gather_iq3_xxs",
            GgmlType::Iq3S => "gather_iq3_s",
        };
        if row >= rows {
            return Err(KernelError::Backend(format!(
                "gather_row: row {row} is outside a table of {rows} rows"
            )));
        }
        if cols == 0 {
            return Ok(());
        }
        // The kernels read whole ggml blocks, so a column count that is not a
        // multiple of the block size is refused rather than truncated.
        let row_bytes = quant::byte_len(ty.id(), cols as u64)?;
        need(
            table,
            "gather table",
            byte_count(&[rows, row_bytes], "gather table")?,
        )?;
        need(out, "gather out", byte_count(&[cols, 4], "gather out")?)?;

        let f = self.func(name)?;
        let cfg = LaunchConfig::for_num_elems(as_u32(cols, "gather cols")?);
        // The builder keeps a pointer to each argument, so the scalars must
        // live until the launch.
        let cols_u32 = as_u32(cols, "gather cols")?;
        let row_u32 = as_u32(row, "gather row")?;
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&table.data);
        builder.arg(&mut out.data);
        builder.arg(&cols_u32);
        builder.arg(&row_u32);
        // SAFETY: the table holds rows * byte_len(ty, cols) bytes and out holds
        // cols floats; the kernel reads one row and writes cols floats.
        unsafe { builder.launch(cfg) }
            .map(|_| ())
            .map_err(|e| KernelError::Backend(format!("launch {name} row={row} cols={cols}: {e}")))
    }

    fn rmsnorm(
        &self,
        x: &CudaBuf,
        weight: &CudaBuf,
        len: usize,
        eps: f32,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        if len == 0 {
            return Ok(());
        }
        need(x, "rmsnorm x", byte_count(&[len, 4], "rmsnorm x")?)?;
        need(
            weight,
            "rmsnorm weight",
            byte_count(&[len, 4], "rmsnorm weight")?,
        )?;
        need(out, "rmsnorm out", byte_count(&[len, 4], "rmsnorm out")?)?;

        let f = self.func("rmsnorm")?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (REDUCE_BLOCK, 1, 1),
            shared_mem_bytes: REDUCE_BLOCK * 4,
        };
        let len_u32 = as_u32(len, "length")?;
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&x.data);
        builder.arg(&weight.data);
        builder.arg(&mut out.data);
        builder.arg(&len_u32);
        builder.arg(&eps);
        // SAFETY: x, weight and out each hold at least len floats.
        unsafe { builder.launch(cfg) }
            .map(|_| ())
            .map_err(|e| KernelError::Backend(format!("launch rmsnorm len={len}: {e}")))
    }

    fn rmsnorm_heads(
        &self,
        x: &mut CudaBuf,
        weight: &CudaBuf,
        heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<(), KernelError> {
        if heads == 0 || head_dim == 0 {
            return Ok(());
        }
        need(
            x,
            "qk norm x",
            byte_count(&[heads, head_dim, 4], "qk norm x")?,
        )?;
        need(
            weight,
            "qk norm weight",
            byte_count(&[head_dim, 4], "qk norm weight")?,
        )?;

        let f = self.func("rmsnorm_heads")?;
        let cfg = LaunchConfig {
            grid_dim: (as_u32(heads, "head count")?, 1, 1),
            block_dim: (REDUCE_BLOCK, 1, 1),
            shared_mem_bytes: REDUCE_BLOCK * 4,
        };
        let heads_u32 = as_u32(heads, "head count")?;
        let head_dim_u32 = as_u32(head_dim, "head dimension")?;
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&mut x.data);
        builder.arg(&weight.data);
        builder.arg(&heads_u32);
        builder.arg(&head_dim_u32);
        builder.arg(&eps);
        // SAFETY: x holds heads * head_dim floats and weight holds head_dim
        // floats; the kernel rewrites x in place within those bounds.
        unsafe { builder.launch(cfg) }
            .map(|_| ())
            .map_err(|e| KernelError::Backend(format!("launch rmsnorm_heads heads={heads}: {e}")))
    }

    fn rmsnorm_heads_scaled(
        &self,
        x: &CudaBuf,
        weight: &CudaBuf,
        heads: usize,
        head_dim: usize,
        eps: f32,
        scale: f32,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        if heads == 0 || head_dim == 0 {
            return Ok(());
        }
        need(
            x,
            "rmsnorm_heads_scaled x",
            byte_count(&[heads, head_dim, 4], "rmsnorm_heads_scaled x")?,
        )?;
        need(
            weight,
            "rmsnorm_heads_scaled weight",
            byte_count(&[head_dim, 4], "rmsnorm_heads_scaled weight")?,
        )?;
        need(
            out,
            "rmsnorm_heads_scaled out",
            byte_count(&[heads, head_dim, 4], "rmsnorm_heads_scaled out")?,
        )?;

        let f = self.func("rmsnorm_heads_scaled")?;
        let heads_u32 = as_u32(heads, "head count")?;
        let head_dim_u32 = as_u32(head_dim, "head dimension")?;
        let cfg = LaunchConfig {
            grid_dim: (heads_u32, 1, 1),
            block_dim: (REDUCE_BLOCK, 1, 1),
            shared_mem_bytes: REDUCE_BLOCK * 4,
        };
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&x.data);
        builder.arg(&weight.data);
        builder.arg(&mut out.data);
        builder.arg(&heads_u32);
        builder.arg(&head_dim_u32);
        builder.arg(&eps);
        builder.arg(&scale);
        // SAFETY: x and out hold heads * head_dim floats and weight holds
        // head_dim; the kernel reduces one head inside its own block before it
        // writes that head, so out may be the buffer x is.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch rmsnorm_heads_scaled heads={heads} head_dim={head_dim}: {e}"
            ))
        })
    }

    fn gdn_split_silu(
        &self,
        x: &CudaBuf,
        key_dim: usize,
        value_dim: usize,
        q: &mut CudaBuf,
        k: &mut CudaBuf,
        v: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        let total = 2 * key_dim + value_dim;
        let widest = key_dim.max(value_dim);
        if widest == 0 {
            return Ok(());
        }
        need(
            x,
            "gdn_split_silu x",
            byte_count(&[total, 4], "gdn_split_silu x")?,
        )?;
        need(
            q,
            "gdn_split_silu q",
            byte_count(&[key_dim, 4], "gdn_split_silu q")?,
        )?;
        need(
            k,
            "gdn_split_silu k",
            byte_count(&[key_dim, 4], "gdn_split_silu k")?,
        )?;
        need(
            v,
            "gdn_split_silu v",
            byte_count(&[value_dim, 4], "gdn_split_silu v")?,
        )?;

        let f = self.func("gdn_split_silu")?;
        let key_dim_u32 = as_u32(key_dim, "gdn_split_silu key width")?;
        let value_dim_u32 = as_u32(value_dim, "gdn_split_silu value width")?;
        let cfg = elementwise_launch_config(as_u32(widest, "gdn_split_silu width")?);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&x.data);
        builder.arg(&mut q.data);
        builder.arg(&mut k.data);
        builder.arg(&mut v.data);
        builder.arg(&key_dim_u32);
        builder.arg(&value_dim_u32);
        // SAFETY: x holds 2 * key_dim + value_dim floats, q and k hold key_dim
        // and v holds value_dim; the kernel reads one float of x for every
        // float it writes.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch gdn_split_silu key_dim={key_dim} value_dim={value_dim}: {e}"
            ))
        })
    }

    fn sigmoid_mul_offset(
        &self,
        x: &CudaBuf,
        y: &CudaBuf,
        y_offset: usize,
        len: usize,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        if len == 0 {
            return Ok(());
        }
        need(
            x,
            "sigmoid_mul_offset x",
            byte_count(&[len, 4], "sigmoid_mul_offset x")?,
        )?;
        need(
            y,
            "sigmoid_mul_offset y",
            byte_count(&[y_offset + len, 4], "sigmoid_mul_offset y")?,
        )?;
        need(
            out,
            "sigmoid_mul_offset out",
            byte_count(&[len, 4], "sigmoid_mul_offset out")?,
        )?;

        let f = self.func("sigmoid_mul_offset")?;
        let len_u32 = as_u32(len, "sigmoid_mul_offset length")?;
        let offset_u32 = as_u32(y_offset, "sigmoid_mul_offset offset")?;
        let cfg = elementwise_launch_config(len_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&x.data);
        builder.arg(&y.data);
        builder.arg(&mut out.data);
        builder.arg(&offset_u32);
        builder.arg(&len_u32);
        // SAFETY: x and out hold len floats and y holds y_offset + len; the
        // kernel reads one float of each input for every float it writes.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch sigmoid_mul_offset offset={y_offset} len={len}: {e}"
            ))
        })
    }

    fn rope_norm(&self, x: &mut CudaBuf, p: RopeParams) -> Result<(), KernelError> {
        self.rope_launch(x, p, "rope_norm")
    }


    fn rope_neox(&self, x: &mut CudaBuf, p: RopeParams) -> Result<(), KernelError> {
        self.rope_launch(x, p, "rope_neox")
    }

    fn attention_decode(
        &self,
        q: &CudaBuf,
        k: &CudaBuf,
        v: &CudaBuf,
        kv_dtype: KvDType,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        pos: usize,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        if kv_dtype != KvDType::F16 {
            return Err(KernelError::Backend(
                "the CUDA attention kernel only supports an f16 KV cache".into(),
            ));
        }
        if q_heads == 0 || kv_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let positions = pos.checked_add(1).ok_or_else(|| {
            KernelError::Backend(format!("attention: position {pos} does not fit in a usize"))
        })?;
        // The score of every context position lives in shared memory, so the
        // context is capped by what a block can hold.
        let shared = byte_count(&[positions, 4], "attention")?;
        if shared > MAX_SHARED_BYTES {
            return Err(KernelError::Backend(format!(
                "attention needs {shared} bytes of shared memory for position {pos}; \
                 slice 1 caps the context at 12288. Use a smaller --ctx."
            )));
        }
        need(
            q,
            "attention q",
            byte_count(&[q_heads, head_dim, 4], "attention q")?,
        )?;
        need(
            out,
            "attention out",
            byte_count(&[q_heads, head_dim, 4], "attention out")?,
        )?;
        need(
            k,
            "attention k",
            byte_count(&[positions, kv_heads, head_dim, 2], "attention k")?,
        )?;
        need(
            v,
            "attention v",
            byte_count(&[positions, kv_heads, head_dim, 2], "attention v")?,
        )?;

        let f = self.func("attention_decode_f16")?;
        let cfg = LaunchConfig {
            grid_dim: (as_u32(q_heads, "query head count")?, 1, 1),
            block_dim: (REDUCE_BLOCK, 1, 1),
            shared_mem_bytes: shared as u32,
        };
        // The builder keeps a pointer to each argument, so the scalars must
        // live until the launch.
        let q_heads_u32 = as_u32(q_heads, "query head count")?;
        let kv_heads_u32 = as_u32(kv_heads, "key value head count")?;
        let head_dim_u32 = as_u32(head_dim, "head dimension")?;
        let pos_u32 = as_u32(pos, "position")?;
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&q.data);
        builder.arg(&k.data);
        builder.arg(&v.data);
        builder.arg(&mut out.data);
        builder.arg(&q_heads_u32);
        builder.arg(&kv_heads_u32);
        builder.arg(&head_dim_u32);
        builder.arg(&pos_u32);
        // SAFETY: the caches hold (pos + 1) * kv_heads * head_dim f16 values,
        // q and out hold q_heads * head_dim floats, and the launcher reserved
        // (pos + 1) floats of shared memory for the scores.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!("launch attention_decode_f16 pos={pos}: {e}"))
        })
    }

    fn softmax_inplace(&self, x: &mut CudaBuf, len: usize) -> Result<(), KernelError> {
        if len == 0 {
            return Ok(());
        }
        need(x, "softmax x", byte_count(&[len, 4], "softmax x")?)?;

        let f = self.func("softmax_inplace")?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (REDUCE_BLOCK, 1, 1),
            shared_mem_bytes: REDUCE_BLOCK * 4,
        };
        let len_u32 = as_u32(len, "length")?;
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&mut x.data);
        builder.arg(&len_u32);
        // SAFETY: x holds at least len floats and the kernel stays inside them.
        unsafe { builder.launch(cfg) }
            .map(|_| ())
            .map_err(|e| KernelError::Backend(format!("launch softmax_inplace len={len}: {e}")))
    }

    fn silu_mul(
        &self,
        gate: &CudaBuf,
        up: &CudaBuf,
        len: usize,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        if len == 0 {
            return Ok(());
        }
        need(gate, "silu gate", byte_count(&[len, 4], "silu gate")?)?;
        need(up, "silu up", byte_count(&[len, 4], "silu up")?)?;
        need(out, "silu out", byte_count(&[len, 4], "silu out")?)?;

        let f = self.func("silu_mul")?;
        let cfg = LaunchConfig::for_num_elems(len as u32);
        let len_u32 = as_u32(len, "length")?;
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&gate.data);
        builder.arg(&up.data);
        builder.arg(&mut out.data);
        builder.arg(&len_u32);
        // SAFETY: gate, up and out each hold at least len floats.
        unsafe { builder.launch(cfg) }
            .map(|_| ())
            .map_err(|e| KernelError::Backend(format!("launch silu_mul len={len}: {e}")))
    }

    fn add(
        &self,
        a: &CudaBuf,
        b: &CudaBuf,
        len: usize,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        if len == 0 {
            return Ok(());
        }
        need(a, "add a", byte_count(&[len, 4], "add a")?)?;
        need(b, "add b", byte_count(&[len, 4], "add b")?)?;
        need(out, "add out", byte_count(&[len, 4], "add out")?)?;

        let f = self.func("add")?;
        let cfg = LaunchConfig::for_num_elems(len as u32);
        let len_u32 = as_u32(len, "length")?;
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&a.data);
        builder.arg(&b.data);
        builder.arg(&mut out.data);
        builder.arg(&len_u32);
        // SAFETY: a, b and out each hold at least len floats.
        unsafe { builder.launch(cfg) }
            .map(|_| ())
            .map_err(|e| KernelError::Backend(format!("launch add len={len}: {e}")))
    }

    fn kv_write(
        &self,
        k_cache: &mut CudaBuf,
        v_cache: &mut CudaBuf,
        k: &CudaBuf,
        v: &CudaBuf,
        kv_heads: usize,
        key_length: usize,
        value_length: usize,
        pos: usize,
    ) -> Result<(), KernelError> {
        let kdim = byte_count(&[kv_heads, key_length], "kv_write")?;
        let vdim = byte_count(&[kv_heads, value_length], "kv_write")?;
        let n = kdim.max(vdim);
        if n == 0 {
            return Ok(());
        }
        let positions = pos.checked_add(1).ok_or_else(|| {
            KernelError::Backend(format!("kv_write: position {pos} does not fit in a usize"))
        })?;
        need(k, "kv_write k", byte_count(&[kdim, 4], "kv_write k")?)?;
        need(v, "kv_write v", byte_count(&[vdim, 4], "kv_write v")?)?;
        need(
            k_cache,
            "kv_write k_cache",
            byte_count(&[positions, kdim, 2], "kv_write k_cache")?,
        )?;
        need(
            v_cache,
            "kv_write v_cache",
            byte_count(&[positions, vdim, 2], "kv_write v_cache")?,
        )?;

        let f = self.func("kv_write_f16")?;
        let cfg = LaunchConfig::for_num_elems(as_u32(n, "kv thread count")?);
        // The builder keeps a pointer to each argument, so the scalars must
        // live until the launch.
        let kv_heads_u32 = as_u32(kv_heads, "key value head count")?;
        let key_length_u32 = as_u32(key_length, "key length")?;
        let value_length_u32 = as_u32(value_length, "value length")?;
        let pos_u32 = as_u32(pos, "position")?;
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&mut k_cache.data);
        builder.arg(&mut v_cache.data);
        builder.arg(&k.data);
        builder.arg(&v.data);
        builder.arg(&kv_heads_u32);
        builder.arg(&key_length_u32);
        builder.arg(&value_length_u32);
        builder.arg(&pos_u32);
        // SAFETY: both caches hold at least (pos + 1) * dim f16 values and k, v
        // hold at least dim floats; the kernel writes exactly one position.
        unsafe { builder.launch(cfg) }
            .map(|_| ())
            .map_err(|e| KernelError::Backend(format!("launch kv_write_f16 pos={pos}: {e}")))
    }

    // -------------------------------------------------------------------
    // The operations a qwen4exp block needs.
    //
    // Every one of them has a CPU twin in cpu_ref.rs, and that twin is the
    // oracle: the device is measured against it. The kernels live in
    // kernels/qwen4exp.cu.
    // -------------------------------------------------------------------

    /// One block per group, the same tree reduction the plain rmsnorm does,
    /// but over the elements of one group instead of over the whole buffer.
    fn rmsnorm_grouped(
        &self,
        x: &CudaBuf,
        weight: &CudaBuf,
        groups: usize,
        group_len: usize,
        eps: f32,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        let total = groups.checked_mul(group_len).ok_or_else(|| {
            KernelError::Backend("rmsnorm_grouped: the sizes overflow".into())
        })?;
        need(
            x,
            "rmsnorm_grouped x",
            byte_count(&[total, 4], "rmsnorm_grouped x")?,
        )?;
        need(
            weight,
            "rmsnorm_grouped weight",
            byte_count(&[total, 4], "rmsnorm_grouped weight")?,
        )?;
        need(
            out,
            "rmsnorm_grouped out",
            byte_count(&[total, 4], "rmsnorm_grouped out")?,
        )?;
        if groups == 0 || group_len == 0 {
            return Ok(());
        }

        let f = self.func("rmsnorm_grouped")?;
        let groups_u32 = as_u32(groups, "rmsnorm_grouped group count")?;
        let group_len_u32 = as_u32(group_len, "rmsnorm_grouped group length")?;
        let cfg = LaunchConfig {
            grid_dim: (groups_u32, 1, 1),
            block_dim: (REDUCE_BLOCK, 1, 1),
            shared_mem_bytes: REDUCE_BLOCK * 4,
        };
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&x.data);
        builder.arg(&weight.data);
        builder.arg(&mut out.data);
        builder.arg(&groups_u32);
        builder.arg(&group_len_u32);
        builder.arg(&eps);
        // SAFETY: x, weight and out each hold groups * group_len floats; the
        // kernel reduces each group inside its own block and writes exactly
        // the elements of that group.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch rmsnorm_grouped groups={groups} group_len={group_len}: {e}"
            ))
        })
    }

    /// One block per group of one row, with the row on the second axis of the
    /// grid, so a window of rows is one launch.
    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_grouped_rows(
        &self,
        x: &CudaBuf,
        weight: &CudaBuf,
        groups: usize,
        group_len: usize,
        rows: usize,
        eps: f32,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        let one = groups.checked_mul(group_len).ok_or_else(|| {
            KernelError::Backend("rmsnorm_grouped_rows: the sizes overflow".into())
        })?;
        let total = one.checked_mul(rows).ok_or_else(|| {
            KernelError::Backend("rmsnorm_grouped_rows: the sizes overflow".into())
        })?;
        need(
            x,
            "rmsnorm_grouped_rows x",
            byte_count(&[total, 4], "rmsnorm_grouped_rows x")?,
        )?;
        need(
            weight,
            "rmsnorm_grouped_rows weight",
            byte_count(&[one, 4], "rmsnorm_grouped_rows weight")?,
        )?;
        need(
            out,
            "rmsnorm_grouped_rows out",
            byte_count(&[total, 4], "rmsnorm_grouped_rows out")?,
        )?;
        if groups == 0 || group_len == 0 || rows == 0 {
            return Ok(());
        }

        let f = self.func("rmsnorm_grouped_rows")?;
        let groups_u32 = as_u32(groups, "rmsnorm_grouped_rows group count")?;
        let group_len_u32 = as_u32(group_len, "rmsnorm_grouped_rows group length")?;
        let rows_u32 = as_u32(rows, "rmsnorm_grouped_rows row count")?;
        let cfg = LaunchConfig {
            grid_dim: (groups_u32, rows_u32, 1),
            block_dim: (REDUCE_BLOCK, 1, 1),
            shared_mem_bytes: REDUCE_BLOCK * 4,
        };
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&x.data);
        builder.arg(&weight.data);
        builder.arg(&mut out.data);
        builder.arg(&groups_u32);
        builder.arg(&group_len_u32);
        builder.arg(&rows_u32);
        builder.arg(&eps);
        // SAFETY: x and out each hold rows * groups * group_len floats and
        // weight holds groups * group_len; the kernel reduces each group of
        // each row inside its own block and writes exactly the elements of
        // that group.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch rmsnorm_grouped_rows groups={groups} group_len={group_len} rows={rows}: {e}"
            ))
        })
    }

    /// `out[i] = x[i] * sigmoid(y[i])`: the gate of a hyper-connection mixer
    /// and of a gated delta net is a sigmoid and not a silu.
    fn sigmoid_mul(
        &self,
        x: &CudaBuf,
        y: &CudaBuf,
        len: usize,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        if len == 0 {
            return Ok(());
        }
        need(x, "sigmoid_mul x", byte_count(&[len, 4], "sigmoid_mul x")?)?;
        need(y, "sigmoid_mul y", byte_count(&[len, 4], "sigmoid_mul y")?)?;
        need(out, "sigmoid_mul out", byte_count(&[len, 4], "sigmoid_mul out")?)?;

        let f = self.func("sigmoid_mul")?;
        let len_u32 = as_u32(len, "sigmoid_mul length")?;
        let cfg = elementwise_launch_config(len_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&x.data);
        builder.arg(&y.data);
        builder.arg(&mut out.data);
        builder.arg(&len_u32);
        // SAFETY: x, y and out each hold at least len floats and the kernel
        // reads and writes exactly those.
        unsafe { builder.launch(cfg) }
            .map(|_| ())
            .map_err(|e| KernelError::Backend(format!("launch sigmoid_mul len={len}: {e}")))
    }

    fn mix_split_silu(
        &self,
        merged: &CudaBuf,
        scale: f32,
        low_rank: usize,
        streams: usize,
        low_activated: &mut CudaBuf,
        inject: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        let total = low_rank + streams;
        if total == 0 {
            return Ok(());
        }
        need(
            merged,
            "mix_split_silu merged",
            byte_count(&[total, 4], "mix_split_silu merged")?,
        )?;
        need(
            low_activated,
            "mix_split_silu low_activated",
            byte_count(&[low_rank, 4], "mix_split_silu low_activated")?,
        )?;
        need(
            inject,
            "mix_split_silu inject",
            byte_count(&[streams, 4], "mix_split_silu inject")?,
        )?;

        let f = self.func("mix_split_silu")?;
        let total_u32 = as_u32(total, "mix_split_silu length")?;
        let low_rank_u32 = as_u32(low_rank, "mix_split_silu low rank")?;
        let streams_u32 = as_u32(streams, "mix_split_silu stream count")?;
        let cfg = elementwise_launch_config(total_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&merged.data);
        builder.arg(&mut low_activated.data);
        builder.arg(&mut inject.data);
        builder.arg(&low_rank_u32);
        builder.arg(&streams_u32);
        builder.arg(&scale);
        // SAFETY: merged holds low_rank + streams floats, low_activated holds
        // low_rank and inject holds streams; the kernel reads the merged floats
        // once each and writes one float of one of the two outputs.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch mix_split_silu low_rank={low_rank} streams={streams}: {e}"
            ))
        })
    }

    fn mix_gate_mean(
        &self,
        normed: &CudaBuf,
        gate: &CudaBuf,
        streams: usize,
        stream_len: usize,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        let total = streams * stream_len;
        if stream_len == 0 || streams == 0 {
            return Ok(());
        }
        need(
            normed,
            "mix_gate_mean normed",
            byte_count(&[total, 4], "mix_gate_mean normed")?,
        )?;
        need(
            gate,
            "mix_gate_mean gate",
            byte_count(&[total, 4], "mix_gate_mean gate")?,
        )?;
        need(
            out,
            "mix_gate_mean out",
            byte_count(&[stream_len, 4], "mix_gate_mean out")?,
        )?;

        let f = self.func("mix_gate_mean")?;
        let streams_u32 = as_u32(streams, "mix_gate_mean stream count")?;
        let stream_len_u32 = as_u32(stream_len, "mix_gate_mean stream length")?;
        let cfg = elementwise_launch_config(stream_len_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&normed.data);
        builder.arg(&gate.data);
        builder.arg(&mut out.data);
        builder.arg(&streams_u32);
        builder.arg(&stream_len_u32);
        // SAFETY: normed and gate hold streams * stream_len floats and out
        // holds stream_len; the kernel reads the first two and writes the third.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch mix_gate_mean streams={streams} stream_len={stream_len}: {e}"
            ))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn mix_split_silu_rows(
        &self,
        merged: &CudaBuf,
        scale: f32,
        low_rank: usize,
        streams: usize,
        rows: usize,
        low_activated: &mut CudaBuf,
        inject: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        let width = low_rank + streams;
        let total = width.checked_mul(rows).ok_or_else(|| {
            KernelError::Backend("mix_split_silu_rows: the sizes overflow".into())
        })?;
        if total == 0 {
            return Ok(());
        }
        need(
            merged,
            "mix_split_silu_rows merged",
            byte_count(&[total, 4], "mix_split_silu_rows merged")?,
        )?;
        need(
            low_activated,
            "mix_split_silu_rows low_activated",
            byte_count(&[low_rank * rows, 4], "mix_split_silu_rows low_activated")?,
        )?;
        need(
            inject,
            "mix_split_silu_rows inject",
            byte_count(&[streams * rows, 4], "mix_split_silu_rows inject")?,
        )?;

        let f = self.func("mix_split_silu_rows")?;
        let total_u32 = as_u32(total, "mix_split_silu_rows length")?;
        let low_rank_u32 = as_u32(low_rank, "mix_split_silu_rows low rank")?;
        let streams_u32 = as_u32(streams, "mix_split_silu_rows stream count")?;
        let rows_u32 = as_u32(rows, "mix_split_silu_rows row count")?;
        let cfg = elementwise_launch_config(total_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&merged.data);
        builder.arg(&mut low_activated.data);
        builder.arg(&mut inject.data);
        builder.arg(&low_rank_u32);
        builder.arg(&streams_u32);
        builder.arg(&rows_u32);
        builder.arg(&scale);
        // SAFETY: merged holds rows * (low_rank + streams) floats,
        // low_activated holds rows * low_rank and inject holds rows * streams;
        // the kernel reads each merged float once and writes one float of one
        // of the two outputs.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch mix_split_silu_rows low_rank={low_rank} streams={streams} rows={rows}: {e}"
            ))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn mix_gate_mean_rows(
        &self,
        normed: &CudaBuf,
        gate: &CudaBuf,
        streams: usize,
        stream_len: usize,
        rows: usize,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        let one = streams
            .checked_mul(stream_len)
            .ok_or_else(|| KernelError::Backend("mix_gate_mean_rows: the sizes overflow".into()))?;
        let total = one
            .checked_mul(rows)
            .ok_or_else(|| KernelError::Backend("mix_gate_mean_rows: the sizes overflow".into()))?;
        if stream_len == 0 || streams == 0 || rows == 0 {
            return Ok(());
        }
        need(
            normed,
            "mix_gate_mean_rows normed",
            byte_count(&[total, 4], "mix_gate_mean_rows normed")?,
        )?;
        need(
            gate,
            "mix_gate_mean_rows gate",
            byte_count(&[total, 4], "mix_gate_mean_rows gate")?,
        )?;
        need(
            out,
            "mix_gate_mean_rows out",
            byte_count(&[stream_len * rows, 4], "mix_gate_mean_rows out")?,
        )?;

        let f = self.func("mix_gate_mean_rows")?;
        let streams_u32 = as_u32(streams, "mix_gate_mean_rows stream count")?;
        let stream_len_u32 = as_u32(stream_len, "mix_gate_mean_rows stream length")?;
        let rows_u32 = as_u32(rows, "mix_gate_mean_rows row count")?;
        // The rows go on the second axis of the grid: the first axis is the
        // one an elementwise launch would give the elements of one row.
        let one_row = elementwise_launch_config(stream_len_u32);
        let cfg = LaunchConfig {
            grid_dim: (one_row.grid_dim.0, rows_u32, 1),
            block_dim: one_row.block_dim,
            shared_mem_bytes: one_row.shared_mem_bytes,
        };
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&normed.data);
        builder.arg(&gate.data);
        builder.arg(&mut out.data);
        builder.arg(&streams_u32);
        builder.arg(&stream_len_u32);
        builder.arg(&rows_u32);
        // SAFETY: normed and gate hold rows * streams * stream_len floats and
        // out holds rows * stream_len; one thread of one row adds the streams
        // of one element of that row and writes it.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch mix_gate_mean_rows streams={streams} stream_len={stream_len} rows={rows}: {e}"
            ))
        })
    }

    /// `out[i] = x[i] * sigmoid(x[i])`.
    fn silu(&self, x: &CudaBuf, len: usize, out: &mut CudaBuf) -> Result<(), KernelError> {
        if len == 0 {
            return Ok(());
        }
        need(x, "silu x", byte_count(&[len, 4], "silu x")?)?;
        need(out, "silu out", byte_count(&[len, 4], "silu out")?)?;

        let f = self.func("silu")?;
        let len_u32 = as_u32(len, "silu length")?;
        let cfg = elementwise_launch_config(len_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&x.data);
        builder.arg(&mut out.data);
        builder.arg(&len_u32);
        // SAFETY: x and out each hold at least len floats and the kernel reads
        // and writes exactly those.
        unsafe { builder.launch(cfg) }
            .map(|_| ())
            .map_err(|e| KernelError::Backend(format!("launch silu len={len}: {e}")))
    }

    /// `out[i] = 1 / (1 + exp(-x[i]))`: the injection weights of a
    /// hyper-connection become scatter weights centred on one with this.
    fn sigmoid(&self, x: &CudaBuf, len: usize, out: &mut CudaBuf) -> Result<(), KernelError> {
        if len == 0 {
            return Ok(());
        }
        need(x, "sigmoid x", byte_count(&[len, 4], "sigmoid x")?)?;
        need(out, "sigmoid out", byte_count(&[len, 4], "sigmoid out")?)?;

        let f = self.func("sigmoid")?;
        let len_u32 = as_u32(len, "sigmoid length")?;
        let cfg = elementwise_launch_config(len_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&x.data);
        builder.arg(&mut out.data);
        builder.arg(&len_u32);
        // SAFETY: x and out each hold at least len floats and the kernel reads
        // and writes exactly those.
        unsafe { builder.launch(cfg) }
            .map(|_| ())
            .map_err(|e| KernelError::Backend(format!("launch sigmoid len={len}: {e}")))
    }

    /// `out[i] = (1 / streams) * sum over the streams of x[s * stream_len + i]`.
    fn stream_mean(
        &self,
        x: &CudaBuf,
        streams: usize,
        stream_len: usize,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        let total = streams
            .checked_mul(stream_len)
            .ok_or_else(|| KernelError::Backend("stream_mean: the sizes overflow".into()))?;
        need(x, "stream_mean x", byte_count(&[total, 4], "stream_mean x")?)?;
        need(
            out,
            "stream_mean out",
            byte_count(&[stream_len, 4], "stream_mean out")?,
        )?;
        if streams == 0 || stream_len == 0 {
            return Ok(());
        }

        let f = self.func("stream_mean")?;
        let streams_u32 = as_u32(streams, "stream_mean stream count")?;
        let stream_len_u32 = as_u32(stream_len, "stream_mean stream length")?;
        let cfg = elementwise_launch_config(stream_len_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&x.data);
        builder.arg(&mut out.data);
        builder.arg(&streams_u32);
        builder.arg(&stream_len_u32);
        // SAFETY: x holds streams * stream_len floats and out holds
        // stream_len floats; the kernel reads the first and writes the second.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch stream_mean streams={streams} stream_len={stream_len}: {e}"
            ))
        })
    }

    /// `residual[s * stream_len + i] += block[i] * w[s]`: the scatter of a
    /// block output back into the parallel residual streams of a
    /// hyper-connection, each stream scaled by its own weight.
    fn stream_axpy(
        &self,
        residual: &mut CudaBuf,
        block: &CudaBuf,
        w: &CudaBuf,
        streams: usize,
        stream_len: usize,
    ) -> Result<(), KernelError> {
        let total = streams
            .checked_mul(stream_len)
            .ok_or_else(|| KernelError::Backend("stream_axpy: the sizes overflow".into()))?;
        need(
            residual,
            "stream_axpy residual",
            byte_count(&[total, 4], "stream_axpy residual")?,
        )?;
        need(
            block,
            "stream_axpy block",
            byte_count(&[stream_len, 4], "stream_axpy block")?,
        )?;
        need(w, "stream_axpy w", byte_count(&[streams, 4], "stream_axpy w")?)?;
        if total == 0 {
            return Ok(());
        }

        let f = self.func("stream_axpy")?;
        let total_u32 = as_u32(total, "stream_axpy element count")?;
        let streams_u32 = as_u32(streams, "stream_axpy stream count")?;
        let stream_len_u32 = as_u32(stream_len, "stream_axpy stream length")?;
        let cfg = elementwise_launch_config(total_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&mut residual.data);
        builder.arg(&block.data);
        builder.arg(&w.data);
        builder.arg(&streams_u32);
        builder.arg(&stream_len_u32);
        // SAFETY: residual holds streams * stream_len floats, block holds
        // stream_len floats and w holds streams floats; every thread owns one
        // element of the residual and reads it before it writes it.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch stream_axpy streams={streams} stream_len={stream_len}: {e}"
            ))
        })
    }

    /// The scatter of every row of a window in one launch: one thread per
    /// element of one stream of one row.
    fn stream_axpy_rows(
        &self,
        residual: &mut CudaBuf,
        block: &CudaBuf,
        w: &CudaBuf,
        rows: usize,
        streams: usize,
        stream_len: usize,
    ) -> Result<(), KernelError> {
        let total = rows
            .checked_mul(streams)
            .and_then(|n| n.checked_mul(stream_len))
            .ok_or_else(|| KernelError::Backend("stream_axpy_rows: the sizes overflow".into()))?;
        need(
            residual,
            "stream_axpy_rows residual",
            byte_count(&[total, 4], "stream_axpy_rows residual")?,
        )?;
        need(
            block,
            "stream_axpy_rows block",
            byte_count(&[rows, stream_len, 4], "stream_axpy_rows block")?,
        )?;
        need(
            w,
            "stream_axpy_rows w",
            byte_count(&[rows, streams, 4], "stream_axpy_rows w")?,
        )?;
        if total == 0 {
            return Ok(());
        }

        let f = self.func("stream_axpy_rows")?;
        let total_u32 = as_u32(total, "stream_axpy_rows element count")?;
        let rows_u32 = as_u32(rows, "stream_axpy_rows row count")?;
        let streams_u32 = as_u32(streams, "stream_axpy_rows stream count")?;
        let stream_len_u32 = as_u32(stream_len, "stream_axpy_rows stream length")?;
        let cfg = elementwise_launch_config(total_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&mut residual.data);
        builder.arg(&block.data);
        builder.arg(&w.data);
        builder.arg(&rows_u32);
        builder.arg(&streams_u32);
        builder.arg(&stream_len_u32);
        // SAFETY: residual holds rows * streams * stream_len floats, block
        // holds rows * stream_len and w holds rows * streams; every thread
        // owns one element of the residual and reads it before it writes it.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch stream_axpy_rows rows={rows} streams={streams} stream_len={stream_len}: {e}"
            ))
        })
    }

    /// Copy a range of elements from one buffer to another.
    ///
    /// The host reference copies through a snapshot, so a range that overlaps
    /// itself reads the source as it was before the copy. A device copy that
    /// read and wrote one buffer at once would race with itself: a thread
    /// that writes an element another thread has not read yet changes what
    /// that thread sees, and no direction of the copy avoids it.
    ///
    /// So the copy is one launch when the two ranges cannot alias — which is
    /// every copy between two buffers, and every copy inside one buffer whose
    /// ranges do not overlap — and two launches through a scratch buffer when
    /// they can. A buffer owns its device memory and cannot be lent as the
    /// source and the destination of one call, so in practice every call takes
    /// the one launch; the snapshot stays for the case a future view of a
    /// buffer would make possible.
    fn copy_range(
        &self,
        src: &CudaBuf,
        src_start: usize,
        dst: &mut CudaBuf,
        dst_start: usize,
        len: usize,
    ) -> Result<(), KernelError> {
        let src_end = src_start.checked_add(len).ok_or_else(|| {
            KernelError::Backend("copy_range: the source range overflows".into())
        })?;
        let dst_end = dst_start.checked_add(len).ok_or_else(|| {
            KernelError::Backend("copy_range: the target range overflows".into())
        })?;
        need(
            src,
            "copy_range src",
            byte_count(&[src_end, 4], "copy_range src")?,
        )?;
        need(
            dst,
            "copy_range dst",
            byte_count(&[dst_end, 4], "copy_range dst")?,
        )?;
        if len == 0 {
            return Ok(());
        }

        let len_u32 = as_u32(len, "copy_range length")?;
        let src_start_u32 = as_u32(src_start, "copy_range source start")?;
        let dst_start_u32 = as_u32(dst_start, "copy_range destination start")?;

        // Two ranges in different allocations cannot alias, and neither can two
        // ranges of one allocation that do not overlap, so the copy is one
        // launch. Only a range that overlaps itself needs the snapshot, and
        // that is the one case the borrow checker keeps out of this call.
        if !needs_snapshot(src.allocation, src_start, dst.allocation, dst_start, len) {
            let f = self.func("copy_range")?;
            let cfg = elementwise_launch_config(len_u32);
            let mut builder = self.stream.launch_builder(f);
            builder.arg(&src.data);
            builder.arg(&src_start_u32);
            builder.arg(&mut dst.data);
            builder.arg(&dst_start_u32);
            builder.arg(&len_u32);
            // SAFETY: the host checked that src holds src_start + len floats
            // and that dst holds dst_start + len floats, and the two ranges
            // cannot alias, so every thread reads one element and writes
            // another that no thread reads.
            unsafe { builder.launch(cfg) }
                .map(|_| ())
                .map_err(|e| KernelError::Backend(format!("launch copy_range len={len}: {e}")))?;
            return Ok(());
        }

        // The scratch holds the snapshot, and it is kept between calls: the
        // device allocator is not asked for a buffer once per copy.
        let bytes = byte_count(&[len, 4], "copy_range")?;
        let mut guard = self.copy_scratch.lock().map_err(|_| {
            KernelError::Backend("copy_range: the scratch lock is poisoned".into())
        })?;
        if guard.as_ref().is_none_or(|b| b.len() < bytes) {
            *guard = Some(self.alloc_bytes(bytes)?);
        }
        let scratch = guard.as_mut().ok_or_else(|| {
            KernelError::Backend("copy_range: the scratch buffer is missing".into())
        })?;

        let zero_u32 = 0u32;
        {
            // Every launch asks for the kernel on its own, so the counter of
            // the launches counts both of them.
            let f = self.func("copy_range")?;
            let cfg = elementwise_launch_config(len_u32);
            let mut builder = self.stream.launch_builder(f);
            builder.arg(&src.data);
            builder.arg(&src_start_u32);
            builder.arg(&mut scratch.data);
            builder.arg(&zero_u32);
            builder.arg(&len_u32);
            // SAFETY: the host checked that src holds src_start + len floats
            // and that the scratch holds len floats; the kernel reads the
            // source range and writes the scratch.
            unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
                KernelError::Backend(format!("launch copy_range into the scratch len={len}: {e}"))
            })?;
        }
        {
            let f = self.func("copy_range")?;
            let cfg = elementwise_launch_config(len_u32);
            let mut builder = self.stream.launch_builder(f);
            builder.arg(&scratch.data);
            builder.arg(&zero_u32);
            builder.arg(&mut dst.data);
            builder.arg(&dst_start_u32);
            builder.arg(&len_u32);
            // SAFETY: the scratch holds len floats and the host checked that
            // dst holds dst_start + len floats; the kernel reads the scratch
            // and writes the destination range.
            unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
                KernelError::Backend(format!("launch copy_range out of the scratch len={len}: {e}"))
            })?;
        }
        Ok(())
    }

    fn split_q_gate(
        &self,
        src: &CudaBuf,
        heads: usize,
        head_dim: usize,
        q: &mut CudaBuf,
        gate: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        let total = heads
            .checked_mul(head_dim)
            .ok_or_else(|| KernelError::Backend("split_q_gate: the sizes overflow".into()))?;
        need(
            src,
            "split_q_gate src",
            byte_count(&[total, 2, 4], "split_q_gate src")?,
        )?;
        need(
            q,
            "split_q_gate q",
            byte_count(&[total, 4], "split_q_gate q")?,
        )?;
        need(
            gate,
            "split_q_gate gate",
            byte_count(&[total, 4], "split_q_gate gate")?,
        )?;
        if total == 0 {
            return Ok(());
        }

        let heads_u32 = as_u32(heads, "split_q_gate head count")?;
        let head_dim_u32 = as_u32(head_dim, "split_q_gate head width")?;
        let total_u32 = as_u32(total, "split_q_gate element count")?;
        let f = self.func("split_q_gate")?;
        let cfg = elementwise_launch_config(total_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&src.data);
        builder.arg(&heads_u32);
        builder.arg(&head_dim_u32);
        builder.arg(&mut q.data);
        builder.arg(&mut gate.data);
        // SAFETY: the host checked that src holds 2 * heads * head_dim floats
        // and that q and gate hold heads * head_dim floats each; one thread
        // owns one element of each output and reads two elements of the
        // source, and the three buffers are distinct allocations.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch split_q_gate heads={heads} head_dim={head_dim}: {e}"
            ))
        })
    }

    /// The split of `rows` tokens at once: the row of a token is the row of
    /// `src`, of `q` and of `gate`.
    fn split_q_gate_rows(
        &self,
        src: &CudaBuf,
        heads: usize,
        head_dim: usize,
        rows: usize,
        q: &mut CudaBuf,
        gate: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        let total = heads
            .checked_mul(head_dim)
            .ok_or_else(|| KernelError::Backend("split_q_gate_rows: the sizes overflow".into()))?;
        let all = total
            .checked_mul(rows)
            .ok_or_else(|| KernelError::Backend("split_q_gate_rows: the sizes overflow".into()))?;
        need(
            src,
            "split_q_gate_rows src",
            byte_count(&[total, 2, rows, 4], "split_q_gate_rows src")?,
        )?;
        need(
            q,
            "split_q_gate_rows q",
            byte_count(&[all, 4], "split_q_gate_rows q")?,
        )?;
        need(
            gate,
            "split_q_gate_rows gate",
            byte_count(&[all, 4], "split_q_gate_rows gate")?,
        )?;
        if all == 0 {
            return Ok(());
        }

        let heads_u32 = as_u32(heads, "split_q_gate_rows head count")?;
        let head_dim_u32 = as_u32(head_dim, "split_q_gate_rows head width")?;
        let rows_u32 = as_u32(rows, "split_q_gate_rows row count")?;
        let all_u32 = as_u32(all, "split_q_gate_rows element count")?;
        let f = self.func("split_q_gate_rows")?;
        let cfg = elementwise_launch_config(all_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&src.data);
        builder.arg(&heads_u32);
        builder.arg(&head_dim_u32);
        builder.arg(&rows_u32);
        builder.arg(&mut q.data);
        builder.arg(&mut gate.data);
        // SAFETY: the host checked that src holds rows * 2 * heads * head_dim
        // floats and that q and gate hold rows * heads * head_dim floats each;
        // one thread owns one element of each output and reads two elements of
        // the source, and the three buffers are distinct allocations.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch split_q_gate_rows heads={heads} head_dim={head_dim} rows={rows}: {e}"
            ))
        })
    }

    fn gdn_gate_beta(
        &self,
        ba: &CudaBuf,
        dt: &CudaBuf,
        a: &CudaBuf,
        v_heads: usize,
        gate: &mut CudaBuf,
        beta: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        let both = v_heads.checked_mul(2).ok_or_else(|| {
            KernelError::Backend("gdn_gate_beta: the projection size overflows".into())
        })?;
        need(
            ba,
            "gdn_gate_beta ba",
            byte_count(&[both, 4], "gdn_gate_beta ba")?,
        )?;
        need(
            dt,
            "gdn_gate_beta dt",
            byte_count(&[v_heads, 4], "gdn_gate_beta dt")?,
        )?;
        need(
            a,
            "gdn_gate_beta a",
            byte_count(&[v_heads, 4], "gdn_gate_beta a")?,
        )?;
        need(
            gate,
            "gdn_gate_beta gate",
            byte_count(&[v_heads, 4], "gdn_gate_beta gate")?,
        )?;
        need(
            beta,
            "gdn_gate_beta beta",
            byte_count(&[v_heads, 4], "gdn_gate_beta beta")?,
        )?;
        if v_heads == 0 {
            return Ok(());
        }

        let v_heads_u32 = as_u32(v_heads, "gdn_gate_beta head count")?;
        let f = self.func("gdn_gate_beta")?;
        let cfg = elementwise_launch_config(v_heads_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&ba.data);
        builder.arg(&dt.data);
        builder.arg(&a.data);
        builder.arg(&v_heads_u32);
        builder.arg(&mut gate.data);
        builder.arg(&mut beta.data);
        // SAFETY: the host checked that ba holds 2 * v_heads floats and that dt,
        // a, gate and beta hold v_heads floats each; one thread owns one value
        // head, so it reads three elements and writes two that no other thread
        // touches, and the buffers are distinct allocations.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!("launch gdn_gate_beta v_heads={v_heads}: {e}"))
        })
    }

    fn sigmoid_scale(
        &self,
        scalar: &CudaBuf,
        x: &CudaBuf,
        len: usize,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        need(scalar, "sigmoid_scale scalar", 4)?;
        need(
            x,
            "sigmoid_scale x",
            byte_count(&[len, 4], "sigmoid_scale x")?,
        )?;
        need(
            out,
            "sigmoid_scale out",
            byte_count(&[len, 4], "sigmoid_scale out")?,
        )?;
        if len == 0 {
            return Ok(());
        }

        let len_u32 = as_u32(len, "sigmoid_scale element count")?;
        let f = self.func("sigmoid_scale")?;
        let cfg = elementwise_launch_config(len_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&scalar.data);
        builder.arg(&x.data);
        builder.arg(&len_u32);
        builder.arg(&mut out.data);
        // SAFETY: the host checked that scalar holds one float and that x and
        // out hold len floats each; one thread reads the scalar and one element
        // of x and writes one element of out that no other thread touches, and
        // the buffers are distinct allocations.
        unsafe { builder.launch(cfg) }
            .map(|_| ())
            .map_err(|e| KernelError::Backend(format!("launch sigmoid_scale len={len}: {e}")))
    }

    fn sigmoid_scale_rows(
        &self,
        scalars: &CudaBuf,
        x: &CudaBuf,
        rows: usize,
        len: usize,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        let total = rows.checked_mul(len).ok_or_else(|| {
            KernelError::Backend("sigmoid_scale_rows rows * len overflows".into())
        })?;
        need(
            scalars,
            "sigmoid_scale_rows scalars",
            byte_count(&[rows, 4], "sigmoid_scale_rows scalars")?,
        )?;
        need(
            x,
            "sigmoid_scale_rows x",
            byte_count(&[total, 4], "sigmoid_scale_rows x")?,
        )?;
        need(
            out,
            "sigmoid_scale_rows out",
            byte_count(&[total, 4], "sigmoid_scale_rows out")?,
        )?;
        if total == 0 {
            return Ok(());
        }

        let rows_u32 = as_u32(rows, "sigmoid_scale_rows row count")?;
        let len_u32 = as_u32(len, "sigmoid_scale_rows row length")?;
        let total_u32 = as_u32(total, "sigmoid_scale_rows element count")?;
        let f = self.func("sigmoid_scale_rows")?;
        let cfg = elementwise_launch_config(total_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&scalars.data);
        builder.arg(&x.data);
        builder.arg(&rows_u32);
        builder.arg(&len_u32);
        builder.arg(&mut out.data);
        // SAFETY: the host checked that scalars holds rows floats and that x
        // and out hold rows * len floats each; one thread reads one scalar and
        // one element of x and writes one element of out that no other thread
        // touches, and the buffers are distinct allocations.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch sigmoid_scale_rows rows={rows} len={len}: {e}"
            ))
        })
    }

    fn attention_cells(
        &self,
        q: &CudaBuf,
        k_cache: &CudaBuf,
        v_cache: &CudaBuf,
        cells: &[u32],
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        out: &mut CudaBuf,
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
        need(
            q,
            "attention_cells q",
            byte_count(&[q_heads, head_dim, 4], "attention_cells q")?,
        )?;
        need(
            out,
            "attention_cells out",
            byte_count(&[q_heads, head_dim, 4], "attention_cells out")?,
        )?;
        let row_bytes = byte_count(&[kv_heads, head_dim, 4], "attention_cells row")?;
        if k_cache.len() != v_cache.len() || k_cache.len() % row_bytes != 0 {
            return Err(KernelError::Backend(format!(
                "attention_cells: the cache holds {} key bytes and {} value bytes, and a row of \
                 {row_bytes} bytes needs both to be the same whole number of rows",
                k_cache.len(),
                v_cache.len()
            )));
        }
        // The cells are host values, so every one of them is checked here
        // rather than read out of bounds by a kernel.
        let rows = k_cache.len() / row_bytes;
        if let Some(cell) = cells.iter().find(|cell| **cell as usize >= rows) {
            return Err(KernelError::Backend(format!(
                "attention_cells: cell {cell} is not inside a cache of {rows} rows"
            )));
        }

        let n_cells = cells.len();
        let cells_bytes = byte_count(&[n_cells, 4], "attention_cells cells")?.max(4);
        let scores_bytes = byte_count(&[q_heads, n_cells, 4], "attention_cells scores")?.max(4);
        let mut guard = self.attention_scratch.lock().map_err(|_| {
            KernelError::Backend("attention_cells: the scratch lock is poisoned".into())
        })?;
        let grows = match guard.as_ref() {
            Some((held_cells, held_scores)) => {
                held_cells.len() < cells_bytes || held_scores.len() < scores_bytes
            }
            None => true,
        };
        if grows {
            // An allocation made while the stream is recording becomes part of
            // the recording, and a recording that allocates replays once and
            // then fails. A caller that records an attention asks for the
            // scratch first, through `reserve_attention_cells`.
            let status = self.stream.capture_status().map_err(|e| {
                KernelError::Backend(format!("attention_cells: capture status: {e}"))
            })?;
            if status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
                return Err(KernelError::Backend(format!(
                    "attention_cells: the scratch for {n_cells} cells and {q_heads} heads does \
                     not exist and cannot be allocated while the stream is recording; ask for it \
                     with reserve_attention_cells before the recording starts"
                )));
            }
            *guard = Some((
                self.alloc_bytes(cells_bytes)?,
                self.alloc_bytes(scores_bytes)?,
            ));
        }
        let (cells_buf, scores_buf) = guard.as_mut().ok_or_else(|| {
            KernelError::Backend("attention_cells: the scratch buffer is missing".into())
        })?;

        // The copy reads the memory of the caller's list, not a copy of it: a
        // sequence of launches that was recorded once reads these bytes again
        // when it replays, and the caller is the one that keeps them alive and
        // writes the cells of the next token into them. A copy made here would
        // be released when this call returns, and the recording would read
        // memory that has been freed.
        //
        // A list that keeps no cell has no bytes to copy: the pointer of an
        // empty slice is not a pointer to anything, and the kernel writes the
        // answer of a head that reads nothing without reading the list at all.
        if n_cells > 0 {
            // SAFETY: the cells are plain 32-bit integers, which have no
            // padding and no invalid bit patterns, so the `n_cells * 4` bytes
            // that follow the first cell are exactly the bytes the kernel
            // reads, in the order the kernel reads them on a little-endian
            // target; the slice is only read, never written, and its length is
            // the byte count of the `n_cells` cells the kernel is given.
            let raw: &[u8] =
                unsafe { std::slice::from_raw_parts(cells.as_ptr().cast(), n_cells * 4) };
            let mut view = cells_buf
                .data
                .try_slice_mut(0..n_cells * 4)
                .ok_or_else(|| {
                    KernelError::Backend("attention_cells: the cell scratch is too small".into())
                })?;
            let started = Instant::now();
            self.stream
                .memcpy_htod(raw, &mut view)
                .map_err(|e| KernelError::Backend(format!("attention_cells cells: {e}")))?;
            self.measure(|measurement| {
                measurement.stats.upload_bytes += (n_cells * 4) as u64;
                measurement.stats.upload_nanos += started.elapsed().as_nanos() as u64;
            });
        }

        let f = self.func("attention_cells_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (as_u32(q_heads, "attention_cells query head count")?, 1, 1),
            block_dim: (REDUCE_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_cells_u32 = as_u32(n_cells, "attention_cells cell count")?;
        let q_heads_u32 = as_u32(q_heads, "attention_cells query head count")?;
        let kv_heads_u32 = as_u32(kv_heads, "attention_cells key value head count")?;
        let head_dim_u32 = as_u32(head_dim, "attention_cells head dimension")?;
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&q.data);
        builder.arg(&k_cache.data);
        builder.arg(&v_cache.data);
        builder.arg(&cells_buf.data);
        builder.arg(&mut scores_buf.data);
        builder.arg(&mut out.data);
        builder.arg(&n_cells_u32);
        builder.arg(&q_heads_u32);
        builder.arg(&kv_heads_u32);
        builder.arg(&head_dim_u32);
        // SAFETY: the host checked that every cell is inside a cache of
        // `kv_heads * head_dim` floats per row, that q and out hold
        // `q_heads * head_dim` floats, and that the scratch holds `n_cells`
        // cell numbers and `q_heads * n_cells` scores; the kernel reads and
        // writes exactly those.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch attention_cells_f32 cells={n_cells} heads={q_heads}: {e}"
            ))
        })
    }

    fn attention_cells_rows(
        &self,
        q: &CudaBuf,
        k_cache: &CudaBuf,
        v_cache: &CudaBuf,
        cells: &[u32],
        offsets: &[u32],
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        if q_heads == 0 || kv_heads == 0 || head_dim == 0 {
            return Err(KernelError::Backend(format!(
                "attention_cells_rows: an attention needs heads, key heads and a head width, and \
                 this one states {q_heads} heads, {kv_heads} key heads and a width of {head_dim}"
            )));
        }
        // A head reads the key head `head / group`, so a head count that does
        // not divide into whole groups would read a key head that is not there.
        let group = (q_heads / kv_heads).max(1);
        if q_heads > group * kv_heads {
            return Err(KernelError::Backend(format!(
                "attention_cells_rows: {q_heads} heads do not share {kv_heads} key heads evenly, \
                 so a head would read a key head that is not there"
            )));
        }
        let tokens = offsets.len().saturating_sub(1);
        if tokens == 0 {
            return Ok(());
        }
        let row = q_heads * head_dim;
        need(
            q,
            "attention_cells_rows q",
            byte_count(&[tokens, row, 4], "attention_cells_rows q")?,
        )?;
        need(
            out,
            "attention_cells_rows out",
            byte_count(&[tokens, row, 4], "attention_cells_rows out")?,
        )?;
        let row_bytes = byte_count(&[kv_heads, head_dim, 4], "attention_cells_rows row")?;
        if k_cache.len() != v_cache.len() || k_cache.len() % row_bytes != 0 {
            return Err(KernelError::Backend(format!(
                "attention_cells_rows: the cache holds {} key bytes and {} value bytes, and a \
                 row of {row_bytes} bytes needs both to be the same whole number of rows",
                k_cache.len(),
                v_cache.len()
            )));
        }
        let cache_rows = k_cache.len() / row_bytes;

        // The offsets are the shape of the window. A list that does not start
        // at nothing, or that ends somewhere other than the end of the cells,
        // or that goes down, would hand a token cells that are not its own, so
        // it is refused before anything is launched.
        if offsets.is_empty() || offsets[0] != 0 {
            return Err(KernelError::Backend(format!(
                "attention_cells_rows: a window needs its first offset to be 0 and this one \
                 starts at {:?}",
                offsets.first()
            )));
        }
        let last = offsets.last().map(|value| *value as usize).unwrap_or(0);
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
        // The cells are host values, so every one of them is checked here
        // rather than read out of bounds by a kernel.
        if let Some(cell) = cells.iter().find(|cell| **cell as usize >= cache_rows) {
            return Err(KernelError::Backend(format!(
                "attention_cells_rows: cell {cell} is not inside a cache of {cache_rows} rows"
            )));
        }

        // The scores of the cells of one token live in the shared memory of the
        // block of that token, so the longest list of the window is what the
        // launch has to be given. A list that does not fit is refused, and the
        // caller answers the window a token at a time instead.
        let longest = offsets
            .windows(2)
            .map(|pair| (pair[1] - pair[0]) as usize)
            .max()
            .unwrap_or(0);
        let shared = byte_count(&[longest, 4], "attention_cells_rows scores")?;
        if shared > MAX_SHARED_BYTES {
            return Err(KernelError::Backend(format!(
                "attention_cells_rows: the longest list of the window holds {longest} cells, \
                 whose scores need {shared} bytes of shared memory, and a block may ask for \
                 {MAX_SHARED_BYTES}; answer this window a token at a time"
            )));
        }

        let cells_bytes = byte_count(&[cells.len(), 4], "attention_cells_rows cells")?.max(4);
        let offsets_bytes = byte_count(&[offsets.len(), 4], "attention_cells_rows offsets")?.max(4);
        let mut guard = self.attention_rows_scratch.lock().map_err(|_| {
            KernelError::Backend("attention_cells_rows: the scratch lock is poisoned".into())
        })?;
        let grows = match guard.as_ref() {
            Some((held_cells, held_offsets)) => {
                held_cells.len() < cells_bytes || held_offsets.len() < offsets_bytes
            }
            None => true,
        };
        if grows {
            // An allocation made while the stream is recording becomes part of
            // the recording, and a recording that allocates replays once and
            // then fails.
            let status = self.stream.capture_status().map_err(|e| {
                KernelError::Backend(format!("attention_cells_rows: capture status: {e}"))
            })?;
            if status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
                return Err(KernelError::Backend(format!(
                    "attention_cells_rows: the scratch for {} cells and {tokens} tokens does not \
                     exist and cannot be allocated while the stream is recording",
                    cells.len()
                )));
            }
            *guard = Some((
                self.alloc_bytes(cells_bytes)?,
                self.alloc_bytes(offsets_bytes)?,
            ));
        }
        let (cells_buf, offsets_buf) = guard.as_mut().ok_or_else(|| {
            KernelError::Backend("attention_cells_rows: the scratch buffer is missing".into())
        })?;

        // The copies read the memory of the caller's lists, not copies of them:
        // a sequence of launches that was recorded once reads these bytes again
        // when it replays, and the caller is the one that keeps them alive. A
        // list that keeps no cell has no bytes to copy, and the kernel writes
        // the answer of a token that reads nothing without reading the list.
        let started = Instant::now();
        if !cells.is_empty() {
            // SAFETY: the cells are plain 32-bit integers, which have no
            // padding and no invalid bit patterns, so the `cells.len() * 4`
            // bytes that follow the first cell are exactly the bytes the kernel
            // reads, in the order the kernel reads them on a little-endian
            // target; the slice is only read, never written.
            let raw: &[u8] =
                unsafe { std::slice::from_raw_parts(cells.as_ptr().cast(), cells.len() * 4) };
            let mut view = cells_buf
                .data
                .try_slice_mut(0..cells.len() * 4)
                .ok_or_else(|| {
                    KernelError::Backend(
                        "attention_cells_rows: the cell scratch is too small".into(),
                    )
                })?;
            self.stream
                .memcpy_htod(raw, &mut view)
                .map_err(|e| KernelError::Backend(format!("attention_cells_rows cells: {e}")))?;
        }
        {
            // SAFETY: the offsets are plain 32-bit integers, which have no
            // padding and no invalid bit patterns, so the `offsets.len() * 4`
            // bytes that follow the first offset are exactly the bytes the
            // kernel reads, in the order the kernel reads them on a
            // little-endian target; the slice is only read, never written.
            let raw: &[u8] =
                unsafe { std::slice::from_raw_parts(offsets.as_ptr().cast(), offsets.len() * 4) };
            let mut view = offsets_buf
                .data
                .try_slice_mut(0..offsets.len() * 4)
                .ok_or_else(|| {
                    KernelError::Backend(
                        "attention_cells_rows: the offset scratch is too small".into(),
                    )
                })?;
            self.stream
                .memcpy_htod(raw, &mut view)
                .map_err(|e| KernelError::Backend(format!("attention_cells_rows offsets: {e}")))?;
        }
        let uploaded = (cells.len() + offsets.len()) * 4;
        self.measure(|measurement| {
            measurement.stats.upload_bytes += uploaded as u64;
            measurement.stats.upload_nanos += started.elapsed().as_nanos() as u64;
        });

        let f = self.func("attention_cells_f32_rows")?;
        let cfg = LaunchConfig {
            grid_dim: (
                as_u32(q_heads, "attention_cells_rows query head count")?,
                as_u32(tokens, "attention_cells_rows token count")?,
                1,
            ),
            block_dim: (REDUCE_BLOCK, 1, 1),
            shared_mem_bytes: shared as u32,
        };
        let q_heads_u32 = as_u32(q_heads, "attention_cells_rows query head count")?;
        let kv_heads_u32 = as_u32(kv_heads, "attention_cells_rows key value head count")?;
        let head_dim_u32 = as_u32(head_dim, "attention_cells_rows head dimension")?;
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&q.data);
        builder.arg(&k_cache.data);
        builder.arg(&v_cache.data);
        builder.arg(&cells_buf.data);
        builder.arg(&offsets_buf.data);
        builder.arg(&mut out.data);
        builder.arg(&q_heads_u32);
        builder.arg(&kv_heads_u32);
        builder.arg(&head_dim_u32);
        // SAFETY: the host checked that every cell is inside a cache of
        // `kv_heads * head_dim` floats per row, that the offsets start at 0, end
        // at the length of the cells and never go down, that q and out hold
        // `tokens * q_heads * head_dim` floats, and that the shared memory of a
        // block holds as many floats as the longest list of the window; a block
        // reads the list of its own token, and the tokens of a window are
        // disjoint, so no two blocks write the same element of `out`.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch attention_cells_f32_rows tokens={tokens} cells={} heads={q_heads}: {e}",
                cells.len()
            ))
        })
    }

    fn reserve_attention_cells(&self, cells: usize, q_heads: usize) -> Result<(), KernelError> {
        let cells_bytes = byte_count(&[cells, 4], "reserve_attention_cells")?.max(4);
        let scores_bytes = byte_count(&[q_heads, cells, 4], "reserve_attention_cells")?.max(4);
        let mut guard = self.attention_scratch.lock().map_err(|_| {
            KernelError::Backend("reserve_attention_cells: the scratch lock is poisoned".into())
        })?;
        let grows = match guard.as_ref() {
            Some((held_cells, held_scores)) => {
                held_cells.len() < cells_bytes || held_scores.len() < scores_bytes
            }
            None => true,
        };
        if grows {
            let status = self.stream.capture_status().map_err(|e| {
                KernelError::Backend(format!("reserve_attention_cells: capture status: {e}"))
            })?;
            if status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
                return Err(KernelError::Backend(
                    "reserve_attention_cells: the buffer cannot be allocated while the stream is \
                     recording; ask for it before the recording starts"
                        .into(),
                ));
            }
            *guard = Some((
                self.alloc_bytes(cells_bytes)?,
                self.alloc_bytes(scores_bytes)?,
            ));
        }
        Ok(())
    }

    fn reserve_gather_offsets(&self, count: usize) -> Result<(), KernelError> {
        let bytes = count.checked_mul(8).ok_or_else(|| {
            KernelError::Backend("reserve_gather_offsets: too many offsets".into())
        })?;
        let mut guard = self.gather_scratch.lock().map_err(|_| {
            KernelError::Backend("reserve_gather_offsets: the scratch lock is poisoned".into())
        })?;
        if guard.as_ref().is_none_or(|b| b.len() < bytes) {
            let status = self.stream.capture_status().map_err(|e| {
                KernelError::Backend(format!("reserve_gather_offsets: capture status: {e}"))
            })?;
            if status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
                return Err(KernelError::Backend(
                    "reserve_gather_offsets: the buffer cannot be allocated while the stream is \
                     recording; ask for it before the recording starts"
                        .into(),
                ));
            }
            *guard = Some(self.alloc_bytes(bytes)?);
        }
        Ok(())
    }

    fn reserve_gemm_gather(&self, count: usize, tokens: usize) -> Result<(), KernelError> {
        let total = count
            .checked_mul(8)
            .and_then(|n| n.checked_add((count + 1).checked_mul(4)?))
            // The two row lists of the kernel are copied one after the other.
            .and_then(|n| n.checked_add(tokens.checked_mul(8)?))
            .ok_or_else(|| {
                KernelError::Backend("reserve_gemm_gather: the buffer size overflows".into())
            })?;
        let mut guard = self.gather_batch_scratch.lock().map_err(|_| {
            KernelError::Backend("reserve_gemm_gather: the scratch lock is poisoned".into())
        })?;
        if guard.as_ref().is_none_or(|b| b.len() < total) {
            let status = self.stream.capture_status().map_err(|e| {
                KernelError::Backend(format!("reserve_gemm_gather: capture status: {e}"))
            })?;
            if status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
                return Err(KernelError::Backend(
                    "reserve_gemm_gather: the buffer cannot be allocated while the stream is \
                     recording; ask for it before the recording starts"
                        .into(),
                ));
            }
            *guard = Some(self.alloc_bytes(total)?);
        }
        Ok(())
    }

    fn supports_capture(&self) -> bool {
        true
    }

    fn capture_begin(&self) -> Result<(), KernelError> {
        self.begin_capture()
    }

    fn capture_end(&self, slot: u32) -> Result<(), KernelError> {
        let graph = self.end_capture()?;
        let mut graphs = self
            .graphs
            .lock()
            .map_err(|_| KernelError::Backend("the graph lock is poisoned".into()))?;
        graphs.insert(slot, GraphCell(graph));
        Ok(())
    }

    fn replay(&self, slot: u32) -> Result<bool, KernelError> {
        let graphs = self
            .graphs
            .lock()
            .map_err(|_| KernelError::Backend("the graph lock is poisoned".into()))?;
        match graphs.get(&slot) {
            Some(cell) => {
                cell.0
                    .launch()
                    .map_err(|e| KernelError::Backend(format!("replay of slot {slot}: {e}")))?;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    fn forget_capture(&self, slot: u32) {
        if let Ok(mut graphs) = self.graphs.lock() {
            graphs.remove(&slot);
        }
    }

    /// The depthwise causal convolution of a gated delta net. One thread per
    /// channel: a thread owns the taps, the output and the part of the
    /// rolling state of its own channel, so no two threads touch the same
    /// element.
    fn conv1d_depthwise(
        &self,
        state: &mut CudaBuf,
        x: &CudaBuf,
        kernel: &CudaBuf,
        channels: usize,
        taps: usize,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        if taps == 0 {
            return Err(KernelError::Backend(
                "conv1d_depthwise: a kernel with no taps convolves nothing".into(),
            ));
        }
        let history = taps - 1;
        need(
            state,
            "conv1d state",
            byte_count(&[channels, history, 4], "conv1d state")?,
        )?;
        need(x, "conv1d x", byte_count(&[channels, 4], "conv1d x")?)?;
        need(
            kernel,
            "conv1d kernel",
            byte_count(&[taps, channels, 4], "conv1d kernel")?,
        )?;
        need(out, "conv1d out", byte_count(&[channels, 4], "conv1d out")?)?;
        if channels == 0 {
            return Ok(());
        }

        let f = self.func("conv1d_depthwise")?;
        let channels_u32 = as_u32(channels, "conv1d channel count")?;
        let taps_u32 = as_u32(taps, "conv1d tap count")?;
        let cfg = elementwise_launch_config(channels_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&mut state.data);
        builder.arg(&x.data);
        builder.arg(&kernel.data);
        builder.arg(&channels_u32);
        builder.arg(&taps_u32);
        builder.arg(&mut out.data);
        // SAFETY: state holds channels * (taps - 1) floats, x holds channels
        // floats, kernel holds taps * channels floats and out holds channels
        // floats; every thread touches only the elements of its own channel.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch conv1d_depthwise channels={channels} taps={taps}: {e}"
            ))
        })
    }

    /// One step of the gated delta rule, one block per value head.
    ///
    /// The rows of a head are independent of each other, so a thread may own
    /// a whole row: the prediction of a row reads that row and the
    /// correction writes that row.
    #[allow(clippy::too_many_arguments)]
    fn gdn_delta_rule(
        &self,
        q: &CudaBuf,
        k: &CudaBuf,
        v: &CudaBuf,
        gate: &CudaBuf,
        beta: &CudaBuf,
        state: &mut CudaBuf,
        k_heads: usize,
        v_heads: usize,
        head_dim: usize,
        out: &mut CudaBuf,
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
        need(q, "gdn q", byte_count(&[k_heads, head_dim, 4], "gdn q")?)?;
        need(k, "gdn k", byte_count(&[k_heads, head_dim, 4], "gdn k")?)?;
        need(v, "gdn v", byte_count(&[v_heads, head_dim, 4], "gdn v")?)?;
        need(gate, "gdn gate", byte_count(&[v_heads, 4], "gdn gate")?)?;
        need(beta, "gdn beta", byte_count(&[v_heads, 4], "gdn beta")?)?;
        need(
            state,
            "gdn state",
            byte_count(&[v_heads, head_dim, head_dim, 4], "gdn state")?,
        )?;
        need(
            out,
            "gdn out",
            byte_count(&[v_heads, head_dim, 4], "gdn out")?,
        )?;

        let f = self.func("gdn_delta_rule")?;
        let split = checked_gdn_split(REDUCE_BLOCK)?;
        let k_heads_u32 = as_u32(k_heads, "gdn key head count")?;
        let v_heads_u32 = as_u32(v_heads, "gdn value head count")?;
        let head_dim_u32 = as_u32(head_dim, "gdn head dimension")?;
        let cfg = LaunchConfig {
            grid_dim: (v_heads_u32, 1, 1),
            block_dim: (REDUCE_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&q.data);
        builder.arg(&k.data);
        builder.arg(&v.data);
        builder.arg(&gate.data);
        builder.arg(&beta.data);
        builder.arg(&mut state.data);
        builder.arg(&k_heads_u32);
        builder.arg(&v_heads_u32);
        builder.arg(&head_dim_u32);
        builder.arg(&split);
        builder.arg(&mut out.data);
        // SAFETY: the host checked that q and k hold k_heads * head_dim
        // floats, that v and out hold v_heads * head_dim floats, that gate and
        // beta hold v_heads floats and that the state holds
        // v_heads * head_dim * head_dim floats; every block owns the state of
        // one value head, `split` threads to a row of it.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch gdn_delta_rule k_heads={k_heads} v_heads={v_heads} head_dim={head_dim}: {e}"
            ))
        })
    }

    /// The gate and the beta of every token of a window: one thread per value
    /// head of one token.
    #[allow(clippy::too_many_arguments)]
    fn gdn_gate_beta_rows(
        &self,
        ba: &CudaBuf,
        dt: &CudaBuf,
        a: &CudaBuf,
        v_heads: usize,
        rows: usize,
        gate: &mut CudaBuf,
        beta: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        let both = v_heads.checked_mul(2).ok_or_else(|| {
            KernelError::Backend("gdn_gate_beta_rows: the projection size overflows".into())
        })?;
        let heads = v_heads.checked_mul(rows).ok_or_else(|| {
            KernelError::Backend("gdn_gate_beta_rows: the head count overflows".into())
        })?;
        need(
            ba,
            "gdn_gate_beta_rows ba",
            byte_count(&[both, rows, 4], "gdn_gate_beta_rows ba")?,
        )?;
        need(
            dt,
            "gdn_gate_beta_rows dt",
            byte_count(&[v_heads, 4], "gdn_gate_beta_rows dt")?,
        )?;
        need(
            a,
            "gdn_gate_beta_rows a",
            byte_count(&[v_heads, 4], "gdn_gate_beta_rows a")?,
        )?;
        need(
            gate,
            "gdn_gate_beta_rows gate",
            byte_count(&[heads, 4], "gdn_gate_beta_rows gate")?,
        )?;
        need(
            beta,
            "gdn_gate_beta_rows beta",
            byte_count(&[heads, 4], "gdn_gate_beta_rows beta")?,
        )?;
        if heads == 0 {
            return Ok(());
        }

        let v_heads_u32 = as_u32(v_heads, "gdn_gate_beta_rows head count")?;
        let rows_u32 = as_u32(rows, "gdn_gate_beta_rows row count")?;
        let heads_u32 = as_u32(heads, "gdn_gate_beta_rows head count")?;
        let f = self.func("gdn_gate_beta_rows")?;
        let cfg = elementwise_launch_config(heads_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&ba.data);
        builder.arg(&dt.data);
        builder.arg(&a.data);
        builder.arg(&v_heads_u32);
        builder.arg(&rows_u32);
        builder.arg(&mut gate.data);
        builder.arg(&mut beta.data);
        // SAFETY: the host checked that ba holds rows * 2 * v_heads floats and
        // that dt and a hold v_heads floats each; one thread owns one value
        // head of one token, so it reads three elements of its own row and
        // writes two that no other thread touches, and the buffers are distinct
        // allocations.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch gdn_gate_beta_rows v_heads={v_heads} rows={rows}: {e}"
            ))
        })
    }

    /// The depthwise causal convolution of a window. One thread per channel
    /// walks the tokens of the window in order, so the rolling state advances
    /// once per token inside the thread that owns its channel.
    #[allow(clippy::too_many_arguments)]
    fn conv1d_depthwise_rows(
        &self,
        state: &mut CudaBuf,
        x: &CudaBuf,
        kernel: &CudaBuf,
        channels: usize,
        taps: usize,
        rows: usize,
        row_stride: usize,
        out: &mut CudaBuf,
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
        need(
            state,
            "conv1d_rows state",
            byte_count(&[channels, history, 4], "conv1d_rows state")?,
        )?;
        need(
            x,
            "conv1d_rows x",
            byte_count(&[reach, 4], "conv1d_rows x")?,
        )?;
        need(
            kernel,
            "conv1d_rows kernel",
            byte_count(&[taps, channels, 4], "conv1d_rows kernel")?,
        )?;
        need(
            out,
            "conv1d_rows out",
            byte_count(&[total, 4], "conv1d_rows out")?,
        )?;
        if channels == 0 || rows == 0 {
            return Ok(());
        }

        let f = self.func("conv1d_depthwise_rows")?;
        let channels_u32 = as_u32(channels, "conv1d_rows channel count")?;
        let taps_u32 = as_u32(taps, "conv1d_rows tap count")?;
        let rows_u32 = as_u32(rows, "conv1d_rows row count")?;
        let row_stride_u32 = as_u32(row_stride, "conv1d_rows row stride")?;
        let cfg = elementwise_launch_config(channels_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&mut state.data);
        builder.arg(&x.data);
        builder.arg(&kernel.data);
        builder.arg(&channels_u32);
        builder.arg(&taps_u32);
        builder.arg(&rows_u32);
        builder.arg(&row_stride_u32);
        builder.arg(&mut out.data);
        // SAFETY: state holds channels * (taps - 1) floats, x holds the whole
        // reach of the rows it reads, out holds rows * channels floats and
        // kernel holds taps * channels floats; a thread touches only the
        // elements of its own channel, and it walks the tokens in order so the
        // state it leaves is the state a token at a time leaves.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch conv1d_depthwise_rows channels={channels} taps={taps} rows={rows} \
                 row_stride={row_stride}: {e}"
            ))
        })
    }

    /// The silu of the convolution output of a window, split into the query,
    /// the key and the value: one thread per element of the widest of the
    /// three, inside its own token.
    #[allow(clippy::too_many_arguments)]
    fn gdn_split_silu_rows(
        &self,
        x: &CudaBuf,
        key_dim: usize,
        value_dim: usize,
        rows: usize,
        q: &mut CudaBuf,
        k: &mut CudaBuf,
        v: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        let width = key_dim
            .checked_mul(2)
            .and_then(|twice| twice.checked_add(value_dim))
            .ok_or_else(|| {
                KernelError::Backend("gdn_split_silu_rows: the row width overflows".into())
            })?;
        let most = key_dim.max(value_dim);
        let total = width.checked_mul(rows).ok_or_else(|| {
            KernelError::Backend("gdn_split_silu_rows: the sizes overflow".into())
        })?;
        let keys = key_dim.checked_mul(rows).ok_or_else(|| {
            KernelError::Backend("gdn_split_silu_rows: the sizes overflow".into())
        })?;
        let values = value_dim.checked_mul(rows).ok_or_else(|| {
            KernelError::Backend("gdn_split_silu_rows: the sizes overflow".into())
        })?;
        let work = most.checked_mul(rows).ok_or_else(|| {
            KernelError::Backend("gdn_split_silu_rows: the sizes overflow".into())
        })?;
        need(
            x,
            "gdn_split_silu_rows x",
            byte_count(&[total, 4], "gdn_split_silu_rows x")?,
        )?;
        need(
            q,
            "gdn_split_silu_rows q",
            byte_count(&[keys, 4], "gdn_split_silu_rows q")?,
        )?;
        need(
            k,
            "gdn_split_silu_rows k",
            byte_count(&[keys, 4], "gdn_split_silu_rows k")?,
        )?;
        need(
            v,
            "gdn_split_silu_rows v",
            byte_count(&[values, 4], "gdn_split_silu_rows v")?,
        )?;
        if work == 0 {
            return Ok(());
        }

        let f = self.func("gdn_split_silu_rows")?;
        let key_dim_u32 = as_u32(key_dim, "gdn_split_silu_rows key width")?;
        let value_dim_u32 = as_u32(value_dim, "gdn_split_silu_rows value width")?;
        let rows_u32 = as_u32(rows, "gdn_split_silu_rows row count")?;
        let work_u32 = as_u32(work, "gdn_split_silu_rows element count")?;
        let cfg = elementwise_launch_config(work_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&x.data);
        builder.arg(&mut q.data);
        builder.arg(&mut k.data);
        builder.arg(&mut v.data);
        builder.arg(&key_dim_u32);
        builder.arg(&value_dim_u32);
        builder.arg(&rows_u32);
        // SAFETY: the host checked that x holds rows * (2 * key_dim +
        // value_dim) floats, that q and k hold rows * key_dim floats and that v
        // holds rows * value_dim floats; one thread reads the elements of its
        // own token and writes elements that no other thread touches, and the
        // buffers are distinct allocations.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch gdn_split_silu_rows key_dim={key_dim} value_dim={value_dim} rows={rows}: {e}"
            ))
        })
    }

    /// The scaled norm of every head of every token of a window: one block per
    /// head of one token, with the token on the second axis of the grid.
    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_heads_scaled_rows(
        &self,
        x: &CudaBuf,
        weight: &CudaBuf,
        heads: usize,
        head_dim: usize,
        rows: usize,
        eps: f32,
        scale: f32,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        let one = heads.checked_mul(head_dim).ok_or_else(|| {
            KernelError::Backend("rmsnorm_heads_scaled_rows: the sizes overflow".into())
        })?;
        let total = one.checked_mul(rows).ok_or_else(|| {
            KernelError::Backend("rmsnorm_heads_scaled_rows: the sizes overflow".into())
        })?;
        need(
            x,
            "rmsnorm_heads_scaled_rows x",
            byte_count(&[total, 4], "rmsnorm_heads_scaled_rows x")?,
        )?;
        need(
            weight,
            "rmsnorm_heads_scaled_rows weight",
            byte_count(&[head_dim, 4], "rmsnorm_heads_scaled_rows weight")?,
        )?;
        need(
            out,
            "rmsnorm_heads_scaled_rows out",
            byte_count(&[total, 4], "rmsnorm_heads_scaled_rows out")?,
        )?;
        if heads == 0 || head_dim == 0 || rows == 0 {
            return Ok(());
        }

        let f = self.func("rmsnorm_heads_scaled_rows")?;
        let heads_u32 = as_u32(heads, "rmsnorm_heads_scaled_rows head count")?;
        let head_dim_u32 = as_u32(head_dim, "rmsnorm_heads_scaled_rows head dimension")?;
        let rows_u32 = as_u32(rows, "rmsnorm_heads_scaled_rows row count")?;
        let cfg = LaunchConfig {
            grid_dim: (heads_u32, rows_u32, 1),
            block_dim: (REDUCE_BLOCK, 1, 1),
            shared_mem_bytes: REDUCE_BLOCK * 4,
        };
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&x.data);
        builder.arg(&weight.data);
        builder.arg(&mut out.data);
        builder.arg(&heads_u32);
        builder.arg(&head_dim_u32);
        builder.arg(&rows_u32);
        builder.arg(&eps);
        builder.arg(&scale);
        // SAFETY: x and out hold rows * heads * head_dim floats and weight
        // holds head_dim; one block reduces one head of one token before it
        // writes that head, so out may be the buffer x is.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch rmsnorm_heads_scaled_rows heads={heads} head_dim={head_dim} rows={rows}: {e}"
            ))
        })
    }

    /// The norm of every head of every token of a window, in place: one block
    /// per head of one token, with the token on the second axis of the grid.
    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_heads_rows(
        &self,
        x: &mut CudaBuf,
        weight: &CudaBuf,
        heads: usize,
        head_dim: usize,
        rows: usize,
        eps: f32,
    ) -> Result<(), KernelError> {
        let one = heads.checked_mul(head_dim).ok_or_else(|| {
            KernelError::Backend("rmsnorm_heads_rows: the sizes overflow".into())
        })?;
        let total = one.checked_mul(rows).ok_or_else(|| {
            KernelError::Backend("rmsnorm_heads_rows: the sizes overflow".into())
        })?;
        need(
            x,
            "rmsnorm_heads_rows x",
            byte_count(&[total, 4], "rmsnorm_heads_rows x")?,
        )?;
        need(
            weight,
            "rmsnorm_heads_rows weight",
            byte_count(&[head_dim, 4], "rmsnorm_heads_rows weight")?,
        )?;
        if heads == 0 || head_dim == 0 || rows == 0 {
            return Ok(());
        }

        let f = self.func("rmsnorm_heads_rows")?;
        let heads_u32 = as_u32(heads, "rmsnorm_heads_rows head count")?;
        let head_dim_u32 = as_u32(head_dim, "rmsnorm_heads_rows head dimension")?;
        let rows_u32 = as_u32(rows, "rmsnorm_heads_rows row count")?;
        let cfg = LaunchConfig {
            grid_dim: (heads_u32, rows_u32, 1),
            block_dim: (REDUCE_BLOCK, 1, 1),
            shared_mem_bytes: REDUCE_BLOCK * 4,
        };
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&mut x.data);
        builder.arg(&weight.data);
        builder.arg(&heads_u32);
        builder.arg(&head_dim_u32);
        builder.arg(&rows_u32);
        builder.arg(&eps);
        // SAFETY: x holds rows * heads * head_dim floats and weight holds
        // head_dim; one block reduces one head of one token inside itself
        // before it rewrites that head, so no thread reads what another writes.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch rmsnorm_heads_rows heads={heads} head_dim={head_dim} rows={rows}: {e}"
            ))
        })
    }

    /// The gated norm of every token of a window: one thread per element of
    /// one token, which reads the gate of its own token.
    #[allow(clippy::too_many_arguments)]
    fn sigmoid_mul_offset_rows(
        &self,
        x: &CudaBuf,
        y: &CudaBuf,
        y_offset: usize,
        y_width: usize,
        len: usize,
        rows: usize,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        let total = len.checked_mul(rows).ok_or_else(|| {
            KernelError::Backend("sigmoid_mul_offset_rows: the sizes overflow".into())
        })?;
        // The last row reads the furthest: its gate starts at `y_offset`
        // inside its own row of `y_width` floats.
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
        need(
            x,
            "sigmoid_mul_offset_rows x",
            byte_count(&[total, 4], "sigmoid_mul_offset_rows x")?,
        )?;
        need(
            y,
            "sigmoid_mul_offset_rows y",
            byte_count(&[reach, 4], "sigmoid_mul_offset_rows y")?,
        )?;
        need(
            out,
            "sigmoid_mul_offset_rows out",
            byte_count(&[total, 4], "sigmoid_mul_offset_rows out")?,
        )?;
        if total == 0 {
            return Ok(());
        }

        let f = self.func("sigmoid_mul_offset_rows")?;
        let y_offset_u32 = as_u32(y_offset, "sigmoid_mul_offset_rows gate offset")?;
        let y_width_u32 = as_u32(y_width, "sigmoid_mul_offset_rows gate row width")?;
        let len_u32 = as_u32(len, "sigmoid_mul_offset_rows row length")?;
        let rows_u32 = as_u32(rows, "sigmoid_mul_offset_rows row count")?;
        let total_u32 = as_u32(total, "sigmoid_mul_offset_rows element count")?;
        let cfg = elementwise_launch_config(total_u32);
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&x.data);
        builder.arg(&y.data);
        builder.arg(&mut out.data);
        builder.arg(&y_offset_u32);
        builder.arg(&y_width_u32);
        builder.arg(&len_u32);
        builder.arg(&rows_u32);
        // SAFETY: the host checked that x and out hold rows * len floats and
        // that y holds the whole reach of the gate; one thread reads one
        // element of x and one gate and writes one element of out that no
        // other thread touches.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch sigmoid_mul_offset_rows len={len} rows={rows}: {e}"
            ))
        })
    }

    /// The gated delta rule over a window of tokens: a scan.
    ///
    /// A thread owns one row of the state of one value head and walks the
    /// tokens of the window in order, with the row in shared memory, so the
    /// state is read once and written once for the whole window. The rows of
    /// a head are independent of each other, so a thread needs no barrier
    /// between two tokens.
    #[allow(clippy::too_many_arguments)]
    fn gdn_delta_rule_rows(
        &self,
        q: &CudaBuf,
        k: &CudaBuf,
        v: &CudaBuf,
        gate: &CudaBuf,
        beta: &CudaBuf,
        state: &mut CudaBuf,
        k_heads: usize,
        v_heads: usize,
        head_dim: usize,
        rows: usize,
        out: &mut CudaBuf,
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
        need(q, "gdn_rows q", byte_count(&[keys, 4], "gdn_rows q")?)?;
        need(k, "gdn_rows k", byte_count(&[keys, 4], "gdn_rows k")?)?;
        need(v, "gdn_rows v", byte_count(&[values, 4], "gdn_rows v")?)?;
        need(
            gate,
            "gdn_rows gate",
            byte_count(&[heads, 4], "gdn_rows gate")?,
        )?;
        need(
            beta,
            "gdn_rows beta",
            byte_count(&[heads, 4], "gdn_rows beta")?,
        )?;
        need(
            state,
            "gdn_rows state",
            byte_count(&[v_heads, head_dim, head_dim, 4], "gdn_rows state")?,
        )?;
        need(
            out,
            "gdn_rows out",
            byte_count(&[values, 4], "gdn_rows out")?,
        )?;
        if rows == 0 {
            return Ok(());
        }

        // A block owns `rows_per_block` rows of a head and `split` threads own
        // a row, so it needs `rows_per_block * head_dim` floats of shared
        // memory and `rows_per_block * split` threads. Thirty-two rows is the
        // most a head of 128 floats can hold in the shared memory a block may
        // ask for without an opt-in, and a head too wide for one row is refused
        // rather than launched into memory that is not there. Neither a row
        // count nor a split is larger than a warp, so a block never asks for
        // more than the 1024 threads a block may hold.
        let split = checked_gdn_split(32)?;
        let mut rows_per_block: usize = 32;
        while rows_per_block > 1 && rows_per_block * head_dim * 4 > MAX_SHARED_BYTES {
            rows_per_block /= 2;
        }
        let shared = rows_per_block * head_dim * 4;
        if shared > MAX_SHARED_BYTES {
            return Err(KernelError::Backend(format!(
                "gdn_delta_rule_rows: one row of a head of {head_dim} floats needs {shared} bytes \
                 of shared memory and a block may ask for {MAX_SHARED_BYTES}"
            )));
        }
        let block = rows_per_block * split as usize;
        let chunks = head_dim.div_ceil(rows_per_block);
        let blocks = v_heads.checked_mul(chunks).ok_or_else(|| {
            KernelError::Backend("gdn_delta_rule_rows: the block count overflows".into())
        })?;

        let f = self.func("gdn_delta_rule_rows")?;
        let k_heads_u32 = as_u32(k_heads, "gdn_rows key head count")?;
        let v_heads_u32 = as_u32(v_heads, "gdn_rows value head count")?;
        let head_dim_u32 = as_u32(head_dim, "gdn_rows head dimension")?;
        let rows_u32 = as_u32(rows, "gdn_rows row count")?;
        let cfg = LaunchConfig {
            grid_dim: (as_u32(blocks, "gdn_rows block count")?, 1, 1),
            block_dim: (as_u32(block, "gdn_rows block size")?, 1, 1),
            shared_mem_bytes: shared as u32,
        };
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&q.data);
        builder.arg(&k.data);
        builder.arg(&v.data);
        builder.arg(&gate.data);
        builder.arg(&beta.data);
        builder.arg(&mut state.data);
        builder.arg(&k_heads_u32);
        builder.arg(&v_heads_u32);
        builder.arg(&head_dim_u32);
        builder.arg(&rows_u32);
        builder.arg(&split);
        builder.arg(&mut out.data);
        // SAFETY: the host checked that q and k hold rows * k_heads * head_dim
        // floats, that v and out hold rows * v_heads * head_dim floats, that
        // gate and beta hold rows * v_heads floats and that the state holds
        // v_heads * head_dim * head_dim floats, and it sized the shared memory
        // of a block to rows_per_block * head_dim floats; the `split` threads
        // of a group own disjoint spans of one row of the state of one head and
        // write only their span and the element of the row that part 0 writes,
        // so no two threads touch the same element.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch gdn_delta_rule_rows k_heads={k_heads} v_heads={v_heads} \
                 head_dim={head_dim} rows={rows}: {e}"
            ))
        })
    }

    /// The rotary embedding of a head with interleaved multi-modal positions.
    ///
    /// The kernel takes unsigned section widths, so the host refuses a
    /// negative section and a section that does not fit in an unsigned int
    /// before it narrows the four widths.
    fn rope_imrope(
        &self,
        x: &mut CudaBuf,
        p: RopeParams,
        sections: [i64; 4],
    ) -> Result<(), KernelError> {
        if !p.check()? {
            return Ok(());
        }
        need(x, "rope_imrope x", p.bytes()?)?;
        if sections.iter().any(|s| *s < 0) {
            return Err(KernelError::Backend(format!(
                "rope_imrope: a section of {sections:?} is negative"
            )));
        }
        let sect_dims: i64 = sections.iter().sum();
        if sect_dims <= 0 {
            return Err(KernelError::Backend(format!(
                "rope_imrope: the sections {sections:?} cover no pairs"
            )));
        }
        // The narrowing: the sections are unsigned in the kernel, and the
        // host has refused a negative one, so only the width of the value is
        // left to check.
        let mut sect = [0u32; 4];
        for (slot, width) in sect.iter_mut().zip(sections.iter()) {
            *slot = u32::try_from(*width).map_err(|_| {
                KernelError::Backend(format!(
                    "rope_imrope: the section {width} does not fit in an unsigned int"
                ))
            })?;
        }
        let sect_dims_u32 = u32::try_from(sect_dims).map_err(|_| {
            KernelError::Backend(format!(
                "rope_imrope: the sections {sections:?} cover more pairs than an unsigned int holds"
            ))
        })?;

        let f = self.func("rope_imrope")?;
        let threads = p.pairs()?;
        let cfg = LaunchConfig::for_num_elems(as_u32(threads, "rope_imrope thread count")?);
        // The builder keeps a pointer to each argument, so the scalars must
        // live until the launch.
        let heads_u32 = as_u32(p.heads, "head count")?;
        let head_dim_u32 = as_u32(p.head_dim, "head dimension")?;
        let rope_dim_u32 = as_u32(p.rope_dim, "rope dimension")?;
        let pos_u32 = as_u32(p.pos, "position")?;
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&mut x.data);
        builder.arg(&heads_u32);
        builder.arg(&head_dim_u32);
        builder.arg(&rope_dim_u32);
        builder.arg(&pos_u32);
        builder.arg(&p.base);
        builder.arg(&p.freq_scale);
        builder.arg(&p.mscale);
        builder.arg(&sect[0]);
        builder.arg(&sect[1]);
        builder.arg(&sect[2]);
        builder.arg(&sect[3]);
        builder.arg(&sect_dims_u32);
        // SAFETY: the kernel touches only the first rope_dim elements of each
        // of the heads heads, all inside x.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!("launch rope_imrope pos={}: {e}", p.pos))
        })
    }

    /// The rotary embedding of a window: row `r` is rotated by `p.pos + r`.
    fn rope_imrope_rows(
        &self,
        x: &mut CudaBuf,
        p: RopeParams,
        rows: usize,
        sections: [i64; 4],
    ) -> Result<(), KernelError> {
        if !p.check()? {
            return Ok(());
        }
        if rows == 0 {
            return Ok(());
        }
        let row_bytes = p.bytes()?;
        need(
            x,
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
        let sect_dims: i64 = sections.iter().sum();
        if sect_dims <= 0 {
            return Err(KernelError::Backend(format!(
                "rope_imrope_rows: the sections {sections:?} cover no pairs"
            )));
        }
        let mut sect = [0u32; 4];
        for (slot, width) in sect.iter_mut().zip(sections.iter()) {
            *slot = u32::try_from(*width).map_err(|_| {
                KernelError::Backend(format!(
                    "rope_imrope_rows: the section {width} does not fit in an unsigned int"
                ))
            })?;
        }
        let sect_dims_u32 = u32::try_from(sect_dims).map_err(|_| {
            KernelError::Backend(format!(
                "rope_imrope_rows: the sections {sections:?} cover more pairs than an unsigned \
                 int holds"
            ))
        })?;

        let f = self.func("rope_imrope_rows")?;
        let threads = p.pairs()?;
        let one = LaunchConfig::for_num_elems(as_u32(threads, "rope_imrope_rows thread count")?);
        let cfg = LaunchConfig {
            grid_dim: (
                one.grid_dim.0,
                as_u32(rows, "rope_imrope_rows row count")?,
                1,
            ),
            block_dim: one.block_dim,
            shared_mem_bytes: 0,
        };
        let heads_u32 = as_u32(p.heads, "head count")?;
        let head_dim_u32 = as_u32(p.head_dim, "head dimension")?;
        let rope_dim_u32 = as_u32(p.rope_dim, "rope dimension")?;
        let pos_u32 = as_u32(p.pos, "position")?;
        let rows_u32 = as_u32(rows, "row count")?;
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&mut x.data);
        builder.arg(&heads_u32);
        builder.arg(&head_dim_u32);
        builder.arg(&rope_dim_u32);
        builder.arg(&pos_u32);
        builder.arg(&rows_u32);
        builder.arg(&p.base);
        builder.arg(&p.freq_scale);
        builder.arg(&p.mscale);
        builder.arg(&sect[0]);
        builder.arg(&sect[1]);
        builder.arg(&sect[2]);
        builder.arg(&sect[3]);
        builder.arg(&sect_dims_u32);
        // SAFETY: the kernel touches only the first rope_dim elements of each
        // of the heads heads of each of the rows rows, all inside x, and a row
        // is rotated by the position of that row.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch rope_imrope_rows pos={} rows={rows}: {e}",
                p.pos
            ))
        })
    }

    /// The score the lightning indexer of a sparse attention gives a pool:
    /// the sum of the rectified dot product of every head, unweighted.
    fn indexer_score(
        &self,
        q: &CudaBuf,
        pooled: &CudaBuf,
        heads: usize,
        head_dim: usize,
        pools: usize,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        if head_dim == 0 {
            return Err(KernelError::Backend(
                "indexer_score: a head width of zero scores nothing".into(),
            ));
        }
        need(q, "indexer q", byte_count(&[heads, head_dim, 4], "indexer q")?)?;
        need(
            pooled,
            "indexer pooled",
            byte_count(&[pools, head_dim, 4], "indexer pooled")?,
        )?;
        need(out, "indexer out", byte_count(&[pools, 4], "indexer out")?)?;
        if pools == 0 {
            return Ok(());
        }

        let f = self.func("indexer_score")?;
        let cfg = LaunchConfig {
            grid_dim: (as_u32(pools, "indexer pool count")?, 1, 1),
            block_dim: (REDUCE_BLOCK, 1, 1),
            shared_mem_bytes: REDUCE_BLOCK * 4,
        };
        let heads_u32 = as_u32(heads, "indexer head count")?;
        let head_dim_u32 = as_u32(head_dim, "indexer head dimension")?;
        let pools_u32 = as_u32(pools, "indexer pool count")?;
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&q.data);
        builder.arg(&pooled.data);
        builder.arg(&heads_u32);
        builder.arg(&head_dim_u32);
        builder.arg(&pools_u32);
        builder.arg(&mut out.data);
        // SAFETY: the host checked that q holds heads * head_dim floats, that
        // pooled holds pools * head_dim floats and that out holds pools
        // floats; every block owns one pool.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch indexer_score heads={heads} head_dim={head_dim} pools={pools}: {e}"
            ))
        })
    }

    /// The score of every pool for every token of a window, in one launch.
    fn indexer_score_rows(
        &self,
        q: &CudaBuf,
        pooled: &CudaBuf,
        heads: usize,
        head_dim: usize,
        pools: usize,
        rows: usize,
        out: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        if head_dim == 0 {
            return Err(KernelError::Backend(
                "indexer_score_rows: a head width of zero scores nothing".into(),
            ));
        }
        need(
            q,
            "indexer rows q",
            byte_count(&[rows, heads, head_dim, 4], "indexer rows q")?,
        )?;
        need(
            pooled,
            "indexer rows pooled",
            byte_count(&[pools, head_dim, 4], "indexer rows pooled")?,
        )?;
        need(
            out,
            "indexer rows out",
            byte_count(&[rows, pools, 4], "indexer rows out")?,
        )?;
        if pools == 0 || rows == 0 {
            return Ok(());
        }

        let f = self.func("indexer_score_rows")?;
        let cfg = LaunchConfig {
            grid_dim: (
                as_u32(pools, "indexer pool count")?,
                as_u32(rows, "indexer row count")?,
                1,
            ),
            block_dim: (REDUCE_BLOCK, 1, 1),
            shared_mem_bytes: REDUCE_BLOCK * 4,
        };
        let heads_u32 = as_u32(heads, "indexer head count")?;
        let head_dim_u32 = as_u32(head_dim, "indexer head dimension")?;
        let pools_u32 = as_u32(pools, "indexer pool count")?;
        let rows_u32 = as_u32(rows, "indexer row count")?;
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&q.data);
        builder.arg(&pooled.data);
        builder.arg(&heads_u32);
        builder.arg(&head_dim_u32);
        builder.arg(&pools_u32);
        builder.arg(&rows_u32);
        builder.arg(&mut out.data);
        // SAFETY: the host checked that q holds rows * heads * head_dim floats,
        // that pooled holds pools * head_dim floats and that out holds
        // rows * pools floats; a block owns one pool of one token and writes
        // nothing outside the row of that token.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch indexer_score_rows heads={heads} head_dim={head_dim} pools={pools} \
                 rows={rows}: {e}"
            ))
        })
    }

    /// The indexer score with a visibility mask: a pool that is not visible
    /// scores minus infinity, so no selection can pick it.
    ///
    /// The mask is a host slice, so it is copied into the device as one byte
    /// per pool. The buffer it is copied into is kept between calls: the
    /// device allocator is not asked for a buffer once per layer.
    #[allow(clippy::too_many_arguments)]
    fn indexer_score_masked(
        &self,
        q: &CudaBuf,
        pooled: &CudaBuf,
        visible: &[bool],
        heads: usize,
        head_dim: usize,
        pools: usize,
        out: &mut CudaBuf,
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
        need(q, "indexer q", byte_count(&[heads, head_dim, 4], "indexer q")?)?;
        need(
            pooled,
            "indexer pooled",
            byte_count(&[pools, head_dim, 4], "indexer pooled")?,
        )?;
        need(out, "indexer out", byte_count(&[pools, 4], "indexer out")?)?;
        if pools == 0 {
            return Ok(());
        }

        let raw: Vec<u8> = visible.iter().take(pools).map(|v| u8::from(*v)).collect();
        let mut guard = self.mask_scratch.lock().map_err(|_| {
            KernelError::Backend("indexer_score: the mask lock is poisoned".into())
        })?;
        if guard.as_ref().is_none_or(|b| b.len() < pools) {
            *guard = Some(self.alloc_bytes(pools)?);
        }
        let scratch = guard.as_mut().ok_or_else(|| {
            KernelError::Backend("indexer_score: the mask buffer is missing".into())
        })?;
        self.stream
            .memcpy_htod(&raw, &mut scratch.data)
            .map_err(|e| KernelError::Backend(format!("indexer_score mask: {e}")))?;

        let f = self.func("indexer_score_masked")?;
        let cfg = LaunchConfig {
            grid_dim: (as_u32(pools, "indexer pool count")?, 1, 1),
            block_dim: (REDUCE_BLOCK, 1, 1),
            shared_mem_bytes: REDUCE_BLOCK * 4,
        };
        let heads_u32 = as_u32(heads, "indexer head count")?;
        let head_dim_u32 = as_u32(head_dim, "indexer head dimension")?;
        let pools_u32 = as_u32(pools, "indexer pool count")?;
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&q.data);
        builder.arg(&pooled.data);
        builder.arg(&scratch.data);
        builder.arg(&heads_u32);
        builder.arg(&head_dim_u32);
        builder.arg(&pools_u32);
        builder.arg(&mut out.data);
        // SAFETY: the host checked that q holds heads * head_dim floats, that
        // pooled holds pools * head_dim floats and that out holds pools
        // floats; the mask buffer holds one byte per pool and every block
        // owns one pool.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch indexer_score_masked heads={heads} head_dim={head_dim} pools={pools}: {e}"
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use cudarc::driver::DevicePtr;

    use super::*;

    /// `scale` allows `out` to be the buffer `x` came from, so the kernel
    /// under it has to be correct when the input and the output are the same
    /// device bytes. A shared and a mutable borrow of one buffer cannot exist
    /// at the same time in Rust, so the in-place call is made with the raw
    /// device pointer, which is what the kernel is handed either way.
    #[test]
    #[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
    fn vecadd_scale_is_correct_when_the_output_is_the_input() {
        let b = CudaBackend::new().unwrap();
        let buf = b
            .upload_bytes(
                &[1.0f32, 2.0, 3.0, 4.0]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .unwrap();
        let (ptr, _read) = buf.data.device_ptr(&b.stream);
        let n = 4u32;
        let scale = 2.0f32;
        let addend = 0.0f32;

        let f = b.func("vecadd_scale").unwrap();
        let cfg = LaunchConfig::for_num_elems(n);
        let mut builder = b.stream.launch_builder(f);
        builder.arg(&ptr);
        builder.arg(&ptr);
        builder.arg(&n);
        builder.arg(&scale);
        builder.arg(&addend);
        // SAFETY: the kernel writes exactly n floats into the buffer it reads,
        // one element per thread, and the buffer holds exactly n floats.
        unsafe { builder.launch(cfg) }.unwrap();
        b.sync_stream().unwrap();

        let mut host = vec![0u8; 16];
        b.download_bytes(&buf, &mut host).unwrap();
        let got: Vec<f32> = host
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(got, vec![2.0, 4.0, 6.0, 8.0]);
    }

    /// A copy needs a snapshot only when the two ranges are in one allocation
    /// and overlap: two different allocations can never alias, and two ranges
    /// of one allocation that do not overlap cannot either.
    #[test]
    fn a_copy_needs_a_snapshot_only_when_the_ranges_of_one_allocation_overlap() {
        assert!(
            !needs_snapshot(1, 0, 2, 0, 4),
            "two allocations never alias, whatever the ranges"
        );
        assert!(
            !needs_snapshot(1, 0, 1, 4, 2),
            "ranges of one allocation that do not touch"
        );
        assert!(
            !needs_snapshot(1, 0, 1, 2, 2),
            "ranges of one allocation that touch without overlapping"
        );
        assert!(!needs_snapshot(1, 0, 1, 0, 0), "a copy of nothing");
        assert!(
            needs_snapshot(1, 0, 1, 2, 4),
            "a destination that starts inside the source"
        );
        assert!(needs_snapshot(1, 0, 1, 0, 4), "the same range twice");
        assert!(
            needs_snapshot(1, 2, 1, 0, 4),
            "a destination below the source that reaches into it"
        );
        assert!(
            needs_snapshot(1, 3, 1, 0, 4),
            "a source that starts inside the destination"
        );
    }
}

impl CudaBackend {
    /// The gathered batched product, with the two row lists the kernel reads.
    ///
    /// The four lists are copied into one buffer that is kept between calls, so
    /// the device allocator is not asked for memory four times a layer. An
    /// allocation made while the stream is recording becomes part of the
    /// recording, so a caller that records a gathered batched product asks for
    /// the buffer first, through [`Backend::reserve_gemm_gather`].
    #[allow(clippy::too_many_arguments)]
    fn gather_pairs(
        &self,
        ty: GgmlType,
        w: &CudaBuf,
        offsets: &[u64],
        rows: usize,
        cols: usize,
        count: usize,
        starts: &[u32],
        x_rows: &[u32],
        y_rows: &[u32],
        x: &CudaBuf,
        y: &mut CudaBuf,
    ) -> Result<(), KernelError> {
        if count == 0 || rows == 0 || cols == 0 || x_rows.is_empty() || y_rows.is_empty() {
            return Ok(());
        }
        gemm_gather_layout(
            ty,
            w.data.len(),
            offsets,
            rows,
            cols,
            count,
            starts,
            x_rows,
            y_rows,
            x.data.len(),
            y.data.len(),
        )?;

        let used = starts[count] as usize;
        let offsets_bytes = count * 8;
        let starts_bytes = (count + 1) * 4;
        let tokens_bytes = used * 4;
        let x_rows_at = offsets_bytes + starts_bytes;
        let y_rows_at = x_rows_at + tokens_bytes;
        let total = y_rows_at + tokens_bytes;

        let mut guard = self.gather_batch_scratch.lock().map_err(|_| {
            KernelError::Backend("gemm_gather: the scratch lock is poisoned".into())
        })?;
        if guard.as_ref().is_none_or(|b| b.len() < total) {
            let status = self
                .stream
                .capture_status()
                .map_err(|e| KernelError::Backend(format!("gemm_gather: capture status: {e}")))?;
            if status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
                return Err(KernelError::Backend(format!(
                    "gemm_gather: the buffer for {count} matrices and {used} tokens does not \
                     exist and cannot be allocated while the stream is recording; ask for it \
                     with reserve_gemm_gather before the recording starts"
                )));
            }
            *guard = Some(self.alloc_bytes(total)?);
        }
        let scratch = guard.as_mut().ok_or_else(|| {
            KernelError::Backend("gemm_gather: the scratch buffer is missing".into())
        })?;

        // The copies read the memory of the caller's lists, not a copy of them:
        // a sequence of launches that was recorded once reads these bytes again
        // when it replays, and the caller is the one that keeps them alive and
        // writes the groups of the next chunk into them. A copy made here would
        // be released when this call returns, and the recording would read
        // memory that has been freed.
        //
        // SAFETY: the four lists are plain integers, which have no padding and
        // no invalid bit patterns, so the bytes that follow the first element
        // are exactly the bytes the kernel reads, in the order it reads them on
        // a little-endian target; the slices are only read, never written.
        let lists: [(*const u8, usize, usize, &str); 4] = [
            (offsets.as_ptr().cast(), 0, offsets_bytes, "offsets"),
            (
                starts.as_ptr().cast(),
                offsets_bytes,
                starts_bytes,
                "starts",
            ),
            (x_rows.as_ptr().cast(), x_rows_at, tokens_bytes, "x rows"),
            (y_rows.as_ptr().cast(), y_rows_at, tokens_bytes, "y rows"),
        ];
        for (ptr, at, bytes, what) in lists {
            let raw: &[u8] = unsafe { std::slice::from_raw_parts(ptr, bytes) };
            let mut view = scratch.data.try_slice_mut(at..at + bytes).ok_or_else(|| {
                KernelError::Backend(format!("gemm_gather: the {what} window is missing"))
            })?;
            self.stream
                .memcpy_htod(raw, &mut view)
                .map_err(|e| KernelError::Backend(format!("gemm_gather {what}: {e}")))?;
        }

        let scratch = guard.as_ref().ok_or_else(|| {
            KernelError::Backend("gemm_gather: the scratch buffer is missing".into())
        })?;
        let offsets_view = scratch.data.try_slice(0..offsets_bytes).ok_or_else(|| {
            KernelError::Backend("gemm_gather: the offset window is missing".into())
        })?;
        let starts_view = scratch
            .data
            .try_slice(offsets_bytes..x_rows_at)
            .ok_or_else(|| {
                KernelError::Backend("gemm_gather: the start window is missing".into())
            })?;
        let x_rows_view = scratch
            .data
            .try_slice(x_rows_at..y_rows_at)
            .ok_or_else(|| {
                KernelError::Backend("gemm_gather: the x row window is missing".into())
            })?;
        let y_rows_view = scratch.data.try_slice(y_rows_at..total).ok_or_else(|| {
            KernelError::Backend("gemm_gather: the y row window is missing".into())
        })?;

        let (name, rows_per_warp) = gemm_gather_kernel(ty, rows);
        let rows_u32 = as_u32(rows, "gemm_gather rows")?;
        let cols_u32 = as_u32(cols, "gemm_gather cols")?;
        let count_u32 = as_u32(count, "gemm_gather count")?;
        let rows_per_block = (GEMV_THREADS / 32) * rows_per_warp;
        let cfg = LaunchConfig {
            grid_dim: (rows_u32.div_ceil(rows_per_block).max(1), count_u32, 1),
            block_dim: (GEMV_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let f = self.func(name)?;
        let mut builder = self.stream.launch_builder(f);
        builder.arg(&w.data);
        builder.arg(&offsets_view);
        builder.arg(&starts_view);
        builder.arg(&x_rows_view);
        builder.arg(&y_rows_view);
        builder.arg(&x.data);
        builder.arg(&mut y.data);
        builder.arg(&rows_u32);
        builder.arg(&cols_u32);
        builder.arg(&count_u32);
        // SAFETY: the host checked that every matrix lies inside `w` on a block
        // boundary, that the groups are in order and inside both row lists, and
        // that `x` and `y` reach the largest row the groups name; the kernel
        // reads the `count` offsets, the `count + 1` starts and the `used` rows
        // of each list it was handed, and writes `rows` floats per row of those
        // groups.
        unsafe { builder.launch(cfg) }.map(|_| ()).map_err(|e| {
            KernelError::Backend(format!(
                "launch {name} rows={rows} cols={cols} count={count} tokens={used}: {e}"
            ))
        })
    }
}
