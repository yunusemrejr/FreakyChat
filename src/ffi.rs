#![allow(dead_code)]

use anyhow::{Result, bail};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::sync::atomic::AtomicBool;

#[repr(C)]
pub struct FreakyEngineOpaque {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct FreakyCpuInfo {
    pub model_name: [c_char; 128],
    pub physical_cores: i32,
    pub logical_cores: i32,
    pub has_avx2: i32,
    pub has_fma: i32,
    pub has_f16c: i32,
    pub has_avx512: i32,
    pub recommended_threads: i32,
    pub total_ram_bytes: u64,
    pub avail_ram_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct FreakyModelInfo {
    pub arch: i32,
    pub arch_name: [c_char; 64],
    pub model_name: [c_char; 128],
    pub quant_label: [c_char; 32],
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub n_layers: i32,
    pub n_logical_layers: i32,
    pub n_loops: i32,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub max_context: i32,
    pub active_context: i32,
    pub block_size: i32,
    pub bos_token_id: i32,
    pub eos_token_id: i32,
    pub pad_token_id: i32,
    pub kv_quant: i32,
    pub weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub is_diffusion: i32,
    pub supports_thinking: i32,
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct FreakyGenParams {
    pub max_new_tokens: i32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub repeat_penalty: f32,
    pub seed: u64,
    pub basil_mode: i32,
    pub basil_loops: i32,
    pub basil_conf_thresh: f32,
    pub stop_tokens: [i32; 8],
    pub n_stop_tokens: i32,
}

impl Default for FreakyGenParams {
    fn default() -> Self {
        Self {
            max_new_tokens: 512,
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            repeat_penalty: 1.0,
            seed: 0,
            basil_mode: 0, // FAST confidence-gated multi-token commit
            basil_loops: 0,
            basil_conf_thresh: 0.0,
            stop_tokens: [0; 8],
            n_stop_tokens: 0,
        }
    }
}

impl FreakyGenParams {
    /// Read scalar defaults without loading tensor data or retaining metadata arrays.
    pub fn read_gguf_sampling(&mut self, path: &Path) -> Result<()> {
        use std::io::{BufReader, Read, Seek};
        fn bytes<const N: usize>(r: &mut impl Read) -> std::io::Result<[u8; N]> {
            let mut out = [0; N];
            r.read_exact(&mut out)?;
            Ok(out)
        }
        fn u32_at(r: &mut impl Read) -> std::io::Result<u32> { Ok(u32::from_le_bytes(bytes(r)?)) }
        fn u64_at(r: &mut impl Read) -> std::io::Result<u64> { Ok(u64::from_le_bytes(bytes(r)?)) }
        fn width(kind: u32) -> Option<u64> {
            match kind { 0 | 1 | 7 => Some(1), 2 | 3 => Some(2), 4..=6 => Some(4), 10..=12 => Some(8), _ => None }
        }
        fn skip(r: &mut (impl Read + Seek), n: u64, end: u64) -> Result<()> {
            let pos = r.stream_position()?;
            anyhow::ensure!(n <= end.saturating_sub(pos), "truncated GGUF metadata");
            r.seek_relative(i64::try_from(n)?)?;
            Ok(())
        }
        fn skip_value(r: &mut (impl Read + Seek), kind: u32, end: u64) -> Result<()> {
            if let Some(n) = width(kind) { return skip(r, n, end); }
            if kind == 8 { let n = u64_at(r)?; return skip(r, n, end); }
            anyhow::ensure!(kind == 9, "unsupported GGUF metadata type");
            let elem = u32_at(r)?;
            let n = u64_at(r)?;
            anyhow::ensure!(n <= 10_000_000, "oversized GGUF metadata array");
            if let Some(size) = width(elem) { return skip(r, n * size, end); }
            anyhow::ensure!(elem == 8, "unsupported GGUF metadata array type");
            for _ in 0..n { let len = u64_at(r)?; skip(r, len, end)?; }
            Ok(())
        }
        let file = std::fs::File::open(path)?;
        let end = file.metadata()?.len();
        let mut r = BufReader::new(file);
        anyhow::ensure!(&bytes::<4>(&mut r)? == b"GGUF" && matches!(u32_at(&mut r)?, 2 | 3), "unsupported GGUF header");
        let _tensors = u64_at(&mut r)?;
        let count = u64_at(&mut r)?;
        anyhow::ensure!(count <= 100_000, "too many GGUF metadata entries");
        let mut found = 0;
        let mut defaults = Self::default();
        for _ in 0..count {
            let len = u64_at(&mut r)?;
            let mut key = [0u8; 64];
            let key = if len <= key.len() as u64 { let key = &mut key[..len as usize]; r.read_exact(key)?; &*key }
                else { skip(&mut r, len, end)?; &[] };
            let kind = u32_at(&mut r)?;
            match (key, kind) {
                (b"general.sampling.temp" | b"general.sampling.top_p", 6 | 12) => {
                    let v = if kind == 6 { f32::from_le_bytes(bytes(&mut r)?) } else { f64::from_le_bytes(bytes(&mut r)?) as f32 };
                    if key.ends_with(b"temp") {
                        if (0.0..=2.0).contains(&v) { defaults.temperature = v; }
                        found |= 1;
                    } else {
                        if v > 0.0 && v <= 1.0 { defaults.top_p = v; }
                        found |= 2;
                    }
                }
                (b"general.sampling.top_k", 4 | 5) => {
                    let v = u32_at(&mut r)?;
                    if let Ok(v) = i32::try_from(v) { defaults.top_k = v; }
                    found |= 4;
                }
                _ => skip_value(&mut r, kind, end)?,
            }
            if found == 7 { break; }
        }
        self.temperature = defaults.temperature;
        self.top_p = defaults.top_p;
        self.top_k = defaults.top_k;
        Ok(())
    }
}

#[repr(C)]
#[derive(Debug, Clone, Default)]
pub struct FreakyGenStats {
    pub prompt_tokens: i32,
    pub generated_tokens: i32,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub tokens_per_sec: f64,
    pub kv_used_tokens: i32,
    pub kv_capacity_tokens: i32,
    pub kv_compactions: i32,
    pub forward_passes: i32,
    pub stop_reason: i32,
    pub prefill_tokens: i32,
}

/// `FreakyGenParams` as the engine declares it: the settings plus the cancel byte, which
/// only exists for the duration of one call.
#[repr(C)]
struct RawGenParams {
    params: FreakyGenParams,
    cancel_flag: *const u8,
}

impl RawGenParams {
    fn new(params: &FreakyGenParams, cancel: Option<&AtomicBool>) -> Self {
        Self {
            params: params.clone(),
            cancel_flag: cancel.map_or(std::ptr::null(), |c| c.as_ptr().cast_const().cast()),
        }
    }
}

/// Why generation ended (`FreakyStopReason`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    Finished,
    MaxTokens,
    Stopped,
    ContextFull,
}

impl FreakyGenStats {
    pub fn stop(&self) -> StopReason {
        match self.stop_reason {
            0 => StopReason::Finished,
            2 => StopReason::Stopped,
            3 => StopReason::ContextFull,
            _ => StopReason::MaxTokens,
        }
    }
}

pub const DEFAULT_THINK_BUDGET: usize = 256;

struct ReasoningLimit {
    open: i32,
    close: i32,
    active: bool,
    remaining: usize,
    closing: bool,
}

impl ReasoningLimit {
    /// Return whether the token is reasoning markup or content, not an answer token.
    fn observe(&mut self, id: i32) -> bool {
        if id == self.close && self.active {
            self.active = false;
            self.remaining = 0;
            return true;
        }
        if id == self.open && !self.active && self.remaining > 0 {
            self.active = true;
            return true;
        }
        if self.active {
            self.remaining -= 1;
            self.closing = self.remaining == 0;
        }
        self.active
    }
    /// Whether `generate_chat` should force-close an unfinished `<think>` block and continue
    /// generating the answer: either because the reasoning budget ran out, or because the
    /// first pass stopped (e.g. premature EOS) while still inside `<think>` with no answer yet.
    fn should_force_close(&self, answer_count: i32, has_emitted: bool) -> bool {
        self.closing || (self.active && answer_count == 0 && has_emitted)
    }
}

fn continuation_fits_context(prompt_len: usize, first_len: usize, closing_len: usize, kv_capacity: usize) -> bool {
    kv_capacity == 0
        || prompt_len
            .saturating_add(first_len)
            .saturating_add(closing_len)
            .saturating_add(2)
            <= kv_capacity
}

#[cfg(test)]
#[test]
fn reasoning_limit_stops_at_budget_but_honors_a_natural_close() {
    for end in [2, 3] {
        let mut limit = ReasoningLimit { open: 1, close: 2, active: true, remaining: 2, closing: false };
        assert!(limit.observe(3));
        assert!(!limit.closing);
        assert!(limit.observe(end));
        assert_eq!(limit.closing, end != 2);
        if end == 2 {
            assert!(!limit.observe(3));
        }
    }
}

#[cfg(test)]
#[test]
fn reasoning_limit_recovers_premature_eos_inside_think_and_checks_capacity() {
    // Premature EOS while active with remaining budget and emitted reasoning tokens -> force close.
    let mut limit = ReasoningLimit { open: 1, close: 2, active: true, remaining: 10, closing: false };
    assert!(limit.observe(42));
    assert!(limit.active && !limit.closing);
    assert!(limit.should_force_close(0, true));
    // Immediate EOS with zero emitted tokens -> do not force-close an empty generation.
    assert!(!limit.should_force_close(0, false));
    // Already emitted answer tokens before stopping -> do not force-close on premature EOS.
    assert!(!limit.should_force_close(3, true));

    // Once closed naturally, no forced close is needed.
    assert!(limit.observe(2));
    assert!(!limit.active && !limit.closing);
    assert!(!limit.should_force_close(0, true));

    // Context capacity guard: cap == 0 means unknown/unbounded; otherwise need room for +2 tokens.
    assert!(continuation_fits_context(100, 50, 3, 0));
    assert!(continuation_fits_context(100, 50, 3, 155));
    assert!(!continuation_fits_context(100, 50, 3, 154));
}

/// How much of the cache may be reused for tokens known to the caller: `reported` is the
/// prompt plus every token the callback received, `cached` the engine's cache fill.
fn reusable_prefix(cached: i32, reported: usize) -> i32 {
    cached.min(i32::try_from(reported).unwrap_or(i32::MAX))
}

#[cfg(test)]
#[test]
fn reuse_never_extends_past_the_reported_tokens() {
    // An accepted draft token sits at index 12 of a cache that holds 13 tokens, but only 12
    // were reported: the 13th must go.
    assert_eq!(reusable_prefix(13, 12), 12);
    // The last reported token may not have been forwarded yet.
    assert_eq!(reusable_prefix(11, 12), 11);
    assert_eq!(reusable_prefix(12, 12), 12);
    assert_eq!(reusable_prefix(0, 5), 0);
}

/// A callback's panic must not unwind into C++: it is caught in the trampoline, generation
/// is told to stop, and the panic continues once the engine call has returned.
struct Guarded<F> {
    f: F,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

impl<F> Guarded<F> {
    fn new(f: F) -> Self {
        Self { f, panic: None }
    }

    /// Run `call` on the callback; returns the C "abort" flag (non-zero stops generation).
    fn run(&mut self, call: impl FnOnce(&mut F) -> bool) -> c_int {
        if self.panic.is_some() {
            return 1;
        }
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| call(&mut self.f))) {
            Ok(true) => 0,
            Ok(false) => 1,
            Err(payload) => {
                self.panic = Some(payload);
                1
            }
        }
    }

    fn finish(self) {
        if let Some(payload) = self.panic {
            std::panic::resume_unwind(payload);
        }
    }
}

type TokenCb = extern "C" fn(token_id: i32, loop_phase: i32, user_data: *mut c_void) -> c_int;
type DiffusionCb = extern "C" fn(
    block_tokens: *const i32,
    block_conf: *const f32,
    block_frozen: *const u8,
    block_len: i32,
    block_index: i32,
    step: i32,
    committed_so_far: i32,
    user_data: *mut c_void,
) -> c_int;
type ProgressCb = extern "C" fn(progress: f32, stage: *const c_char, user_data: *mut c_void);

unsafe extern "C" {
    fn freaky_detect_cpu(out: *mut FreakyCpuInfo);
    fn freaky_set_num_threads(n_threads: i32);
    fn freaky_get_num_threads() -> i32;

    fn freaky_load_gguf(
        gguf_path: *const c_char,
        n_ctx: i32,
        kv_quant: i32,
        n_threads: i32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> *mut FreakyEngineOpaque;

    fn freaky_load_basil(
        model_dir: *const c_char,
        n_ctx: i32,
        basil_quant: i32,
        n_threads: i32,
        progress_cb: Option<ProgressCb>,
        progress_user_data: *mut c_void,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> *mut FreakyEngineOpaque;

    fn freaky_free(engine: *mut FreakyEngineOpaque);
    fn freaky_get_model_info(engine: *const FreakyEngineOpaque, out: *mut FreakyModelInfo);
    fn freaky_gguf_export_tokenizer_json(engine: *const FreakyEngineOpaque) -> *mut c_char;
    fn freaky_free_string(s: *mut c_char);

    fn freaky_kv_clear(engine: *mut FreakyEngineOpaque);
    fn freaky_kv_used(engine: *const FreakyEngineOpaque) -> i32;
    fn freaky_kv_capacity(engine: *const FreakyEngineOpaque) -> i32;
    fn freaky_kv_bytes(engine: *const FreakyEngineOpaque) -> u64;
    fn freaky_kv_remove_range(engine: *mut FreakyEngineOpaque, start: i32, end: i32) -> i32;
    fn freaky_kv_resize(engine: *mut FreakyEngineOpaque, new_ctx: i32, kv_quant: i32) -> i32;
    fn freaky_kv_save(engine: *const FreakyEngineOpaque, path: *const c_char) -> i32;
    fn freaky_kv_load(engine: *mut FreakyEngineOpaque, path: *const c_char) -> i32;
    fn freaky_last_error() -> *const c_char;

    fn freaky_generate_ar(
        engine: *mut FreakyEngineOpaque,
        prompt_tokens: *const i32,
        n_prompt: i32,
        kv_prefix_keep: i32,
        params: *const RawGenParams,
        cb: Option<TokenCb>,
        user_data: *mut c_void,
        out_stats: *mut FreakyGenStats,
    ) -> i32;

    fn freaky_generate_basil(
        engine: *mut FreakyEngineOpaque,
        prompt_tokens: *const i32,
        n_prompt: i32,
        params: *const RawGenParams,
        commit_cb: Option<TokenCb>,
        diff_cb: Option<DiffusionCb>,
        user_data: *mut c_void,
        out_stats: *mut FreakyGenStats,
    ) -> i32;

    fn freaky_benchmark_simd(n_threads: i32) -> f64;
    fn freaky_run_self_tests(report_buf: *mut c_char, report_buf_len: usize) -> i32;
}

/// The engine's message for the last failed call on this thread.
fn last_error() -> String {
    let p = unsafe { freaky_last_error() };
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

fn path_cstring(path: &Path) -> Result<CString> {
    use std::os::unix::ffi::OsStrExt;
    Ok(CString::new(path.as_os_str().as_bytes())?)
}

pub fn cstr_buf_to_string(buf: &[c_char]) -> String {
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    let bytes: Vec<u8> = buf[..len].iter().map(|&c| c as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[derive(Debug, Clone)]
pub struct CpuInfo {
    pub model_name: String,
    pub physical_cores: i32,
    pub logical_cores: i32,
    pub has_avx2: bool,
    pub has_fma: bool,
    pub has_f16c: bool,
    pub has_avx512: bool,
    pub recommended_threads: i32,
    pub total_ram_bytes: u64,
    pub avail_ram_bytes: u64,
}

impl CpuInfo {
    pub fn detect() -> Self {
        let mut raw = FreakyCpuInfo {
            model_name: [0; 128],
            physical_cores: 0,
            logical_cores: 0,
            has_avx2: 0,
            has_fma: 0,
            has_f16c: 0,
            has_avx512: 0,
            recommended_threads: 0,
            total_ram_bytes: 0,
            avail_ram_bytes: 0,
        };
        unsafe { freaky_detect_cpu(&mut raw) };
        Self {
            model_name: cstr_buf_to_string(&raw.model_name),
            physical_cores: raw.physical_cores,
            logical_cores: raw.logical_cores,
            has_avx2: raw.has_avx2 != 0,
            has_fma: raw.has_fma != 0,
            has_f16c: raw.has_f16c != 0,
            has_avx512: raw.has_avx512 != 0,
            recommended_threads: raw.recommended_threads.max(1),
            total_ram_bytes: raw.total_ram_bytes,
            avail_ram_bytes: raw.avail_ram_bytes,
        }
    }

    pub fn simd_badge(&self) -> String {
        let mut parts = Vec::new();
        if self.has_avx2 { parts.push("AVX2"); }
        if self.has_fma { parts.push("FMA"); }
        if self.has_f16c { parts.push("F16C"); }
        if self.has_avx512 { parts.push("AVX512"); }
        if parts.is_empty() { "Scalar".into() } else { parts.join("+") }
    }
}

#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub arch: i32,
    pub arch_name: String,
    pub model_name: String,
    pub quant_label: String,
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub n_layers: i32,
    pub n_logical_layers: i32,
    pub n_loops: i32,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub max_context: i32,
    pub active_context: i32,
    pub block_size: i32,
    pub bos_token_id: i32,
    pub eos_token_id: i32,
    pub pad_token_id: i32,
    pub kv_quant: i32,
    pub weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub is_diffusion: bool,
    pub supports_thinking: bool,
}

impl From<FreakyModelInfo> for ModelInfo {
    fn from(r: FreakyModelInfo) -> Self {
        Self {
            arch: r.arch,
            arch_name: cstr_buf_to_string(&r.arch_name),
            model_name: cstr_buf_to_string(&r.model_name),
            quant_label: cstr_buf_to_string(&r.quant_label),
            vocab_size: r.vocab_size,
            hidden_size: r.hidden_size,
            n_layers: r.n_layers,
            n_logical_layers: r.n_logical_layers,
            n_loops: r.n_loops,
            n_heads: r.n_heads,
            n_kv_heads: r.n_kv_heads,
            head_dim: r.head_dim,
            max_context: r.max_context,
            active_context: r.active_context,
            block_size: r.block_size,
            bos_token_id: r.bos_token_id,
            eos_token_id: r.eos_token_id,
            pad_token_id: r.pad_token_id,
            kv_quant: r.kv_quant,
            weights_bytes: r.weights_bytes,
            kv_cache_bytes: r.kv_cache_bytes,
            is_diffusion: r.is_diffusion != 0,
            supports_thinking: r.supports_thinking != 0,
        }
    }
}

pub struct DiffusionFrame {
    pub tokens: Vec<i32>,
    pub conf: Vec<f32>,
    pub frozen: Vec<u8>,
    pub block_index: i32,
    pub step: i32,
    pub committed_so_far: i32,
}

pub struct Engine {
    ptr: *mut FreakyEngineOpaque,
}

unsafe impl Send for Engine {}

impl Drop for Engine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { freaky_free(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

impl Engine {
    pub fn load_gguf(path: &Path, n_ctx: i32, kv_quant: i32, n_threads: i32) -> Result<Self> {
        let cpath = path_cstring(path)?;
        let mut err_buf = vec![0 as c_char; 512];
        let ptr = unsafe {
            freaky_load_gguf(
                cpath.as_ptr(),
                n_ctx,
                kv_quant,
                n_threads,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if ptr.is_null() {
            bail!("{}", cstr_buf_to_string(&err_buf));
        }
        Ok(Self { ptr })
    }

    pub fn load_basil<F>(
        dir: &Path,
        n_ctx: i32,
        basil_quant: i32,
        n_threads: i32,
        on_progress: F,
    ) -> Result<Self>
    where
        F: FnMut(f32, &str),
    {
        extern "C" fn tramp<F: FnMut(f32, &str)>(p: f32, stage: *const c_char, ud: *mut c_void) {
            let state = unsafe { &mut *(ud as *mut Guarded<F>) };
            let s = if stage.is_null() { "" } else { unsafe { CStr::from_ptr(stage) }.to_str().unwrap_or("") };
            state.run(|f| {
                f(p, s);
                true
            });
        }
        let mut state = Guarded::new(on_progress);

        let cdir = path_cstring(dir)?;
        let mut err_buf = vec![0 as c_char; 512];
        let ptr = unsafe {
            freaky_load_basil(
                cdir.as_ptr(),
                n_ctx,
                basil_quant,
                n_threads,
                Some(tramp::<F>),
                (&mut state as *mut Guarded<F>).cast(),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        // Own the engine before a caught panic continues, so it is freed.
        let loaded = (!ptr.is_null()).then(|| Self { ptr });
        state.finish();
        let Some(engine) = loaded else {
            bail!("{}", cstr_buf_to_string(&err_buf));
        };
        Ok(engine)
    }

    pub fn info(&self) -> ModelInfo {
        let mut raw = FreakyModelInfo {
            arch: 0,
            arch_name: [0; 64],
            model_name: [0; 128],
            quant_label: [0; 32],
            vocab_size: 0,
            hidden_size: 0,
            n_layers: 0,
            n_logical_layers: 0,
            n_loops: 1,
            n_heads: 0,
            n_kv_heads: 0,
            head_dim: 0,
            max_context: 0,
            active_context: 0,
            block_size: 1,
            bos_token_id: 1,
            eos_token_id: 2,
            pad_token_id: 0,
            kv_quant: 1,
            weights_bytes: 0,
            kv_cache_bytes: 0,
            is_diffusion: 0,
            supports_thinking: 0,
        };
        unsafe { freaky_get_model_info(self.ptr, &mut raw) };
        raw.into()
    }

    pub fn export_gguf_tokenizer_json(&self) -> Option<String> {
        let ptr = unsafe { freaky_gguf_export_tokenizer_json(self.ptr) };
        if ptr.is_null() {
            return None;
        }
        let s = unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned();
        unsafe { freaky_free_string(ptr) };
        Some(s)
    }

    pub fn kv_clear(&mut self) {
        unsafe { freaky_kv_clear(self.ptr) };
    }

    pub fn kv_used(&self) -> i32 {
        unsafe { freaky_kv_used(self.ptr) }
    }

    pub fn kv_capacity(&self) -> i32 {
        unsafe { freaky_kv_capacity(self.ptr) }
    }

    pub fn kv_bytes(&self) -> u64 {
        unsafe { freaky_kv_bytes(self.ptr) }
    }

    /// Drop cached tokens `[start, end)`; returns the new fill.
    pub fn kv_remove_range(&mut self, start: i32, end: i32) -> Result<i32> {
        let used = unsafe { freaky_kv_remove_range(self.ptr, start, end) };
        if used < 0 {
            bail!("{}", last_error());
        }
        Ok(used)
    }

    /// Change the context size, keeping the cached tokens while the KV format stays the
    /// same. Returns the new capacity; on failure the cache is unchanged.
    pub fn kv_resize(&mut self, new_ctx: i32, kv_quant: i32) -> Result<i32> {
        let cap = unsafe { freaky_kv_resize(self.ptr, new_ctx, kv_quant) };
        if cap < 0 {
            bail!("{}", last_error());
        }
        Ok(cap)
    }

    pub fn kv_save(&self, path: &Path) -> Result<()> {
        let cpath = path_cstring(path)?;
        if unsafe { freaky_kv_save(self.ptr, cpath.as_ptr()) } != 0 {
            bail!("{}", last_error());
        }
        Ok(())
    }

    /// Restore a snapshot written by `kv_save`; returns the restored fill. On failure the
    /// cache is unchanged.
    pub fn kv_load(&mut self, path: &Path) -> Result<i32> {
        let cpath = path_cstring(path)?;
        let used = unsafe { freaky_kv_load(self.ptr, cpath.as_ptr()) };
        if used < 0 {
            bail!("{}", last_error());
        }
        Ok(used)
    }

    /// Generate after `prompt`, of which the first `kv_prefix_keep` tokens are already
    /// cached. Setting `cancel` stops it at the next prefill chunk or token.
    pub fn generate_ar<F>(
        &mut self,
        prompt: &[i32],
        kv_prefix_keep: i32,
        params: &FreakyGenParams,
        cancel: &AtomicBool,
        on_token: F,
    ) -> Result<FreakyGenStats>
    where
        F: FnMut(i32, i32) -> bool, // return true to continue, false to stop
    {
        extern "C" fn tramp<F: FnMut(i32, i32) -> bool>(tid: i32, lp: i32, ud: *mut c_void) -> c_int {
            let state = unsafe { &mut *(ud as *mut Guarded<F>) };
            state.run(|f| f(tid, lp))
        }
        let n_prompt = i32::try_from(prompt.len())?;
        let raw = RawGenParams::new(params, Some(cancel));
        let mut state = Guarded::new(on_token);
        let mut stats = FreakyGenStats::default();
        let rc = unsafe {
            freaky_generate_ar(
                self.ptr,
                prompt.as_ptr(),
                n_prompt,
                kv_prefix_keep,
                &raw,
                Some(tramp::<F>),
                (&mut state as *mut Guarded<F>).cast(),
                &mut stats,
            )
        };
        state.finish();
        if rc < 0 {
            bail!("{}", last_error());
        }
        Ok(stats)
    }

    /// Bound reasoning independently of the answer limit. A callback stop can leave
    /// the last emitted token outside the KV; the continuation includes it either way.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_chat_ar(
        &mut self, prompt: &[i32], prefix_keep: i32, params: &FreakyGenParams, cancel: &AtomicBool,
        tok: &crate::tokenizer::FreakyTokenizer, prefilled: bool, budget: usize,
        emit: impl FnMut(i32) -> bool,
    ) -> Result<FreakyGenStats> {
        self.generate_chat(prompt, prefix_keep, params, cancel, tok, prefilled, budget, emit, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_chat_basil(
        &mut self, prompt: &[i32], params: &FreakyGenParams, cancel: &AtomicBool,
        tok: &crate::tokenizer::FreakyTokenizer, prefilled: bool, budget: usize,
        emit: impl FnMut(i32) -> bool, mut preview: impl FnMut(DiffusionFrame) -> bool,
    ) -> Result<FreakyGenStats> {
        self.generate_chat(prompt, 0, params, cancel, tok, prefilled, budget, emit, Some(&mut preview))
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_chat(
        &mut self, prompt: &[i32], prefix_keep: i32, params: &FreakyGenParams, cancel: &AtomicBool,
        tok: &crate::tokenizer::FreakyTokenizer, prefilled: bool, budget: usize,
        mut emit: impl FnMut(i32) -> bool, mut preview: Option<&mut dyn FnMut(DiffusionFrame) -> bool>,
    ) -> Result<FreakyGenStats> {
        let is_basil = preview.is_some();
        let mut generate = |eng: &mut Self, ids: &[i32], keep, params: &FreakyGenParams, emit: &mut dyn FnMut(i32) -> bool| {
            if let Some(preview) = preview.as_deref_mut() {
                eng.generate_basil(ids, params, cancel, emit, preview)
            } else {
                eng.generate_ar(ids, keep, params, cancel, |id, _| emit(id))
            }
        };
        let (Some(open), Some(close)) = (tok.token_id("<think>"), tok.token_id("</think>")) else {
            return generate(self, prompt, prefix_keep, params, &mut emit);
        };
        if budget == 0 {
            return generate(self, prompt, prefix_keep, params, &mut emit);
        }
        let mut limit = ReasoningLimit { open, close, active: prefilled, remaining: budget, closing: false };
        let mut first_ids = Vec::new();
        let mut answer_count = 0;
        let mut caller_stopped = false;
        let mut first_params = params.clone();
        first_params.max_new_tokens += budget as i32 + 2;
        let mut stats = generate(self, prompt, prefix_keep, &first_params, &mut |id| {
            first_ids.push(id);
            caller_stopped = !emit(id);
            if !limit.observe(id) {
                answer_count += 1;
            }
            !caller_stopped && !limit.closing && answer_count < params.max_new_tokens
        })?;
        if caller_stopped || cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(stats);
        }
        if answer_count == params.max_new_tokens {
            stats.stop_reason = 1; // FREAKY_STOP_MAX_TOKENS
        }
        if !limit.should_force_close(answer_count, !first_ids.is_empty()) {
            return Ok(stats);
        }

        let closing = if first_ids.last().is_some_and(|&id| tok.decode_token(id).ends_with('\n')) {
            "</think>\n\n"
        } else {
            "\n</think>\n\n"
        };
        let closing = tok.encode_without_prefix(closing);
        let cap = self.kv_capacity().max(0) as usize;
        if !continuation_fits_context(prompt.len(), first_ids.len(), closing.len(), cap) {
            return Ok(stats);
        }
        let mut continued = Vec::with_capacity(prompt.len() + first_ids.len() + closing.len());
        continued.extend_from_slice(prompt);
        continued.extend(first_ids);
        continued.extend_from_slice(&closing);
        // The cache may hold an accepted draft token the callback never saw: reuse only what
        // was reported, so the continuation can place the closing delimiter right after it.
        let keep = if is_basil {
            // Diffusion restarts from a fresh, block-aligned prompt.
            if !closing.iter().copied().all(&mut emit) { return Ok(stats); }
            0
        } else {
            let cached = self.kv_used();
            let keep = reusable_prefix(cached, continued.len() - closing.len());
            if cached > keep {
                self.kv_remove_range(keep, cached)?;
            }
            keep
        };
        let mut answer_params = params.clone();
        answer_params.max_new_tokens -= answer_count;
        let mut show_closing = !is_basil;
        let mut answer = generate(self, &continued, keep, &answer_params, &mut |id| {
            if show_closing {
                show_closing = false;
                if !closing.iter().copied().all(&mut emit) { return false; }
            }
            emit(id)
        })?;
        // Even an immediate EOS may have cached the closing delimiter; report it to
        // the caller so its KV mirror includes exactly the prefilled continuation.
        if show_closing && answer.kv_used_tokens as usize > continued.len() - closing.len() {
            let written = (answer.kv_used_tokens as usize).min(continued.len()) - (continued.len() - closing.len());
            for id in closing.iter().copied().take(written) { emit(id); }
        }
        answer.prompt_tokens = stats.prompt_tokens;
        answer.generated_tokens += stats.generated_tokens;
        answer.prefill_tokens += stats.prefill_tokens;
        answer.prefill_ms += stats.prefill_ms;
        answer.decode_ms += stats.decode_ms;
        answer.forward_passes += stats.forward_passes;
        answer.kv_compactions += stats.kv_compactions;
        answer.tokens_per_sec = if answer.decode_ms > 0.0 {
            answer.generated_tokens as f64 * 1000.0 / answer.decode_ms
        } else { 0.0 };
        Ok(answer)
    }

    pub fn generate_basil<FT, FD>(
        &mut self,
        prompt: &[i32],
        params: &FreakyGenParams,
        cancel: &AtomicBool,
        on_commit: FT,
        on_diffusion: FD,
    ) -> Result<FreakyGenStats>
    where
        FT: FnMut(i32) -> bool,
        FD: FnMut(DiffusionFrame) -> bool,
    {
        struct State<FT, FD> {
            on_commit: FT,
            on_diffusion: FD,
        }
        extern "C" fn commit_tramp<FT: FnMut(i32) -> bool, FD: FnMut(DiffusionFrame) -> bool>(
            tid: i32,
            _lp: i32,
            ud: *mut c_void,
        ) -> c_int {
            let st = unsafe { &mut *(ud as *mut Guarded<State<FT, FD>>) };
            st.run(|s| (s.on_commit)(tid))
        }
        extern "C" fn diff_tramp<FT: FnMut(i32) -> bool, FD: FnMut(DiffusionFrame) -> bool>(
            toks: *const i32,
            conf: *const f32,
            frozen: *const u8,
            len: i32,
            block_idx: i32,
            step: i32,
            committed: i32,
            ud: *mut c_void,
        ) -> c_int {
            let st = unsafe { &mut *(ud as *mut Guarded<State<FT, FD>>) };
            let n = len.max(0) as usize;
            if n == 0 || toks.is_null() || conf.is_null() || frozen.is_null() {
                return 0;
            }
            let frame = DiffusionFrame {
                tokens: unsafe { std::slice::from_raw_parts(toks, n) }.to_vec(),
                conf: unsafe { std::slice::from_raw_parts(conf, n) }.to_vec(),
                frozen: unsafe { std::slice::from_raw_parts(frozen, n) }.to_vec(),
                block_index: block_idx,
                step,
                committed_so_far: committed,
            };
            st.run(|s| (s.on_diffusion)(frame))
        }

        let n_prompt = i32::try_from(prompt.len())?;
        let raw = RawGenParams::new(params, Some(cancel));
        let mut st = Guarded::new(State { on_commit, on_diffusion });
        let mut stats = FreakyGenStats::default();
        let rc = unsafe {
            freaky_generate_basil(
                self.ptr,
                prompt.as_ptr(),
                n_prompt,
                &raw,
                Some(commit_tramp::<FT, FD>),
                Some(diff_tramp::<FT, FD>),
                (&mut st as *mut Guarded<State<FT, FD>>).cast(),
                &mut stats,
            )
        };
        st.finish();
        if rc < 0 {
            bail!("{}", last_error());
        }
        Ok(stats)
    }
}

pub fn set_num_threads(n: i32) {
    unsafe { freaky_set_num_threads(n) };
}

pub fn get_num_threads() -> i32 {
    unsafe { freaky_get_num_threads() }
}

pub fn benchmark_simd(n_threads: i32) -> f64 {
    unsafe { freaky_benchmark_simd(n_threads) }
}

pub fn run_cpp_self_tests() -> (i32, String) {
    let mut buf = vec![0 as c_char; 4096];
    let fails = unsafe { freaky_run_self_tests(buf.as_mut_ptr(), buf.len()) };
    (fails, cstr_buf_to_string(&buf))
}
