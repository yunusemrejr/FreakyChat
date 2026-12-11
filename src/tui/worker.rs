//! The engine thread: owns the model, the tokenizer and the KV cache, and serves
//! commands from the UI thread over a channel.

use crate::context::HostTelemetry;
use crate::ffi::{CpuInfo, Engine, FreakyGenParams, FreakyGenStats, ModelInfo, benchmark_simd, run_cpp_self_tests};
use crate::hf::{
    CatalogEntry, DownloadProgress, HfInspectResult, LocalModel, ModelFormat, download_hf_files,
    inspect_hf_repo, scan_local_models,
};
use crate::session::{CTX_STEP, KvStore, Notice, Prepared, Session, ThinkTokens, TurnError, TurnRequest};
use crate::store;
use crate::tokenizer::{ChatFormat, ChatPieces, ChatTurn, FreakyTokenizer, StreamDecoder, TEMPLATE_FALLBACK};
use anyhow::{Context as _, Result, bail};
use serde::{Deserialize, Serialize};
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::thread;

/// Name of the engine thread; the UI's panic hook stays quiet for it because a panic
/// here is caught and reported as [`WorkerEvent::Fatal`].
pub const WORKER_THREAD: &str = "freaky-worker";

/// The context never grows past this by itself: attention cost rises with every cached token.
const AUTO_CTX_CEILING: usize = 16384;
/// Memory left free for the rest of the machine when the context grows.
const RAM_RESERVE_BYTES: u64 = 6 << 30;
/// A KV snapshot larger than this is not written at exit.
const SNAPSHOT_MAX_BYTES: u64 = 3 << 29;
const SNAPSHOT_VERSION: u32 = 2;
/// Names the KV file of the last chat and says which chat, revision and model it belongs to.
const SNAPSHOT_MANIFEST: &str = "last.kv.json";

pub enum WorkerCmd {
    LoadLocal {
        model: LocalModel,
        n_ctx: i32,
        kv_quant: i32,
        basil_quant: i32,
        n_threads: i32,
    },
    /// Generate a reply to the last turn. `epoch` must change whenever the conversation
    /// was edited other than by appending turns (clear, load, regenerate).
    Generate {
        turns: Vec<ChatTurn>,
        epoch: u64,
        enable_thinking: bool,
        think_budget: usize,
        temperature_override: Option<f32>,
        auto_ctx: bool,
        params: FreakyGenParams,
    },
    /// Drop the oldest turns from the cached context until at most `keep_tokens` remain.
    TrimKv {
        keep_tokens: usize,
    },
    ResizeKv {
        new_ctx: i32,
        kv_quant: i32,
    },
    ClearKv,
    /// Write the cached context of chat `chat_id` into `dir` so a resume need not refill it.
    /// `stamp` is the save time of the chat file written with it: a snapshot is only
    /// restored next to exactly that revision of the chat.
    SaveSnapshot {
        chat_id: u64,
        stamp: u64,
        dir: PathBuf,
    },
    /// Restore the snapshot in `dir` if it belongs to this revision of chat `chat_id` and
    /// to the loaded model.
    RestoreSnapshot {
        chat_id: u64,
        stamp: u64,
        epoch: u64,
        dir: PathBuf,
    },
    RunBench { threads: i32 },
    PullCatalog {
        entry: CatalogEntry,
    },
    PullRepo {
        repo_id: String,
        cpu: CpuInfo,
    },
    InspectRepo {
        repo_id: String,
        cpu: CpuInfo,
    },
    SearchHf {
        query: String,
    },
    Shutdown,
}

pub enum WorkerEvent {
    Status(String),
    Info(String),
    BenchResult(String),
    ModelUnloaded,
    GenError(String),
    /// The turn was not started and nothing changed: the message does not fit the context.
    TurnRejected(String),
    /// What the context manager did (grew, dropped old turns, restored a snapshot).
    Context(String),
    /// A command panicked. The thread keeps serving, the cached context was dropped.
    Fatal(String),
    ModelLoaded {
        info: ModelInfo,
        display_name: String,
    },
    LoadProgress(f32, String),
    Token(String),
    DiffusionStep {
        tokens: Vec<String>,
        conf: Vec<f32>,
        frozen: Vec<u8>,
        block_index: i32,
        step: i32,
    },
    GenerationDone {
        full_text: String,
        stats: FreakyGenStats,
        model_label: String,
    },
    KvUpdated {
        used: i32,
        capacity: i32,
    },
    DownloadTick(DownloadProgress),
    DownloadFinished {
        repo_id: String,
        local_models: Vec<LocalModel>,
    },
    InspectResult(HfInspectResult),
    Error(String),
}

/// The loaded engine's KV cache, as the session policy sees it.
struct EngineKv<'a> {
    eng: &'a mut Engine,
    quant: i32,
}

impl KvStore for EngineKv<'_> {
    fn capacity(&self) -> usize {
        self.eng.kv_capacity().max(0) as usize
    }

    fn remove_range(&mut self, start: usize, end: usize) -> Result<()> {
        self.eng.kv_remove_range(i32::try_from(start)?, i32::try_from(end)?).map(|_| ())
    }

    fn resize(&mut self, new_ctx: usize) -> Result<usize> {
        Ok(self.eng.kv_resize(i32::try_from(new_ctx)?, self.quant)?.max(0) as usize)
    }
}

/// A context of fixed size with nothing cached: fits a prompt by dropping old turns only.
/// Basil rebuilds its cache every turn, so its prompt is budgeted this way.
struct FixedContext(usize);

impl KvStore for FixedContext {
    fn capacity(&self) -> usize {
        self.0
    }

    fn remove_range(&mut self, _start: usize, _end: usize) -> Result<()> {
        Ok(())
    }

    fn resize(&mut self, _new_ctx: usize) -> Result<usize> {
        bail!("this context cannot grow")
    }
}

/// Describes a KV snapshot file: which chat and model it belongs to and what it holds.
#[derive(Serialize, Deserialize)]
struct SnapshotMeta {
    version: u32,
    chat_id: u64,
    stamp: u64,
    model_path: PathBuf,
    kv_file: String,
    session: Session,
}

struct Loaded {
    engine: Engine,
    tokenizer: FreakyTokenizer,
    chat_format: Option<ChatFormat>,
    sampling: FreakyGenParams,
    info: ModelInfo,
    name: String,
    path: PathBuf,
}

struct Worker {
    loaded: Option<Loaded>,
    session: Session,
    ev_tx: Sender<WorkerEvent>,
    cancel: Arc<AtomicBool>,
}

pub fn spawn_worker(
    cmd_rx: Receiver<WorkerCmd>,
    ev_tx: Sender<WorkerEvent>,
    cancel_flag: Arc<AtomicBool>,
) -> std::io::Result<thread::JoinHandle<()>> {
    thread::Builder::new()
        .name(WORKER_THREAD.into())
        .spawn(move || {
            let mut worker = Worker { loaded: None, session: Session::default(), ev_tx, cancel: cancel_flag };
            while let Ok(cmd) = cmd_rx.recv() {
                if matches!(cmd, WorkerCmd::Shutdown) {
                    break;
                }
                let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| worker.handle(cmd)));
                if let Err(payload) = run {
                    worker.recover_from_panic(payload.as_ref());
                }
            }
        })
}

fn panic_text(payload: &(dyn std::any::Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("unknown panic")
}

fn notice_text(notice: &Notice) -> String {
    match notice {
        Notice::Grew { from, to } => format!("Context grew from {from} to {to} tokens"),
        Notice::Evicted { turns, tokens } => {
            format!("Context full: dropped the {turns} oldest turns ({tokens} tokens) from the model's memory")
        }
    }
}

/// Cache bytes per token of the loaded model, and the memory free right now.
fn kv_budget(eng: &Engine) -> Option<(u64, u64)> {
    let capacity = eng.kv_capacity().max(0) as u64;
    if capacity == 0 {
        return None;
    }
    let per_token = (eng.kv_bytes() / capacity).max(1);
    let avail = (HostTelemetry::sample().avail_ram_gb * (1u64 << 30) as f64) as u64;
    Some((per_token, avail))
}

/// The largest cache, in tokens, that fits in `avail` bytes beside the reserve. Resizing
/// allocates the new cache before it frees the old one, so the whole new size has to fit.
fn affordable_ctx(per_token: u64, avail: u64) -> usize {
    (avail.saturating_sub(RAM_RESERVE_BYTES) / per_token.max(1)) as usize
}

/// How large the cache may grow now, given free memory.
fn grow_limit(eng: &Engine, info: &ModelInfo) -> usize {
    let Some((per_token, avail)) = kv_budget(eng) else { return 0 };
    let limit = affordable_ctx(per_token, avail).min(AUTO_CTX_CEILING).min(info.max_context.max(0) as usize);
    limit / CTX_STEP * CTX_STEP
}

impl Worker {
    fn send(&self, ev: WorkerEvent) {
        // The UI may already be gone at shutdown; there is nobody left to tell.
        let _ = self.ev_tx.send(ev);
    }

    fn send_kv(&self) {
        if let Some(l) = &self.loaded {
            self.send(WorkerEvent::KvUpdated { used: l.engine.kv_used(), capacity: l.engine.kv_capacity() });
        }
    }

    /// Drop the cached context: its content no longer matches what the session records.
    fn drop_cache(&mut self) {
        self.session.invalidate();
        if let Some(l) = &mut self.loaded {
            l.engine.kv_clear();
        }
        self.send_kv();
    }

    fn recover_from_panic(&mut self, payload: &(dyn std::any::Any + Send)) {
        self.drop_cache();
        self.send(WorkerEvent::Fatal(format!("Engine thread error: {}", panic_text(payload))));
    }

    fn handle(&mut self, cmd: WorkerCmd) {
        match cmd {
            WorkerCmd::Shutdown => {}
            WorkerCmd::RunBench { threads } => {
                let (fails, report) = run_cpp_self_tests();
                let gflops = benchmark_simd(threads);
                self.send(WorkerEvent::BenchResult(format!("C++20 SIMD Kernel Self-Test (fails={fails}) · Zen3 Q4_0 matvec ({threads} threads): {gflops:.2} GFLOP/s\n{}", report.trim())));
            }
            WorkerCmd::ClearKv => {
                self.session.reset();
                if let Some(l) = &mut self.loaded {
                    l.engine.kv_clear();
                }
                self.send_kv();
            }
            WorkerCmd::TrimKv { keep_tokens } => self.trim(keep_tokens),
            WorkerCmd::ResizeKv { new_ctx, kv_quant } => {
                let Some(l) = &mut self.loaded else { return };
                // An oversized cache is refused up front: the allocation would get the whole app killed.
                if let Some((per_token, avail)) = kv_budget(&l.engine)
                    && usize::try_from(new_ctx).is_ok_and(|n| n > affordable_ctx(per_token, avail))
                {
                    let fits = affordable_ctx(per_token, avail) / CTX_STEP * CTX_STEP;
                    self.send(WorkerEvent::Error(format!(
                        "A context of {new_ctx} tokens needs {:.1} GB of memory and only {:.1} GB can be spared. The largest that fits now is {fits}.",
                        per_token as f64 * new_ctx as f64 / (1u64 << 30) as f64,
                        avail.saturating_sub(RAM_RESERVE_BYTES) as f64 / (1u64 << 30) as f64,
                    )));
                    self.send_kv();
                    return;
                }
                match l.engine.kv_resize(new_ctx, kv_quant) {
                    Ok(_) => {
                        l.info = l.engine.info();
                        self.session.after_resize(l.engine.kv_used().max(0) as usize);
                        self.send_kv();
                    }
                    Err(e) => self.send(WorkerEvent::Error(format!("Context resize failed: {e}"))),
                }
            }
            WorkerCmd::SaveSnapshot { chat_id, stamp, dir } => {
                if let Err(e) = self.save_snapshot(chat_id, stamp, &dir) {
                    self.send(WorkerEvent::Error(format!("Cached context not saved: {e:#}")));
                }
            }
            WorkerCmd::RestoreSnapshot { chat_id, stamp, epoch, dir } => match self.restore_snapshot(chat_id, stamp, epoch, &dir) {
                Ok(0) => {}
                Ok(tokens) => {
                    self.send_kv();
                    self.send(WorkerEvent::Context(format!("Restored {tokens} cached tokens: no refill needed")));
                }
                Err(e) => self.send(WorkerEvent::Context(format!("Cached context not restored ({e:#}); it is refilled on the next message"))),
            },
            WorkerCmd::LoadLocal { model, n_ctx, kv_quant, basil_quant, n_threads } => {
                self.load(model, n_ctx, kv_quant, basil_quant, n_threads)
            }
            WorkerCmd::Generate { turns, epoch, enable_thinking, think_budget, temperature_override, auto_ctx, params } => {
                self.generate(turns, epoch, enable_thinking, think_budget, temperature_override, auto_ctx, params)
            }
        WorkerCmd::InspectRepo { repo_id, cpu } => {
            let _ = self.ev_tx.send(WorkerEvent::Status(format!("Inspecting {repo_id} on HuggingFace…")));
            match inspect_hf_repo(&repo_id, &cpu) {
                Ok(res) => { let _ = self.ev_tx.send(WorkerEvent::InspectResult(res)); }
                Err(e) => { let _ = self.ev_tx.send(WorkerEvent::Error(format!("HF inspect failed: {e}"))); }
            }
        }
        WorkerCmd::SearchHf { query } => {
            let _ = self.ev_tx.send(WorkerEvent::Status(format!("Searching HuggingFace for '{query}'…")));
            match crate::hf::search_hf_models(&query, 8) {
                Ok(hits) => {
                    let summary = if hits.is_empty() {
                        format!("No HuggingFace models matched '{query}'.")
                    } else {
                        let lines: Vec<String> = hits
                            .into_iter()
                            .map(|(id, tags)| {
                                let tag = if tags.iter().any(|t| t == "basil_duodit") {
                                    "[Basil]"
                                } else if tags.iter().any(|t| t == "gguf") {
                                    "[GGUF]"
                                } else {
                                    "[HF]"
                                };
                                format!("  {id} {tag}")
                            })
                            .collect();
                        format!("HuggingFace results for '{query}' (use /inspect or /pull):\n{}", lines.join("\n"))
                    };
                    let _ = self.ev_tx.send(WorkerEvent::Status(format!("Found results for '{query}'")));
                    let _ = self.ev_tx.send(WorkerEvent::Info(summary));
                }
                Err(e) => { let _ = self.ev_tx.send(WorkerEvent::Error(format!("HF search failed: {e}"))); }
            }
        }
        WorkerCmd::PullCatalog { entry } => {
            let _ = self.ev_tx.send(WorkerEvent::Status(format!("Pulling {} from HuggingFace…", entry.repo_id)));
            let tx_p = self.ev_tx.clone();
            match download_hf_files(&entry.repo_id, &entry.files, |prog| {
                let _ = tx_p.send(WorkerEvent::DownloadTick(prog));
            }) {
                Ok(_) => {
                    let locals = scan_local_models();
                    let _ = self.ev_tx.send(WorkerEvent::DownloadFinished {
                        repo_id: entry.repo_id,
                        local_models: locals,
                    });
                }
                Err(e) => {
                    let _ = self.ev_tx.send(WorkerEvent::Error(format!("Download failed: {e}")));
                }
            }
        }
        WorkerCmd::PullRepo { repo_id, cpu } => {
            let _ = self.ev_tx.send(WorkerEvent::Status(format!("Checking compatibility for {repo_id}…")));
            match inspect_hf_repo(&repo_id, &cpu) {
                Ok(insp) => {
                    let _ = self.ev_tx.send(WorkerEvent::InspectResult(insp.clone()));
                    if !insp.compat.is_supported() || insp.recommended_files.is_empty() {
                        let _ = self.ev_tx.send(WorkerEvent::Error(format!(
                            "Blocked download: {} — {}",
                            insp.compat.label(),
                            insp.notes
                        )));
                        return;
                    }
                    let tx_p = self.ev_tx.clone();
                    match download_hf_files(&insp.repo_id, &insp.recommended_files, |prog| {
                        let _ = tx_p.send(WorkerEvent::DownloadTick(prog));
                    }) {
                        Ok(_) => {
                            let locals = scan_local_models();
                            let _ = self.ev_tx.send(WorkerEvent::DownloadFinished {
                                repo_id: insp.repo_id,
                                local_models: locals,
                            });
                        }
                        Err(e) => {
                            let _ = self.ev_tx.send(WorkerEvent::Error(format!("Download failed: {e}")));
                        }
                    }
                }
                Err(e) => {
                    let _ = self.ev_tx.send(WorkerEvent::Error(format!("HF inspect failed: {e}")));
                }
            }
        }
        }
    }

    fn load(&mut self, model: LocalModel, n_ctx: i32, kv_quant: i32, basil_quant: i32, n_threads: i32) {
        self.send(WorkerEvent::Status(format!("Loading {}…", model.display_name)));
        // Free the old model before mapping the new one: both may not fit in memory.
        self.loaded = None;
        self.session.reset();

        let res: Result<(Engine, FreakyTokenizer)> = (|| match model.format {
            ModelFormat::Gguf => {
                let eng = Engine::load_gguf(&model.path, n_ctx, kv_quant, n_threads)?;
                let tok_json = eng
                    .export_gguf_tokenizer_json()
                    .ok_or_else(|| anyhow::anyhow!("GGUF missing embedded tokenizer"))?;
                let tok = FreakyTokenizer::from_gguf_json(&tok_json)?;
                Ok((eng, tok))
            }
            ModelFormat::BasilDiffusion => {
                let tx_p = self.ev_tx.clone();
                let eng = Engine::load_basil(&model.path, n_ctx, basil_quant, n_threads, |p, stage| {
                    let _ = tx_p.send(WorkerEvent::LoadProgress(p, stage.to_string()));
                })?;
                let tok_path = if model.path.join("tokenizer/tokenizer.json").is_file() {
                    model.path.join("tokenizer/tokenizer.json")
                } else {
                    model.path.join("tokenizer.json")
                };
                let tok = FreakyTokenizer::from_hf_tokenizer_json(&tok_path)?;
                Ok((eng, tok))
            }
        })();

        match res {
            Ok((engine, tokenizer)) => {
                let info = engine.info();
                self.send(WorkerEvent::ModelLoaded {
                    info: info.clone(),
                    display_name: model.display_name.clone(),
                });
                let chat_format = match tokenizer.chat_for_model(&info.arch_name, None) {
                    Ok(format) => Some(format),
                    Err(_) => {
                        self.send(WorkerEvent::Info(TEMPLATE_FALLBACK.into()));
                        None
                    }
                };
                let mut sampling = FreakyGenParams::default();
                if info.is_diffusion {
                    sampling.temperature = 0.0;
                } else if sampling.read_gguf_sampling(&model.path).is_err() {
                    self.send(WorkerEvent::Info("Could not read model sampling settings; using defaults.".into()));
                }
                self.loaded = Some(Loaded { engine, tokenizer, chat_format, sampling, info, name: model.display_name, path: model.path });
            }
            Err(e) => {
                self.send(WorkerEvent::ModelUnloaded);
                self.send(WorkerEvent::Error(format!("Load failed: {e}")));
            }
        }
    }

    fn trim(&mut self, keep_tokens: usize) {
        let Some(l) = &mut self.loaded else { return };
        if l.info.is_diffusion {
            self.send(WorkerEvent::Context("This model rebuilds its context every turn: nothing to drop".into()));
            return;
        }
        let mut kv = EngineKv { eng: &mut l.engine, quant: l.info.kv_quant };
        match self.session.trim_to(&mut kv, keep_tokens) {
            Ok((0, _)) => self.send(WorkerEvent::Context("Nothing to drop: the context holds one exchange or less".into())),
            Ok((turns, tokens)) => {
                self.send_kv();
                self.send(WorkerEvent::Info(notice_text(&Notice::Evicted { turns, tokens })));
            }
            Err(e) => {
                self.drop_cache();
                self.send(WorkerEvent::Error(format!("Context trim failed, cache cleared: {e}")));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn generate(&mut self, turns: Vec<ChatTurn>, epoch: u64, enable_thinking: bool, think_budget: usize, temperature_override: Option<f32>, auto_ctx: bool, mut params: FreakyGenParams) {
        let Some(l) = &mut self.loaded else {
            self.send(WorkerEvent::GenError("No model loaded. Run /models to load or pull one.".into()));
            return;
        };
        if turns.is_empty() {
            self.send(WorkerEvent::GenError("Nothing to answer: the conversation is empty.".into()));
            return;
        }
        let tok = &l.tokenizer;
        let is_diffusion = l.info.is_diffusion;
        let think_budget = if enable_thinking { think_budget.min(4096) } else { 0 };
        params.temperature = temperature_override.unwrap_or(l.sampling.temperature);
        params.top_p = l.sampling.top_p;
        params.top_k = l.sampling.top_k;
        let pieces = l.chat_format.as_ref().map_or_else(
            || tok.chat_pieces(is_diffusion, enable_thinking),
            |format| format.pieces(tok, enable_thinking),
        );
        let n_stops = pieces.stop_ids.len().min(params.stop_tokens.len());
        params.stop_tokens[..n_stops].copy_from_slice(&pieces.stop_ids[..n_stops]);
        params.n_stop_tokens = n_stops as i32;
        if params.max_new_tokens <= 0 {
            params.max_new_tokens = FreakyGenParams::default().max_new_tokens;
        }

        let format = l.chat_format.as_ref();
        let encode_turn = |i: usize| {
            let turn = &turns[i];
            let tokens = format.map_or_else(|| tok.encode_turn(turn, is_diffusion), |f| f.encode_turn(tok, turn, is_diffusion));
            (tokens, turn.role == "assistant")
        };
        let request = |grow_limit: usize| TurnRequest {
            epoch,
            turn_count: turns.len(),
            encode_turn: &encode_turn,
            head: &pieces.head,
            assistant_open: &pieces.assistant_open,
            assistant_close: &pieces.assistant_close,
            max_new: params.max_new_tokens as usize + think_budget,
            grow_limit,
        };

        // Fit the turn into the context before anything is shown or computed.
        let prepared = if is_diffusion {
            let mut context = FixedContext(l.engine.kv_capacity().max(0) as usize);
            Session::default().prepare(&mut context, &request(0))
        } else {
            let limit = if auto_ctx { grow_limit(&l.engine, &l.info) } else { 0 };
            let mut kv = EngineKv { eng: &mut l.engine, quant: l.info.kv_quant };
            self.session.prepare(&mut kv, &request(limit))
        };
        let prepared = match prepared {
            Ok(p) => p,
            Err(e @ TurnError::TooLong { .. }) => {
                self.send(WorkerEvent::TurnRejected(e.to_string()));
                return;
            }
            Err(e @ TurnError::Kv(_)) => {
                self.drop_cache();
                self.send(WorkerEvent::GenError(format!("{e}. The cache was cleared; send the message again.")));
                return;
            }
        };
        if !prepared.notices.is_empty() {
            l.info = l.engine.info();
            let _ = self.ev_tx.send(WorkerEvent::KvUpdated { used: l.engine.kv_used(), capacity: l.engine.kv_capacity() });
            for notice in &prepared.notices {
                // Dropped turns change what the model remembers: that belongs in the chat.
                let text = notice_text(notice);
                let _ = self.ev_tx.send(match notice {
                    Notice::Evicted { .. } => WorkerEvent::Info(text),
                    Notice::Grew { .. } => WorkerEvent::Context(text),
                });
            }
        }

        let shown_prefix = if pieces.prefilled_think { "<think>\n" } else { "" };
        if !shown_prefix.is_empty() {
            let _ = self.ev_tx.send(WorkerEvent::Token(shown_prefix.into()));
        }
        let mut decoder = StreamDecoder::default();
        let mut gen_ids: Vec<i32> = Vec::new();
        let cancel = &*self.cancel;
        let tx = &self.ev_tx;
        let result = if is_diffusion {
            l.engine.generate_chat_basil(
                &prepared.prompt,
                &params,
                cancel,
                tok,
                pieces.prefilled_think,
                think_budget,
                |tid| {
                    gen_ids.push(tid);
                    let piece = decoder.push(tok, tid);
                    if !piece.is_empty() {
                        let _ = tx.send(WorkerEvent::Token(piece));
                    }
                    !cancel.load(Ordering::Relaxed)
                },
                |frame| {
                    let mut preview_decoder = StreamDecoder::default();
                    let strs: Vec<String> = frame
                        .tokens
                        .iter()
                        .map(|&tid| {
                            let s = preview_decoder.push(tok, tid);
                            if s.is_empty() { "·".into() } else { s }
                        })
                        .collect();
                    let _ = tx.send(WorkerEvent::DiffusionStep {
                        tokens: strs,
                        conf: frame.conf,
                        frozen: frame.frozen,
                        block_index: frame.block_index,
                        step: frame.step,
                    });
                    !cancel.load(Ordering::Relaxed)
                },
            )
        } else {
            l.engine.generate_chat_ar(&prepared.prompt, prepared.prefix_keep as i32, &params, cancel, tok, pieces.prefilled_think, think_budget, |tid| {
                gen_ids.push(tid);
                let piece = decoder.push(tok, tid);
                if !piece.is_empty() {
                    let _ = tx.send(WorkerEvent::Token(piece));
                }
                true
            })
        };

        let stats = match result {
            Ok(stats) => stats,
            Err(e) => {
                self.drop_cache();
                self.send(WorkerEvent::GenError(format!("Generation failed: {e}")));
                return;
            }
        };
        let tail = decoder.flush(tok);
        if !tail.is_empty() {
            let _ = self.ev_tx.send(WorkerEvent::Token(tail));
        }
        let full_text = format!("{shown_prefix}{}", tok.decode(&gen_ids));
        let model_label = l.name.clone();
        if !is_diffusion
            && let Err(e) = record_reply(&mut self.session, l, &prepared, &pieces, &gen_ids)
        {
            self.drop_cache();
            self.send(WorkerEvent::Context(format!("Cached context dropped ({e}); it is refilled on the next message")));
        }
        self.send_kv();
        self.send(WorkerEvent::GenerationDone { full_text, stats, model_label });
    }

    /// Write the cached context to `dir`, replacing the previous snapshot. Without a
    /// cached conversation there is nothing worth keeping and the old snapshot is removed.
    fn save_snapshot(&mut self, chat_id: u64, stamp: u64, dir: &Path) -> Result<()> {
        // The cache is derived from a private conversation: owner-only directory and files.
        std::fs::DirBuilder::new().recursive(true).mode(0o700).create(dir).with_context(|| format!("creating {}", dir.display()))?;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)).with_context(|| format!("restricting {}", dir.display()))?;
        let manifest = dir.join(SNAPSHOT_MANIFEST);
        // The manifest goes first: a KV file that no manifest names is never loaded.
        remove_if_present(&manifest)?;
        let kv_file = self.write_kv_file(dir)?;
        remove_kv_files_except(dir, kv_file.as_deref())?;
        let Some(kv_file) = kv_file else { return Ok(()) };
        let Some(l) = &self.loaded else { return Ok(()) };
        let meta = SnapshotMeta {
            version: SNAPSHOT_VERSION,
            chat_id,
            stamp,
            model_path: l.path.clone(),
            kv_file,
            session: std::mem::take(&mut self.session),
        };
        let written = serde_json::to_vec(&meta).map_err(anyhow::Error::from).and_then(|json| store::write_atomic(&manifest, &json));
        self.session = meta.session;
        written
    }

    /// Save the cache under a name of its own and return that name; `None` when there is
    /// nothing to save (no model, a diffusion model, an empty or oversized cache).
    fn write_kv_file(&mut self, dir: &Path) -> Result<Option<String>> {
        let Some(l) = &mut self.loaded else { return Ok(None) };
        let keep = self.session.kv_len();
        let capacity = l.engine.kv_capacity().max(1) as u64;
        let bytes = l.engine.kv_bytes() / capacity * keep as u64;
        if l.info.is_diffusion || keep == 0 || bytes > SNAPSHOT_MAX_BYTES {
            return Ok(None);
        }
        // The cache may hold tokens past what the session keeps (a reply that is refilled
        // exactly next turn); the snapshot must hold exactly what the session records.
        let used = l.engine.kv_used().max(0) as usize;
        if used > keep {
            l.engine.kv_remove_range(i32::try_from(keep)?, i32::try_from(used)?)?;
        }
        if l.engine.kv_used().max(0) as usize != keep {
            let found = l.engine.kv_used();
            self.drop_cache();
            bail!("the cache holds {found} tokens where the session expects {keep}");
        }
        let name = format!("last-{:016x}.kv", store::new_chat_id());
        let path = dir.join(&name);
        l.engine.kv_save(&path)?;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).with_context(|| format!("restricting {}", path.display()))?;
        Ok(Some(name))
    }

    /// Load the snapshot in `dir` when it belongs to this chat and model. Returns the
    /// number of restored tokens; 0 when there is no snapshot for this chat.
    fn restore_snapshot(&mut self, chat_id: u64, stamp: u64, epoch: u64, dir: &Path) -> Result<usize> {
        let manifest = dir.join(SNAPSHOT_MANIFEST);
        let Some(l) = &mut self.loaded else { return Ok(0) };
        let json = match std::fs::read(&manifest) {
            Ok(json) => json,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(e) => return Err(e).with_context(|| format!("reading {}", manifest.display())),
        };
        let meta: SnapshotMeta = serde_json::from_slice(&json).context("snapshot description is damaged")?;
        if meta.version != SNAPSHOT_VERSION
            || meta.chat_id != chat_id
            || meta.stamp != stamp
            || meta.model_path != l.path
            || l.info.is_diffusion
        {
            return Ok(0);
        }
        if !is_kv_file_name(&meta.kv_file) {
            bail!("snapshot description names an unexpected file");
        }
        if meta.session.kv_len() > l.engine.kv_capacity().max(0) as usize {
            bail!("it holds {} tokens, more than the current context", meta.session.kv_len());
        }
        let used = l.engine.kv_load(&dir.join(&meta.kv_file))?.max(0) as usize;
        self.session = meta.session.restored(epoch, used);
        if self.session.kv_len() != used {
            // The two files disagree: keep neither.
            l.engine.kv_clear();
            bail!("snapshot files do not match");
        }
        Ok(used)
    }
}

/// KV snapshot files are `last-<16 hex digits>.kv`; nothing else is loaded or deleted.
fn is_kv_file_name(name: &str) -> bool {
    name.strip_prefix("last-")
        .and_then(|rest| rest.strip_suffix(".kv"))
        .is_some_and(|id| id.len() == 16 && id.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn remove_kv_files_except(dir: &Path, keep: Option<&str>) -> Result<()> {
    for entry in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let name = entry?.file_name();
        if let Some(name) = name.to_str()
            && is_kv_file_name(name)
            && Some(name) != keep
        {
            remove_if_present(&dir.join(name))?;
        }
    }
    Ok(())
}

/// Tell the session what the engine generated, cutting reasoning out of the cache.
fn record_reply(session: &mut Session, l: &mut Loaded, prepared: &Prepared, pieces: &ChatPieces, generated: &[i32]) -> Result<bool> {
    let tok = &l.tokenizer;
    let is_blank = |id: i32| {
        let text = tok.decode_token(id);
        !text.is_empty() && text.chars().all(char::is_whitespace)
    };
    let think = match (tok.token_id("<think>"), tok.token_id("</think>")) {
        (Some(open), Some(close)) => Some(ThinkTokens { open, close, is_blank: &is_blank }),
        _ => None,
    };
    let kv_used = l.engine.kv_used().max(0) as usize;
    let mut kv = EngineKv { eng: &mut l.engine, quant: l.info.kv_quant };
    let canonical = l.chat_format.as_ref().map(|format| {
        let text = tok.decode(generated);
        let answer = if let Some((_, answer)) = text.split_once("</think>") {
            answer
        } else if pieces.prefilled_think || text.contains("<think>") {
            ""
        } else {
            &text
        };
        format.history_reply(tok, answer)
    });
    session.record_reply(&mut kv, prepared, &pieces.assistant_open, kv_used, generated, think.as_ref(), canonical)
}

fn remove_if_present(path: &Path) -> Result<()> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("removing {}", path.display())),
    }
}

#[cfg(test)]
mod memory_tests {
    use super::*;

    #[test]
    fn a_resize_that_exceeds_free_memory_is_not_affordable() {
        // Q8 cache of the looped 3B model: about 93 KB per token.
        let per_token = 93 * 1024;
        let avail = RAM_RESERVE_BYTES + (4u64 << 30);
        let fits = affordable_ctx(per_token, avail);
        assert!((40_000..50_000).contains(&fits), "4 GB spare holds about 45k tokens, got {fits}");
        assert!(131_072 > fits, "a 128k context must be refused");
        assert_eq!(affordable_ctx(per_token, RAM_RESERVE_BYTES / 2), 0, "below the reserve nothing fits");
        assert_eq!(affordable_ctx(0, avail), (avail - RAM_RESERVE_BYTES) as usize, "a zero size is treated as one byte");
    }
}

#[cfg(test)]
mod live_tests {
    //! End-to-end checks against a real model. They take minutes, so they only run on request:
    //! `FREAKY_TEST_MODEL=/path/model.gguf cargo test --release live_ -- --ignored --nocapture`

    use super::*;
    use crate::ffi::StopReason;
    use std::sync::mpsc;
    use std::time::Duration;

    struct Rig {
        cmd: mpsc::Sender<WorkerCmd>,
        ev: mpsc::Receiver<WorkerEvent>,
        cancel: Arc<AtomicBool>,
        turns: Vec<ChatTurn>,
        model: LocalModel,
    }

    struct Reply {
        text: String,
        stats: FreakyGenStats,
        notes: Vec<String>,
    }

    enum Outcome {
        Reply(Reply),
        Rejected(String),
    }

    impl Rig {
        fn start(n_ctx: i32) -> Option<Self> {
            let path = PathBuf::from(std::env::var_os("FREAKY_TEST_MODEL")?);
            let (cmd, cmd_rx) = mpsc::channel();
            let (ev_tx, ev) = mpsc::channel();
            let cancel = Arc::new(AtomicBool::new(false));
            spawn_worker(cmd_rx, ev_tx, cancel.clone()).expect("engine thread");
            let model = LocalModel {
                id: "test".into(),
                display_name: "test".into(),
                repo_id: String::new(),
                format: ModelFormat::Gguf,
                size_bytes: 0,
                quant_label: String::new(),
                arch_tag: String::new(),
                path,
            };
            let rig = Self { cmd, ev, cancel, turns: Vec::new(), model };
            rig.load(n_ctx);
            Some(rig)
        }

        fn load(&self, n_ctx: i32) {
            let n_threads = CpuInfo::detect().recommended_threads;
            self.cmd.send(WorkerCmd::LoadLocal { model: self.model.clone(), n_ctx, kv_quant: 1, basil_quant: 0, n_threads }).unwrap();
            loop {
                match self.ev.recv_timeout(Duration::from_secs(300)).expect("model load timed out") {
                    WorkerEvent::ModelLoaded { .. } => return,
                    WorkerEvent::Error(e) => panic!("load failed: {e}"),
                    _ => {}
                }
            }
        }

        fn next_event(&self) -> WorkerEvent {
            self.ev.recv_timeout(Duration::from_secs(900)).expect("engine thread went quiet")
        }

        /// Send one user message and wait for the outcome; the reply joins the history.
        fn ask(&mut self, text: &str, max_new: i32, thinking: bool, on_first_event: impl FnOnce(&Self)) -> Outcome {
            self.turns.push(ChatTurn { role: "user".into(), content: text.into() });
            let params = FreakyGenParams { max_new_tokens: max_new, temperature: 0.0, ..Default::default() };
            self.cmd
                .send(WorkerCmd::Generate { turns: self.turns.clone(), epoch: 1, enable_thinking: thinking, think_budget: crate::ffi::DEFAULT_THINK_BUDGET, temperature_override: Some(0.0), auto_ctx: false, params })
                .unwrap();
            on_first_event(self);
            let mut notes = Vec::new();
            loop {
                match self.next_event() {
                    WorkerEvent::GenerationDone { full_text, stats, .. } => {
                        self.cancel.store(false, Ordering::SeqCst);
                        if stats.generated_tokens > 0 {
                            let shown = match full_text.split_once("</think>") {
                                Some((_, answer)) => answer.trim_start().to_string(),
                                None => full_text.clone(),
                            };
                            self.turns.push(ChatTurn { role: "assistant".into(), content: shown });
                        }
                        return Outcome::Reply(Reply { text: full_text, stats, notes });
                    }
                    WorkerEvent::TurnRejected(reason) => {
                        self.turns.pop();
                        return Outcome::Rejected(reason);
                    }
                    WorkerEvent::Info(s) | WorkerEvent::Context(s) => notes.push(s),
                    WorkerEvent::GenError(e) | WorkerEvent::Fatal(e) | WorkerEvent::Error(e) => panic!("generation failed: {e}"),
                    _ => {}
                }
            }
        }

        fn reply(&mut self, text: &str, max_new: i32, thinking: bool) -> Reply {
            match self.ask(text, max_new, thinking, |_| {}) {
                Outcome::Reply(r) => r,
                Outcome::Rejected(reason) => panic!("turn rejected: {reason}"),
            }
        }
    }

    fn report(label: &str, r: &Reply) {
        eprintln!(
            "{label}: prompt {} tok, prefilled {}, prefill {:.0} ms, generated {}, kv {}/{}, {:?} {:?}",
            r.stats.prompt_tokens,
            r.stats.prefill_tokens,
            r.stats.prefill_ms,
            r.stats.generated_tokens,
            r.stats.kv_used_tokens,
            r.stats.kv_capacity_tokens,
            r.stats.stop(),
            r.notes
        );
    }

    #[test]
    #[ignore = "needs FREAKY_TEST_MODEL and minutes of CPU"]
    fn live_long_session_reuses_the_cache() {
        let Some(mut rig) = Rig::start(512) else { return };

        let first = rig.reply("Name three colors.", 40, false);
        report("turn 1", &first);
        assert!(first.stats.generated_tokens > 0);

        // A follow-up prefills its own message (plus a short previous answer), not the history.
        let second = rig.reply("Name three animals.", 40, false);
        report("turn 2", &second);
        assert!(second.stats.prefill_tokens <= 24, "turn 2 prefilled {} tokens for a five-word message", second.stats.prefill_tokens);

        // A message that cannot fit is refused and changes nothing.
        let huge = "word ".repeat(700);
        let Outcome::Rejected(reason) = rig.ask(&huge, 40, false, |_| {}) else { panic!("oversized message accepted") };
        eprintln!("rejected: {reason}");

        // Keep talking until the oldest turns are dropped; the turn after that must not
        // refill what was kept.
        let mut shifted = false;
        for i in 0..14 {
            let r = rig.reply(&format!("Name three things related to the number {i}."), 40, false);
            report(&format!("turn {}", i + 3), &r);
            assert!(r.stats.kv_used_tokens <= r.stats.kv_capacity_tokens);
            if shifted {
                assert!(r.stats.prefill_tokens <= 32, "after a context shift the kept history was refilled ({} tokens)", r.stats.prefill_tokens);
                break;
            }
            shifted = r.notes.iter().any(|n| n.contains("dropped"));
        }
        assert!(shifted, "the context never filled up");

        // Stopping during prefill leaves a usable session.
        let long = "Please read this carefully. ".repeat(40);
        let Outcome::Reply(stopped) = rig.ask(&long, 40, false, |rig| {
            std::thread::sleep(Duration::from_millis(1500));
            rig.cancel.store(true, Ordering::SeqCst);
        }) else {
            panic!("long message rejected")
        };
        report("stopped", &stopped);
        assert_eq!(stopped.stats.stop(), StopReason::Stopped);
        let after = rig.reply("Say hello.", 24, false);
        report("after stop", &after);
        assert!(after.stats.generated_tokens > 0);
    }

    #[test]
    #[ignore = "needs FREAKY_TEST_MODEL and minutes of CPU"]
    fn live_reasoning_is_cut_and_snapshot_restores() {
        let Some(mut rig) = Rig::start(2048) else { return };
        let dir = std::env::temp_dir().join(format!("freakychat-live-{}", std::process::id()));

        let thought = rig.reply("What is 17 times 3? Answer in one sentence, then explain the method in three sentences.", 1500, true);
        report("thinking turn", &thought);
        assert!(thought.text.contains("</think>"), "no reasoning block in: {}", thought.text);

        // The reasoning left the cache: the follow-up starts from a shorter prompt than the
        // cache held at the end of the last turn, and prefills only the new message.
        let follow = rig.reply("And 17 times 4? One sentence.", 120, true);
        report("follow-up", &follow);
        assert!(follow.stats.prompt_tokens < thought.stats.kv_used_tokens);
        assert!(follow.stats.prefill_tokens <= 32, "the follow-up prefilled {} tokens", follow.stats.prefill_tokens);
        eprintln!("follow-up text: {}", follow.text);

        rig.cmd.send(WorkerCmd::SaveSnapshot { chat_id: 7, stamp: 42, dir: dir.clone() }).unwrap();
        rig.load(2048);
        rig.cmd.send(WorkerCmd::RestoreSnapshot { chat_id: 7, stamp: 42, epoch: 1, dir: dir.clone() }).unwrap();
        let restored = loop {
            match rig.next_event() {
                WorkerEvent::Context(s) => break s,
                WorkerEvent::Error(e) => panic!("snapshot: {e}"),
                _ => {}
            }
        };
        eprintln!("{restored}");
        assert!(restored.starts_with("Restored"), "{restored}");
        let resumed = rig.reply("And 17 times 5? One sentence.", 60, false);
        report("resumed", &resumed);
        // The new message plus, at most, a short previous answer that is refilled exactly.
        assert!(resumed.stats.prefill_tokens <= 80, "a resumed chat refilled its history ({} tokens)", resumed.stats.prefill_tokens);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
