use crate::context::{ContextAction, ContextGovernor, GovernorEvent, PressureState};
use crate::ffi::{CpuInfo, Engine, FreakyGenParams, FreakyGenStats, ModelInfo, benchmark_simd, run_cpp_self_tests, set_num_threads};
use crate::hf::{
    CatalogEntry, DownloadProgress, HfInspectResult, LocalModel, ModelFormat, curated_catalog,
    download_hf_files, inspect_hf_repo, scan_local_models,
};
use crate::tokenizer::{ChatTurn, FreakyTokenizer};
use crate::tui::anim::AnimClock;
use crate::tui::theme::ThemeMode;
use crate::tui::ui::render_app;
use anyhow::Result;
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::style::Color;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MessageRole {
    User,
    Assistant,
    System,
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: MessageRole,
    pub model_label: String,
    pub content: String,
    pub meta_line: Option<String>,
    pub accent_hint: Option<Color>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModalMode {
    None,
    Models,
    Help,
}

pub enum WorkerCmd {
    LoadLocal {
        model: LocalModel,
        n_ctx: i32,
        kv_quant: i32,
        basil_quant: i32,
        n_threads: i32,
    },
    Generate {
        turns: Vec<ChatTurn>,
        enable_thinking: bool,
        params: FreakyGenParams,
        reset_kv: bool,
    },
    CompactKv {
        sink: i32,
        keep_recent: i32,
    },
    ResizeKv {
        new_ctx: i32,
        kv_quant: i32,
    },
    ClearKv,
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

pub struct AppState {
    pub cpu: CpuInfo,
    pub theme_mode: ThemeMode,
    pub clock: AnimClock,
    pub governor: ContextGovernor,
    pub loaded_model: Option<ModelInfo>,
    pub loaded_display: String,
    pub local_models: Vec<LocalModel>,
    pub catalog: Vec<CatalogEntry>,
    pub messages: Vec<ChatMessage>,
    pub input: String,
    pub scroll_offset: u16,
    pub auto_scroll: bool,
    pub is_generating: bool,
    pub streaming_text: String,
    pub live_diff_tokens: Vec<String>,
    pub live_diff_conf: Vec<f32>,
    pub live_diff_frozen: Vec<u8>,
    pub live_diffusion_block: i32,
    pub live_diffusion_step: i32,
    pub last_tps: f64,
    pub show_thinking: bool,
    pub basil_mode: i32,
    pub basil_loops: i32,
    pub basil_quant: i32,
    pub modal: ModalMode,
    pub modal_selected: usize,
    pub status_toast: Option<String>,
    pub active_download: Option<DownloadProgress>,
    pub last_hf_inspect: Option<HfInspectResult>,
    pub should_quit: bool,
}

impl AppState {
    pub fn new(cpu: CpuInfo) -> Self {
        let governor = ContextGovernor::new(&cpu);
        Self {
            cpu,
            theme_mode: ThemeMode::PrismDark,
            clock: AnimClock::new(),
            governor,
            loaded_model: None,
            loaded_display: String::new(),
            local_models: scan_local_models(),
            catalog: curated_catalog(),
            messages: Vec::new(),
            input: String::new(),
            scroll_offset: 0,
            auto_scroll: true,
            is_generating: false,
            streaming_text: String::new(),
            live_diff_tokens: Vec::new(),
            live_diff_conf: Vec::new(),
            live_diff_frozen: Vec::new(),
            live_diffusion_block: 0,
            live_diffusion_step: 0,
            last_tps: 0.0,
            show_thinking: false,
            basil_mode: 0,  // FAST confidence-gated multi-token commit
            basil_loops: 0, // 0 = model default (4)
            basil_quant: 0, // 0 = FCQ-Q4_0
            modal: ModalMode::None,
            modal_selected: 0,
            status_toast: None,
            active_download: None,
            last_hf_inspect: None,
            should_quit: false,
        }
    }

    pub fn basil_loops_effective(&self, m: &ModelInfo) -> i32 {
        if self.basil_loops >= 1 && self.basil_loops <= 4 {
            self.basil_loops
        } else {
            m.n_loops
        }
    }

    pub fn push_system(&mut self, msg: impl Into<String>) {
        self.messages.push(ChatMessage {
            role: MessageRole::System,
            model_label: "system".into(),
            content: msg.into(),
            meta_line: None,
            accent_hint: None,
        });
        self.auto_scroll = true;
    }

    pub fn modal_total_items(&self) -> usize {
        self.local_models.len() + self.catalog.len()
    }
}

fn spawn_worker(
    cmd_rx: Receiver<WorkerCmd>,
    ev_tx: Sender<WorkerEvent>,
    cancel_flag: Arc<AtomicBool>,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let mut engine: Option<Engine> = None;
        let mut tokenizer: Option<FreakyTokenizer> = None;
        let mut loaded_info: Option<ModelInfo> = None;
        let mut loaded_name = String::new();
        let mut last_prompt_tokens: Vec<i32> = Vec::new();

        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                WorkerCmd::Shutdown => break,
                WorkerCmd::ClearKv => {
                    if let Some(eng) = &mut engine {
                        eng.kv_clear();
                        last_prompt_tokens.clear();
                        let _ = ev_tx.send(WorkerEvent::KvUpdated {
                            used: eng.kv_used(),
                            capacity: eng.kv_capacity(),
                        });
                    }
                }
                WorkerCmd::CompactKv { sink, keep_recent } => {
                    if let Some(eng) = &mut engine {
                        let before = eng.kv_used().max(0) as usize;
                        let new_len = eng.kv_compact(sink, keep_recent);
                        let after = new_len.max(0) as usize;
                        // Keep last_prompt_tokens aligned with the compacted [sink + recent] KV layout
                        if after < before && last_prompt_tokens.len() >= before {
                            let s = (sink.max(0) as usize).min(last_prompt_tokens.len());
                            let r = after.saturating_sub(s).min(last_prompt_tokens.len().saturating_sub(s));
                            let mut compacted = Vec::with_capacity(s + r);
                            compacted.extend_from_slice(&last_prompt_tokens[..s]);
                            let tail_start = last_prompt_tokens.len() - r;
                            compacted.extend_from_slice(&last_prompt_tokens[tail_start..]);
                            last_prompt_tokens = compacted;
                        }
                        let _ = ev_tx.send(WorkerEvent::KvUpdated {
                            used: new_len.max(0),
                            capacity: eng.kv_capacity(),
                        });
                    }
                }
                WorkerCmd::ResizeKv { new_ctx, kv_quant } => {
                    if let Some(eng) = &mut engine {
                        let cap = eng.kv_resize(new_ctx, kv_quant);
                        last_prompt_tokens.clear();
                        let _ = ev_tx.send(WorkerEvent::KvUpdated {
                            used: eng.kv_used(),
                            capacity: cap.max(256),
                        });
                    }
                }
                WorkerCmd::LoadLocal {
                    model,
                    n_ctx,
                    kv_quant,
                    basil_quant,
                    n_threads,
                } => {
                    let _ = ev_tx.send(WorkerEvent::Status(format!("Loading {}…", model.display_name)));
                    // Drop old engine before mapping new one to keep RAM low!
                    engine = None;
                    tokenizer = None;
                    loaded_info = None;
                    last_prompt_tokens.clear();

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
                            let tx_p = ev_tx.clone();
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
                        Ok((eng, tok)) => {
                            let info = eng.info();
                            loaded_name = model.display_name.clone();
                            loaded_info = Some(info.clone());
                            engine = Some(eng);
                            tokenizer = Some(tok);
                            let _ = ev_tx.send(WorkerEvent::ModelLoaded {
                                info,
                                display_name: loaded_name.clone(),
                            });
                        }
                        Err(e) => {
                            let _ = ev_tx.send(WorkerEvent::Error(format!("Load failed: {e}")));
                        }
                    }
                }
                WorkerCmd::Generate {
                    turns,
                    enable_thinking,
                    mut params,
                    reset_kv,
                } => {
                    let (Some(eng), Some(tok), Some(info)) = (&mut engine, &tokenizer, &loaded_info) else {
                        let _ = ev_tx.send(WorkerEvent::Error("No model loaded. Run /models to load or pull one.".into()));
                        continue;
                    };
                    cancel_flag.store(false, Ordering::SeqCst);

                    let (prompt_tokens, extra_stops) = tok.build_chat_prompt(&turns, info.is_diffusion, enable_thinking);
                    let n_stops = extra_stops.len().min(8);
                    for (i, &sid) in extra_stops.iter().take(n_stops).enumerate() {
                        params.stop_tokens[i] = sid;
                    }
                    params.n_stop_tokens = n_stops as i32;

                    let mut gen_ids: Vec<i32> = Vec::new();
                    let result = if info.is_diffusion {
                        let tx_c = ev_tx.clone();
                        let tx_d = ev_tx.clone();
                        let cf_c = cancel_flag.clone();
                        let cf_d = cancel_flag.clone();
                        eng.generate_basil(
                            &prompt_tokens,
                            &params,
                            |tid| {
                                gen_ids.push(tid);
                                let piece = tok.decode_token(tid);
                                if !piece.is_empty() {
                                    let _ = tx_c.send(WorkerEvent::Token(piece));
                                }
                                !cf_c.load(Ordering::Relaxed)
                            },
                            |frame| {
                                let strs: Vec<String> = frame
                                    .tokens
                                    .iter()
                                    .map(|&tid| {
                                        let s = tok.decode_token(tid);
                                        if s.is_empty() { "·".into() } else { s }
                                    })
                                    .collect();
                                let _ = tx_d.send(WorkerEvent::DiffusionStep {
                                    tokens: strs,
                                    conf: frame.conf,
                                    frozen: frame.frozen,
                                    block_index: frame.block_index,
                                    step: frame.step,
                                });
                                !cf_d.load(Ordering::Relaxed)
                            },
                        )
                    } else {
                        // Compute reusable KV prefix length cleanly!
                        let prefix_keep = if reset_kv {
                            0
                        } else {
                            let common = last_prompt_tokens
                                .iter()
                                .zip(prompt_tokens.iter())
                                .take_while(|(a, b)| a == b)
                                .count();
                            common.min(eng.kv_used().max(0) as usize) as i32
                        };

                        let tx_t = ev_tx.clone();
                        let cf_t = cancel_flag.clone();
                        eng.generate_ar(&prompt_tokens, prefix_keep, &params, |tid, _lp| {
                            gen_ids.push(tid);
                            let piece = tok.decode_token(tid);
                            if !piece.is_empty() {
                                let _ = tx_t.send(WorkerEvent::Token(piece));
                            }
                            !cf_t.load(Ordering::Relaxed)
                        })
                    };

                    match result {
                        Ok(stats) => {
                            let full_text = tok.decode(&gen_ids);
                            if !info.is_diffusion {
                                last_prompt_tokens = prompt_tokens;
                                last_prompt_tokens.extend(&gen_ids);
                            }
                            let _ = ev_tx.send(WorkerEvent::KvUpdated {
                                used: eng.kv_used(),
                                capacity: eng.kv_capacity(),
                            });
                            let _ = ev_tx.send(WorkerEvent::GenerationDone {
                                full_text,
                                stats,
                                model_label: loaded_name.clone(),
                            });
                        }
                        Err(e) => {
                            let _ = ev_tx.send(WorkerEvent::Error(format!("Generation error: {e}")));
                        }
                    }
                }
                WorkerCmd::InspectRepo { repo_id, cpu } => {
                    let _ = ev_tx.send(WorkerEvent::Status(format!("Inspecting {repo_id} on HuggingFace…")));
                    match inspect_hf_repo(&repo_id, &cpu) {
                        Ok(res) => { let _ = ev_tx.send(WorkerEvent::InspectResult(res)); }
                        Err(e) => { let _ = ev_tx.send(WorkerEvent::Error(format!("HF inspect failed: {e}"))); }
                    }
                }
                WorkerCmd::SearchHf { query } => {
                    let _ = ev_tx.send(WorkerEvent::Status(format!("Searching HuggingFace for '{query}'…")));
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
                            let _ = ev_tx.send(WorkerEvent::Status(format!("Found results for '{query}'")));
                            let _ = ev_tx.send(WorkerEvent::Error(summary));
                        }
                        Err(e) => { let _ = ev_tx.send(WorkerEvent::Error(format!("HF search failed: {e}"))); }
                    }
                }
                WorkerCmd::PullCatalog { entry } => {
                    let _ = ev_tx.send(WorkerEvent::Status(format!("Pulling {} from HuggingFace…", entry.repo_id)));
                    let tx_p = ev_tx.clone();
                    match download_hf_files(&entry.repo_id, &entry.files, |prog| {
                        let _ = tx_p.send(WorkerEvent::DownloadTick(prog));
                    }) {
                        Ok(_) => {
                            let locals = scan_local_models();
                            let _ = ev_tx.send(WorkerEvent::DownloadFinished {
                                repo_id: entry.repo_id,
                                local_models: locals,
                            });
                        }
                        Err(e) => {
                            let _ = ev_tx.send(WorkerEvent::Error(format!("Download failed: {e}")));
                        }
                    }
                }
                WorkerCmd::PullRepo { repo_id, cpu } => {
                    let _ = ev_tx.send(WorkerEvent::Status(format!("Checking compatibility for {repo_id}…")));
                    match inspect_hf_repo(&repo_id, &cpu) {
                        Ok(insp) => {
                            let _ = ev_tx.send(WorkerEvent::InspectResult(insp.clone()));
                            if !insp.compat.is_supported() || insp.recommended_files.is_empty() {
                                let _ = ev_tx.send(WorkerEvent::Error(format!(
                                    "Blocked download: {} — {}",
                                    insp.compat.label(),
                                    insp.notes
                                )));
                                continue;
                            }
                            let tx_p = ev_tx.clone();
                            match download_hf_files(&insp.repo_id, &insp.recommended_files, |prog| {
                                let _ = tx_p.send(WorkerEvent::DownloadTick(prog));
                            }) {
                                Ok(_) => {
                                    let locals = scan_local_models();
                                    let _ = ev_tx.send(WorkerEvent::DownloadFinished {
                                        repo_id: insp.repo_id,
                                        local_models: locals,
                                    });
                                }
                                Err(e) => {
                                    let _ = ev_tx.send(WorkerEvent::Error(format!("Download failed: {e}")));
                                }
                            }
                        }
                        Err(e) => {
                            let _ = ev_tx.send(WorkerEvent::Error(format!("HF inspect failed: {e}")));
                        }
                    }
                }
            }
        }
    })
}

pub fn run_tui(initial_model: Option<String>, demo_scene: Option<String>) -> Result<()> {
    let cpu = CpuInfo::detect();
    let mut app = AppState::new(cpu.clone());

    let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
    let (ev_tx, ev_rx) = mpsc::channel::<WorkerEvent>();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let worker = spawn_worker(cmd_rx, ev_tx, cancel_flag.clone());

    // Optional built-in demo scene for visual inspection / screenshot testing
    if let Some(scene) = demo_scene.as_deref() {
        apply_demo_scene(&mut app, scene);
    } else if let Some(spec) = initial_model {
        trigger_initial_model_load(&mut app, &cmd_tx, &spec);
    } else if let Some(first) = app.local_models.first().cloned() {
        let is_basil = first.format == ModelFormat::BasilDiffusion;
        let is_nb = first.display_name.to_lowercase().contains("nanbeige");
        let (ctx, kvq) = ContextGovernor::recommend_initial_ctx(&app.cpu, is_basil, is_nb);
        let _ = cmd_tx.send(WorkerCmd::LoadLocal {
            model: first,
            n_ctx: ctx,
            kv_quant: kvq,
            basil_quant: app.basil_quant,
            n_threads: app.governor.active_threads,
        });
    }

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;
    terminal.clear()?;

    let frame_dur = Duration::from_millis(16); // smooth 60fps
    let mut last_tick = Instant::now();

    let loop_res: Result<()> = (|| {
        while !app.should_quit {
            // Drain worker events
            while let Ok(ev) = ev_rx.try_recv() {
                handle_worker_event(&mut app, ev);
            }

            terminal.draw(|f| render_app(f, &app))?;

            let timeout = frame_dur.saturating_sub(last_tick.elapsed());
            if event::poll(timeout)?
                && let Event::Key(key) = event::read()?
                && key.kind == KeyEventKind::Press
            {
                handle_key(&mut app, key.code, key.modifiers, &cmd_tx, &cancel_flag);
            }

            if last_tick.elapsed() >= frame_dur {
                app.clock.advance(app.is_generating || app.active_download.is_some());
                last_tick = Instant::now();
            }
        }
        Ok(())
    })();

    let _ = cmd_tx.send(WorkerCmd::Shutdown);
    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;
    let _ = worker.join();
    loop_res
}

fn trigger_initial_model_load(app: &mut AppState, cmd_tx: &Sender<WorkerCmd>, spec: &str) {
    let p = PathBuf::from(spec);
    if p.exists() {
        let is_dir = p.is_dir();
        let lm = LocalModel {
            id: spec.to_string(),
            display_name: p.file_name().unwrap_or_default().to_string_lossy().to_string(),
            repo_id: spec.to_string(),
            format: if is_dir { ModelFormat::BasilDiffusion } else { ModelFormat::Gguf },
            path: p,
            size_bytes: 0,
            quant_label: if is_dir { "FCQ-Q4_0".into() } else { "GGUF".into() },
            arch_tag: "local".into(),
        };
        let is_nb = lm.display_name.to_lowercase().contains("nanbeige");
        let (ctx, kvq) = ContextGovernor::recommend_initial_ctx(&app.cpu, is_dir, is_nb);
        let _ = cmd_tx.send(WorkerCmd::LoadLocal {
            model: lm,
            n_ctx: ctx,
            kv_quant: kvq,
            basil_quant: app.basil_quant,
            n_threads: app.governor.active_threads,
        });
        return;
    }

    let norm = |s: &str| s.to_lowercase().replace(['-', '_', ' ', '/'], "");
    let needle = norm(spec);
    if let Some(found) = app.local_models.iter().find(|m| {
        norm(&m.id).contains(&needle)
            || norm(&m.display_name).contains(&needle)
            || norm(&m.repo_id).contains(&needle)
    }).cloned() {
        let is_basil = found.format == ModelFormat::BasilDiffusion;
        let is_nb = found.display_name.to_lowercase().contains("nanbeige");
        let (ctx, kvq) = ContextGovernor::recommend_initial_ctx(&app.cpu, is_basil, is_nb);
        let _ = cmd_tx.send(WorkerCmd::LoadLocal {
            model: found,
            n_ctx: ctx,
            kv_quant: kvq,
            basil_quant: app.basil_quant,
            n_threads: app.governor.active_threads,
        });
    } else {
        app.status_toast = Some(format!("Model '{spec}' not installed locally — run /pull {spec}"));
    }
}

fn handle_worker_event(app: &mut AppState, ev: WorkerEvent) {
    match ev {
        WorkerEvent::Status(s) => {
            app.status_toast = Some(s);
        }
        WorkerEvent::LoadProgress(p, stage) => {
            app.active_download = Some(DownloadProgress {
                file_name: stage,
                file_idx: 0,
                total_files: 1,
                downloaded_bytes: (p * 1000.0) as u64,
                total_bytes: 1000,
                speed_mb_s: 0.0,
            });
        }
        WorkerEvent::ModelLoaded { info, display_name } => {
            app.active_download = None;
            app.governor.bind_model(&info);
            app.clock.trigger_flash();
            app.status_toast = Some(format!(
                "Loaded {} ({} · {} logical layers · {:.2} GiB weights)",
                display_name,
                info.quant_label,
                info.n_logical_layers,
                info.weights_bytes as f64 / 1e9
            ));
            app.loaded_display = display_name;
            app.loaded_model = Some(info);
            app.modal = ModalMode::None;
        }
        WorkerEvent::Token(piece) => {
            app.streaming_text.push_str(&piece);
            app.auto_scroll = true;
        }
        WorkerEvent::DiffusionStep {
            tokens,
            conf,
            frozen,
            block_index,
            step,
        } => {
            app.live_diff_tokens = tokens;
            app.live_diff_conf = conf;
            app.live_diff_frozen = frozen;
            app.live_diffusion_block = block_index;
            app.live_diffusion_step = step;
            app.auto_scroll = true;
        }
        WorkerEvent::GenerationDone {
            full_text,
            stats,
            model_label,
        } => {
            app.is_generating = false;
            app.streaming_text.clear();
            app.live_diff_tokens.clear();
            app.live_diff_conf.clear();
            app.live_diff_frozen.clear();
            app.last_tps = stats.tokens_per_sec;
            app.governor.kv_used = stats.kv_used_tokens;
            app.governor.active_ctx = stats.kv_capacity_tokens;

            let accent = app.loaded_model.as_ref().map(|m| {
                if m.is_diffusion {
                    Color::Rgb(74, 222, 128)
                } else if m.arch_name == "nanbeige" {
                    Color::Rgb(251, 191, 36)
                } else {
                    Color::Rgb(56, 189, 248)
                }
            });

            let meta = format!(
                "{} tok · {:.1} tok/s · prefill {:.0}ms{}",
                stats.generated_tokens,
                stats.tokens_per_sec,
                stats.prefill_ms,
                if stats.kv_compactions > 0 {
                    format!(" · {} compact", stats.kv_compactions)
                } else {
                    String::new()
                }
            );
            app.messages.push(ChatMessage {
                role: MessageRole::Assistant,
                model_label,
                content: full_text,
                meta_line: Some(meta),
                accent_hint: accent,
            });
            app.auto_scroll = true;
        }
        WorkerEvent::KvUpdated { used, capacity } => {
            app.governor.kv_used = used;
            app.governor.active_ctx = capacity;
        }
        WorkerEvent::DownloadTick(prog) => {
            app.active_download = Some(prog);
        }
        WorkerEvent::DownloadFinished {
            repo_id,
            local_models,
        } => {
            app.active_download = None;
            app.local_models = local_models;
            app.status_toast = Some(format!("Downloaded {repo_id}! Press Enter in /models to load."));
            app.clock.trigger_flash();
        }
        WorkerEvent::InspectResult(res) => {
            app.status_toast = Some(format!("{} -> {}", res.repo_id, res.compat.label()));
            app.last_hf_inspect = Some(res);
        }
        WorkerEvent::Error(e) => {
            app.is_generating = false;
            app.active_download = None;
            app.streaming_text.clear();
            app.live_diff_tokens.clear();
            app.status_toast = Some(e.clone());
            app.push_system(e);
        }
    }
}

fn handle_key(
    app: &mut AppState,
    code: KeyCode,
    mods: KeyModifiers,
    cmd_tx: &Sender<WorkerCmd>,
    cancel_flag: &Arc<AtomicBool>,
) {
    // Global shortcuts
    if mods.contains(KeyModifiers::CONTROL) {
        match code {
            KeyCode::Char('c') => {
                if app.is_generating {
                    cancel_flag.store(true, Ordering::SeqCst);
                    app.status_toast = Some("Stopping generation…".into());
                } else {
                    app.should_quit = true;
                }
                return;
            }
            KeyCode::Char('m') => {
                app.local_models = scan_local_models();
                app.modal = if app.modal == ModalMode::Models { ModalMode::None } else { ModalMode::Models };
                app.modal_selected = 0;
                return;
            }
            KeyCode::Char('t') => {
                app.show_thinking = !app.show_thinking;
                app.status_toast = Some(format!(
                    "Reasoning display: {}",
                    if app.show_thinking { "expanded" } else { "collapsed" }
                ));
                return;
            }
            KeyCode::Char('l') => {
                app.messages.clear();
                let _ = cmd_tx.send(WorkerCmd::ClearKv);
                app.status_toast = Some("Cleared conversation & KV cache".into());
                return;
            }
            _ => {}
        }
    }

    // Modal navigation
    if app.modal != ModalMode::None {
        match code {
            KeyCode::Esc => {
                app.modal = ModalMode::None;
            }
            KeyCode::Up | KeyCode::Char('k') if app.modal == ModalMode::Models => {
                if app.modal_selected > 0 {
                    app.modal_selected -= 1;
                }
            }
            KeyCode::Down | KeyCode::Char('j') if app.modal == ModalMode::Models => {
                let total = app.modal_total_items();
                if total > 0 && app.modal_selected + 1 < total {
                    app.modal_selected += 1;
                }
            }
            KeyCode::Enter if app.modal == ModalMode::Models => {
                let n_local = app.local_models.len();
                if app.modal_selected < n_local {
                    let lm = app.local_models[app.modal_selected].clone();
                    let is_basil = lm.format == ModelFormat::BasilDiffusion;
                    let is_nb = lm.display_name.to_lowercase().contains("nanbeige");
                    let (ctx, kvq) = ContextGovernor::recommend_initial_ctx(&app.cpu, is_basil, is_nb);
                    let _ = cmd_tx.send(WorkerCmd::LoadLocal {
                        model: lm,
                        n_ctx: ctx,
                        kv_quant: kvq,
                        basil_quant: app.basil_quant,
                        n_threads: app.governor.active_threads,
                    });
                    app.modal = ModalMode::None;
                } else {
                    let ci = app.modal_selected - n_local;
                    if let Some(entry) = app.catalog.get(ci).cloned() {
                        let _ = cmd_tx.send(WorkerCmd::PullCatalog { entry });
                        app.modal = ModalMode::None;
                    }
                }
            }
            _ => {}
        }
        return;
    }

    // Main chat view keys
    match code {
        KeyCode::Esc => {
            if app.is_generating {
                cancel_flag.store(true, Ordering::SeqCst);
                app.status_toast = Some("Stopping generation…".into());
            }
        }
        KeyCode::PageUp => {
            app.auto_scroll = false;
            app.scroll_offset = app.scroll_offset.saturating_sub(8);
        }
        KeyCode::PageDown => {
            app.scroll_offset = app.scroll_offset.saturating_add(8);
        }
        KeyCode::Backspace => {
            app.input.pop();
        }
        KeyCode::Enter => {
            let line = app.input.trim().to_string();
            app.input.clear();
            if line.is_empty() {
                return;
            }
            if line.starts_with('/') {
                handle_slash_command(app, &line, cmd_tx);
            } else {
                submit_user_message(app, line, cmd_tx);
            }
        }
        KeyCode::Char(c) => {
            if !app.is_generating {
                app.input.push(c);
            }
        }
        _ => {}
    }
}

fn handle_slash_command(app: &mut AppState, cmd_line: &str, cmd_tx: &Sender<WorkerCmd>) {
    let mut parts = cmd_line.split_whitespace();
    let cmd = parts.next().unwrap_or("");
    let arg = parts.next().unwrap_or("");

    match cmd {
        "/quit" | "/exit" | "/q" => app.should_quit = true,
        "/help" => app.modal = ModalMode::Help,
        "/models" | "/m" => {
            app.local_models = scan_local_models();
            app.modal = ModalMode::Models;
            app.modal_selected = 0;
        }
        "/theme" => {
            app.theme_mode = app.theme_mode.next();
            app.status_toast = Some(format!("Theme switched to {}", app.theme_mode.name()));
        }
        "/clear" => {
            app.messages.clear();
            let _ = cmd_tx.send(WorkerCmd::ClearKv);
            app.status_toast = Some("Conversation & KV cache reset".into());
        }
        "/think" => {
            match arg {
                "on" | "1" | "true" => app.governor.enable_thinking = true,
                "off" | "0" | "false" => app.governor.enable_thinking = false,
                _ => app.governor.enable_thinking = !app.governor.enable_thinking,
            }
            app.status_toast = Some(format!(
                "Thinking mode: {}",
                if app.governor.enable_thinking { "ON" } else { "OFF (low latency)" }
            ));
        }
        "/mode" => {
            match arg {
                "fast" => { app.basil_mode = 0; app.status_toast = Some("Basil-1B decode mode: FAST (confidence multi-commit)".into()); }
                "balanced" => { app.basil_mode = 1; app.status_toast = Some("Basil-1B decode mode: BALANCED".into()); }
                "stepwise" => { app.basil_mode = 2; app.status_toast = Some("Basil-1B decode mode: STEPWISE (1 tok/step)".into()); }
                _ => app.push_system("Usage: /mode <fast|balanced|stepwise>"),
            }
        }
        "/loops" => {
            if let Ok(n) = arg.parse::<i32>() && (1..=4).contains(&n) {
                app.basil_loops = n;
                app.status_toast = Some(format!("Basil-1B core loop depth set to {n}x"));
            } else {
                app.push_system("Usage: /loops <1..4> (4=default quality, 2=turbo)");
            }
        }
        "/quant" => {
            match arg {
                "q4" | "q4_0" => { app.basil_quant = 0; app.status_toast = Some("Basil-1B quant set to FCQ-Q4_0 (reload via /models)".into()); }
                "q8" | "q8_0" => { app.basil_quant = 1; app.status_toast = Some("Basil-1B quant set to FCQ-Q8_0 (reload via /models)".into()); }
                "bf16" => { app.basil_quant = 2; app.status_toast = Some("Basil-1B quant set to BF16 (reload via /models)".into()); }
                _ => app.push_system("Usage: /quant <q4|q8|bf16>"),
            }
        }
        "/threads" => {
            if let Ok(n) = arg.parse::<i32>() && n >= 1 && n <= app.cpu.logical_cores {
                set_num_threads(n);
                app.governor.active_threads = n;
                app.status_toast = Some(format!("Engine threads set to {n}"));
            } else {
                app.push_system(format!("Usage: /threads <1..{}>", app.cpu.logical_cores));
            }
        }
        "/ctx" => {
            if arg.is_empty() {
                app.push_system(format!(
                    "Dynamic Context: {}/{} tok · {} KV · auto={} · compactions={} · pruned_think~{} tok",
                    app.governor.kv_used,
                    app.governor.active_ctx,
                    if app.governor.kv_quant_q8 { "Q8_0" } else { "F16" },
                    app.governor.auto_adjust,
                    app.governor.compactions,
                    app.governor.pruned_think_tokens
                ));
            } else if arg == "compact" {
                let keep = (app.governor.kv_used / 2).max(128);
                let _ = cmd_tx.send(WorkerCmd::CompactKv {
                    sink: app.governor.sink_tokens,
                    keep_recent: keep,
                });
                app.governor.compactions += 1;
                app.governor.last_event = Some(GovernorEvent {
                    summary: format!("Manual RoPE KV compact: sink={} + recent={}", app.governor.sink_tokens, keep),
                    saved_tokens: 0,
                    pressure: PressureState::Compacting,
                });
                app.clock.trigger_flash();
            } else if arg == "auto" {
                app.governor.auto_adjust = !app.governor.auto_adjust;
                app.status_toast = Some(format!("Auto dynamic context: {}", app.governor.auto_adjust));
            } else if let Ok(n) = arg.parse::<i32>() && n >= 256 {
                let kvq = if app.governor.kv_quant_q8 { 1 } else { 0 };
                let _ = cmd_tx.send(WorkerCmd::ResizeKv { new_ctx: n, kv_quant: kvq });
                app.governor.active_ctx = n;
                app.governor.last_event = Some(GovernorEvent {
                    summary: format!("Context window resized to {n} tokens"),
                    saved_tokens: 0,
                    pressure: PressureState::Nominal,
                });
                app.clock.trigger_flash();
            } else {
                app.push_system("Usage: /ctx [<tokens>|compact|auto]");
            }
        }
        "/inspect" => {
            if arg.is_empty() {
                app.push_system("Usage: /inspect <owner/repo> (e.g. /inspect Nanbeige/Nanbeige4.3-3B-GGUF)");
            } else {
                let _ = cmd_tx.send(WorkerCmd::InspectRepo {
                    repo_id: arg.to_string(),
                    cpu: app.cpu.clone(),
                });
            }
        }
        "/search" => {
            let query = cmd_line.strip_prefix("/search").unwrap_or("").trim();
            if query.is_empty() {
                app.push_system("Usage: /search <query> (e.g. /search nanbeige or /search qwen3 gguf)");
            } else {
                let _ = cmd_tx.send(WorkerCmd::SearchHf { query: query.to_string() });
            }
        }
        "/pull" => {
            if arg.is_empty() {
                app.modal = ModalMode::Models;
            } else if let Some(entry) = app.catalog.iter().find(|c| {
                c.id.eq_ignore_ascii_case(arg) || c.repo_id.eq_ignore_ascii_case(arg)
            }).cloned() {
                let _ = cmd_tx.send(WorkerCmd::PullCatalog { entry });
            } else {
                let _ = cmd_tx.send(WorkerCmd::PullRepo {
                    repo_id: arg.to_string(),
                    cpu: app.cpu.clone(),
                });
            }
        }
        "/bench" => {
            let (fails, report) = run_cpp_self_tests();
            let gflops = benchmark_simd(app.governor.active_threads);
            app.push_system(format!(
                "C++20 SIMD Kernel Self-Test (fails={fails}) · Zen3 Q4_0 matvec ({} threads): {:.2} GFLOP/s\n{}",
                app.governor.active_threads,
                gflops,
                report.trim()
            ));
        }
        _ => {
            app.push_system(format!("Unknown command '{cmd}'. Type /help for commands."));
        }
    }
}

fn submit_user_message(app: &mut AppState, text: String, cmd_tx: &Sender<WorkerCmd>) {
    if app.loaded_model.is_none() {
        app.push_system("No model loaded yet. Open /models to load or pull Basil-1B / Nanbeige4.3-3B.");
        return;
    }
    app.messages.push(ChatMessage {
        role: MessageRole::User,
        model_label: "you".into(),
        content: text,
        meta_line: None,
        accent_hint: None,
    });

    // Build turn list with harness-level historical `<think>` pruning!
    let mut turns: Vec<ChatTurn> = Vec::new();
    let mut est_chars = 0usize;
    for m in &app.messages {
        match m.role {
            MessageRole::User => {
                est_chars += m.content.len();
                turns.push(ChatTurn { role: "user".into(), content: m.content.clone() });
            }
            MessageRole::Assistant => {
                let cleaned = app.governor.prune_historical_thinking(&m.content);
                est_chars += cleaned.len();
                turns.push(ChatTurn { role: "assistant".into(), content: cleaned });
            }
            MessageRole::System => {}
        }
    }

    // Evaluate dynamic context governor BEFORE running the turn!
    let proj_tokens = (est_chars / 3).max(32);
    let mut reset_kv = false;
    match app.governor.evaluate_before_turn(proj_tokens, 256) {
        ContextAction::CompactKv { sink_tokens, keep_recent, .. } => {
            let _ = cmd_tx.send(WorkerCmd::CompactKv { sink: sink_tokens, keep_recent });
            app.clock.trigger_flash();
        }
        ContextAction::ExpandCtx { new_ctx, .. } => {
            let kvq = if app.governor.kv_quant_q8 { 1 } else { 0 };
            let _ = cmd_tx.send(WorkerCmd::ResizeKv { new_ctx, kv_quant: kvq });
            reset_kv = true;
            app.clock.trigger_flash();
        }
        ContextAction::ShrinkAndThrottle { new_ctx, new_threads, .. } => {
            set_num_threads(new_threads);
            let _ = cmd_tx.send(WorkerCmd::ResizeKv { new_ctx, kv_quant: 1 });
            reset_kv = true;
            app.clock.trigger_flash();
        }
        ContextAction::None => {}
    }

    let params = FreakyGenParams {
        max_new_tokens: 512,
        temperature: 0.6,
        top_p: 0.95,
        top_k: 20,
        repeat_penalty: 1.05,
        seed: 0,
        basil_mode: app.basil_mode,
        basil_loops: app.basil_loops,
        basil_conf_thresh: 0.0,
        stop_tokens: [0; 8],
        n_stop_tokens: 0,
    };

    app.is_generating = true;
    app.streaming_text.clear();
    app.live_diff_tokens.clear();
    app.auto_scroll = true;

    let _ = cmd_tx.send(WorkerCmd::Generate {
        turns,
        enable_thinking: app.governor.enable_thinking,
        params,
        reset_kv,
    });
}

/// Deterministic preview states used solely for visual screenshot verification (`--preview <scene>`)
fn apply_demo_scene(app: &mut AppState, scene: &str) {
    match scene {
        "welcome" => {
            // Pure welcome state with live hardware readout
        }
        "basil" => {
            let info = ModelInfo {
                arch: 100,
                arch_name: "basil_duodit".into(),
                model_name: "Basil-1B".into(),
                quant_label: "FCQ-Q4_0".into(),
                vocab_size: 65536,
                hidden_size: 2048,
                n_layers: 14,
                n_logical_layers: 29,
                n_loops: 4,
                n_heads: 32,
                n_kv_heads: 32,
                head_dim: 64,
                max_context: 16384,
                active_context: 4096,
                block_size: 32,
                bos_token_id: 2,
                eos_token_id: 3,
                pad_token_id: 1,
                kv_quant: 1,
                weights_bytes: 760_000_000,
                kv_cache_bytes: 256_000_000,
                is_diffusion: true,
                supports_thinking: true,
            };
            app.governor.bind_model(&info);
            app.governor.kv_used = 128;
            app.loaded_model = Some(info);
            app.last_tps = 14.8;
            app.messages.push(ChatMessage {
                role: MessageRole::User,
                model_label: "you".into(),
                content: "Solve 3x^2 - 7x + 2 = 0 step by step.".into(),
                meta_line: None,
                accent_hint: None,
            });
            app.is_generating = true;
            app.live_diffusion_block = 1;
            app.live_diffusion_step = 19;
            app.streaming_text = "<think>\nFactor 3x^2 - 7x + 2 = (3x - 1)(x - 2) = 0.\n</think>\n\nTo solve 3x^2 - 7x + 2 = 0, factor the quadratic:".into();
            app.live_diff_tokens = vec![
                " (", "3x", " -", " 1", ")(", "x", " -", " 2", ")", " =", " 0", ",",
                " so", " x", " =", " 1/3", " or", " x", " =", " 2", ".", " ", "Check", ":",
                " 3", "(4)", " -", " 14", " +", " 2", " =", " 0",
            ].into_iter().map(String::from).collect();
            app.live_diff_conf = vec![
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.99,
                0.98, 0.96, 0.95, 0.89, 0.84, 0.78, 0.68, 0.61, 0.52, 0.48, 0.35, 0.28,
                0.22, 0.19, 0.14, 0.12, 0.09, 0.08, 0.06, 0.05,
            ];
            app.live_diff_frozen = vec![
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0,
            ];
        }
        "nanbeige" => {
            let info = ModelInfo {
                arch: 1,
                arch_name: "nanbeige".into(),
                model_name: "Nanbeige4.3-3B".into(),
                quant_label: "Q4_K_M".into(),
                vocab_size: 166144,
                hidden_size: 3072,
                n_layers: 22,
                n_logical_layers: 44,
                n_loops: 2,
                n_heads: 48,
                n_kv_heads: 8,
                head_dim: 128,
                max_context: 524288,
                active_context: 8192,
                block_size: 1,
                bos_token_id: 166100,
                eos_token_id: 166101,
                pad_token_id: 0,
                kv_quant: 1,
                weights_bytes: 2_790_000_000,
                kv_cache_bytes: 760_000_000,
                is_diffusion: false,
                supports_thinking: true,
            };
            app.governor.bind_model(&info);
            app.governor.kv_used = 6950;
            app.governor.pressure = PressureState::Compacting;
            app.governor.last_event = Some(GovernorEvent {
                summary: "Dynamic KV compact: kept 64 sink + 4505 recent (~2381 tok freed)".into(),
                saved_tokens: 2381,
                pressure: PressureState::Compacting,
            });
            app.clock.trigger_flash();
            app.loaded_model = Some(info);
            app.last_tps = 11.4;
            app.messages.push(ChatMessage {
                role: MessageRole::User,
                model_label: "you".into(),
                content: "Explain why 6 physical cores beat 12 SMT threads for quantized GEMV on Zen 3.".into(),
                meta_line: None,
                accent_hint: None,
            });
            app.messages.push(ChatMessage {
                role: MessageRole::Assistant,
                model_label: "Nanbeige4.3-3B".into(),
                content: "<think>\nQuantized GEMV streams weights from DRAM once per output token. Two SMT threads on one Zen 3 core split the 32 KiB L1d cache and contend on the same dual-256b FMA pipes without adding memory channels.\n</think>\n\nQuantized matvec during token decode is memory-bandwidth bound, not compute-bound. Running one thread per physical Zen 3 core gives each worker dedicated L1d/L2 capacity and full 256-bit AVX2 issue bandwidth without SMT cache thrashing.".into(),
                meta_line: Some("48 tok · 11.4 tok/s · prefill 184ms · 1 compact".into()),
                accent_hint: Some(Color::Rgb(251, 191, 36)),
            });
            app.is_generating = true;
            app.streaming_text = "In addition, Q8_0 KV cache halves DRAM reads per attention step across all 44 looped layers...".into();
        }
        "models" => {
            app.modal = ModalMode::Models;
            app.modal_selected = 0;
        }
        _ => {}
    }
}
