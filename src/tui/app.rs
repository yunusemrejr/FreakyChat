use crate::context::{ContextAction, ContextGovernor, GovernorEvent, PressureState};
use crate::ffi::{CpuInfo, FreakyGenParams, ModelInfo, StopReason, set_num_threads};
use crate::hf::{
    CatalogEntry, DownloadProgress, HfInspectResult, LocalModel, ModelFormat, curated_catalog,
    scan_local_models,
};
use crate::store::{self, SavedChat, SavedMessage};
use crate::tokenizer::ChatTurn;
use crate::tui::anim::AnimClock;
use crate::tui::input::InputLine;
use crate::tui::theme::ThemeMode;
use crate::tui::ui::render_app;
use crate::tui::worker::{WorkerCmd, WorkerEvent, spawn_worker};
use anyhow::Result;
use crossterm::cursor::Show;
use crossterm::event::{
    self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
    Event, KeyCode, KeyEventKind, KeyModifiers,
};
use crossterm::execute;
use crossterm::terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::style::Color;
use std::io;
use std::panic;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::thread;
use std::time::{Duration, Instant};

const ENGINE_STOPPED: &str = "The engine thread stopped. Restart FreakyChat.";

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
    pub input: InputLine,
    chat_id: u64,
    /// Changes whenever the conversation is edited other than by appending turns.
    conv_epoch: u64,
    sessions_dir: PathBuf,
    loaded_path: Option<PathBuf>,
    pending_load_path: Option<PathBuf>,
    max_new_tokens: i32,
    autosave_error: bool,
    worker_stopped: bool,
    pub help_scroll: u16,
    pub help_max_scroll: std::cell::Cell<u16>,
    pub scroll_offset: usize,
    pub last_max_scroll: std::cell::Cell<usize>,
    pub discard_generation: bool,
    pub render_cache: crate::tui::ui::RenderCache,
    pub auto_scroll: bool,
    pub is_generating: bool,
    pub is_loading: bool,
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
    pub temperature: Option<f32>,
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
            input: InputLine::default(),
            chat_id: store::new_chat_id(),
            conv_epoch: 1,
            sessions_dir: store::sessions_dir(),
            loaded_path: None,
            pending_load_path: None,
            max_new_tokens: 512,
            autosave_error: false,
            worker_stopped: false,
            help_scroll: 0,
            help_max_scroll: std::cell::Cell::new(0),
            scroll_offset: 0,
            last_max_scroll: std::cell::Cell::new(0),
            discard_generation: false,
            render_cache: crate::tui::ui::RenderCache::default(),
            auto_scroll: true,
            is_generating: false,
            is_loading: false,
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
            temperature: None,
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

pub fn run_tui(initial_model: Option<String>, demo_scene: Option<String>, resume: bool) -> Result<()> {
    let ui_thread = thread::current().id();
    let previous = Arc::new(panic::take_hook());
    let chained = Arc::clone(&previous);
    panic::set_hook(Box::new(move |info| {
        let current = thread::current();
        if current.name() == Some("freaky-worker") {
            return;
        }
        if current.id() == ui_thread {
            if let Err(err) = restore_terminal() {
                eprintln!("Could not restore terminal: {err}");
            }
        }
        chained(info);
    }));
    let result = panic::catch_unwind(|| run_tui_inner(initial_model, demo_scene, resume));
    drop(panic::take_hook());
    match Arc::try_unwrap(previous) {
        Ok(hook) => panic::set_hook(hook),
        Err(hook) => panic::set_hook(Box::new(move |info| hook(info))),
    }
    match result {
        Ok(result) => result,
        Err(payload) => panic::resume_unwind(payload),
    }
}

fn restore_terminal() -> io::Result<()> {
    let raw = disable_raw_mode();
    let screen = execute!(io::stdout(), DisableBracketedPaste, DisableMouseCapture, LeaveAlternateScreen, Show);
    raw.and(screen)
}

fn run_tui_inner(initial_model: Option<String>, demo_scene: Option<String>, resume: bool) -> Result<()> {
    let mut app = AppState::new(CpuInfo::detect());
    let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
    let (ev_tx, ev_rx) = mpsc::channel::<WorkerEvent>();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let worker = spawn_worker(cmd_rx, ev_tx, cancel_flag.clone())?;
    enable_raw_mode()?;

    let loop_res: Result<()> = (|| {
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen, EnableMouseCapture, EnableBracketedPaste)?;
        let mut terminal = Terminal::new(CrosstermBackend::new(stdout))?;
        terminal.clear()?;

        if let Some(scene) = demo_scene.as_deref() {
            apply_demo_scene(&mut app, scene);
        } else {
            if resume {
                load_chat(&mut app, store::LAST, &cmd_tx);
            }
            if !app.is_loading {
                if let Some(spec) = initial_model {
                    trigger_initial_model_load(&mut app, &cmd_tx, &spec);
                } else if let Some(first) = app.local_models.first().cloned() {
                    request_model_load(&mut app, first, &cmd_tx);
                }
            }
        }

        let mut dirty = true;
        while !app.should_quit {
            // Once finished, all final events are already in the queue.
            let finished = worker.is_finished();
            while let Ok(ev) = ev_rx.try_recv() {
                handle_worker_event(&mut app, ev);
                dirty = true;
            }
            if finished && !app.worker_stopped {
                mark_worker_stopped(&mut app);
                dirty = true;
            }
            while !app.should_quit && event::poll(Duration::ZERO)? {
                handle_terminal_event(&mut app, event::read()?, &cmd_tx, &cancel_flag);
                dirty = true;
            }
            if app.should_quit {
                break;
            }
            let animated = app.is_generating || app.is_loading || app.active_download.is_some() || app.clock.banner_flash_ticks > 0;
            if dirty || animated {
                if animated { app.clock.advance(true); }
                terminal.draw(|f| render_app(f, &app))?;
                dirty = false;
            }
            let timeout = Duration::from_millis(if animated { 33 } else { 150 });
            event::poll(timeout)?;
        }
        Ok(())
    })();

    let restored = restore_terminal();
    cancel_flag.store(true, Ordering::SeqCst);
    if demo_scene.is_none() && !app.worker_stopped && app.messages.iter().any(|m| m.role != MessageRole::System) {
        // Keep the conversation and its cached context for `--resume`.
        match save_chat(&app, store::LAST) {
            Ok(stamp) => {
                let _ = cmd_tx.send(WorkerCmd::SaveSnapshot { chat_id: app.chat_id, stamp, dir: app.sessions_dir.clone() });
            }
            Err(err) => eprintln!("Could not save the chat: {err:#}"),
        }
    }
    // A disconnected receiver is already shut down.
    let _ = cmd_tx.send(WorkerCmd::Shutdown);
    finish_worker(worker);
    if let Err(err) = &restored
        && loop_res.is_err()
    {
        eprintln!("Could not restore terminal: {err}");
    }
    loop_res.and(restored.map_err(Into::into))
}

fn finish_worker(worker: thread::JoinHandle<()>) {
    let start = Instant::now();
    let mut announced = false;
    while !worker.is_finished() {
        let elapsed = start.elapsed();
        if elapsed >= Duration::from_secs(10) {
            return;
        }
        if !announced && elapsed >= Duration::from_millis(300) {
            eprintln!("Finishing…");
            announced = true;
        }
        thread::sleep(Duration::from_millis(25).min(Duration::from_secs(10) - elapsed));
    }
    if worker.join().is_err() {
        eprintln!("{ENGINE_STOPPED}");
    }
}

fn handle_terminal_event(app: &mut AppState, ev: Event, cmd_tx: &Sender<WorkerCmd>, cancel_flag: &AtomicBool) {
    match ev {
        Event::Key(key) if key.kind == KeyEventKind::Press || key.kind == KeyEventKind::Repeat =>
            handle_key(app, key.code, key.modifiers, cmd_tx, cancel_flag),
        Event::Paste(text) if app.modal == ModalMode::None => app.input.insert_str(&text),
        Event::Mouse(mouse) => match mouse.kind {
            event::MouseEventKind::ScrollUp if app.modal == ModalMode::Help => scroll_help(app, false, 3),
            event::MouseEventKind::ScrollDown if app.modal == ModalMode::Help => scroll_help(app, true, 3),
            event::MouseEventKind::ScrollUp => scroll_up(app, 3),
            event::MouseEventKind::ScrollDown => scroll_down(app, 3),
            _ => {}
        },
        _ => {}
    }
}

fn mark_worker_stopped(app: &mut AppState) {
    if !app.worker_stopped {
        app.worker_stopped = true;
        app.is_generating = false;
        app.is_loading = false;
        app.discard_generation = false;
        app.pending_load_path = None;
        app.active_download = None;
        app.status_toast = Some(ENGINE_STOPPED.into());
        app.push_system(ENGINE_STOPPED);
    }
}

fn send_worker(app: &mut AppState, cmd_tx: &Sender<WorkerCmd>, cmd: WorkerCmd) -> bool {
    if app.worker_stopped || cmd_tx.send(cmd).is_err() {
        mark_worker_stopped(app);
        false
    } else {
        true
    }
}

fn request_model_load(app: &mut AppState, mut model: LocalModel, cmd_tx: &Sender<WorkerCmd>) {
    if app.is_loading {
        app.status_toast = Some("Wait for the model to load".into());
        return;
    }
    let path = match std::path::absolute(&model.path) {
        Ok(path) => path,
        Err(err) => {
            app.push_system(format!("Could not resolve model path: {err}"));
            return;
        }
    };
    model.path = path.clone();
    let is_basil = model.format == ModelFormat::BasilDiffusion;
    let is_nb = model.display_name.to_ascii_lowercase().contains("nanbeige");
    let (n_ctx, kv_quant) = ContextGovernor::recommend_initial_ctx(&app.cpu, is_basil, is_nb);
    let cmd = WorkerCmd::LoadLocal {
        model, n_ctx, kv_quant, basil_quant: app.basil_quant, n_threads: app.governor.active_threads,
    };
    if send_worker(app, cmd_tx, cmd) {
        app.pending_load_path = Some(path);
        app.is_loading = true;
    }
}

fn model_at_path(app: &AppState, path: &Path, name: &str, is_dir: bool) -> LocalModel {
    if let Some(model) = app.local_models.iter().find(|m| m.path == path) {
        return model.clone();
    }
    let spec = path.to_string_lossy().into_owned();
    LocalModel {
        id: spec.clone(),
        display_name: name.into(),
        repo_id: spec,
        format: if is_dir { ModelFormat::BasilDiffusion } else { ModelFormat::Gguf },
        path: path.to_owned(),
        size_bytes: 0,
        quant_label: if is_dir { "FCQ-Q4_0".into() } else { "GGUF".into() },
        arch_tag: "local".into(),
    }
}

fn trigger_initial_model_load(app: &mut AppState, cmd_tx: &Sender<WorkerCmd>, spec: &str) {
    let path = Path::new(spec);
    if let Ok(meta) = path.metadata() {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        request_model_load(app, model_at_path(app, path, &name, meta.is_dir()), cmd_tx);
        return;
    }

    let norm = |s: &str| s.to_lowercase().replace(['-', '_', ' ', '/'], "");
    let needle = norm(spec);
    if let Some(found) = app.local_models.iter().find(|m| {
        !needle.is_empty() && (norm(&m.id).contains(&needle)
            || norm(&m.display_name).contains(&needle)
            || norm(&m.repo_id).contains(&needle))
    }).cloned() {
        request_model_load(app, found, cmd_tx);
    } else {
        app.status_toast = Some(format!("Model '{spec}' not installed locally — run /pull {spec}"));
    }
}

fn handle_worker_event(app: &mut AppState, ev: WorkerEvent) {
    match ev {
        WorkerEvent::BenchResult(s) => app.push_system(s),
        WorkerEvent::Info(s) => app.push_system(s),
        WorkerEvent::ModelUnloaded => {
            app.loaded_model = None;
            app.loaded_display.clear();
            app.loaded_path = None;
            app.pending_load_path = None;
            app.is_loading = false;
            app.active_download = None;
        }
        WorkerEvent::Status(s) => {
            if s.starts_with("Loading ") { app.is_loading = true; }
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
            app.is_loading = false;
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
            app.loaded_path = app.pending_load_path.take();
            let accent = assistant_accent(Some(&info), &display_name);
            let mut changed = false;
            for message in &mut app.messages {
                if message.role == MessageRole::Assistant && message.model_label == display_name
                    && message.accent_hint != Some(accent)
                {
                    message.accent_hint = Some(accent);
                    changed = true;
                }
            }
            if changed {
                app.render_cache.clear();
            }
            app.loaded_display = display_name;
            app.loaded_model = Some(info);
            app.modal = ModalMode::None;
        }
        WorkerEvent::Token(piece) => {
            if !app.discard_generation { app.streaming_text.push_str(&piece); }
        }
        WorkerEvent::DiffusionStep {
            tokens,
            conf,
            frozen,
            block_index,
            step,
        } => {
            if app.discard_generation { return; }
            app.live_diff_tokens = tokens;
            app.live_diff_conf = conf;
            app.live_diff_frozen = frozen;
            app.live_diffusion_block = block_index;
            app.live_diffusion_step = step;
        }
        WorkerEvent::GenerationDone {
            full_text,
            stats,
            model_label,
        } => {
            app.is_generating = false;
            if app.discard_generation { app.discard_generation = false; return; }
            app.streaming_text.clear();
            app.live_diff_tokens.clear();
            app.live_diff_conf.clear();
            app.live_diff_frozen.clear();
            app.last_tps = stats.tokens_per_sec;
            app.governor.kv_used = stats.kv_used_tokens;
            app.governor.commit_resize(stats.kv_capacity_tokens);

            if stats.generated_tokens <= 0 {
                app.status_toast = Some("Stopped before the first token".into());
                return;
            }
            let accent = assistant_accent(app.loaded_model.as_ref(), &model_label);

            let meta = format!(
                "{} tok · {:.1} tok/s · prefill {} tok in {:.1}s{}",
                stats.generated_tokens,
                stats.tokens_per_sec,
                stats.prefill_tokens,
                stats.prefill_ms / 1000.0,
                match stats.stop() {
                    StopReason::Finished => "",
                    StopReason::MaxTokens => " · reply limit reached",
                    StopReason::Stopped => " · stopped",
                    StopReason::ContextFull => " · context full",
                }
            );
            app.messages.push(ChatMessage {
                role: MessageRole::Assistant,
                model_label,
                content: full_text,
                meta_line: Some(meta),
                accent_hint: Some(accent),
            });
            match save_chat(app, store::LAST) {
                Ok(_) => app.autosave_error = false,
                Err(err) if !app.autosave_error => {
                    app.autosave_error = true;
                    app.push_system(format!("Could not autosave chat: {err:#}"));
                }
                Err(_) => {} // The error is already visible; retry without adding another message.
            }
        }
        WorkerEvent::KvUpdated { used, capacity } => {
            app.governor.kv_used = used;
            app.governor.commit_resize(capacity);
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
        WorkerEvent::GenError(e) => {
            app.is_generating = false;
            app.discard_generation = false;
            app.streaming_text.clear();
            app.live_diff_tokens.clear();
            app.status_toast = Some(e.clone());
            app.push_system(e);
        }
        WorkerEvent::TurnRejected(reason) => {
            app.is_generating = false;
            // Nothing was sent to the model: hand the message back for editing.
            if let Some(i) = app.messages.iter().rposition(|m| m.role != MessageRole::System)
                && app.messages[i].role == MessageRole::User
            {
                let message = app.messages.remove(i);
                app.render_cache.truncate(i);
                if app.input.is_empty() {
                    app.input.set(message.content);
                }
            }
            app.status_toast = Some(reason.clone());
            app.push_system(reason);
        }
        WorkerEvent::Context(summary) => {
            app.governor.last_event = Some(GovernorEvent { summary, pressure: app.governor.pressure });
            app.clock.trigger_flash();
        }
        WorkerEvent::Fatal(e) => {
            app.is_generating = false;
            app.is_loading = false;
            app.discard_generation = false;
            app.streaming_text.clear();
            app.live_diff_tokens.clear();
            app.status_toast = Some(e.clone());
            app.push_system(e);
        }
        WorkerEvent::Error(e) => {
            app.active_download = None;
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
    cancel_flag: &AtomicBool,
) {
    // Global shortcuts
    if mods.contains(KeyModifiers::CONTROL) {
        match code {
            KeyCode::Char('c') => {
                if app.is_generating && !cancel_flag.swap(true, Ordering::SeqCst) {
                    app.status_toast = Some("Stopping generation…".into());
                } else {
                    app.should_quit = true;
                }
                return;
            }
            KeyCode::Char('o') => {
                app.local_models = scan_local_models();
                app.modal = if app.modal == ModalMode::Models { ModalMode::None } else { ModalMode::Models };
                app.modal_selected = 0;
                return;
            }
            KeyCode::Char('t') => {
                app.show_thinking = !app.show_thinking;
                app.status_toast = Some(format!(
                    "Reasoning display: {}",
                    if app.show_thinking { "EXPANDED" } else { "COLLAPSED" }
                ));
                return;
            }
            KeyCode::Char('l') => {
                if app.is_generating { cancel_flag.store(true, Ordering::SeqCst); app.discard_generation = true; }
                reset_chat(app);
                if send_worker(app, cmd_tx, WorkerCmd::ClearKv) {
                    app.status_toast = Some("Cleared conversation & KV cache".into());
                }
                return;
            }
            _ => {}
        }
    }

    if code == KeyCode::F(2) {
        app.local_models = scan_local_models();
        app.modal = if app.modal == ModalMode::Models { ModalMode::None } else { ModalMode::Models };
        app.modal_selected = 0;
        return;
    }
    // Modal navigation
    if app.modal != ModalMode::None {
        match code {
            KeyCode::Esc => {
                app.modal = ModalMode::None;
            }
            KeyCode::Up | KeyCode::Char('k') if app.modal == ModalMode::Help => scroll_help(app, false, 1),
            KeyCode::Down | KeyCode::Char('j') if app.modal == ModalMode::Help => scroll_help(app, true, 1),
            KeyCode::PageUp if app.modal == ModalMode::Help => scroll_help(app, false, 8),
            KeyCode::PageDown if app.modal == ModalMode::Help => scroll_help(app, true, 8),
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
                    if app.is_loading {
                        app.status_toast = Some("Wait for the model to load".into());
                        app.modal = ModalMode::None;
                        return;
                    }
                    if app.is_generating { cancel_flag.store(true, Ordering::SeqCst); app.discard_generation = true; }
                    reset_chat(app);
                    let model = app.local_models[app.modal_selected].clone();
                    request_model_load(app, model, cmd_tx);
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
            scroll_up(app, 8);
        }
        KeyCode::PageDown => {
            scroll_down(app, 8);
        }
        KeyCode::Up if mods.contains(KeyModifiers::CONTROL) => scroll_up(app, 1),
        KeyCode::Down if mods.contains(KeyModifiers::CONTROL) => scroll_down(app, 1),
        KeyCode::Up if !app.input.text().contains('\n') => app.input.history_prev(),
        KeyCode::Down if !app.input.text().contains('\n') => app.input.history_next(),
        KeyCode::Home if app.input.is_empty() => { app.scroll_offset = 0; app.auto_scroll = false; }
        KeyCode::End if app.input.is_empty() => { app.scroll_offset = app.last_max_scroll.get(); app.auto_scroll = true; }
        KeyCode::Home => app.input.home(),
        KeyCode::End => app.input.end(),
        KeyCode::Left => app.input.left(),
        KeyCode::Right => app.input.right(),
        KeyCode::Backspace => app.input.backspace(),
        KeyCode::Delete => app.input.delete(),
        KeyCode::Char('a') if mods.contains(KeyModifiers::CONTROL) => app.input.home(),
        KeyCode::Char('e') if mods.contains(KeyModifiers::CONTROL) => app.input.end(),
        KeyCode::Char('u') if mods.contains(KeyModifiers::CONTROL) => app.input.delete_to_start(),
        KeyCode::Char('k') if mods.contains(KeyModifiers::CONTROL) => app.input.delete_to_end(),
        KeyCode::Char('w') if mods.contains(KeyModifiers::CONTROL) => app.input.delete_word_left(),
        KeyCode::Char('j') if mods.contains(KeyModifiers::CONTROL) => app.input.insert_char('\n'),
        KeyCode::Enter if mods.contains(KeyModifiers::ALT) => app.input.insert_char('\n'),
        KeyCode::Enter => {
            if !app.input.text().trim_start().starts_with('/') {
                if app.is_generating {
                    app.status_toast = Some("Generating… press Esc to stop first".into());
                    return;
                }
                if app.is_loading {
                    app.status_toast = Some("Wait for the model to load".into());
                    return;
                }
            }
            let input = app.input.take();
            let line = input.trim();
            if line.is_empty() {
                return;
            }
            if line.starts_with('/') {
                if app.is_generating && matches!(line.split_whitespace().next(), Some("/clear" | "/models" | "/m" | "/quit" | "/exit" | "/q")) {
                    cancel_flag.store(true, Ordering::SeqCst);
                    app.discard_generation = true;
                }
                handle_slash_command(app, line, cmd_tx, cancel_flag);
            } else if generation_ready(app) {
                submit_user_message(app, input, cmd_tx, cancel_flag);
            }
        }
        KeyCode::Char(c) if !c.is_control() && !mods.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) => {
            app.input.insert_char(c);
        }
        _ => {}
    }
}

fn reset_chat(app: &mut AppState) {
    replace_chat(app, store::new_chat_id(), Vec::new());
}

fn replace_chat(app: &mut AppState, chat_id: u64, messages: Vec<ChatMessage>) {
    app.chat_id = chat_id;
    app.conv_epoch += 1;
    app.messages = messages;
    app.render_cache.clear();
    app.streaming_text.clear();
    app.live_diff_tokens.clear();
    app.live_diff_conf.clear();
    app.live_diff_frozen.clear();
    app.live_diffusion_block = 0;
    app.live_diffusion_step = 0;
    app.governor.pruned_think_tokens = 0;
    app.scroll_offset = 0;
    app.last_max_scroll.set(0);
    app.auto_scroll = true;
}

fn scroll_up(app: &mut AppState, amount: usize) {
    let max = app.last_max_scroll.get();
    let current = if app.auto_scroll { max } else { app.scroll_offset.min(max) };
    app.scroll_offset = current.saturating_sub(amount);
    app.auto_scroll = false;
}
fn scroll_down(app: &mut AppState, amount: usize) {
    let max = app.last_max_scroll.get();
    let current = if app.auto_scroll { max } else { app.scroll_offset.min(max) };
    app.scroll_offset = current.saturating_add(amount).min(max);
    app.auto_scroll = app.scroll_offset >= max;
}

fn scroll_help(app: &mut AppState, down: bool, amount: u16) {
    let max = app.help_max_scroll.get();
    let current = app.help_scroll.min(max);
    app.help_scroll = if down { current.saturating_add(amount).min(max) } else { current.saturating_sub(amount) };
}

fn assistant_accent(model: Option<&ModelInfo>, label: &str) -> Color {
    let (basil, nanbeige) = match model {
        Some(info) => (info.is_diffusion, info.arch_name == "nanbeige"),
        None => {
            let label = label.to_ascii_lowercase();
            (label.contains("basil"), label.contains("nanbeige"))
        }
    };
    if basil { Color::Rgb(74, 222, 128) }
    else if nanbeige { Color::Rgb(251, 191, 36) }
    else { Color::Rgb(56, 189, 248) }
}

/// Save the conversation under `name`; returns the save time recorded in the file.
fn save_chat(app: &AppState, name: &str) -> Result<u64> {
    store::validate_name(name)?;
    let messages = app.messages.iter().map(|m| SavedMessage {
        role: match m.role {
            MessageRole::User => "user",
            MessageRole::Assistant => "assistant",
            MessageRole::System => "system",
        }.into(),
        label: m.model_label.clone(),
        content: m.content.clone(),
        meta: m.meta_line.clone(),
    }).collect();
    let chat = SavedChat::new(
        app.chat_id, app.loaded_path.clone().unwrap_or_default(), app.loaded_display.clone(), messages,
    );
    store::save_in(&app.sessions_dir, name, &chat)?;
    Ok(chat.saved_at_unix)
}

fn load_chat(app: &mut AppState, name: &str, cmd_tx: &Sender<WorkerCmd>) {
    if app.is_generating || app.is_loading {
        app.status_toast = Some("Wait for the engine before loading a chat".into());
        return;
    }
    let saved = match store::load_in(&app.sessions_dir, name) {
        Ok(chat) => chat,
        Err(err) => {
            app.push_system(format!("Could not load chat: {err:#}"));
            return;
        }
    };
    let model_matches = app.loaded_path.as_ref() == Some(&saved.model_path);
    let stamp = saved.saved_at_unix;
    let mut messages = Vec::with_capacity(saved.messages.len());
    for m in saved.messages {
        let role = match m.role.as_str() {
            "user" => MessageRole::User,
            "assistant" => MessageRole::Assistant,
            "system" => MessageRole::System,
            _ => {
                app.push_system("Could not load chat: invalid message role");
                return;
            }
        };
        let accent_hint = (role == MessageRole::Assistant).then(|| {
            let info = app.loaded_model.as_ref().filter(|_| model_matches && m.label == saved.model_name);
            assistant_accent(info, &m.label)
        });
        messages.push(ChatMessage { role, model_label: m.label, content: m.content, meta_line: m.meta, accent_hint });
    }
    replace_chat(app, saved.chat_id, messages);
    if !send_worker(app, cmd_tx, WorkerCmd::ClearKv) {
        return;
    }
    app.status_toast = Some(format!("Loaded chat '{name}'"));
    if !model_matches && !saved.model_path.as_os_str().is_empty() {
        match saved.model_path.metadata() {
            Ok(meta) if meta.is_file() || meta.is_dir() => {
                let model = model_at_path(app, &saved.model_path, &saved.model_name, meta.is_dir());
                request_model_load(app, model, cmd_tx);
            }
            _ if app.loaded_model.is_some() => app.push_system("Saved model is unavailable. Keeping the current model."),
            _ => app.push_system("Saved model is unavailable."),
        }
    }
    if name == store::LAST {
        // Queued behind the model load: the cached context saved at exit comes back
        // if it belongs to this revision of the chat.
        let restore = WorkerCmd::RestoreSnapshot { chat_id: app.chat_id, stamp, epoch: app.conv_epoch, dir: app.sessions_dir.clone() };
        send_worker(app, cmd_tx, restore);
    }
}

fn saved_age(now: u64, saved_at: u64) -> String {
    let minutes = now.saturating_sub(saved_at) / 60;
    match minutes {
        0 => "just now".into(),
        1..=59 => format!("{minutes} min ago"),
        60..=1439 => format!("{} hr ago", minutes / 60),
        1440..=2879 => "1 day ago".into(),
        _ => format!("{} days ago", minutes / 1440),
    }
}

fn list_chats(app: &mut AppState) {
    if let Err(err) = std::fs::read_dir(&app.sessions_dir)
        && err.kind() != io::ErrorKind::NotFound
    {
        app.push_system(format!("Could not list saved chats: {err}"));
        return;
    }
    let now = store::unix_now();
    let mut summary = String::from("Saved chats:");
    for (name, turns, model, saved_at) in store::list_in(&app.sessions_dir) {
        let model = if model.is_empty() { "no model" } else { &model };
        let unit = if turns == 1 { "turn" } else { "turns" };
        summary.push_str(&format!("\n{name} · {turns} {unit} · {model} · {}", saved_age(now, saved_at)));
    }
    app.push_system(if summary == "Saved chats:" { "No saved chats.".into() } else { summary });
}

fn handle_slash_command(app: &mut AppState, cmd_line: &str, cmd_tx: &Sender<WorkerCmd>, cancel_flag: &AtomicBool) {
    let mut parts = cmd_line.split_whitespace();
    let cmd = parts.next().unwrap_or("");
    let arg = parts.next().unwrap_or("");

    match cmd {
        "/quit" | "/exit" | "/q" => app.should_quit = true,
        "/help" => {
            app.help_scroll = 0;
            app.modal = ModalMode::Help;
        }
        "/save" | "/load" if arg.is_empty() || parts.next().is_some() => app.push_system(format!("Usage: {cmd} <name>")),
        "/save" => match save_chat(app, arg) {
            Ok(_) => app.status_toast = Some(format!("Saved chat '{arg}'")),
            Err(err) => app.push_system(format!("Could not save chat: {err:#}")),
        },
        "/load" => load_chat(app, arg, cmd_tx),
        "/resume" => load_chat(app, store::LAST, cmd_tx),
        "/sessions" => list_chats(app),
        "/regen" => regenerate(app, cmd_tx, cancel_flag),
        "/max" => {
            if let Ok(n) = arg.parse::<i32>() && (64..=4096).contains(&n) && parts.next().is_none() {
                app.max_new_tokens = n;
                app.status_toast = Some(format!("Reply limit set to {n} tokens"));
            } else {
                app.push_system("Usage: /max <64..4096>");
            }
        }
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
            reset_chat(app);
            if send_worker(app, cmd_tx, WorkerCmd::ClearKv) {
                app.status_toast = Some("Conversation & KV cache reset".into());
            }
        }
        "/think" => {
            match arg {
                "on" => app.governor.enable_thinking = true,
                "off" => app.governor.enable_thinking = false,
                "show" => app.show_thinking = true,
                "hide" => app.show_thinking = false,
                "" | "toggle" => app.governor.enable_thinking = !app.governor.enable_thinking,
                "budget" => {
                    if let Some(n) = parts.next().and_then(|n| n.parse::<usize>().ok())
                        && (32..=4096).contains(&n) && parts.next().is_none()
                    {
                        app.governor.think_budget = n;
                        app.status_toast = Some(format!("Reasoning budget set to {n} tokens"));
                    } else {
                        app.push_system("Usage: /think budget <32..4096>");
                    }
                    return;
                }
                _ => {
                    app.push_system("Usage: /think [on|off|show|hide|toggle|budget <32..4096>]");
                    return;
                }
            }
            app.status_toast = Some(format!("Thinking generation: {} · Ctrl+T display: {}", if app.governor.enable_thinking { "ON" } else { "OFF" }, if app.show_thinking { "EXPANDED" } else { "COLLAPSED" }));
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
        "/threads" if app.is_generating || app.is_loading => {
            app.status_toast = Some("Wait for the engine before changing threads".into());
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
        "/temp" => {
            if let Ok(t) = arg.parse::<f32>() && t.is_finite() && (0.0..=2.0).contains(&t) {
                app.temperature = Some(t);
                let mode = if t <= 1e-4 { "greedy" } else { "sampled" };
                app.status_toast = Some(format!("Temperature set to {t:.2} ({mode})"));
            } else {
                let current = app.temperature.map_or_else(|| "model default".into(), |t| format!("{t:.2}"));
                app.push_system(format!("Current temperature: {current} · Usage: /temp <0.0..2.0> (0 = greedy)"));
            }
        }
        "/ctx" => {
            if arg.is_empty() {
                app.push_system(format!(
                    "Context: {}/{} tok · {} KV · auto={} · pruned_think~{} tok",
                    app.governor.kv_used,
                    app.governor.active_ctx,
                    if app.governor.kv_quant_q8 { "Q8_0" } else { "F16" },
                    app.governor.auto_adjust,
                    app.governor.pruned_think_tokens
                ));
            } else if arg == "trim" || arg == "compact" {
                let keep_tokens = (app.governor.kv_used.max(0) as usize / 2).max(128);
                let _ = cmd_tx.send(WorkerCmd::TrimKv { keep_tokens });
            } else if arg == "auto" {
                app.governor.auto_adjust = !app.governor.auto_adjust;
                app.status_toast = Some(format!("Auto dynamic context: {}", app.governor.auto_adjust));
            } else if let Ok(n) = arg.parse::<i32>() && n >= 256 {
                let kvq = if app.governor.kv_quant_q8 { 1 } else { 0 };
                let _ = cmd_tx.send(WorkerCmd::ResizeKv { new_ctx: n, kv_quant: kvq });
                app.governor.last_event = Some(GovernorEvent {
                    summary: format!("Context window resized to {n} tokens"),
                    pressure: PressureState::Nominal,
                });
                app.clock.trigger_flash();
            } else {
                app.push_system("Usage: /ctx [<tokens>|trim|auto]");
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
            let _ = cmd_tx.send(WorkerCmd::RunBench { threads: app.governor.active_threads });
            app.status_toast = Some("Benchmark queued".into());
        }
        _ => {
            app.push_system(format!("Unknown command '{cmd}'. Type /help for commands."));
        }
    }
}

fn generation_ready(app: &mut AppState) -> bool {
    if app.worker_stopped {
        app.status_toast = Some(ENGINE_STOPPED.into());
    } else if app.is_loading {
        app.status_toast = Some("Wait for the model to load".into());
    } else if app.loaded_model.is_none() {
        app.push_system("No model loaded yet. Open /models to load or pull Basil-1B / Nanbeige4.3-3B.");
    } else {
        return true;
    }
    false
}

fn regenerate(app: &mut AppState, cmd_tx: &Sender<WorkerCmd>, cancel_flag: &AtomicBool) {
    if app.is_generating {
        app.status_toast = Some("Stop generation before regenerating".into());
        return;
    }
    let mut turns = app.messages.iter().rev().filter(|m| m.role != MessageRole::System);
    if !matches!(app.messages.last(), Some(m) if m.role == MessageRole::Assistant)
        || !matches!(turns.nth(1), Some(m) if m.role == MessageRole::User)
    {
        app.status_toast = Some("No last reply to regenerate".into());
        return;
    }
    if generation_ready(app) {
        let reply = app.messages.pop().expect("last message is an assistant reply");
        app.conv_epoch += 1;
        app.render_cache.truncate(app.messages.len());
        if !generate_reply(app, cmd_tx, cancel_flag) {
            // Put the reply back before the engine stopped message.
            app.messages.insert(app.messages.len() - 1, reply);
        }
    }
}

fn submit_user_message(app: &mut AppState, text: String, cmd_tx: &Sender<WorkerCmd>, cancel_flag: &AtomicBool) {
    app.messages.push(ChatMessage {
        role: MessageRole::User,
        model_label: "you".into(),
        content: text,
        meta_line: None,
        accent_hint: None,
    });

    generate_reply(app, cmd_tx, cancel_flag);
}

fn build_prompt_turns(messages: &[ChatMessage], governor: &mut ContextGovernor) -> (Vec<ChatTurn>, usize) {
    let mut turns: Vec<ChatTurn> = Vec::new();
    governor.pruned_think_tokens = 0;
    let mut est_chars = 0usize;
    for m in messages {
        match m.role {
            MessageRole::User => {
                est_chars += m.content.len();
                turns.push(ChatTurn { role: "user".into(), content: m.content.clone() });
            }
            MessageRole::Assistant => {
                let cleaned = governor.prune_historical_thinking(&m.content);
                if cleaned.trim().is_empty() {
                    if turns.last().is_some_and(|t| t.role == "user")
                        && let Some(dropped) = turns.pop()
                    {
                        est_chars = est_chars.saturating_sub(dropped.content.len());
                    }
                    continue;
                }
                est_chars += cleaned.len();
                turns.push(ChatTurn { role: "assistant".into(), content: cleaned });
            }
            MessageRole::System => {}
        }
    }
    (turns, est_chars)
}

fn generate_reply(app: &mut AppState, cmd_tx: &Sender<WorkerCmd>, cancel_flag: &AtomicBool) -> bool {
    // Build turn list with harness-level historical `<think>` pruning!
    let (turns, est_chars) = build_prompt_turns(&app.messages, &mut app.governor);

    // Evaluate dynamic context governor BEFORE running the turn!
    let proj_tokens = (est_chars / 3).max(32);
    let think_budget = if app.governor.enable_thinking { app.governor.think_budget } else { 0 };
    if let ContextAction::ShrinkAndThrottle { new_ctx, new_threads, .. } =
        app.governor.evaluate_before_turn(proj_tokens, app.max_new_tokens as usize + think_budget)
    {
        set_num_threads(new_threads);
        let _ = cmd_tx.send(WorkerCmd::ResizeKv { new_ctx, kv_quant: 1 });
        app.clock.trigger_flash();
    }

    let params = FreakyGenParams {
        max_new_tokens: app.max_new_tokens,
        basil_mode: app.basil_mode,
        basil_loops: app.basil_loops,
        ..Default::default()
    };

    cancel_flag.store(false, Ordering::SeqCst);
    let cmd = WorkerCmd::Generate {
        turns,
        epoch: app.conv_epoch,
        enable_thinking: app.governor.enable_thinking,
        think_budget,
        temperature_override: app.temperature,
        auto_ctx: app.governor.auto_adjust,
        params,
    };
    if !send_worker(app, cmd_tx, cmd) {
        return false;
    }
    app.is_generating = true;
    app.discard_generation = false;
    app.streaming_text.clear();
    app.live_diff_tokens.clear();
    app.auto_scroll = true;
    true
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
            app.governor.pressure = PressureState::Tight;
            app.governor.last_event = Some(GovernorEvent {
                summary: "Context grew from 4096 to 8192 tokens".into(),
                pressure: PressureState::Tight,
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
                meta_line: Some("48 tok · 11.4 tok/s · prefill 27 tok in 0.4s".into()),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scroll_and_generation_input_are_bounded() {
        let mut app = AppState::new(CpuInfo::detect());
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        app.last_max_scroll.set(20);
        scroll_up(&mut app, 8);
        assert_eq!(app.scroll_offset, 12);
        assert!(!app.auto_scroll);
        handle_worker_event(&mut app, WorkerEvent::Token("a".into()));
        assert!(!app.auto_scroll);
        scroll_down(&mut app, 100);
        assert_eq!(app.scroll_offset, 20);
        assert!(app.auto_scroll);
        app.is_generating = true;
        app.input.set("hello");
        app.input.left();
        handle_key(&mut app, KeyCode::Enter, KeyModifiers::NONE, &tx, &cancel);
        assert_eq!(app.input.text(), "hello");
        assert_eq!(app.input.cursor(), 4);
        assert!(rx.try_recv().is_err());
        app.input.set("/clear");
        let old_id = app.chat_id;
        handle_key(&mut app, KeyCode::Enter, KeyModifiers::NONE, &tx, &cancel);
        assert!(cancel.load(Ordering::SeqCst));
        assert!(app.discard_generation);
        assert_ne!(app.chat_id, old_id);
        assert_eq!(app.conv_epoch, 2);
        assert!(matches!(rx.try_recv(), Ok(WorkerCmd::ClearKv)));
    }

    #[test]
    fn prompt_editing_keys_move_and_delete_at_cursor() {
        let mut app = AppState::new(CpuInfo::detect());
        let (tx, rx) = mpsc::channel();
        let cancel = AtomicBool::new(false);
        let none = KeyModifiers::NONE;
        let ctrl = KeyModifiers::CONTROL;
        app.input.set("a界 bc");
        let steps = [
            (KeyCode::Left, none, "a界 bc", 6),
            (KeyCode::Right, none, "a界 bc", 7),
            (KeyCode::Char('a'), ctrl, "a界 bc", 0),
            (KeyCode::Right, none, "a界 bc", 1),
            (KeyCode::Delete, none, "a bc", 1),
            (KeyCode::Backspace, none, " bc", 0),
            (KeyCode::Char('e'), ctrl, " bc", 3),
            (KeyCode::Char('w'), ctrl, " ", 1),
            (KeyCode::Char('u'), ctrl, "", 0),
            (KeyCode::Char('x'), none, "x", 1),
            (KeyCode::Enter, KeyModifiers::ALT, "x\n", 2),
            (KeyCode::Char('j'), ctrl, "x\n\n", 3),
            (KeyCode::Home, none, "x\n\n", 0),
            (KeyCode::End, none, "x\n\n", 3),
            (KeyCode::Home, none, "x\n\n", 0),
            (KeyCode::Char('k'), ctrl, "", 0),
        ];
        for (key, mods, expected, cursor) in steps {
            handle_key(&mut app, key, mods, &tx, &cancel);
            assert_eq!(app.input.text(), expected, "{mods:?} {key:?}");
            assert_eq!(app.input.cursor(), cursor, "{mods:?} {key:?}");
        }
        app.last_max_scroll.set(20);
        for (key, mods, offset) in [(KeyCode::End, none, 20), (KeyCode::Up, ctrl, 19), (KeyCode::Down, ctrl, 20), (KeyCode::Home, none, 0)] {
            handle_key(&mut app, key, mods, &tx, &cancel);
            assert_eq!(app.scroll_offset, offset);
        }
        for line in ["/max 64", "/max 128"] {
            command(&mut app, line, &tx, &cancel);
        }
        app.input.set("draft");
        for (key, expected) in [(KeyCode::Up, "/max 128"), (KeyCode::Up, "/max 64"), (KeyCode::Down, "/max 128"), (KeyCode::Down, "draft")] {
            handle_key(&mut app, key, none, &tx, &cancel);
            assert_eq!(app.input.text(), expected);
        }
        app.input.set("a\nb");
        handle_key(&mut app, KeyCode::Up, none, &tx, &cancel);
        handle_key(&mut app, KeyCode::Down, none, &tx, &cancel);
        assert_eq!(app.input.text(), "a\nb");
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn bracketed_paste_inserts_without_running_commands() {
        let mut app = AppState::new(CpuInfo::detect());
        let (tx, rx) = mpsc::channel();
        let cancel = AtomicBool::new(false);
        handle_terminal_event(&mut app, Event::Paste("/quit\r\n/clear\u{3}".into()), &tx, &cancel);
        assert_eq!(app.input.text(), "/quit\n/clear");
        assert!(!app.should_quit);
        assert!(app.messages.is_empty());
        assert!(rx.try_recv().is_err());
    }

    struct TestSessions(PathBuf);

    impl TestSessions {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!("freakychat-ui-{}", store::new_chat_id()));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestSessions {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).expect("remove test sessions directory");
        }
    }

    fn command(app: &mut AppState, text: &str, tx: &Sender<WorkerCmd>, cancel: &AtomicBool) {
        app.input.set(text);
        handle_key(app, KeyCode::Enter, KeyModifiers::NONE, tx, cancel);
    }

    #[test]
    fn rejected_turn_returns_the_message_to_the_prompt() {
        let mut app = AppState::new(CpuInfo::detect());
        apply_demo_scene(&mut app, "nanbeige");
        let before = app.messages.len();
        app.messages.push(ChatMessage {
            role: MessageRole::User,
            model_label: "you".into(),
            content: "a very long question".into(),
            meta_line: None,
            accent_hint: None,
        });
        app.is_generating = true;
        handle_worker_event(&mut app, WorkerEvent::TurnRejected("does not fit".into()));
        assert!(!app.is_generating);
        assert_eq!(app.input.text(), "a very long question");
        assert_eq!(app.messages.len(), before + 1);
        assert_eq!(app.messages.last().unwrap().role, MessageRole::System);
    }

    #[test]
    fn resuming_the_last_chat_asks_for_its_cached_context() {
        let dir = TestSessions::new();
        let mut app = AppState::new(CpuInfo::detect());
        app.sessions_dir = dir.0.clone();
        let (tx, rx) = mpsc::channel();
        apply_demo_scene(&mut app, "nanbeige");
        app.is_generating = false;
        let chat_id = app.chat_id;
        let saved_at = save_chat(&app, store::LAST).unwrap();
        reset_chat(&mut app);
        load_chat(&mut app, store::LAST, &tx);
        assert!(matches!(rx.try_recv(), Ok(WorkerCmd::ClearKv)));
        let Ok(WorkerCmd::RestoreSnapshot { chat_id: id, stamp, epoch, dir: from }) = rx.try_recv() else {
            panic!("expected a snapshot restore")
        };
        assert_eq!((id, stamp, epoch, from), (chat_id, saved_at, app.conv_epoch, dir.0.clone()));
    }

    #[test]
    fn save_load_restores_messages_and_epoch_and_validates_names() {
        let dir = TestSessions::new();
        let mut app = AppState::new(CpuInfo::detect());
        app.sessions_dir = dir.0.clone();
        let (tx, rx) = mpsc::channel();
        let cancel = AtomicBool::new(false);
        apply_demo_scene(&mut app, "nanbeige");
        app.is_generating = false;
        app.push_system("note");
        let chat_id = app.chat_id;
        let expected = app.messages.iter().map(|m| (m.role, m.content.clone(), m.meta_line.clone(), m.accent_hint)).collect::<Vec<_>>();
        command(&mut app, "/save notes", &tx, &cancel);
        reset_chat(&mut app);
        let epoch = app.conv_epoch;
        command(&mut app, "/load notes", &tx, &cancel);
        assert_eq!(app.chat_id, chat_id);
        assert_eq!(app.conv_epoch, epoch + 1);
        assert_eq!(app.messages.iter().map(|m| (m.role, m.content.clone(), m.meta_line.clone(), m.accent_hint)).collect::<Vec<_>>(), expected);
        assert!(matches!(rx.try_recv(), Ok(WorkerCmd::ClearKv)));
        command(&mut app, "/save ../escape", &tx, &cancel);
        assert!(app.messages.last().unwrap().content.contains("Session names"));
        assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 1);
        app.is_generating = true;
        command(&mut app, "/load notes", &tx, &cancel);
        assert_eq!(app.conv_epoch, epoch + 1);
        assert!(app.status_toast.as_deref().unwrap().contains("Wait"));
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn saved_model_path_is_committed_only_after_loading() {
        let dir = TestSessions::new();
        let path = dir.0.join("test.gguf");
        std::fs::write(&path, []).unwrap();
        let mut app = AppState::new(CpuInfo::detect());
        app.sessions_dir = dir.0.clone();
        let (tx, rx) = mpsc::channel();
        let cancel = AtomicBool::new(false);
        let saved = SavedChat::new(42, path.clone(), "test model".into(), Vec::new());
        store::save_in(&dir.0, store::LAST, &saved).unwrap();
        command(&mut app, "/resume", &tx, &cancel);
        assert!(matches!(rx.try_recv(), Ok(WorkerCmd::ClearKv)));
        assert!(matches!(rx.try_recv(), Ok(WorkerCmd::LoadLocal { model, .. }) if model.path == path));
        assert!(app.loaded_path.is_none());
        assert!(app.is_loading);
        apply_demo_scene(&mut app, "nanbeige");
        let info = app.loaded_model.take().unwrap();
        handle_worker_event(&mut app, WorkerEvent::ModelLoaded { info, display_name: saved.model_name });
        assert_eq!(app.loaded_path.as_ref(), Some(&path));
        handle_worker_event(&mut app, WorkerEvent::ModelUnloaded);
        assert!(app.loaded_path.is_none());
    }

    #[test]
    fn regen_replaces_only_last_reply_and_uses_token_limit() {
        let mut app = AppState::new(CpuInfo::detect());
        let (tx, rx) = mpsc::channel();
        let cancel = AtomicBool::new(false);
        apply_demo_scene(&mut app, "nanbeige");
        app.is_generating = false;
        app.governor.auto_adjust = false;
        let earlier = app.messages.clone();
        app.messages.extend(earlier.clone());
        let epoch = app.conv_epoch;
        command(&mut app, "/max 1024", &tx, &cancel);
        command(&mut app, "/regen", &tx, &cancel);
        assert_eq!(app.messages.len(), 3);
        assert_eq!(app.messages[1].content, earlier[1].content);
        assert_eq!(app.conv_epoch, epoch + 1);
        let WorkerCmd::Generate { turns, params, epoch: sent_epoch, .. } = rx.try_recv().unwrap() else { panic!("expected regeneration") };
        assert_eq!(sent_epoch, epoch + 1);
        assert_eq!(params.max_new_tokens, 1024);
        assert_eq!(turns.iter().map(|t| t.role.as_str()).collect::<Vec<_>>(), ["user", "assistant", "user"]);
        assert_eq!(turns[2].content, earlier[0].content);
        assert!(app.is_generating);
        command(&mut app, "/regen", &tx, &cancel);
        assert_eq!(app.conv_epoch, epoch + 1);
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn max_tokens_are_bounded_and_thread_changes_wait_for_idle() {
        let mut app = AppState::new(CpuInfo::detect());
        let (tx, rx) = mpsc::channel();
        let cancel = AtomicBool::new(false);
        assert_eq!(app.max_new_tokens, 512);
        for (input, expected) in [("/max 64", 64), ("/max 63", 64), ("/max 4096", 4096), ("/max 4097", 4096), ("/max x", 4096)] {
            command(&mut app, input, &tx, &cancel);
            assert_eq!(app.max_new_tokens, expected);
        }
        app.is_generating = true;
        let before = app.governor.active_threads;
        command(&mut app, "/threads 1", &tx, &cancel);
        assert_eq!(app.governor.active_threads, before);
        assert!(app.status_toast.as_deref().unwrap().contains("changing threads"));
        assert!(rx.try_recv().is_err());
    }

    fn done(generated_tokens: i32) -> WorkerEvent {
        WorkerEvent::GenerationDone {
            full_text: "answer".into(),
            stats: crate::ffi::FreakyGenStats { generated_tokens, ..Default::default() },
            model_label: "Basil-1B".into(),
        }
    }

    #[test]
    fn zero_tokens_do_not_add_an_assistant_message_or_autosave() {
        let dir = TestSessions::new();
        let mut app = AppState::new(CpuInfo::detect());
        app.sessions_dir = dir.0.clone();
        app.is_generating = true;
        app.streaming_text.push_str("<think>");
        handle_worker_event(&mut app, done(0));
        assert!(app.messages.is_empty());
        assert!(!app.is_generating);
        assert!(app.streaming_text.is_empty());
        assert!(!dir.0.join("last.json").exists());
        assert_eq!(app.status_toast.as_deref(), Some("Stopped before the first token"));
    }

    #[test]
    fn reply_autosaves_and_reports_consecutive_save_errors_once() {
        let dir = TestSessions::new();
        let mut app = AppState::new(CpuInfo::detect());
        app.sessions_dir = dir.0.clone();
        handle_worker_event(&mut app, done(1));
        let chat = store::load_in(&dir.0, store::LAST).unwrap();
        assert_eq!(chat.chat_id, app.chat_id);
        assert_eq!(chat.messages[0].content, "answer");
        app.sessions_dir = dir.0.join("last.json");
        handle_worker_event(&mut app, done(1));
        handle_worker_event(&mut app, done(1));
        assert_eq!(app.messages.iter().filter(|m| m.role == MessageRole::System).count(), 1);
    }

    #[test]
    fn second_interrupt_quits_and_worker_stop_is_reported_once() {
        let mut app = AppState::new(CpuInfo::detect());
        let (tx, _rx) = mpsc::channel();
        let cancel = AtomicBool::new(false);
        app.is_generating = true;
        let key = KeyCode::Char('c');
        handle_key(&mut app, key, KeyModifiers::CONTROL, &tx, &cancel);
        assert!(cancel.load(Ordering::SeqCst));
        assert!(!app.should_quit);
        handle_key(&mut app, key, KeyModifiers::CONTROL, &tx, &cancel);
        assert!(app.should_quit);
        app.should_quit = false;
        app.is_loading = true;
        mark_worker_stopped(&mut app);
        mark_worker_stopped(&mut app);
        assert!(!app.is_generating && !app.is_loading);
        assert_eq!(app.messages.len(), 1);
        assert_eq!(app.messages[0].content, ENGINE_STOPPED);
        handle_key(&mut app, key, KeyModifiers::CONTROL, &tx, &cancel);
        assert!(app.should_quit);
    }

    #[test]
    fn unanswered_reasoning_turns_are_omitted_from_prompt_history() {
        let mut gov = ContextGovernor::new(&CpuInfo::detect());
        let msg = |role, content: &str| ChatMessage {
            role,
            model_label: if role == MessageRole::User { "you".into() } else { "Basil-1B".into() },
            content: content.into(),
            meta_line: None,
            accent_hint: None,
        };
        let messages = vec![
            msg(MessageRole::User, "First question"),
            msg(MessageRole::Assistant, "<think>plan</think>\nFirst answer"),
            msg(MessageRole::User, "Cancelled question"),
            msg(MessageRole::Assistant, "<think>cut off mid thought"),
            msg(MessageRole::User, "Empty after think"),
            msg(MessageRole::Assistant, "<think>done</think>\n   \n"),
            msg(MessageRole::User, "Current question"),
        ];
        let (turns, est_chars) = build_prompt_turns(&messages, &mut gov);
        let summary: Vec<(&str, &str)> = turns.iter().map(|t| (t.role.as_str(), t.content.as_str())).collect();
        assert_eq!(
            summary,
            vec![
                ("user", "First question"),
                ("assistant", "First answer"),
                ("user", "Current question"),
            ]
        );
        assert_eq!(est_chars, "First question".len() + "First answer".len() + "Current question".len());
    }
}
