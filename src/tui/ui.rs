use crate::context::PressureState;
use crate::hf::{Compatibility, HfInspectResult};
use crate::tui::anim::{
    basil_crystallization_spans, braille_spinner, brand_wordmark_spans, composer_rule_spans,
    context_meter_spans, kinetic_ribbon_spans, nanbeige_loop_pulse,
};
use crate::tui::app::{AppState, ChatMessage, MessageRole, ModalMode};
use crate::tui::theme::{Palette, ThemeMode};
use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Padding, Paragraph};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};
use std::cell::RefCell;

pub fn render_app(f: &mut Frame, app: &AppState) {
    let pal = Palette::for_mode(app.theme_mode);
    let light_mode = app.theme_mode == ThemeMode::Daylight;
    let area = f.area();

    // Base background fill
    if pal.bg != Color::Reset {
        f.render_widget(Block::default().style(Style::default().bg(pal.bg)), area);
    }

    // Minimalist 3-zone vertical stack (zero sidebars!)
    let input_rows = app.input.text().split('\n').take(6).count() as u16;
    let composer_height = (3 + input_rows + u16::from(app.active_download.is_some()))
        .min(area.height.saturating_sub(2).max(1));
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),              // Slim animated 1-line header
            Constraint::Length(1),              // Subtle 1-line hairline / governor banner
            Constraint::Min(0),                // Open borderless conversation canvas
            Constraint::Length(composer_height), // Floating bottom composer
        ])
        .split(area);

    render_header(f, chunks[0], app, &pal, light_mode);
    render_subbar(f, chunks[1], app, &pal);
    render_canvas(f, chunks[2], app, &pal, light_mode);
    render_composer(f, chunks[3], app, &pal, light_mode);

    // Sleek modal overlay ONLY when user opens /models, /pull, or /help
    if app.modal != ModalMode::None {
        render_modal(f, area, app, &pal, light_mode);
    }
}

fn active_accent(app: &AppState, pal: &Palette) -> Color {
    match &app.loaded_model {
        Some(m) if m.is_diffusion => pal.basil_lime,
        Some(m) if m.arch_name == "nanbeige" => pal.nanbeige_gold,
        Some(_) => pal.user_cyan,
        None => pal.basil_lime,
    }
}

fn render_header(f: &mut Frame, area: Rect, app: &AppState, pal: &Palette, light_mode: bool) {
    let compact = area.width < 96;
    let mut left: Vec<Span> = Vec::new();
    left.push(Span::raw(" "));
    left.extend(brand_wordmark_spans(&app.clock, light_mode));

    let accent = active_accent(app, pal);
    if let Some(m) = &app.loaded_model {
        left.push(Span::styled(" · ", Style::default().fg(pal.fg_dim)));
        left.push(Span::styled(
            m.model_name.clone(),
            Style::default().fg(accent).add_modifier(Modifier::BOLD),
        ));
        if !compact {
            left.push(Span::styled(
                format!(" {}", m.quant_label),
                Style::default().fg(pal.fg_muted),
            ));
        }
        if app.last_tps > 0.1 {
            left.push(Span::styled(
                format!(" {:.1}{}", app.last_tps, if compact { "t/s" } else { " tok/s" }),
                Style::default().fg(pal.mint),
            ));
        }
    } else {
        left.push(Span::styled(" · ", Style::default().fg(pal.fg_dim)));
        left.push(Span::styled("no model loaded", Style::default().fg(pal.fg_muted)));
    }

    // Right side: Dynamic Context meter + KV quant + Zen3 core count (width-aware, zero collision!)
    let mut right: Vec<Span> = Vec::new();
    let gov = &app.governor;
    if app.loaded_model.is_some() {
        right.push(Span::styled("ctx ", Style::default().fg(pal.fg_dim)));
        right.extend(context_meter_spans(gov.fill_ratio(), pal));
        right.push(Span::styled(
            format!(
                " {}/{} {} ",
                fmt_k(gov.kv_used),
                fmt_k(gov.active_ctx),
                if gov.kv_quant_q8 { "Q8" } else { "F16" }
            ),
            Style::default().fg(pal.fg_muted),
        ));
    }
    if !compact || app.loaded_model.is_none() {
        right.push(Span::styled(
            format!("{}c Zen3 ", gov.active_threads),
            Style::default().fg(pal.fg_dim),
        ));
    }

    let left_w: usize = left.iter().map(|s| s.content.width()).sum();
    let right_w: usize = right.iter().map(|s| s.content.width()).sum();
    let pad = (area.width as usize).saturating_sub(left_w + right_w);

    let mut line_spans = left;
    if pad >= 2 {
        line_spans.push(Span::raw(" ".repeat(pad)));
        line_spans.extend(right);
    } else if pad == 1 {
        line_spans.push(Span::raw(" "));
        line_spans.extend(right);
    } else {
        line_spans.push(Span::raw("  "));
        line_spans.extend(right);
    }

    f.render_widget(
        Paragraph::new(Line::from(line_spans)).style(Style::default().bg(pal.bg)),
        area,
    );
}

fn render_subbar(f: &mut Frame, area: Rect, app: &AppState, pal: &Palette) {
    // Show dynamic context governor banner when active/flashing, else clean hairline rule
    if let Some(ev) = &app.governor.last_event
        && (app.clock.banner_flash_ticks > 0 || ev.pressure != PressureState::Nominal)
    {
        let col = match ev.pressure {
            PressureState::Nominal => pal.mint,
            PressureState::Tight => pal.nanbeige_gold,
            PressureState::NearFull | PressureState::Guarded => pal.governor_coral,
        };
        let line = Line::from(vec![
            Span::styled(" ▸ ", Style::default().fg(col).add_modifier(Modifier::BOLD)),
            Span::styled(
                format!("[{}] ", ev.pressure.label()),
                Style::default().fg(col).add_modifier(Modifier::BOLD),
            ),
            Span::styled(ev.summary.clone(), Style::default().fg(pal.fg_muted)),
        ]);
        f.render_widget(Paragraph::new(line), area);
        return;
    }

    if let Some(status) = &app.status_toast {
        let line = Line::from(vec![
            Span::styled(" ▸ ", Style::default().fg(pal.user_cyan)),
            Span::styled(status.clone(), Style::default().fg(pal.fg_muted)),
        ]);
        f.render_widget(Paragraph::new(line), area);
        return;
    }

    f.render_widget(
        Paragraph::new(Line::from(Span::styled(
            "─".repeat(area.width as usize),
            Style::default().fg(pal.rule),
        ))),
        area,
    );
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct LayoutKey {
    width: usize,
    show_thinking: bool,
    theme: ThemeMode,
    accent: Color,
}

struct CachedMessage {
    content_len: usize,
    lines: Vec<Line<'static>>,
}

#[derive(Default)]
struct CanvasLayout {
    key: Option<LayoutKey>,
    history: Vec<CachedMessage>,
    line_ends: Vec<usize>,
    // (history length, streaming byte length) identifies a prefix of one turn.
    streaming: Option<((usize, usize), Vec<Line<'static>>)>,
}

/// Layout for append-only history. Call `truncate` before replacing removed messages.
#[derive(Default)]
pub struct RenderCache(RefCell<CanvasLayout>);

impl RenderCache {
    pub fn clear(&self) {
        *self.0.borrow_mut() = CanvasLayout::default();
    }

    pub fn truncate(&self, n_messages: usize) {
        let mut cache = self.0.borrow_mut();
        cache.history.truncate(n_messages);
        cache.line_ends.truncate(n_messages);
        cache.streaming = None;
    }

    fn update_history(&self, messages: &[ChatMessage], key: LayoutKey, pal: &Palette) {
        if self.0.borrow().key != Some(key) {
            self.clear();
            self.0.borrow_mut().key = Some(key);
        }
        let (cached, keep) = {
            let cache = self.0.borrow();
            // A byte-length check catches some accidental edits without reading the text.
            let common = cache.history.len().min(messages.len());
            let keep = cache.history[..common].iter().zip(messages)
                .position(|(entry, msg)| entry.content_len != msg.content.len())
                .unwrap_or(common);
            (cache.history.len(), keep)
        };
        if keep != cached {
            self.truncate(keep);
        }
        let mut cache = self.0.borrow_mut();
        let mut end = cache.line_ends.last().copied().unwrap_or(0);
        for msg in &messages[keep..] {
            let lines = layout_message(msg, key, pal);
            end += lines.len();
            cache.history.push(CachedMessage { content_len: msg.content.len(), lines });
            cache.line_ends.push(end);
        }
    }
}

fn canvas_inner(area: Rect) -> Rect {
    Rect {
        x: area.x.saturating_add(2.min(area.width.saturating_sub(1))),
        y: area.y,
        width: area.width.saturating_sub(4).max(1).min(area.width),
        height: area.height,
    }
}

fn render_canvas(f: &mut Frame, area: Rect, app: &AppState, pal: &Palette, light_mode: bool) {
    if app.messages.is_empty() && !app.is_generating {
        app.render_cache.clear();
        render_welcome(f, area, app, pal, light_mode);
        return;
    }

    let inner = canvas_inner(area);
    let key = LayoutKey {
        width: inner.width.saturating_sub(4).max(1) as usize,
        show_thinking: app.show_thinking,
        theme: app.theme_mode,
        accent: active_accent(app, pal),
    };
    app.render_cache.update_history(&app.messages, key, pal);
    let mut cache = app.render_cache.0.borrow_mut();
    let history_height = cache.line_ends.last().copied().unwrap_or(0);
    let mut head = Vec::new();
    let mut tail = Vec::new();
    if app.is_generating {
        head.push(Line::raw(""));
        head.push(stream_header(app, pal, key.accent));
        append_diffusion_preview(&mut tail, app, pal);

        // New turns append a user message. Within a turn the stream only grows.
        // A later </think> can reclassify earlier text, so rebuild on growth.
        let prefix = (app.messages.len(), app.streaming_text.len());
        if cache.streaming.as_ref().map(|(cached, _)| *cached) != Some(prefix) {
            let mut lines = Vec::new();
            render_stream_text(&mut lines, app, key, pal);
            cache.streaming = Some((prefix, lines));
        }
    } else {
        cache.streaming = None;
    }
    tail.push(Line::raw(""));
    let streaming = cache.streaming.as_ref().map_or(&[][..], |(_, lines)| lines.as_slice());

    let visible = inner.height as usize;
    let total = history_height + head.len() + streaming.len() + tail.len();
    let max_scroll = total.saturating_sub(visible);
    app.last_max_scroll.set(max_scroll);
    let scroll = if app.auto_scroll { max_scroll } else { app.scroll_offset.min(max_scroll) };

    // Slice first so Paragraph's u16 scroll field cannot truncate long histories.
    let mut lines = Vec::with_capacity(visible.min(total));
    let first = cache.line_ends.partition_point(|&end| end <= scroll);
    let first_start = if first == 0 { 0 } else { cache.line_ends[first - 1] };
    let mut skip = scroll - first_start;
    for entry in &cache.history[first..] {
        lines.extend(entry.lines[skip..].iter().take(visible - lines.len()).cloned());
        if lines.len() == visible {
            break;
        }
        skip = 0;
    }
    lines.extend(head.iter().chain(streaming).chain(&tail)
        .skip(scroll.saturating_sub(history_height)).take(visible - lines.len()).cloned());
    f.render_widget(Paragraph::new(lines).style(Style::default().bg(pal.bg)), inner);
}

fn layout_message(msg: &ChatMessage, key: LayoutKey, pal: &Palette) -> Vec<Line<'static>> {
    let mut lines = vec![Line::raw("")];
    match msg.role {
        MessageRole::User => {
            lines.push(Line::from(vec![
                Span::styled("┃ ", Style::default().fg(pal.user_cyan).add_modifier(Modifier::BOLD)),
                Span::styled("you", Style::default().fg(pal.user_cyan).add_modifier(Modifier::BOLD)),
            ]));
            for wl in wrap_text(&msg.content, key.width) {
                lines.push(Line::from(vec![
                    Span::styled("┃ ", Style::default().fg(pal.user_cyan)),
                    Span::styled(wl, Style::default().fg(pal.fg)),
                ]));
            }
        }
        MessageRole::Assistant => {
            let rail_col = msg.accent_hint.unwrap_or(key.accent);
            let mut hdr = vec![
                Span::styled("┃ ", Style::default().fg(rail_col).add_modifier(Modifier::BOLD)),
                Span::styled(
                    msg.model_label.clone(),
                    Style::default().fg(rail_col).add_modifier(Modifier::BOLD),
                ),
            ];
            if let Some(meta) = &msg.meta_line {
                hdr.push(Span::styled(format!("  {meta}"), Style::default().fg(pal.fg_dim)));
            }
            lines.push(Line::from(hdr));
            render_content(&mut lines, &msg.content, false, key.show_thinking, key.width, rail_col, pal);
        }
        MessageRole::System => {
            for wl in wrap_text(&msg.content, key.width) {
                lines.push(Line::from(vec![
                    Span::styled("· ", Style::default().fg(pal.governor_coral)),
                    Span::styled(wl, Style::default().fg(pal.fg_muted)),
                ]));
            }
        }
    }
    lines
}

fn stream_header(app: &AppState, pal: &Palette, accent: Color) -> Line<'static> {
    let model_name = app
        .loaded_model
        .as_ref()
        .map(|m| m.model_name.as_str())
        .unwrap_or("engine");

    let mut hdr = vec![
        Span::styled("┃ ", Style::default().fg(accent).add_modifier(Modifier::BOLD)),
        Span::styled(
            format!("{} {}  ", braille_spinner(app.clock.tick), model_name),
            Style::default().fg(accent).add_modifier(Modifier::BOLD),
        ),
    ];
    if let Some(m) = &app.loaded_model {
        if m.is_diffusion {
            hdr.push(Span::styled(
                format!(
                    "block #{} · step {}/{} · {}x loop",
                    app.live_diffusion_block + 1,
                    app.live_diffusion_step,
                    m.block_size,
                    app.basil_loops_effective(m)
                ),
                Style::default().fg(pal.fg_muted),
            ));
        } else if m.n_loops > 1 {
            hdr.extend(nanbeige_loop_pulse(&app.clock, m.n_loops, pal));
        } else {
            hdr.push(Span::styled("streaming", Style::default().fg(pal.fg_muted)));
        }
    }
    Line::from(hdr)
}

fn render_stream_text(lines: &mut Vec<Line<'static>>, app: &AppState, key: LayoutKey, pal: &Palette) {
    if !app.streaming_text.is_empty() {
        render_content(lines, &app.streaming_text, true, key.show_thinking, key.width, key.accent, pal);
    }
}

/// Decide which tokens in `live_diff_tokens` are visible in the preview line below `denoise`,
/// hiding reasoning when `!show_thinking`.
/// Returns `None` when the entire live block is inside hidden thinking; otherwise returns one
/// `Option<&str>` per block slot (`None` = hidden reasoning slot, `Some(slice)` = visible slice).
fn diffusion_preview_slices<'a>(
    streaming_text: &str,
    live_diff_tokens: &'a [String],
    show_thinking: bool,
) -> Option<Vec<Option<&'a str>>> {
    if show_thinking {
        return Some(live_diff_tokens.iter().map(|s| Some(s.as_str())).collect());
    }
    let segments = parse_thinking(streaming_text, true);
    let open_in_stream = matches!(segments.last(), Some(ContentSegment::Thinking { closed: false, .. }));
    let closed_in_stream = segments.iter().any(|s| matches!(s, ContentSegment::Thinking { closed: true, .. }));
    if !open_in_stream && closed_in_stream {
        return Some(live_diff_tokens.iter().map(|s| Some(s.as_str())).collect());
    }

    let mut in_thinking = open_in_stream;
    if !in_thinking {
        let open_pos = live_diff_tokens.iter().position(|t| t.contains("<think>"));
        let close_pos = live_diff_tokens.iter().position(|t| t.contains("</think>"));
        let starts_thinking = match (open_pos, close_pos) {
            (Some(o), Some(c)) => o <= c,
            (Some(_), None) | (None, Some(_)) => true,
            (None, None) => false,
        };
        if !starts_thinking {
            return Some(live_diff_tokens.iter().map(|s| Some(s.as_str())).collect());
        }
        if open_pos.is_none() {
            in_thinking = true;
        }
    }

    let mut out = Vec::with_capacity(live_diff_tokens.len());
    let mut any_visible = false;
    for tok in live_diff_tokens {
        let s = tok.as_str();
        if !in_thinking {
            if let Some(open_at) = s.find("<think>") {
                let before = &s[..open_at];
                let after_open = &s[open_at + "<think>".len()..];
                if let Some(close_at) = after_open.find("</think>") {
                    let after = &after_open[close_at + "</think>".len()..];
                    let chosen = if !after.is_empty() { after } else { before };
                    if chosen.is_empty() {
                        out.push(None);
                    } else {
                        out.push(Some(chosen));
                        any_visible = true;
                    }
                } else {
                    in_thinking = true;
                    if before.is_empty() {
                        out.push(None);
                    } else {
                        out.push(Some(before));
                        any_visible = true;
                    }
                }
            } else {
                out.push(Some(s));
                any_visible = true;
            }
        } else if let Some(close_at) = s.find("</think>") {
            in_thinking = false;
            let after = &s[close_at + "</think>".len()..];
            if after.is_empty() {
                out.push(None);
            } else {
                out.push(Some(after));
                any_visible = true;
            }
        } else {
            out.push(None);
        }
    }
    any_visible.then_some(out)
}

fn append_diffusion_preview(lines: &mut Vec<Line<'static>>, app: &AppState, pal: &Palette) {
    if !app.live_diff_tokens.is_empty() {
        let visible = diffusion_preview_slices(
            &app.streaming_text,
            &app.live_diff_tokens,
            app.show_thinking,
        );
        let (heat, preview) = basil_crystallization_spans(
            &app.live_diff_tokens,
            &app.live_diff_conf,
            &app.live_diff_frozen,
            visible.as_deref(),
            &app.clock,
            pal,
        );
        let mut hline = vec![
            Span::styled("┃ ", Style::default().fg(pal.basil_lime)),
            Span::styled("denoise ", Style::default().fg(pal.fg_dim)),
        ];
        hline.extend(heat);
        lines.push(Line::from(hline));

        if preview.iter().any(|s| !s.content.trim().is_empty()) {
            let mut pline = vec![Span::styled("┃ ", Style::default().fg(pal.basil_lime))];
            pline.extend(preview);
            lines.push(Line::from(pline));
        }
    }
}

fn render_welcome(f: &mut Frame, area: Rect, app: &AppState, pal: &Palette, light_mode: bool) {
    let vpad = area.height.saturating_sub(14) / 2;
    let mut lines: Vec<Line> = Vec::new();
    for _ in 0..vpad {
        lines.push(Line::raw(""));
    }

    // Minimalist kinetic wave ribbon
    lines.push(Line::from(kinetic_ribbon_spans(&app.clock, 34, light_mode)).alignment(Alignment::Center));
    lines.push(Line::raw(""));

    // Chromatic brand wordmark + subtitle
    let mut title = brand_wordmark_spans(&app.clock, light_mode);
    title.push(Span::styled("  ", Style::default()));
    title.push(Span::styled("v0.1", Style::default().fg(pal.fg_dim)));
    lines.push(Line::from(title).alignment(Alignment::Center));
    lines.push(
        Line::from(Span::styled(
            "local C++20/Rust edge chat engine · Basil-1B diffusion & Nanbeige4.3-3B looped",
            Style::default().fg(pal.fg_muted),
        ))
        .alignment(Alignment::Center),
    );
    lines.push(Line::raw(""));

    // Live hardware profile line (real measured numbers from this CPU!)
    let hw_line = format!(
        "{} · {}c/{}t {} · {:.1}/{:.1} GiB RAM",
        short_cpu_name(&app.cpu.model_name),
        app.cpu.physical_cores,
        app.cpu.logical_cores,
        app.cpu.simd_badge(),
        app.cpu.avail_ram_bytes as f64 / 1e9,
        app.cpu.total_ram_bytes as f64 / 1e9,
    );
    lines.push(
        Line::from(Span::styled(hw_line, Style::default().fg(pal.user_cyan))).alignment(Alignment::Center),
    );
    lines.push(Line::raw(""));

    // Active / available model quick status
    if let Some(m) = &app.loaded_model {
        let accent = active_accent(app, pal);
        lines.push(
            Line::from(vec![
                Span::styled("ready  ", Style::default().fg(pal.mint).add_modifier(Modifier::BOLD)),
                Span::styled(m.model_name.clone(), Style::default().fg(accent).add_modifier(Modifier::BOLD)),
                Span::styled(
                    format!("  ({} · {} ctx · {} KV)", m.quant_label, m.active_context, if m.kv_quant == 1 { "Q8_0" } else { "F16" }),
                    Style::default().fg(pal.fg_muted),
                ),
            ])
            .alignment(Alignment::Center),
        );
    } else if !app.local_models.is_empty() {
        lines.push(
            Line::from(vec![
                Span::styled(
                    format!("{} local model(s) ready — type ", app.local_models.len()),
                    Style::default().fg(pal.fg_muted),
                ),
                Span::styled("/models", Style::default().fg(pal.basil_lime).add_modifier(Modifier::BOLD)),
                Span::styled(" to load", Style::default().fg(pal.fg_muted)),
            ])
            .alignment(Alignment::Center),
        );
    } else {
        lines.push(
            Line::from(vec![
                Span::styled("Type ", Style::default().fg(pal.fg_muted)),
                Span::styled("/models", Style::default().fg(pal.basil_lime).add_modifier(Modifier::BOLD)),
                Span::styled(" or ", Style::default().fg(pal.fg_muted)),
                Span::styled("/pull basil-1b", Style::default().fg(pal.nanbeige_gold).add_modifier(Modifier::BOLD)),
                Span::styled(" to download an edge model from HuggingFace", Style::default().fg(pal.fg_muted)),
            ])
            .alignment(Alignment::Center),
        );
    }

    lines.push(Line::raw(""));
    lines.push(
        Line::from(vec![
            Span::styled("/models", Style::default().fg(pal.basil_lime)),
            Span::styled(" hub & pull   ", Style::default().fg(pal.fg_dim)),
            Span::styled("/ctx", Style::default().fg(pal.governor_coral)),
            Span::styled(" dynamic context   ", Style::default().fg(pal.fg_dim)),
            Span::styled("/think", Style::default().fg(pal.nanbeige_gold)),
            Span::styled(" reasoning   ", Style::default().fg(pal.fg_dim)),
            Span::styled("/theme", Style::default().fg(pal.user_cyan)),
            Span::styled(" palette", Style::default().fg(pal.fg_dim)),
        ])
        .alignment(Alignment::Center),
    );

    f.render_widget(Paragraph::new(lines).style(Style::default().bg(pal.bg)), area);
}

fn render_composer(f: &mut Frame, area: Rect, app: &AppState, pal: &Palette, light_mode: bool) {
    let accent = active_accent(app, pal);
    if area.height < 3 {
        render_input(f, area, app, pal, accent);
        return;
    }
    let show_download = app.active_download.is_some() && area.height >= 4;
    let mut rows = vec![Constraint::Length(1)];
    if show_download {
        rows.push(Constraint::Length(1));
    }
    let input_height = app.input.text().split('\n').take(6).count() as u16;
    rows.push(Constraint::Length(input_height.min(area.height - 2 - u16::from(show_download))));
    rows.push(Constraint::Length(1));

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints(rows)
        .split(area);

    // 1. Animated top accent hairline
    f.render_widget(
        Paragraph::new(Line::from(composer_rule_spans(
            area.width as usize,
            app.is_generating || app.active_download.is_some(),
            accent,
            &app.clock,
            light_mode,
            pal,
        ))),
        chunks[0],
    );

    let mut next_idx = 1;
    // Optional animated download / quantization bar
    if let Some(dl) = app.active_download.as_ref().filter(|_| show_download) {
        let pct = if dl.total_bytes > 0 {
            (dl.downloaded_bytes as f64 / dl.total_bytes as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let bar_w = 22usize;
        let filled = (pct * bar_w as f64).round() as usize;
        let line = Line::from(vec![
            Span::styled(format!(" {} ", braille_spinner(app.clock.tick)), Style::default().fg(pal.user_cyan)),
            Span::styled(format!("{} ", dl.file_name), Style::default().fg(pal.fg)),
            Span::styled("█".repeat(filled), Style::default().fg(pal.basil_lime)),
            Span::styled("░".repeat(bar_w.saturating_sub(filled)), Style::default().fg(pal.rule)),
            Span::styled(
                format!(
                    " {:>3.0}% · {:.1} MB/s",
                    pct * 100.0,
                    dl.speed_mb_s
                ),
                Style::default().fg(pal.fg_muted),
            ),
        ]);
        f.render_widget(Paragraph::new(line), chunks[next_idx]);
        next_idx += 1;
    }

    render_input(f, chunks[next_idx], app, pal, accent);

    // 3. Quiet bottom hint strip (adapts cleanly to compact 80-col and wide terminals)
    let think_tag = if app.governor.enable_thinking { "think:on" } else { "think:off" };
    let compact = area.width < 92;
    let hint_line = Line::from(vec![
        Span::styled("   ", Style::default()),
        Span::styled(think_tag, Style::default().fg(pal.nanbeige_gold)),
        Span::styled(" · ", Style::default().fg(pal.fg_dim)),
        Span::styled(app.theme_mode.name(), Style::default().fg(pal.fg_dim)),
        Span::styled(" · ", Style::default().fg(pal.fg_dim)),
        Span::styled(
            if compact {
                "Enter send · ^O/F2 models · ^T think · ^C quit"
            } else {
                "Enter send · Ctrl+O/F2 models · Ctrl+T reasoning · /search HF · Ctrl+C quit"
            },
            Style::default().fg(pal.fg_dim),
        ),
    ]);
    f.render_widget(Paragraph::new(hint_line), chunks[next_idx + 1]);
}

fn render_input(f: &mut Frame, area: Rect, app: &AppState, pal: &Palette, accent: Color) {
    if area.is_empty() {
        return;
    }
    let prompt_glyph = if app.is_generating { braille_spinner(app.clock.tick) } else { "❯" };
    let prompt = match area.width {
        1 => String::new(),
        2 | 3 => prompt_glyph.to_owned(),
        _ => format!(" {prompt_glyph} "),
    };
    let prefix_width = prompt.width();
    let prefix_style = Style::default().fg(accent).add_modifier(Modifier::BOLD);
    let width = area.width as usize - prefix_width;
    let text = app.input.text();
    let before = &text[..app.input.cursor()];
    let cursor_row = before.bytes().filter(|&b| b == b'\n').count();
    let before_cursor = before.rsplit('\n').next().unwrap_or_default();
    let row_start = (cursor_row + 1).saturating_sub(area.height as usize);
    let mut cursor_col = 0;
    let lines: Vec<_> = text.split('\n').enumerate().skip(row_start).take(area.height as usize)
        .map(|(row, line)| {
            let mut spans = vec![Span::styled(
                if row == row_start { prompt.clone() } else { " ".repeat(prefix_width) },
                prefix_style,
            )];
            if app.input.is_empty() {
                spans.push(Span::styled(
                    if app.is_generating {
                        "generating… press Esc or Ctrl+C to stop"
                    } else {
                        "Ask anything, or type /models · /pull · /ctx · /help"
                    },
                    Style::default().fg(pal.fg_dim),
                ));
            } else {
                let start = if row == cursor_row {
                    let start = visible_input_start(before_cursor, width);
                    cursor_col = before_cursor[start..].width().min(width - 1);
                    start
                } else {
                    0
                };
                spans.push(Span::styled(&line[start..], Style::default().fg(pal.fg)));
                if row == cursor_row && before_cursor.len() == line.len() {
                    spans.push(Span::styled("▎", Style::default().fg(accent)));
                }
            }
            Line::from(spans)
        }).collect();
    f.render_widget(Paragraph::new(lines), area);
    if app.modal == ModalMode::None {
        f.set_cursor_position((area.x + (prefix_width + cursor_col) as u16, area.y + (cursor_row - row_start) as u16));
    }
}

fn visible_input_start(before_cursor: &str, width: usize) -> usize {
    // Leave one cell for the cursor even when the text reaches the right edge.
    if before_cursor.width() < width {
        return 0;
    }
    let mut cells = 0;
    for (index, ch) in before_cursor.char_indices().rev() {
        cells += ch.width().unwrap_or(0);
        if cells >= width {
            return index + ch.len_utf8();
        }
    }
    0
}

fn render_modal(f: &mut Frame, area: Rect, app: &AppState, pal: &Palette, light_mode: bool) {
    let mw = area.width.saturating_sub(8).clamp(52, 98).min(area.width);
    let mh = area.height.saturating_sub(6).clamp(16, 30).min(area.height);
    let modal = Rect {
        x: area.x + (area.width.saturating_sub(mw)) / 2,
        y: area.y + (area.height.saturating_sub(mh)) / 2,
        width: mw,
        height: mh,
    };

    f.render_widget(Clear, modal);

    let title = match app.modal {
        ModalMode::Models => " Models & HuggingFace Hub ",
        ModalMode::Help => " FreakyChat Commands & Shortcuts ",
        ModalMode::None => "",
    };

    let block = Block::default()
        .title(Span::styled(title, Style::default().fg(pal.basil_lime).add_modifier(Modifier::BOLD)))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(pal.user_cyan))
        .style(Style::default().bg(pal.surface))
        .padding(Padding::horizontal(1));
    let inner = block.inner(modal);
    f.render_widget(block, modal);

    match app.modal {
        ModalMode::Models => render_models_modal(f, inner, app, pal, light_mode),
        ModalMode::Help => render_help_modal(f, inner, app, pal),
        ModalMode::None => {}
    }
}

fn render_models_modal(f: &mut Frame, area: Rect, app: &AppState, pal: &Palette, _light_mode: bool) {
    let w = area.width as usize;
    let wide = w >= 78;
    let mut lines: Vec<Line> = Vec::new();
    lines.push(Line::from(vec![
        Span::styled("↑/↓", Style::default().fg(pal.user_cyan).add_modifier(Modifier::BOLD)),
        Span::styled(" select  ", Style::default().fg(pal.fg_dim)),
        Span::styled("Enter", Style::default().fg(pal.basil_lime).add_modifier(Modifier::BOLD)),
        Span::styled(" load/pull  ", Style::default().fg(pal.fg_dim)),
        Span::styled("Esc", Style::default().fg(pal.governor_coral).add_modifier(Modifier::BOLD)),
        Span::styled(" close  ", Style::default().fg(pal.fg_dim)),
        Span::styled("/pull <repo>", Style::default().fg(pal.nanbeige_gold)),
    ]));
    lines.push(Line::raw(""));

    // Section 1: Installed local models
    lines.push(Line::from(Span::styled(
        "INSTALLED LOCALLY",
        Style::default().fg(pal.mint).add_modifier(Modifier::BOLD),
    )));
    if app.local_models.is_empty() {
        lines.push(Line::from(Span::styled(
            "  none yet — select an edge model below to pull from HuggingFace",
            Style::default().fg(pal.fg_dim),
        )));
    } else {
        for (i, lm) in app.local_models.iter().enumerate() {
            let sel = app.modal_selected == i;
            let row_bg = if sel { pal.rule } else { pal.surface };
            let prefix = if sel { " ▸ " } else { "   " };
            let name_style = if sel {
                Style::default().fg(pal.basil_lime).bg(row_bg).add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(pal.fg).bg(row_bg)
            };
            let mut spans = vec![
                Span::styled(prefix, Style::default().fg(pal.basil_lime).bg(row_bg)),
                Span::styled(format!("{:<24}", truncate_str(&lm.display_name, 24)), name_style),
                Span::styled(format!(" {:<9}", lm.quant_label), Style::default().fg(pal.nanbeige_gold).bg(row_bg)),
                Span::styled(
                    format!(" {:>5.2} GiB", lm.size_bytes as f64 / 1e9),
                    Style::default().fg(pal.user_cyan).bg(row_bg),
                ),
            ];
            if wide {
                spans.push(Span::styled(
                    format!("  {}", truncate_str(&lm.arch_tag, w.saturating_sub(48))),
                    Style::default().fg(pal.fg_dim).bg(row_bg),
                ));
            }
            lines.push(Line::from(spans));
        }
    }

    lines.push(Line::raw(""));
    lines.push(Line::from(Span::styled(
        "CURATED RYZEN 5 EDGE CATALOG (HUGGINGFACE)",
        Style::default().fg(pal.nanbeige_gold).add_modifier(Modifier::BOLD),
    )));

    let offset = app.local_models.len();
    for (j, cat) in app.catalog.iter().enumerate() {
        let idx = offset + j;
        let sel = app.modal_selected == idx;
        let row_bg = if sel { pal.rule } else { pal.surface };
        let prefix = if sel { " ▸ " } else { "   " };
        let col = if cat.id.starts_with("basil") {
            pal.basil_lime
        } else if cat.id.starts_with("nanbeige") {
            pal.nanbeige_gold
        } else {
            pal.user_cyan
        };
        let style = if sel {
            Style::default().fg(col).bg(row_bg).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(pal.fg).bg(row_bg)
        };
        let mut spans = vec![
            Span::styled(prefix, Style::default().fg(col).bg(row_bg)),
            Span::styled(format!("{:<24}", truncate_str(&cat.display_name, 24)), style),
            Span::styled(format!(" {:<9}", cat.quant_label), Style::default().fg(col).bg(row_bg)),
            Span::styled(
                format!(" ~{:>3.1}G RAM", cat.est_ram_mb as f64 / 1024.0),
                Style::default().fg(pal.fg_muted).bg(row_bg),
            ),
        ];
        if wide {
            spans.push(Span::styled(
                format!("  {}", truncate_str(&cat.repo_id, w.saturating_sub(49))),
                Style::default().fg(pal.fg_dim).bg(row_bg),
            ));
        }
        lines.push(Line::from(spans));
        if sel {
            lines.push(Line::from(vec![
                Span::raw("     "),
                Span::styled(
                    truncate_str(&format!("{} · {}", cat.repo_id, cat.tagline), w.saturating_sub(6)),
                    Style::default().fg(pal.fg_muted).add_modifier(Modifier::ITALIC),
                ),
            ]));
        }
    }

    if let Some(insp) = &app.last_hf_inspect {
        lines.push(Line::raw(""));
        render_inspect_lines(&mut lines, insp, pal);
    }

    f.render_widget(Paragraph::new(lines), area);
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn render_inspect_lines(lines: &mut Vec<Line<'static>>, insp: &HfInspectResult, pal: &Palette) {
    let col = match &insp.compat {
        Compatibility::Optimal => pal.basil_lime,
        Compatibility::Compatible => pal.user_cyan,
        Compatibility::Heavy => pal.nanbeige_gold,
        Compatibility::Incompatible(_) => pal.governor_coral,
    };
    lines.push(Line::from(vec![
        Span::styled("HF INSPECT: ", Style::default().fg(pal.user_cyan).add_modifier(Modifier::BOLD)),
        Span::styled(insp.repo_id.clone(), Style::default().fg(pal.fg).add_modifier(Modifier::BOLD)),
        Span::styled(format!("  [{}]", insp.compat.label()), Style::default().fg(col).add_modifier(Modifier::BOLD)),
    ]));
    lines.push(Line::from(vec![
        Span::raw("  "),
        Span::styled(
            format!("{} · ~{} MB download · ~{} MB RAM", insp.arch_name, insp.est_download_mb, insp.est_ram_mb),
            Style::default().fg(pal.fg_muted),
        ),
    ]));
}

fn render_help_modal(f: &mut Frame, area: Rect, app: &AppState, pal: &Palette) {
    let items = [
        ("/models · Ctrl+O · F2", "Open models"),
        ("/pull <id|owner/repo>", "Download a compatible model"),
        ("/search <query>", "Search HuggingFace"),
        ("/inspect <owner/repo>", "Check model compatibility"),
        ("/ctx [tokens|trim|auto]", "Resize the context, drop old turns, auto on/off"),
        ("/think [on|off|show|hide|toggle]", "Set reasoning options; Ctrl+T toggles display"),
        ("/mode <fast|balanced|stepwise>", "Set Basil-1B decode mode"),
        ("/loops <1..4>", "Set Basil-1B loop depth"),
        ("/quant <q4|q8|bf16>", "Set Basil-1B quantization; reload to apply"),
        ("/threads <n>", "Set engine threads while idle"),
        ("/temp <0.0..2.0>", "Set sampling temperature"),
        ("/max <64..4096>", "Set reply token limit (default 512)"),
        ("/bench", "Run the SIMD test and benchmark"),
        ("/theme", "Cycle themes"),
        ("/clear · Ctrl+L", "Clear chat and KV cache"),
        ("/save <name>", "Save this chat"),
        ("/load <name>", "Open a saved chat while idle"),
        ("/sessions", "List saved chats"),
        ("/resume · --resume (-r)", "Open the last autosaved chat"),
        ("/regen", "Regenerate the last reply while idle"),
        ("Enter", "Submit the prompt or command"),
        ("Alt+Enter · Ctrl+J", "Insert a line break"),
        ("Paste", "Insert text without submitting"),
        ("Left · Right", "Move the prompt cursor"),
        ("Backspace · Delete", "Delete before / at the cursor"),
        ("Ctrl+A · Ctrl+E", "Move to start / end of input"),
        ("Ctrl+U · Ctrl+K", "Delete to start / end of input"),
        ("Ctrl+W", "Delete the word to the left"),
        ("Up · Down", "Recall input when it has one line"),
        ("Ctrl+Up · Ctrl+Down", "Scroll the chat one line"),
        ("Home · End", "Move cursor, or jump in chat if input is empty"),
        ("Page Up · Page Down", "Scroll the chat eight lines"),
        ("Esc", "Stop generation or close a modal"),
        ("Ctrl+C", "Stop generation; press again while stopping to quit"),
        ("/quit", "Exit FreakyChat"),
    ];
    let mut lines = vec![Line::from(Span::styled(
        "Up/Down scroll · Esc close", Style::default().fg(pal.fg_muted),
    )), Line::raw("")];
    let label_style = Style::default().fg(pal.basil_lime).add_modifier(Modifier::BOLD);
    let text_style = Style::default().fg(pal.fg);
    let width = area.width as usize;
    for (cmd, desc) in items {
        if 33 + desc.width() <= width {
            lines.push(Line::from(vec![
                Span::styled(format!("  {cmd:<33}"), label_style),
                Span::styled(desc, text_style),
            ]));
        } else {
            lines.extend(wrap_text(cmd, width).into_iter().map(|line| Line::styled(line, label_style)));
            lines.extend(wrap_text(desc, width).into_iter().map(|line| Line::styled(line, text_style)));
        }
    }
    let max_scroll = (lines.len() as u16).saturating_sub(area.height);
    app.help_max_scroll.set(max_scroll);
    let scroll = app.help_scroll.min(max_scroll);
    f.render_widget(Paragraph::new(lines).scroll((scroll, 0)), area);
}

#[derive(Debug, PartialEq, Eq)]
enum ContentSegment {
    Answer(String),
    Thinking { text: String, closed: bool },
}

fn parse_thinking(text: &str, is_streaming: bool) -> Vec<ContentSegment> {
    let mut segments = Vec::new();
    let mut start = 0;
    let mut pos = 0;
    let mut thinking = false;
    let mut seen_think = false;
    let mut fence = false;
    let mut line_start = true;
    while pos < text.len() {
        let rest = &text[pos..];
        if !thinking && line_start {
            let spaces = rest.bytes().take_while(|b| *b == b' ').count();
            if spaces <= 3 && rest[spaces..].starts_with("```") {
                let after = &rest[spaces + 3..];
                let line_end = after.find('\n').unwrap_or(after.len());
                if let Some(close_rel) = after[..line_end].find("```") {
                    // Inline triple-backtick code span on a single line: skip over it untouched
                    pos += spaces + 3 + close_rel + 3;
                    line_start = false;
                    continue;
                }
                fence = !fence;
            }
        }
        if !fence && !thinking && rest.starts_with("<think>") {
            if pos > start { segments.push(ContentSegment::Answer(text[start..pos].to_string())); }
            pos += "<think>".len(); start = pos; thinking = true; seen_think = true; line_start = false; continue;
        }
        if (thinking || (!fence && !seen_think)) && rest.starts_with("</think>") {
            segments.push(ContentSegment::Thinking { text: text[start..pos].to_string(), closed: true });
            pos += "</think>".len(); start = pos; thinking = false; seen_think = true; fence = false; line_start = false; continue;
        }
        let ch = rest.chars().next().unwrap();
        pos += ch.len_utf8();
        line_start = ch == '\n';
    }
    if thinking {
        segments.push(ContentSegment::Thinking { text: text[start..].to_string(), closed: false });
    } else if start < text.len() {
        segments.push(ContentSegment::Answer(text[start..].to_string()));
    }
    if is_streaming && !fence {
        if let Some(last) = segments.last_mut() {
            let text = match last { ContentSegment::Answer(text) | ContentSegment::Thinking { text, .. } => text };
            let mut end = text.len();
            for tag in ["<think>", "</think>"] {
                for (n, _) in tag.char_indices().skip(1) {
                    if text.ends_with(&tag[..n]) { end = end.min(text.len() - n); }
                }
            }
            text.truncate(end);
        }
    }
    segments
}

fn render_content(lines: &mut Vec<Line<'static>>, text: &str, streaming: bool, show: bool, width: usize, rail: Color, pal: &Palette) {
    let segments = parse_thinking(text, streaming);
    let has_answer = segments.iter().any(|s| matches!(s, ContentSegment::Answer(t) if !t.trim().is_empty()));
    let mut after_thinking = false;
    for segment in segments {
        match segment {
            ContentSegment::Answer(text) => {
                let text = if after_thinking { text.trim_start_matches(['\r', '\n']) } else { &text };
                for line in wrap_text(text, width) {
                    lines.push(Line::from(vec![Span::styled("┃ ", Style::default().fg(rail)), Span::styled(line, Style::default().fg(pal.fg))]));
                }
                after_thinking = false;
            }
            ContentSegment::Thinking { text, closed } => {
                let n = text.split_whitespace().count();
                if show {
                    for line in wrap_text(text.trim_matches(['\r', '\n']), width) {
                        lines.push(Line::from(vec![Span::styled("┆ ", Style::default().fg(pal.nanbeige_gold)), Span::styled(line, Style::default().fg(pal.fg_muted).add_modifier(Modifier::ITALIC))]));
                    }
                } else {
                    let summary = if !closed && streaming {
                        format!("thinking… (~{n} words · Ctrl+T to expand)")
                    } else if closed {
                        format!("reasoning (~{n} words · Ctrl+T to expand)")
                    } else {
                        format!("reasoning unfinished (~{n} words · Ctrl+T to expand)")
                    };
                    lines.push(Line::from(vec![Span::styled("┆ ", Style::default().fg(pal.nanbeige_gold)), Span::styled(summary, Style::default().fg(pal.fg_dim).add_modifier(Modifier::ITALIC))]));
                    if !closed && !streaming && !has_answer {
                        lines.push(Line::from(vec![
                            Span::styled("┃ ", Style::default().fg(rail)),
                            Span::styled("Reasoning ended before an answer; press Ctrl+T to view it.", Style::default().fg(pal.fg_dim)),
                        ]));
                    }
                }
                after_thinking = true;
            }
        }
    }
}

fn wrap_text(text: &str, width: usize) -> Vec<String> {
    if text.is_empty() {
        return vec![];
    }
    let width = width.max(1);
    let mut out = Vec::new();
    for raw_line in text.lines() {
        if raw_line.is_empty() {
            out.push(String::new());
            continue;
        }
        let mut cur = String::new();
        for word in raw_line.split_inclusive(' ') {
            if !cur.is_empty() && cur.width() + word.width() > width {
                out.push(cur.clone());
                cur.clear();
            }
            if word.width() > width {
                for ch in word.chars() {
                    if !cur.is_empty() && cur.width() + ch.width().unwrap_or(0) > width {
                        out.push(cur);
                        cur = String::new();
                    }
                    cur.push(ch);
                }
            } else {
                cur.push_str(word);
            }
        }
        if !cur.is_empty() {
            out.push(cur.clone());
        }
    }
    out
}

fn fmt_k(n: i32) -> String {
    if n >= 1000 {
        format!("{:.1}k", n as f64 / 1000.0)
    } else {
        n.to_string()
    }
}

fn short_cpu_name(full: &str) -> String {
    full.replace(" with Radeon Graphics", "")
        .replace("(R)", "")
        .replace("(TM)", "")
        .trim()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn a(s: &str) -> ContentSegment { ContentSegment::Answer(s.into()) }
    fn t(s: &str, closed: bool) -> ContentSegment { ContentSegment::Thinking { text: s.into(), closed } }

    #[test]
    fn reasoning_segments_preserve_all_text_and_code() {
        assert_eq!(parse_thinking("<think>x</think>answer", false), vec![t("x", true), a("answer")]);
        assert_eq!(parse_thinking("prefix<think>x</think>mid<think>y</think>end", false), vec![a("prefix"),t("x",true),a("mid"),t("y",true),a("end")]);
        assert_eq!(parse_thinking("orphan</think>answer", false), vec![t("orphan",true),a("answer")]);
        assert_eq!(parse_thinking("<think>work<thi", true), vec![t("work",false)]);
        assert_eq!(parse_thinking("<think>work", false), vec![t("work",false)]);
        assert_eq!(parse_thinking("```html\n<think>code</think>\n```\nanswer", false), vec![a("```html\n<think>code</think>\n```\nanswer")]);
        assert_eq!(parse_thinking("```html\n<thi", true), vec![a("```html\n<thi")]);
        assert_eq!(parse_thinking("<think>a</think>use </think> ok", false), vec![t("a", true), a("use </think> ok")]);
        assert_eq!(parse_thinking("<think>\n```x```\n</think>\n42", false), vec![t("\n```x```\n", true), a("\n42")]);
        assert_eq!(parse_thinking("```<think>x</think>```", false), vec![a("```<think>x</think>```")]);
    }

    #[test]
    fn wrapping_preserves_indentation_and_handles_narrow_width() {
        assert_eq!(wrap_text("    let x = 1;", 40), vec!["    let x = 1;"]);
        assert_eq!(wrap_text("abc", 1), vec!["a", "b", "c"]);
        assert_eq!(wrap_text("abc", 0), vec!["a", "b", "c"]);
    }
    type LegacyCache = std::collections::HashMap<usize, (u64, usize, bool, String, Vec<Line<'static>>)>;

    // The old canvas path: validate and clone the entire history, then slice it.
    fn render_canvas_reference(f: &mut Frame, area: Rect, app: &AppState, pal: &Palette, cache: &mut LegacyCache) {
        use std::hash::{Hash, Hasher};

        if app.messages.is_empty() && !app.is_generating {
            render_welcome(f, area, app, pal, app.theme_mode == ThemeMode::Daylight);
            return;
        }
        let inner = canvas_inner(area);
        let key = LayoutKey {
            width: inner.width.saturating_sub(4).max(1) as usize,
            show_thinking: app.show_thinking,
            theme: app.theme_mode,
            accent: active_accent(app, pal),
        };
        let mut lines = Vec::new();
        for (index, msg) in app.messages.iter().enumerate() {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            msg.content.hash(&mut hasher);
            msg.model_label.hash(&mut hasher);
            msg.meta_line.hash(&mut hasher);
            format!("{:?}{:?}", msg.role, msg.accent_hint).hash(&mut hasher);
            let signature = hasher.finish();
            let theme = app.theme_mode.name().to_string();
            if let Some((sig, width, thinking, cached_theme, cached)) = cache.get(&index) {
                if *sig == signature && *width == key.width && *thinking == key.show_thinking && *cached_theme == theme {
                    lines.extend(cached.clone());
                    continue;
                }
            }
            let start = lines.len();
            lines.extend(layout_message(msg, key, pal));
            cache.insert(index, (signature, key.width, key.show_thinking, theme, lines[start..].to_vec()));
        }
        if app.is_generating {
            lines.push(Line::raw(""));
            lines.push(stream_header(app, pal, key.accent));
            render_stream_text(&mut lines, app, key, pal);
            append_diffusion_preview(&mut lines, app, pal);
        }
        lines.push(Line::raw(""));
        let visible = inner.height as usize;
        let max_scroll = lines.len().saturating_sub(visible);
        app.last_max_scroll.set(max_scroll);
        let scroll = if app.auto_scroll { max_scroll } else { app.scroll_offset.min(max_scroll) };
        let visible_lines: Vec<_> = lines.into_iter().skip(scroll).take(visible).collect();
        f.render_widget(Paragraph::new(visible_lines).style(Style::default().bg(pal.bg)), inner);
    }

    fn mixed_history(count: usize) -> AppState {
        let mut app = AppState::new(crate::ffi::CpuInfo::detect());
        app.messages.extend((0..count).map(mixed_message));
        app
    }

    fn mixed_message(index: usize) -> ChatMessage {
        let (role, content) = match index % 4 {
            0 => (MessageRole::User, "日本語 and combining é\nA long line with punctuation, spaces, and 世界 that wraps on both terminals. Repeated wide text: 世界世界世界世界."),
            1 => (MessageRole::Assistant, "<think>Check the boundaries.\nTry a second line.</think>\nAnswer with `inline` code.\n```rust\n    let wide = \"世界\";\n```"),
            2 => (MessageRole::System, "Context size changed.\nReady."),
            _ => (MessageRole::Assistant, "First paragraph.\n\nSecond paragraph with ```inline fence``` and enough words to wrap at a narrow width."),
        };
        ChatMessage {
            role,
            content: format!("{index}: {content}"),
            model_label: "test model".into(),
            meta_line: (index % 4 == 1).then(|| "12 tok/s".into()),
            accent_hint: (index % 4 == 1).then_some(Color::Yellow),
        }
    }

    fn test_model() -> crate::ffi::ModelInfo {
        crate::ffi::ModelInfo {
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
        }
    }

    type TestTerminal = ratatui::Terminal<ratatui::backend::TestBackend>;

    fn test_terminal(width: u16, height: u16) -> TestTerminal {
        ratatui::Terminal::new(ratatui::backend::TestBackend::new(width, height)).unwrap()
    }

    fn compare_canvas(app: &AppState, actual: &mut TestTerminal, expected: &mut TestTerminal, legacy: &mut LegacyCache) {
        let pal = Palette::for_mode(app.theme_mode);
        actual.draw(|f| render_canvas(f, f.area(), app, &pal, app.theme_mode == ThemeMode::Daylight)).unwrap();
        let max_scroll = app.last_max_scroll.get();
        expected.draw(|f| render_canvas_reference(f, f.area(), app, &pal, legacy)).unwrap();
        assert_eq!(max_scroll, app.last_max_scroll.get());
        assert_eq!(actual.backend().buffer(), expected.backend().buffer());
    }

    #[test]
    fn chat_cache_matches_legacy_canvas() {
        let mut app = mixed_history(40);
        let mut legacy = LegacyCache::new();
        for width in [34, 92] {
            let mut actual = test_terminal(width, 15);
            let mut expected = test_terminal(width, 15);
            for thinking in [false, true] {
                app.show_thinking = thinking;
                app.auto_scroll = false;
                for offset in [0, 1, 7, 65, usize::MAX] {
                    app.scroll_offset = offset;
                    compare_canvas(&app, &mut actual, &mut expected, &mut legacy);
                }
                app.auto_scroll = true;
                app.scroll_offset = 0;
                compare_canvas(&app, &mut actual, &mut expected, &mut legacy);
            }
        }
    }

    #[test]
    fn streaming_cache_matches_every_prefix() {
        let mut app = mixed_history(4);
        app.loaded_model = Some(test_model());
        app.live_diff_tokens = vec!["draft".into()];
        app.live_diff_conf = vec![0.5];
        app.live_diff_frozen = vec![0];
        app.is_generating = true;
        app.auto_scroll = true;
        let mut actual = test_terminal(38, 10);
        let mut expected = test_terminal(38, 10);
        let mut legacy = LegacyCache::new();
        for thinking in [false, true] {
            app.show_thinking = thinking;
            app.streaming_text.clear();
            compare_canvas(&app, &mut actual, &mut expected, &mut legacy);
            for c in "<think>Two lines:
事情 é</think>
Answer.
```rust
    let x = \"你\";
```
```inline``` <think>again</think> done.".chars() {
                app.streaming_text.push(c);
                compare_canvas(&app, &mut actual, &mut expected, &mut legacy);
                app.clock.tick += 3;
                compare_canvas(&app, &mut actual, &mut expected, &mut legacy);
            }
        }
        // The previous turn need not have drawn a non-generating frame.
        app.messages.push(mixed_message(0));
        app.streaming_text = "a".repeat(app.streaming_text.len());
        compare_canvas(&app, &mut actual, &mut expected, &mut legacy);
    }

    #[test]
    fn chat_cache_invalidates_layout_and_history() {
        let mut app = mixed_history(8);
        let mut actual = test_terminal(34, 15);
        let mut expected = test_terminal(34, 15);
        let mut legacy = LegacyCache::new();
        compare_canvas(&app, &mut actual, &mut expected, &mut legacy);
        let mut actual = test_terminal(88, 15);
        let mut expected = test_terminal(88, 15);
        compare_canvas(&app, &mut actual, &mut expected, &mut legacy);
        app.show_thinking = !app.show_thinking;
        compare_canvas(&app, &mut actual, &mut expected, &mut legacy);
        app.theme_mode = ThemeMode::Daylight;
        compare_canvas(&app, &mut actual, &mut expected, &mut legacy);

        // The original cache missed accent changes, so compare to a cold reference.
        let previous = actual.backend().buffer().clone();
        let mut model = test_model();
        model.is_diffusion = false;
        model.arch_name = "nanbeige".into();
        app.loaded_model = Some(model);
        legacy.clear();
        compare_canvas(&app, &mut actual, &mut expected, &mut legacy);
        assert_ne!(&previous, actual.backend().buffer());

        // Replace a removed suffix with same-length text, without drawing in between.
        app.messages.truncate(7);
        app.render_cache.truncate(7);
        let mut replacement = mixed_message(7);
        replacement.content.replace_range(..1, "X");
        app.messages.push(replacement);
        compare_canvas(&app, &mut actual, &mut expected, &mut legacy);

        app.messages[0].content.push_str(" extra text");
        app.auto_scroll = false;
        app.scroll_offset = 0;
        compare_canvas(&app, &mut actual, &mut expected, &mut legacy);

        app.messages.clear();
        app.render_cache.clear();
        let cache = app.render_cache.0.borrow();
        assert!(cache.key.is_none() && cache.history.is_empty() && cache.line_ends.is_empty() && cache.streaming.is_none());
    }

    #[test]
    fn chat_cache_frame_timing() {
        let app = mixed_history(2_000);
        let pal = Palette::for_mode(app.theme_mode);
        let mut actual = test_terminal(100, 24);
        let mut expected = test_terminal(100, 24);
        let mut legacy = LegacyCache::new();
        compare_canvas(&app, &mut actual, &mut expected, &mut legacy);
        const FRAMES: u32 = 100;
        let mut before = std::time::Duration::ZERO;
        let mut after = std::time::Duration::ZERO;
        for _ in 0..FRAMES {
            let start = std::time::Instant::now();
            expected.draw(|f| render_canvas_reference(f, f.area(), &app, &pal, &mut legacy)).unwrap();
            before += start.elapsed();
            let start = std::time::Instant::now();
            actual.draw(|f| render_canvas(f, f.area(), &app, &pal, false)).unwrap();
            after += start.elapsed();
        }
        println!("2,000 messages, {FRAMES} warm frames per path: before {:?}/frame, after {:?}/frame", before / FRAMES, after / FRAMES);
    }

    fn composer_frame(app: &AppState, width: u16, height: u16) -> (ratatui::buffer::Buffer, ratatui::layout::Position) {
        use ratatui::{Terminal, backend::{Backend, TestBackend}};
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        terminal.draw(|f| render_app(f, app)).unwrap();
        let cursor = terminal.backend_mut().get_cursor_position().unwrap();
        (terminal.backend().buffer().clone(), cursor)
    }

    #[test]
    fn composer_cursor_uses_multibyte_cell_width() {
        let mut app = AppState::new(crate::ffi::CpuInfo::detect());
        app.input.insert_str("é界a");
        app.input.left();
        let (buffer, cursor) = composer_frame(&app, 80, 24);
        assert_eq!(cursor.x, 6);
        assert_eq!(buffer[(cursor.x, cursor.y)].symbol(), "a");
    }

    #[test]
    fn composer_scrolls_ten_pasted_lines_to_six_visible_rows() {
        let mut app = AppState::new(crate::ffi::CpuInfo::detect());
        app.input.insert_str("0\n1\n2\n3\n4\n5\n6\n7\n8\n9");
        let (buffer, cursor) = composer_frame(&app, 80, 24);
        assert_eq!(cursor.x, 4);
        for (row, digit) in (cursor.y - 5..=cursor.y).zip(["4", "5", "6", "7", "8", "9"]) {
            assert_eq!(buffer[(3, row)].symbol(), digit);
        }
        assert_ne!(buffer[(3, cursor.y - 6)].symbol(), "3");
        app.input.home();
        let (buffer, cursor) = composer_frame(&app, 80, 24);
        assert_eq!(buffer[(cursor.x, cursor.y)].symbol(), "0");
    }

    #[test]
    fn composer_keeps_cursor_visible_in_long_input_and_tiny_terminal() {
        let mut app = AppState::new(crate::ffi::CpuInfo::detect());
        app.input.insert_str(&format!("first\n{}界z", "a".repeat(100)));
        app.input.left();
        for (width, height) in [(40, 24), (20, 6)] {
            let (buffer, cursor) = composer_frame(&app, width, height);
            assert_eq!(cursor.x, width - 1);
            assert!(cursor.y < height);
            assert_eq!(buffer[(cursor.x, cursor.y)].symbol(), "z");
            assert_eq!(buffer[(cursor.x - 2, cursor.y)].symbol(), "界");
        }
    }

    #[test]
    fn tiny_terminal_renders_without_panic() {
        use ratatui::{backend::TestBackend, Terminal};
        let mut app = AppState::new(crate::ffi::CpuInfo::detect());
        app.messages.push(crate::tui::app::ChatMessage { role: MessageRole::Assistant, model_label: "test".into(), content: "<think>x</think>\n    answer".into(), meta_line: None, accent_hint: None });
        for (width, height) in [(1, 1), (3, 10), (20, 10), (80, 24)] {
            let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
            terminal.draw(|f| render_app(f, &app)).unwrap();
            app.modal = ModalMode::Help;
            terminal.draw(|f| render_app(f, &app)).unwrap();
            app.modal = ModalMode::None;
        }
    }

    /// A window dragged to any size while a reply streams, with wide, combining and emoji
    /// text in the chat and a long multi-line draft: no size may panic.
    #[test]
    fn every_window_size_renders_a_busy_chat_without_panic() {
        use ratatui::{backend::TestBackend, Terminal};
        let mut app = AppState::new(crate::ffi::CpuInfo::detect());
        for (role, text) in [
            (MessageRole::User, "Merhaba İstanbul'dan 你好 😀 e\u{301}\u{301} ʼn"),
            (MessageRole::Assistant, "<think>\nçok düşün 思考中 🤔\n</think>\n\n```rust\nfn main() { println!(\"界\"); }\n```\n- liste\n\n| a | b |\n|---|---|\n| 1 | 界 |"),
            (MessageRole::System, "Context full: dropped the 2 oldest turns (300 tokens) from the model's memory"),
        ] {
            app.messages.push(crate::tui::app::ChatMessage { role, model_label: "Nanbeige4.3-3B".into(), content: text.into(), meta_line: Some("12 tok · 3.1 tok/s".into()), accent_hint: None });
        }
        app.streaming_text = "<think>\nhalf a thought 界🙂".into();
        app.is_generating = true;
        app.live_diff_tokens = vec!["a".into(), "界".into(), "·".into(), "😀".into()];
        app.live_diff_conf = vec![0.9, 0.2, 0.0, 1.0];
        app.live_diff_frozen = vec![1, 0, 0, 1];
        app.input.insert_str(&format!("draft 界\n{}\n\n😀 end", "x".repeat(300)));
        app.input.left();
        app.input.left();
        let sizes = (1u16..=24).chain([30, 40, 59, 60, 79, 80, 91, 92, 118, 200]).flat_map(|w| [1u16, 2, 3, 4, 5, 8, 12, 24, 36, 70].map(move |h| (w, h)));
        for (width, height) in sizes {
            for modal in [ModalMode::None, ModalMode::Help, ModalMode::Models] {
                app.modal = modal;
                let drawn = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
                    terminal.draw(|f| render_app(f, &app)).unwrap();
                }));
                assert!(drawn.is_ok(), "rendering panicked at {width}x{height} with modal {modal:?}");
            }
        }
    }

    fn line_text(line: &Line<'_>) -> String {
        line.spans.iter().map(|s| s.content.as_ref()).collect()
    }

    #[test]
    fn diffusion_preview_hides_reasoning_and_strips_control_tokens() {
        let pal = Palette::for_mode(ThemeMode::PrismDark);
        let mut app = AppState::new(crate::ffi::CpuInfo::detect());
        app.show_thinking = false;

        // Case 1: <think> starts inside the live diffusion block (no streaming_text yet) -> hide preview line.
        app.streaming_text.clear();
        app.live_diff_tokens = vec!["<think>".into(), "\n".into(), "secret".into(), " plan".into()];
        app.live_diff_conf = vec![1.0, 1.0, 0.9, 0.8];
        app.live_diff_frozen = vec![1, 1, 1, 0];
        let mut lines = Vec::new();
        append_diffusion_preview(&mut lines, &app, &pal);
        assert_eq!(lines.len(), 1, "only denoise heatmap should render while thinking is hidden");
        assert!(line_text(&lines[0]).starts_with("┃ denoise "));

        // Case 2: unclosed <think> in streaming_text with no </think> in live block -> hide preview line.
        app.streaming_text = "<think>\nThinking so far".into();
        app.live_diff_tokens = vec![" still".into(), " reasoning".into()];
        app.live_diff_conf = vec![1.0, 0.9];
        app.live_diff_frozen = vec![1, 0];
        lines.clear();
        append_diffusion_preview(&mut lines, &app, &pal);
        assert_eq!(lines.len(), 1);
        assert!(!line_text(&lines[0]).contains("reasoning"));

        // Case 3: </think> appears mid-block -> render ONLY tokens after </think>, with control tokens stripped.
        app.live_diff_tokens = vec![
            " hidden".into(),
            "</think>".into(),
            "\n".into(),
            "42".into(),
            "<|im_end|>".into(),
            "<|pad|>".into(),
        ];
        app.live_diff_conf = vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.9];
        app.live_diff_frozen = vec![1, 1, 1, 1, 1, 0];
        lines.clear();
        append_diffusion_preview(&mut lines, &app, &pal);
        assert_eq!(lines.len(), 2);
        let preview = line_text(&lines[1]);
        assert!(preview.starts_with("┃ "));
        assert!(preview.contains("42"));
        assert!(!preview.contains("hidden"));
        assert!(!preview.contains("</think>"));
        assert!(!preview.contains("<|im_end|>"));
        assert!(!preview.contains("<|pad|>"));
        assert!(!preview.contains('↵'));

        // Case 4: show_thinking == true -> renders sanitized preview without control tokens or '↵'.
        app.show_thinking = true;
        app.streaming_text.clear();
        app.live_diff_tokens = vec![
            "<think>".into(),
            "\n".into(),
            "step".into(),
            " 1".into(),
            "<|endoftext|>".into(),
        ];
        app.live_diff_conf = vec![1.0, 1.0, 1.0, 0.9, 1.0];
        app.live_diff_frozen = vec![1, 1, 1, 0, 1];
        lines.clear();
        append_diffusion_preview(&mut lines, &app, &pal);
        assert_eq!(lines.len(), 2);
        let preview = line_text(&lines[1]);
        assert!(preview.contains("step 1"));
        assert!(!preview.contains("<think>"));
        assert!(!preview.contains("<|endoftext|>"));
        assert!(!preview.contains('↵'));
    }

    #[test]
    fn render_content_formats_reasoning_summaries_and_unfinished_rail() {
        let pal = Palette::for_mode(ThemeMode::PrismDark);
        let rail = pal.basil_lime;

        // Streaming unclosed thinking.
        let mut lines = Vec::new();
        render_content(&mut lines, "<think>one two three", true, false, 80, rail, &pal);
        assert_eq!(lines.len(), 1);
        assert_eq!(line_text(&lines[0]), "┆ thinking… (~3 words · Ctrl+T to expand)");

        // Finished & closed thinking + answer.
        lines.clear();
        render_content(&mut lines, "<think>one two</think>\nHello", false, false, 80, rail, &pal);
        assert_eq!(line_text(&lines[0]), "┆ reasoning (~2 words · Ctrl+T to expand)");
        assert_eq!(line_text(&lines[1]), "┃ Hello");

        // Finished & unfinished thinking with no answer -> clean parens + aligned rail.
        lines.clear();
        render_content(&mut lines, "<think>one two three four", false, false, 80, rail, &pal);
        assert_eq!(lines.len(), 2);
        assert_eq!(line_text(&lines[0]), "┆ reasoning unfinished (~4 words · Ctrl+T to expand)");
        assert_eq!(
            line_text(&lines[1]),
            "┃ Reasoning ended before an answer; press Ctrl+T to view it."
        );
        assert_eq!(lines[1].spans[0].content.as_ref(), "┃ ");
    }

    #[test]
    fn braille_spinner_never_returns_vertical_bars_and_header_uses_double_space() {
        for tick in 0..120 {
            let glyph = braille_spinner(tick);
            assert_ne!(glyph, "▌");
            assert_ne!(glyph, "▐");
        }
        let mut app = AppState::new(crate::ffi::CpuInfo::detect());
        app.loaded_model = Some(test_model());
        let pal = Palette::for_mode(ThemeMode::PrismDark);
        let hdr = line_text(&stream_header(&app, &pal, pal.basil_lime));
        assert!(hdr.contains("Basil-1B  block #"), "unexpected header: {hdr:?}");
    }

}
