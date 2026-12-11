use crate::tui::theme::{Palette, lerp_rgb, spectrum_color};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::Span;

/// Smooth 60fps animation clock driving chromatic waves, diffusion crystallization, and loop pulses
pub struct AnimClock {
    pub tick: u64,
    pub phase: f64,
    pub banner_flash_ticks: u16,
}

impl AnimClock {
    pub fn new() -> Self {
        Self {
            tick: 0,
            phase: 0.0,
            banner_flash_ticks: 0,
        }
    }

    pub fn advance(&mut self, active_generation: bool) {
        self.tick = self.tick.wrapping_add(1);
        let speed = if active_generation { 0.028 } else { 0.008 };
        self.phase = (self.phase + speed) % 1000.0;
        if self.banner_flash_ticks > 0 {
            self.banner_flash_ticks -= 1;
        }
    }

    pub fn trigger_flash(&mut self) {
        self.banner_flash_ticks = 90; // ~1.5s highlight at 60fps
    }
}

/// Animated spectral `FreakyChat` wordmark with per-character TrueColor wave
pub fn brand_wordmark_spans(clock: &AnimClock, light_mode: bool) -> Vec<Span<'static>> {
    let text = "FreakyChat";
    text.chars()
        .enumerate()
        .map(|(i, ch)| {
            let p = clock.phase * 0.45 + (i as f64) * 0.065;
            Span::styled(
                ch.to_string(),
                Style::default()
                    .fg(spectrum_color(p, light_mode))
                    .add_modifier(Modifier::BOLD),
            )
        })
        .collect()
}

/// Kinetic spectral ribbon for the minimalist welcome screen (compact & smooth)
pub fn kinetic_ribbon_spans(clock: &AnimClock, width: usize, light_mode: bool) -> Vec<Span<'static>> {
    const WAVE: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let w = width.clamp(16, 48);
    let mut spans = Vec::with_capacity(w);
    for i in 0..w {
        let x = i as f64 / w as f64;
        let envelope = (x * std::f64::consts::PI).sin(); // taper cleanly at edges
        let s = ((x * 5.0 - clock.phase * 3.2).sin() * 0.5 + 0.5) * envelope;
        let idx = ((s * (WAVE.len() - 1) as f64).round() as usize).min(WAVE.len() - 1);
        let col = spectrum_color(clock.phase * 0.35 + x * 0.75, light_mode);
        spans.push(Span::styled(WAVE[idx].to_string(), Style::default().fg(col)));
    }
    spans
}

/// Smooth braille spinner (avoids vertical bar glyphs that collide with the message rail)
pub fn braille_spinner(tick: u64) -> &'static str {
    const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
    FRAMES[((tick / 3) as usize) % FRAMES.len()]
}

/// Live Nanbeige4.3-3B Dual-Loop kinetic pulse bar (`L1 ━━━●── L2`)
pub fn nanbeige_loop_pulse(clock: &AnimClock, n_loops: i32, pal: &Palette) -> Vec<Span<'static>> {
    let width = 12usize;
    let pos = ((clock.tick / 2) as usize) % (width * 2);
    let head = if pos < width { pos } else { (width * 2 - 1) - pos };
    let pass = if pos < width { 1 } else { n_loops.max(1) };

    let mut spans = vec![
        Span::styled(
            format!("L{} ", pass),
            Style::default().fg(pal.nanbeige_gold).add_modifier(Modifier::BOLD),
        ),
    ];
    for i in 0..width {
        if i == head {
            spans.push(Span::styled("●", Style::default().fg(pal.user_cyan).add_modifier(Modifier::BOLD)));
        } else if i.abs_diff(head) == 1 {
            spans.push(Span::styled("━", Style::default().fg(pal.nanbeige_gold)));
        } else {
            spans.push(Span::styled("─", Style::default().fg(pal.rule)));
        }
    }
    spans.push(Span::styled(
        format!(" L{}", n_loops.max(1)),
        Style::default().fg(pal.fg_muted),
    ));
    spans
}

const DIFFUSION_CONTROL_TOKENS: [&str; 5] = [
    "<think>",
    "</think>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|pad|>",
];

fn sanitize_diffusion_piece(raw: &str) -> Option<String> {
    let mut s = raw.to_string();
    let mut stripped_ctrl = false;
    for ctrl in DIFFUSION_CONTROL_TOKENS {
        if s.contains(ctrl) {
            s = s.replace(ctrl, "");
            stripped_ctrl = true;
        }
    }
    let clean = s.replace('\r', "").replace('\n', " ");
    if stripped_ctrl && clean.is_empty() {
        return None;
    }
    Some(clean)
}

/// Live Basil-1B 32-token Diffusion Crystallization visualizer!
/// Shows each of the 32 block slots transitioning from shimmering spectral noise -> amber draft -> electric lime locked token
pub fn basil_crystallization_spans(
    tokens: &[String],
    conf: &[f32],
    frozen: &[u8],
    visible_slices: Option<&[Option<&str>]>,
    clock: &AnimClock,
    pal: &Palette,
) -> (Vec<Span<'static>>, Vec<Span<'static>>) {
    const NOISE_GLYPHS: [char; 6] = ['░', '▒', '▓', '▞', '▚', '╳'];

    // Line 1: 32-cell spectral confidence matrix (1 cell per block position)
    let mut heat = Vec::with_capacity(tokens.len() + 2);
    // Line 2: Compact live preview of crystallizing text
    let mut preview = Vec::with_capacity(tokens.len() + 2);

    for i in 0..tokens.len() {
        let is_locked = frozen.get(i).copied().unwrap_or(0) != 0;
        let c = conf.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
        let visible_txt = visible_slices.and_then(|slices| slices.get(i).copied().flatten());

        if is_locked {
            heat.push(Span::styled("█", Style::default().fg(pal.basil_lime)));
            if let Some(raw) = visible_txt
                && let Some(clean) = sanitize_diffusion_piece(raw)
                && !clean.is_empty()
            {
                preview.push(Span::styled(
                    clean,
                    Style::default().fg(pal.fg).add_modifier(Modifier::BOLD),
                ));
            }
        } else if c >= 0.45 {
            let col = lerp_rgb((251, 191, 36), (74, 222, 128), ((c - 0.45) / 0.55) as f64);
            heat.push(Span::styled("▓", Style::default().fg(col)));
            if let Some(raw) = visible_txt
                && let Some(clean) = sanitize_diffusion_piece(raw)
            {
                let piece = if clean.is_empty() { "·".to_string() } else { clean };
                preview.push(Span::styled(piece, Style::default().fg(col)));
            }
        } else {
            let g_idx = ((clock.tick as usize) / 2 + i * 3) % NOISE_GLYPHS.len();
            let col = lerp_rgb((232, 121, 249), (251, 113, 133), (i as f64 * 0.17 + clock.phase).sin() * 0.5 + 0.5);
            heat.push(Span::styled(NOISE_GLYPHS[g_idx].to_string(), Style::default().fg(col)));
            if visible_txt.is_some() {
                preview.push(Span::styled(NOISE_GLYPHS[g_idx].to_string(), Style::default().fg(pal.fg_dim)));
            }
        }
    }

    (heat, preview)
}

/// Compact 8-cell dynamic context fill bar with green -> gold -> coral color ramp
pub fn context_meter_spans(fill: f64, pal: &Palette) -> Vec<Span<'static>> {
    let cells = 8usize;
    let lit = ((fill.clamp(0.0, 1.0) * cells as f64).round() as usize).min(cells);
    let col = if fill >= 0.80 {
        pal.governor_coral
    } else if fill >= 0.58 {
        pal.nanbeige_gold
    } else {
        pal.basil_lime
    };
    let mut out = Vec::with_capacity(cells);
    for i in 0..cells {
        if i < lit {
            out.push(Span::styled("▪", Style::default().fg(col)));
        } else {
            out.push(Span::styled("·", Style::default().fg(pal.rule)));
        }
    }
    out
}

/// Animated TrueColor horizontal accent divider line for the composer
pub fn composer_rule_spans(width: usize, active: bool, accent: Color, clock: &AnimClock, light_mode: bool, pal: &Palette) -> Vec<Span<'static>> {
    let mut out = Vec::with_capacity(width);
    if !active {
        let left_len = (width / 6).max(6).min(width);
        out.push(Span::styled("─".repeat(left_len), Style::default().fg(accent)));
        if width > left_len {
            out.push(Span::styled("─".repeat(width - left_len), Style::default().fg(pal.rule)));
        }
        return out;
    }
    for i in 0..width {
        let x = i as f64 / width.max(1) as f64;
        let col = spectrum_color(clock.phase * 0.9 - x * 0.65, light_mode);
        out.push(Span::styled("━", Style::default().fg(col)));
    }
    out
}
