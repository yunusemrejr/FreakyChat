#![allow(dead_code)]

use ratatui::style::Color;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemeMode {
    PrismDark,   // Deep charcoal-ink canvas with electric chromatic signals
    Terminal,    // Respects the user's native terminal background (Color::Reset)
    Daylight,    // Clean paper-bright minimalist light theme
}

impl ThemeMode {
    pub fn next(self) -> Self {
        match self {
            Self::PrismDark => Self::Terminal,
            Self::Terminal => Self::Daylight,
            Self::Daylight => Self::PrismDark,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::PrismDark => "prism-ink",
            Self::Terminal => "native-term",
            Self::Daylight => "daylight",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub bg: Color,
    pub surface: Color,
    pub fg: Color,
    pub fg_muted: Color,
    pub fg_dim: Color,
    pub rule: Color,

    // Signal-driven chromatic accents (Origin Test: tied directly to engine state!)
    pub basil_lime: Color,    // Basil-1B diffusion & locked/committed tokens
    pub nanbeige_gold: Color, // Nanbeige4.3-3B looped transformer & <think>
    pub user_cyan: Color,     // User prompts & streaming telemetry
    pub governor_coral: Color,// Dynamic context compaction & RAM-guard events
    pub mint: Color,          // Optimal compatibility & completion
    pub magenta: Color,       // Spectral peak for diffusion noise glyphs
}

impl Palette {
    pub fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::PrismDark => Self {
                bg: Color::Rgb(15, 17, 23),
                surface: Color::Rgb(22, 26, 35),
                fg: Color::Rgb(236, 240, 248),
                fg_muted: Color::Rgb(148, 160, 180),
                fg_dim: Color::Rgb(92, 102, 122),
                rule: Color::Rgb(42, 49, 64),
                basil_lime: Color::Rgb(74, 222, 128),
                nanbeige_gold: Color::Rgb(251, 191, 36),
                user_cyan: Color::Rgb(56, 189, 248),
                governor_coral: Color::Rgb(251, 113, 133),
                mint: Color::Rgb(52, 211, 153),
                magenta: Color::Rgb(232, 121, 249),
            },
            ThemeMode::Terminal => Self {
                bg: Color::Reset,
                surface: Color::Rgb(24, 28, 36),
                fg: Color::Reset,
                fg_muted: Color::Rgb(155, 165, 182),
                fg_dim: Color::Rgb(105, 115, 132),
                rule: Color::Rgb(62, 70, 86),
                basil_lime: Color::Rgb(74, 222, 128),
                nanbeige_gold: Color::Rgb(251, 191, 36),
                user_cyan: Color::Rgb(56, 189, 248),
                governor_coral: Color::Rgb(251, 113, 133),
                mint: Color::Rgb(52, 211, 153),
                magenta: Color::Rgb(232, 121, 249),
            },
            ThemeMode::Daylight => Self {
                bg: Color::Rgb(248, 250, 252),
                surface: Color::Rgb(238, 242, 247),
                fg: Color::Rgb(20, 25, 35),
                fg_muted: Color::Rgb(84, 96, 116),
                fg_dim: Color::Rgb(136, 148, 166),
                rule: Color::Rgb(208, 216, 228),
                basil_lime: Color::Rgb(22, 163, 74),
                nanbeige_gold: Color::Rgb(217, 119, 6),
                user_cyan: Color::Rgb(2, 132, 199),
                governor_coral: Color::Rgb(225, 29, 72),
                mint: Color::Rgb(5, 150, 105),
                magenta: Color::Rgb(192, 38, 211),
            },
        }
    }
}

/// Smooth TrueColor RGB interpolation for 60fps spectral animations
pub fn lerp_rgb(a: (u8, u8, u8), b: (u8, u8, u8), t: f64) -> Color {
    let t = t.clamp(0.0, 1.0);
    let r = (a.0 as f64 + (b.0 as f64 - a.0 as f64) * t).round() as u8;
    let g = (a.1 as f64 + (b.1 as f64 - a.1 as f64) * t).round() as u8;
    let bl = (a.2 as f64 + (b.2 as f64 - a.2 as f64) * t).round() as u8;
    Color::Rgb(r, g, bl)
}

/// Vibrant, non-generic 4-stop FreakyChat spectrum:
/// Electric Lime -> Sky Cyan -> Warm Gold -> Vivid Coral
pub fn spectrum_color(phase: f64, light_mode: bool) -> Color {
    let stops_dark = [
        (74u8, 222u8, 128u8),  // Electric Lime (Basil)
        (56u8, 189u8, 248u8),  // Sky Cyan (Stream)
        (251u8, 191u8, 36u8),  // Warm Gold (Nanbeige)
        (251u8, 113u8, 133u8), // Vivid Coral (Governor)
    ];
    let stops_light = [
        (22u8, 163u8, 74u8),
        (2u8, 132u8, 199u8),
        (217u8, 119u8, 6u8),
        (225u8, 29u8, 72u8),
    ];
    let stops = if light_mode { &stops_light } else { &stops_dark };
    let p = phase.rem_euclid(1.0) * stops.len() as f64;
    let idx = (p.floor() as usize) % stops.len();
    let next = (idx + 1) % stops.len();
    let frac = p - p.floor();
    lerp_rgb(stops[idx], stops[next], frac)
}
