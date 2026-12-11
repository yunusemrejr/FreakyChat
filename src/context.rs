use crate::ffi::{CpuInfo, ModelInfo};
use std::fs;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PressureState {
    Nominal,
    Tight,
    Compacting,
    Guarded,
}

impl PressureState {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Nominal => "OPTIMAL",
            Self::Tight => "ADAPTING",
            Self::Compacting => "COMPACTING",
            Self::Guarded => "RAM-GUARD",
        }
    }
}

#[derive(Debug, Clone)]
pub struct GovernorEvent {
    pub summary: String,
    pub saved_tokens: usize,
    pub pressure: PressureState,
}

#[derive(Debug, Clone)]
pub struct HostTelemetry {
    pub avail_ram_gb: f64,
    pub total_ram_gb: f64,
    pub load_1m: f64,
}

impl HostTelemetry {
    pub fn sample() -> Self {
        let mut total_kb = 0u64;
        let mut avail_kb = 0u64;
        if let Ok(txt) = fs::read_to_string("/proc/meminfo") {
            for line in txt.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    total_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
                } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    avail_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
                }
            }
        }
        let load_1m = fs::read_to_string("/proc/loadavg")
            .ok()
            .and_then(|s| s.split_whitespace().next()?.parse::<f64>().ok())
            .unwrap_or(0.0);
        Self {
            avail_ram_gb: avail_kb as f64 / (1024.0 * 1024.0),
            total_ram_gb: total_kb as f64 / (1024.0 * 1024.0),
            load_1m,
        }
    }
}

/// UI-side view of the context and the host's memory:
/// - picks a safe initial context length and KV format for the RAM at hand;
/// - strips `<think>…</think>` from earlier replies, as chat templates do;
/// - steps the context and the thread count down when the machine runs out of memory.
///
/// Fitting a conversation into the context (growing it, dropping the oldest turns) is
/// the engine thread's job: see `crate::session`.
pub struct ContextGovernor {
    pub active_ctx: i32,
    pub max_model_ctx: i32,
    pub kv_used: i32,
    pub kv_quant_q8: bool,
    pub preserve_thinking_history: bool,
    pub enable_thinking: bool,
    pub auto_adjust: bool,
    pub pruned_think_tokens: usize,
    pub pressure: PressureState,
    pub last_event: Option<GovernorEvent>,
    pub active_threads: i32,
    pub max_threads: i32,
}

impl ContextGovernor {
    pub fn new(cpu: &CpuInfo) -> Self {
        Self {
            active_ctx: 8192,
            max_model_ctx: 8192,
            kv_used: 0,
            kv_quant_q8: true,
            preserve_thinking_history: false,
            enable_thinking: true,
            auto_adjust: true,
            pruned_think_tokens: 0,
            pressure: PressureState::Nominal,
            last_event: None,
            active_threads: cpu.recommended_threads.max(1),
            max_threads: cpu.recommended_threads.max(1),
        }
    }

    /// Recommend initial context window & KV quant given host available RAM and model architecture.
    pub fn recommend_initial_ctx(cpu: &CpuInfo, is_basil: bool, is_nanbeige: bool) -> (i32, i32) {
        let avail_gb = cpu.avail_ram_bytes as f64 / 1e9;
        // Always default to Q8_0 KV cache (kv_quant = 1) for 2x RAM & bandwidth savings on Ryzen 5
        let kv_quant = 1;
        let ctx = if is_basil {
            if avail_gb >= 12.0 { 4096 } else { 2048 }
        } else if is_nanbeige {
            // Nanbeige has 44 logical KV layers (22 x 2 loops), Q8_0 KV @ 8192 = ~760 MB
            if avail_gb >= 14.0 { 8192 } else if avail_gb >= 8.0 { 4096 } else { 2048 }
        } else if avail_gb >= 14.0 {
            8192
        } else if avail_gb >= 8.0 {
            4096
        } else {
            2048
        };
        (ctx, kv_quant)
    }

    pub fn bind_model(&mut self, info: &ModelInfo) {
        self.active_ctx = info.active_context;
        self.max_model_ctx = info.max_context;
        self.kv_used = 0;
        self.kv_quant_q8 = info.kv_quant == 1;
        self.pruned_think_tokens = 0;
        self.pressure = PressureState::Nominal;
        self.last_event = Some(GovernorEvent {
            summary: format!(
                "Context ready: {} tok ({} KV, {}c Zen3)",
                self.active_ctx,
                if self.kv_quant_q8 { "Q8_0" } else { "F16" },
                self.active_threads
            ),
            saved_tokens: 0,
            pressure: PressureState::Nominal,
        });
    }

    /// Strip all `<think>...</think>` (and unclosed `<think>...`) reasoning traces from historical
    /// assistant messages when `preserve_thinking_history == false`.
    pub fn prune_historical_thinking(&mut self, content: &str) -> String {
        if self.preserve_thinking_history {
            return content.to_string();
        }
        let mut out = String::with_capacity(content.len());
        let mut rest = content;
        while !rest.is_empty() {
            let open = rest.find("<think>");
            let close = rest.find("</think>");
            match (open, close) {
                (Some(start), Some(end)) if end < start => {
                    let removed = end + "</think>".len();
                    self.pruned_think_tokens += removed / 4;
                    rest = rest[removed..].trim_start_matches(['\r', '\n']);
                }
                (Some(start), _) => {
                    out.push_str(&rest[..start]);
                    let after = &rest[start + "<think>".len()..];
                    if let Some(end) = after.find("</think>") {
                        self.pruned_think_tokens += ("<think>".len() + end + "</think>".len()) / 4;
                        rest = &after[end + "</think>".len()..];
                        if out.is_empty() || out.ends_with('\n') { rest = rest.trim_start_matches(['\r', '\n']); }
                    } else {
                        self.pruned_think_tokens += ("<think>".len() + after.len()) / 4;
                        break;
                    }
                }
                (None, Some(end)) => {
                    self.pruned_think_tokens += (end + "</think>".len()) / 4;
                    rest = rest[end + "</think>".len()..].trim_start_matches(['\r', '\n']);
                }
                (None, None) => { out.push_str(rest); break; }
            }
        }
        out
    }

    pub fn commit_resize(&mut self, new_ctx: i32) {
        if new_ctx > 0 { self.active_ctx = new_ctx; }
    }

    /// Inspect live system RAM + CPU load + KV fill ratio and return dynamic adjustment recommendation.
    pub fn evaluate_before_turn(&mut self, projected_prompt_tokens: usize, reserve_gen: usize) -> ContextAction {
        let host = HostTelemetry::sample();
        let cap = self.active_ctx.max(256) as usize;
        let fill = (projected_prompt_tokens + reserve_gen) as f64 / cap as f64;

        // RAM guard: under 4.5 GB available, halve the context and the thread count.
        if self.auto_adjust && host.avail_ram_gb > 0.1 && host.avail_ram_gb < 4.5 {
            self.pressure = PressureState::Guarded;
            let new_threads = (self.max_threads / 2).max(1).min(self.max_threads);
            if self.active_threads != new_threads {
                self.active_threads = new_threads;
                crate::ffi::set_num_threads(new_threads);
            }
            let target_ctx = (self.active_ctx / 2).max(1024);
            let ev = GovernorEvent {
                summary: format!(
                    "RAM guard ({:.1} GiB free) -> ctx {}, {} threads, Q8 KV",
                    host.avail_ram_gb, target_ctx, new_threads
                ),
                saved_tokens: (self.active_ctx - target_ctx).max(0) as usize,
                pressure: PressureState::Guarded,
            };
            self.last_event = Some(ev.clone());
            if target_ctx < self.active_ctx {
                return ContextAction::ShrinkAndThrottle {
                    new_ctx: target_ctx,
                    new_threads,
                    event: ev,
                };
            }
            return ContextAction::None;
        }

        // Restore full physical-core threads when system is comfortable
        if self.active_threads < self.max_threads && host.avail_ram_gb >= 6.5 {
            self.active_threads = self.max_threads;
            crate::ffi::set_num_threads(self.active_threads);
        }
        self.pressure = if fill >= 0.9 {
            PressureState::Compacting
        } else if fill >= 0.65 {
            PressureState::Tight
        } else {
            PressureState::Nominal
        };
        ContextAction::None
    }

    pub fn fill_ratio(&self) -> f64 {
        if self.active_ctx <= 0 {
            0.0
        } else {
            (self.kv_used as f64 / self.active_ctx as f64).clamp(0.0, 1.0)
        }
    }
}

#[derive(Debug, Clone)]
pub enum ContextAction {
    None,
    ShrinkAndThrottle {
        new_ctx: i32,
        new_threads: i32,
        event: GovernorEvent,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prune_thinking_history() {
        let cpu = CpuInfo {
            model_name: "Ryzen 5".into(),
            physical_cores: 6,
            logical_cores: 12,
            has_avx2: true,
            has_fma: true,
            has_f16c: true,
            has_avx512: false,
            recommended_threads: 6,
            total_ram_bytes: 32_000_000_000,
            avail_ram_bytes: 16_000_000_000,
        };
        let mut gov = ContextGovernor::new(&cpu);
        let cleaned = gov.prune_historical_thinking("<think>\nstep 1 + 1 = 2\n</think>\n\nThe answer is 2.");
        assert_eq!(cleaned, "The answer is 2.");
        assert!(gov.pruned_think_tokens > 0);

        gov.preserve_thinking_history = true;
        let kept = gov.prune_historical_thinking("<think>keep</think>\nok");
        assert_eq!(kept, "<think>keep</think>\nok");
    }
    #[test]
    fn pruning_preserves_indent_and_handles_orphans_and_multiple_blocks() {
        let mut gov = ContextGovernor::new(&CpuInfo::detect());
        assert_eq!(gov.prune_historical_thinking("a<think>x</think>\n    code<think>y</think>\nend"), "a\n    code\nend");
        assert_eq!(gov.prune_historical_thinking("hidden</think>\n    code"), "    code");
        assert_eq!(gov.prune_historical_thinking("prefix<think>unfinished"), "prefix");
        assert_eq!(gov.prune_historical_thinking("first<think>x</think>\nsecond"), "first\nsecond");
        assert_eq!(gov.prune_historical_thinking("    untouched\n"), "    untouched\n");
    }

    #[test]
    fn resize_commits_actual_capacity() {
        let mut gov = ContextGovernor::new(&CpuInfo::detect());
        gov.commit_resize(4096);
        assert_eq!(gov.active_ctx, 4096);
        gov.commit_resize(-1);
        assert_eq!(gov.active_ctx, 4096);
        gov.auto_adjust = false;
        assert!(matches!(gov.evaluate_before_turn(100, 20), ContextAction::None));
        assert_eq!(gov.active_ctx, 4096);
    }

}
