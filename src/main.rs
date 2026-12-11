mod context;
mod ffi;
mod hf;
mod session;
mod store;
mod tokenizer;
mod tui;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use context::ContextGovernor;
use ffi::{CpuInfo, Engine, FreakyGenParams, benchmark_simd, run_cpp_self_tests};
use hf::{ModelFormat, curated_catalog, download_hf_files, inspect_hf_repo, scan_local_models};
use std::io::{self, Write};
use std::path::PathBuf;
use tokenizer::{ChatTurn, FreakyTokenizer, StreamDecoder};

#[derive(Parser)]
#[command(
    name = "freakychat",
    version,
    about = "Minimalist, colorful, animated local Linux TUI chat app with a custom C++20 SIMD Ryzen engine"
)]
struct Cli {
    /// Model handle, name, or local path to load immediately in the TUI
    #[arg(short, long)]
    model: Option<String>,

    /// Resume the last saved chat and its model in the TUI
    #[arg(short, long)]
    resume: bool,

    /// Internal visual preview state (welcome | basil | nanbeige | models)
    #[arg(long, hide = true)]
    preview: Option<String>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Download a compatible edge model from HuggingFace (e.g. basil-1b, nanbeige-4.3-3b-q4, or owner/repo)
    Pull {
        /// Curated ID or HuggingFace owner/repo
        target: String,
    },
    /// List installed local models and curated Ryzen 5 edge models
    List,
    /// Search HuggingFace Hub for compatible edge models
    Search {
        /// Search query (e.g. "basil-1b", "nanbeige", "qwen3 gguf")
        query: String,
    },
    /// Check HuggingFace repository compatibility with your CPU & RAM
    Inspect {
        /// HuggingFace owner/repo
        repo_id: String,
    },
    /// Run C++20 AVX2/FMA/F16C kernel self-tests & Zen 3 throughput benchmark
    Bench {
        /// Optional thread count override (default: physical cores)
        #[arg(short, long)]
        threads: Option<i32>,
    },
    /// Run a single headless chat prompt directly on the C++20 engine (great for testing & scripting)
    Run {
        /// Model name, curated ID, or local path
        model: String,
        /// Prompt text
        #[arg(short, long)]
        prompt: String,
        /// System prompt passed separately from the user prompt
        #[arg(long)]
        system: Option<String>,
        /// Maximum answer tokens
        #[arg(long, default_value_t = 512, value_parser = clap::value_parser!(i32).range(1..=16384))]
        max_tokens: i32,
        /// Enable reasoning before the answer
        #[arg(long)]
        think: bool,
        #[arg(long, hide = true)]
        no_think: bool,
        /// Basil-1B quantization (q4 | q8 | bf16)
        #[arg(long, default_value = "q4")]
        quant: String,
        /// Basil-1B decode mode (fast | balanced | stepwise)
        #[arg(long, default_value = "fast")]
        mode: String,
        /// Basil-1B core loop depth (1..4, 0 = model default)
        #[arg(long, default_value_t = 0)]
        loops: i32,
        /// Sampling temperature (0 = greedy)
        #[arg(long)]
        temp: Option<f32>,
        /// Thread count (default: physical cores)
        #[arg(short, long)]
        threads: Option<i32>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        None => tui::run_tui(cli.model, cli.preview, cli.resume),
        Some(Commands::List) => cmd_list(),
        Some(Commands::Search { query }) => cmd_search(&query),
        Some(Commands::Inspect { repo_id }) => cmd_inspect(&repo_id),
        Some(Commands::Pull { target }) => cmd_pull(&target),
        Some(Commands::Bench { threads }) => cmd_bench(threads),
        Some(Commands::Run {
            model,
            prompt,
            system,
            max_tokens,
            think,
            no_think: _,
            quant,
            mode,
            loops,
            temp,
            threads,
        }) => cmd_run(&model, &prompt, system.as_deref(), max_tokens, think, &quant, &mode, loops, temp, threads),
    }
}

fn cmd_list() -> Result<()> {
    let cpu = CpuInfo::detect();
    println!(
        "FreakyChat • {} ({}c/{}t {} · {:.1}/{:.1} GiB RAM)\n",
        cpu.model_name,
        cpu.physical_cores,
        cpu.logical_cores,
        cpu.simd_badge(),
        cpu.avail_ram_bytes as f64 / 1e9,
        cpu.total_ram_bytes as f64 / 1e9
    );

    let locals = scan_local_models();
    println!("INSTALLED LOCAL MODELS ({}):", locals.len());
    if locals.is_empty() {
        println!("  (none) — run `freakychat pull basil-1b` or `freakychat pull nanbeige-4.3-3b-q4`");
    } else {
        for m in &locals {
            println!(
                "  {:<28} {:<10} {:>6.2} GiB  {}  [{}]",
                m.display_name,
                m.quant_label,
                m.size_bytes as f64 / 1e9,
                m.arch_tag,
                m.path.display()
            );
        }
    }

    println!("\nCURATED RYZEN 5 EDGE CATALOG:");
    for c in curated_catalog() {
        println!(
            "  {:<20} {:<34} {:<9} ~{:>4.1} GiB RAM  {}",
            c.id,
            c.repo_id,
            c.quant_label,
            c.est_ram_mb as f64 / 1024.0,
            c.arch_tag
        );
    }
    Ok(())
}

fn cmd_search(query: &str) -> Result<()> {
    println!("Searching HuggingFace Hub for \"{query}\"…");
    let hits = hf::search_hf_models(query, 10)?;
    if hits.is_empty() {
        println!("  No matching models found.");
        return Ok(());
    }
    for (repo, tags) in hits {
        let hint = if tags.iter().any(|t| t == "basil_duodit") {
            "[Basil Diffusion]"
        } else if tags.iter().any(|t| t == "gguf") {
            "[GGUF]"
        } else {
            "[Inspect]"
        };
        println!("  {:<46} {}", repo, hint);
    }
    println!("\nRun `freakychat inspect <owner/repo>` or `freakychat pull <owner/repo>`");
    Ok(())
}

fn cmd_inspect(repo_id: &str) -> Result<()> {
    let cpu = CpuInfo::detect();
    let res = inspect_hf_repo(repo_id, &cpu)?;
    println!("Repo:         {}", res.repo_id);
    println!("Architecture: {}", res.arch_name);
    println!("Status:       {}", res.compat.label());
    println!("Download:     ~{} MB", res.est_download_mb);
    println!("Est. RAM:     ~{} MB", res.est_ram_mb);
    if !res.recommended_files.is_empty() {
        println!("Files:        {}", res.recommended_files.join(", "));
    }
    println!("Notes:        {}", res.notes);
    Ok(())
}

fn cmd_pull(target: &str) -> Result<()> {
    let cpu = CpuInfo::detect();
    let catalog = curated_catalog();
    let (repo_id, files) = if let Some(entry) = catalog.iter().find(|c| {
        c.id.eq_ignore_ascii_case(target)
            || c.repo_id.eq_ignore_ascii_case(target)
            || (target.eq_ignore_ascii_case("nanbeige") && c.id == "nanbeige-4.3-3b-q4")
            || (target.eq_ignore_ascii_case("nanbeige-4.3-3b") && c.id == "nanbeige-4.3-3b-q4")
    }) {
        println!(
            "Pulling curated Ryzen 5 edge model: {} ({} · {})",
            entry.display_name, entry.repo_id, entry.quant_label
        );
        (entry.repo_id.clone(), entry.files.clone())
    } else {
        println!("Checking HuggingFace compatibility for {}…", target);
        let insp = inspect_hf_repo(target, &cpu)?;
        println!("  Architecture: {} | Status: {}", insp.arch_name, insp.compat.label());
        if !insp.compat.is_supported() || insp.recommended_files.is_empty() {
            bail!("Cannot pull {}: {}", insp.compat.label(), insp.notes);
        }
        (insp.repo_id, insp.recommended_files)
    };

    let dest = download_hf_files(&repo_id, &files, |p| {
        let pct = if p.total_bytes > 0 {
            (p.downloaded_bytes as f64 / p.total_bytes as f64) * 100.0
        } else {
            0.0
        };
        print!(
            "\r  [{}/{}] {}  {:>5.1}%  ({:.1}/{:.1} MB · {:.1} MB/s)   ",
            p.file_idx + 1,
            p.total_files,
            p.file_name,
            pct,
            p.downloaded_bytes as f64 / 1e6,
            p.total_bytes as f64 / 1e6,
            p.speed_mb_s
        );
        let _ = io::stdout().flush();
    })?;
    println!("\nSaved to {}", dest.display());
    Ok(())
}

fn cmd_bench(threads: Option<i32>) -> Result<()> {
    let cpu = CpuInfo::detect();
    let t = threads.unwrap_or(cpu.recommended_threads);
    println!(
        "CPU: {} | phys={} log={} | {} | RAM {:.1}/{:.1} GiB",
        cpu.model_name,
        cpu.physical_cores,
        cpu.logical_cores,
        cpu.simd_badge(),
        cpu.avail_ram_bytes as f64 / 1e9,
        cpu.total_ram_bytes as f64 / 1e9
    );
    let (fails, report) = run_cpp_self_tests();
    print!("{report}");
    let gflops = benchmark_simd(t);
    println!("Zen3 Q4_0 AVX2 int8 matvec ({t} threads): {gflops:.2} GFLOP/s");
    if fails > 0 {
        bail!("{fails} C++ kernel self-test(s) failed");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_run(
    model_spec: &str,
    prompt: &str,
    system: Option<&str>,
    max_tokens: i32,
    enable_thinking: bool,
    quant: &str,
    mode: &str,
    loops: i32,
    temp: Option<f32>,
    threads: Option<i32>,
) -> Result<()> {
    if temp.is_some_and(|t| !(0.0..=2.0).contains(&t)) {
        bail!("Temperature must be between 0 and 2.");
    }
    let cpu = CpuInfo::detect();
    let n_threads = threads.unwrap_or(cpu.recommended_threads).clamp(1, cpu.logical_cores.max(1));
    let p = PathBuf::from(model_spec);
    let (path, format) = if p.exists() {
        let fmt = if p.is_dir() { ModelFormat::BasilDiffusion } else { ModelFormat::Gguf };
        (p, fmt)
    } else {
        let norm = |s: &str| s.to_lowercase().replace(['-', '_', ' ', '/'], "");
        let needle = norm(model_spec);
        let locals = scan_local_models();
        if let Some(m) = locals.into_iter().find(|m| {
            norm(&m.id).contains(&needle)
                || norm(&m.display_name).contains(&needle)
                || norm(&m.repo_id).contains(&needle)
        }) {
            (m.path, m.format)
        } else {
            bail!("Model '{model_spec}' not found locally. Run `freakychat pull {model_spec}` first.");
        }
    };

    let is_basil = format == ModelFormat::BasilDiffusion;
    let is_nb = path.to_string_lossy().to_lowercase().contains("nanbeige");
    let (ctx, kvq) = ContextGovernor::recommend_initial_ctx(&cpu, is_basil, is_nb);
    let basil_quant = match quant {
        "q8" | "q8_0" => 1,
        "bf16" => 2,
        _ => 0,
    };
    let basil_mode = match mode {
        "balanced" => 1,
        "stepwise" => 2,
        _ => 0,
    };

    let (mut eng, tok) = match format {
        ModelFormat::Gguf => {
            let e = Engine::load_gguf(&path, ctx, kvq, n_threads)?;
            let tj = e.export_gguf_tokenizer_json().ok_or_else(|| anyhow::anyhow!("No embedded tokenizer"))?;
            let t = FreakyTokenizer::from_gguf_json(&tj)?;
            (e, t)
        }
        ModelFormat::BasilDiffusion => {
            let e = Engine::load_basil(&path, ctx, basil_quant, n_threads, |prog, stage| {
                eprint!("\r[{:>3.0}%] {stage}   ", prog * 100.0);
                let _ = io::stderr().flush();
            })?;
            eprintln!();
            let tp = if path.join("tokenizer/tokenizer.json").is_file() {
                path.join("tokenizer/tokenizer.json")
            } else {
                path.join("tokenizer.json")
            };
            let t = FreakyTokenizer::from_hf_tokenizer_json(&tp)?;
            (e, t)
        }
    };

    let info = eng.info();
    eprintln!(
        "Loaded {} ({} · {} logical layers · {} ctx · {} KV · {} threads)",
        info.model_name,
        info.quant_label,
        info.n_logical_layers,
        info.active_context,
        if info.kv_quant == 1 { "Q8_0" } else { "F16" },
        n_threads
    );

    let turns = vec![ChatTurn {
        role: "user".into(),
        content: prompt.to_string(),
    }];
    let format = match tok.chat_for_model(&info.arch_name, system) {
        Ok(format) => Some(format),
        Err(e) if system.is_some() => return Err(e.context("Could not apply the system prompt")),
        Err(_) => {
            eprintln!("{}", tokenizer::TEMPLATE_FALLBACK);
            None
        }
    };
    let built = tok.compose_chat(&turns, info.is_diffusion, enable_thinking, format.as_ref());
    let prompt_tokens = built.tokens;
    let extra_stops = built.stop_ids;
    let mut decoder = StreamDecoder::default();
    if built.prefilled_think { print!("<think>\n"); }
    let mut params = FreakyGenParams {
        max_new_tokens: max_tokens,
        basil_mode,
        basil_loops: loops,
        ..Default::default()
    };
    if info.is_diffusion {
        params.temperature = 0.0;
    } else if params.read_gguf_sampling(&path).is_err() {
        eprintln!("Could not read model sampling settings; using defaults.");
    }
    if let Some(temp) = temp { params.temperature = temp; }
    let ns = extra_stops.len().min(8);
    for (i, &sid) in extra_stops.iter().take(ns).enumerate() {
        params.stop_tokens[i] = sid;
    }
    params.n_stop_tokens = ns as i32;

    let never_cancelled = std::sync::atomic::AtomicBool::new(false);
    let budget = if enable_thinking { ffi::DEFAULT_THINK_BUDGET } else { 0 };
    if prompt_tokens.len() + max_tokens as usize + budget + 8 > info.active_context as usize {
        bail!("Prompt and requested reply do not fit the model context.");
    }
    let stats = if info.is_diffusion {
        eng.generate_chat_basil(
            &prompt_tokens,
            &params,
            &never_cancelled,
            &tok,
            built.prefilled_think,
            budget,
            |tid| {
                print!("{}", decoder.push(&tok, tid));
                let _ = io::stdout().flush();
                true
            },
            |_frame| true,
        )?
    } else {
        eng.generate_chat_ar(&prompt_tokens, 0, &params, &never_cancelled, &tok, built.prefilled_think, budget, |tid| {
            print!("{}", decoder.push(&tok, tid));
            let _ = io::stdout().flush();
            true
        })?
    };

    print!("{}", decoder.flush(&tok));
    println!();
    eprintln!(
        "\nStats: prompt={} tok · gen={} tok · prefill={:.0}ms · decode={:.0}ms · {:.2} tok/s · fwd_passes={} · kv={}/{}",
        stats.prompt_tokens,
        stats.generated_tokens,
        stats.prefill_ms,
        stats.decode_ms,
        stats.tokens_per_sec,
        stats.forward_passes,
        stats.kv_used_tokens,
        stats.kv_capacity_tokens
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cpp_simd_and_kv_self_tests() {
        let (fails, report) = run_cpp_self_tests();
        assert_eq!(fails, 0, "C++ SIMD self-tests failed:\n{report}");
        assert!(report.contains("PASS Q4_0"));
        assert!(report.contains("PASS Q8_0"));
        assert!(report.contains("PASS Q4_K"));
        assert!(report.contains("PASS Q5_K"));
        assert!(report.contains("PASS Q6_K"));
        assert!(report.contains("PASS Q8_0 KV RoPE-shifted sink compaction"));
    }

    #[test]
    fn test_cpu_detection_and_catalog() {
        let cpu = CpuInfo::detect();
        assert!(cpu.physical_cores >= 1);
        assert!(cpu.recommended_threads >= 1);
        let cat = curated_catalog();
        assert!(cat.iter().any(|c| c.id == "basil-1b"));
        assert!(cat.iter().any(|c| c.id == "nanbeige-4.3-3b-q4"));
    }

    #[test]
    fn test_byte_bpe_tokenizer_roundtrip() {
        let minimal_hf = r#"{
            "model": {
                "vocab": {"H": 0, "i": 1, "Ġ": 2, "w": 3, "o": 4, "r": 5, "l": 6, "d": 7, "Hi": 8},
                "merges": [["H", "i"]]
            },
            "added_tokens": [
                {"id": 9, "content": "<|im_start|>", "special": true},
                {"id": 10, "content": "<|im_end|>", "special": true}
            ]
        }"#;
        let tmp = std::env::temp_dir().join("freakychat_test_tok.json");
        std::fs::write(&tmp, minimal_hf).unwrap();
        let tok = FreakyTokenizer::from_hf_tokenizer_json(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        let ids = tok.encode("<|im_start|>Hi world<|im_end|>", false);
        assert_eq!(ids[0], 9);
        assert_eq!(ids[1], 8); // "Hi" merged
        assert_eq!(*ids.last().unwrap(), 10);
        assert_eq!(tok.decode(&ids), "Hi world");
    }

    #[test]
    fn test_hf_path_traversal_blocked() {
        assert!(hf::validate_repo_id("Rhine-AI/basil-1b").is_ok());
        assert!(hf::validate_repo_id("../evil/repo").is_err());
        assert!(hf::validate_repo_id("a/b/c").is_err());
        let base = PathBuf::from("/tmp/models");
        assert!(hf::safe_join_rel(&base, "tokenizer/tokenizer.json").is_ok());
        assert!(hf::safe_join_rel(&base, "../../etc/passwd").is_err());
        assert!(hf::safe_join_rel(&base, "/etc/passwd").is_err());
    }
}
