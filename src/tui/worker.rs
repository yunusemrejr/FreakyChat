//! The engine thread: owns the model, the tokenizer and the KV cache, and serves
//! commands from the UI thread over a channel.

use crate::ffi::{CpuInfo, Engine, FreakyGenParams, FreakyGenStats, ModelInfo, benchmark_simd, run_cpp_self_tests};
use crate::hf::{
    CatalogEntry, DownloadProgress, HfInspectResult, LocalModel, ModelFormat, download_hf_files,
    inspect_hf_repo, scan_local_models,
};
use crate::tokenizer::{ChatTurn, FreakyTokenizer, StreamDecoder};
use anyhow::Result;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::thread;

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

pub fn spawn_worker(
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
        let mut kv_tokens: Vec<i32> = Vec::new();

        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                WorkerCmd::Shutdown => break,
                WorkerCmd::RunBench { threads } => {
                    let (fails, report) = run_cpp_self_tests();
                    let gflops = benchmark_simd(threads);
                    let _ = ev_tx.send(WorkerEvent::BenchResult(format!("C++20 SIMD Kernel Self-Test (fails={fails}) · Zen3 Q4_0 matvec ({threads} threads): {gflops:.2} GFLOP/s\n{}", report.trim())));
                }
                WorkerCmd::ClearKv => {
                    if let Some(eng) = &mut engine {
                        eng.kv_clear();
                        last_prompt_tokens.clear();
                        kv_tokens.clear();
                        let _ = ev_tx.send(WorkerEvent::KvUpdated {
                            used: eng.kv_used(),
                            capacity: eng.kv_capacity(),
                        });
                    }
                }
                WorkerCmd::CompactKv { sink, keep_recent } => {
                    if let Some(eng) = &mut engine {
                        let before_len = kv_tokens.len();
                        let new_len = eng.kv_compact(sink, keep_recent);
                        if new_len > 0 && (new_len as usize) < before_len {
                            let s = (sink.max(0) as usize).min(new_len as usize).min(before_len);
                            let r = (new_len as usize).saturating_sub(s);
                            let mut compacted = kv_tokens[..s].to_vec();
                            let tail_start = before_len.saturating_sub(r);
                            compacted.extend_from_slice(&kv_tokens[tail_start..]);
                            kv_tokens = compacted;
                        } else if new_len <= 0 || (new_len as usize) != before_len {
                            last_prompt_tokens.clear();
                            kv_tokens.clear();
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
                        if cap < 0 {
                            let _ = ev_tx.send(WorkerEvent::Error("KV resize failed".into()));
                        } else {
                            last_prompt_tokens.clear();
                            kv_tokens.clear();
                            let _ = ev_tx.send(WorkerEvent::KvUpdated { used: eng.kv_used(), capacity: cap });
                        }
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
                    kv_tokens.clear();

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
                            let _ = ev_tx.send(WorkerEvent::ModelUnloaded);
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
                        let _ = ev_tx.send(WorkerEvent::GenError("No model loaded. Run /models to load or pull one.".into()));
                        continue;
                    };

                    let built = tok.build_chat_prompt(&turns, info.is_diffusion, enable_thinking);
                    let prompt_tokens = built.tokens;
                    let extra_stops = built.stop_ids;
                    let prefix = if built.prefilled_think { "<think>\n" } else { "" };
                    if !prefix.is_empty() { let _ = ev_tx.send(WorkerEvent::Token(prefix.into())); }
                    let mut decoder = StreamDecoder::default();
                    let n_stops = extra_stops.len().min(8);
                    for (i, &sid) in extra_stops.iter().take(n_stops).enumerate() {
                        params.stop_tokens[i] = sid;
                    }
                    params.n_stop_tokens = n_stops as i32;

                    let mut gen_ids: Vec<i32> = Vec::new();
                    let mut ar_engine_prompt: Vec<i32> = Vec::new();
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
                                let piece = decoder.push(tok, tid);
                                if !piece.is_empty() {
                                    let _ = tx_c.send(WorkerEvent::Token(piece));
                                }
                                !cf_c.load(Ordering::Relaxed)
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
                        // Preserve compacted KV across turns: when the new turn purely appends onto
                        // `last_prompt_tokens`, feed `[kv_tokens, new_tail]` with `prefix_keep = kv_tokens.len()`.
                        let kv_used_now = eng.kv_used().max(0) as usize;
                        let (eng_prompt, prefix_keep): (&[i32], i32) = if reset_kv {
                            (&prompt_tokens, 0)
                        } else if !last_prompt_tokens.is_empty()
                            && !kv_tokens.is_empty()
                            && kv_tokens.len() <= kv_used_now
                            && prompt_tokens.len() > last_prompt_tokens.len()
                            && prompt_tokens.starts_with(&last_prompt_tokens)
                        {
                            ar_engine_prompt.clear();
                            ar_engine_prompt.extend_from_slice(&kv_tokens);
                            ar_engine_prompt.extend_from_slice(&prompt_tokens[last_prompt_tokens.len()..]);
                            (&ar_engine_prompt, kv_tokens.len() as i32)
                        } else if kv_tokens == last_prompt_tokens {
                            let common = last_prompt_tokens
                                .iter()
                                .zip(prompt_tokens.iter())
                                .take_while(|(a, b)| a == b)
                                .count();
                            (&prompt_tokens, common.min(kv_used_now) as i32)
                        } else {
                            (&prompt_tokens, 0)
                        };

                        let tx_t = ev_tx.clone();
                        let cf_t = cancel_flag.clone();
                        eng.generate_ar(eng_prompt, prefix_keep, &params, |tid, _lp| {
                            gen_ids.push(tid);
                            let piece = decoder.push(tok, tid);
                            if !piece.is_empty() {
                                let _ = tx_t.send(WorkerEvent::Token(piece));
                            }
                            !cf_t.load(Ordering::Relaxed)
                        })
                    };

                    match result {
                        Ok(stats) => {
                            let tail = decoder.flush(tok);
                            if !tail.is_empty() { let _ = ev_tx.send(WorkerEvent::Token(tail)); }
                            let full_text = format!("{}{}", prefix, tok.decode(&gen_ids));
                            let kv_used_after = eng.kv_used().max(0) as usize;
                            // Maintain exact invariant: kv_tokens.len() == eng.kv_used().
                            // On max_new/abort, the final emitted token was not forwarded into KV,
                            // so only the forwarded prefix `gen_ids[..fwd_gen]` enters kv_tokens & last_prompt_tokens.
                            if !info.is_diffusion && stats.kv_compactions == 0 {
                                let base_eng_len = if !ar_engine_prompt.is_empty() {
                                    ar_engine_prompt.len()
                                } else {
                                    prompt_tokens.len()
                                };
                                if kv_used_after >= base_eng_len && kv_used_after <= base_eng_len + gen_ids.len() {
                                    let fwd_gen = kv_used_after - base_eng_len;
                                    if !ar_engine_prompt.is_empty() {
                                        kv_tokens = ar_engine_prompt;
                                        kv_tokens.extend_from_slice(&gen_ids[..fwd_gen]);
                                        last_prompt_tokens = prompt_tokens;
                                        last_prompt_tokens.extend_from_slice(&gen_ids[..fwd_gen]);
                                    } else {
                                        kv_tokens = prompt_tokens;
                                        kv_tokens.extend_from_slice(&gen_ids[..fwd_gen]);
                                        last_prompt_tokens = kv_tokens.clone();
                                    }
                                } else {
                                    last_prompt_tokens.clear();
                                    kv_tokens.clear();
                                }
                            } else {
                                last_prompt_tokens.clear();
                                kv_tokens.clear();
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
                            let _ = ev_tx.send(WorkerEvent::GenError(format!("Generation error: {e}")));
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
                            let _ = ev_tx.send(WorkerEvent::Info(summary));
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
