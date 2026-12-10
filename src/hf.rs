#![allow(dead_code)]

use crate::ffi::CpuInfo;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelFormat {
    BasilDiffusion, // Safetensors + auto-FCQ quantization
    Gguf,           // GGUF v2/v3 autoregressive or looped transformer
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Compatibility {
    Optimal,          // Native Ryzen 5 fast path, fits easily in RAM
    Compatible,       // Runs smoothly on CPU
    Heavy,            // Fits in RAM but will be slower on Ryzen 5
    Incompatible(String),
}

impl Compatibility {
    pub fn label(&self) -> String {
        match self {
            Self::Optimal => "OPTIMAL (Ryzen 5)".into(),
            Self::Compatible => "COMPATIBLE".into(),
            Self::Heavy => "HEAVY (Slow on CPU)".into(),
            Self::Incompatible(r) => format!("INCOMPATIBLE: {r}"),
        }
    }

    pub fn is_supported(&self) -> bool {
        !matches!(self, Self::Incompatible(_))
    }
}

#[derive(Debug, Clone)]
pub struct CatalogEntry {
    pub id: String,              // Short handle, e.g. "basil-1b", "nanbeige-4.3-3b"
    pub repo_id: String,         // HuggingFace repo, e.g. "Rhine-AI/basil-1b"
    pub display_name: String,
    pub format: ModelFormat,
    pub quant_label: String,
    pub files: Vec<String>,      // Required repo files
    pub est_download_mb: u64,
    pub est_ram_mb: u64,
    pub arch_tag: String,
    pub tagline: String,
    pub featured: bool,
}

#[derive(Debug, Clone)]
pub struct LocalModel {
    pub id: String,
    pub display_name: String,
    pub repo_id: String,
    pub format: ModelFormat,
    pub path: PathBuf, // GGUF file OR Basil model directory
    pub size_bytes: u64,
    pub quant_label: String,
    pub arch_tag: String,
}

#[derive(Debug, Clone)]
pub struct HfInspectResult {
    pub repo_id: String,
    pub format: Option<ModelFormat>,
    pub arch_name: String,
    pub compat: Compatibility,
    pub recommended_files: Vec<String>,
    pub all_gguf_files: Vec<(String, u64)>,
    pub est_download_mb: u64,
    pub est_ram_mb: u64,
    pub notes: String,
}

#[derive(Debug, Clone)]
pub struct DownloadProgress {
    pub file_name: String,
    pub file_idx: usize,
    pub total_files: usize,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub speed_mb_s: f64,
}

pub fn models_root_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("FREAKYCHAT_MODELS_DIR")
        && !custom.trim().is_empty()
    {
        return PathBuf::from(custom);
    }
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("freakychat")
        .join("models")
}

/// Curated edge-model catalog tuned for Ryzen 5 Ubuntu (no dedicated GPU)
pub fn curated_catalog() -> Vec<CatalogEntry> {
    vec![
        CatalogEntry {
            id: "basil-1b".into(),
            repo_id: "Rhine-AI/basil-1b".into(),
            display_name: "Basil-1B".into(),
            format: ModelFormat::BasilDiffusion,
            quant_label: "FCQ-Q4_0".into(),
            files: vec![
                "config.json".into(),
                "model.safetensors".into(),
                "tokenizer/tokenizer.json".into(),
                "tokenizer/tokenizer_config.json".into(),
            ],
            est_download_mb: 2150,
            est_ram_mb: 1150,
            arch_tag: "basil_duodit • 32-tok block diffusion • 4x loop".into(),
            tagline: "Uniform block-diffusion reasoning model (math & code), auto-quantized to Zen3 FCQ".into(),
            featured: true,
        },
        CatalogEntry {
            id: "basil-1b-tsd".into(),
            repo_id: "Rhine-AI/basil-1b-tsd".into(),
            display_name: "Basil-1B-TSD".into(),
            format: ModelFormat::BasilDiffusion,
            quant_label: "FCQ-Q4_0".into(),
            files: vec![
                "config.json".into(),
                "model.safetensors".into(),
                "tokenizer/tokenizer.json".into(),
                "tokenizer/tokenizer_config.json".into(),
            ],
            est_download_mb: 2150,
            est_ram_mb: 1150,
            arch_tag: "basil_duodit • self-distilled fast diffusion".into(),
            tagline: "Temporal Self-Distillation Basil checkpoint — fewer denoising steps per block".into(),
            featured: true,
        },
        CatalogEntry {
            id: "nanbeige-4.3-3b-q4".into(),
            repo_id: "Nanbeige/Nanbeige4.3-3B-GGUF".into(),
            display_name: "Nanbeige4.3-3B (Q4_K_M)".into(),
            format: ModelFormat::Gguf,
            quant_label: "Q4_K_M".into(),
            files: vec!["Nanbeige4.3-3B-Q4_K_M.gguf".into()],
            est_download_mb: 2660,
            est_ram_mb: 3400,
            arch_tag: "nanbeige • 2x22 looped transformer • 512K ctx".into(),
            tagline: "Official QAD+RL-QAT looped 3B model tuned for Q8_0 KV cache & Ryzen 5 CPU".into(),
            featured: true,
        },
        CatalogEntry {
            id: "nanbeige-4.3-3b-q6".into(),
            repo_id: "Nanbeige/Nanbeige4.3-3B-GGUF".into(),
            display_name: "Nanbeige4.3-3B (Q6_K)".into(),
            format: ModelFormat::Gguf,
            quant_label: "Q6_K".into(),
            files: vec!["Nanbeige4.3-3B-Q6_K.gguf".into()],
            est_download_mb: 3550,
            est_ram_mb: 4400,
            arch_tag: "nanbeige • 2x22 looped transformer • high precision".into(),
            tagline: "Higher-precision Q6_K Nanbeige4.3-3B for 16GB+ Ubuntu laptops".into(),
            featured: true,
        },
        CatalogEntry {
            id: "qwen2.5-1.5b-q4".into(),
            repo_id: "Qwen/Qwen2.5-1.5B-Instruct-GGUF".into(),
            display_name: "Qwen2.5-1.5B Instruct (Q4_K_M)".into(),
            format: ModelFormat::Gguf,
            quant_label: "Q4_K_M".into(),
            files: vec!["qwen2.5-1.5b-instruct-q4_k_m.gguf".into()],
            est_download_mb: 1120,
            est_ram_mb: 1600,
            arch_tag: "qwen2 • ultra-fast edge chat".into(),
            tagline: "Snappy general-purpose 1.5B chat model for instant CPU replies".into(),
            featured: false,
        },
        CatalogEntry {
            id: "llama-3.2-1b-q4".into(),
            repo_id: "bartowski/Llama-3.2-1B-Instruct-GGUF".into(),
            display_name: "Llama-3.2-1B Instruct (Q4_K_M)".into(),
            format: ModelFormat::Gguf,
            quant_label: "Q4_K_M".into(),
            files: vec!["Llama-3.2-1B-Instruct-Q4_K_M.gguf".into()],
            est_download_mb: 808,
            est_ram_mb: 1200,
            arch_tag: "llama • 1B edge lightweight".into(),
            tagline: "Ultra-compact 1B Llama edge model for low-RAM systems".into(),
            featured: false,
        },
    ]
}

fn dir_size(path: &Path) -> u64 {
    let mut sum = 0u64;
    if let Ok(rd) = fs::read_dir(path) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_file() {
                sum += e.metadata().map(|m| m.len()).unwrap_or(0);
            } else if p.is_dir() {
                sum += dir_size(&p);
            }
        }
    }
    sum
}

pub fn scan_local_models() -> Vec<LocalModel> {
    let root = models_root_dir();
    let mut out = Vec::new();
    let Ok(rd) = fs::read_dir(&root) else {
        return out;
    };

    for entry in rd.flatten() {
        let p = entry.path();
        if !p.is_dir() {
            continue;
        }
        let folder_name = entry.file_name().to_string_lossy().to_string();
        // Check Basil directory (config.json + model.safetensors or *.fcq)
        let cfg = p.join("config.json");
        let st = p.join("model.safetensors");
        let fcq4 = p.join("freaky_basil_q4_0.fcq");
        let fcq8 = p.join("freaky_basil_q8_0.fcq");
        if cfg.is_file() && (st.is_file() || fcq4.is_file() || fcq8.is_file()) {
            let cfg_txt = fs::read_to_string(&cfg).unwrap_or_default();
            if cfg_txt.contains("basil_duodit") {
                let is_tsd = cfg_txt.contains("basil-1b-tsd");
                let quant = if fcq4.is_file() {
                    "FCQ-Q4_0"
                } else if fcq8.is_file() {
                    "FCQ-Q8_0"
                } else {
                    "BF16->FCQ"
                };
                out.push(LocalModel {
                    id: folder_name.clone(),
                    display_name: if is_tsd { "Basil-1B-TSD".into() } else { "Basil-1B".into() },
                    repo_id: if is_tsd { "Rhine-AI/basil-1b-tsd".into() } else { "Rhine-AI/basil-1b".into() },
                    format: ModelFormat::BasilDiffusion,
                    path: p.clone(),
                    size_bytes: dir_size(&p),
                    quant_label: quant.into(),
                    arch_tag: "basil_duodit • diffusion".into(),
                });
                continue;
            }
        }

        // Check GGUF files inside folder
        if let Ok(sub) = fs::read_dir(&p) {
            for f in sub.flatten() {
                let fp = f.path();
                if fp.extension().and_then(|e| e.to_str()) == Some("gguf") {
                    let fname = fp.file_name().unwrap().to_string_lossy().to_string();
                    let sz = f.metadata().map(|m| m.len()).unwrap_or(0);
                    let quant = guess_quant_from_name(&fname);
                    let arch = if fname.to_lowercase().contains("nanbeige") {
                        "nanbeige • looped".into()
                    } else {
                        "gguf • edge".into()
                    };
                    out.push(LocalModel {
                        id: format!("{folder_name}/{fname}"),
                        display_name: fname.trim_end_matches(".gguf").to_string(),
                        repo_id: folder_name.replace("__", "/"),
                        format: ModelFormat::Gguf,
                        path: fp,
                        size_bytes: sz,
                        quant_label: quant,
                        arch_tag: arch,
                    });
                }
            }
        }
    }

    out.sort_by(|a, b| a.display_name.cmp(&b.display_name));
    out
}

fn guess_quant_from_name(name: &str) -> String {
    let up = name.to_uppercase();
    for q in ["Q4_K_M", "Q4_K_S", "Q5_K_M", "Q6_K", "Q8_0", "Q4_0", "BF16", "F16"] {
        if up.contains(q) {
            return q.to_string();
        }
    }
    "GGUF".into()
}

#[derive(Deserialize)]
struct HfApiModel {
    id: String,
    #[serde(default)]
    siblings: Vec<HfSibling>,
    #[serde(default)]
    tags: Vec<String>,
}

#[derive(Deserialize)]
struct HfSibling {
    rfilename: String,
    size: Option<u64>,
}

fn http_client() -> Result<reqwest::blocking::Client> {
    Ok(reqwest::blocking::Client::builder()
        .user_agent("FreakyChat/0.1 (Linux Ryzen CPU Engine)")
        .timeout(std::time::Duration::from_secs(30))
        .build()?)
}

pub fn search_hf_models(query: &str, limit: usize) -> Result<Vec<(String, Vec<String>)>> {
    let client = http_client()?;
    let url = format!(
        "https://huggingface.co/api/models?search={}&limit={}",
        urlencoding(query),
        limit
    );
    let resp: Vec<HfApiModel> = client.get(&url).send()?.error_for_status()?.json()?;
    Ok(resp.into_iter().map(|m| (m.id, m.tags)).collect())
}

fn urlencoding(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

/// Inspect any HuggingFace repo for compatibility with FreakyChat's C++20 Ryzen engine
pub fn inspect_hf_repo(repo_id: &str, cpu: &CpuInfo) -> Result<HfInspectResult> {
    validate_repo_id(repo_id)?;
    let client = http_client()?;
    let url = format!("https://huggingface.co/api/models/{repo_id}?blobs=true");
    let info: HfApiModel = client
        .get(&url)
        .send()
        .with_context(|| format!("Failed to reach HuggingFace API for {repo_id}"))?
        .error_for_status()
        .with_context(|| format!("HuggingFace repo not found: {repo_id}"))?
        .json()?;

    let avail_mb = cpu.avail_ram_bytes / (1024 * 1024);

    // 1. Check for Basil DuoDiT (basil_duodit)
    let has_config = info.siblings.iter().any(|s| s.rfilename == "config.json");
    let has_st = info.siblings.iter().any(|s| s.rfilename == "model.safetensors");
    let mut ggufs: Vec<(String, u64)> = info
        .siblings
        .iter()
        .filter(|s| s.rfilename.ends_with(".gguf"))
        .map(|s| (s.rfilename.clone(), s.size.unwrap_or(0)))
        .collect();
    ggufs.sort_by_key(|(_, sz)| *sz);

    if has_config && has_st && ggufs.is_empty() {
        let cfg_url = format!("https://huggingface.co/{repo_id}/raw/main/config.json");
        if let Ok(resp) = client.get(&cfg_url).send()
            && let Ok(cfg_txt) = resp.text()
        {
            if cfg_txt.contains("basil_duodit") {
                let st_sz = info
                    .siblings
                    .iter()
                    .find(|s| s.rfilename == "model.safetensors")
                    .and_then(|s| s.size)
                    .unwrap_or(2_200_000_000);
                let dl_mb = st_sz / (1024 * 1024);
                let ram_mb = 1200; // After FCQ-Q4_0 quantization + Q8 KV
                return Ok(HfInspectResult {
                    repo_id: repo_id.to_string(),
                    format: Some(ModelFormat::BasilDiffusion),
                    arch_name: "basil_duodit (Uniform Block Diffusion)".into(),
                    compat: if avail_mb >= 2000 { Compatibility::Optimal } else { Compatibility::Heavy },
                    recommended_files: vec![
                        "config.json".into(),
                        "model.safetensors".into(),
                        "tokenizer/tokenizer.json".into(),
                        "tokenizer/tokenizer_config.json".into(),
                    ],
                    all_gguf_files: vec![],
                    est_download_mb: dl_mb,
                    est_ram_mb: ram_mb,
                    notes: "Native Basil-1B DuoDiT engine! Auto-quantizes BF16 -> FCQ-Q4_0 (~750MB) on first load for fast Zen3 CPU inference.".into(),
                });
            }
            return Ok(HfInspectResult {
                repo_id: repo_id.to_string(),
                format: None,
                arch_name: extract_model_type(&cfg_txt),
                compat: Compatibility::Incompatible("Safetensors repo — use a -GGUF repo for autoregressive models (only basil_duodit safetensors is directly converted)".into()),
                recommended_files: vec![],
                all_gguf_files: vec![],
                est_download_mb: 0,
                est_ram_mb: 0,
                notes: "Tip: search for `<model>-GGUF` on HuggingFace for direct Zen3 quantized execution.".into(),
            });
        }
    }

    // 2. Check GGUF files
    if !ggufs.is_empty() {
        // Pick best edge quantization for Ryzen 5 (prefer Q4_K_M -> Q4_K_S -> Q5_K_M -> Q6_K -> Q8_0)
        let preferred = pick_best_gguf(&ggufs, avail_mb);
        let (fname, fsize) = preferred.clone();
        let dl_mb = fsize / (1024 * 1024);
        let ram_mb = (dl_mb as f64 * 1.25) as u64 + 450;

        // Check supported architecture tags
        let lower_id = repo_id.to_lowercase();
        let supported_arch = if lower_id.contains("nanbeige") {
            "nanbeige (Looped Transformer)"
        } else if lower_id.contains("qwen3") {
            "qwen3"
        } else if lower_id.contains("qwen2") || lower_id.contains("qwen") {
            "qwen2"
        } else if lower_id.contains("llama") || lower_id.contains("smollm") {
            "llama"
        } else if lower_id.contains("mistral") {
            "mistral"
        } else if lower_id.contains("phi") {
            "phi3"
        } else if lower_id.contains("gemma") {
            "gemma2"
        } else {
            "gguf (auto-detect at load)"
        };

        let compat = if dl_mb > 14_000 || ram_mb > avail_mb.saturating_sub(1500) {
            Compatibility::Incompatible(format!(
                "Needs ~{:.1} GiB RAM, only {:.1} GiB available",
                ram_mb as f64 / 1024.0,
                avail_mb as f64 / 1024.0
            ))
        } else if dl_mb <= 3200 {
            Compatibility::Optimal
        } else if dl_mb <= 6500 {
            Compatibility::Compatible
        } else {
            Compatibility::Heavy
        };

        return Ok(HfInspectResult {
            repo_id: repo_id.to_string(),
            format: Some(ModelFormat::Gguf),
            arch_name: supported_arch.into(),
            compat,
            recommended_files: vec![fname],
            all_gguf_files: ggufs,
            est_download_mb: dl_mb,
            est_ram_mb: ram_mb,
            notes: "Direct mmap GGUF execution with Zen3 AVX2/FMA Q4_K/Q6_K/Q8_0 kernels + Q8_0 KV cache.".into(),
        });
    }

    Ok(HfInspectResult {
        repo_id: repo_id.to_string(),
        format: None,
        arch_name: "unknown".into(),
        compat: Compatibility::Incompatible("No compatible GGUF or Basil-1B weights found".into()),
        recommended_files: vec![],
        all_gguf_files: vec![],
        est_download_mb: 0,
        est_ram_mb: 0,
        notes: "Provide a GGUF repo (e.g. Nanbeige/Nanbeige4.3-3B-GGUF) or Rhine-AI/basil-1b.".into(),
    })
}

fn pick_best_gguf(ggufs: &[(String, u64)], avail_mb: u64) -> (String, u64) {
    let priorities = ["Q4_K_M", "Q4_K_S", "Q5_K_M", "Q6_K", "Q8_0", "Q4_0"];
    for pat in priorities {
        if let Some(found) = ggufs.iter().find(|(n, sz)| {
            n.to_uppercase().contains(pat) && (*sz / (1024 * 1024)) < avail_mb.saturating_sub(2000)
        }) {
            return found.clone();
        }
    }
    ggufs[0].clone()
}

fn extract_model_type(cfg_txt: &str) -> String {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(cfg_txt)
        && let Some(mt) = v.get("model_type").and_then(|s| s.as_str())
    {
        return mt.to_string();
    }
    "unknown".into()
}

pub fn validate_repo_id(repo_id: &str) -> Result<()> {
    let parts: Vec<&str> = repo_id.split('/').collect();
    if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
        bail!("Invalid HuggingFace repo id (expected 'owner/repo'): {repo_id}");
    }
    for p in parts {
        if p == "." || p == ".." || !p.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')) {
            bail!("Unsafe characters in HuggingFace repo id: {repo_id}");
        }
    }
    Ok(())
}

pub fn safe_join_rel(base: &Path, rel_path: &str) -> Result<PathBuf> {
    use std::path::Component;
    if rel_path.is_empty() || rel_path.contains('\0') {
        bail!("Empty or invalid relative path");
    }
    let rel = Path::new(rel_path);
    let mut out = base.to_path_buf();
    let mut has_component = false;
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => {
                out.push(seg);
                has_component = true;
            }
            _ => bail!("Unsafe path traversal segment in HuggingFace file path: {rel_path}"),
        }
    }
    if !has_component {
        bail!("Empty file path: {rel_path}");
    }
    Ok(out)
}

/// Resumable streaming download of a HuggingFace repo's selected files into the local models dir
pub fn download_hf_files<F>(
    repo_id: &str,
    files: &[String],
    mut on_progress: F,
) -> Result<PathBuf>
where
    F: FnMut(DownloadProgress),
{
    validate_repo_id(repo_id)?;
    let folder_key = repo_id.replace('/', "__");
    let dest_dir = models_root_dir().join(&folder_key);
    fs::create_dir_all(&dest_dir)?;

    let client = reqwest::blocking::Client::builder()
        .user_agent("FreakyChat/0.1 (Linux Ryzen CPU Engine)")
        .timeout(std::time::Duration::from_secs(3600))
        .build()?;

    let total_files = files.len();
    for (idx, rel_path) in files.iter().enumerate() {
        let final_path = safe_join_rel(&dest_dir, rel_path)?;
        if let Some(parent) = final_path.parent() {
            fs::create_dir_all(parent)?;
        }

        // Skip if already downloaded and non-empty
        if final_path.is_file() && fs::metadata(&final_path).map(|m| m.len() > 0).unwrap_or(false) {
            let sz = fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0);
            on_progress(DownloadProgress {
                file_name: rel_path.clone(),
                file_idx: idx,
                total_files,
                downloaded_bytes: sz,
                total_bytes: sz,
                speed_mb_s: 0.0,
            });
            continue;
        }

        let part_path = PathBuf::from(format!("{}.part", final_path.display()));
        let mut existing = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);

        let url = format!("https://huggingface.co/{repo_id}/resolve/main/{rel_path}");
        let mut req = client.get(&url);
        if existing > 0 {
            req = req.header("Range", format!("bytes={existing}-"));
        }

        let mut resp = req.send().with_context(|| format!("Download request failed: {url}"))?;
        let status = resp.status();
        if status.as_u16() == 416 {
            // Range not satisfiable -> file already complete in .part
            fs::rename(&part_path, &final_path)?;
            continue;
        }
        if !status.is_success() {
            bail!("HuggingFace returned HTTP {} for {}", status, rel_path);
        }

        let resuming = status.as_u16() == 206;
        if !resuming {
            existing = 0;
        }
        let content_len = resp.content_length().unwrap_or(0);
        let total_bytes = if resuming { existing + content_len } else { content_len };

        let mut out_file = if resuming {
            OpenOptions::new().create(true).append(true).open(&part_path)?
        } else {
            File::create(&part_path)?
        };

        let mut downloaded = existing;
        let start = std::time::Instant::now();
        let mut last_emit = std::time::Instant::now();
        let mut buf = vec![0u8; 256 * 1024];

        loop {
            let n = resp.read(&mut buf)?;
            if n == 0 {
                break;
            }
            out_file.write_all(&buf[..n])?;
            downloaded += n as u64;
            if last_emit.elapsed().as_millis() >= 100 || downloaded == total_bytes {
                let dt = start.elapsed().as_secs_f64().max(0.001);
                let speed = ((downloaded - existing) as f64 / (1024.0 * 1024.0)) / dt;
                on_progress(DownloadProgress {
                    file_name: rel_path.clone(),
                    file_idx: idx,
                    total_files,
                    downloaded_bytes: downloaded,
                    total_bytes,
                    speed_mb_s: speed,
                });
                last_emit = std::time::Instant::now();
            }
        }
        out_file.flush()?;
        drop(out_file);
        fs::rename(&part_path, &final_path)?;
    }

    Ok(dest_dir)
}
