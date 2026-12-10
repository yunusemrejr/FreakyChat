# FreakyChat

A minimalist, colorful, animated local Linux TUI chat app with its own **C++20 SIMD inference engine** and **Rust harness**, built for CPU-only Ubuntu laptops (tuned for AMD Ryzen 5 / Zen 3 with no dedicated GPU).

FreakyChat focuses solely on fast, clutter-free local chatting. It downloads compatible edge models directly from HuggingFace Hub and ships with first-class native support for two modern looped architectures:

- **Basil-1B** (`Rhine-AI/basil-1b` & `Rhine-AI/basil-1b-tsd`) — Uniform-State Looped Block-Diffusion (`basil_duodit`, 2-block prelude + 4×5-block core + 7-block coda, 32-token blocks) with built-in **on-device `.fcq` Q4_0/Q8_0 quantization**, clean-stream `X0KVCache`, confidence-gated multi-token commit, and a live 32-token **diffusion crystallization visualizer** in the TUI.
- **Nanbeige4.3-3B** (`Nanbeige/Nanbeige4.3-3B-GGUF`) — 2×22-layer Looped Transformer (`44` logical KV layers, `Q4_K_M` / `Q6_K` / `Q8_0`) with `Q8_0` quantized KV cache, `<think>` toggle, and a live dual-loop pulse bar.
- **Any compatible edge GGUF** from HuggingFace (`llama`, `qwen2`, `qwen3`, `mistral`, `phi3`, `gemma2`).

![Basil-1B live diffusion crystallization in FreakyChat](docs/preview-basil.png)

![Nanbeige4.3-3B dual-loop chat with dynamic KV compaction](docs/preview-nanbeige.png)

![Minimalist HuggingFace Model Hub modal](docs/preview-models.png)

## Why FreakyChat?

1. **Custom C++20 Zen 3 SIMD Engine (`engine/`)** — Zero external inference dependencies. Hand-tuned AVX2 + FMA + F16C integer dot-product kernels (`vpmaddubsw` + `vpmaddwd`) for `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `F16`, `BF16`, and `F32`, online `Q8` activation quantization, 4-token register-blocked batched GEMM, and automatic Linux physical-core topology detection (pins to physical Zen 3 cores to avoid SMT cache thrashing during memory-bandwidth-bound decode).
2. **Native Basil-1B `.fcq` Auto-Quantizer** — Standard GGUF runtimes do not run non-autoregressive diffusion language models. FreakyChat reads `Rhine-AI/basil-1b/model.safetensors` via `mmap` and quantizes the backbone to a cached Zen 3 `FCQ-Q4_0` file (~760 MB, keeping embeddings/lm_head at `Q8_0` and norms/adaLN in `F32`) on first load.
3. **Harness-Level Dynamic Context Adjustments (`src/context.rs`)** —
   - Live `/proc/meminfo` & `/proc/loadavg` monitoring with automatic RAM-guard thread/context scaling.
   - `Q8_0` quantized KV cache by default (halves KV RAM and DRAM bandwidth vs FP16 across Nanbeige's 44 looped layers and Basil's 29 schedule steps).
   - **RoPE-shifted Attention-Sink + Sliding-Window KV Compaction** (`freaky_kv_compact`): preserves system/BOS attention sinks and shifts recent K vectors by `-delta_pos` so relative rotary distances remain intact when compacting long chats.
   - Automatic historical `<think>...</think>` trace pruning across turns (`preserve_thinking=false`), recovering 60–80% of context budget in multi-turn reasoning chats.
4. **Minimalist, Colorful, Animated 60fps TUI (`src/tui/`)** — Full-width borderless conversation canvas, signal-driven TrueColor accents (Electric Lime for Basil-1B, Warm Gold for Nanbeige4.3-3B, Sky Cyan for user/stream, Vivid Coral for dynamic context governor events), collapsible `<think>` reasoning blocks, three themes (`prism-ink`, `native-term`, `daylight`), and a sleek `/models` modal for HuggingFace compatibility inspection and resumable pulls.

## Measured Performance (AMD Ryzen 5 7530U · 6c/12t · Ubuntu · CPU-Only)

Measured directly on an AMD Ryzen 5 7530U (15W laptop chip, AVX2+FMA+F16C, no dedicated GPU, 6 physical core threads):

| Benchmark / Model | Configuration | Prefill | Decode Speed | Notes |
| --- | --- | --- | --- | --- |
| C++20 `Q4_0` AVX2 int8 matvec | 6 physical cores | — | **73–91 GFLOP/s** | `freakychat bench` |
| **Basil-1B** (`Rhine-AI/basil-1b`) | `FCQ-Q4_0`, 4× core loops (29 logical), `fast` | 913 ms | **3.82 tok/s** | Full quality block diffusion |
| **Basil-1B** (`Rhine-AI/basil-1b`) | `FCQ-Q4_0`, 2× core loops (`--loops 2`), `fast` | 467 ms | **6.35 tok/s** | Turbo loop depth |
| **Nanbeige4.3-3B** (`Q4_K_M`) | 2×22 looped (44 logical layers), `Q8_0` KV | 4.30 s | **2.83 tok/s** | ~4.42 GB weight reads/tok |

## Quick Start

### Prerequisites (Ubuntu / Debian)

```bash
sudo apt install build-essential pkg-config
# Rust 1.85+ (edition 2024) via rustup
```

### Build & Run

```bash
git clone https://github.com/yunusemrejr/FreakyChat.git
cd FreakyChat
cargo build --release
```

*(Pass `FREAKY_PORTABLE=1 cargo build --release` to build with portable `-mavx2 -mfma -mf16c` instead of `-march=native`.)*

### Pull Edge Models & Chat

```bash
# Check your CPU & run C++20 SIMD kernel self-tests
./target/release/freakychat bench

# Inspect any HuggingFace repo for compatibility with your CPU/RAM
./target/release/freakychat inspect Rhine-AI/basil-1b
./target/release/freakychat inspect Nanbeige/Nanbeige4.3-3B-GGUF

# Pull flagship models (resumable downloads into ~/.local/share/freakychat/models)
./target/release/freakychat pull basil-1b
./target/release/freakychat pull nanbeige-4.3-3b-q4

# Launch the interactive TUI
./target/release/freakychat

# Or run a single headless prompt
./target/release/freakychat run basil-1b --prompt "Solve 3x^2 - 7x + 2 = 0." --no-think
./target/release/freakychat run nanbeige-4.3-3b-q4 --prompt "Explain CPU cache locality." --no-think
```

## TUI Commands & Shortcuts

| Command / Key | Action |
| --- | --- |
| `/models` or `Ctrl+M` | Open local models & curated Ryzen 5 HuggingFace catalog |
| `/pull <id \| owner/repo>` | Check compatibility & download a model from HuggingFace |
| `/search <query>` | Search HuggingFace Hub for edge models |
| `/inspect <owner/repo>` | Inspect repo architecture, RAM estimate & Ryzen compatibility |
| `/ctx [<n> \| compact \| auto]` | Resize context window, trigger RoPE KV compaction, or toggle auto governor |
| `/think [on \| off]` | Toggle `<think>` reasoning generation |
| `Ctrl+T` | Collapse / expand `<think>` reasoning blocks |
| `/mode <fast \| balanced \| stepwise>` | Set Basil-1B diffusion block-commit mode |
| `/loops <1..4>` | Tune Basil-1B core loop depth (`4` = default quality, `2` = turbo) |
| `/quant <q4 \| q8 \| bf16>` | Choose Basil-1B FCQ quantization tier |
| `/threads <n>` | Override Zen 3 CPU worker threads |
| `/bench` | Run live C++20 SIMD kernel self-test & GFLOP/s benchmark |
| `/theme` | Cycle themes (`prism-ink`, `native-term`, `daylight`) |
| `/clear` or `Ctrl+L` | Reset conversation & KV cache |
| `Esc` / `Ctrl+C` | Stop active generation or exit |

## Architecture

```text
FreakyChat/
├── engine/
│   ├── include/freaky_engine.h        # Clean C-ABI boundary for Rust FFI
│   └── src/
│       ├── simd_kernels.{hpp,cpp}     # AVX2+FMA+F16C int8 GEMV/GEMM, RoPE, Q8_0 KV
│       ├── gguf_loader.{hpp,cpp}      # Zero-copy mmap GGUF v2/v3 parser & tokenizer export
│       ├── transformer_engine.{hpp,cpp}# Looped (Nanbeige 2x22) & standard GGUF engine + KV compaction
│       ├── basil_engine.{hpp,cpp}     # Basil-1B DuoDiT block diffusion + .fcq auto-quantizer
│       └── freaky_c_api.cpp           # C-ABI implementation, CPUID detection & kernel self-tests
├── src/
│   ├── main.rs                        # CLI (TUI, pull, list, search, inspect, bench, run)
│   ├── ffi.rs                         # Safe Rust bindings to libfreaky_engine.a
│   ├── tokenizer.rs                   # Native SentencePiece (GGUF) & ByteLevel BPE (HF JSON)
│   ├── hf.rs                          # HuggingFace Hub search, compatibility checker & resumable pull
│   ├── context.rs                     # Harness-level Dynamic Context Governor (/proc telemetry)
│   └── tui/
│       ├── theme.rs                   # Signal-driven TrueColor palettes & spectrum interpolation
│       ├── anim.rs                    # 60fps wordmark wave, Basil crystallization, Nanbeige loop pulse
│       ├── ui.rs                      # Minimalist 3-zone borderless layout & Hub modal
│       └── app.rs                     # Async worker thread, slash commands & event loop
├── build.rs                           # Compiles C++20 engine with OpenMP & native Zen 3 flags
└── docs/                              # Rendered TUI screenshots
```

## License

MIT — see [LICENSE](LICENSE).
