# FreakyChat

A minimalist, colorful, animated local Linux TUI chat app with its own **C++20 SIMD inference engine** and **Rust harness**, built for CPU-only Ubuntu laptops (tuned for AMD Ryzen 5 / Zen 3 with no dedicated GPU).

FreakyChat focuses solely on fast, clutter-free local chatting. It downloads compatible edge models directly from HuggingFace Hub and ships with first-class native support for two modern looped architectures:

- **Basil-1B** (`Rhine-AI/basil-1b` & `Rhine-AI/basil-1b-tsd`) — Uniform-State Looped Block-Diffusion (`basil_duodit`, 2-block prelude + 4×5-block core + 7-block coda, 32-token blocks) with built-in **on-device `.fcq` Q4_0/Q8_0 quantization**, clean-stream `X0KVCache`, confidence-gated multi-token commit, and a live 32-token **diffusion crystallization visualizer** in the TUI.
- **Nanbeige4.3-3B** (`Nanbeige/Nanbeige4.3-3B-GGUF`) — 2×22-layer Looped Transformer (`44` logical KV layers, `Q4_K_M` / `Q6_K` / `Q8_0`) with `Q8_0` quantized KV cache, `<think>` toggle, and a live dual-loop pulse bar.
- **Any compatible edge GGUF** from HuggingFace (`llama`, `qwen2`, `qwen3`, `mistral`, `phi3`, `gemma2`).

![Basil-1B live diffusion crystallization in FreakyChat](docs/preview-basil.png)

![Nanbeige4.3-3B dual-loop chat](docs/preview-nanbeige.png)

![Minimalist HuggingFace Model Hub modal](docs/preview-models.png)

## Why FreakyChat?

1. **Custom C++20 Zen 3 SIMD Engine (`engine/`)** — Zero external inference dependencies. Hand-tuned AVX2 + FMA + F16C integer dot-product kernels (`vpmaddubsw` + `vpmaddwd`) for `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `F16`, `BF16`, and `F32`, pure-integer `BlockQ8_K` superblock quantization, load-time `8×4` interleaved repacked GEMM (`RepackedQ4_0x8` / `RepackedQ8_0x8`), 4-token batched `Q4_K`/`Q5_K`/`Q6_K` prefill, single persistent `#pragma omp parallel` fused pipelines, lossless N-gram prompt-lookup speculative decoding (PLD), precomputed RoPE tables, `MADV_HUGEPAGE`, and automatic Linux physical-core topology detection.
2. **Native Basil-1B `.fcq` Auto-Quantizer** — Standard GGUF runtimes do not run non-autoregressive diffusion language models. FreakyChat reads `Rhine-AI/basil-1b/model.safetensors` via `mmap` and quantizes the backbone to a cached Zen 3 `FCQ-Q4_0` file (~760 MB, keeping embeddings/lm_head at `Q8_0` and norms/adaLN in `F32`) on first load.
3. **Long sessions without refills (`src/session.rs`, `src/context.rs`)** — the harness keeps a token-exact record of what the KV cache holds, so the cache is edited instead of rebuilt:
   - A new turn computes only the new message. The history, however long, stays in the cache.
   - `<think>…</think>` reasoning is cut out of the cache in place when a reply ends (the following keys are re-rotated to their new RoPE positions), as chat templates drop it from history anyway.
   - When the context fills up it grows while RAM allows (up to 16,384 tokens by itself); after that the oldest exchanges are dropped from the cache in place. Nothing that is kept is computed again, and the chat says when the model has forgotten turns.
   - A message that cannot fit is refused before anything changes and handed back to the prompt for editing.
   - Chats autosave. On exit the KV cache is written next to the chat, so `freakychat --resume` continues without a refill.
   - `Q8_0` quantized KV cache by default (half the KV RAM and DRAM traffic of FP16), plus a RAM guard that halves context and threads when the machine runs short.
4. **Minimalist, Colorful, Animated 60fps TUI (`src/tui/`)** — Full-width borderless conversation canvas, signal-driven TrueColor accents (Electric Lime for Basil-1B, Warm Gold for Nanbeige4.3-3B, Sky Cyan for user/stream, Vivid Coral for dynamic context governor events), collapsible `<think>` reasoning blocks, three themes (`prism-ink`, `native-term`, `daylight`), and a sleek `/models` modal for HuggingFace compatibility inspection and resumable pulls.

## Measured Performance (AMD Ryzen 5 7530U · 6c/12t · Ubuntu · CPU-Only)

Measured directly on an AMD Ryzen 5 7530U (15W laptop chip, AVX2+FMA+F16C, no dedicated GPU, 6 physical core threads) on the same prompt (`"Explain what a hash table is in 2 sentences." --max-tokens 64 --temp 0`) before (`c8e3a87`) vs after:

| Benchmark / Model | Configuration | Baseline (`c8e3a87`) | Optimized | Gain (Equal Config) |
| --- | --- | --- | --- | --- |
| C++20 `Q4_0` AVX2 int8 matvec | 6 physical cores (`freakychat bench`) | 66.7 GFLOP/s | **92–136 GFLOP/s** | **1.4–2.0×** |
| C++20 `RepackedQ4_0x8` 32-tok GEMM | 6 physical cores (`freakychat bench`) | — (new kernel) | **440–784 GFLOP/s** | New `8×4` AVX2 microkernel |
| C++20 `Q4_K` / `Q6_K` `Q8_K` matvec | 6 physical cores (`freakychat bench`) | — (new kernel) | **134–256 / 105–198 GFLOP/s** | Pure-integer `BlockQ8_K` superblocks |
| **Basil-1B** (`Rhine-AI/basil-1b`) | `FCQ-Q4_0`, 4× core loops (29 logical), `fast` | 859 ms prefill · **1.31 tok/s** decode | **143–269 ms** prefill · **4.80–5.95 tok/s** decode | **3.2–6.0×** prefill · **3.7–4.5×** decode |
| **Basil-1B** (`--loops 2`, optional turbo) | `FCQ-Q4_0`, 2× core loops (19 logical), `fast`, `temp 0.6` | — | **148–178 ms** prefill · **6.77–7.45 tok/s** decode | Optional lower-loop mode |
| **Nanbeige4.3-3B** (`Q4_K_M`) | 2×22 looped (44 logical layers), `Q8_0` KV | 3,174 ms warm prefill · **3.52 tok/s** decode | **762–1,198 ms** warm prefill · **3.93–4.24 tok/s** decode | **2.6–4.2×** prefill · **1.12–1.20×** decode (+ lossless N-gram PLD; 4.32 GB/tok DRAM-bound) |

### Long sessions

Nanbeige4.3-3B on the same laptop with a Windows VM running beside it, 512-token context, 40-token replies (`.yctools/live-test`):

| Turn | Prompt | Tokens computed before the first reply token | Time to first token |
| --- | --- | --- | --- |
| 1 | 18 tok | 18 | 1.0 s |
| 5 | 252 tok | 27 | 2.0 s |
| 8 | 432 tok | 27 | 1.6 s |
| 9 (context full, 4 oldest turns dropped) | 384 tok | 27 | 1.7 s |
| 10 | 444 tok | 27 | 1.6 s |

Computing a prompt from scratch ran at about 18 tok/s in the same session (194 tokens in 10.9 s), so turn 10 would cost about 25 s without the cache.

A prompt that does have to be computed in full goes through a tiled K-quant batch kernel: a cold 308-token prompt took 16.5–20.1 s with it and 20.9–25.9 s without, three interleaved runs each under the same load.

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
./target/release/freakychat run basil-1b --prompt "Solve 3x^2 - 7x + 2 = 0."
./target/release/freakychat run nanbeige-4.3-3b-q4 --prompt "Explain CPU cache locality." --think
```

Both models answer directly by default and use their bundled chat templates when compatible. Basil uses greedy decoding and a fixed noise seed by default. Set `--temp 0.6` for varied replies. Nanbeige reads sampling settings from its GGUF and gets a short instruction to follow the requested language and format. An explicit `--system "Reply in one word."` replaces that instruction.

Use `--think` in the CLI or `/think on` in the TUI to enable reasoning. Reasoning has its own 256-token budget, separate from the answer limit. The TUI budget can be set with `/think budget <32..4096>`.

## Documentation

[Connecting models](docs/CONNECTING_MODELS.md) covers local and Hugging Face models, the curated catalog, and adding GGUF or native architectures.

## TUI Commands & Shortcuts

| Command / Key | Action |
| --- | --- |
| `/models`, `/m`, `Ctrl+O`, or `F2` | Open local models & curated Ryzen 5 HuggingFace catalog |
| `/pull <id \| owner/repo>` | Check compatibility & download a model from HuggingFace |
| `/search <query>` | Search HuggingFace Hub for edge models |
| `/inspect <owner/repo>` | Inspect repo architecture, RAM estimate & Ryzen compatibility |
| `/ctx [<n> \| trim \| auto]` | Resize the context, drop the oldest half of the cached turns, or toggle automatic growth |
| `/think [on \| off \| toggle \| show \| hide]` | Set or toggle reasoning generation; show or hide its display |
| `/think budget <32..4096>` | Set the maximum number of reasoning tokens, separate from the answer limit |
| `Ctrl+T` | Collapse / expand `<think>` reasoning blocks |
| `/mode <fast \| balanced \| stepwise>` | Set Basil-1B diffusion block-commit mode |
| `/loops <1..4>` | Tune Basil-1B core loop depth (`4` = default quality, `2` = turbo) |
| `/quant <q4 \| q8 \| bf16>` | Choose Basil-1B weight mode (reload model to apply) |
| `/threads <n>` | Set engine threads while generation is idle |
| `/temp <0.0..2.0>` | Set sampling temperature (`0` = greedy, default for Basil, `0.6` for Nanbeige4.3) |
| `/max <64..4096>` | Set the maximum new tokens per reply (default `512`) |
| `/save <name>` | Save the current chat under a name |
| `/load <name>` | Open a saved chat while generation is idle |
| `/sessions` | List saved chats with turn counts, models, and save times |
| `/resume` | Open the last autosaved chat |
| `/regen` | Replace the last assistant reply while generation is idle |
| `/bench` | Run live C++20 SIMD kernel self-test & GFLOP/s benchmark |
| `/theme` | Cycle themes (`prism-ink`, `native-term`, `daylight`) |
| `/clear` or `Ctrl+L` | Reset conversation & KV cache |
| `Enter` | Submit the prompt or command |
| `Alt+Enter` or `Ctrl+J` | Insert a line break |
| `Left` / `Right` | Move the prompt cursor |
| `Backspace` / `Delete` | Delete before / at the cursor |
| `Ctrl+A` / `Ctrl+E` | Move to the start / end of the line |
| `Ctrl+U` / `Ctrl+K` | Delete to the start / end of the line |
| `Ctrl+W` | Delete the word to the left |
| `Up` / `Down` | Recall submitted input when the prompt is one line |
| `Ctrl+Up` / `Ctrl+Down` | Scroll the chat by one line |
| `Home` / `End` | Move to the start / end of the line, or jump to the top / bottom of the chat when the prompt is empty |
| `Page Up` / `Page Down` | Scroll the chat by eight lines |
| `Esc` | Stop active generation |
| `Ctrl+C` | Stop generation; press again while stopping to quit, or press once when idle |

Paste inserts text without submitting it. Each reply autosaves the chat as `last`.
Start with `freakychat --resume` (or `-r`) to open `last` and load its saved model if available.

## Architecture

```text
FreakyChat/
├── engine/
│   ├── include/freaky_engine.h        # Clean C-ABI boundary for Rust FFI
│   └── src/
│       ├── simd_kernels.{hpp,cpp}     # AVX2+FMA+F16C int8 GEMV/GEMM, RoPE, Q8_0 KV
│       ├── gguf_loader.{hpp,cpp}      # Zero-copy mmap GGUF v2/v3 parser & tokenizer export
│       ├── transformer_engine.{hpp,cpp}# Looped (Nanbeige 2x22) & standard GGUF engine, KV edit/resize/snapshot
│       ├── basil_engine.{hpp,cpp}     # Basil-1B DuoDiT block diffusion + .fcq auto-quantizer
│       └── freaky_c_api.cpp           # C-ABI implementation, CPUID detection & kernel self-tests
├── src/
│   ├── main.rs                        # CLI (TUI, pull, list, search, inspect, bench, run)
│   ├── ffi.rs                         # Safe Rust bindings to libfreaky_engine.a
│   ├── tokenizer.rs                   # GGUF & HF tokenizers, streaming decode and chat prompts
│   ├── hf.rs                          # HuggingFace Hub search, compatibility checker & resumable pull
│   ├── session.rs                     # Token-exact KV mirror: append, reasoning cut, growth, context shift
│   ├── store.rs                       # Saved chats (atomic, owner-only files)
│   ├── context.rs                     # Initial context choice, RAM guard, <think> pruning of history
│   └── tui/
│       ├── theme.rs                   # Signal-driven TrueColor palettes & spectrum interpolation
│       ├── anim.rs                    # 60fps wordmark wave, Basil crystallization, Nanbeige loop pulse
│       ├── ui.rs                      # Minimalist 3-zone borderless layout & Hub modal
│       ├── input.rs                   # Prompt line editor with history
│       ├── worker.rs                  # Engine thread: model, KV cache, snapshots, downloads
│       └── app.rs                     # Event loop, slash commands, saved chats
├── build.rs                           # Compiles C++20 engine with OpenMP & native Zen 3 flags
└── docs/                              # Model guide and TUI screenshots
```

## License

MIT — see [LICENSE](LICENSE).
