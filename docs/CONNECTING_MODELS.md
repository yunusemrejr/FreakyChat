# Connecting models

This guide covers running existing models and adding inference support. Commands below assume the release binary is on `PATH`; otherwise use `./target/release/freakychat` from the repository root. On Ubuntu, install `build-essential` and `pkg-config`, install Rust, and run `cargo build --release`.

## Quick start: compatible models without code

```bash
freakychat bench
freakychat list
freakychat pull basil-1b
freakychat pull basil-1b-tsd
freakychat pull nanbeige-4.3-3b-q4
freakychat -m basil-1b
```

Other catalog IDs are `nanbeige-4.3-3b-q6`, `qwen2.5-1.5b-q4`, and `llama-3.2-1b-q4`. A curated ID selects the files specified in `src/hf.rs`. Models must be downloaded before loading by name.

For another Hugging Face repository:

```bash
freakychat search "qwen3 gguf"
freakychat inspect owner/repo
freakychat pull owner/repo
```

Inspection estimates RAM and selects a GGUF file, preferring suitable Q4_K_M, Q4_K_S, Q5_K_M, Q6_K, Q8_0, then Q4_0 files. It is a heuristic, not proof that the architecture, tensor layout, tokenizer or quantization is supported. The loader makes the final check. `pull` takes one target and has no file-selection flag; to use a particular GGUF, obtain it separately and pass its local path. Direct safetensors loading is implemented for Basil DuoDiT, not arbitrary architectures.

```bash
freakychat -m /path/to/model.gguf
freakychat -m /path/to/basil-dir
freakychat run /path/to/model.gguf -p "Explain CPU cache locality." --max-tokens 128
freakychat run basil-1b -p "Hello" --mode fast --loops 2 --quant q4 --temp 0.6
```

`run` accepts `-p`/`--prompt` (required), `--system` (a separate system message), `--max-tokens` (default 512), `--think` (off by default), `--quant` (default `q4`), `--mode` (default `fast`), `--loops` (default 0, model default) and `--temp` (0 is greedy). Quant, mode and loops configure Basil. `run` and `bench` accept `-t`/`--threads`; otherwise they use the detected recommended thread count. Unrecognized quant and mode strings fall back to Q4 and fast.

In the TUI, `/models`, `/m`, Ctrl+O or F2 opens the model switcher. Ctrl+T expands or collapses reasoning display; it does not change generation. `/think on`, `/think off`, or `/think toggle` controls generation; `/think show` and `/think hide` control display. `/mode fast|balanced|stepwise` changes Basil's commit strategy, `/loops 1..4` its core depth, and `/quant q4|q8|bf16` its weight mode (reload the model to apply it). `/threads N` accepts 1 through the machine's logical core count; `/temp 0..2` adjusts sampling temperature (Basil defaults to greedy decoding at 0, Nanbeige4.3 to 0.6); `/bench` queues a kernel benchmark; `/clear` resets conversation and KV cache. `/ctx` reports context, `/ctx N` resizes it, `/ctx compact` requests compaction, and `/ctx auto` toggles automatic adjustment.

Downloads default to `~/.local/share/freakychat/models/` on Linux, under `owner__repo/`; `FREAKYCHAT_MODELS_DIR` overrides the root. The actual default follows the platform local data directory, including `XDG_DATA_HOME`. Downloads use `.part` files for resumption. Basil's first Q4 or Q8 load builds `freaky_basil_q4_0.fcq` or `freaky_basil_q8_0.fcq` in the model directory; keep free disk space and write permission there. BF16 loads the safetensors directly.

## Add a curated catalog entry

The catalog only selects and describes files; it does not implement an architecture. First verify that the engine can load the model, that all named files exist upstream, and that the estimated download and peak RAM fit the intended machines.

1. Add a `CatalogEntry` in `curated_catalog()` in `src/hf.rs`. Its fields are `id`, `repo_id`, `display_name`, `format` (`ModelFormat::Gguf` or `ModelFormat::BasilDiffusion`), `quant_label`, `files`, `est_download_mb`, `est_ram_mb`, `arch_tag`, `tagline`, and `featured`. The two estimates are `u64`; `files` is `Vec<String>` and `featured` is `bool`.
2. Use a unique short ID, exact `owner/repo` and repository-relative file names. For Basil include `config.json`, `model.safetensors`, `tokenizer/tokenizer.json`, and `tokenizer/tokenizer_config.json`; for GGUF select the actual file. Set descriptive architecture and quantization labels and realistic estimates including KV and runtime overhead.
3. Check `freakychat list`, pull the ID, and load and generate with it. Curated pulls use the entry's file list directly; the general repository compatibility heuristic is not a substitute for testing the entry.

## Add a GGUF transformer architecture

Nanbeige4.3-3B illustrates a looped transformer: 22 physical blocks run twice, with 44 logical KV layers. Treat that as a model-specific reference, not a default for another architecture.

1. Inspect the GGUF metadata and tensor directory with a GGUF inspection tool or the loader in `engine/src/gguf_loader.{hpp,cpp}`. Record `general.architecture`, `<arch>.block_count`, `<arch>.num_loops`, `<arch>.skip_loop_final_norm`, `<arch>.rope.freq_base`, `<arch>.rope.dimension_count`, `<arch>.attention.head_count`, `<arch>.attention.head_count_kv`, dimensions, context limit, tensor names, shapes and quantization types. Compare them with the model's reference implementation and tokenizer. Inspect actual files; do not infer support merely from the repository name.
2. Add a `FreakyArch` value in `engine/include/freaky_engine.h` and its string mapping and RoPE layout in `parse_arch` in `engine/src/transformer_engine.cpp`. Extend `TransformerEngine::load` for any metadata and tensor differences. Its current loader expects `token_embd.weight`, `output_norm.weight`, and `blk.N.*` attention and FFN tensors, with optional tied output embeddings and optional Q/K norms and biases. Validate required tensors, dimensions and supported quant types before inference. An enum alone does not implement a new forward pass.
3. Implement and test architecture-specific attention, normalization, positional encoding and loop schedule in both decode and prefill paths. The current logical layer index is `loop_index * physical_layers + block_index`; between loops, output normalization depends on `skip_loop_final_norm`. Confirm the exact operation order against reference logits, including whether RoPE pairs adjacent elements or uses NeoX half-split layout.
4. Wire the tokenizer. `freaky_gguf_export_tokenizer_json` exports GGUF tokenizer metadata through the C ABI; Rust loads it via `FreakyTokenizer::from_gguf_json`. `compile_chat` in `src/tokenizer.rs` renders the bundled Jinja template and checks that its turn boundaries can be reused in the cache. If the template is absent or incompatible, the app reports that it is using a built-in format. An explicit `--system` requires a compatible template that preserves the system message. For ChatML, the enabled template branch can prefill `<think>\n`; disabling thinking prefills `<think>\n\n</think>\n\n`. Preserve `BuiltPrompt::prefilled_think` so the display sees an opening tag once, and pass its stop IDs to `FreakyGenParams`; the engine also checks the model EOS. `StreamDecoder` buffers incomplete UTF-8 across tokens and must be flushed at the end. Add model-specific formatting and reference-token tests where needed.
5. Size the KV cache for **logical**, not physical, layers, both K and V, KV heads, head dimension, context length and the chosen storage format. `src/context.rs` recommends a Q8_0 KV budget based on available RAM; `TransformerEngine::load` allocates per logical layer. `freaky_kv_compact` retains sink and recent tokens and rotates moved keys to their new positions. Validate long-context outputs against a reference and test compaction and resize for the new RoPE layout.
6. Run the verification commands below, compare tokenizer IDs, prompt bytes, short deterministic output or logits against a trusted implementation, then exercise multiple turns and long-context compaction. Kernel tests alone cannot establish model correctness.

## Add a native non-GGUF architecture

Basil-1B is a useful example of a separate native engine: its DuoDiT block diffusion uses 32-token blocks rather than autoregressive token-by-token decoding. Its schedule and safetensors names are model-specific.

1. Follow `BasilEngine::load` in `engine/src/basil_engine.cpp`: parse and validate `config.json`, including dimensions, loop schedule and rotary parameters, then map and validate `model.safetensors` tensor names, shapes and offsets. Implement the model's actual forward and denoising schedule in a dedicated engine (`engine/src/basil_engine.hpp` and `.cpp` are the example). Compare intermediate results and generation against a trusted reference.
2. For an on-device cache, follow `should_quantize_basil_tensor`, `build_fcq_cache`, and `load_from_fcq`. Basil quantizes eligible 2-D matrices with columns divisible by 32; embeddings and output weights use Q8_0, while selected attention, MLP and loop-write matrices use Q4_0 or Q8_0. Other tensors follow the cache conversion path. The existing loader checks cache magic, version, tensor count, offsets and, when the source exists, its file size; equal-size source changes are not detected. It writes a temporary cache before renaming it. A missing or invalid cache is rebuilt when source weights are available. BF16 bypasses FCQ. For a new engine, validate tensor metadata and use stronger source and configuration invalidation.
3. `BasilEngine::repack_weights` constructs `RepackedMatrix` data at load time with `repack_q4_0_8x` or `repack_q8_0_8x` in `engine/src/simd_kernels.cpp`. The AVX2 kernel processes eight output rows and up to four input tokens together. Repacking is a runtime representation, not a change to source safetensors. Verify numerical error and compare packed and unpacked kernels before using a new quantizer or layout.
4. Register new C++ source and `cargo:rerun-if-changed` paths in `build.rs`. Add an opaque engine interface and explicit parameters, info, errors, lifetime and callbacks to `engine/include/freaky_engine.h` and implement them in `engine/src/freaky_c_api.cpp`. Keep C and Rust layouts synchronized in `src/ffi.rs`. Basil uses `freaky_load_basil`, `freaky_generate_basil`, `FreakyGenParams`, `FreakyGenStats`, `FreakyTokenCallback`, `FreakyDiffusionCallback`, and `FreakyProgressCallback`. The diffusion callback supplies block token IDs, confidence, frozen mask, block index and two integer progress fields; returning nonzero requests cancellation. Although the ABI names these fields `step` and `committed_so_far`, the current Basil call supplies the cumulative committed slots in the block and the previously generated token count, respectively. Forward snapshots safely to the TUI rather than retaining borrowed callback pointers.
5. Extend format detection and dispatch in `src/main.rs` and `src/tui/app.rs`, plus catalog and local scanning in `src/hf.rs`. Existing path dispatch treats a directory as Basil and a file as GGUF; a different native format needs explicit detection and a matching engine branch. Load its tokenizer and prompt protocol, and connect generation, cancellation and visualization.
6. Basil loads `tokenizer/tokenizer.json`, falling back to `tokenizer.json`, with `FreakyTokenizer::from_hf_tokenizer_json`. It detects Unigram, SentencePiece/Metaspace and ByteLevel BPE from the model and decoder metadata. Test token IDs and streaming bytes against the source tokenizer, including Unicode and special tokens; add support for any unsupported decoder instead of assuming a match.
7. Expose and validate meaningful knobs. Basil supports `--mode fast|balanced|stepwise`, `--loops 1..4` (or 0 for model default), `--quant q4|q8|bf16`, and `--temp`; equivalent TUI controls are `/mode`, `/loops`, and `/quant`. Measure quality and memory alongside speed when reducing loops or quantizing.

## Troubleshooting and verification

- **Wrong but fluent output:** compare token IDs, weights, logits and layer outputs against the reference. Check RoPE interleaved versus NeoX layout, head dimensions and the loop normalization schedule. A successful load is insufficient.
- **Missing or swallowed answer:** compare the exact chat prompt and stop IDs, especially the assistant prefix and `<think>` / `</think>` boundaries. `Ctrl+T` affects visibility only; `/think` affects generation or display depending on its argument. Test streaming and completed reasoning as well as no-think mode.
- **Broken characters or token boundaries:** verify tokenizer kind, decoder sequence, byte fallback and UTF-8 buffering against the model's tokenizer. Flush `StreamDecoder` on completion.
- **Memory pressure or slow Zen 3 decode:** inspect available RAM, weight and KV sizes, reduce context with `/ctx N`, and compare `/threads N` near the physical-core count. Quantization and shorter context trade resources against quality or retained history; benchmark on the actual machine.
- **Model not found or cache cannot be built:** run `freakychat list`, check the path and the model directory's permissions and free space. For a particular local GGUF, pass the file path directly.

```bash
cargo test
cargo build --release
./target/release/freakychat bench
./target/release/freakychat bench --threads 6
./target/release/freakychat list
./target/release/freakychat run /path/to/model.gguf -p "Say hello." --max-tokens 32
./target/release/freakychat run /path/to/basil-dir -p "Say hello." --max-tokens 32 --mode stepwise --loops 4 --quant q4 --temp 0
```

Use a thread count appropriate to your machine. The model runs require local weights; evaluate their output and compare with a reference, not just the exit status.
