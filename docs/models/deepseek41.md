# DeepSeek-V4.1 (`deepseek41`) — Host Schema Validator & CPU Reference

Host-side DeepSeek-V4.1 (`general.architecture = deepseek41`) support in `src/models/deepseek/ds41/`, invoked through
the standalone bring-up tool `ds41-ref` (`tools/ds41_ref.cpp`). No GPU engine is registered yet.

## Implemented components (Jalon 0)

- **Config & schema validation** (`ds41_config.hpp` / `ds41_config.cpp`): parses `deepseek41.*` GGUF metadata, verifies
  all required tensor names and shapes (including 2-D/3-D `attn_output_a.weight` and combined-table `ple.layers` Engram
  metadata), and rejects unsupported Engram dialects explicitly.
- **Engram hashing & positioned row I/O** (`ds41_engram.hpp` / `ds41_engram.cpp`): stateless `uint64_t` rolling XOR
  n-gram hash and cross-platform lazy row reader (`os::ReadFile`) for `per_layer_token_embd.weight` and
  `token_embd.weight` (never loads the 111 GB Engram table into RAM).
- **CPU reference forward** (`ds41_cpu_ref.hpp` / `ds41_cpu_ref.cpp`): FP32 host forward using shared `src/experts/moe.cpp`
  (`SqrtSoftplus` routing), 4-stream Sinkhorn mHC with lagged `pre`, sliding-window ring buffer + compressed shared KV
  (`ratio` 0/1/2), 2-stage sparse indexer with candidate block selection, grouped Output LoRA, and optional DeepSeek/Maya
  FP8/FP4 activation rounding (`--act-quant ref|fp32`).
- **Core GGUF & tokenizer extensions**: `GGML_MXFP4` (39), `GGML_F8_E4M3` (43), `GGML_MXFP8_BLK` (67 / Unsloth 43),
  exact 64-bit integer metadata arrays, shard-preserving `gguf_expert_slice`, and the `joyai-llm` / `deepseek3`
  pre-tokenizer in `src/core/tokenizer.cpp`.

## Usage

```bash
ds41-ref --model <path-to-shard-00001-of-0000N.gguf> --schema-only
ds41-ref --model <path-to-shard-00001-of-0000N.gguf> --ids 0,671,6102 --act-quant ref --dump-logits out.f32
```

Unit tests run via `ctest -R ds41-ref`.
