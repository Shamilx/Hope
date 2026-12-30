# Hope

Offline AI runtime for standard CPUs — fixed 1.0 GB memory at any session length, with built-in local memory and zero external databases.

No GPU. No cloud API. No Python or vector database required at runtime.

## Why Hope

Running local AI on standard company laptops breaks down for two reasons:

- **Unbounded memory growth.** Standard Transformer runtimes cache every previous token in memory. A 1 GB 4-bit model expands past 3 GB across a long document or multi-hour session, pushing 8–16 GB employee laptops into disk swap or requiring GPUs.
- **No built-in fact updates.** Teaching a local model a new policy, contract clause, or client detail usually requires maintaining a separate embedding model, vector database, and retrieval stack.

Hope is written from scratch in pure C11 with zero external ML dependencies. Conversation state stays fixed regardless of length, and new facts or revisions are stored locally inside the engine.

## Benchmarks

All CPU numbers below were measured on a single **2012 Intel Core i7-3770** (4 cores, 0% GPU). Full chronological logs, ablations, and current limits are in [RESULTS.md](RESULTS.md).

### Memory scaling: `Hope-1.7B` vs `Qwen3-1.7B` (Ollama)

Same 1.7B model class, 4-bit quantized, measured on the same machine:

| Session length | Hope-1.7B (CPU, 0% GPU) | Qwen3-1.7B (Ollama, CPU) | Qwen3-1.7B (Ollama, CPU+GPU) |
| :--- | ---: | ---: | ---: |
| 512 tokens | **1,015 MB** | 1,164 MB | — |
| 2,048 tokens | **1,015 MB** (+0 MB) | 1,333 MB (+169 MB) | — |
| 4,096 tokens | **1,015 MB** (+0 MB) | 1,559 MB (+395 MB) | 1,828 MB |
| 8,192 tokens | **1,015 MB** (+0 MB) | 2,075 MB (+911 MB) | — |
| 16,384 tokens | **1,015 MB** (+0 MB) | **2,987 MB** (2.9× RAM) | **3,249 MB** (3.2× RAM) |

### Long context and live updates (reproducible in this repo)

Head-to-head inside the same pure-C11 codebase (`1.46M` Hope vs `1.35M` matched causal Transformer):

| Benchmark | Hope | Transformer |
| :--- | :--- | :--- |
| Speed at 65,536-token context | **2,038 tok/s** | 9.4 tok/s (217× slower) |
| Context state at 65,536 tokens | **0.004 MB** | 320 MB (82,000× larger) |
| Live 50-fact update & 10 revisions (no retraining) | **100% retained, +2.38% drift** | 0% retained (collapsed) |

### Additional runtime measurements

- **Hope-1.7B (commercial build):** 980 MB model file, 0.51 s cold load, 26–31 tok/s batched document prefill (3.5× over token-by-token), 10–13 tok/s generation on CPU (0% GPU).
- **Built-in hybrid memory (commercial build):** 10,000 stored facts searched in < 0.4 ms (5.3 MB RAM), combining exact clause/ID lookup with semantic recall, chronological updates, and 0/20 false triggers on normal chat.
- **Hope-50M (early prototype):** 34.7 MB file, 49 MB total RAM, 0.024 s load, 201 tok/s on CPU, +0.00 MB RAM growth over 4,000 tokens.

## Build and verify

Requires only `gcc` or MSVC with OpenMP. No downloads, Python, or GPU needed to compile and run the verification suite.

Linux:
```bash
bash scripts/ci_verify.sh
```

Windows (MSVC):
```bat
build.bat all
build.bat gate1
build.bat gate2
build.bat gate4
build.bat gate6a
```

Run an interactive session with a Hope `.bin` checkpoint:
```bash
./bin/hope --chat path/to/model.bin
```

## Status

- **Working:** Pure C11 zero-dependency runtime, constant-RAM `Hope-1.7B` running offline on CPU at ~1.0 GB fixed memory, batched document prefill, and sub-millisecond local memory.
- **In progress:** Converting a 4B Apache-2.0 base model for higher-accuracy document work, followed by packaged desktop deployment.
- **Current scope:** CPU-only runtime today (optional GPU support planned later).

## Licensing

- **Open Core (`AGPL-3.0`):** This repository contains the `v0.9` C11 verification runtime, constant-memory hybrid core, sparse memory modules, SIMD quantization, and automated test suites.
- **Commercial:** Proprietary licenses for closed-source products and OEM embedding, the commercial runtime (`v0.10+`), packaged offline deployments, and pre-converted models built with our private conversion pipeline.

*Note: Independent project; unrelated to Google Research's 2025 Nested Learning (HOPE) paper.*
