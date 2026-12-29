# Hope

Offline AI runtime for ordinary CPUs — constant memory over long conversations, with built-in live fact learning and zero external databases.

No GPU. No cloud API. No Python or vector database required at runtime.

## The problem

Most companies cannot send sensitive legal, medical, financial, or internal operational data to cloud AI APIs. Running open-weight models locally on employee laptops or edge hardware breaks down for two reasons:

1. **Memory grows with every message.** Standard AI models (Transformers) cache every past token in memory. A 1 GB model expands to ~1.9 GB after a short conversation and several gigabytes across long documents or concurrent sessions, forcing expensive GPUs.
2. **Deployed models cannot learn.** Teaching a local model new customer, policy, or user facts requires either stuffing prompts until context breaks, or shipping and maintaining a separate stack (embedding model, vector database, and orchestration layer).

## What Hope does

Hope is a self-contained runtime written from scratch in C (~8,200 lines, zero external dependencies) designed to run private AI like an ordinary local program:

- **Flat memory at any conversation length:** Context memory stays fixed instead of growing with every token. A 1.7B model stays at ~25 MB of conversation state whether the session is 4,000 tokens or 1,000,000 tokens.
- **Built-in live memory:** Users and applications can store and update facts at runtime directly inside the binary. Newer facts automatically override older ones without retraining, replay, or external vector databases.
- **Convert existing models instead of training from scratch:** Pretraining world knowledge from random weights costs millions. Hope's private distillation pipeline converts existing open-weight Apache-2.0 models into Hope's flat-memory format, preserving their reasoning while eliminating unbounded memory growth.

## Target deployments

- **Regulated and air-gapped enterprises:** Legal, healthcare, finance, defense, and internal corporate workstations where data must stay on-device and seats do not have discrete GPUs.
- **Embedded and OEM software:** Desktop tools, industrial devices, and field hardware that need a single small binary with predictable RAM and offline memory.

## Proof so far

All CPU benchmarks below were measured on a 2012 Intel Core i7-3770 (4 cores, no GPU). Full logs and failed experiments are published in [RESULTS.md](RESULTS.md).

**Head-to-head vs a matched Transformer on CPU** *(same C codebase, 1.46M vs 1.35M test models)*:

| Benchmark | Hope | Transformer |
| :--- | :--- | :--- |
| Speed at 65,536-token context | **2,038 tok/s** | 9.4 tok/s (217x slower) |
| Context memory at 65,536 tokens | **0.004 MB** | 320 MB (82,000x larger) |
| Live 50-fact update (no retraining) | **100% retained, +2.38% drift** | 0% retained, model collapsed |

**First end-to-end trained prototype (`Hope-50M`, trained on free cloud GPUs in 7.3 hours):**
- **49 MB total RAM**, **34.7 MB** model file, **0.024 s** cold start, **201 tok/s** on a 12-year-old CPU.
- **+0.00 MB** memory growth across a 4,000-token stream.
- **+0.024%** accuracy drift after injecting 50 new facts and revising 10 live.
- Built-in memory searches **10,000 stored facts in <1 ms** (~3.4 MB RAM) with **88–96%** retrieval accuracy on unseen entities.

## Current status and next milestone

- **What is done:** The C runtime, 4-bit/8-bit CPU acceleration, constant-memory hybrid architecture, built-in live memory, and all automated verification tests are complete and open in this repository.
- **Active milestone (`Hope-1.7B`):** A 50M prototype proves the engine works, but is too small for commercial reasoning. We are currently distilling `Qwen3-1.7B` (Apache 2.0) into a ~1 GB constant-RAM Hope model to bring full reasoning, coding, and multilingual support to standard laptops without GPUs.
- **Current limit:** CPU runtime only for now (no GPU backend yet).

## Business model (Open-Core)

- **Public runtime (`AGPL-3.0`):** This repository is open for developer adoption, research, and independent verification.
- **Commercial:** Proprietary licenses for closed-source products and OEM hardware, plus custom distilled private models built with our private conversion pipeline.

## For technical reviewers: build and verify

Requires only `gcc` or MSVC with OpenMP (no downloads or Python required for core tests).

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

Run an interactive session with a trained `.bin` checkpoint:
```bash
./bin/hope --chat path/to/model.bin
```

Detailed architecture notes, component map (`include/`, `src/`, `tests/`), and full chronological benchmark telemetry are in [RESULTS.md](RESULTS.md).

*Note: Independent project; unrelated to Google Research's 2025 Nested Learning (HOPE) paper.*
