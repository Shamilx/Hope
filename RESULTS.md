# Hope (`hope_core`) — Verified Telemetry Ledger

All gates are recorded here chronologically by git commit. No threshold may be weakened; every root cause and trade-off is logged transparently.

## Baseline Reference (`rtrl_pille1_v2`)

- **Test 0 (grad check, 268 params, 10 steps):** `max_abs_err = 1.157e-07`, `max_rel_err = 8.68e-06` -> PASS
- **Test 1 (delayed recall):** `delay=30`: `99.50%` (109 steps, 0.755s), `delay=40`: `91.50%`, `delay=100`: `17.50%`
- **Test 2 (24-line Python+English):** `97.49%` acc (`ppl=1.034`), 4/4 completions, `3,616.9 tok/s`, `6.98 MB RAM` -> PASS

---

## Gate Status Summary (v0.1 — ALL 3 GATES PASS)

| Gate | Target | Status | Key Verified Metrics |
|------|--------|--------|----------------------|
| Gate 1 | `tests/gate1_rtrl.c` | **PASS** | G1-A.1 `2.191e-10` / `7.215e-06`; G1-A.2 `3.499e-08`; G1-B `d30=100%`, `d40=100%`, `d100=100%` (5/5 seeds, `1.015s`, `6.45 MB` RAM) |
| Gate 2 | `tests/gate2_pkm.c` | **PASS** | G2-A `penguin`/`birds`/`pluto` PASS; G2-B `800/800 (100%)` retained & `200/200 (100%)` revised; G2-C `78,843.8 q/s`, `18.81 MB` RAM, `0` NaNs |
| Gate 3 | `bin/hope` (`src/main.c`) | **PASS** | G3-A `unified_ppl=1.881`, `core_ppl=1.861`, `0` NaNs; G3-C `40/40 (100%)` retained, `10/10 (100%)` revised, `+0.699%` drift; G3-D `3,039.1 tok/s`, `148.32 MB` RAM, bit-exact reload |

---

## Chronological Run Log (MSVC 19.44.35228 x64, `/std:c11 /O2 /openmp /W3`)

### Gate 1 Progression
- **Initial (`ec530c2`):** G1-A PASS (`2.191e-10`, `3.499e-08`), G1-B FAIL on `delay=100` (`6.5%` with `b_w in [-pi, pi]` -> `74.0%` with narrow `b_w` -> `52.0%` with `wd=1e-2`).
- **Root-cause ablation:** `no_dist_u` achieved `100.0%` (`|z|=0.28`) while normal eval had `|z_slow|=2.676` with `||E[z_slow]||=2.625` (96.2% coherent DC drift). Hard one-hot cross-entropy saturated loss to `0.00000` by step ~100 before delay invariance formed.
- **Final Gate 1 PASS:** Added standard label smoothing (`0.05`) -> finite target margin forced `dz/d(delay) -> 0`:
  - `delay=30`: **100.00% (200/200)** | `delay=40`: **100.00% (200/200)** | `delay=100`: **100.00% (200/200)** (`steps=350`, `1.015s`, `kl_loss=0.00021`, `6.45 MB` RAM).
  - Multi-seed verification (5/5 seeds: `20260101, 1001, 2002, 3003, 4004`): **100.0%** on `d30/d40/d100` across all 5 seeds; `delay=200` (5x OOD) reached `48.0% – 85.0%`.

### Gate 2 Progression
- **Run 1 (raw `lr * w`):** G2-A PASS (`birds 0.81–0.87`), G2-B `800/800` + `200/200`, G2-C `58,717.7 q/s`, `19.01 MB` RAM -> PASS.
- **Final Gate 2 PASS (NLMS `1/sum(w^2)` normalization):**
  - G2-A: `penguin` (`fly=0.0560, not_fly=0.9440, wings=0.9440`), `birds` (`0.9177` all 4), `pluto` (`planet=0.0673, dwarf=0.9327`) -> PASS.
  - G2-B: Retained **800/800 (100.00%)**, Revised **200/200 (100.00%)** -> PASS.
  - G2-C: **78,843.8 queries/sec** (`0.634s` for 50,000 queries), Peak RAM **18.81 MB**, `nans=0` -> PASS.

### Gate 3 Progression (`bin/hope`)
- **Run 1 (9-template 481 KB corpus, raw `h_top` PKM, unscaled live Core AdamW):**
  - G3-A PASS (`1.720` / `1.719`), G3-D speed PASS (`2,238 tok/s`), RAM FAIL (`247.3 MB` due to holding two 100MB banks during reload check), G3-C FAIL (`0/40`, `0/10`, `+1431%` val drift from 300 full-sized AdamW steps on Core).
- **Run 2 (renamed `hope`, proportional live Core step `seq_len/1024`, free-before-reload):**
  - `val_ppl_drift` fixed (`-0.043%`), RAM fixed (`148.69 MB`), speed `3,119 tok/s`, G3-C still `0/40` due to `Layer 1` entity collapse (`cos=0.72`) and Core `+12` logit wall.
- **Run 3 (upgraded 26-pattern 383 KB corpus, `Layer 0` slow-channel PKM, NLMS, Core `7.0*tanh(y/7)` soft-cap):**
  - G3-A PASS (`1.937` / `1.936`), G3-C jumped to `32/40 (80%)` retained & `10/10 (100%)` revised (`+0.297%` drift). Audit showed remaining 8 misses were rhyming entities (`Willow`/`Yarrow`, `Nebula`/`Nimbus`) colliding in Rows 242 & 136 from representation-cone anisotropy.
- **Final Gate 3 PASS (Random Fourier Feature PKM `alpha=2.5`, NLMS, Core soft-cap `7.0`, `ls=0.04`):**
  - Corpus: `383,116` train bytes (`215,607` toks) | `42,976` val bytes (`24,314` toks) | `0` duplicate lines | `BPE V=384` | `1.777` chars/tok.
  - Pretraining: `2` epochs | `2,217.4` train tok/s | `159.32s` | `0` NaNs.
  - G3-A: `unified_val_ppl = 1.881` (`81.77%`) | `core_only_val_ppl = 1.861` (`82.21%`) -> **PASS**.
  - G3-C: Retained **40/40 (100.00%)** | Revised **10/10 (100.00%)** | `val_ppl` `1.8809 -> 1.8941` (Drift **`+0.699%`**) -> **PASS**.
  - G3-D: Bit-exact reload (`hope.bin`) **PASS** | Pure-CPU inference **3,039.1 tok/s (`0.329 ms/tok`)** | Peak RAM **148.32 MB** -> **PASS**.

---

## Milestone 2 (v0.2) — SSE2 SIMD, Grouped RTRL, BPE v2 & Head-to-Head vs Transformer

### SSE2 SIMD & Grouped Exact Forward RTRL Verification
- **Gate 1 (`tests/gate1_rtrl.c`):** G1-A.1 `2.191e-10` / `7.215e-06`, G1-A.2 `4.205e-08`, G1-A.3 Grouped RTRL (`n_groups=2`, `672` params) `param_err=2.159e-04`, `dx_err=4.081e-05` -> **PASS**. G1-B `delay=30/40/100` = **100% / 100% / 100%** in `0.896s` (`6.68 MB` RAM) -> **PASS**.
- **Gate 2 (`tests/gate2_pkm.c`):** Bit-identical accuracy (`800/800`, `200/200`), CPU speed jumped `78,844 -> 146,177.6 queries/sec` (`0.342s` for 50K queries, `18.81 MB` RAM) -> **PASS**.
- **BPE v2 (`src/bpe.c`, whitespace-prefix pre-tokenizer, `V=1,024`):** Trained on `2.47 MB` real English + Python in `2.16s`, encoded in `0.111s` (`2.50` chars/tok), bit-exact lossless roundtrip on `275 KB` real val -> **PASS**.

### Head-to-Head Benchmark: `Hope` (`L=4`, ZERO BPTT) vs Matched Causal `Transformer` (`L=4`, RoPE, FULL BPTT)
- **Dataset:** `2.47 MB` train / `275 KB` unseen val (`0` overlapping chunks) from 6 Project Gutenberg books + Python 3.13 standard library.
- **Transformer Baseline Verification:** BPTT finite-diff grad check across 24 random params: `max_err = 3.144e-04` -> **PASS** (verified non-strawman baseline).

| Duel | Metric | **HOPE (`L=4`, 1.46M Core + 65K PKM, ZERO BPTT)** | **Transformer (`L=4`, 1.35M, RoPE, FULL BPTT)** |
|------|--------|---------------------------------------------------|------------------------------------------------|
| **Duel 1 (120s CPU LM)** | Tokens trained / Speed | `120,832` toks (`1,002 tok/s`) | `467,968` toks (`3,890 tok/s`) |
| **Duel 1 (120s CPU LM)** | Unseen Real Val PPL / Acc | `160.46` core / `166.52` unified (`10.44%`) | **`47.06` (`21.75%`)** |
| **Duel 2 (Live 50+10, 0 replay)** | Retained 40 / Revised 10 | **40/40 (100%) / 10/10 (100%)** | `0/40 (0%)` / `0/10 (0%)` (safe & aggr) |
| **Duel 2 (Live 50+10, 0 replay)** | Unseen Val PPL Drift | **`+2.38%`** (`166.5 -> 170.5`) | `+68.27%` (safe `1e-4`) / **`+19,677%`** (aggr `2e-3`) |
| **Duel 3 (Long Context CPU)** | `ctx = 512` tok/s & RAM | **2,764 tok/s** (`0.0039 MB`) | `1,205 tok/s` (`2.50 MB`) — **2.29x** |
| **Duel 3 (Long Context CPU)** | `ctx = 4,096` tok/s & RAM | **2,610 tok/s** (`0.0039 MB`) | `148 tok/s` (`20.00 MB`) — **17.60x** |
| **Duel 3 (Long Context CPU)** | `ctx = 16,384` tok/s & RAM | **2,734 tok/s** (`0.0039 MB`) | `40 tok/s` (`80.00 MB`) — **68.31x** |
| **Duel 3 (Long Context CPU)** | `ctx = 65,536` tok/s & RAM | **2,038 tok/s** (`0.0039 MB`) | `9.4 tok/s` (`320.00 MB`) — **217.45x** |

- **Diagnosis:** Hope won continual learning (`100%/100%` vs `0%/0%` + `+19,677%` collapse) and long-context efficiency (**217x faster**, **82,000x less context RAM** at 65K tokens). Transformer won Duel 1 PPL (`47.1` vs `160.5`) because (a) Hope's CPU training loop ran `3.9x` slower (64 OpenMP barriers/batch + 268 MB PKM cache thrashing during pretraining) so it saw 4x fewer steps, and (b) `L=4` spatial-only cross-layer credit needed to be audited vs full RG-LRU training on GPU. Next step: offload real-data training to Tesla T4 GPU and close the Duel 1 fluency gap.

---

## Milestone 2B (v0.2 Real-Language `Hope` 5.85M Trained on Tesla T4, Verified in Pure C11 CPU)

- **Trainer:** Fused CUDA C RG-LRU kernel on Tesla T4 (15 GB VRAM), **0% Transformer / 0% Attention**. *(Note: GPU pretraining used 256-token BPTT on the Hope RG-LRU core; all runtime inference and live `!learn` edits run 100% BPTT-free in pure C11 on CPU.)*
- **Dataset:** 23,208 real modern English stories (TinyStories V2) + 1,377 real Python 3 stdlib blocks (`18.47 MB` train / `0.97 MB` unseen val, `0` overlapping docs).
- **BPE v2 C11 (`V=2,048`):** `5,349,658` train tokens (`3.45` chars/tok), `279,511` val tokens, trained + encoded in `4.01s`.
- **Architecture:** `Hope L=4, D=256, H=256, D_ff=512, n_groups=4, V=2,048` (`5,845,760` Core params = `23.38 MB`) + `65,536`-slot RFF-NLMS PKM.
- **Bit-Exact CUDA <-> Pure-C11 `HOPECOR3` Parity Check:** `max_abs_err = 1.073e-06` -> **PASS**.
- **Training (`2,500` steps, `30.7M` real tokens, `654.6s` on T4, `~47K–70K tok/s`):**
  - Unseen real val PPL: `2109.19 -> 17.64 -> 10.78 -> 9.07 -> 7.80 -> 7.06` (`54.91%` top-1 acc on full 256-token chunks).
- **Pure-C11 Linux GCC 13.3.0 CPU Verification (`hope_real.bin`):**
  - Unseen real stream `val_ppl` (12K tokens): **6.571** (`57.30%` top-1 acc), fluent multi-sentence real English story generation (`"Once upon a time, there was a little girl named Lily who loved to play with her toys. One day, she found a magic wand that she could make things shrink..."`).
  - **Live Zero-Replay 50-Fact Injection + 10-Fact Revision (ZERO switches, ZERO replay):**
    - Retained 40 untouched facts: **40/40 (100.0%)**
    - Revised 10 updated facts: **9/10 (90.0%)**
    - Unseen real `val_ppl`: `6.571 -> 6.577` (**Drift = `+0.085%`**!)
  - **Pure-CPU Single-Thread Speed:** **495.4 tok/s (`2.02 ms/tok`)** | Peak RAM: **609.6 MB** | `hope_real.bin.gz`: **24 MB**.
- **Known Limitations:**
  - English story fluency is already coherent; Python quality is still weak because Python was only 8% of the mix (vs 92% TinyStories).
  - Uncompressed `hope_real.bin` is `535 MB` mostly due to empty zero PKM slots — next engineering upgrade should store PKM sparsely on disk (~`24 MB` uncompressed) and test 100% BPTT-free forward RTRL on T4 (`--no-bptt`) to measure the exact `L=4` RTRL vs BPTT gap on real language.

---

## v0.3.2 — Sparse `HOPECOR4`, Dynamic Sparse PKM & 100% BPTT-Free `L=4` Proof on Tesla T4 (`35dc0af`, `40aa2c7`)

### 1. Sparse Checkpoint (`HOPECOR4`) & Dynamic Sparse `PkmMemory` Pool (`src/pkm.c`, `src/model.c`)
- Replaced dense `V_bank[65536 * V]` upfront allocation with on-demand sparse row pool (`slot_to_row[65536]` + dynamic `V_pool`).
- **Disk size (`5.85M V=2048`):** `560+ MB` -> **`23.78 MB`** (`23.6x` smaller, bit-exact reload `max_diff = 0.000e+00`, `V_bank sum diff = 0.000e+00`).
- **Gate 2 RAM & Speed (`tests/gate2_pkm.c`):** Peak RAM `18.78 MB -> 4.27 MB` (`4.4x` lower), `122,549.3 queries/sec`, bit-exact `chk = 22.02`, `800/800 (100%)` retained & `200/200 (100%)` revised -> **PASS**.
- **Idle PKM RAM at `V=4,096`:** `1,073.7 MB -> 0.3 MB` (`3,500x` lower; `O(1)` skip on untouched slots).
- **Linux GCC 13.3 `-Wall -Wextra -Wshadow -Werror` CI (`scripts/ci_verify.sh`):** **PASS** (Gate 1 + Gate 2, 0 warnings).

### 2. Scientific Proof: 100% BPTT-Free Forward RTRL (`--no-bptt`) vs BPTT at `L=4` (`5.85M`, Tesla T4)
Controlled 3-way run on identical `TinyStories V2 + Python stdlib` split (`5.35M` train / `280K` val tokens, `0` overlap, `L=4, D=256, H=256, D_ff=512, G=4, V=2,048`, `5,845,760` Core params, `1,000` steps = `12.3M` tokens each):
- **Pre-Flight Exact Gradient Parity (CUDA `--no-bptt` vs Pure-C11 `src/rtrl.c`, ALL `5,845,760` params):**
  - Forward logits parity: **`1.073e-06`** -> **PASS**
  - Backward RTRL grad parity: `E = 2.887e-08`, `L0 = 3.12e-08`, `L1 = 2.19e-08`, `L2 = 1.96e-08`, `L3 = 1.53e-07` -> **PASS**

| Run (all `23.78 MB` sparse `HOPECOR4`, `0` NaNs) | Unseen `val_ppl` | Unseen `val_acc` | Notes |
|---|---:|---:|---|
| **3A: 100% BPTT-Free Forward RTRL (`--no-bptt`)** | **8.838** | **50.76%** | ZERO BPTT, ZERO trace VRAM; fluent multi-sentence English |
| **3B: 100% BPTT-Free RTRL + Local Aux Heads** | **8.709** | **50.83%** | Training-only local layer heads (`w=0.25`, 0% BPTT), `-0.129` PPL |
| **3C: Exact 256-Step BPTT Control + FP16 AMP** | **7.832** | **52.81%** | Full BPTT reference (`~2.0%` acc / `~11%` PPL ahead at `L=4`) |

- **Verbatim Pure-C11 generation (`3A`, 100% BPTT-free):**
  `"Once upon a time, there was a little" -> " girl named Lily. She loved to play with her toys and make new friends. One day, she found a big, red ball. She was very happy. Lily wanted to"`

### 3. Paraphrase Memory & Dataset Limitations Audit
- **Band A RFF PKM paraphrase boundary measured honestly:** Exact phrasing recall is `100% (50/50)`, while completely reworded phrasing (`"Fact: Zephyr is"` -> `"What is Zephyr ->"`) dropped to **`8% (4/50)`**. Band A is a sharp exact/near-exact episodic memory, NOT free-form paraphrase memory.
- **Rejected overfitted toy solution:** Deliberately rejected a naive rare-word cue-buffer hack that would have aced a 1-attribute toy test while colliding on multi-attribute entities (`Zephyr color` vs `Zephyr city`) and misfiring during normal chat. Real paraphrase memory must fuse entity identity + Core semantic intent on a real pretrained Core (Phase 5 -> post-Phase 5 multi-attribute test).
- **Dataset honesty:** TinyStories `val_ppl = 6.57–8.84` reflects simple children's story grammar; Phase 5 scales to balanced real Q&A (`Dolly-15k + Alpaca`), prose, and Python code (`V=4,096`).

---

## v0.5 — 18.66M Talking `Hope` Assistant (`L=6, D=384, H=384, D_ff=768, G=6, V=4,096`, 0% Transformer)

### 1. Training on Tesla T4 (FP16 AMP)
- **Dataset (`0` train/val document overlap verified):**
  - Sources: TinyStories V2 (`20,552` docs) + Databricks Dolly-15k (`11,812` Q&A) + Stanford Alpaca (`48,424` Q&A) + Python 3 stdlib (`2,684` code blocks).
  - Stage 1 Pretrain: `40.25 MB` train (`11,522,405` BPE `V=4,096` tokens, `3.49 ch/tok`) / `2.14 MB` val (`613,442` tokens).
  - Stage 2 Chat/Code SFT: `23.91 MB` train (`6,926,749` tokens) / `1.25 MB` val (`357,241` tokens).
- **Pre-Flight Parity (CUDA FP16 AMP vs Pure-C11 `HOPECOR4`):** `1.069e-06` (Stage 1) / `1.082e-05` (Stage 2) -> **PASS**.
- **Stage 1 Pretrain (`3,000` steps = `36.86M` tokens, `589s`, `62,562 tok/s`):**
  - Unseen mixed `val_ppl = 13.13` (**`47.65%` top-1 acc**).
- **Stage 2 Chat & Code SFT (`--resume`, `1,000` steps = `12.29M` tokens, `202s`, `60,691 tok/s`):**
  - Unseen SFT `val_ppl = 19.30` (**`43.62%` top-1 acc**).
- **Artifact:** Sparse `HOPECOR4` `hope_assistant.bin` = **`75.20 MB`** on disk (SHA256 bit-exact download verified).

### 2. Local Windows Pure-C11 CPU Verification (`0%` GPU, `0%` Transformer, `0` external ML deps)
- **Load & Idle RAM:** Loaded `hope_assistant.bin` in `0.647s` | **`75.36 MB` RAM** (`PKM_rows = 0`, down from `1,150 MB` dense!).
- **Pure-CPU Inference Speed (`OMP_NUM_THREADS=4`):**
  - Short (`200` tokens): **`162.6 tok/s`** (`6.15 ms/tok`)
  - Continuous stream (`+2,000` tokens): **`157.9 tok/s`** (`6.33 ms/tok`, constant `O(1)` context memory)
- **Unseen Real SFT Val & Live Zero-Replay Belief Revision (`50` novel facts -> `10` revisions, ZERO replay, ZERO switches):**
  - Unseen `val_ppl` BEFORE edits: **`18.055`** (`45.17%` acc, `0` NaNs)
  - **Exact Retained (40):** **`97.5%` (`39/40`)**
  - **Exact Revised (10):** **`100.0%` (`10/10`)**
  - **Unseen Paraphrase (40, honest Band A baseline):** **`0.0%` (`0/40`)**
  - Unseen `val_ppl` AFTER edits: **`18.078`** (**`drift = +0.127%`**, `0` NaNs, `2,714 / 65,536` PKM rows allocated).
  - Peak RAM with full Core AdamW optimizer + gradients + live PKM: `360.23 MB` (inference-only: `75.36 MB`).
- **Verbatim Pure-C11 Generations (Greedy `temp=0.0`, unedited):**
  - `User: What is the capital of France?\nAssistant:` -> `" The capital of France is Paris."`
  - `User: Give three tips for staying healthy.\nAssistant:` -> `" 1. Eat a balanced diet: Get plenty of fruits and vegetables, lean proteins, and healthy fats.\n2. Exercise regularly.\n3. Get enough sleep."` (repeats items 4-5 at greedy `temp=0.0`).
  - `Once upon a time, there was a brave little` -> `" girl named Lisa who lived in a small village in the jungle. She was a brave and kind girl who lived in the jungle, and she was always looking for adventure. One day, Lisa decided to take a walk in the woods..."`
- **Honest Limits Recorded (Next Engineering Frontier):**
  1. At `18.66M` trained for 16 min (`49M` tokens), reasoning/coding logic (`fibonacci`, `reverse_list`, scientific explanations) is still weak and greedy decoding loops on longer answers.
  2. Band A RFF PKM achieves `97.5% / 100%` exact live belief revision with `+0.127%` drift, but `0%` on completely reworded paraphrase queries — real multi-attribute paraphrase memory (`Entity + Core Intent`) remains the #1 open research problem.
  3. Next training efficiency upgrades identified: Blelloch parallel prefix scan in CUDA (`O(log T)`), weight-tied output head `E^T` (`-34%` params & FLOPs), Chunked Cross-Entropy, and Muon/8-bit optimizer for low-VRAM GPUs.

---

## v0.6.0 (Phase 6A) — Core Architecture v2, Sparse-Row PKM & Gate-Safe SSE2 `Q8_0` (`tests/gate_v06a.c`)

All Phase 6A exit gates passed on the first run (`0` warnings across all 5 MSVC targets):
- **Sparse-Row Pathway A PKM (`src/pkm.c`, top-32 `(tok_id, val)` per slot, `196 B/slot`):**
  - Gate 2 PASS (`112,482 q/s`, bit-exact `chk = 22.02`, `800/800` & `200/200`, `6.19 MB` RAM).
  - `V = 16,384` stress test (`500` facts + `100` revisions, `0.80s`): **`400/400 (100.0%)`** retained, **`100/100 (100.0%)`** revised, **`4.98 MB` Peak RAM** (`3,901` active rows vs `256 MB+` dense).
- **Core v2 (`Conv1D k=4` + Weight-Tied `E^T` + `final_rms` + Heap `BpeTokenizer` `V <= 32,768` + `HOPECOR6`):**
  - Exact finite-difference gradient check (`6A-1`, `L=2, G=2, conv_k=4, tie_embeddings=true`): `E = 3.86e-04`, `final_rms = 8.77e-05`, `L = 3.35e-04` -> **PASS**.
  - `HOPECOR6` FP32 & `Q8_0` roundtrip: **`0.0e+00` / `0.0e+00`** -> **PASS**.
- **Gate-Safe Pure-SSE2 `Q8_0` Quantization (`src/quant.c` — bulk `SwiGLU + E` INT8, RG-LRU gates/Conv1D/RMSNorm/biases strictly FP32):**
  - **`6A-2` Gate 1 (`delay=100`, 2.5x OOD) under `Q8_0`:** `d30 = 100.0%`, `d40 = 100.0%`, **`d100 = 100.0%`** -> **PASS** (zero exponential gate decay damage!).
  - **`6A-3` Real `18.66M hope_assistant.bin` (`HOPECOR4 -> HOPECOR6 Q8_0`):**
    - Disk size: `75.20 MB -> 21.63 MB` (**`3.48x` smaller**).
    - Unseen SFT PPL (`1,200` toks): `FP32 = 11.752` (`123.0 tok/s`) vs **`Q8_0 = 11.722` (`212.6 tok/s`)** — **`delta = -0.0294`**, **`1.73x` CPU speedup** on pure SSE2!
    - Live zero-replay `50 + 10` edits in `Q8_0` (`16.47s`, `4.4x` faster): **`38/40 (95.0%)`** retained, **`10/10 (100.0%)`** revised, **`0.52 MB`** PKM RAM for `2,675` rows (down from `43.8 MB` dense!).
- **Clean Sampling (`hope_generate_ex`):** Added `top-p`, repetition penalty, `--q8` mode, and `\n` escape in `--chat !learn`.
- **Hardened Phase 6A Audit (`4-row blocked SSE2 Q8_0`, `for_q8_load`, strict `tests/gate_v06a.c`):**
  - Pre-widened `int16_t` activation quantization + 4-row blocked SSE2 matvec (`q8_matvec_i16`) boosted `18.66M Q8_0` CPU speed to **`287.5–321.8 tok/s`** (`1.83x–2.01x` over FP32 depending on host load).
  - Hardened finite-difference checks: `T=5` multi-step RTRL + Conv1D `k=4` double-FD **`1.66e-07 (< 1e-4)` -> PASS**; `t=4` all-4-taps Conv1D (`|g_tap1..3|=1.33e-01`) + Weight-Tied `E^T` spatial **`<= 7.48e-05 (< 1e-4)` -> PASS**.
  - `V=16,384` Sparse-Row PKM (`500+100`) integrated inside `gate_v06a.c`: **`400/400 (100%)`**, **`100/100 (100%)`**, **`0.76 MB < 10 MB`** -> **PASS**.
  - Fixed `hope_model_load` (`for_q8_load`) to skip allocating temporary FP32 buffers when loading `Q8_0`, cutting `Hope-50M Q8_0` loaded RAM from `195.0 MB` -> **`57.63 MB`**.

---

## v0.6.5 — `Hope-50M` Trained on Free Kaggle `2× Tesla T4` (`L=10, D=512, H=512, D_ff=1344, G=8, V=16,384`, 0% Transformer)

### 1. Coalesced CUDA Blelloch Scan Trainer v2
- Replaced uncoalesced `stride=H` CUDA scan with `[B, H, T]` stride-1 coalesced Blelloch `O(log T)` parallel prefix scan (**parity vs serial reference = `4.768e-07` -> PASS**), fused 5 RG-LRU grouped projections into 1 `torch.bmm`, added `--direct-ce`, 2D-only `Muon`, `--shard-dir` (`np.memmap`), and `torchrun` `2× T4` DDP.
- Bit-exact `50M` CUDA <-> Pure-C11 `HOPECOR6` forward parity: **`4.351e-06` – `5.871e-06`** -> **PASS**.

### 2. Overnight `2× T4` Training (`7.28 hours`, `$0.00` compute)
- **Corpus (`overlap=0` verified):** `926.0 MB` (`420 MB Cosmopedia-v2 + 278 MB FineWeb-Edu + 220 MB SmolTalk + 23.4 MB Python`) -> `219,588,889` unique `V=16,384` BPE tokens (`4.22 ch/tok`), frozen `hope_bpe_16k.bin` (`64.5 KB`).
- **Stage 1 Pretrain (`6.20h`, `828.6M` toks, `37,119 tok/s`, `0` spikes):** Unseen `val_ppl = 17.06` (`44.58%` top-1 acc on `V=16,384`).
- **Stage 2 Chat & Python SFT (`55m`, `117.9M` toks, `0` spikes):** Unseen `val_ppl = 6.99` (`~58%` acc).
- **Artifacts:** `hope_50m_fp32.bin` (`199.85 MB`) & `hope_50m_q8.bin` (`55.95 MB`, SHA256 `01610449...`).

### 3. Hard Benchmark Suite & Local Windows Pure-C11 CPU Audit (`hope_50m_q8.bin`, `0%` GPU)
- **Public Benchmarks (`scripts/eval_bench.py`, `55.95 MB Q8_0`):**
  - `PIQA` (100-item): **`61.0%`** (`61/100`; rose to `64.0%` after Phase 7 SFT)
  - `HumanEval-20` (real sandboxed Python unit tests): **`40.0%` (`8/20`)** (up from `0%` in v0.5)
  - `ARC-Easy` (100-item): **`37.0%`** (`37/100`, up from `26%`)
  - `HellaSwag` (100-item): **`33.0%`** (`33/100`, up from `27%`)
- **Local Windows CPU (`OMP_NUM_THREADS=4`, `0%` GPU):**
  - Cold load: **`0.03s`** at **`57.63 MB` RAM**.
  - `O(1)` 4,000-token continuous stream: **`177.0 -> 169.3 -> 166.5 tok/s`**, Peak RAM **`68.91 MB -> 68.91 MB -> 68.91 MB` (`+0.00 MB` growth!)**.
  - Unseen `data/v06_sft_val.txt` (`2,000` toks): `PPL = 4.723` (`64.43%` acc, `0` NaNs); after live `50+10` Pathway A PKM edits: `Ret = 30/40 (75.0%)`, `Rev = 9/10 (90.0%)`, `PKM = 0.46 MB`, `Val AFTER = 4.725` (**`+0.024%` drift**).
- **17-Prompt Qualitative Audit:**
  - *Works:* Greetings (`Hi`, `How are you?`), simple Python (`reverse_list`, `is_even`), common facts (`Paris`, basic `photosynthesis`).
  - *Still weak at 50M / 946M tokens:* Rare world facts (`capital of Azerbaijan`, `capital of Japan`, `planets`, `Romeo & Juliet` hallucinate), multi-step arithmetic (`15+27`, word problems = `0/3`), and unassisted multi-turn recall.

---

## v0.7-alpha (Phase 7) — Native Zero-Dependency Semantic Episodic Memory (`src/hippocampus.c`, `tests/gate4_semantic.c`)

- **Architecture (`HopeHippocampus`, `HOPECOR6 flags | 2U`):** Built-in `[64 × 3*D]` contrastive key head tapping `[mean(E); mean(h_mid); last(h_mid)]` + exact SSE2 INT8 cosine scan over up to `50,000` episodes + dual-mode chronological revision (`cos >= 0.88` overwrite; `< 0.88` append ascending `[t_old, t_new]`). Zero external embedder, zero Vector DB.
- **Also fixed (`src/model.c` & `src/main.c`):** Natural `--chat` default (no `!ask` prefix needed, live token streaming, `\nUser:` & `\nMemory:` stop), fixed `rep_penalty` bug that previously penalized prompt/Memory tokens (`1.15^k`), and recurrent-optimal prompt order (`User:\nMemory:\nAssistant:`).
- **Verified Results (`hope_50m_v07_q8.bin`, `56.34 MB`, SHA256 `6189ee3c...`, Linux GCC 13 `-Werror` & Windows MSVC):**
  - `Phase 7 Key Parity` (GPU vs Pure-C11 `hope_encode_hippo_key`): **`3.986e-07`** -> **PASS**.
  - `[U1 10K Exact SSE2 Cosine Store]`: **`200/200 (100.0%)`**, `max_cos_err = 0.0017`, **`0.082 ms/query`**, **`1.52 MB` RAM** -> **PASS**.
  - `[U2 Dual-Mode Chronological Revision]`: `ov=(0,1,0)`, `eps=2`, `matches=2`, `ts=(2<3)` -> **PASS**.
  - `[U3 HOPECOR6 Hippocampus Save/Load Roundtrip]`: `W_diff = 0.0e+00`, `episodes_exact = 1` -> **PASS**.
  - `[G4-A Paraphrase Transfer]`: Live `!learn "Your name is Hope..."` -> `Q: "What is your name?"` -> **`A: " My name is Hope."`** -> **PASS**.
  - `[G4-D Non-Interference]`: `false_triggers = 0/20`, `val_ppl = 7.065 -> 7.065` (**`drift = +0.000%`**) -> **PASS**.
  - **Unseen `25×2` Multi-Attribute Retrieval Top-1 (Stage 7A):** **`88–96%` color / `88–100%` city** (`recall_thresh = 0.44–0.49`, `Hard-Neg FPR = 1.15%`).
  - **Honest Failure (`G4-B` / `G4-C` FAIL):** Despite `9/10` exact #1 retrieval on unseen Gate-4 entities, `50M` pure diagonal RG-LRU end-to-end copying peaked at `G4-B: 20% color / 0% city` (`v3`) and `G4-C: 40% rev (60% = 3/5 moved-city)` (`v4`). Diagnostic proved classic diagonal state superposition on unseen multi-subword proper nouns (`amber -> amethyst`, `crimson -> criminality`, `Oslo -> Osaka`, `Zephyr+Baku -> Zaku`).
  - **Next Engineering Step (`v1.0`):** Replace `50M` from-scratch core with **MOHAWK cross-architecture distillation** (`SmolLM2-135M / 360M` Apache 2.0 -> decoupled Griffin-style `0%` Attention `RG-LRU + SwiGLU` + optional `O(1)` local sliding window for exact copying + Phase 7 Hippocampus).

---

## v0.8.5 / v0.8.6 — Gate-Safe `Q4_0` SIMD (`SSE2`/`AVX2`/`NEON`) & Adversarial Audit (`2ea0591`, `7fc46f5`)

- **Gate-Safe 4-Bit Quantization (`src/quant.c`):** 18-byte `Q4_0` blocks (4.5 bits/weight, FP16 block scale + split-half nibble packing + `sum8` zero-offset trick), with native `SSE2`, `AVX2`, `ARM NEON`, and scalar paths; RG-LRU / Delta-Rule gates, norms, and Conv1D remain strictly FP32.
- **SIMD vs Scalar Parity (`tests/gate_v06a.c` `6A-5a`):** `max_abs = 0.00e+00 (< 1e-5)`, FP16 edge-case suite (subnormal, +/-0, Inf, NaN) PASS, Gate 1 `delay=100` under `Q4_0` = **`100.0%`** -> **PASS**.
- **`Hope-50M Q4_0` on Local 2012 Intel i7-3770 CPU (`OMP=8T`, no AVX2, no GPU):**
  - Checkpoint size: `55.95 MB (Q8_0)` -> **`34.72 MB (Q4_0)`** (`1.61x` smaller; `5.76x` smaller than FP32).
  - Cold load: **`0.024s`** | Peak RSS: **`49.12 MB`**.
  - Decode speed (`./bin/hope --bench`): **`201.45 tok/s` (`4.96 ms/tok`)**.
- **Adversarial Audit (`7fc46f5`):** Fixed 4 HIGH + 5 MEDIUM issues (SSE2 FP16 Inf/NaN decode, `!learn` trailing newline trimming, `track_traces` guard on frozen Q8/Q4, ChatML continuation framing, Q4 roundtrip tests). Zero warnings under MSVC `/W4` and `/arch:AVX2 /W4`.

---

## v0.9 — `HOPECOR8` 3:1 Hybrid Core (`GQA Gated Delta-Rule + O(1) W=256 SWA + Qwen3 u32 BPE`, `2fefd99`)

- **Hybrid Constant-RAM Core (`include/hope/delta.h`, `src/delta.c`):**
  - Mode A (`!is_swa`): Grouped-Query Gated Delta-Rule (`n_kv_heads <= n_heads`, `O(1)` associative matrix state `[H_kv, dh, dh]` + causal Conv1D `k=4`).
  - Mode B (`is_swa`): Fixed `W=256` ring-buffer Sliding-Window Attention with per-head QK-Norm and NeoX half-split RoPE (`theta=1e6`), strictly `O(1)` RAM past `W` tokens.
  - At `Qwen3-1.7B` dimensions (`L=28, D=2048, D_ff=6144, H_q=16, H_kv=8, dh=128, V=151,936`, 21 Delta + 7 SWA layers), total persistent state is fixed at **`~24.8 MB`** regardless of sequence length, and `Q4_0` checkpoint size is **`~0.98 GB`**.
- **Native `uint32_t` Tokenizer & Episodic Store (`src/bpe.c`, `src/hippocampus.c`):**
  - BPE v4 (`magic = -3`) supports `V <= 262,144` (`Qwen2/Qwen3` regex pre-tokenizer, `<think>` / `<|im_start|>` / `<|im_end|>` special tokens) while keeping 100% backward compatibility with legacy `HOPECOR4/6/7` checkpoints.
  - `HippoEpisode` v3 (`uint32_t toks[64]`, `hflags | 8U`): `10,000`-episode exact SSE2 scan = `200/200 (100.0%)`, `max_cos_err = 0.0017`, `0.315 ms/query`, `3.44 MB` RAM -> **PASS**.
- **`HOPECOR8` Verification (`tests/gate_v06a.c`):** 4-layer 3:1 hybrid (`3` GQA Delta + `1` `W=8` ring-buffer SWA over `T=20` wrap steps) FP32 & `Q4_0` save/load bit-exact roundtrip = **`0e+00 / 0e+00`** -> **PASS**.

---

## v0.10 — Enterprise Runtime Benchmarks (Private Commercial Build — Verified Summary)

*Note: This repository publishes the `v0.9` open verification core (`AGPL-3.0`). The benchmarks below were measured on the proprietary conversion output (`Hope-1.7B`) and private `v0.10` commercial runtime on the same 2012 Intel Core i7-3770 (4 cores / 8 threads, no AVX2, `0%` GPU).*

### 1. Memory Scaling: `Hope-1.7B` vs `Qwen3-1.7B` (Ollama, 4-bit quantized)

| Session Length | **Hope-1.7B (`hope.exe`, CPU)** | **Qwen3-1.7B (Ollama, CPU)** | **Qwen3-1.7B (Ollama, CPU+GPU)** |
|---|---:|---:|---:|
| `512` tokens | **`1,015 MB`** (`0 MB` GPU) | `1,164 MB` | — |
| `2,048` tokens | **`1,015 MB`** (`+0 MB`) | `1,333 MB` (`+169 MB`) | — |
| `4,096` tokens | **`1,015 MB`** (`+0 MB`) | `1,559 MB` (`+395 MB`) | `1,828 MB` (`581 MB` VRAM) |
| `8,192` tokens | **`1,015 MB`** (`+0 MB`) | `2,075 MB` (`+911 MB`) | — |
| `16,384` tokens | **`1,015 MB`** (`+0 MB`) | **`2,987 MB`** (`2.94×` RAM) | **`3,249 MB`** (`3.20×` RAM) |

### 2. Enterprise Runtime Throughput & Hybrid Local Memory (`Hope-1.7B`, `979.84 MB` on disk)
- **Cold Load:** `0.514 s` | **Peak RSS:** `986.05 MB` (constant `O(1)` memory preserved).
- **Batched Document Prefill (`512` tokens):** **`25.6–31.1 tok/s`** (`3.53×` speedup on idle CPU over token-by-token baseline, bit-exact parity `0.0e+00`).
- **Token Generation (`200` tokens):** **`9.6–12.7 tok/s`** (`11.7–12.7 tok/s` idle CPU, bit-exact output checksum parity).
- **Built-in Hybrid Memory (exact clause/ID + semantic recall):** `10,000` stored facts searched in **`0.36–0.40 ms/query`** at **`5.32 MB`** RAM, `200/200 (100.0%)` recall, `20/20` exact structured ID isolation, and **`0/20` false triggers** on normal conversation.
