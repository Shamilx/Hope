#!/usr/bin/env python3
"""
Hope Standardized Hard Benchmark Suite (Phase 6B -> v1.0).

Evaluates any Hope checkpoint (HOPECOR4 / HOPECOR6 / HOPECOR7 / HOPECOR8 FP32, Q8_0, or Q4_0) via our pure-C11
engine shared library on:
  1. ARC-Easy (0-shot length-normalized log-likelihood multiple-choice accuracy)
  2. PIQA (0-shot physical commonsense multiple-choice accuracy)
  3. HellaSwag (0-shot sentence completion accuracy)
  4. HumanEval-mini (20 self-contained real Python functions executed with timeout)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

C11_EVAL_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "hope/model.h"

typedef struct {
    HopeModel m;
    HopeState st;
} EvalCtx;

EvalCtx *eval_open(const char *ckpt_path) {
    EvalCtx *ctx = (EvalCtx *)calloc(1, sizeof(EvalCtx));
    if (!ctx) return NULL;
    if (hope_model_load(&ctx->m, ckpt_path) != 0) { free(ctx); return NULL; }
    if (hope_state_init(&ctx->st, &ctx->m) != 0) { hope_model_free(&ctx->m); free(ctx); return NULL; }
    return ctx;
}

void eval_close(EvalCtx *ctx) {
    if (!ctx) return;
    hope_state_free(&ctx->st);
    hope_model_free(&ctx->m);
    free(ctx);
}

/* Compute mean log-probability of `cont` conditioned on `prompt` */
double eval_cond_logprob(EvalCtx *ctx, const char *prompt, size_t plen,
                         const char *cont, size_t clen)
{
    uint32_t pids[1024], cids[512];
    size_t np = bpe_encode_u32(&ctx->m.bpe, (const uint8_t *)prompt, plen, pids, 1024);
    size_t nc = bpe_encode_u32(&ctx->m.bpe, (const uint8_t *)cont,   clen, cids, 512);
    if (np == 0 || nc == 0) return -1e9;

    hope_state_reset(&ctx->st);
    for (size_t i = 0; i < np; i++) {
        hope_forward_step(&ctx->m, &ctx->st, pids[i], false);
    }
    double ll = 0.0;
    for (size_t i = 0; i < nc; i++) {
        float p = ctx->st.probs[cids[i]];
        ll += log(p > 1e-12f ? (double)p : 1e-12);
        if (i + 1 < nc) hope_forward_step(&ctx->m, &ctx->st, cids[i], false);
    }
    return ll / (double)nc;
}

size_t eval_generate_text(EvalCtx *ctx, const char *prompt, size_t plen,
                          char *out_buf, size_t max_out, int max_new, float temp)
{
    uint32_t pids[1024], gids[256];
    size_t np = bpe_encode_u32(&ctx->m.bpe, (const uint8_t *)prompt, plen, pids, 1024);
    HopeRng rng;
    hope_rng_seed(&rng, 424242ULL);
    if (max_new > 256) max_new = 256;
    size_t gn = hope_generate_u32(&ctx->m, &ctx->st, pids, np, gids, (size_t)max_new,
                                  temp, 0.90f, 1.10f, &rng);
    size_t dn = bpe_decode_u32(&ctx->m.bpe, gids, gn, (uint8_t *)out_buf, max_out - 1);
    out_buf[dn] = 0;
    return dn;
}
"""

HUMANEVAL_MINI = [
    ("def add(a, b):\n    \"\"\"Return the sum of a and b.\"\"\"\n", "assert add(2, 3) == 5 and add(-1, 4) == 3"),
    ("def is_even(n):\n    \"\"\"Return True if n is even, else False.\"\"\"\n", "assert is_even(4) is True and is_even(7) is False"),
    ("def max_of_two(a, b):\n    \"\"\"Return the larger of a and b.\"\"\"\n", "assert max_of_two(3, 9) == 9 and max_of_two(5, 2) == 5"),
    ("def reverse_list(lst):\n    \"\"\"Return a new list with elements in reverse order.\"\"\"\n", "assert reverse_list([1, 2, 3]) == [3, 2, 1] and reverse_list([]) == []"),
    ("def factorial(n):\n    \"\"\"Return n! for non-negative integer n.\"\"\"\n", "assert factorial(0) == 1 and factorial(5) == 120"),
    ("def sum_list(nums):\n    \"\"\"Return the sum of all numbers in nums.\"\"\"\n", "assert sum_list([1, 2, 3, 4]) == 10 and sum_list([]) == 0"),
    ("def count_vowels(s):\n    \"\"\"Count lowercase and uppercase vowels in s.\"\"\"\n", "assert count_vowels('Hello World') == 3 and count_vowels('xyz') == 0"),
    ("def is_palindrome(s):\n    \"\"\"Return True if string s reads the same forwards and backwards.\"\"\"\n", "assert is_palindrome('racecar') is True and is_palindrome('hello') is False"),
    ("def square_all(nums):\n    \"\"\"Return list of squares of each number in nums.\"\"\"\n", "assert square_all([1, 2, 3]) == [1, 4, 9]"),
    ("def filter_positive(nums):\n    \"\"\"Return list containing only numbers > 0.\"\"\"\n", "assert filter_positive([-2, 0, 3, 5]) == [3, 5]"),
    ("def clamp(x, lo, hi):\n    \"\"\"Clamp x to the range [lo, hi].\"\"\"\n", "assert clamp(5, 0, 10) == 5 and clamp(-3, 0, 10) == 0 and clamp(15, 0, 10) == 10"),
    ("def fibonacci(n):\n    \"\"\"Return the nth Fibonacci number (fib(0)=0, fib(1)=1).\"\"\"\n", "assert fibonacci(0) == 0 and fibonacci(1) == 1 and fibonacci(7) == 13"),
    ("def unique_items(lst):\n    \"\"\"Return list of unique items preserving first appearance order.\"\"\"\n", "assert unique_items([1, 2, 1, 3, 2]) == [1, 2, 3]"),
    ("def flatten(lists):\n    \"\"\"Flatten a list of lists into a single list.\"\"\"\n", "assert flatten([[1, 2], [3], []]) == [1, 2, 3]"),
    ("def word_count(s):\n    \"\"\"Return the number of whitespace-separated words in s.\"\"\"\n", "assert word_count('hello world foo') == 3 and word_count('') == 0"),
    ("def dot_product(a, b):\n    \"\"\"Return the dot product of equal-length lists a and b.\"\"\"\n", "assert dot_product([1, 2, 3], [4, 5, 6]) == 32"),
    ("def gcd(a, b):\n    \"\"\"Return greatest common divisor of positive integers a and b.\"\"\"\n", "assert gcd(48, 18) == 6 and gcd(7, 13) == 1"),
    ("def is_prime(n):\n    \"\"\"Return True if integer n is prime, else False.\"\"\"\n", "assert is_prime(2) is True and is_prime(17) is True and is_prime(9) is False and is_prime(1) is False"),
    ("def merge_dicts(a, b):\n    \"\"\"Return a new dict merging a and b (b overwrites a).\"\"\"\n", "assert merge_dicts({'x': 1, 'y': 2}, {'y': 3, 'z': 4}) == {'x': 1, 'y': 3, 'z': 4}"),
    ("def mean(nums):\n    \"\"\"Return arithmetic mean of non-empty list nums.\"\"\"\n", "assert abs(mean([2, 4, 6]) - 4.0) < 1e-6"),
]

# Built-in fallback commonsense/logic items if offline (HuggingFace datasets loaded when online)
FALLBACK_ARC = [
    ("Question: Which planet is closest to the Sun?\nAnswer:", [" Mercury", " Venus", " Mars", " Jupiter"], 0),
    ("Question: Water freezes at what temperature in Celsius?\nAnswer:", [" 100 degrees", " 0 degrees", " 50 degrees", " -50 degrees"], 1),
    ("Question: What gas do plants absorb from the air during photosynthesis?\nAnswer:", [" Oxygen", " Nitrogen", " Carbon dioxide", " Helium"], 2),
    ("Question: Which organ pumps blood through the human body?\nAnswer:", [" Brain", " Lungs", " Liver", " Heart"], 3),
    ("Question: What force pulls objects toward the Earth?\nAnswer:", [" Gravity", " Magnetism", " Friction", " Electricity"], 0),
    ("Question: Which state of matter has a fixed shape and volume?\nAnswer:", [" Gas", " Solid", " Liquid", " Plasma"], 1),
    ("Question: How many legs does an insect have?\nAnswer:", [" Four", " Eight", " Six", " Ten"], 2),
    ("Question: What is the main source of energy for Earth's climate?\nAnswer:", [" The Moon", " The Sun", " Wind", " Volcanoes"], 1),
]


def build_eval_lib(repo_dir: Path) -> ctypes.CDLL:
    c_path = repo_dir / "build" / "eval_bench_bridge.c"
    so_path = repo_dir / "build" / "libhope_eval_bench.so"
    c_path.parent.mkdir(parents=True, exist_ok=True)
    c_path.write_text(C11_EVAL_SRC, encoding="utf-8")
    cmd = [
        "gcc", "-std=c11", "-O3", "-fPIC", "-shared", "-fopenmp",
        f"-I{repo_dir / 'include'}",
        str(c_path),
        str(repo_dir / "src" / "common.c"),
        str(repo_dir / "src" / "quant.c"),
        str(repo_dir / "src" / "rtrl.c"),
        str(repo_dir / "src" / "delta.c"),
        str(repo_dir / "src" / "pkm.c"),
        str(repo_dir / "src" / "hippocampus.c"),
        str(repo_dir / "src" / "bpe.c"),
        str(repo_dir / "src" / "model.c"),
        "-o", str(so_path), "-lm",
    ]
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.eval_open.argtypes = [ctypes.c_char_p]
    lib.eval_open.restype = ctypes.c_void_p
    lib.eval_close.argtypes = [ctypes.c_void_p]
    lib.eval_cond_logprob.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
                                      ctypes.c_char_p, ctypes.c_size_t]
    lib.eval_cond_logprob.restype = ctypes.c_double
    lib.eval_generate_text.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
                                       ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_float]
    lib.eval_generate_text.restype = ctypes.c_size_t
    return lib


def load_hf_rows(dataset: str, config: str, split: str, limit: int) -> list[dict]:
    """Fetch standard benchmark rows from HuggingFace datasets-server (no extra packages)."""
    rows = []
    offset = 0
    while len(rows) < limit:
        length = min(100, limit - len(rows))
        url = (f"https://datasets-server.huggingface.co/rows?"
               f"dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HopeEval/0.6"})
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.loads(r.read().decode("utf-8"))
            batch = [x["row"] for x in data.get("rows", [])]
            if not batch:
                break
            rows.extend(batch)
            offset += len(batch)
        except Exception as e:
            print(f"  [warn] HF fetch failed for {dataset}: {e}", flush=True)
            break
    return rows[:limit]


def eval_mc(lib, ctx, items: list[tuple[str, list[str], int]], name: str) -> float:
    if not items:
        return 0.0
    ok = 0
    t0 = time.time()
    for prompt, choices, gold in items:
        pb = prompt.encode("ascii", errors="ignore")
        scores = []
        for ch in choices:
            cb = ch.encode("ascii", errors="ignore")
            scores.append(lib.eval_cond_logprob(ctx, pb, len(pb), cb, len(cb)))
        if int(np.argmax(scores)) == gold:
            ok += 1
    acc = 100.0 * ok / len(items)
    print(f"  [{name:12s}] {acc:5.1f}% ({ok:3d}/{len(items):3d}) | {time.time()-t0:.1f}s", flush=True)
    return acc


def eval_humaneval_mini(lib, ctx) -> float:
    ok = 0
    out_buf = ctypes.create_string_buffer(2048)
    t0 = time.time()
    for prompt, test_code in HUMANEVAL_MINI:
        pb = prompt.encode("ascii")
        lib.eval_generate_text(ctx, pb, len(pb), out_buf, 2048, 80, 0.0)
        comp = out_buf.value.decode("ascii", errors="ignore")
        # Truncate at next top-level def/class/User:
        lines = comp.splitlines()
        kept = []
        for ln in lines:
            if ln and not ln[0].isspace() and kept:
                break
            kept.append(ln)
        full_code = prompt + "\n".join(kept) + "\n\n" + test_code + "\n"
        try:
            r = subprocess.run([sys.executable, "-c", full_code], timeout=2, capture_output=True)
            if r.returncode == 0:
                ok += 1
        except Exception:
            pass
    acc = 100.0 * ok / len(HUMANEVAL_MINI)
    print(f"  [HumanEval-20] {acc:5.1f}% ({ok:3d}/{len(HUMANEVAL_MINI):3d}) | {time.time()-t0:.1f}s", flush=True)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=str, default=".")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--limit", type=int, default=200, help="Items per benchmark")
    args = ap.parse_args()

    print(f"=== HOPE HARD BENCHMARK SUITE ({args.ckpt}) ===", flush=True)
    lib = build_eval_lib(Path(args.repo))
    ctx = lib.eval_open(args.ckpt.encode())
    assert ctx, f"Failed to load {args.ckpt}"

    # 1. ARC-Easy
    arc_rows = load_hf_rows("allenai/ai2_arc", "ARC-Easy", "validation", args.limit)
    arc_items = []
    for r in arc_rows:
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        if r["answerKey"] in labels:
            gold = labels.index(r["answerKey"])
            arc_items.append((f"Question: {r['question']}\nAnswer:", [" " + t for t in texts], gold))
    if not arc_items:
        arc_items = FALLBACK_ARC
    eval_mc(lib, ctx, arc_items, "ARC-Easy")

    # 2. PIQA (try current parquet mirrors since legacy ybisk/piqa script was deprecated)
    piqa_rows = []
    for ds, cfg, sp in [("baber/piqa", "default", "validation"),
                        ("lighteval/piqa", "default", "validation"),
                        ("ybisk/piqa", "plain_text", "validation")]:
        piqa_rows = load_hf_rows(ds, cfg, sp, args.limit)
        if piqa_rows:
            break
    piqa_items = [
        (f"Goal: {r['goal']}\nSolution:", [" " + r["sol1"], " " + r["sol2"]], int(r["label"]))
        for r in piqa_rows if int(r.get("label", -1)) in (0, 1)
    ]
    if piqa_items:
        eval_mc(lib, ctx, piqa_items, "PIQA")

    # 3. HellaSwag
    hs_rows = load_hf_rows("Rowan/hellaswag", "default", "validation", args.limit)
    hs_items = [
        (r["ctx"], [" " + e for e in r["endings"]], int(r["label"]))
        for r in hs_rows if str(r.get("label", "")).isdigit()
    ]
    if hs_items:
        eval_mc(lib, ctx, hs_items, "HellaSwag")

    # 4. HumanEval-mini (real sandboxed Python execution!)
    eval_humaneval_mini(lib, ctx)

    lib.eval_close(ctx)
    print("=== EVAL SUITE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
