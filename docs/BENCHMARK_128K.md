# Muse Glimmer 1.5 30B NVFP4 — 1 to 20 User × ~115K Context Benchmark

![Muse Glimmer 1.5 128K Benchmark](./assets/muse_glimmer_128k_benchmark.png)

Measured live on **Vast.ai machine `155323`** (`1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`, `97,887 MiB`, `sm_120`, `$1.66/hr`) running `meta-models/Muse-Glimmer-1.5-30B-NVFP4` with SGLang commit `871b8b40` (`torch 2.15.0`, `flashinfer 0.7.8`, `sglang-kernel 0.4.12`, **Marlin FP4 GEMM**, `--kv-cache-dtype bf16`, `--mem-fraction-static 0.85`, `--language-model-only`, `max_total_num_tokens = 1,529,547`).

Every request traversed `key_manager.py` (`127.0.0.1:30000/v1`, SHA-256 Bearer auth + RPM limiter + JSONL audit log + chunked SSE proxy). `max_tokens=256`.

## Realistic Pi Multi-Turn (`~113.4K` cached prefix + `~1K` new tokens/user)

| Users | OK | Wall (s) | TTFT p50 | Decode TPS / User | Combined Decode TPS | E2E Agg TPS |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1/1 | 3.12 | 1.42 s | 74.3 | 74.3 | 38.1 |
| 2 | 2/2 | 4.67 | 0.93 s | 70.6 | 141.2 | 82.0 |
| 4 | 4/4 | 5.40 | 1.53 s | 66.9 | 267.7 | 168.6 |
| 8 | 8/8 | 6.97 | 2.72 s | 60.6 | 484.7 | 277.6 |
| 12 | 12/12 | 8.49 | 3.92 s | 55.7 | 668.3 | 278.5 |
| 16 | 16/16 | 10.24 | 5.01 s | 49.4 | 789.6 | 363.5 |
| 20 | 20/20 | 12.18 | 6.21 s | 42.6 | 851.6 | 360.3 |

## Heavy Uncached Burst (`~91.4K` cached prefix + `~24K` unique new tokens/user)

| Users | OK | Wall (s) | TTFT p50 | Decode TPS / User | Combined Decode TPS | E2E Agg TPS |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1/1 | 9.38 | 7.83 s | 75.5 | 75.5 | 11.7 |
| 2 | 2/2 | 19.10 | 15.36 s | 70.7 | 141.4 | 19.3 |
| 4 | 4/4 | 32.58 | 30.69 s | 68.7 | 274.6 | 14.4 |
| 8 | 8/8 | 66.15 | 61.68 s | 58.2 | 465.8 | 19.1 |
| 12 | 12/12 | 97.69 | 93.08 s | 53.5 | 641.8 | 19.1 |
| 16 | 16/16 | 126.61 | 121.45 s | 44.2 | 707.5 | 18.9 |
| 20 | 20/20 | 157.14 | 151.78 s | 41.9 | 838.0 | 18.6 |

## 256K Window Comparison (`~223K` cached prefix + `~1K` new tokens/user, 1–16 users)

![Muse Glimmer 1.5 128K vs 256K](./assets/muse_glimmer_128k_vs_256k.png)

With `--context-length 262144 --mem-fraction-static 0.90 --max-running-requests 22`: **`max_total_num_tokens = 1,641,489` BF16 tokens** (`88,816 / 97,887 MiB` VRAM, `8.37 GB` headroom).

| Users | OK | Wall (s) | TTFT p50 | Decode TPS / User | Combined Decode TPS | E2E Agg TPS |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1/1 | 2.88 | 1.06 s | 70.0 | 70.0 | 41.7 |
| 2 | 2/2 | 5.40 | 1.42 s | 66.5 | 132.9 | 69.7 |
| 4 | 4/4 | 6.40 | 2.29 s | 64.1 | 256.6 | 96.3 |
| 8 | 8/8 | 8.61 | 3.80 s | 53.8 | 430.2 | 206.2 |
| 12 | 12/12 | 10.58 | 5.29 s | 47.4 | 568.7 | 213.9 |
| 16 | 16/16 | 12.91 | 6.80 s | 41.7 | 666.6 | 247.6 |

*(Cold `223,138`-token warmup once: `73.44s`; subsequent cache hits: `0.53–0.57s`.)*

## Key Findings
- **100% success rate (`0` errors)** across all 126 benchmark requests.
- **Single-user short-prompt peak** observed in SGLang logs: **`155.3 tok/s`**.
- **Uncached prefill throughput:** **`~3,100 tok/s`**. At `c=16+` with simultaneous 24K uncached bursts, TTFT crosses Cloudflare quick tunnel's ~100s idle limit — use Tailscale/VPC or direct TLS for production team deployments.
- **SGLang 1.0.0 → `871b8b40` live notes:**
  - `1.0.0` (`168f85b3`) fails loading `Muse-Glimmer-1.5-30B-NVFP4` (`tensor a (6656) vs b (3328)`).
  - `871b8b40` requires `flashinfer-python >= 0.7.7`, `sglang-kernel >= 0.4.12`, and `meteorjson`.
  - When updating Python files in place over an older container's compiled Rust radix-tree binding, set `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python`.
