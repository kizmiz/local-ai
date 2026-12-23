---
name: local-ai-deploy
description: Deploy Muse Glimmer 1.5 or any Hugging Face LLM onto Google Colab (G4/A100/L4) or a GCP GPU VM with SGLang/vLLM, per-user API key management (/keys UI + SSH CLI), >=128K context, 20-agent concurrency benchmarking, and Pi coding agent configuration (~100K auto-compaction).
---

# local-ai-deploy

Use this skill when deploying, securing, benchmarking, or connecting coding agents to an OpenAI-compatible Hugging Face inference endpoint on Colab or GCP VMs (intended for **small, trusted teams**).

## Default Stack
- **Model:** `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (ungated; hybrid 3:1 SWA, ~6.5 KiB/tok global FP8 KV cache).
- **Engine:** `sglang` (auto-routes `sm_120` NVFP4 via `flashinfer_cutlass`, `--schedule-policy lpm`, `--chunked-prefill-size 4096`, `--max-running-requests 28` for 20 concurrent agents, `fp8_e4m3` KV cache on `sm_90+`).
- **Context length:** Defaults to `131072` (128K) on 80 GB+ GPUs (`262144` when `<16` agents on Muse Glimmer 1.5).
- **Auth & Queueing:** Enable `--key-manager` so SGLang binds privately to `127.0.0.1:30001` and `key_manager.py` fronts `0.0.0.0:30000` with SHA-256 Bearer keys, `/keys` admin UI, SSH CLI, body cap (`10 MiB`), per-key RPM limiter (`120/min`), admin IP lockout (`5` fails/`60s`), and metadata-only `audit.jsonl`.
- **State directory:** Auto-selected (`/tmp/local-ai-deploy` on Colab; `/var/lib/local-ai` or `~/.local/share/local-ai` on GCP/VMs).

## Workflow

1. **Plan first (dry run):**
   Prefer the `plan_deploy` MCP tool, or run:
   ```bash
   python3 deploy_hf.py --dry-run --key-manager
   ```
2. **Deploy (local GPU, Colab, or remote GCP VM):**
   Prefer the `deploy_model` MCP tool, or run:
   ```bash
   # On GPU host / Colab
   python3 deploy_hf.py --model meta-models/Muse-Glimmer-1.5-30B-NVFP4 --engine sglang --concurrency 20 --key-manager --smoke-test --background

   # Remotely on an existing GCP VM
   python3 deploy_hf.py --gcp-instance <vm-name> --gcp-zone <zone> --key-manager --smoke-test --background
   ```
   - **Colab Python 3.13 note:** `sglang 1.0.1` requires `outlines-core` (no cp313 wheel). Create a Python 3.12 venv first with `uv venv --python 3.12 /opt/local-ai-venv` and run installs/launches with `/opt/local-ai-venv/bin/python`.
   - **Ada `sm_89` (L4) note:** Triton `extend_attention` rejects `fp8_e4m3` KV cache — `deploy_hf.py` automatically defaults FP8 KV cache to `sm >= 90` (Hopper/Blackwell).
3. **Issue / manage API keys:**
   Use `issue_api_key`, `list_api_keys`, `revoke_api_key` MCP tools, the `/keys` Web UI (using the admin token from `endpoint.json`), or CLI:
   ```bash
   python3 key_manager.py --db <work_dir>/keys.db issue --name agent-01
   python3 key_manager.py --db <work_dir>/keys.db list
   python3 key_manager.py --db <work_dir>/keys.db revoke agent-01
   ```
4. **Benchmark 20 concurrent agents:**
   Use `benchmark_endpoint` MCP tool, or:
   ```bash
   python3 benchmark_agents.py --base-url <url>/v1 --model <model> --api-key <key> --concurrency 20 --warmup
   ```
5. **Connect Pi (128K context, compact at ~100K):**
   Use `configure_pi` MCP tool (writes `~/.pi/agent/models.json` with all four required `cost` fields and `~/.pi/agent/settings.json` with `reserveTokens = contextWindow - 100000`, `keepRecentTokens = 20000`), then verify with `pi --list-models`.
6. **Clean up Colab sessions when done:**
   Always run `colab stop -s <session>` and verify `0.00/hr` with `colab usage`.
