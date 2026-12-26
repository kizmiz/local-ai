# Architecture & Design Documentation

> **Intended scope:** Small, trusted teams (~20 concurrent internal users/agents) running open-weight models on Google Colab or GCP GPU VMs behind a private network (Tailscale/VPC/SSH tunnel) or an ephemeral HTTPS tunnel.

---

## 1. System Architecture

```mermaid
flowchart LR
    subgraph Clients["Clients (~20 Concurrent Users / Agents)"]
        PI["Pi Coding Agent (128K ctx, compact @ ~100K)"]
        SDK["OpenAI SDK / curl / Agent Runners"]
        ADM["Admin Browser (/keys UI) or SSH CLI"]
    end

    subgraph Edge["Transport Layer"]
        CF["Cloudflare Quick Tunnel (TLS on Colab) or VPC / Tailscale / Caddy"]
    end

    subgraph Host["GPU Host (Colab G4 / L4 or GCP VM)"]
        subgraph KM["key_manager.py (0.0.0.0:30000)"]
            PROXY["OpenAI Streaming Proxy (/v1/*)"]
            UI["Key Manager Web UI (/keys) & Admin API (/api/keys/*)"]
            LIMIT["Body Cap (10 MiB) + RPM Limiter (120/min/key) + Admin Lockout (5 fails/60s)"]
        end

        subgraph State["Persistent State (work_dir)"]
            DB[("keys.db (SQLite, SHA-256 hashes, chmod 600)")]
            AUDIT[("audit.jsonl (metadata only, chmod 600)")]
            META[("endpoint.json (chmod 600)")]
        end

        subgraph Engine["Inference Engine (127.0.0.1:30001 - Private)"]
            SGL["SGLang or vLLM (Internal API Key + Admin Key)"]
            QUEUE["Internal Queue (--max-running-requests, LPM scheduling)"]
            CACHE["RadixAttention / Prefix Cache + FP8 KV Cache"]
            GPU["NVIDIA GPU (RTX PRO 6000 Blackwell sm_120 / L4 / A100 / H100)"]
        end
    end

    HF["Hugging Face Hub (Model Weights)"]

    PI -->|"Authorization: Bearer lai-..."| CF
    SDK -->|"Authorization: Bearer lai-..."| CF
    ADM -->|"X-Admin-Token / SSH"| CF
    CF --> PROXY
    CF --> UI
    PROXY --> LIMIT
    UI --> LIMIT
    LIMIT --> DB
    LIMIT --> AUDIT
    ADM -.->|"key_manager.py issue / list / revoke"| DB
    PROXY -->|"Swaps to internal master Bearer key (HTTP/1.1 SSE chunked)"| SGL
    SGL --> QUEUE --> CACHE --> GPU
    HF -.->|"Download / Drive stage"| SGL
```

---

## 2. Request & Auth Sequence

```mermaid
sequenceDiagram
    actor Agent as Agent / Pi Client
    participant GW as key_manager.py (:30000)
    participant DB as keys.db (SQLite)
    participant Log as audit.jsonl
    participant SGL as SGLang / vLLM (:30001)

    Agent->>GW: POST /v1/chat/completions (Bearer lai-...)
    GW->>DB: Lookup SHA-256(key), compare_digest, check revoked_at
    alt Missing / invalid / revoked key
        GW->>Log: Write metadata event (status=401, note=invalid_api_key)
        GW-->>Agent: 401 {"error":{"type":"authentication_error"}}
    else Valid active key
        GW->>DB: Increment request_count & update last_used_at
        GW->>GW: Check sliding-window RPM limit (default 120/min/key)
        alt Rate limited
            GW->>Log: Write metadata event (status=429, note=rate_limited)
            GW-->>Agent: 429 + Retry-After header
        else Body > max_body_bytes (default 10 MiB)
            GW->>Log: Write metadata event (status=413, note=body_rejected)
            GW-->>Agent: 413 Payload Too Large
        else Allowed
            GW->>SGL: Forward request with internal master Bearer key
            SGL-->>GW: Stream SSE tokens (or JSON response)
            GW-->>Agent: Stream chunked HTTP/1.1 SSE verbatim (no buffering)
            GW->>Log: Write metadata event (key_id, key_name, status, duration_ms)
        end
    end
```

---

## 3. Deployment Lifecycle (`deploy_hf.py`)

```mermaid
flowchart TD
    START["python3 deploy_hf.py [options]"] --> REMOTE{"--gcp-instance set?"}
    REMOTE -->|Yes| SCP["gcloud compute scp deploy_hf.py (+ key_manager.py) -> gcloud ssh"]
    REMOTE -->|No| DETECT["Detect target (colab / gcp / vm) & GPU (nvidia-smi)"]
    DETECT --> WORKDIR["Resolve work_dir: Colab=/tmp/local-ai-deploy, Else=/var/lib/local-ai or ~/.local/share/local-ai"]
    WORKDIR --> PLAN["Auto-tune flags (sm_120 flashinfer_cutlass, kv_cache_dtype, context >= 128K on 80GB+, parsers)"]
    PLAN --> INSTALL["Ensure engine installed (uv preferred, bare sglang + huggingface_hub + ninja)"]
    INSTALL --> STAGE["Optional: stage Drive cache to local NVMe or pre-download HF weights"]
    STAGE --> BOOT["Start SGLang / vLLM (127.0.0.1:30001 with internal keys if --key-manager)"]
    BOOT --> HEALTH1["Wait for upstream /health (200)"]
    HEALTH1 --> KM["If --key-manager: start key_manager.py on 0.0.0.0:30000 & wait /health"]
    KM --> TUNNEL["If Colab or --tunnel cloudflared: launch quick tunnel & parse HTTPS URL"]
    TUNNEL --> META["Write endpoint.json (chmod 600)"]
    META --> SMOKE["If --smoke-test: verify 401 unauth -> 200 auth completion (temp key revoked if --key-manager)"]
    SMOKE --> READY["Print URLs, UI Admin Token, SSH CLI commands"]
```

---

## 4. What Was Built (File-by-File)

| File | Purpose |
| :--- | :--- |
| [`deploy_hf.py`](../deploy_hf.py) | Single-file stdlib deployment CLI. Detects environment (`colab` / `gcp` / `vm`) and GPU (`name`, VRAM, count, `compute_cap`). Auto-tunes `sglang` (default) or `vllm` flags, auto-installs missing packages via `uv`/`pip`, stages optional Drive weights, launches `key_manager.py` and `cloudflared`, waits for `/health`, writes `endpoint.json` (`chmod 600`), runs auth-aware `--smoke-test`, and supports remote GCP launch via `gcloud compute scp`/`ssh`. |
| [`key_manager.py`](../key_manager.py) | Stdlib SQLite API-key manager, admin-gated Web UI (`/keys`), SSH CLI (`issue`, `list`, `revoke`), and streaming OpenAI-compatible reverse proxy. Stores only **SHA-256 hashes** of `lai-...` keys (`chmod 600`). Includes body cap (`413`), per-key RPM rate limiting (`429`), admin-token IP brute-force lockout (`429`), and metadata-only JSONL audit logging. |
| [`benchmark_agents.py`](../benchmark_agents.py) | Stdlib SSE load tester that fires `N` concurrent agent requests sharing an identical system prompt prefix (to exercise RadixAttention / prefix caching) and reports aggregate TPS, per-agent TPS, TTFT p50/p95, and errors (supports both `content` and `reasoning_content` deltas). |
| [`deploy_colab.ipynb`](../deploy_colab.ipynb) | Ready-to-upload Colab G4 notebook calling `deploy_hf.py` and `benchmark_agents.py` with auto-generated API key and optional Drive staging. |
| [`README.md`](../README.md) | Concise quickstarts for Colab, GCP VM, remote `gcloud`, `--key-manager`, and Pi configuration. |
| [`LICENSE`](../LICENSE) | Canonical Apache License 2.0 (applies to this toolkit; deployed model weights remain under their own licenses/usage policies). |
| [`mcp_server.py`](../mcp_server.py) | Zero-dependency stdio MCP server wrapping `deploy_hf.py`, `key_manager.py`, `benchmark_agents.py`, and Pi config into 8 agent tools (`plan_deploy`, `deploy_model`, `get_endpoint_status`, `issue_api_key`, `list_api_keys`, `revoke_api_key`, `benchmark_endpoint`, `configure_pi`). |
| [`skills/local-ai-deploy/SKILL.md`](../skills/local-ai-deploy/SKILL.md) | Portable Agent Skill following the standard `SKILL.md` format for Pi, Claude Code, Antigravity, Codex, Gemini CLI, and other hosts. |
| [`package.json`](../package.json) / [`.claude-plugin/plugin.json`](../.claude-plugin/plugin.json) / [`.mcp.json`](../.mcp.json) | Plugin manifests for Pi packages (`pi install git:github.com/kizmiz/local-ai`), Claude Code plugins, and generic MCP hosts. |

---

## 5. Key Design Decisions & Hardware Math

### Why SGLang + Muse Glimmer 1.5 for 20 Concurrent Agents on RTX PRO 6000 (`sm_120`, 96 GB)
- **Hardware:** Google Colab/GCP **G4** uses the **NVIDIA RTX PRO 6000 Blackwell Server Edition** (96 GB GDDR7 ECC, ~1.6 TB/s memory bandwidth, `sm_120`, native FP8 and NVFP4 Tensor Cores).
- **Model:** `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (ungated on Hugging Face, Apache 2.0 + Muse Glimmer Usage Policy).
  - Hybrid **3:1 local (`window=2,048`) / global** attention (52 layers total, only **13 global layers**) with **2 KV heads** (`head_dim=128`).
  - Global KV footprint in **BF16** is only **`2 × 13 × 2 × 128 × 2 B = 13 KiB/token`** (+ ~80 MiB/req fixed for the 39 sliding-window local layers) — dramatically smaller than a typical dense 32B model (e.g., Qwen3-32B uses `128 KiB/token` in FP8).
  - Result: 20 concurrent agents fit comfortably at **`131,072` (128K)** context length with **BF16 KV cache** and zero FP8 KV precision risk.
- **Pinned SGLang dev builds:**
  - Non-Colab VMs (`--runtime auto` → `docker`): `lmsysorg/sglang:dev-muse-glimmer-15@sha256:b3bf08e765265b5e5e49a33d1f04e3d335a04dc5b46076f66043c7ab0383e587` (pulled before the health timeout starts; container name recorded in `endpoint.json`).
  - Colab (`--runtime auto` → `native`): SGLang git commit `871b8b40bbc70334b8384e1d7f8f60dcc05a7b00`.
- **Engine flags tuned for 20 agents:**
  - `--schedule-policy lpm` (Longest Prefix Match): groups agents sharing identical system prompts/tool schemas to maximize RadixAttention cache reuse.
  - `--chunked-prefill-size 4096`: prevents a large tool-output prefill from stalling token decode for the other 19 agents.
  - `--max-running-requests` = `max(concurrency, round(concurrency * 1.4))` (`28` for `20` agents): absorbs bursts while SGLang queues any overflow internally (`#queue-req`).
  - **Muse Glimmer 1.5 SGLang defaults:** `--kv-cache-dtype bf16`, `--mem-fraction-static 0.85`, `--language-model-only` (for NVFP4, skips the 1.8B ViT-G/14 vision encoder), and **no `flashinfer` overrides** (the pinned dev build manages its own kernels).
  - **Non-Muse FP4/FP8 on `sm_120`:** Still routes via `--fp4-gemm-backend flashinfer_cutlass` + `--attention-backend flashinfer` (SGLang) and `VLLM_ATTENTION_BACKEND=FLASHINFER` (vLLM).
  - **Speculative decoding (`--dflash`) is OFF by default** at high concurrency (`>= 12`). Pass `--dflash` to enable `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` with **`16` draft tokens** and **BF16 draft KV cache** (keeps `131072` context default; pass `--context-length 65536` if VRAM is tight).

### Context Length Defaults (`auto_context_length`)
| GPU Total VRAM | Muse Glimmer 1.5 | Other Models |
| :--- | :--- | :--- |
| **≥ 80 GB** (G4 96 GB, A100 80 GB, H100) | `131,072` (≥16 agents) / `262,144` (<16 agents) | `131,072` |
| **40–79 GB** | `131,072` | `65,536` |
| **< 40 GB** (e.g., L4 24 GB) | `32,768` | `16,384` |

### Persistent `work_dir` Auto-Detection
| Environment | Default `work_dir` |
| :--- | :--- |
| **Colab** (`--target colab` or auto-detected) | `/tmp/local-ai-deploy` |
| **Vast.ai** (`--target vast` or auto-detected) | `/workspace/local-ai` (if `/workspace` writable, else fallback below) |
| **GCP / VM** (root or writable `/var/lib`) | `/var/lib/local-ai` |
| **GCP / VM** (non-root user) | `~/.local/share/local-ai` |
| **Explicit `--work-dir`** | Always respected and forwarded on `--gcp-instance` |

---

## 6. Findings From Live Colab L4 Test Ride

During the live test ride on Colab (`NVIDIA L4`, 22.5 GiB, `sm_89`, Python 3.13.18, `torch 2.14.1+cu130`) running `google/gemma-4-E4B-it` behind `key_manager.py` and `cloudflared`:

1. **Colab G4 availability:** Account was eligible for `G4`, `A100`, `L4`, `T4` (not `H100`), but `G4` returned temporary `HTTP 503` capacity errors — `L4` provisioned in 32s.
2. **Python 3.13 vs `outlines-core`:** `sglang 1.0.1` depends on `outlines-core==0.1.26`, which lacked a cp313 wheel and failed without Rust. Using a **Python 3.12 venv** (`uv venv --python 3.12 /opt/local-ai-venv`) installed `sglang 1.0.1`, `torch 2.15.0+cu132`, and `transformers 5.19.0` cleanly in 56 seconds.
3. **`huggingface_hub` & `ninja`:** `huggingface_hub` removed the `[cli]` extra, and SGLang's JIT RoPE kernel requires `ninja` on `PATH`. Both are now handled in `deploy_hf.py`.
4. **SGLang 1.0.1 KV cache flag & Ada `sm_89`:**
   - `--kv-cache-dtype` expects `fp8_e4m3` (not `fp8`) — `deploy_hf.py` now auto-probes valid choices.
   - Triton `extend_attention` threw `Unsupported rhs dtype fp8e4nv` on Ada `sm_89` — `supports_fp8_kv` now defaults to **`sm >= 90`** (Hopper/Blackwell).
5. **UI escaping bug caught & fixed:** `UI_HTML` in `key_manager.py` needed a raw string (`r"""..."""`) so inline JS escapes weren't stripped by Python. Verified against the live served HTML with `node --check`.
6. **Live 20-agent benchmark (`google/gemma-4-E4B-it`, BF16, L4 22.5 GiB, shared ~8K-char prefix, `max_tokens=256`):**
   - VRAM: `21,222 / 23,034 MiB`
   - Public tunnel checks: `GET /keys` → `200`, `GET /v1/models` unauth → `401`, auth → `200`, `GET /api/keys` with admin token → `200`
   - Smoke test: `DEPLOY_OK` in `0.19s`
   - **20/20 succeeded** in **`19.59s`** (`5,120` output tokens) → **`261.4 tok/s` aggregate**, **`13.1 tok/s` per agent**, TTFT p50/p95 **`7.28s / 7.29s`**
   - *(Warmup took `105.66s` for one-time Triton kernel compilation; subsequent requests were fast.)*
   - Total Colab cost for the test ride: **`~2.09` compute units** (`2.73 CUs/hr`).

---

## 7. Security Model & Known Limitations

### Protections Built In
- **Network isolation (SSH-tunnel-first by default):** `deploy_hf.py` defaults `--host` to `127.0.0.1` and `--tunnel` to `none` outside Colab, so both `key_manager.py` (`127.0.0.1:30000`) and SGLang/vLLM (`127.0.0.1:30001`) stay invisible to the internet with **zero Cloudflare 100s idle drops**. Teammates connect via SSH port-forward (`ServerAliveInterval=30`) or GCP IAP tunnel, optionally restricted via `no-pty,permitopen="127.0.0.1:30000"` in `authorized_keys`.
- **Hashed keys & constant-time checks:** `lai-<token_urlsafe(32)>` keys stored as SHA-256 hashes in SQLite (`chmod 600`), verified with `hmac.compare_digest`, revocable immediately.
- **Admin UI safety:** `/keys` always requires the admin token (never trusts `127.0.0.1` peer IP behind `cloudflared`), escapes all dynamic strings with DOM `textContent`, sets `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`.
- **Abuse hardening:**
  - Request body cap (`--max-body-bytes`, default `10 MiB` → `413`; malformed/negative `Content-Length` → `400`).
  - Per-key sliding-window rate limiter (`--rate-limit-rpm`, default `120/min` → `429` + `Retry-After`).
  - Admin brute-force IP lockout (`5` failures in `60s` → `429` + `Retry-After`).
  - Metadata-only JSONL audit log (`--audit-log <work_dir>/audit.jsonl`, `chmod 600`): never logs prompt content or raw API keys.
- **Secret hygiene:** `deploy_hf.py` masks `--api-key`, `--admin-api-key`, and `HF_TOKEN` in printed plans. `.gitignore` excludes `*.db`, `*.jsonl`, `*.log`, `endpoint.json`, `.env`, and `.pi/`.

### Known Limitations (Out of Scope for This Toolkit)
- **No content moderation / prompt guardrails:** Open-weight models will answer whatever authenticated users ask.
- **No per-key concurrency slots or token budgets:** One key within its RPM limit can still send very long prompts.
- **TLS is your responsibility on GCP VMs:** Do not expose port `30000` over plain HTTP on the public internet — use Tailscale/VPC, `--tunnel cloudflared`, or Caddy/nginx.
- **Stdlib `http.server`:** Designed for small trusted teams (~20 agents); place Caddy/nginx or LiteLLM in front for public multi-tenant deployments.
- **Cloud AUP & model policies apply:** Apache 2.0 covers only this repository's scripts, not the hosted model weights or traffic.

---

## 8. Pi Coding Agent (`1.11.0`) Integration

Pi `1.11.0` reads custom OpenAI-compatible providers from **`~/.pi/agent/models.json`** (not project `.pi/models.json`) and requires all four `cost` fields (`input`, `output`, `cacheRead`, `cacheWrite`).

- **`~/.pi/agent/models.json`** (`chmod 600`): sets `contextWindow: 131072`, `api: "openai-completions"`, `baseUrl` ending in `/v1`, and `apiKey`.
- **`~/.pi/agent/settings.json`**: compaction triggers when free tokens fall below `compaction.reserveTokens`. For a `131,072` window, setting **`reserveTokens: 31072`** triggers automatic compaction at **`~100,000` tokens used**, while `keepRecentTokens: 20000` keeps the most recent 20K tokens verbatim.
  - If you later use a **256K** (`262,144`) model and still want compaction at `~100K`, add a `compaction.modelOverrides` entry with `reserveTokens: 162144`.
- Verify with `pi --list-models`.

---

## 9. Common CLI Reference

### `deploy_hf.py`
| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `--model` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | Any Hugging Face repo ID or local path |
| `--engine` | `sglang` | `sglang` or `vllm` |
| `--runtime` | `auto` | `docker` (digest-pinned Muse Glimmer on VMs), `native` (Colab/others), or `auto` |
| `--docker-image` | auto | Override Docker image for `--runtime docker` |
| `--concurrency` | `20` | Target concurrent users/agents |
| `--context-length` | auto (`131072` on ≥80 GB) | Max sequence length override |
| `--kv-cache-dtype` | auto (`bf16` for Muse Glimmer SGLang; `fp8_e4m3`/`fp8` on `sm_90+` others) | KV cache precision |
| `--mem-fraction` | auto (`0.85` for Muse Glimmer SGLang; `0.88` others) | GPU memory utilization fraction |
| `--dflash` / `--no-dflash` | auto (ON for Muse Glimmer 1.5 SGLang when `concurrency <= 10`) | Enable/disable DFlash-2 speculative decoding (`16` draft tokens + BF16 draft cache on Muse Glimmer) |
| `--idle-shutdown-minutes` | `0` (disabled) | Stop gateway + engine after N minutes without `/v1/*` traffic (requires `--key-manager`; ignores `/health`) |
| `--idle-shutdown-cmd` | none | Optional command(s) run on idle shutdown after stopping the engine (e.g., cloud instance stop) |
| `--key-manager` | off | Run `key_manager.py` proxy + `/keys` UI + SSH CLI |
| `--ui-admin-token` | auto-generated | Admin token for `/keys` UI |
| `--api-key` | auto-generated on Colab/GCP | Bearer API key (single-key mode) or internal upstream key (`--key-manager` mode) |
| `--no-auth` | off | Disable auth (private networks only) |
| `--host` | `127.0.0.1` | Bind address (`127.0.0.1` by default for SSH-tunnel-only access) |
| `--tunnel` | `auto` (`cloudflared` on Colab, `none` elsewhere) | `auto`, `none`, or `cloudflared` |
| `--work-dir` | auto (see Section 5) | State/logs directory |
| `--stage-from-drive` | none | Copy cached HF weights from Drive to local disk |
| `--smoke-test` | off | Test `401` unauth rejection + `200` completion |
| `--gcp-instance` / `--gcp-zone` | none | SCP + launch remotely on an existing GCE VM |
| `--aws-instance` / `--aws-region` / `--aws-profile` | none | Resolve EC2 host via AWS CLI and SCP + launch remotely |
| `--dry-run` | off | Print exact plan/commands without executing |

### `key_manager.py`
```bash
# Issue a new key (printed once; SHA-256 hash stored)
python3 key_manager.py --db /var/lib/local-ai/keys.db issue --name agent-01

# List keys, request counts, and last used timestamps
python3 key_manager.py --db /var/lib/local-ai/keys.db list

# Revoke immediately by ID or exact name
python3 key_manager.py --db /var/lib/local-ai/keys.db revoke agent-01
```

### Idle Shutdown & Cloud Billing Behavior
- **Default (`--idle-shutdown-minutes N` alone):** Stops **only** the `key_manager.py` gateway and inference engine (`SIGTERM` to native PID, or `docker stop <container>`). The cloud VM / Vast.ai instance **keeps billing** until stopped or destroyed.
- **Activity tracking:** Tracks active `/v1/*` requests (and authenticated `/api/keys` admin calls). `/health` probes are ignored, and the timer stays at `0` while any request or stream is in flight.
- **GCP VMs:** Pass `--idle-shutdown-cmd "sudo poweroff"` to transition the GCE VM to `TERMINATED` (stops GPU/CPU billing; disk storage still bills), or use `gcloud compute instances stop <vm> --zone <zone>` with a scoped service account.
- **AWS EC2:** Pass `--idle-shutdown-cmd "sudo poweroff"` when `InstanceInitiatedShutdownBehavior=stop` (stops instance billing; EBS still bills), or use `aws ec2 stop-instances --instance-ids <id> --region <region>` with a scoped IAM instance role (no static AWS keys stored on disk).
- **Vast.ai:** `poweroff` does **not** stop Vast.ai billing — you must call Vast.ai's stop/destroy CLI (`--idle-shutdown-cmd "vastai stop instance <ID>"` or `destroy`), which requires placing your `VASTAI_API_KEY` on a third-party rented host. For stricter security, keep `VASTAI_API_KEY` off the host and stop/destroy from your own machine or CI job once `audit.jsonl` records `idle_shutdown:<N>m` (or `/health` stops responding).
