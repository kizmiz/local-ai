# Local AI Deployment Toolkit (Colab & GCP VM)

Deploy **Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`)** or any Hugging Face model onto a **Google Colab G4** runtime or **GCP GPU VM** with automatic GPU detection, `sm_120` Blackwell flags, OpenAI-compatible serving, optional Cloudflare HTTPS tunneling, and a 20-agent concurrency benchmark.

> **Intended scope:** This toolkit is meant for **small, trusted teams** (e.g., ~20 internal users/agents on a private VPC, Tailscale, or ephemeral tunnel). It is **not** a substitute for a full multi-tenant gateway, WAF, or content-moderation layer for untrusted public traffic.

## Files

- [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) — Complete architecture documentation with Mermaid diagrams, design decisions, live Colab L4 test findings, security model/limitations, and CLI reference.
- [docs/BENCHMARK_128K.md](./docs/BENCHMARK_128K.md) — Live 1–20 concurrent user × ~115K context benchmark report + chart for Muse Glimmer 1.5 NVFP4 on RTX PRO 6000 Blackwell (Vast.ai).
- [mcp_server.py](./mcp_server.py) — Stdlib-only stdio MCP server exposing deployment, status, key management, benchmark, and Pi setup tools to any MCP-compatible agent.
- [skills/local-ai-deploy/SKILL.md](./skills/local-ai-deploy/SKILL.md) — Standard Agent Skill (`SKILL.md`) for Pi, Claude Code, Antigravity, Codex, Gemini CLI, and compatible agents.
- [package.json](./package.json) / [.claude-plugin/plugin.json](./.claude-plugin/plugin.json) / [.mcp.json](./.mcp.json) — One-command plugin manifests across agent hosts.
- [deploy_hf.py](./deploy_hf.py) — Single-file stdlib CLI that detects the environment/GPU, builds tuned `sglang` or `vllm` flags, optionally installs the engine, stages cached weights, exposes a tunnel on Colab, waits for `/health`, and can push/launch remotely on any GCP VM via `gcloud`.
- [key_manager.py](./key_manager.py) — Stdlib SQLite API-key manager, **Web UI (`/keys`)**, SSH CLI (`issue` / `list` / `revoke`), and streaming OpenAI-compatible auth proxy (stores only SHA-256 key hashes).
- [Dockerfile](./Dockerfile) / [compose.yaml](./compose.yaml) — One-command Docker Compose stack bundling the digest-pinned Muse Glimmer 1.5 SGLang container (no published ports) behind the containerized `key_manager.py` proxy on `127.0.0.1:30000`.
- [deploy_colab.ipynb](./deploy_colab.ipynb) — Ready-to-upload Colab G4 notebook calling `deploy_hf.py` and `benchmark_agents.py`.
- [benchmark_agents.py](./benchmark_agents.py) — Stdlib concurrent load tester simulating N agents sharing an identical system prompt prefix (reports aggregate TPS, per-agent TPS, TTFT p50/p95).

## Install as a Plugin on Any Agent

This repository works out of the box as an **Agent Skill** + **zero-dependency stdio MCP server** (`plan_deploy`, `deploy_model`, `get_endpoint_status`, `issue_api_key`, `list_api_keys`, `revoke_api_key`, `benchmark_endpoint`, `configure_pi`).

### Pi Coding Agent
```bash
pi install git:github.com/kizmiz/local-ai
pi mcp add local-ai -- python3 /absolute/path/to/local-ai/mcp_server.py
```

### Claude Code / Cursor / VS Code / Any MCP Host
Add [`.mcp.json`](./.mcp.json) (replacing `./mcp_server.py` with the absolute path to your clone) or load the repo directly as a Claude Code plugin via [`.claude-plugin/plugin.json`](./.claude-plugin/plugin.json).

### Antigravity / Codex / Gemini CLI / Any Agent Skills Host
Copy or symlink [`skills/local-ai-deploy/`](./skills/local-ai-deploy/) into your agent's skills directory (e.g. `~/.gemini/antigravity/skills/` or `~/.agents/skills/`).

## Quickstart: One-Command Docker Compose (Any GPU Host with Docker + NVIDIA Container Toolkit)

```bash
INTERNAL_API_KEY="$(openssl rand -hex 24)" \
KEY_MANAGER_ADMIN_TOKEN="$(openssl rand -hex 24)" \
docker compose up -d

# Issue / list / revoke keys
docker compose exec key-manager issue --name alice
docker compose exec key-manager list
docker compose exec key-manager revoke alice
```

SGLang stays private on the internal Compose network (zero published ports) and `key-manager` binds only to **`127.0.0.1:30000`** (SSH-tunnel / SSM / IAP ready). Defaults match our 10-engineer benchmark (`262144` context, `bf16` KV cache, DFlash-2 ON); override via env vars (`CONTEXT_LENGTH`, `MAX_RUNNING_REQUESTS`, `MEM_FRACTION`, `HOST_PORT`, `RATE_LIMIT_RPM`, `IDLE_SHUTDOWN_MINUTES`, `HF_TOKEN`).

*(Note: `IDLE_SHUTDOWN_MINUTES` inside Compose stops `key-manager` only — `docker.sock` is intentionally not mounted. Use `deploy_hf.py --idle-shutdown-minutes` on the host when you want automatic `docker stop` or VM poweroff.)*

## Quickstart: Google Colab (G4 / RTX PRO 6000 96 GB)

1. Open [deploy_colab.ipynb](./deploy_colab.ipynb) in Colab and select **G4 GPU**.
2. Upload `deploy_hf.py` and `benchmark_agents.py` when prompted in cell 3.
3. Run all cells — you'll get a `https://*.trycloudflare.com/v1` OpenAI base URL + generated bearer `API_KEY` + 20-agent benchmark output.

## Quickstart: Directly on a GCP GPU VM

```bash
export INFERENCE_API_KEY="replace-with-strong-secret"
python3 deploy_hf.py \
  --model meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --engine sglang \
  --concurrency 20 \
  --smoke-test
```

To expose safely without opening a firewall port, add `--tunnel cloudflared` (or keep port `30000` private and use SSH forwarding / Tailscale).

## Quickstart: Vast.ai / Any SSH GPU Host

```bash
# Directly using the SSH host & port from Vast.ai
python3 deploy_hf.py \
  --ssh-host root@ssh4.vast.ai \
  --ssh-port 12345 \
  --model meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --key-manager \
  --smoke-test \
  --background

# Or using a Vast.ai instance ID (requires `vastai` CLI)
python3 deploy_hf.py \
  --vast-instance 155323 \
  --key-manager \
  --smoke-test \
  --background
```

Vast.ai containers run **natively** by default (`--runtime auto` → `native`, avoiding Docker-in-Docker) and store persistent state in `/workspace/local-ai` when `/workspace` is writable.

## Quickstart: Push Remotely to an Existing GCP VM

```bash
python3 deploy_hf.py \
  --gcp-instance my-g4-vm \
  --gcp-zone us-central1-a \
  --model meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --api-key "replace-with-strong-secret" \
  --smoke-test \
  --background
```

## Quickstart: Push Remotely to an Existing AWS EC2 GPU Instance

```bash
python3 deploy_hf.py \
  --aws-instance i-0123456789abcdef0 \
  --aws-region us-east-1 \
  --ssh-key ~/.ssh/my-key.pem \
  --model meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --concurrency 10 \
  --key-manager \
  --smoke-test \
  --background
```

AWS EC2 instances are auto-detected (DMI / hypervisor metadata), default to SSH user `ubuntu` (override with `--ssh-user ec2-user` on Amazon Linux), run the digest-pinned Muse Glimmer 1.5 Docker image (`--runtime auto` → `docker`), and store state in `/var/lib/local-ai` (or `~/.local/share/local-ai`).

## Connecting via SSH Tunnel (Default Outside Colab — Zero Public Exposure)

`deploy_hf.py` now defaults to **`--host 127.0.0.1`** (and **`--tunnel none`** outside Colab), so **neither SGLang (`127.0.0.1:30001`) nor `key_manager.py` (`127.0.0.1:30000`) is exposed to the internet**, and there are **zero Cloudflare 100s idle socket drops**.

- **Vast.ai / any SSH host:**
  ```bash
  ssh -N -L 30000:127.0.0.1:30000 \
    -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes \
    -p <SSH_PORT> root@<SSH_HOST>
  ```
- **GCP VM (works with no public IP via IAP):**
  ```bash
  gcloud compute ssh <VM_NAME> --zone <ZONE> --tunnel-through-iap -- \
    -N -L 30000:127.0.0.1:30000 \
    -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes
  ```
- **AWS EC2 (zero open inbound ports via SSM):**
  ```bash
  aws ssm start-session --target <INSTANCE_ID> \
    --document-name AWS-StartPortForwardingSession \
    --parameters '{"portNumber":["30000"],"localPortNumber":["30000"]}'
  ```
- Everyone points their client / Pi at **`http://127.0.0.1:30000/v1`** (and opens **`http://127.0.0.1:30000/keys`** for the Key Manager UI) using their individual `lai-...` Bearer key.
- **Sharing safely with teammates (no shell access):** Add their public key to a dedicated SSH user's `authorized_keys` prefixed with:
  ```text
  no-pty,no-agent-forwarding,no-X11-forwarding,permitopen="127.0.0.1:30000" ssh-ed25519 AAAA... teammate@laptop
  ```

*(Pass `--tunnel cloudflared` explicitly if you want a temporary public HTTPS quick tunnel; Colab enables it automatically since Colab has no inbound SSH.)*

## Common Customizations

- **Any other HF model:** `--model Qwen/Qwen3-32B-FP8`
- **Switch engine to vLLM:** `--engine vllm`
- **Enable DFlash speculative decoding on Muse Glimmer 1.5** (helps single-stream / low concurrency; benchmark before using at 20 concurrent): `--dflash`
- **Preview exact flags without executing:** `--dry-run` (plus `--gpu-name`, `--gpu-vram-gb`, `--gpu-cc` to simulate hardware)
- **Adjust Muse Glimmer reasoning effort per request** (client payload):
  ```json
  { "extra_body": { "chat_template_kwargs": { "reasoning_effort": "medium" } } }
  ```

## Authentication & Request Queueing

### Single-key mode (default)
- **API key auth is enabled by default on Colab tunnels and GCP VMs.** If you don't set `--api-key` / `INFERENCE_API_KEY`, `deploy_hf.py` auto-generates a strong Bearer key and saves it to `/tmp/local-ai-deploy/endpoint.json` (`chmod 600`). Pass `--no-auth` only for trusted private networks.
- **SGLang admin routes** (e.g., cache flush / weight reload) are locked down with `--admin-api-key` (defaults to `--api-key`, or override via `SGLANG_ADMIN_API_KEY`).

### Per-user / per-agent keys via Web UI or SSH (`--key-manager`)
Launch with `--key-manager` so SGLang/vLLM stays bound privately on `127.0.0.1:30001` and [key_manager.py](./key_manager.py) fronts port `30000` (with SSE streaming pass-through, request counts, and instant revocation):

```bash
python3 deploy_hf.py \
  --model meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --engine sglang \
  --concurrency 20 \
  --key-manager \
  --smoke-test
```

- **Web UI:** Open `http://<VM_IP>:30000/keys` (or `<tunnel-url>/keys`, or forward privately with `ssh -L 30000:127.0.0.1:30000 <vm>`), enter the **UI Admin Token** printed at launch (also in `/tmp/local-ai-deploy/endpoint.json`), and issue/revoke labeled keys. Raw keys are shown once; only SHA-256 hashes are stored in `keys.db` (`chmod 600`).
- **CLI over SSH:**
  ```bash
  python3 key_manager.py --db /tmp/local-ai-deploy/keys.db issue --name agent-01
  python3 key_manager.py --db /tmp/local-ai-deploy/keys.db list
  python3 key_manager.py --db /tmp/local-ai-deploy/keys.db revoke agent-01
  ```

### Built-in queueing & smoke test
- **Built-in hardening in `key_manager.py`:**
  - **Max request body cap:** `--max-body-bytes` (default `10 MiB`, returns HTTP `413`; rejects malformed/negative `Content-Length` with `400`).
  - **Per-key rate limiting:** `--rate-limit-rpm` sliding window (default `120 req/min/key`, returns HTTP `429` with `Retry-After`; `0` disables).
  - **Admin-token brute-force lockout:** Locks out a client IP (`CF-Connecting-IP` or socket IP) for `60s` (`HTTP 429`) after `5` failed admin auth attempts.
  - **Metadata-only JSONL audit log:** `--audit-log <work_dir>/audit.jsonl` (enabled automatically by `deploy_hf.py --key-manager`). Records timestamp, IP, key ID/name, route, status, and latency — never prompt text or raw API keys.
  - **Automatic persistent `--work-dir`:** On Colab, state lives in `/tmp/local-ai-deploy`. Outside Colab (`gcp`/`vm`), `deploy_hf.py` automatically selects `/var/lib/local-ai` when writable (falling back to `~/.local/share/local-ai` for non-root users) so `keys.db`, `endpoint.json`, and `audit.jsonl` survive reboots. Keep port `30000` behind TLS or a private network (Tailscale / VPC / SSH tunnel).
- **Built-in queueing:** SGLang exposes OpenAI-compatible routes (`/v1/chat/completions`, `/v1/models`) and queues overflow requests internally when active requests hit `--max-running-requests` (default `28` for `--concurrency 20`), promoting queued requests dynamically with `--schedule-policy lpm`.
- **`--smoke-test`** checks both that an unauthenticated `/v1/models` call is rejected (`401`/`403`) and that an authenticated completion succeeds. (With `--key-manager`, it issues a temporary test key and revokes it afterward.)

## Connecting Pi (`>=128K` context + auto-compaction at ~`100K`)

Pi reads custom providers from **`~/.pi/agent/models.json`** (not project `.pi/models.json`) and requires all four `cost` fields:

```json
{
  "$schema": "https://pi.dev/schemas/models.schema.json",
  "providers": {
    "local-ai": {
      "baseUrl": "https://<YOUR_ENDPOINT>/v1",
      "api": "openai-completions",
      "apiKey": "$LOCAL_AI_API_KEY",
      "models": [
        {
          "id": "Muse-Glimmer-1.5-30B-NVFP4",
          "name": "Muse Glimmer 1.5 (Colab/GCP G4)",
          "contextWindow": 131072,
          "maxTokens": 8192,
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }
        }
      ]
    }
  }
}
```

In **`~/.pi/agent/settings.json`**, set `reserveTokens = 131072 - 100000 = 31072` so automatic compaction triggers at **~100K tokens used** while keeping the most recent 20K tokens verbatim:

```json
{
  "compaction": {
    "enabled": true,
    "reserveTokens": 31072,
    "keepRecentTokens": 20000,
    "modelOverrides": {
      "local-ai/Muse-Glimmer-1.5-30B-NVFP4": {
        "reserveTokens": 31072,
        "keepRecentTokens": 20000
      }
    }
  }
}
```

Verify with `pi --list-models`.

## Why Muse Glimmer 1.5 Fits 20 Agents So Well

`Muse-Glimmer-1.5-30B` uses a hybrid **3:1 local (window 2,048) / global** attention layout with **only 2 KV heads** (`head_dim=128`, 13 global layers). Even with a **BF16 KV cache**, global KV memory is only **~13 KiB/token** (plus a tiny fixed ~80 MiB/request for the 39 local SWA layers)—so a single 96 GB RTX PRO 6000 serves 20 concurrent agents with 128K context headroom without FP8 KV precision risk.

### Pinned SGLang Development Builds
- **GCP / other VMs (`--runtime auto` → `docker`):** Uses digest-pinned `lmsysorg/sglang:dev-muse-glimmer-15@sha256:b3bf08e765265b5e5e49a33d1f04e3d335a04dc5b46076f66043c7ab0383e587` (pulls before the health timeout starts; override with `--docker-image` or `--runtime native`).
- **Colab (`--runtime auto` → `native`):** Installs SGLang from pinned commit `871b8b40bbc70334b8384e1d7f8f60dcc05a7b00`.
- **Muse Glimmer 1.5 SGLang defaults:** BF16 KV cache, `mem-fraction-static 0.85`, `--language-model-only` (for NVFP4, skips the 1.8B ViT vision encoder), no `flashinfer` overrides, and with `--dflash`: `16` draft tokens + BF16 draft KV cache (keeps `131072` context unless overridden with `--context-length 65536`).

## License

This toolkit is licensed under the [Apache License 2.0](./LICENSE). Deployed model weights remain subject to their own licenses and usage policies (for example, `meta-models/Muse-Glimmer-1.5-30B-NVFP4` is released under Apache 2.0 plus the Muse Glimmer Usage Policy).
