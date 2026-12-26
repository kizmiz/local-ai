#!/usr/bin/env python3
"""Stdlib-only stdio MCP server exposing local-ai deployment and key-management tools.

Works with any MCP-compatible agent (Pi, Claude Code, Cursor, VS Code, Antigravity, etc.)
with zero third-party Python dependencies.

Register in Pi:
  pi mcp add local-ai -- python3 /path/to/local-ai/mcp_server.py

Or in any mcp.json:
  {"mcpServers": {"local-ai": {"command": "python3", "args": ["/path/to/local-ai/mcp_server.py"]}}}
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
DEPLOY_SCRIPT = SCRIPT_DIR / "deploy_hf.py"
KEY_MANAGER_SCRIPT = SCRIPT_DIR / "key_manager.py"
BENCHMARK_SCRIPT = SCRIPT_DIR / "benchmark_agents.py"
PROTOCOL_VERSION = "2024-11-05"


def _default_work_dir() -> str:
    if Path("/content").exists():
        return "/tmp/local-ai-deploy"
    preferred = Path("/var/lib/local-ai")
    if (preferred.exists() and os.access(preferred, os.W_OK)) or (
        not preferred.exists() and os.access(preferred.parent, os.W_OK)
    ):
        return str(preferred)
    return str(Path.home() / ".local" / "share" / "local-ai")


def _run_py(script: Path, args: List[str], timeout: int = 180) -> Dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, str(script)] + args,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


TOOLS: List[Dict[str, Any]] = [
    {
        "name": "plan_deploy",
        "description": "Dry-run deployment plan showing exact SGLang/vLLM flags, context length, KV cache dtype, and tunnel commands without executing anything.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "description": "Hugging Face repo ID (default: meta-models/Muse-Glimmer-1.5-30B-NVFP4)."},
                "engine": {"type": "string", "enum": ["sglang", "vllm"], "default": "sglang"},
                "runtime": {"type": "string", "enum": ["auto", "native", "docker"], "default": "auto"},
                "docker_image": {"type": "string", "description": "Optional Docker image override when runtime=docker."},
                "target": {"type": "string", "enum": ["auto", "colab", "vast", "gcp", "aws", "vm"], "default": "auto"},
                "concurrency": {"type": "integer", "default": 20},
                "context_length": {"type": "integer", "description": "Optional override (defaults to >=131072 on 80GB+ GPUs)."},
                "key_manager": {"type": "boolean", "default": True},
                "dflash": {"type": "boolean", "description": "Enable/disable DFlash speculative decoding (omit for auto: ON for Muse Glimmer 1.5 SGLang when concurrency <= 10)."},
                "idle_shutdown_minutes": {"type": "number", "default": 0, "description": "Auto-stop after N idle minutes without /v1/* traffic (0 disables; requires key_manager)."},
                "idle_shutdown_cmd": {"type": "string", "description": "Optional command run on idle shutdown after stopping the engine."},
                "gpu_name": {"type": "string"},
                "gpu_vram_gb": {"type": "number"},
                "gpu_cc": {"type": "string", "description": "Compute capability, e.g. 12.0 or 8.9"},
                "gcp_instance": {"type": "string"},
                "gcp_zone": {"type": "string"},
                "aws_instance": {"type": "string", "description": "AWS EC2 instance ID (resolved via aws ec2 describe-instances)."},
                "aws_region": {"type": "string"},
                "aws_profile": {"type": "string"},
                "vast_instance": {"type": "string", "description": "Vast.ai instance ID (resolved via vastai ssh-url)."},
                "ssh_host": {"type": "string", "description": "SSH host or user@host (e.g. root@ssh4.vast.ai)."},
                "ssh_port": {"type": "integer", "default": 22},
                "ssh_key": {"type": "string"},
            },
        },
    },
    {
        "name": "deploy_model",
        "description": "Deploy a Hugging Face model locally, on Colab, or remotely onto an existing GCP VM via gcloud. Defaults to SGLang, 20 concurrent agents, >=128K context on 80GB+ GPUs, and key_manager.py auth proxy + /keys UI.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "default": "meta-models/Muse-Glimmer-1.5-30B-NVFP4"},
                "engine": {"type": "string", "enum": ["sglang", "vllm"], "default": "sglang"},
                "runtime": {"type": "string", "enum": ["auto", "native", "docker"], "default": "auto"},
                "docker_image": {"type": "string"},
                "concurrency": {"type": "integer", "default": 20},
                "context_length": {"type": "integer"},
                "kv_cache_dtype": {"type": "string", "default": "auto"},
                "key_manager": {"type": "boolean", "default": True},
                "dflash": {"type": "boolean", "description": "Enable/disable DFlash speculative decoding (omit for auto: ON for Muse Glimmer 1.5 SGLang when concurrency <= 10)."},
                "idle_shutdown_minutes": {"type": "number", "default": 0, "description": "Auto-stop after N idle minutes without /v1/* traffic (0 disables; requires key_manager)."},
                "idle_shutdown_cmd": {"type": "string", "description": "Optional command run on idle shutdown after stopping the engine."},
                "install": {"type": "boolean", "default": False},
                "tunnel": {"type": "string", "enum": ["auto", "none", "cloudflared"], "default": "auto"},
                "smoke_test": {"type": "boolean", "default": True},
                "background": {"type": "boolean", "default": True},
                "work_dir": {"type": "string"},
                "gcp_instance": {"type": "string"},
                "gcp_zone": {"type": "string", "default": "us-central1-a"},
                "gcp_project": {"type": "string"},
                "aws_instance": {"type": "string"},
                "aws_region": {"type": "string"},
                "aws_profile": {"type": "string"},
                "vast_instance": {"type": "string"},
                "ssh_host": {"type": "string"},
                "ssh_port": {"type": "integer", "default": 22},
                "ssh_key": {"type": "string"},
            },
        },
    },
    {
        "name": "get_endpoint_status",
        "description": "Read endpoint.json from work_dir and probe live /health status (local and public URL).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "work_dir": {"type": "string", "description": "State directory (auto-detected if omitted)."},
            },
        },
    },
    {
        "name": "issue_api_key",
        "description": "Issue a new per-user or per-agent Bearer API key (SHA-256 hash stored in SQLite; raw key returned once).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Label for the user or agent."},
                "db": {"type": "string", "description": "Optional path to keys.db."},
            },
            "required": ["name"],
        },
    },
    {
        "name": "list_api_keys",
        "description": "List issued API keys with prefix, status, request count, and last used timestamp.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "db": {"type": "string", "description": "Optional path to keys.db."},
            },
        },
    },
    {
        "name": "revoke_api_key",
        "description": "Immediately revoke an API key by ID or exact name.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Key ID or exact name."},
                "db": {"type": "string", "description": "Optional path to keys.db."},
            },
            "required": ["target"],
        },
    },
    {
        "name": "benchmark_endpoint",
        "description": "Run a concurrent agent-style SSE load test (shared system prompt prefix) and return TPS and TTFT p50/p95.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "base_url": {"type": "string"},
                "model": {"type": "string"},
                "api_key": {"type": "string"},
                "concurrency": {"type": "integer", "default": 20},
                "max_tokens": {"type": "integer", "default": 256},
                "shared_prefix_chars": {"type": "integer", "default": 16000},
                "warmup": {"type": "boolean", "default": True},
            },
            "required": ["base_url", "model"],
        },
    },
    {
        "name": "configure_pi",
        "description": "Configure Pi coding agent (~/.pi/agent/models.json and ~/.pi/agent/settings.json) with >=128K context and automatic compaction at ~100K tokens.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "base_url": {"type": "string", "description": "OpenAI-compatible base URL ending in /v1."},
                "model_id": {"type": "string", "description": "Served model name (e.g. Muse-Glimmer-1.5-30B-NVFP4)."},
                "api_key": {"type": "string", "description": "Bearer key literal or $ENV_VAR reference (default: $LOCAL_AI_API_KEY)."},
                "provider_name": {"type": "string", "default": "local-ai"},
                "display_name": {"type": "string"},
                "context_window": {"type": "integer", "default": 131072},
                "max_tokens": {"type": "integer", "default": 8192},
                "compact_at_tokens": {"type": "integer", "default": 100000},
                "keep_recent_tokens": {"type": "integer", "default": 20000},
            },
            "required": ["base_url", "model_id"],
        },
    },
]


def _resolve_db(args: Dict[str, Any]) -> str:
    return args.get("db") or str(Path(_default_work_dir()) / "keys.db")


def _probe_health(url: str) -> Optional[int]:
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status
    except Exception:
        return None


def _call_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name == "plan_deploy":
        cmd = ["--dry-run"]
        if args.get("model"):
            cmd += ["--model", args["model"]]
        if args.get("engine"):
            cmd += ["--engine", args["engine"]]
        if args.get("runtime"):
            cmd += ["--runtime", args["runtime"]]
        if args.get("docker_image"):
            cmd += ["--docker-image", args["docker_image"]]
        if args.get("target"):
            cmd += ["--target", args["target"]]
        if args.get("concurrency") is not None:
            cmd += ["--concurrency", str(args["concurrency"])]
        if args.get("context_length"):
            cmd += ["--context-length", str(args["context_length"])]
        if args.get("runtime"):
            cmd += ["--runtime", args["runtime"]]
        if args.get("docker_image"):
            cmd += ["--docker-image", args["docker_image"]]
        if args.get("key_manager", True):
            cmd.append("--key-manager")
        if args.get("dflash") is True:
            cmd.append("--dflash")
        elif args.get("dflash") is False:
            cmd.append("--no-dflash")
        if args.get("idle_shutdown_minutes"):
            cmd += ["--idle-shutdown-minutes", str(args["idle_shutdown_minutes"])]
        if args.get("idle_shutdown_cmd"):
            cmd += ["--idle-shutdown-cmd", args["idle_shutdown_cmd"]]
        if args.get("gpu_name"):
            cmd += ["--gpu-name", args["gpu_name"]]
        if args.get("gpu_vram_gb") is not None:
            cmd += ["--gpu-vram-gb", str(args["gpu_vram_gb"])]
        if args.get("gpu_cc"):
            cmd += ["--gpu-cc", args["gpu_cc"]]
        if args.get("gcp_instance"):
            cmd += ["--gcp-instance", args["gcp_instance"]]
        if args.get("gcp_zone"):
            cmd += ["--gcp-zone", args["gcp_zone"]]
        if args.get("aws_instance"):
            cmd += ["--aws-instance", str(args["aws_instance"])]
        if args.get("aws_region"):
            cmd += ["--aws-region", args["aws_region"]]
        if args.get("aws_profile"):
            cmd += ["--aws-profile", args["aws_profile"]]
        if args.get("vast_instance"):
            cmd += ["--vast-instance", str(args["vast_instance"])]
        if args.get("ssh_host"):
            cmd += ["--ssh-host", args["ssh_host"]]
        if args.get("ssh_port"):
            cmd += ["--ssh-port", str(args["ssh_port"])]
        if args.get("ssh_key"):
            cmd += ["--ssh-key", args["ssh_key"]]
        return _run_py(DEPLOY_SCRIPT, cmd, timeout=60)

    if name == "deploy_model":
        cmd: List[str] = [
            "--model", args.get("model", "meta-models/Muse-Glimmer-1.5-30B-NVFP4"),
            "--engine", args.get("engine", "sglang"),
            "--concurrency", str(args.get("concurrency", 20)),
            "--kv-cache-dtype", args.get("kv_cache_dtype", "auto"),
            "--tunnel", args.get("tunnel", "auto"),
        ]
        if args.get("context_length"):
            cmd += ["--context-length", str(args["context_length"])]
        if args.get("runtime"):
            cmd += ["--runtime", args["runtime"]]
        if args.get("docker_image"):
            cmd += ["--docker-image", args["docker_image"]]
        if args.get("key_manager", True):
            cmd.append("--key-manager")
        if args.get("dflash") is True:
            cmd.append("--dflash")
        elif args.get("dflash") is False:
            cmd.append("--no-dflash")
        if args.get("idle_shutdown_minutes"):
            cmd += ["--idle-shutdown-minutes", str(args["idle_shutdown_minutes"])]
        if args.get("idle_shutdown_cmd"):
            cmd += ["--idle-shutdown-cmd", args["idle_shutdown_cmd"]]
        if args.get("install"):
            cmd.append("--install")
        if args.get("smoke_test", True):
            cmd.append("--smoke-test")
        if args.get("background", True):
            cmd.append("--background")
        if args.get("work_dir"):
            cmd += ["--work-dir", args["work_dir"]]
        if args.get("gcp_instance"):
            cmd += ["--gcp-instance", args["gcp_instance"], "--gcp-zone", args.get("gcp_zone", "us-central1-a")]
        if args.get("gcp_project"):
            cmd += ["--gcp-project", args["gcp_project"]]
        if args.get("aws_instance"):
            cmd += ["--aws-instance", str(args["aws_instance"])]
        if args.get("aws_region"):
            cmd += ["--aws-region", args["aws_region"]]
        if args.get("aws_profile"):
            cmd += ["--aws-profile", args["aws_profile"]]
        if args.get("vast_instance"):
            cmd += ["--vast-instance", str(args["vast_instance"])]
        if args.get("ssh_host"):
            cmd += ["--ssh-host", args["ssh_host"]]
        if args.get("ssh_port"):
            cmd += ["--ssh-port", str(args["ssh_port"])]
        if args.get("ssh_key"):
            cmd += ["--ssh-key", args["ssh_key"]]
        return _run_py(DEPLOY_SCRIPT, cmd, timeout=1200)

    if name == "get_endpoint_status":
        work_dir = Path(args.get("work_dir") or _default_work_dir())
        meta_path = work_dir / "endpoint.json"
        if not meta_path.exists():
            return {"found": False, "work_dir": str(work_dir), "message": f"No endpoint.json at {meta_path}"}
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        local_health = None
        if meta.get("local_base_url"):
            local_health = _probe_health(meta["local_base_url"].replace("/v1", "/health"))
        # Redact sensitive admin token from status output
        safe_meta = {k: ("***" if "token" in k or k == "api_key" else v) for k, v in meta.items()}
        return {"found": True, "local_health_http": local_health, "endpoint": safe_meta}

    if name == "issue_api_key":
        res = _run_py(KEY_MANAGER_SCRIPT, ["--db", _resolve_db(args), "issue", "--name", args["name"], "--json"])
        if res["returncode"] == 0:
            return json.loads(res["stdout"])
        return res

    if name == "list_api_keys":
        res = _run_py(KEY_MANAGER_SCRIPT, ["--db", _resolve_db(args), "list", "--json"])
        if res["returncode"] == 0:
            return {"keys": json.loads(res["stdout"])}
        return res

    if name == "revoke_api_key":
        return _run_py(KEY_MANAGER_SCRIPT, ["--db", _resolve_db(args), "revoke", args["target"]])

    if name == "benchmark_endpoint":
        cmd = [
            "--base-url", args["base_url"],
            "--model", args["model"],
            "--concurrency", str(args.get("concurrency", 20)),
            "--max-tokens", str(args.get("max_tokens", 256)),
            "--shared-prefix-chars", str(args.get("shared_prefix_chars", 16000)),
        ]
        if args.get("api_key"):
            cmd += ["--api-key", args["api_key"]]
        if args.get("warmup", True):
            cmd.append("--warmup")
        return _run_py(BENCHMARK_SCRIPT, cmd, timeout=600)

    if name == "configure_pi":
        pi_dir = Path.home() / ".pi" / "agent"
        pi_dir.mkdir(parents=True, exist_ok=True)
        models_path = pi_dir / "models.json"
        settings_path = pi_dir / "settings.json"

        provider = args.get("provider_name", "local-ai")
        model_id = args["model_id"]
        ctx = int(args.get("context_window", 131072))
        compact_at = int(args.get("compact_at_tokens", 100000))
        keep_recent = int(args.get("keep_recent_tokens", 20000))
        reserve = max(0, ctx - compact_at)

        models_data = json.loads(models_path.read_text(encoding="utf-8")) if models_path.exists() else {}
        models_data.setdefault("$schema", "https://pi.dev/schemas/models.schema.json")
        models_data.setdefault("providers", {})[provider] = {
            "baseUrl": args["base_url"].rstrip("/"),
            "api": "openai-completions",
            "apiKey": args.get("api_key") or "$LOCAL_AI_API_KEY",
            "models": [
                {
                    "id": model_id,
                    "name": args.get("display_name") or model_id,
                    "contextWindow": ctx,
                    "maxTokens": int(args.get("max_tokens", 8192)),
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                }
            ],
        }
        models_path.write_text(json.dumps(models_data, indent=2) + "\n", encoding="utf-8")
        try:
            models_path.chmod(0o600)
        except OSError:
            pass

        settings_data = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else {}
        settings_data.setdefault("$schema", "https://pi.dev/schemas/settings.schema.json")
        comp = settings_data.setdefault("compaction", {})
        comp["enabled"] = True
        comp.setdefault("modelOverrides", {})[f"{provider}/{model_id}"] = {
            "reserveTokens": reserve,
            "keepRecentTokens": keep_recent,
        }
        settings_path.write_text(json.dumps(settings_data, indent=2) + "\n", encoding="utf-8")
        return {
            "models_json": str(models_path),
            "settings_json": str(settings_path),
            "provider": provider,
            "model_id": model_id,
            "context_window": ctx,
            "reserve_tokens": reserve,
            "compacts_around_tokens": ctx - reserve,
        }

    raise ValueError(f"Unknown tool: {name}")


def _send(msg: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}})
            continue

        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        # Notifications have no id and expect no reply
        if req_id is None:
            continue

        try:
            if method == "initialize":
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": PROTOCOL_VERSION,
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "local-ai", "version": "0.1.0"},
                        },
                    }
                )
            elif method == "ping":
                _send({"jsonrpc": "2.0", "id": req_id, "result": {}})
            elif method == "tools/list":
                _send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
            elif method == "tools/call":
                tname = params.get("name", "")
                targs = params.get("arguments") or {}
                try:
                    out = _call_tool(tname, targs)
                    is_err = isinstance(out, dict) and out.get("returncode", 0) != 0
                    _send(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [{"type": "text", "text": json.dumps(out, indent=2)}],
                                "isError": is_err,
                            },
                        }
                    )
                except Exception as exc:
                    _send(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [{"type": "text", "text": f"Error: {exc}"}],
                                "isError": True,
                            },
                        }
                    )
            else:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Method not found: {method}"},
                    }
                )
        except Exception as exc:
            _send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": str(exc)}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
