#!/usr/bin/env python3
"""Deploy any Hugging Face LLM on a GCP VM, Google Colab runtime, or local GPU.

Defaults are tuned for high-throughput serving of 20 concurrent agents on an
NVIDIA RTX PRO 6000 Blackwell (Colab G4 / GCP G4, 96 GB, sm_120) running
meta-models/Muse-Glimmer-1.5-30B-NVFP4 via SGLang (or vLLM).

Examples:
  # Local on the GPU VM or Colab runtime (auto-detects GPU & environment)
  python3 deploy_hf.py

  # Any other Hugging Face model with vLLM
  python3 deploy_hf.py --model Qwen/Qwen3-32B-FP8 --engine vllm --concurrency 20

  # Enable DFlash speculative decoding for Muse Glimmer 1.5 (best for low concurrency)
  python3 deploy_hf.py --dflash

  # Preview exact install/launch/tunnel commands without running anything
  python3 deploy_hf.py --dry-run --gpu-name "NVIDIA RTX PRO 6000 Blackwell" \
      --gpu-vram-gb 96 --gpu-cc 12.0 --engine sglang

  # Push and launch remotely on an existing GCP VM via gcloud
  python3 deploy_hf.py --gcp-instance my-gpu-vm --gcp-zone us-central1-a \
      --model meta-models/Muse-Glimmer-1.5-30B-NVFP4 --api-key YOUR_SECRET_KEY
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

DEFAULT_MODEL = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
DEFAULT_DFLASH_DRAFTER = "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
DEFAULT_PORT = 30000
MUSE_GLIMMER_SGLANG_COMMIT = "871b8b40bbc70334b8384e1d7f8f60dcc05a7b00"
MUSE_GLIMMER_SGLANG_IMAGE = (
    "lmsysorg/sglang:dev-muse-glimmer-15@"
    "sha256:b3bf08e765265b5e5e49a33d1f04e3d335a04dc5b46076f66043c7ab0383e587"
)


@dataclass
class GPUInfo:
    name: str
    vram_gb: float
    compute_cap: Tuple[int, int]
    count: int = 1

    @property
    def sm(self) -> int:
        return self.compute_cap[0] * 10 + self.compute_cap[1]

    @property
    def is_blackwell_workstation(self) -> bool:
        return self.sm == 120 or self.sm == 121

    @property
    def is_blackwell(self) -> bool:
        return self.compute_cap[0] >= 10

    @property
    def supports_fp8_kv(self) -> bool:
        # Default FP8 KV cache on Hopper (sm_90) and Blackwell (sm_100/120+);
        # Ada (sm_89) Triton attention kernels can reject fp8e4nv dot operands.
        return self.sm >= 90

    @property
    def supports_nvfp4(self) -> bool:
        return self.compute_cap[0] >= 10


@dataclass
class DeployPlan:
    target: str
    runtime: str
    engine: str
    model: str
    served_model_name: str
    gpu: Optional[GPUInfo]
    tp_size: int
    context_length: int
    max_running_requests: int
    kv_cache_dtype: str
    mem_fraction: float
    chunked_prefill_size: int
    dflash: bool = False
    docker_image: Optional[str] = None
    docker_container: Optional[str] = None
    env: Dict[str, str] = field(default_factory=dict)
    command: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def log(msg: str) -> None:
    print(f"[deploy_hf] {msg}", flush=True)


def run_cmd(
    cmd: Sequence[str],
    *,
    check: bool = True,
    capture: bool = False,
    env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        check=check,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        env=env,
    )


def detect_target(requested: str) -> str:
    if requested != "auto":
        return requested
    if "COLAB_RELEASE_TAG" in os.environ or Path("/content").exists():
        return "colab"
    if (
        "VAST_CONTAINERLABEL" in os.environ
        or "VAST_TCP_PORT_22" in os.environ
        or Path("/etc/vast_api_key").exists()
    ):
        return "vast"
    # Cloud metadata checks via DMI / hypervisor files (fast, offline)
    dmi = Path("/sys/class/dmi/id/product_name")
    if dmi.exists():
        try:
            if "Google Compute Engine" in dmi.read_text(encoding="utf-8", errors="ignore"):
                return "gcp"
        except OSError:
            pass
    for aws_path, needle in (
        (Path("/sys/class/dmi/id/sys_vendor"), "amazon ec2"),
        (Path("/sys/class/dmi/id/bios_version"), "amazon"),
        (Path("/sys/class/dmi/id/product_version"), "amazon"),
    ):
        if aws_path.exists():
            try:
                if needle in aws_path.read_text(encoding="utf-8", errors="ignore").lower():
                    return "aws"
            except OSError:
                pass
    hv_uuid = Path("/sys/hypervisor/uuid")
    if hv_uuid.exists():
        try:
            if hv_uuid.read_text(encoding="utf-8", errors="ignore").strip().lower().startswith("ec2"):
                return "aws"
        except OSError:
            pass
    return "vm"


def detect_gpu(args: argparse.Namespace) -> Optional[GPUInfo]:
    if args.gpu_name or args.gpu_vram_gb or args.gpu_cc:
        name = args.gpu_name or "Simulated GPU"
        vram = float(args.gpu_vram_gb or 96.0)
        cc_str = args.gpu_cc or "12.0"
        major, minor = (int(x) for x in cc_str.split(".", 1))
        return GPUInfo(name=name, vram_gb=vram, compute_cap=(major, minor), count=args.gpu_count or 1)

    if not shutil.which("nvidia-smi"):
        return None

    try:
        res = run_cmd(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None

    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    if not lines:
        return None

    name, mem_mib, cc = [part.strip() for part in lines[0].split(",")]
    major_s, minor_s = (cc.split(".", 1) + ["0"])[:2]
    return GPUInfo(
        name=name,
        vram_gb=float(mem_mib) / 1024.0,
        compute_cap=(int(major_s), int(minor_s)),
        count=args.gpu_count or len(lines),
    )


def detect_is_muse_glimmer(model_id: str) -> bool:
    low = model_id.lower()
    return "muse-glimmer" in low or "muse_glimmer" in low


def detect_is_gemma4(model_id: str) -> bool:
    low = model_id.lower()
    return "gemma-4" in low or "gemma4" in low


def detect_is_nvfp4(model_id: str) -> bool:
    low = model_id.lower()
    return "nvfp4" in low or "-fp4" in low or "_fp4" in low


def detect_is_fp8(model_id: str) -> bool:
    low = model_id.lower()
    return "fp8" in low


def choose_served_name(model_id: str, override: Optional[str]) -> str:
    if override:
        return override
    # Strip org prefix and trailing -NVFP4/-FP8 only when cleaner, keeping HF tail otherwise
    tail = model_id.rstrip("/").split("/")[-1]
    return tail or model_id


def probe_help_text(cmd_prefix: Sequence[str], *, dry_run: bool) -> str:
    if dry_run:
        return ""
    if not shutil.which(cmd_prefix[0]):
        return ""
    try:
        res = run_cmd(list(cmd_prefix) + ["--help"], check=False, capture=True)
        text = (res.stdout or "") + "\n" + (res.stderr or "")
        # Ignore truncated/errored --help output (e.g. upstream argparse formatting bugs)
        if res.returncode != 0 or "--model" not in text:
            return ""
        return text
    except Exception:
        return ""


def pick_supported_parser(help_text: str, candidates: Sequence[str], flag: str) -> Optional[str]:
    """Pick the first parser name mentioned in `--help` for `flag`, else first candidate."""
    if not help_text:
        return candidates[0]
    # Look for choices near the flag name first
    idx = help_text.find(flag)
    window = help_text[idx : idx + 600] if idx != -1 else help_text
    for cand in candidates:
        if re.search(rf"(?<![A-Za-z0-9_-]){re.escape(cand)}(?![A-Za-z0-9_-])", window):
            return cand
    for cand in candidates:
        if re.search(rf"(?<![A-Za-z0-9_-]){re.escape(cand)}(?![A-Za-z0-9_-])", help_text):
            return cand
    return candidates[0]


def flag_supported(help_text: str, flag: str) -> bool:
    """Return True if `--help` is unavailable (dry-run) or mentions `flag`."""
    if not help_text:
        return True
    return flag in help_text


def auto_context_length(model_id: str, gpu: Optional[GPUInfo], concurrency: int) -> int:
    # Target at least 128K (131,072) on 80GB+ GPUs (e.g., G4 96GB / H100 / A100).
    if not gpu:
        return 131072
    total_vram = gpu.vram_gb * gpu.count
    is_muse = detect_is_muse_glimmer(model_id)
    if is_muse:
        # Muse Glimmer 1.5 uses hybrid 3:1 local(2048)/global SWA with only 2 KV heads,
        # so global KV footprint is tiny (~13 KiB/tok in BF16).
        if total_vram >= 80:
            return 131072 if concurrency >= 16 else 262144
        if total_vram >= 40:
            return 131072
        return 32768
    if total_vram >= 80:
        return 131072
    if total_vram >= 40:
        return 65536
    return 16384


def should_use_dflash(requested: Optional[bool], is_muse: bool, engine: str, concurrency: int) -> bool:
    if requested is not None:
        return bool(requested)
    # Benchmarked on 96 GB RTX PRO 6000 @ 224K ctx: DFlash-2 is 1.14-2.58x faster at 1-8 users,
    # crosses over baseline at ~12 users, and trades ~550K BF16 KV tokens for speed.
    return is_muse and engine == "sglang" and concurrency <= 10


def resolve_runtime(requested: str, target: str, engine: str, is_muse: bool) -> str:
    if requested != "auto":
        return requested
    # Inside Colab or Vast.ai containers, run natively (avoid Docker-in-Docker);
    # on bare GCP/VM hosts, use the digest-pinned dev Docker image for Muse Glimmer 1.5.
    if target not in ("colab", "vast") and engine == "sglang" and is_muse:
        return "docker"
    return "native"


def build_plan(args: argparse.Namespace, gpu: Optional[GPUInfo], target: str) -> DeployPlan:
    model = args.model
    is_muse = detect_is_muse_glimmer(model)
    is_nvfp4 = detect_is_nvfp4(model)
    is_fp8 = detect_is_fp8(model)
    runtime = resolve_runtime(args.runtime, target, args.engine, is_muse)
    docker_image: Optional[str] = None
    docker_container: Optional[str] = None
    if runtime == "docker":
        if args.engine != "sglang":
            raise SystemExit("--runtime docker is currently supported for --engine sglang.")
        docker_image = args.docker_image or (MUSE_GLIMMER_SGLANG_IMAGE if is_muse else "lmsysorg/sglang:latest")
        docker_container = f"local-ai-{args.engine}-{args.port}"

    served_name = choose_served_name(model, args.served_model_name)
    tp_size = args.tp_size or (gpu.count if gpu and gpu.count > 1 else 1)
    concurrency = max(1, args.concurrency)
    use_dflash = should_use_dflash(args.dflash, is_muse, args.engine, concurrency)
    max_running_requests = args.max_running_requests or max(concurrency, int(round(concurrency * 1.4)))
    context_length = args.context_length or auto_context_length(model, gpu, concurrency)
    chunked_prefill_size = args.chunked_prefill_size
    if args.mem_fraction is not None:
        mem_fraction = args.mem_fraction
    elif is_muse and args.engine == "sglang":
        mem_fraction = 0.85
    else:
        mem_fraction = 0.88
    num_spec_tokens = (
        args.num_speculative_tokens
        if args.num_speculative_tokens is not None
        else (16 if (is_muse and args.engine == "sglang") else 6)
    )
    notes: List[str] = []
    env: Dict[str, str] = {}

    if is_nvfp4 and gpu and not gpu.supports_nvfp4:
        notes.append(
            f"WARNING: {gpu.name} (sm_{gpu.sm}) does not have native Blackwell NVFP4 Tensor Cores. "
            "Use a BF16/FP8/AWQ checkpoint or expect slower fallback / unsupported-kernel errors."
        )

    if args.kv_cache_dtype != "auto":
        kv_dtype = args.kv_cache_dtype
    elif is_muse and args.engine == "sglang":
        # Muse Glimmer 1.5 global KV is only ~13 KiB/tok in BF16 (13 global layers, 2 KV heads).
        kv_dtype = "bf16"
    elif gpu and gpu.supports_fp8_kv:
        kv_dtype = "fp8"
    else:
        kv_dtype = "auto"

    if is_muse and args.engine == "sglang":
        if runtime == "docker":
            notes.append(f"Using digest-pinned Muse Glimmer 1.5 Docker image: {docker_image}")
        else:
            notes.append(
                f"Muse Glimmer 1.5 native SGLang install is pinned to commit {MUSE_GLIMMER_SGLANG_COMMIT[:8]}."
            )
    if is_muse and use_dflash and args.dflash is None:
        notes.append(
            f"DFlash-2 speculative decoding is auto-enabled for concurrency={concurrency} (<= 10). "
            "Pass --no-dflash to disable it for max KV cache headroom or sustained >=12-agent batches."
        )
    elif is_muse and not use_dflash and args.dflash is None and concurrency >= 12:
        notes.append(
            "DFlash speculative decoding is OFF by default for high concurrency "
            f"({concurrency} agents). Pass --dflash to enable it for lower-concurrency / single-stream speed."
        )
    if is_muse and use_dflash and context_length > 65536:
        notes.append(
            "DFlash-2 with >64K context is verified on 96 GB GPUs (~1.09M BF16 KV tokens / ~4.6 GB headroom at 256K); "
            "on smaller GPUs pass --context-length 65536 or --no-dflash if OOM occurs."
        )

    if args.engine == "sglang":
        if runtime == "docker":
            py_cmd = ["python3", "-m", "sglang.launch_server"]
            help_text = ""  # Avoid probing before Docker image is pulled
        else:
            py_cmd = [sys.executable, "-m", "sglang.launch_server"]
            help_text = probe_help_text(py_cmd, dry_run=args.dry_run)
        if kv_dtype == "fp8":
            kv_dtype = pick_supported_parser(
                help_text, ("fp8_e4m3", "fp8", "fp8_e5m2"), "--kv-cache-dtype"
            ) or "fp8_e4m3"
        engine_cmd = py_cmd + [
            "--model-path",
            model,
            "--served-model-name",
            served_name,
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--tp-size",
            str(tp_size),
            "--context-length",
            str(context_length),
            "--max-running-requests",
            str(max_running_requests),
            "--mem-fraction-static",
            f"{mem_fraction:.2f}",
            "--chunked-prefill-size",
            str(chunked_prefill_size),
        ]

        if flag_supported(help_text, "--schedule-policy"):
            engine_cmd += ["--schedule-policy", "lpm"]

        if kv_dtype != "auto":
            engine_cmd += ["--kv-cache-dtype", kv_dtype]

        if is_muse and is_nvfp4 and flag_supported(help_text, "--language-model-only"):
            engine_cmd += ["--language-model-only"]
            notes.append("Muse Glimmer 1.5 NVFP4: passing --language-model-only (skips 1.8B ViT vision encoder).")

        # Only apply flashinfer overrides for non-Muse FP4/FP8 models on sm_120;
        # the pinned Muse Glimmer 1.5 dev build manages its own kernels.
        if not is_muse and gpu and gpu.is_blackwell_workstation and (is_nvfp4 or is_fp8):
            if flag_supported(help_text, "--attention-backend"):
                engine_cmd += ["--attention-backend", "flashinfer"]
            if is_nvfp4 and flag_supported(help_text, "--fp4-gemm-backend"):
                engine_cmd += ["--fp4-gemm-backend", "flashinfer_cutlass"]
                notes.append(
                    "Blackwell workstation (sm_120) detected: routing NVFP4 GEMMs via "
                    "flashinfer_cutlass to avoid raw sm_100 kernel mismatches."
                )

        if args.quantization != "auto":
            engine_cmd += ["--quantization", args.quantization]
        elif is_nvfp4 and not is_muse:
            # SGLang auto-detects Muse Glimmer NVFP4 from config; for generic ModelOpt FP4 pass modelopt_fp4.
            engine_cmd += ["--quantization", "modelopt_fp4"]

        if is_muse:
            r_parser = args.reasoning_parser or pick_supported_parser(
                help_text, ("muse", "muse_glimmer"), "--reasoning-parser"
            )
            t_parser = args.tool_call_parser or pick_supported_parser(
                help_text, ("muse", "muse_glimmer"), "--tool-call-parser"
            )
            if r_parser and flag_supported(help_text, "--reasoning-parser"):
                engine_cmd += ["--reasoning-parser", r_parser]
            if t_parser and flag_supported(help_text, "--tool-call-parser"):
                engine_cmd += ["--tool-call-parser", t_parser]
        elif detect_is_gemma4(model):
            r_parser = args.reasoning_parser or pick_supported_parser(
                help_text, ("gemma4", "auto"), "--reasoning-parser"
            )
            t_parser = args.tool_call_parser or pick_supported_parser(
                help_text, ("gemma4", "auto"), "--tool-call-parser"
            )
            if r_parser and flag_supported(help_text, "--reasoning-parser"):
                engine_cmd += ["--reasoning-parser", r_parser]
            if t_parser and flag_supported(help_text, "--tool-call-parser"):
                engine_cmd += ["--tool-call-parser", t_parser]
        else:
            if args.reasoning_parser and flag_supported(help_text, "--reasoning-parser"):
                engine_cmd += ["--reasoning-parser", args.reasoning_parser]
            if args.tool_call_parser and flag_supported(help_text, "--tool-call-parser"):
                engine_cmd += ["--tool-call-parser", args.tool_call_parser]

        if use_dflash:
            drafter = args.draft_model or (DEFAULT_DFLASH_DRAFTER if is_muse else None)
            if not drafter:
                raise SystemExit("--dflash requires --draft-model for non-Muse-Glimmer models.")
            engine_cmd += [
                "--speculative-algorithm",
                "DFLASH",
                "--speculative-draft-model-path",
                drafter,
                "--speculative-num-draft-tokens",
                str(num_spec_tokens),
            ]
            if is_muse and flag_supported(help_text, "--speculative-draft-kv-cache-dtype"):
                engine_cmd += ["--speculative-draft-kv-cache-dtype", "bf16"]
            if "nvfp4" in drafter.lower() and flag_supported(
                help_text, "--speculative-draft-model-quantization"
            ):
                engine_cmd += ["--speculative-draft-model-quantization", "modelopt_fp4"]

        if args.api_key:
            engine_cmd += ["--api-key", args.api_key]
            if flag_supported(help_text, "--admin-api-key"):
                admin_key = args.admin_api_key or args.api_key
                engine_cmd += ["--admin-api-key", admin_key]

        if runtime == "docker":
            host_cache = str(Path(args.cache_dir).expanduser()) if args.cache_dir else str(
                Path.home() / ".cache" / "huggingface"
            )
            docker_cmd = [
                "docker", "run", "--rm",
                "--name", docker_container,
                "--gpus", "all",
                "--ipc=host",
                "--network", "host",
                "-v", f"{host_cache}:/root/.cache/huggingface",
            ]
            if args.hf_token:
                docker_cmd += ["-e", "HF_TOKEN"]
            docker_cmd.append(docker_image)
            cmd = docker_cmd + engine_cmd
        else:
            cmd = engine_cmd

    elif args.engine == "vllm":
        vllm_bin = shutil.which("vllm")
        py_cmd = [vllm_bin, "serve"] if vllm_bin else [sys.executable, "-m", "vllm.entrypoints.openai.api_server"]
        help_text = probe_help_text(py_cmd, dry_run=args.dry_run)

        if vllm_bin:
            cmd = [vllm_bin, "serve", model]
        else:
            cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model]

        cmd += [
            "--served-model-name",
            served_name,
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--tensor-parallel-size",
            str(tp_size),
            "--max-model-len",
            str(context_length),
            "--max-num-seqs",
            str(max_running_requests),
            "--gpu-memory-utilization",
            f"{mem_fraction:.2f}",
            "--enable-prefix-caching",
            "--enable-chunked-prefill",
        ]

        if kv_dtype != "auto":
            cmd += ["--kv-cache-dtype", kv_dtype]

        if gpu and gpu.is_blackwell_workstation and (is_nvfp4 or is_fp8):
            env["VLLM_ATTENTION_BACKEND"] = "FLASHINFER"
            env["VLLM_FLASHINFER_FORCE_TENSOR_CORES"] = "1"
            if flag_supported(help_text, "--attention-backend"):
                cmd += ["--attention-backend", "FLASHINFER"]
            notes.append(
                "Blackwell workstation (sm_120) detected: forcing FLASHINFER attention backend for vLLM."
            )

        if args.quantization != "auto":
            cmd += ["--quantization", args.quantization]

        if is_muse:
            r_parser = args.reasoning_parser or pick_supported_parser(
                help_text, ("muse_glimmer", "muse"), "--reasoning-parser"
            )
            t_parser = args.tool_call_parser or pick_supported_parser(
                help_text, ("muse_glimmer", "muse"), "--tool-call-parser"
            )
            if r_parser and flag_supported(help_text, "--reasoning-parser"):
                cmd += ["--reasoning-parser", r_parser]
            if t_parser and flag_supported(help_text, "--tool-call-parser"):
                cmd += ["--tool-call-parser", t_parser]
            if flag_supported(help_text, "--enable-auto-tool-choice"):
                cmd += ["--enable-auto-tool-choice"]
            if flag_supported(help_text, "--generation-config"):
                cmd += ["--generation-config", "auto"]
        else:
            if args.reasoning_parser and flag_supported(help_text, "--reasoning-parser"):
                cmd += ["--reasoning-parser", args.reasoning_parser]
            if args.tool_call_parser and flag_supported(help_text, "--tool-call-parser"):
                cmd += ["--tool-call-parser", args.tool_call_parser]
                if flag_supported(help_text, "--enable-auto-tool-choice"):
                    cmd += ["--enable-auto-tool-choice"]

        if use_dflash:
            drafter = args.draft_model or (DEFAULT_DFLASH_DRAFTER if is_muse else None)
            if not drafter:
                raise SystemExit("--dflash requires --draft-model for non-Muse-Glimmer models.")
            spec_cfg = json.dumps(
                {
                    "method": "dflash",
                    "model": drafter,
                    "num_speculative_tokens": num_spec_tokens,
                }
            )
            cmd += ["--speculative-config", spec_cfg]

        if args.api_key:
            cmd += ["--api-key", args.api_key]
    else:
        raise SystemExit(f"Unsupported engine: {args.engine}")

    if args.extra_args:
        cmd += shlex.split(args.extra_args)

    if args.cache_dir:
        env["HF_HOME"] = args.cache_dir
    if args.hf_token:
        env["HF_TOKEN"] = args.hf_token

    return DeployPlan(
        target=target,
        runtime=runtime,
        engine=args.engine,
        model=model,
        served_model_name=served_name,
        gpu=gpu,
        tp_size=tp_size,
        context_length=context_length,
        max_running_requests=max_running_requests,
        kv_cache_dtype=kv_dtype,
        mem_fraction=mem_fraction,
        chunked_prefill_size=chunked_prefill_size,
        dflash=use_dflash,
        docker_image=docker_image,
        docker_container=docker_container,
        env=env,
        command=cmd,
        notes=notes,
    )


def print_plan(plan: DeployPlan) -> None:
    gpu_desc = (
        f"{plan.gpu.count}x {plan.gpu.name} ({plan.gpu.vram_gb:.1f} GB each, sm_{plan.gpu.sm})"
        if plan.gpu
        else "unknown (nvidia-smi not found)"
    )
    print("\n" + "=" * 72)
    print(f"Target              : {plan.target}")
    print(f"Runtime             : {plan.runtime}")
    if plan.docker_image:
        print(f"Docker image        : {plan.docker_image}")
        print(f"Docker container    : {plan.docker_container}")
    print(f"GPU                 : {gpu_desc}")
    print(f"Engine              : {plan.engine}")
    print(f"Model               : {plan.model}")
    print(f"Served model name   : {plan.served_model_name}")
    print(f"Tensor parallel     : {plan.tp_size}")
    print(f"Context length      : {plan.context_length:,}")
    print(f"Max running reqs    : {plan.max_running_requests}")
    print(f"KV cache dtype      : {plan.kv_cache_dtype}")
    print(f"Mem fraction        : {plan.mem_fraction:.2f}")
    print(f"DFlash speculative  : {'ON' if plan.dflash else 'OFF'}")
    if plan.env:
        print("Env overrides       :")
        for k, v in plan.env.items():
            shown = "***" if k == "HF_TOKEN" else v
            print(f"  {k}={shown}")
    print("Server command      :")
    masked_cmd: List[str] = []
    redact_next = False
    for tok in plan.command:
        if redact_next:
            masked_cmd.append("***")
            redact_next = False
            continue
        masked_cmd.append(tok)
        if tok in ("--api-key", "--admin-api-key"):
            redact_next = True
    print("  " + " \\\n    ".join(shlex.quote(tok) for tok in masked_cmd))
    if plan.notes:
        print("Notes               :")
        for note in plan.notes:
            print(textwrap.fill(note, width=72, initial_indent="  - ", subsequent_indent="    "))
    print("=" * 72 + "\n", flush=True)


def install_engine(engine: str, *, model: str = "", dry_run: bool) -> None:
    pkgs = ["huggingface_hub", "hf_transfer", "ninja"]
    if engine == "sglang":
        if detect_is_muse_glimmer(model):
            pkgs.append(
                f"sglang @ git+https://github.com/sgl-project/sglang.git@{MUSE_GLIMMER_SGLANG_COMMIT}#subdirectory=python"
            )
        else:
            pkgs.append("sglang")
    elif engine == "vllm":
        pkgs.append("vllm")

    # Prefer uv if installed for much faster installs
    if shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--system", "-U"] + pkgs
    else:
        cmd = [sys.executable, "-m", "pip", "install", "-U"] + pkgs

    log(f"Install command: {' '.join(shlex.quote(c) for c in cmd)}")
    if not dry_run:
        run_cmd(cmd, check=True)


def ensure_engine_installed(engine: str, *, model: str = "", force_install: bool, dry_run: bool) -> None:
    if force_install:
        install_engine(engine, model=model, dry_run=dry_run)
        return
    if dry_run:
        return
    mod = "sglang" if engine == "sglang" else "vllm"
    check = run_cmd([sys.executable, "-c", f"import {mod}"], check=False, capture=True)
    if check.returncode != 0:
        log(f"{mod} not installed; installing automatically...")
        install_engine(engine, model=model, dry_run=False)
    else:
        log(f"{mod} is already installed.")


def ensure_docker_ready() -> None:
    if not shutil.which("docker"):
        raise RuntimeError("docker CLI not found. Install Docker with NVIDIA Container Toolkit or pass --runtime native.")
    check = run_cmd(["docker", "info"], check=False, capture=True)
    if check.returncode != 0:
        raise RuntimeError(f"Docker daemon is not accessible:\n{(check.stderr or check.stdout).strip()}")


def pull_docker_image(image: str) -> None:
    log(f"Pulling Docker image {image} (before health timeout starts) ...")
    run_cmd(["docker", "pull", image], check=True)


def maybe_stage_weights(args: argparse.Namespace, env: Dict[str, str], *, use_dflash: bool = False) -> str:
    """Optionally pre-download model weights (and draft model) onto fast local disk."""
    local_cache = args.cache_dir
    if args.stage_from_drive and Path(args.stage_from_drive).exists():
        dst = Path(local_cache or "/content/hf-cache")
        dst.mkdir(parents=True, exist_ok=True)
        src = Path(args.stage_from_drive)
        log(f"Staging cached weights from {src} -> {dst} (fast local disk)...")
        if not args.dry_run:
            # cp -rn keeps existing files and avoids slow FUSE streaming during model load
            run_cmd(["cp", "-rn", f"{src}/.", str(dst)], check=True)
        env["HF_HOME"] = str(dst)
        return str(dst)

    if args.download_first and not args.dry_run:
        merged_env = os.environ.copy()
        merged_env.update(env)
        merged_env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        models = [args.model]
        if use_dflash:
            drafter = args.draft_model or (
                DEFAULT_DFLASH_DRAFTER if detect_is_muse_glimmer(args.model) else None
            )
            if drafter:
                models.append(drafter)
        for m in models:
            log(f"Pre-downloading {m} ...")
            cli = shutil.which("hf") or shutil.which("huggingface-cli")
            if cli:
                run_cmd([cli, "download", m], check=True, env=merged_env)
            else:
                run_cmd(
                    [
                        sys.executable,
                        "-c",
                        f"from huggingface_hub import snapshot_download; snapshot_download({m!r})",
                    ],
                    check=True,
                    env=merged_env,
                )
    return local_cache or ""


def ensure_cloudflared(*, dry_run: bool) -> str:
    existing = shutil.which("cloudflared")
    if existing:
        return existing
    target_path = Path("/usr/local/bin/cloudflared")
    if target_path.exists():
        return str(target_path)
    url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    log(f"Installing cloudflared from {url}")
    if dry_run:
        return str(target_path)
    urllib.request.urlretrieve(url, str(target_path))
    target_path.chmod(0o755)
    return str(target_path)


def start_cloudflared_tunnel(
    port: int, log_path: Path, *, dry_run: bool, background: bool = False
) -> Tuple[Optional[subprocess.Popen[str]], Optional[str]]:
    binary = ensure_cloudflared(dry_run=dry_run)
    cmd = [binary, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"]
    log(f"Tunnel command: {' '.join(cmd)}")
    if dry_run:
        return None, "https://<generated-by-cloudflared>.trycloudflare.com"

    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=background,
    )

    url_re = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    deadline = time.time() + 45
    while time.time() < deadline:
        if proc.poll() is not None:
            log_file.close()
            raise RuntimeError(f"cloudflared exited early (code {proc.returncode}); see {log_path}")
        try:
            text = log_path.read_text(encoding="utf-8", errors="ignore")
            m = url_re.search(text)
            if m:
                return proc, m.group(0)
        except OSError:
            pass
        time.sleep(0.5)
    log(f"Tunnel started (pid={proc.pid}), URL not yet parsed; inspect {log_path}")
    return proc, None


def wait_for_health(port: int, timeout_s: int, proc: subprocess.Popen[str], log_path: Path) -> None:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout_s
    last_log = 0.0
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = ""
            if log_path.exists():
                lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                tail = "\n".join(lines[-40:])
            raise RuntimeError(
                f"Server process exited with code {proc.returncode} before becoming healthy.\n"
                f"Last log lines from {log_path}:\n{tail}"
            )
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        now = time.time()
        if now - last_log >= 15:
            log(f"Waiting for server health at {url} ... (logs: {log_path})")
            last_log = now
        time.sleep(2)
    raise TimeoutError(f"Server did not become healthy within {timeout_s}s; check {log_path}")


def run_smoke_test(base_url: str, model_name: str, api_key: Optional[str]) -> None:
    if api_key:
        # Verify unauthenticated requests are rejected (401/403)
        unauth_req = urllib.request.Request(f"{base_url.rstrip('/')}/models", method="GET")
        try:
            with urllib.request.urlopen(unauth_req, timeout=15) as resp:
                raise RuntimeError(
                    f"Auth check FAILED: unauthenticated /v1/models returned HTTP {resp.status}"
                )
        except urllib.error.HTTPError as exc:
            if exc.code not in (401, 403):
                raise RuntimeError(
                    f"Auth check unexpected HTTP {exc.code} on unauthenticated /v1/models"
                ) from exc
            log(f"Auth check OK: unauthenticated request rejected with HTTP {exc.code}")

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "You are a concise helpful assistant."},
            {"role": "user", "content": "Reply with exactly: DEPLOY_OK"},
        ],
        "max_tokens": 64,
        "temperature": 0.0,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = msg.get("reasoning_content") or ""
    usage = data.get("usage", {})
    log(
        f"Smoke test OK in {dt:.2f}s | content={content!r} | "
        f"reasoning_chars={len(reasoning)} | usage={usage}"
    )


def _build_forwarded_args(args: argparse.Namespace, remote_target: str) -> List[str]:
    forwarded: List[str] = [
        "--target", remote_target,
        "--runtime", args.runtime,
        "--engine", args.engine,
        "--model", args.model,
        "--host", args.host,
        "--port", str(args.port),
        "--concurrency", str(args.concurrency),
        "--chunked-prefill-size", str(args.chunked_prefill_size),
        "--kv-cache-dtype", args.kv_cache_dtype,
        "--quantization", args.quantization,
        "--health-timeout", str(args.health_timeout),
        "--tunnel", args.tunnel,
    ]
    if args.mem_fraction is not None:
        forwarded += ["--mem-fraction", str(args.mem_fraction)]
    if args.docker_image:
        forwarded += ["--docker-image", args.docker_image]
    if args.work_dir:
        forwarded += ["--work-dir", args.work_dir]
    if args.served_model_name:
        forwarded += ["--served-model-name", args.served_model_name]
    if args.context_length:
        forwarded += ["--context-length", str(args.context_length)]
    if args.max_running_requests:
        forwarded += ["--max-running-requests", str(args.max_running_requests)]
    if args.tp_size:
        forwarded += ["--tp-size", str(args.tp_size)]
    if args.install:
        forwarded.append("--install")
    if args.download_first:
        forwarded.append("--download-first")
    if args.dflash is True:
        forwarded.append("--dflash")
    elif args.dflash is False:
        forwarded.append("--no-dflash")
    if args.num_speculative_tokens is not None:
        forwarded += ["--num-speculative-tokens", str(args.num_speculative_tokens)]
    if args.draft_model:
        forwarded += ["--draft-model", args.draft_model]
    if args.reasoning_parser:
        forwarded += ["--reasoning-parser", args.reasoning_parser]
    if args.tool_call_parser:
        forwarded += ["--tool-call-parser", args.tool_call_parser]
    if args.api_key:
        forwarded += ["--api-key", args.api_key]
    if args.admin_api_key:
        forwarded += ["--admin-api-key", args.admin_api_key]
    if args.no_auth:
        forwarded.append("--no-auth")
    if args.key_manager:
        forwarded.append("--key-manager")
    if args.ui_admin_token:
        forwarded += ["--ui-admin-token", args.ui_admin_token]
    if args.idle_shutdown_minutes and args.idle_shutdown_minutes > 0:
        forwarded += ["--idle-shutdown-minutes", str(args.idle_shutdown_minutes)]
    if args.idle_shutdown_cmd:
        for cmd_str in args.idle_shutdown_cmd:
            forwarded += ["--idle-shutdown-cmd", cmd_str]
    if args.hf_token:
        forwarded += ["--hf-token", args.hf_token]
    if args.cache_dir:
        forwarded += ["--cache-dir", args.cache_dir]
    if args.extra_args:
        forwarded += ["--extra-args", args.extra_args]
    if args.smoke_test:
        forwarded.append("--smoke-test")
    if args.background:
        forwarded.append("--background")
    if args.dry_run:
        forwarded.append("--dry-run")
    return forwarded


def _remote_scp_sources(args: argparse.Namespace) -> List[str]:
    sources = [str(Path(__file__).resolve())]
    km_local = Path(__file__).resolve().parent / "key_manager.py"
    if args.key_manager and km_local.exists():
        sources.append(str(km_local))
    return sources


def deploy_remote_gcp(args: argparse.Namespace) -> int:
    if not args.dry_run and not shutil.which("gcloud"):
        raise SystemExit("gcloud CLI not found. Install Google Cloud SDK or run deploy_hf.py on the VM.")

    remote_script = "/tmp/deploy_hf.py"
    base_gcloud = ["--zone", args.gcp_zone]
    if args.gcp_project:
        base_gcloud += ["--project", args.gcp_project]

    scp_cmd = ["gcloud", "compute", "scp"] + _remote_scp_sources(args) + [f"{args.gcp_instance}:/tmp/"] + base_gcloud
    forwarded = _build_forwarded_args(args, "gcp")
    remote_cmd_str = "python3 " + shlex.quote(remote_script) + " " + " ".join(shlex.quote(x) for x in forwarded)
    ssh_cmd = ["gcloud", "compute", "ssh", args.gcp_instance, "--command", remote_cmd_str] + base_gcloud

    log("Remote SCP command:\n  " + " ".join(shlex.quote(x) for x in scp_cmd))
    log("Remote SSH command:\n  " + " ".join(shlex.quote(x) for x in ssh_cmd))
    if args.dry_run:
        return 0

    run_cmd(scp_cmd, check=True)
    run_cmd(ssh_cmd, check=True)
    return 0


def _resolve_vast_ssh(instance_id: str) -> Tuple[str, str, int]:
    """Resolve Vast.ai instance ID to (user, host, port) via `vastai ssh-url`."""
    if not shutil.which("vastai"):
        raise SystemExit(
            "vastai CLI not found. Install `vastai` or pass --ssh-host root@<HOST> --ssh-port <PORT> directly."
        )
    res = run_cmd(["vastai", "ssh-url", str(instance_id)], check=True, capture=True)
    url = res.stdout.strip()
    m = re.match(r"ssh://(?:([^@]+)@)?([^:]+):(\d+)", url)
    if not m:
        raise SystemExit(f"Could not parse Vast.ai ssh-url output: {url!r}")
    return (m.group(1) or "root"), m.group(2), int(m.group(3))


def _resolve_aws_ssh(instance_id: str, region: Optional[str], profile: Optional[str]) -> str:
    """Resolve an AWS EC2 instance ID to a public DNS name, public IP, or private IP."""
    if not shutil.which("aws"):
        raise SystemExit(
            "aws CLI not found. Install AWS CLI v2 or pass --ssh-host ubuntu@<HOST> directly."
        )
    cmd = [
        "aws", "ec2", "describe-instances",
        "--instance-ids", instance_id,
        "--query", "Reservations[0].Instances[0].[PublicDnsName,PublicIpAddress,PrivateIpAddress]",
        "--output", "json",
    ]
    if region:
        cmd += ["--region", region]
    if profile:
        cmd += ["--profile", profile]
    res = run_cmd(cmd, check=True, capture=True)
    values = json.loads(res.stdout.strip() or "[]")
    for candidate in values:
        if candidate:
            return str(candidate)
    raise SystemExit(f"Could not resolve hostname/IP for AWS EC2 instance {instance_id!r}.")


def deploy_remote_ssh(args: argparse.Namespace) -> int:
    if args.vast_instance:
        if args.dry_run and not shutil.which("vastai"):
            user, host, port = args.ssh_user or "root", f"<vast-{args.vast_instance}-host>", args.ssh_port
        else:
            user, host, port = _resolve_vast_ssh(args.vast_instance)
            if args.ssh_user:
                user = args.ssh_user
        remote_target = "vast"
    elif args.aws_instance:
        if args.dry_run and not shutil.which("aws"):
            host = f"<aws-{args.aws_instance}-host>"
        elif args.dry_run:
            try:
                host = _resolve_aws_ssh(args.aws_instance, args.aws_region, args.aws_profile)
            except (SystemExit, subprocess.CalledProcessError, json.JSONDecodeError):
                host = f"<aws-{args.aws_instance}-host>"
        else:
            host = _resolve_aws_ssh(args.aws_instance, args.aws_region, args.aws_profile)
        user = args.ssh_user or "ubuntu"
        port = args.ssh_port
        remote_target = "aws"
    else:
        raw_host = args.ssh_host.strip()
        if "@" in raw_host:
            user, host = raw_host.split("@", 1)
        else:
            default_user = "ubuntu" if args.target == "aws" else "root"
            user, host = args.ssh_user or default_user, raw_host
        port = args.ssh_port
        remote_target = args.target if args.target in ("vast", "gcp", "aws") else "vm"

    if not args.dry_run and (not shutil.which("ssh") or not shutil.which("scp")):
        raise SystemExit("ssh and scp are required for remote SSH deployment.")

    ssh_opts: List[str] = ["-o", "StrictHostKeyChecking=accept-new"]
    scp_opts: List[str] = ["-o", "StrictHostKeyChecking=accept-new"]
    if args.ssh_key:
        key_path = str(Path(args.ssh_key).expanduser())
        ssh_opts += ["-i", key_path]
        scp_opts += ["-i", key_path]

    remote_script = "/tmp/deploy_hf.py"
    dest = f"{user}@{host}"
    scp_cmd = ["scp", "-P", str(port)] + scp_opts + _remote_scp_sources(args) + [f"{dest}:/tmp/"]
    forwarded = _build_forwarded_args(args, remote_target)
    remote_cmd_str = "python3 " + shlex.quote(remote_script) + " " + " ".join(shlex.quote(x) for x in forwarded)
    ssh_cmd = ["ssh", "-p", str(port)] + ssh_opts + [dest, remote_cmd_str]

    log("Remote SCP command:\n  " + " ".join(shlex.quote(x) for x in scp_cmd))
    log("Remote SSH command:\n  " + " ".join(shlex.quote(x) for x in ssh_cmd))
    if args.dry_run:
        return 0

    run_cmd(scp_cmd, check=True)
    run_cmd(ssh_cmd, check=True)
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Deploy any Hugging Face LLM on GCP VM, Colab, or local GPU.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face repo ID or local model path.")
    p.add_argument("--served-model-name", default=None, help="OpenAI API model name override.")
    p.add_argument("--engine", choices=("sglang", "vllm"), default="sglang", help="Inference backend.")
    p.add_argument(
        "--runtime",
        choices=("auto", "native", "docker"),
        default="auto",
        help="Execution runtime (auto: digest-pinned Docker for Muse Glimmer 1.5 outside Colab, native elsewhere).",
    )
    p.add_argument(
        "--docker-image",
        default=None,
        help="Docker image override when --runtime docker (defaults to digest-pinned lmsysorg/sglang:dev-muse-glimmer-15).",
    )
    p.add_argument("--target", choices=("auto", "colab", "vast", "gcp", "aws", "vm"), default="auto")
    p.add_argument("--host", default="127.0.0.1", help="Bind address (defaults to 127.0.0.1 for SSH-tunnel-only access).")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--concurrency", type=int, default=20, help="Target concurrent agents/users.")
    p.add_argument("--max-running-requests", type=int, default=None, help="Engine max running seqs.")
    p.add_argument("--context-length", type=int, default=None, help="Max sequence length override.")
    p.add_argument("--tp-size", type=int, default=None, help="Tensor parallel size override.")
    p.add_argument("--kv-cache-dtype", default="auto", help="auto, fp8, bf16, etc.")
    p.add_argument("--quantization", default="auto", help="auto, modelopt_fp4, modelopt, fp8, etc.")
    p.add_argument("--mem-fraction", type=float, default=None, help="GPU memory fraction override (default: 0.85 for Muse Glimmer SGLang, 0.88 otherwise).")
    p.add_argument("--chunked-prefill-size", type=int, default=4096)
    p.add_argument(
        "--dflash",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable DFlash speculative decoding (auto: ON for Muse Glimmer 1.5 SGLang when concurrency <= 10).",
    )
    p.add_argument("--draft-model", default=None, help="Optional DFlash drafter HF repo ID.")
    p.add_argument("--num-speculative-tokens", type=int, default=None, help="DFlash draft tokens override (default: 16 for Muse Glimmer SGLang, 6 otherwise).")
    p.add_argument("--reasoning-parser", default=None)
    p.add_argument("--tool-call-parser", default=None)
    p.add_argument("--extra-args", default="", help="Extra raw args appended to the engine command.")
    p.add_argument("--api-key", default=os.environ.get("INFERENCE_API_KEY"), help="Bearer API key.")
    p.add_argument(
        "--admin-api-key",
        default=os.environ.get("SGLANG_ADMIN_API_KEY"),
        help="Optional SGLang admin API key for mutation routes (defaults to --api-key).",
    )
    p.add_argument(
        "--no-auth",
        action="store_true",
        help="Allow running without an API key even when exposing a public tunnel.",
    )
    p.add_argument(
        "--key-manager",
        action="store_true",
        help="Run key_manager.py in front of the engine for per-user/agent keys, Web UI (/keys), and SSH CLI.",
    )
    p.add_argument(
        "--ui-admin-token",
        default=os.environ.get("KEY_MANAGER_ADMIN_TOKEN"),
        help="Admin token protecting the /keys Web UI (auto-generated if omitted).",
    )
    p.add_argument(
        "--idle-shutdown-minutes",
        type=float,
        default=0.0,
        help="Shut down gateway + engine after this many minutes without /v1/* traffic (requires --key-manager; 0 disables).",
    )
    p.add_argument(
        "--idle-shutdown-cmd",
        action="append",
        default=[],
        help="Optional command(s) run on idle shutdown after stopping the engine (e.g. cloud VM stop; may be repeated).",
    )
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"), help="HF token for gated repos.")
    p.add_argument("--cache-dir", default=None, help="HF_HOME directory for model weights.")
    p.add_argument(
        "--stage-from-drive",
        default=None,
        help="Copy cached HF weights from Google Drive mount to fast local disk before launch.",
    )
    p.add_argument("--install", action="store_true", help="Install/upgrade engine packages before launch.")
    p.add_argument("--download-first", action="store_true", help="Pre-download HF weights before boot.")
    p.add_argument(
        "--tunnel",
        choices=("auto", "none", "cloudflared"),
        default="auto",
        help="Expose endpoint publicly via Cloudflare quick tunnel (auto enables on Colab).",
    )
    p.add_argument("--health-timeout", type=int, default=900, help="Seconds to wait for /health.")
    p.add_argument("--smoke-test", action="store_true", help="Send a test completion once ready.")
    p.add_argument("--background", action="store_true", help="Leave server running and return immediately after health check.")
    p.add_argument(
        "--work-dir",
        default=None,
        help="Directory for logs, keys.db, audit.jsonl, and endpoint.json (auto: /tmp/local-ai-deploy on Colab, /var/lib/local-ai or ~/.local/share/local-ai elsewhere).",
    )
    p.add_argument("--dry-run", action="store_true", help="Print plan/commands without running anything.")

    # Remote GCP launcher options
    gcp = p.add_argument_group("Remote GCP VM launch (optional)")
    gcp.add_argument("--gcp-instance", default=None, help="Existing GCE VM name to deploy onto.")
    gcp.add_argument("--gcp-zone", default="us-central1-a", help="GCE VM zone.")
    gcp.add_argument("--gcp-project", default=None, help="GCP project ID (optional).")

    # Remote AWS EC2 launcher options
    aws = p.add_argument_group("Remote AWS EC2 launch (optional)")
    aws.add_argument("--aws-instance", default=None, help="Existing EC2 instance ID (resolved via `aws ec2 describe-instances`).")
    aws.add_argument("--aws-region", default=None, help="AWS region (optional; defaults to AWS CLI config).")
    aws.add_argument("--aws-profile", default=None, help="AWS CLI profile name (optional).")

    # Remote Vast.ai / SSH launcher options
    ssh = p.add_argument_group("Remote Vast.ai / SSH launch (optional)")
    ssh.add_argument("--vast-instance", default=None, help="Vast.ai instance ID (resolved via `vastai ssh-url`).")
    ssh.add_argument("--ssh-host", default=None, help="Remote SSH host or user@host (e.g. root@ssh4.vast.ai).")
    ssh.add_argument("--ssh-port", type=int, default=22, help="Remote SSH port.")
    ssh.add_argument("--ssh-user", default=None, help="Remote SSH user (defaults to ubuntu on AWS, root elsewhere; ignored if user@host is passed).")
    ssh.add_argument("--ssh-key", default=None, help="Optional SSH private key path (-i).")

    # Hardware simulation overrides (useful for dry-run planning)
    sim = p.add_argument_group("Hardware override (for --dry-run planning)")
    sim.add_argument("--gpu-name", default=None)
    sim.add_argument("--gpu-vram-gb", type=float, default=None)
    sim.add_argument("--gpu-cc", default=None, help="Compute capability, e.g. 12.0")
    sim.add_argument("--gpu-count", type=int, default=None)
    return p.parse_args(argv)


def default_work_dir(target: str) -> str:
    if target == "colab":
        return "/tmp/local-ai-deploy"
    if target == "vast":
        ws = Path("/workspace")
        if ws.exists() and os.access(ws, os.W_OK):
            return str(ws / "local-ai")
    preferred = Path("/var/lib/local-ai")
    if (preferred.exists() and os.access(preferred, os.W_OK)) or (
        not preferred.exists() and os.access(preferred.parent, os.W_OK)
    ):
        return str(preferred)
    return str(Path.home() / ".local" / "share" / "local-ai")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    idle_minutes = float(args.idle_shutdown_minutes or 0.0)
    if idle_minutes < 0:
        raise SystemExit("--idle-shutdown-minutes must be >= 0.")
    if idle_minutes > 0 and not args.key_manager:
        raise SystemExit(
            "--idle-shutdown-minutes requires --key-manager so active /v1/* traffic can be tracked."
        )

    if args.gcp_instance:
        return deploy_remote_gcp(args)
    if args.vast_instance or args.aws_instance or args.ssh_host:
        return deploy_remote_ssh(args)

    target = detect_target(args.target)
    if not args.work_dir:
        args.work_dir = default_work_dir(target)
    use_tunnel = args.tunnel == "cloudflared" or (args.tunnel == "auto" and target == "colab")
    public_host = args.host
    public_port = args.port
    upstream_port = args.port
    ui_admin_token = args.ui_admin_token or ""
    generated_admin_token = False
    generated_key = False

    if args.key_manager:
        # Engine listens privately on localhost; key_manager.py owns the public port.
        upstream_port = args.port + 1
        args.host = "127.0.0.1"
        args.port = upstream_port
        if not args.api_key:
            args.api_key = secrets.token_urlsafe(32)
        if not ui_admin_token:
            ui_admin_token = secrets.token_urlsafe(24)
            generated_admin_token = True
    elif not args.api_key and not args.no_auth and (use_tunnel or target in ("gcp", "aws")):
        args.api_key = secrets.token_urlsafe(32)
        generated_key = True

    gpu = detect_gpu(args)
    plan = build_plan(args, gpu, target)
    if args.key_manager:
        plan.notes.append(
            f"Key Manager enabled: {args.engine} binds privately to 127.0.0.1:{upstream_port}; "
            f"key_manager.py exposes {public_host}:{public_port} with /keys UI and SSH CLI."
        )
    elif generated_key:
        plan.notes.append(
            "Auto-generated a Bearer API key because no --api-key / INFERENCE_API_KEY was set "
            "(pass --no-auth to disable). Key is saved in endpoint.json (chmod 600)."
        )
    print_plan(plan)

    km_script = Path(__file__).resolve().parent / "key_manager.py"
    km_db = Path(args.work_dir) / "keys.db"
    km_audit = Path(args.work_dir) / "audit.jsonl"
    km_cmd: Optional[List[str]] = None
    if args.key_manager:
        km_cmd = [
            sys.executable,
            str(km_script),
            "--db",
            str(km_db),
            "serve",
            "--host",
            public_host,
            "--port",
            str(public_port),
            "--upstream-host",
            "127.0.0.1",
            "--upstream-port",
            str(upstream_port),
            "--model",
            plan.served_model_name,
            "--audit-log",
            str(km_audit),
        ]
        if idle_minutes > 0:
            km_cmd += ["--idle-shutdown-minutes", str(idle_minutes)]
            if plan.runtime == "docker" and plan.docker_container:
                km_cmd += ["--idle-shutdown-cmd", f"docker stop {plan.docker_container}"]
            for extra_cmd in args.idle_shutdown_cmd:
                km_cmd += ["--idle-shutdown-cmd", extra_cmd]
        log(f"Key Manager command: {' '.join(shlex.quote(x) for x in km_cmd)}")

    if args.dry_run:
        if use_tunnel:
            start_cloudflared_tunnel(public_port, Path(args.work_dir) / "tunnel.log", dry_run=True)
        if generated_key:
            log(f"Dry-run generated API key preview: {args.api_key}")
        if generated_admin_token:
            log(f"Dry-run generated UI admin token preview: {ui_admin_token}")
        log("Dry run complete — no changes made.")
        return 0

    if not gpu:
        log("WARNING: No NVIDIA GPU detected via nvidia-smi; continuing anyway.")

    if plan.runtime == "docker":
        ensure_docker_ready()
        assert plan.docker_image is not None and plan.docker_container is not None
        pull_docker_image(plan.docker_image)
        run_cmd(["docker", "rm", "-f", plan.docker_container], check=False, capture=True)
    else:
        ensure_engine_installed(args.engine, model=args.model, force_install=args.install, dry_run=False)
    maybe_stage_weights(args, plan.env, use_dflash=plan.dflash)

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    server_log = work_dir / "server.log"
    km_log = work_dir / "key_manager.log"
    tunnel_log = work_dir / "tunnel.log"
    meta_file = work_dir / "endpoint.json"

    merged_env = os.environ.copy()
    merged_env.update(plan.env)
    # Ensure tools installed in the active venv (e.g. ninja for SGLang JIT kernels) are on PATH
    bin_dir = str(Path(sys.executable).parent)
    cur_path = merged_env.get("PATH", "")
    if bin_dir not in cur_path.split(os.pathsep):
        merged_env["PATH"] = f"{bin_dir}{os.pathsep}{cur_path}" if cur_path else bin_dir

    log(f"Launching {plan.engine} server (log: {server_log}) ...")
    server_fp = server_log.open("w", encoding="utf-8")
    server_proc = subprocess.Popen(
        plan.command,
        stdout=server_fp,
        stderr=subprocess.STDOUT,
        env=merged_env,
        text=True,
        start_new_session=args.background,
    )

    km_proc: Optional[subprocess.Popen[str]] = None
    km_fp = None
    tunnel_proc: Optional[subprocess.Popen[str]] = None
    tunnel_url: Optional[str] = None
    try:
        wait_for_health(upstream_port, args.health_timeout, server_proc, server_log)
        log(f"Upstream {plan.engine} is HEALTHY on 127.0.0.1:{upstream_port}")

        if km_cmd is not None:
            if not km_script.exists():
                raise RuntimeError(f"key_manager.py not found at {km_script}")
            km_launch_cmd = list(km_cmd)
            if idle_minutes > 0 and plan.runtime != "docker":
                km_launch_cmd += ["--idle-shutdown-pid", str(server_proc.pid)]
            km_env = os.environ.copy()
            km_env["UPSTREAM_API_KEY"] = args.api_key or ""
            km_env["KEY_MANAGER_ADMIN_TOKEN"] = ui_admin_token
            km_fp = km_log.open("w", encoding="utf-8")
            km_proc = subprocess.Popen(
                km_launch_cmd,
                stdout=km_fp,
                stderr=subprocess.STDOUT,
                env=km_env,
                text=True,
                start_new_session=args.background,
            )
            wait_for_health(public_port, 30, km_proc, km_log)
            log(f"Key Manager proxy + UI is HEALTHY on {public_host}:{public_port}")

        local_base = f"http://127.0.0.1:{public_port}/v1"

        if use_tunnel:
            tunnel_proc, tunnel_url = start_cloudflared_tunnel(
                public_port, tunnel_log, dry_run=False, background=args.background
            )

        public_origin = tunnel_url if tunnel_url else (
            f"http://127.0.0.1:{public_port}" if public_host in ("127.0.0.1", "localhost") else f"http://<VM_IP>:{public_port}"
        )
        public_base = f"{public_origin}/v1"
        ssh_tunnel_hint: Optional[str] = None
        ssm_tunnel_hint: Optional[str] = None
        if not tunnel_proc:
            if target == "vast":
                ssh_tunnel_hint = (
                    f"ssh -N -L {public_port}:127.0.0.1:{public_port} "
                    "-o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes "
                    "-p <SSH_PORT> root@<SSH_HOST>"
                )
            elif target == "gcp":
                ssh_tunnel_hint = (
                    f"gcloud compute ssh <VM_NAME> --zone <ZONE> --tunnel-through-iap -- "
                    f"-N -L {public_port}:127.0.0.1:{public_port} "
                    "-o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes"
                )
            elif target == "aws":
                ssh_tunnel_hint = (
                    f"ssh -N -L {public_port}:127.0.0.1:{public_port} "
                    "-o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes "
                    "ubuntu@<EC2_HOST>"
                )
                ssm_tunnel_hint = (
                    f"aws ssm start-session --target <INSTANCE_ID> --document-name AWS-StartPortForwardingSession "
                    f"--parameters '{{\"portNumber\":[\"{public_port}\"],\"localPortNumber\":[\"{public_port}\"]}}'"
                )
            elif target == "vm":
                ssh_tunnel_hint = (
                    f"ssh -N -L {public_port}:127.0.0.1:{public_port} "
                    "-o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes "
                    "<USER>@<HOST>"
                )
        endpoint_info = {
            "engine": plan.engine,
            "runtime": plan.runtime,
            "docker_image": plan.docker_image,
            "docker_container": plan.docker_container,
            "model": plan.model,
            "served_model_name": plan.served_model_name,
            "local_base_url": local_base,
            "public_base_url": f"{tunnel_url}/v1" if tunnel_url else None,
            "ssh_tunnel_cmd": ssh_tunnel_hint,
            "ssm_tunnel_cmd": ssm_tunnel_hint,
            "api_key": None if args.key_manager else args.api_key,
            "key_manager": args.key_manager,
            "key_manager_ui_url": f"{public_origin}/keys" if args.key_manager else None,
            "key_manager_admin_token": ui_admin_token if args.key_manager else None,
            "key_manager_db": str(km_db) if args.key_manager else None,
            "key_manager_audit_log": str(km_audit) if args.key_manager else None,
            "idle_shutdown_minutes": idle_minutes if idle_minutes > 0 else None,
            "dflash": plan.dflash,
            "key_manager_pid": km_proc.pid if km_proc else None,
            "server_pid": server_proc.pid,
            "tunnel_pid": tunnel_proc.pid if tunnel_proc else None,
            "server_log": str(server_log),
            "tunnel_log": str(tunnel_log) if tunnel_proc else None,
        }
        meta_file.write_text(json.dumps(endpoint_info, indent=2) + "\n", encoding="utf-8")
        try:
            meta_file.chmod(0o600)
        except OSError:
            pass

        print("\n" + "=" * 72)
        print("ENDPOINT READY")
        print(f"  Local base URL   : {local_base}")
        if tunnel_url:
            print(f"  Public base URL  : {public_base}")
        if ssh_tunnel_hint:
            print(f"  SSH tunnel cmd   : {ssh_tunnel_hint}")
        if ssm_tunnel_hint:
            print(f"  AWS SSM tunnel   : {ssm_tunnel_hint}")
        print(f"  Model name       : {plan.served_model_name}")
        print(f"  Server PID       : {server_proc.pid} (log: {server_log})")
        if km_proc:
            print(f"  Key Manager PID  : {km_proc.pid} (log: {km_log})")
            print(f"  Key Manager UI   : {public_origin}/keys")
            print(f"  UI Admin Token   : {ui_admin_token}")
            if idle_minutes > 0:
                print(f"  Idle shutdown    : {idle_minutes:g} min without /v1/* traffic")
            print(
                f"  Issue via SSH    : python3 {km_script} --db {km_db} issue --name alice"
            )
            print(
                f"  List / Revoke    : python3 {km_script} --db {km_db} list | revoke <id|name>"
            )
        if tunnel_proc:
            print(f"  Tunnel PID       : {tunnel_proc.pid} (log: {tunnel_log})")
        if not tunnel_proc and public_host not in ("127.0.0.1", "localhost"):
            print(
                f"  Firewall note    : Keep tcp:{public_port} behind TLS/VPC/Tailscale, or bind --host 127.0.0.1 for SSH-only."
            )
        if not args.key_manager:
            if args.api_key:
                print("  Auth header      : Authorization: Bearer <api-key>")
                if generated_key:
                    print(f"  Generated API key: {args.api_key}")
            else:
                print("  WARNING          : Auth DISABLED (--no-auth). Do not expose publicly.")
        print(f"  Metadata file    : {meta_file}")
        print("=" * 72 + "\n", flush=True)

        if args.smoke_test:
            if args.key_manager:
                # Issue temporary key via key_manager CLI, verify 401 -> 200 -> revoke -> 401
                out = run_cmd(
                    [sys.executable, str(km_script), "--db", str(km_db), "issue", "--name", "smoke-test", "--json"],
                    capture=True,
                )
                temp = json.loads(out.stdout)
                try:
                    run_smoke_test(local_base, plan.served_model_name, temp["api_key"])
                finally:
                    run_cmd(
                        [sys.executable, str(km_script), "--db", str(km_db), "revoke", str(temp["id"])],
                        check=False,
                    )
            else:
                run_smoke_test(local_base, plan.served_model_name, args.api_key)

        if args.background:
            log("Running in background mode; exiting launcher.")
            return 0

        log("Press Ctrl+C to stop server" + (" and tunnel." if tunnel_proc else "."))
        while server_proc.poll() is None and (km_proc is None or km_proc.poll() is None):
            time.sleep(2)
        return server_proc.returncode or 0
    except KeyboardInterrupt:
        log("Shutting down...")
        return 0
    finally:
        if not args.background:
            if plan.runtime == "docker" and plan.docker_container:
                run_cmd(["docker", "stop", plan.docker_container], check=False, capture=True)
            for p in (tunnel_proc, km_proc, server_proc):
                if p is not None and p.poll() is None:
                    p.terminate()
            for p in (tunnel_proc, km_proc, server_proc):
                if p is not None:
                    try:
                        p.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        p.kill()
            server_fp.close()
            if km_fp is not None:
                km_fp.close()


if __name__ == "__main__":
    raise SystemExit(main())
