#!/usr/bin/env python3
"""Fail-closed semantic validation for the node06 NemoChonk-Nano-95B stack."""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys


ROOT = pathlib.Path(__file__).resolve().parent
COMPOSE = ROOT / "docker-compose.yaml"
EXPECTED_IMAGE = (
    "sha256:"
    "92768bf60113b97f73eafba1ae995be7bf6a43e6e7d8a25f5d822051571ff109"
)
SHA256_IMAGE_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
EXPECTED_RUNTIME_REPO = "shisa-ai/Mistral5-NemoChonk-Preview"
EXPECTED_RUNTIME_REV = "07d5c5cc1216c6513425024a1da11646819e3a2d"
EXPECTED_HUMMING_KERNELS = "0.1.21.post1"
EXPECTED_BASE_IMAGE = (
    "vllm/vllm-openai@sha256:"
    "375135fb0a923b3172e5a87f4d403cb5c15c3620a004426ab57b5807a4b6ccb0"
)
EXPECTED_WHEEL_COMMIT = "5443de9e975463966b139b7d0432f074b3f0cfc2"
EXPECTED_MODEL_NAME = "nemochonk-nano-95b-preview"
EXPECTED_MODEL_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
EXPECTED_MODEL_REV = "001e8a39c5a0559a4da5683056bcc5547f0a2a18"
EXPECTED_MODEL_DIR = "/prod/models/mistralai/NemoChonk-Nano-95B-A7B-Preview-001e8a39"
EXPECTED_ENGINES = {
    "nemochonk-nano-95b-preview": {
        "port": "8072",
        "device": "6",
        "cache": "/prod/engine-cache-vllm-nemochonk-nano-preview-v2",
        "repo": EXPECTED_MODEL_REPO,
        "rev": EXPECTED_MODEL_REV,
        "model_dir": EXPECTED_MODEL_DIR,
    },
    "nemochonk-nano-95b-preview-b": {
        "port": "8073",
        "device": "7",
        "cache": "/prod/engine-cache-vllm-nemochonk-nano-preview-b-v2",
        "repo": EXPECTED_MODEL_REPO,
        "rev": EXPECTED_MODEL_REV,
        "model_dir": EXPECTED_MODEL_DIR,
    },
}
EXPECTED_QUANT_CONFIG = {
    "targets": {
        "re:.*lm_head$": "nvfp4_weight_only",
        r"re:.*self_attn\.wqkv_gate$": "mxfp4",
        r"re:.*\.mlp\.w[12]$": "nvfp4_weight_only",
        r"re:.*shared_experts\.w2$": "nvfp4_weight_only",
    }
}
EXPECTED_SPEC_CONFIG = {
    "method": "mtp",
    "num_speculative_tokens": 3,
    "draft_lm_head_quantization": "nvfp4",
    "draft_vocab_file": "/opt/mistral5-vllm/mistral5-mtp-draft-vocab-alpha128k.txt",
    "num_speculative_tokens_per_batch_size": [[1, 4, 3], [5, 64, 2]],
}
EXPECTED_COMPILATION_CONFIG = {
    "decode_cudagraph_capture_request_sizes": [1, 2, 4, 8, 16, 32, 64],
    "prefill_cudagraph_capture_token_sizes": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
}


def fail(message: str) -> None:
    raise ValueError(message)


def render() -> dict:
    rendered = subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE), "config", "--format", "json"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(rendered.stdout)


def option_value(command: list[str], name: str) -> str | None:
    for index, argument in enumerate(command):
        if argument == name:
            if index + 1 >= len(command):
                return None
            return command[index + 1]
        if argument.startswith(name + "="):
            return argument.split("=", 1)[1]
    return None


def validate(config: dict) -> None:
    if config.get("name") != "nemochonk_nano_95b":
        fail("unexpected Compose project name")
    services = config.get("services", {})
    if set(services) != set(EXPECTED_ENGINES):
        fail("the file must define exactly the two reviewed TP1 Nano replicas")

    if not SHA256_IMAGE_RE.fullmatch(EXPECTED_IMAGE):
        fail("EXPECTED_IMAGE must carry a valid 64-hex sha256 digest")
    seen_devices: set[str] = set()
    for name, expected in EXPECTED_ENGINES.items():
        service = services[name]
        image = service.get("image") or ""
        if not SHA256_IMAGE_RE.fullmatch(image) or image != EXPECTED_IMAGE:
            fail(f"{name} image is not the reviewed immutable local image digest")
        if service.get("pull_policy") != "never":
            fail(f"{name} must use pull_policy: never for the local SM120 image")
        if service.get("entrypoint") != ["vllm", "serve"]:
            fail(f"{name} entrypoint must be vllm serve")
        if service.get("restart") != "unless-stopped":
            fail(f"{name} must come back after a host reboot (restart: unless-stopped)")
        if service.get("init") is not True:
            fail(f"{name} must run with init: true for signal handling")
        if service.get("ipc") != "host":
            fail(f"{name} must use host IPC for vLLM worker transport")
        if service.get("stop_grace_period") not in ("120s", "2m0s"):
            fail(f"{name} must keep stop_grace_period: 120s")
        if service.get("cpuset") != "12-23,36-47":
            fail(f"{name} must remain NUMA-local to GPUs 6-7 (cpuset 12-23,36-47)")

        labels = service.get("labels", {})
        expected_labels = {
            "ai.ramjet.model.repository": expected["repo"],
            "ai.ramjet.model.revision": expected["rev"],
            "ai.ramjet.runtime.repository": EXPECTED_RUNTIME_REPO,
            "ai.ramjet.runtime.revision": EXPECTED_RUNTIME_REV,
            "ai.ramjet.runtime.humming-kernels": EXPECTED_HUMMING_KERNELS,
            "ai.ramjet.runtime.base-image": EXPECTED_BASE_IMAGE,
            "ai.ramjet.runtime.precompiled-wheel-commit": EXPECTED_WHEEL_COMMIT,
        }
        for key, value in expected_labels.items():
            if labels.get(key) != value:
                fail(f"{name} label {key} must be {value!r}")

        env = service.get("environment", {})
        for key, value in (
            ("CUDA_DEVICE_ORDER", "PCI_BUS_ID"),
            ("HF_HUB_OFFLINE", "1"),
            ("TRANSFORMERS_OFFLINE", "1"),
            ("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "1536"),
            ("TORCHINDUCTOR_CACHE_DIR", "/root/.cache/torchinductor"),
            ("TRITON_CACHE_DIR", "/root/.cache/triton"),
            ("CUDA_CACHE_PATH", "/root/.cache/nv/ComputeCache"),
        ):
            if env.get(key) != value:
                fail(f"{name} must set {key}={value}")

        ports = service.get("ports", [])
        if (
            len(ports) != 1
            or ports[0].get("host_ip") != "127.0.0.1"
            or str(ports[0].get("published")) != expected["port"]
            or ports[0].get("target") != 8000
        ):
            fail(f"{name} API must bind only 127.0.0.1:{expected['port']}")

        devices = (
            service.get("deploy", {})
            .get("resources", {})
            .get("reservations", {})
            .get("devices", [])
        )
        if len(devices) != 1 or devices[0].get("device_ids") != [expected["device"]]:
            fail(f"{name} must reserve only GPU {expected['device']}")
        for dev in devices[0]["device_ids"]:
            if dev in seen_devices:
                fail(f"duplicate GPU reservation {dev}")
            seen_devices.add(dev)

        volumes = {v.get("target"): v for v in service.get("volumes", [])}
        model_vol = volumes.get("/models/model", {})
        if (
            model_vol.get("read_only") is not True
            or model_vol.get("source") != expected["model_dir"]
        ):
            fail(f"{name} model mount must be the read-only pinned checkpoint")
        cache_vol = volumes.get("/root/.cache", {})
        if (
            cache_vol.get("read_only") is True
            or cache_vol.get("source") != expected["cache"]
        ):
            fail(f"{name} must use dedicated writable cache {expected['cache']}")
        if any(v.get("source") == "/var/run/docker.sock" for v in service.get("volumes", [])):
            fail(f"{name} must not mount the Docker socket")

        command = service.get("command", [])
        if not command or command[0] != "/models/model":
            fail(f"{name} command must start with the /models/model checkpoint path")
        expected_options = {
            "--served-model-name": EXPECTED_MODEL_NAME,
            "--host": "0.0.0.0",
            "--port": "8000",
            "--tensor-parallel-size": "1",
            "--tokenizer-mode": "mistral",
            "--config-format": "mistral",
            "--load-format": "mistral",
            "--linear-backend": "humming",
            "--reasoning-parser": "mistral",
            "--tool-call-parser": "mistral",
            "--max-model-len": "1048576",
            "--max-num-batched-tokens": "8192",
            "--max-num-seqs": "64",
        }
        for option, value in expected_options.items():
            actual = option_value(command, option)
            if actual != value:
                fail(f"{name} option {option} must be {value!r}, got {actual!r}")

        for option, expected_json in (
            ("--quantization-config", EXPECTED_QUANT_CONFIG),
            ("--speculative-config", EXPECTED_SPEC_CONFIG),
            ("--compilation-config", EXPECTED_COMPILATION_CONFIG),
        ):
            raw = option_value(command, option)
            if raw is None:
                fail(f"{name} missing required option {option}")
            # docker compose config --format json re-escapes literal '$' as '$$'
            # for round-tripping; normalize before validating JSON payload.
            parsed = json.loads(raw.replace("$$", "$"))
            if parsed != expected_json:
                fail(f"{name} option {option} must be {expected_json!r}, got {parsed!r}")

        if option_value(command, "--gpu-memory-utilization") is not None:
            fail(f"{name} must leave gpu_memory_utilization unset for the extensible KV cache")
        for flag in (
            "--enable-auto-tool-choice",
            "--enable-prefix-caching",
            "--enable-chunked-prefill",
            "--enable-prompt-tokens-details",
        ):
            if flag not in command:
                fail(f"{name} missing required flag {flag}")


def main() -> int:
    try:
        validate(render())
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError, ValueError) as error:
        print(f"nemochonk nano 95b compose validation failed: {error}", file=sys.stderr)
        return 1
    print("nemochonk nano 95b compose validation: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
