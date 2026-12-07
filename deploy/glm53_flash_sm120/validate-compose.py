#!/usr/bin/env python3
"""Fail-closed semantic validation for the node06 GLM TP2 replicas."""

import hashlib
import json
import pathlib
import subprocess
import sys


ROOT = pathlib.Path(__file__).resolve().parent
COMPOSE = ROOT / "docker-compose.yaml"
EXPECTED_IMAGE = "sha256:f5a5229487e7d53e13c5164256e2c416a1bac086bf2c48b4bf2f57a227762c1b"
EXPECTED_BASE = "sha256:ec4243f940a179a27fea21895077efd47cd050501f99a1d2a5fecf7df2e7be71"
EXPECTED_PARSER = "8ed76f9da2aa782b3e9374d00687186624fd383e98acf9ba0d6ac9759e1425d7"
SWIGLU_PATCH = ROOT / "patch-swiglu-clamp.py"
IPC_PATCH = ROOT / "patch-pcie-ipc-chunked.py"
HICACHE_PATCH = ROOT / "patch-hicache-file-mamba-tp.py"
EXPECTED_HICACHE_EXTRA_CONFIG = (
    '{"max_size":"150G","eviction_ratio":0.9,"min_free_space":"200G",'
    '"enable_metadata_cache":true,"metadata_ttl":30}'
)


def fail(message: str) -> None:
    raise SystemExit(f"glm53 SM120 compose validation failed: {message}")


rendered = subprocess.run(
    ["docker", "compose", "-f", str(COMPOSE), "config", "--format", "json"],
    cwd=ROOT,
    check=True,
    capture_output=True,
    text=True,
)
config = json.loads(rendered.stdout)
services = config.get("services", {})
EXPECTED_ENGINES = {
    "glm53sm120-b": {
        "port": "8062",
        "devices": ["4", "5"],
        "cache": "/prod/engine-cache-sglang-glm53-sm120-v84-b",
        "hicache": "/prod/glm53-hicache/b",
    },
    "glm53sm120-c": {
        "port": "8063",
        "devices": ["6", "7"],
        "cache": "/prod/engine-cache-sglang-glm53-sm120-v84-c",
        "hicache": "/prod/glm53-hicache/c",
    },
    "glm53sm120-d": {
        "port": "8065",
        "devices": ["0", "1"],
        "cache": "/prod/engine-cache-sglang-glm53-sm120-v84-d",
        "hicache": "/prod/glm53-hicache/d",
    },
    "glm53sm120-e": {
        "port": "8066",
        "devices": ["2", "3"],
        "cache": "/prod/engine-cache-sglang-glm53-sm120-v84-e",
        "hicache": "/prod/glm53-hicache/e",
    },
}
NUMA_CPUSET = {"0": "0-11,24-35", "2": "0-11,24-35", "4": "12-23,36-47", "6": "12-23,36-47"}
if set(services) != set(EXPECTED_ENGINES):
    fail("the file must define exactly the four reviewed TP2 replicas")

required = {
    "--tp=2",
    "--quantization=modelopt_mixed",
    "--kv-cache-dtype=fp8_e4m3",
    "--max-total-tokens=500000",
    "--max-running-requests=4",
    "--chunked-prefill-size=6144",
    "--max-prefill-tokens=6144",
    "--dsa-prefill-backend=flashinfer_sparse_mla",
    "--dsa-decode-backend=flashinfer_sparse_mla",
    "--tool-call-parser=glm47",
    "--reasoning-parser=glm45",
    "--mamba-max-states-per-path=2",
    "--enable-hierarchical-cache",
    "--hicache-size=7",
    "--hicache-mem-layout=page_first",
    "--hicache-io-backend=kernel",
    "--hicache-write-policy=write_through",
    "--hicache-storage-backend=file",
    "--hicache-storage-prefetch-policy=wait_complete",
    f"--hicache-storage-backend-extra-config={EXPECTED_HICACHE_EXTRA_CONFIG}",
}
seen_devices = set()
seen_caches = set()
seen_hicaches = set()
for name, expected in EXPECTED_ENGINES.items():
    service = services[name]
    if service.get("image") != EXPECTED_IMAGE:
        fail(f"{name} image is not the reviewed immutable digest")
    labels = service.get("labels", {})
    if labels.get("ai.ramjet.runtime.base-digest") != EXPECTED_BASE:
        fail(f"{name} does not identify the reviewed base image")
    if labels.get("ai.ramjet.runtime.glm47-parser-sha256") != EXPECTED_PARSER:
        fail(f"{name} does not identify the reviewed GLM47 parser")
    if labels.get("ai.ramjet.runtime.swiglu-clamp-patch-sha256") != hashlib.sha256(
        SWIGLU_PATCH.read_bytes()
    ).hexdigest():
        fail(f"{name} does not identify the committed SwiGLU clamp patch")
    if labels.get("ai.ramjet.runtime.pcie-ipc-chunked-patch-sha256") != hashlib.sha256(
        IPC_PATCH.read_bytes()
    ).hexdigest():
        fail(f"{name} does not identify the committed PCIe IPC chunking patch")
    if labels.get("ai.ramjet.runtime.hicache-file-mamba-tp-patch-sha256") != hashlib.sha256(
        HICACHE_PATCH.read_bytes()
    ).hexdigest():
        fail(f"{name} does not identify the committed HiCache file/Mamba-TP patch")
    if service.get("restart") != "unless-stopped":
        fail(f"{name} must come back after a host reboot (restart: unless-stopped)")
    if service.get("cpuset") != NUMA_CPUSET[expected["devices"][0]]:
        fail(f"{name} must remain NUMA-local to GPUs {expected['devices']}")
    if service.get("environment", {}).get("CUDA_VISIBLE_DEVICES") != "0,1":
        fail(f"{name} must expose exactly two container-local GPU ordinals")
    environment = service.get("environment", {})
    for key in (
        "SGLANG_ENABLE_PCIE_IPC_ALLREDUCE",
        "SGLANG_PCIE_IPC_TUNE",
        "SGLANG_PCIE_IPC_CHUNKED",
        "NCCL_CUMEM_ENABLE",
    ):
        if environment.get(key) != "1":
            fail(f"{name} must set {key}=1 (prefill off NCCL SHM; NCCL SHM NUMA-local)")
    if environment.get("SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR") != "/var/cache/sglang-hicache":
        fail(f"{name} must set SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=/var/cache/sglang-hicache")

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
    if len(devices) != 1 or devices[0].get("device_ids") != expected["devices"]:
        fail(f"{name} must own exactly host GPUs {expected['devices']}")
    for device in expected["devices"]:
        if device in seen_devices:
            fail(f"host GPU {device} is assigned to more than one replica")
        seen_devices.add(device)

    volumes = service.get("volumes", [])
    caches = [
        volume.get("source")
        for volume in volumes
        if volume.get("target") == "/root/.cache"
    ]
    if caches != [expected["cache"]]:
        fail(f"{name} must use its reviewed private compilation cache")
    if caches[0] in seen_caches:
        fail("replicas must not share a writable compilation cache")
    seen_caches.add(caches[0])

    hicaches = [
        volume.get("source")
        for volume in volumes
        if volume.get("target") == "/var/cache/sglang-hicache"
    ]
    if hicaches != [expected["hicache"]]:
        fail(f"{name} must mount its private NVMe L3 HiCache directory {expected['hicache']}")
    if hicaches[0] in seen_hicaches:
        fail("replicas must not share a writable L3 HiCache directory")
    seen_hicaches.add(hicaches[0])

    command = service.get("command", [])
    missing = sorted(required - set(command))
    if missing:
        fail(f"{name} missing required arguments: {', '.join(missing)}")
    if any(arg.startswith("--enable-int8-mamba-checkpoint") for arg in command):
        fail(f"{name}: int8 mamba checkpoints are not admitted on this build")

if seen_devices != {str(gpu) for gpu in range(8)}:
    fail("the GLM replica set must own exactly host GPUs 0-7")
print("glm53 SM120 compose validation: four TP2 replicas ok")
