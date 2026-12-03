#!/usr/bin/env python3
"""Compare one GLM-5.3-Flash TP rank against the pinned FlashInfer b12x path."""

import argparse
import contextlib
import ctypes
import json
from pathlib import Path
import statistics
import time

from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_dispatch import launch_sm120_moe
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_w4a16_prepare import (
    prepare_w4a16_packed_weights,
)
from safetensors import safe_open
import torch

EXPERTS = 288
HIDDEN = 4096
INTERMEDIATE = 1024
TOP_K = 8
MOE_PREFIX = "model.language_model.layers.3.mlp."
WEIGHT_FORMAT = "modelopt_e4m3_k32"
VARIANTS = 8
PROJECTION_NAMES = ("gate_proj", "up_proj", "down_proj")
PTR = ctypes.c_void_p


class Routing(ctypes.Structure):
    _fields_ = [
        ("ids", PTR),
        ("expert_routes", PTR),
        ("counts", PTR),
        ("tiles", PTR),
        ("tile_count", PTR),
        ("routes", ctypes.c_int),
        ("tokens", ctypes.c_int),
    ]


class Quantized(ctypes.Structure):
    _fields_ = [("values", PTR), ("scales", PTR)]


class Weights(ctypes.Structure):
    _fields_ = [("values", PTR), ("scales", PTR), ("global_scale", PTR)]


class Workspace(ctypes.Structure):
    _fields_ = [
        ("routing", Routing),
        ("input", Quantized),
        ("activated", Quantized),
        ("gate_up", PTR),
        ("projected", PTR),
        ("output", PTR),
    ]


def gpu(shape, dtype):
    return torch.empty(shape, device="cuda", dtype=dtype)


def emit(**result):
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


def load_checkpoint(model, rank):
    """Read only layer 3 routed experts, sliced as one TP2 rank."""
    path = model / "model.safetensors.index.json"
    weight_map = json.loads(path.read_text())["weight_map"]
    device_weights = [
        (
            gpu((EXPERTS, width, depth // 2), torch.uint8),
            gpu((EXPERTS, width, depth // 32), torch.float8_e4m3fn),
            gpu((EXPERTS,), torch.float32),
        )
        for width, depth in [(2 * INTERMEDIATE, HIDDEN), (HIDDEN, INTERMEDIATE)]
    ]
    alphas = torch.empty((3, EXPERTS), dtype=torch.float32)
    start = rank * INTERMEDIATE
    stop = start + INTERMEDIATE
    with contextlib.ExitStack() as stack:
        files = {}
        for name, filename in weight_map.items():
            if name.startswith(MOE_PREFIX) and filename not in files:
                files[filename] = stack.enter_context(
                    safe_open(model / filename, framework="pt", device="cpu")
                )

        def handle(name):
            key = MOE_PREFIX + name
            return files[weight_map[key]], key

        def tensor(name):
            file, key = handle(name)
            return file.get_tensor(key)

        for expert in range(EXPERTS):
            for projection, label in enumerate(PROJECTION_NAMES):
                prefix = f"experts.{expert}.{label}."
                alphas[projection, expert] = tensor(prefix + "weight_scale_2")
                if tensor(prefix + "input_scale").item() != 1:
                    raise RuntimeError("Expected neutral GLM input-scale checkpoint")
                weights, scales, _ = device_weights[projection == 2]
                for dest, field, divisor in [(weights, "weight", 2), (scales, "weight_scale", 32)]:
                    file, key = handle(prefix + field)
                    original = file.get_slice(key)
                    if projection == 2:
                        chunk = original[:, start // divisor : stop // divisor]
                        dest[expert].copy_(chunk)
                    else:
                        offset = projection * INTERMEDIATE
                        dest[expert, offset : offset + INTERMEDIATE].copy_(original[start:stop])
        router = tensor("gate.weight").to(device="cuda", dtype=torch.float32)
        bias = tensor("gate.e_score_correction_bias").to(device="cuda", dtype=torch.float32)

    if not torch.equal(alphas[0], alphas[1]):
        raise RuntimeError("Expected equal gate/up global scales for b12x")
    device_weights[0][2].copy_(alphas[0])
    device_weights[1][2].copy_(alphas[2])
    torch.cuda.synchronize()
    return device_weights, router, bias


def pack_mixed(weights, scales, global_scale):
    experts, width, packed_depth = weights.shape
    packed = weights.reshape(experts, width, packed_depth // 16, 16).transpose(1, 2)
    return (
        packed.contiguous(),
        scales.view(torch.uint8).transpose(1, 2).contiguous(),
        global_scale,
    )


def make_candidate(library, mixed_weights, x, ids, scores, out):
    tokens = x.shape[0]
    routes = tokens * TOP_K
    route_table = gpu((EXPERTS, tokens), torch.int32)
    counts = gpu((EXPERTS,), torch.int32)
    tiles = gpu((min(EXPERTS, routes) + routes // 16, 2), torch.int32)
    tile_count = gpu((1,), torch.int32)
    input_fp8 = gpu((tokens, HIDDEN), torch.uint8)
    input_scale = gpu((tokens, HIDDEN // 32), torch.float32)
    activated = gpu((routes, INTERMEDIATE), torch.uint8)
    act_scale = gpu((routes, INTERMEDIATE // 32), torch.float32)
    gate_up = gpu((routes, 2 * INTERMEDIATE), torch.float32)
    down = gpu((routes, HIDDEN), torch.bfloat16)
    workspace = Workspace(
        Routing(ids.data_ptr(), route_table.data_ptr(), counts.data_ptr(), tiles.data_ptr(),
                tile_count.data_ptr(), routes, tokens),
        Quantized(input_fp8.data_ptr(), input_scale.data_ptr()),
        Quantized(activated.data_ptr(), act_scale.data_ptr()),
        gate_up.data_ptr(), down.data_ptr(), out.data_ptr(),
    )
    fc1, fc2 = [Weights(*(tensor.data_ptr() for tensor in arm)) for arm in mixed_weights]

    def launch():
        # The graph and eager launches both borrow storage owned by this closure.
        status = library(x.data_ptr(), scores.data_ptr(), ctypes.byref(workspace),
                         ctypes.byref(fc1), ctypes.byref(fc2), torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"FP4 kernel launch CUDA error {status}")

    # Keep all allocation owners alive for the CUDA graph's full lifetime.
    launch.buffers = (mixed_weights, ids, route_table, counts, tiles, tile_count,
                      input_fp8, input_scale, activated, act_scale, gate_up, down, out)
    return launch


def make_baseline(weights, prepared, x, ids, scores, out):
    def launch():
        launch_sm120_moe(
            a=x, topk_ids=ids, topk_weights=scores,
            w1_weight=weights[0][0], w1_weight_sf=weights[0][1], w1_alpha=weights[0][2],
            w2_weight=weights[1][0], w2_weight_sf=weights[1][1], w2_alpha=weights[1][2],
            num_experts=EXPERTS, top_k=TOP_K, num_local_experts=EXPERTS,
            scatter_output=out, activation="silu", swiglu_limit=10.0,
            quant_mode="w4a16", source_format=WEIGHT_FORMAT, _prepared_weights=prepared,
        )
    return launch


def inputs(router, bias, tokens, variant):
    rng = torch.Generator(device="cuda").manual_seed(20361203 + tokens * 37 + variant)
    hidden = torch.randn((tokens, HIDDEN), device="cuda", generator=rng)
    hidden *= (0.25, 1.0, 4.0, 8.0)[variant % 4]
    if variant % 2:
        hidden[:, ::127] *= 4
    x = hidden.bfloat16()
    logits = (x.float() @ router.T).sigmoid()
    ids = (logits + bias).topk(TOP_K).indices
    scores = logits.gather(-1, ids)
    scores = scores / scores.sum(-1, keepdim=True)
    return x, ids.to(torch.int32), scores


def reference(weights, x, ids, scores):
    """Independent one-token FP32 operation with the original packed weights."""
    table = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6],
                         device="cuda")

    def project(arm, expert, activation):
        weight, scales, alpha = arm
        packed = weight[expert]
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(packed.shape[0], -1)
        values = table[codes.long()].reshape(packed.shape[0], -1, 32)
        dense = (values * scales[expert].float()[:, :, None]).flatten(1)
        return (dense @ activation.float()) * alpha[expert]

    expected = torch.zeros(HIDDEN, device="cuda")
    for expert, score in zip(ids[0].tolist(), scores[0]):
        gate, up = project(weights[0], expert, x[0]).chunk(2)
        activated = (torch.nn.functional.silu(gate.clamp_max(10))
                     * up.clamp(-10, 10)).bfloat16()
        expected += score * project(weights[1], expert, activated).bfloat16().float()
    return expected


def errors(actual, expected):
    actual = actual.float()
    expected = expected.float()
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise RuntimeError("Nonfinite output")
    residual = torch.linalg.vector_norm(actual - expected)
    norm = torch.linalg.vector_norm(expected)
    cosine = torch.nn.functional.cosine_similarity(
        actual.flatten(), expected.flatten(), dim=0
    )
    return (residual / norm).item(), cosine.item()


def measure(arms, outputs, eager_timing):
    for steps in arms:
        for step in steps:
            step()
    torch.cuda.synchronize()
    graph_drift = None
    if eager_timing:
        def replay(arm):
            for step in arms[arm]:
                step()
    else:
        graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
        for graph, steps in zip(graphs, arms):
            with torch.cuda.graph(graph):
                for step in steps:
                    step()
            for _ in range(4):
                graph.replay()
        torch.cuda.synchronize()
        graph_drift = [
            max(errors(output, eager)[0] for output, eager in arm)
            for arm in outputs
        ]

        def replay(arm):
            graphs[arm].replay()

    repeats = 6
    samples = [[], []]
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for pair in range(21):
        for i in (pair % 2, 1 - pair % 2):
            start.record()
            for _ in range(repeats):
                replay(i)
            end.record()
            end.synchronize()
            samples[i].append(start.elapsed_time(end) * 1000 / (repeats * VARIANTS))
    return samples, graph_drift


def examine(tokens, rank, weights, prepared, mixed, router, bias, library, eager_timing):
    arms = [[], []]
    outputs = [[], []]
    distinct = set()
    for variant in range(VARIANTS):
        x, ids, scores = inputs(router, bias, tokens, variant)
        base = torch.empty_like(x)
        trial = torch.empty_like(x)
        arms[0].append(make_baseline(weights, prepared, x, ids, scores, base))
        arms[1].append(make_candidate(library, mixed, x, ids, scores, trial))
        arms[0][-1]()
        arms[1][-1]()
        outputs[0].append((base, base.clone()))
        outputs[1].append((trial, trial.clone()))
        distinct.update(int(expert) for expert in ids.flatten().tolist())
        if tokens == 1 and variant < 4:
            expected = reference(weights, x, ids, scores)
            reference_rms, reference_cosine = errors(base[0], expected)
            candidate_rms, candidate_cosine = errors(trial[0], expected)
            emit(stage="reference", rank=rank, variant=variant, base_rms=reference_rms,
                 base_cosine=reference_cosine, candidate_rms=candidate_rms,
                 candidate_cosine=candidate_cosine)
            if reference_rms > 0.015 or reference_cosine < 0.999:
                raise RuntimeError("FlashInfer baseline failed independent checkpoint reference")

    emit(stage="eager_ready", rank=rank, tokens=tokens)
    (baseline, candidate), graph_drift = measure(arms, outputs, eager_timing)
    output_errors = [errors(trial, base) for (base, _), (trial, _) in zip(*outputs)]
    worst_rms = max(rms for rms, _ in output_errors)
    lowest_cosine = min(cosine for _, cosine in output_errors)
    emit(stage="comparison", rank=rank, tokens=tokens, routed_experts=len(distinct),
         timing_mode="eager" if eager_timing else "graph",
         graph_relative_rms=graph_drift,
         worst_relative_rms=worst_rms, lowest_cosine=lowest_cosine,
         quality_pass=worst_rms <= 0.05 and lowest_cosine >= 0.998
         and (graph_drift is None or max(graph_drift) <= 0.015),
         baseline_p50_us=statistics.median(baseline), candidate_p50_us=statistics.median(candidate),
         baseline_p95_us=sorted(baseline)[19], candidate_p95_us=sorted(candidate)[19],
         baseline_samples_us=baseline, candidate_samples_us=candidate)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    parser.add_argument("--eager", action="store_true", help="time eager launches without CUDA graphs")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("A single isolated SM120 GPU is required")
    if torch.cuda.mem_get_info()[0] < 24 * 1024**3:
        raise RuntimeError("Insufficient VRAM for two independently packed arms")

    library = ctypes.CDLL(str(args.library)).run_routed_fp4
    library.argtypes = [PTR, PTR, ctypes.POINTER(Workspace),
                        ctypes.POINTER(Weights), ctypes.POINTER(Weights), PTR]
    library.restype = ctypes.c_int
    start = time.monotonic()
    weights, router, bias = load_checkpoint(args.model, args.rank)
    mixed = [pack_mixed(*arm) for arm in weights]
    prepared = prepare_w4a16_packed_weights(
        *weights[0], *weights[1], activation="silu", params_dtype=torch.bfloat16,
        # The input assembled from independent checkpoint projections is
        # physically gate then up. The serving loader first builds up then gate.
        source_format=WEIGHT_FORMAT, w13_layout="gate_up",
    )
    emit(stage="loaded", rank=args.rank, weights_seconds=time.monotonic() - start,
         flashinfer_source_format=prepared.source_format, scale_format=prepared.scale_format)
    for tokens in (1, 8, 32, 128, 256):
        examine(tokens, args.rank, weights, prepared, mixed, router, bias, library, args.eager)
    emit(stage="complete", rank=args.rank, total_seconds=time.monotonic() - start)


if __name__ == "__main__":
    main()
