// SM120 W4A8 routed MoE comparison kernel. Checkpoint E4M3 scales stay exact.
// Build a shared library with nvcc -O3 -gencode arch=compute_120a,code=sm_120a
// -Xcompiler=-fPIC --shared sm120_routed_fp4.cu.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

constexpr int experts = 288;
constexpr int top_k = 8;
constexpr int hidden = 4096;
constexpr int intermediate = 1024;
constexpr int tile_rows = 16;

struct Routing {
    const int* ids;
    int* expert_routes;
    int* counts;
    int2* tiles;
    int* tile_count;
    int routes;
    int tokens;
};

struct Weights {
    // K32-major within each expert, with 16 packed FP4 bytes per column.
    const uint16_t* values;
    const uint8_t* scales;
    const float* global;
};

struct Quantized {
    uint32_t* values;
    float* scales;
};

struct Workspace {
    Routing routing;
    Quantized input;
    Quantized activated;
    float* gate_up;
    __nv_bfloat16* projected;
    __nv_bfloat16* output;
};

__global__ void plan_routes(Routing routing) {
    int expert = threadIdx.x;
    routing.counts[expert] = 0;
    if (expert == 0) *routing.tile_count = 0;
    __syncthreads();
    for (int route = expert; route < routing.routes; route += experts) {
        int id = routing.ids[route];
        int slot = atomicAdd(routing.counts + id, 1);
        routing.expert_routes[id * routing.tokens + slot] = route;
    }
    __syncthreads();
    int tiles = (routing.counts[expert] + tile_rows - 1) / tile_rows;
    if (tiles) {
        int first = atomicAdd(routing.tile_count, tiles);
        for (int i = 0; i < tiles; ++i) {
            routing.tiles[first + i] = make_int2(expert, i * tile_rows);
        }
    }
}

__device__ void quantize(float value, Quantized output, int row, int groups, int group) {
    int lane = threadIdx.x % 32;
    float amax = fabsf(value);
    for (int stride = 16; stride > 0; stride /= 2)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, stride));

    float scale = amax > 0 ? amax / 448.f : 1.f;
    __nv_fp8_e4m3 quantized(value / scale);
    reinterpret_cast<uint8_t*>(output.values)[(row * groups + group) * 32 + lane] =
        quantized.__x;
    if (lane == 0) output.scales[row * groups + group] = scale;
}

__global__ void quantize_input(const __nv_bfloat16* input, Quantized output) {
    int row = blockIdx.y;
    int group = blockIdx.x * 4 + threadIdx.x / 32;
    quantize(float(input[row * hidden + group * 32 + threadIdx.x % 32]),
             output, row, hidden / 32, group);
}

__global__ void activate(const float* input, Quantized output) {
    int route = blockIdx.y;
    int group = blockIdx.x * 4 + threadIdx.x / 32;
    int column = group * 32 + threadIdx.x % 32;
    int base = route * 2 * intermediate + column;
    float gate = fminf(input[base], 10.f);
    float up = fminf(fmaxf(input[base + intermediate], -10.f), 10.f);
    float value = float(__float2bfloat16((gate / (1.f + expf(-gate))) * up));
    quantize(value, output, route, intermediate / 32, group);
}

__device__ uint32_t expand(uint16_t packed) {
    return ((packed & 0x000fu) << 2) | ((packed & 0x00f0u) << 6) |
           ((packed & 0x0f00u) << 10) | ((packed & 0xf000u) << 14);
}

__device__ float scale_value(uint8_t bits) {
    __nv_fp8_e4m3 value;
    value.__x = bits;
    return float(value);
}

__device__ void mixed_dot(float (&out)[4], uint4 a, uint32_t lo, uint32_t hi) {
    constexpr uint32_t unit = 0x7f7f7f7f;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3}, %10, {0,1}, %10, {0,1};"
        : "+f"(out[0]), "+f"(out[1]), "+f"(out[2]), "+f"(out[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(lo), "r"(hi), "r"(unit));
}

__device__ int route_at(Routing routing, int2 tile, int row) {
    int slot = tile.y + row;
    return slot < routing.counts[tile.x] ?
        routing.expert_routes[tile.x * routing.tokens + slot] : -1;
}

template<bool first>
__global__ void project(Workspace work, Weights weight) {
    if (int(blockIdx.y) >= *work.routing.tile_count) return;
    constexpr int depth = first ? hidden : intermediate;
    constexpr int columns = first ? 2 * intermediate : hidden;
    constexpr int groups = depth / 32;
    int2 tile = work.routing.tiles[blockIdx.y];
    int lane = threadIdx.x % 32;
    int group = lane / 4;
    int element = lane % 4;
    int column_tile = (blockIdx.x * 4 + threadIdx.x / 32) * 8;
    int output_column = column_tile + element * 2;
    int route_lo = route_at(work.routing, tile, group);
    int route_hi = route_at(work.routing, tile, group + 8);
    Quantized input = first ? work.input : work.activated;
    int row_lo = first ? route_lo / top_k : route_lo;
    int row_hi = first ? route_hi / top_k : route_hi;

    int b_column = column_tile + group;
    const uint16_t* b = weight.values + ((tile.x * groups) * columns + b_column) * 8;
    const uint8_t* s = weight.scales + (tile.x * groups) * columns + output_column;
    float result[4] = {};
    for (int k = 0; k < groups; ++k) {
        int lo = row_lo * groups + k;
        int hi = row_hi * groups + k;
        uint4 a = make_uint4(route_lo < 0 ? 0 : input.values[lo * 8 + element],
                             route_hi < 0 ? 0 : input.values[hi * 8 + element],
                             route_lo < 0 ? 0 : input.values[lo * 8 + element + 4],
                             route_hi < 0 ? 0 : input.values[hi * 8 + element + 4]);
        float partial[4] = {};
        mixed_dot(partial, a, expand(b[k * columns * 8 + element]),
                  expand(b[k * columns * 8 + element + 4]));
        float even = scale_value(s[k * columns]);
        float odd = scale_value(s[k * columns + 1]);
        float low_scale = route_lo < 0 ? 0 : input.scales[lo];
        float high_scale = route_hi < 0 ? 0 : input.scales[hi];
        result[0] = fmaf(partial[0], low_scale * even, result[0]);
        result[1] = fmaf(partial[1], low_scale * odd, result[1]);
        result[2] = fmaf(partial[2], high_scale * even, result[2]);
        result[3] = fmaf(partial[3], high_scale * odd, result[3]);
    }

    float global = weight.global[tile.x];
    if (route_lo >= 0) {
        int index = route_lo * columns + output_column;
        if constexpr (first) {
            work.gate_up[index] = result[0] * global;
            work.gate_up[index + 1] = result[1] * global;
        } else {
            work.projected[index] = __float2bfloat16(result[0] * global);
            work.projected[index + 1] = __float2bfloat16(result[1] * global);
        }
    }
    if (route_hi >= 0) {
        int index = route_hi * columns + output_column;
        if constexpr (first) {
            work.gate_up[index] = result[2] * global;
            work.gate_up[index + 1] = result[3] * global;
        } else {
            work.projected[index] = __float2bfloat16(result[2] * global);
            work.projected[index + 1] = __float2bfloat16(result[3] * global);
        }
    }
}

__global__ void combine(const __nv_bfloat16* down, const float* scores,
                        __nv_bfloat16* output) {
    int row = blockIdx.y;
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    float result = 0;
    for (int i = 0; i < top_k; ++i) {
        int route = row * top_k + i;
        result = fmaf(float(down[route * hidden + column]), scores[route], result);
    }
    output[row * hidden + column] = __float2bfloat16(result);
}

extern "C" int run_routed_fp4(const __nv_bfloat16* input, const float* scores,
                              const Workspace* work, const Weights* gate_up,
                              const Weights* down, cudaStream_t stream) {
    Routing routing = work->routing;
    int tiles = min(experts, routing.routes) + routing.routes / tile_rows;
    plan_routes<<<1, experts, 0, stream>>>(routing);
    quantize_input<<<dim3(hidden / 128, routing.tokens), 128, 0, stream>>>(input, work->input);
    project<true><<<dim3(2 * intermediate / 32, tiles), 128, 0, stream>>>(*work, *gate_up);
    activate<<<dim3(intermediate / 128, routing.routes), 128, 0, stream>>>(
        work->gate_up, work->activated);
    project<false><<<dim3(hidden / 32, tiles), 128, 0, stream>>>(*work, *down);
    combine<<<dim3(hidden / 128, routing.tokens), 128, 0, stream>>>(
        work->projected, scores, work->output);
    return cudaGetLastError();
}
