// Standalone SM120 scout for packed E2M1 weights with exact K32 E4M3
// scales. Build with nvcc -O3 -gencode arch=compute_120a,code=sm_120a sm120_grouped_fp4.cu.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr int experts = 16;
constexpr int rows = 16;
constexpr int columns = 512;
constexpr int depth = 768;
constexpr int blocks_k = depth / 32;

__device__ uint32_t packed_fragment(uint16_t packed) {
    return ((packed & 0x000fu) << 2) | ((packed & 0x00f0u) << 6) |
           ((packed & 0x0f00u) << 10) | ((packed & 0xf000u) << 14);
}

__device__ float fp8(uint8_t code) {
    __nv_fp8_e4m3 value;
    value.__x = code;
    return static_cast<float>(value);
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

__device__ void bf16_dot(float (&out)[4], uint4 a, uint2 b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(out[0]), "+f"(out[1]), "+f"(out[2]), "+f"(out[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

// A and B are row-major and column-major respectively. Each warp computes
// a 16-by-8 tile of one expert. Every expert has distinct weights and inputs.
template<bool mixed>
__global__ void project(const uint32_t* a8, const uint16_t* b4, const uint8_t* scales,
                        const uint32_t* a16, const uint32_t* b16, float* output,
                        int active_rows) {
    int lane = threadIdx.x % 32;
    int column_tile = (blockIdx.x * 4 + threadIdx.x / 32) * 8;
    int expert = blockIdx.y;
    int group = lane / 4;
    int element = lane % 4;
    int row0 = group;
    int row1 = group + 8;
    int col_b = column_tile + group;
    int col_out = column_tile + element * 2;
    float result[4] = {};
    if constexpr (mixed) {
        const uint32_t* a0 = a8 + (expert * rows + row0) * (depth / 4) + element;
        const uint32_t* a1 = a0 + 8 * (depth / 4);
        const uint16_t* b = b4 + (expert * columns + col_b) * (depth / 4) + element;
        const uint8_t* s = scales + (expert * columns + col_out) * blocks_k;
        for (int k = 0; k < blocks_k; ++k) {
            int offset = k * 8;
            uint4 a = make_uint4(row0 < active_rows ? a0[offset] : 0,
                                 row1 < active_rows ? a1[offset] : 0,
                                 row0 < active_rows ? a0[offset + 4] : 0,
                                 row1 < active_rows ? a1[offset + 4] : 0);
            float partial[4] = {};
            mixed_dot(partial, a, packed_fragment(b[offset]), packed_fragment(b[offset + 4]));
            float even = fp8(s[k]);
            float odd = fp8(s[k + blocks_k]);
            result[0] = fmaf(partial[0], even, result[0]);
            result[1] = fmaf(partial[1], odd, result[1]);
            result[2] = fmaf(partial[2], even, result[2]);
            result[3] = fmaf(partial[3], odd, result[3]);
        }
    } else {
        const uint32_t* a0 = a16 + (expert * rows + row0) * (depth / 2) + element;
        const uint32_t* a1 = a0 + 8 * (depth / 2);
        const uint32_t* b = b16 + (expert * columns + col_b) * (depth / 2) + element;
        for (int offset = 0; offset < depth / 2; offset += 8) {
            uint4 a = make_uint4(row0 < active_rows ? a0[offset] : 0,
                                 row1 < active_rows ? a1[offset] : 0,
                                 row0 < active_rows ? a0[offset + 4] : 0,
                                 row1 < active_rows ? a1[offset + 4] : 0);
            bf16_dot(result, a, make_uint2(b[offset], b[offset + 4]));
        }
    }
    float* tile = output + expert * rows * columns + col_out;
    if (row0 < active_rows) {
        tile[row0 * columns] = result[0];
        tile[row0 * columns + 1] = result[1];
    }
    if (row1 < active_rows) {
        tile[row1 * columns] = result[2];
        tile[row1 * columns + 1] = result[3];
    }
}

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA %s\n", cudaGetErrorName(status));
        std::exit(2);
    }
}

template<class T>
static T* upload(const std::vector<T>& values) {
    T* device;
    check(cudaMalloc(&device, values.size() * sizeof(T)));
    check(cudaMemcpy(device, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
    return device;
}

static float decode_fp8(uint8_t code) {
    __nv_fp8_e4m3 value;
    value.__x = code;
    return static_cast<float>(value);
}

static float decode_fp4(uint8_t code) {
    constexpr float magnitude[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    return (code & 8) ? -magnitude[code & 7] : magnitude[code];
}

static uint32_t random_word(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

int main(int argc, char**) {
    if (argc != 1) return 2;
    int devices;
    check(cudaGetDeviceCount(&devices));
    if (devices != 1) return 2;
    constexpr size_t minimum_free = 32 * 1024 * 1024;
    size_t free_bytes, total_bytes;
    check(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (free_bytes < minimum_free) {
        std::fprintf(stderr, "Free VRAM after context creation: %zu bytes, need %zu\n",
                     free_bytes, minimum_free);
        return 2;
    }
    std::printf("free_bytes_after_context=%zu\n", free_bytes);

    // A finite signed E4M3 range with both mantissa and exponent variation.
    // The scale's mantissa is preserved in the mixed path's FP32 epilogue.
    uint32_t rng = 0x1936a7db;
    std::vector<uint8_t> activation(experts * rows * depth);
    std::vector<uint8_t> scale(experts * columns * blocks_k);
    std::vector<uint16_t> packed(experts * columns * depth / 4);
    std::vector<__nv_bfloat16> activation_bf16(activation.size());
    std::vector<__nv_bfloat16> weight_bf16(experts * columns * depth);
    for (size_t i = 0; i < activation.size(); ++i) {
        uint32_t random = random_word(rng);
        activation[i] = (0x20u + (random % 32)) | ((random >> 24) & 0x80u);
        activation_bf16[i] = __float2bfloat16(decode_fp8(activation[i]));
    }
    for (uint8_t& value : scale) value = 0x28 + random_word(rng) % 32;
    for (size_t i = 0; i < packed.size(); ++i) {
        packed[i] = random_word(rng);
        for (int j = 0; j < 4; ++j) {
            size_t index = i * 4 + j;
            weight_bf16[index] = __float2bfloat16(
                decode_fp4((packed[i] >> (4 * j)) & 15) * decode_fp8(scale[index / 32]));
        }
    }

    auto* a8 = reinterpret_cast<const uint32_t*>(upload(activation));
    auto* a16 = reinterpret_cast<const uint32_t*>(upload(activation_bf16));
    auto* b16 = reinterpret_cast<const uint32_t*>(upload(weight_bf16));
    auto* b4 = upload(packed);
    auto* scales = upload(scale);
    std::vector<float> observed(experts * rows * columns);
    float* output;
    check(cudaMalloc(&output, observed.size() * sizeof(float)));
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));

    auto launch = [&](bool mixed, int active_rows) {
        dim3 grid(columns / 32, experts);
        if (mixed) project<true><<<grid, 128>>>(a8, b4, scales, a16, b16, output, active_rows);
        else project<false><<<grid, 128>>>(a8, b4, scales, a16, b16, output, active_rows);
        check(cudaGetLastError());
    };

    for (int active : {1, 4, 16}) {
        // Compare every output for this shape against an independent FP64
        // reference over the original E4M3 activation and scaled E2M1 values.
        std::vector<float> expected(observed.size());
        for (int e = 0; e < experts; ++e) {
            for (int r = 0; r < active; ++r) {
                const auto* a = &activation_bf16[(e * rows + r) * depth];
                for (int c = 0; c < columns; ++c) {
                    const auto* b = &weight_bf16[(e * columns + c) * depth];
                    double sum = 0;
                    for (int k = 0; k < depth; ++k) sum += double(float(a[k])) * float(b[k]);
                    expected[(e * rows + r) * columns + c] = static_cast<float>(sum);
                }
            }
        }
        for (bool mixed : {false, true}) {
            launch(mixed, active);
            check(cudaMemcpy(observed.data(), output, observed.size() * sizeof(float),
                             cudaMemcpyDeviceToHost));
            for (int e = 0; e < experts; ++e) {
                for (int r = 0; r < active; ++r) {
                    for (int c = 0; c < columns; ++c) {
                        int index = (e * rows + r) * columns + c;
                        if (observed[index] != expected[index]) {
                            std::fprintf(stderr, "mismatch mixed=%d rows=%d expert=%d row=%d "
                                         "col=%d got=%g expected=%g\n", mixed, active, e, r, c,
                                         observed[index], expected[index]);
                            return 1;
                        }
                    }
                }
            }
        }

        std::vector<float> samples[2];
        constexpr int repeats = 5;
        for (int pair = 0; pair < 10; ++pair) {
            for (int arm = 0; arm < 2; ++arm) {
                int mixed = (arm + pair) % 2;
                check(cudaEventRecord(start));
                for (int i = 0; i < repeats; ++i) launch(mixed, active);
                check(cudaEventRecord(end));
                check(cudaEventSynchronize(end));
                float millis;
                check(cudaEventElapsedTime(&millis, start, end));
                samples[mixed].push_back(1000 * millis / repeats);
            }
        }
        for (auto& timings : samples) std::sort(timings.begin(), timings.end());
        std::printf("experts=%d rows=%d N=%d K=%d exact_per_arm=%d "
                    "bf16_us_p50=%.3f fp4_us_p50=%.3f bf16_us_range=%.3f..%.3f "
                    "fp4_us_range=%.3f..%.3f\n", experts, active, columns, depth,
                    experts * active * columns, (samples[0][4] + samples[0][5]) / 2,
                    (samples[1][4] + samples[1][5]) / 2, samples[0].front(), samples[0].back(),
                    samples[1].front(), samples[1].back());
    }
}
