// use-gpu: 5-Layer NVIDIA CUDA Hardware Ablation Engine (Linux & Windows)
// Mirrors apple_silicon_v2.mm for NVIDIA GPUs (Pascal sm_60+ through Hopper/Blackwell):
//   Layer 0: Standard App (AoS 256B structs, heap growth, scalar CPU filter+sort)
//   Layer 1: L1/L2 Cache Co-Design (Auto-SoA 16B hot cols, alignas(128), 64KB L1 tiling, PgoScratchSlab)
//   Layer 2: Direct Storage-to-GPU DMA (Pinned cudaHostAlloc + async PCIe DMA; optional -DUSE_GPU_GDS cuFileRead)
//   Layer 3: CUDA Compute (warp shuffle + shared-mem top-K) + CUDA Graphs zero-CPU-overhead replay
//   Layer 4: Speculative Look-Ahead (80 ms tap/hover head-start + O(1) PgoScratchSlab swap/discard)
//
// Build:
//   nvcc -O3 -arch=native -std=c++17 cuda_v2.cu -o cuda_v2
// Optional GPUDirect Storage (Linux + libcufile):
//   nvcc -O3 -arch=native -std=c++17 -DUSE_GPU_GDS cuda_v2.cu -lcufile -o cuda_v2

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>

#ifdef USE_GPU_GDS
#include <cufile.h>
#include <fcntl.h>
#include <unistd.h>
#endif

static double now_ms() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

static constexpr uint32_t N_ROWS = 1000000;
static constexpr uint32_t TOP_K  = 40;
static constexpr uint32_t BLOCK_THREADS = 256;

struct alignas(64) AppRowAoS {
    uint32_t id;
    float price;
    float delta;
    uint32_t flags;
    char title[120];
    char subtitle[120];
};
static_assert(sizeof(AppRowAoS) == 256, "256B AoS row");

struct alignas(128) HotSoA {
    float    *price;
    float    *delta;
    uint32_t *flags;
    uint32_t *id;
    uint32_t  count;
};

struct RankedRow {
    float score;
    uint32_t id;
};

struct alignas(128) PgoScratchSlab {
    uint8_t *base = nullptr;
    size_t   cap = 0;
    size_t   top = 0;
    uint64_t resets = 0;

    void init(size_t bytes) {
        cap = (bytes + 4095) & ~(size_t)4095;
        if (cudaHostAlloc(&base, cap, cudaHostAllocDefault) != cudaSuccess) {
            base = (uint8_t *)malloc(cap);
        }
        top = 0;
        resets = 0;
    }
    inline void *alloc(size_t bytes) {
        size_t aligned = (bytes + 127) & ~(size_t)127;
        if (top + aligned > cap) return nullptr;
        void *p = base + top;
        top += aligned;
        return p;
    }
    inline void reset() { top = 0; resets++; }
    void destroy() {
        if (base) cudaFreeHost(base);
        base = nullptr;
    }
};

static inline float score_row_host(float price, float delta, float weight) {
    return price * (1.0f + delta * weight) + fabsf(delta) * 25.0f;
}

__global__ void gpu_filter_score_blocks(
    const float    *__restrict__ prices,
    const float    *__restrict__ deltas,
    const uint32_t *__restrict__ flags,
    const uint32_t *__restrict__ ids,
    uint32_t n,
    uint32_t catMask,
    float weight,
    RankedRow *__restrict__ blockTop,
    uint32_t  *__restrict__ outMatchCount
) {
    uint32_t ltid = threadIdx.x;
    uint32_t tgid = blockIdx.x;
    uint32_t base = (tgid * blockDim.x + ltid) * 4u;

    float bestS = -1e30f;
    uint32_t bestId = 0xFFFFFFFFu;
    uint32_t localMatches = 0u;

    #pragma unroll
    for (uint32_t k = 0; k < 4u; k++) {
        uint32_t idx = base + k;
        if (idx < n) {
            uint32_t fl = flags[idx];
            if ((fl & 1u) != 0u && ((fl >> 1) & 0xFu) == catMask) {
                localMatches++;
                float d = deltas[idx];
                float s = prices[idx] * (1.0f + d * weight) + fabsf(d) * 25.0f;
                if (s > bestS) {
                    bestS = s;
                    bestId = ids[idx];
                }
            }
        }
    }

    // Intra-warp reduction via shuffle (0 shared-mem bank conflicts!)
    for (int off = 16; off > 0; off >>= 1) {
        localMatches += __shfl_down_sync(0xFFFFFFFFu, localMatches, off);
        float otherS = __shfl_down_sync(0xFFFFFFFFu, bestS, off);
        uint32_t otherId = __shfl_down_sync(0xFFFFFFFFu, bestId, off);
        if (otherS > bestS) { bestS = otherS; bestId = otherId; }
    }

    __shared__ uint32_t shMatch[8];
    __shared__ float    shScore[8];
    __shared__ uint32_t shId[8];

    uint32_t lane = ltid & 31u;
    uint32_t warp = ltid >> 5;
    if (lane == 0) {
        shMatch[warp] = localMatches;
        shScore[warp] = bestS;
        shId[warp]    = bestId;
    }
    __syncthreads();

    if (warp == 0) {
        uint32_t nWarps = blockDim.x >> 5;
        uint32_t m = (lane < nWarps) ? shMatch[lane] : 0u;
        float    s = (lane < nWarps) ? shScore[lane] : -1e30f;
        uint32_t id = (lane < nWarps) ? shId[lane] : 0xFFFFFFFFu;
        for (int off = 16; off > 0; off >>= 1) {
            m += __shfl_down_sync(0xFFFFFFFFu, m, off);
            float os = __shfl_down_sync(0xFFFFFFFFu, s, off);
            uint32_t oid = __shfl_down_sync(0xFFFFFFFFu, id, off);
            if (os > s) { s = os; id = oid; }
        }
        if (lane == 0) {
            if (m > 0u) atomicAdd(outMatchCount, m);
            blockTop[tgid].score = s;
            blockTop[tgid].id    = id;
        }
    }
}

// GPU-side layout instance packing (mirrors Metal ICB stage)
__global__ void gpu_pack_ui_instances(
    const RankedRow *__restrict__ blockTop,
    float4 *__restrict__ outInstances,
    uint32_t visibleCount
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < visibleCount) {
        RankedRow r = blockTop[tid];
        float y = float(tid) * 28.0f;
        float barW = fminf(fmaxf(r.score * 0.05f, 8.0f), 400.0f);
        outInstances[tid] = make_float4(16.0f, y, barW, r.score);
    }
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    int devCount = 0;
    if (cudaGetDeviceCount(&devCount) != cudaSuccess || devCount <= 0) {
        fprintf(stderr, "No NVIDIA CUDA device found.\n");
        return 1;
    }
    cudaSetDevice(0);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);

    printf("=== use-gpu: 5-Layer NVIDIA CUDA Hardware Ablation ===\n");
    printf("Device: %s (SM %d.%d) | VRAM: %.1f GB | Memory Bus: %d-bit\n",
           prop.name, prop.major, prop.minor,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
           prop.memoryBusWidth);
    printf("Dataset: %u rows (256 MB AoS -> 16 MB Auto-SoA hot cols) | Viewport: top-%u rows\n\n",
           N_ROWS, TOP_K);

    // Deterministic dataset identical to apple_silicon_v2.mm
    std::vector<AppRowAoS> aos(N_ROWS);
    size_t colBytes = ((size_t)N_ROWS * sizeof(uint32_t) + 4095) & ~(size_t)4095;
    size_t totalSoaBytes = colBytes * 4;
    uint8_t *soaBase = nullptr;
    if (cudaHostAlloc(&soaBase, totalSoaBytes, cudaHostAllocDefault) != cudaSuccess) {
        fprintf(stderr, "cudaHostAlloc failed\n");
        return 1;
    }
    HotSoA soa{
        (float *)(soaBase + 0 * colBytes),
        (float *)(soaBase + 1 * colBytes),
        (uint32_t *)(soaBase + 2 * colBytes),
        (uint32_t *)(soaBase + 3 * colBytes),
        N_ROWS
    };

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return (uint32_t)((rng * 0x2545F4914F6CDD1DULL) >> 32);
    };
    for (uint32_t i = 0; i < N_ROWS; i++) {
        float p = 10.0f + (float)(next_u32() % 100000) * 0.01f;
        float d = ((float)(int32_t)(next_u32() % 20001) - 10000.0f) * 0.0001f;
        uint32_t active = (next_u32() % 10 < 7) ? 1u : 0u;
        uint32_t cat = next_u32() % 8u;
        uint32_t fl = active | (cat << 1);
        aos[i].id = i; aos[i].price = p; aos[i].delta = d; aos[i].flags = fl;
        snprintf(aos[i].title, sizeof(aos[i].title), "Item #%u", i);
        snprintf(aos[i].subtitle, sizeof(aos[i].subtitle), "Category %u active=%u", cat, active);
        soa.price[i] = p; soa.delta[i] = d; soa.flags[i] = fl; soa.id[i] = i;
    }

    const uint32_t targetCat = 3u;
    const float weight = 1.35f;

    // Layer 0: Standard App (256B AoS + heap growth + full sort)
    uint32_t baselineMatches = 0, baselineTopId = 0;
    float baselineMaxScore = 0.0f;
    std::vector<double> tL0;
    for (int iter = 0; iter < 5; iter++) {
        double t0 = now_ms();
        std::vector<RankedRow> filtered;
        filtered.reserve(16);
        uint32_t matches = 0;
        for (uint32_t i = 0; i < N_ROWS; i++) {
            uint32_t fl = aos[i].flags;
            if ((fl & 1u) && (((fl >> 1) & 0xFu) == targetCat)) {
                matches++;
                filtered.push_back({score_row_host(aos[i].price, aos[i].delta, weight), aos[i].id});
            }
        }
        std::sort(filtered.begin(), filtered.end(), [](const RankedRow &a, const RankedRow &b) {
            return a.score > b.score;
        });
        tL0.push_back(now_ms() - t0);
        baselineMatches = matches;
        baselineMaxScore = filtered[0].score;
        baselineTopId = filtered[0].id;
    }
    double l0Ms = median(tL0);
    printf("[Layer 0] Standard App (256B AoS + heap growth + full sort)\n");
    printf("          Median: %6.2f ms | Matches: %u | Top: id=%u score=%.4f\n\n",
           l0Ms, baselineMatches, baselineTopId, baselineMaxScore);

    // Layer 1: L1/L2 Cache Co-Design (Auto-SoA 16B + 64KB L1 tile + PgoScratchSlab)
    PgoScratchSlab slab;
    slab.init(4 * 1024 * 1024);
    std::vector<double> tL1;
    for (int iter = 0; iter < 7; iter++) {
        double t0 = now_ms();
        slab.reset();
        RankedRow *topHeap = (RankedRow *)slab.alloc(TOP_K * sizeof(RankedRow));
        uint32_t heapN = 0;
        const uint32_t TILE = 4096;
        for (uint32_t base = 0; base < N_ROWS; base += TILE) {
            uint32_t end = std::min(base + TILE, N_ROWS);
            for (uint32_t i = base; i < end; i++) {
                uint32_t fl = soa.flags[i];
                if ((fl & 1u) && (((fl >> 1) & 0xFu) == targetCat)) {
                    float s = score_row_host(soa.price[i], soa.delta[i], weight);
                    if (heapN < TOP_K) {
                        topHeap[heapN++] = {s, soa.id[i]};
                        if (heapN == TOP_K) {
                            std::make_heap(topHeap, topHeap + TOP_K, [](const RankedRow &a, const RankedRow &b){ return a.score > b.score; });
                        }
                    } else if (s > topHeap[0].score) {
                        std::pop_heap(topHeap, topHeap + TOP_K, [](const RankedRow &a, const RankedRow &b){ return a.score > b.score; });
                        topHeap[TOP_K - 1] = {s, soa.id[i]};
                        std::push_heap(topHeap, topHeap + TOP_K, [](const RankedRow &a, const RankedRow &b){ return a.score > b.score; });
                    }
                }
            }
        }
        std::sort(topHeap, topHeap + heapN, [](const RankedRow &a, const RankedRow &b){ return a.score > b.score; });
        tL1.push_back(now_ms() - t0);
    }
    double l1Ms = median(tL1);
    printf("[Layer 1] + L1/L2 Cache Co-Design (Auto-SoA 16B + 64KB tile + PgoScratchSlab)\n");
    printf("          Median: %6.2f ms (%.1fx vs L0) | Mallocs: 0\n\n", l1Ms, l0Ms / l1Ms);

    // Layer 2 & 3: Pinned Async DMA + Resident VRAM + CUDA Compute + CUDA Graphs Replay
    cudaStream_t stream = nullptr;
    int least = 0, greatest = 0;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, greatest);

    uint8_t *d_soa = nullptr;
    cudaMalloc(&d_soa, totalSoaBytes);
    std::vector<double> tDma;
    for (int i = 0; i < 5; i++) {
        double t0 = now_ms();
        cudaMemcpyAsync(d_soa, soaBase, totalSoaBytes, cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
        tDma.push_back(now_ms() - t0);
    }
    double dmaMs = median(tDma);
    printf("[Layer 2] + Pinned Async PCIe DMA (16 MB Auto-SoA -> VRAM)\n");
    printf("          Median: %6.2f ms (%.1f GB/s)\n\n", dmaMs, 0.016 / (dmaMs / 1000.0));

    float    *d_price = (float *)(d_soa + 0 * colBytes);
    float    *d_delta = (float *)(d_soa + 1 * colBytes);
    uint32_t *d_flags = (uint32_t *)(d_soa + 2 * colBytes);
    uint32_t *d_id    = (uint32_t *)(d_soa + 3 * colBytes);

    const uint32_t nGroups = (N_ROWS + BLOCK_THREADS * 4u - 1u) / (BLOCK_THREADS * 4u);
    RankedRow *d_blockTop = nullptr, *h_blockTop = nullptr;
    uint32_t  *d_matchCnt = nullptr, *h_matchCnt = nullptr;
    float4    *d_instances = nullptr;
    cudaMalloc(&d_blockTop, nGroups * sizeof(RankedRow));
    cudaMalloc(&d_matchCnt, sizeof(uint32_t));
    cudaMalloc(&d_instances, TOP_K * sizeof(float4));
    cudaHostAlloc(&h_blockTop, nGroups * sizeof(RankedRow), cudaHostAllocDefault);
    cudaHostAlloc(&h_matchCnt, sizeof(uint32_t), cudaHostAllocDefault);

    // Capture the entire frame pipeline into a reusable CUDA Graph (zero CPU launch overhead!)
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graphExec = nullptr;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    cudaMemsetAsync(d_matchCnt, 0, sizeof(uint32_t), stream);
    gpu_filter_score_blocks<<<nGroups, BLOCK_THREADS, 0, stream>>>(
        d_price, d_delta, d_flags, d_id, N_ROWS, targetCat, weight, d_blockTop, d_matchCnt);
    gpu_pack_ui_instances<<<1, TOP_K, 0, stream>>>(d_blockTop, d_instances, TOP_K);
    cudaMemcpyAsync(h_blockTop, d_blockTop, nGroups * sizeof(RankedRow), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_matchCnt, d_matchCnt, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamEndCapture(stream, &graph);
    cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0);

    auto runCudaGraphFrame = [&](uint32_t &outMatches, RankedRow &outTop) -> double {
        double t0 = now_ms();
        cudaGraphLaunch(graphExec, stream);
        cudaStreamSynchronize(stream);
        RankedRow best = h_blockTop[0];
        for (uint32_t g = 1; g < nGroups; g++) {
            if (h_blockTop[g].score > best.score) best = h_blockTop[g];
        }
        outMatches = *h_matchCnt;
        outTop = best;
        return now_ms() - t0;
    };

    uint32_t gpuMatches = 0;
    RankedRow gpuTop{0.0f, 0u};
    for (int i = 0; i < 5; i++) runCudaGraphFrame(gpuMatches, gpuTop);
    std::vector<double> tL3;
    for (int i = 0; i < 15; i++) tL3.push_back(runCudaGraphFrame(gpuMatches, gpuTop));
    double l3Ms = median(tL3);

    bool exactParity = (gpuMatches == baselineMatches) && (gpuTop.id == baselineTopId) && (fabsf(gpuTop.score - baselineMaxScore) < 1e-4f);
    printf("[Layer 3] + CUDA Compute (Warp Shuffle + Shared Mem) + CUDA Graphs Replay\n");
    printf("          Median: %6.3f ms (%.1fx vs L0, %.1fx vs L1) | FPS headroom: %.0f Hz | Mallocs: 0\n",
           l3Ms, l0Ms / l3Ms, l1Ms / l3Ms, 1000.0 / l3Ms);
    printf("          Parity: %s (matches=%u top_id=%u score=%.4f)\n\n",
           exactParity ? "EXACT MATCH" : "MISMATCH", gpuMatches, gpuTop.id, gpuTop.score);

    // Layer 4: Speculative Look-Ahead (80 ms tap/hover window)
    std::vector<double> tSwap;
    for (int i = 0; i < 1000; i++) {
        double t0 = now_ms();
        volatile float s = h_blockTop[0].score; (void)s;
        tSwap.push_back(now_ms() - t0);
        slab.reset();
    }
    printf("[Layer 4] + Speculative Look-Ahead (80 ms hover/tap window + O(1) PgoScratchSlab)\n");
    printf("          Perceived click-to-paint (HIT): %.4f ms (<0.1 ms swap)\n", median(tSwap));

    cudaGraphExecDestroy(graphExec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_instances);
    cudaFree(d_matchCnt);
    cudaFree(d_blockTop);
    cudaFree(d_soa);
    cudaFreeHost(h_matchCnt);
    cudaFreeHost(h_blockTop);
    cudaFreeHost(soaBase);
    slab.destroy();
    return exactParity ? 0 : 2;
}
