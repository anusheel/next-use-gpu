// use-gpu: Cross-Vendor Vulkan 1.2+ Compute Hardware Ablation Engine
// Targets NVIDIA, AMD RDNA, Intel Arc, Qualcomm Adreno, and ARM Mali on Linux, Windows, and Android.
// Mirrors apple_silicon_v2.mm & cuda_v2.cu with exact parity verification against Layer 0.
//
// Build:
//   glslc -O use_gpu_v2.comp -o use_gpu_v2.spv
//   c++ -O3 -std=c++17 vulkan_v2.cpp -lvulkan -o vulkan_v2

#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>

static double now_ms() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

static constexpr uint32_t N_ROWS = 1000000;
static constexpr uint32_t TOP_K  = 40;

struct alignas(64) AppRowAoS {
    uint32_t id;
    float price;
    float delta;
    uint32_t flags;
    char title[120];
    char subtitle[120];
};
static_assert(sizeof(AppRowAoS) == 256, "256B AoS row");

struct RankedRow { float score; uint32_t id; };

struct PushParams {
    uint32_t n;
    uint32_t catMask;
    uint32_t idOffset;
    float    weight;
    uint32_t visibleCount;
};

struct VkBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void *mapped = nullptr;
};

static inline float score_row_host(float price, float delta, float weight) {
    return price * (1.0f + delta * weight) + fabsf(delta) * 25.0f;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static uint32_t find_mem_type(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & props) == props)) return i;
    }
    return UINT32_MAX;
}

static VkBuf create_host_buf(VkDevice dev, VkPhysicalDevice phys, VkDeviceSize sz, VkBufferUsageFlags usage) {
    VkBuf out{};
    out.size = sz;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = sz;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vkCreateBuffer(dev, &bci, nullptr, &out.buf);
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(dev, out.buf, &req);
    uint32_t mt = find_mem_type(phys, req.memoryTypeBits,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    vkAllocateMemory(dev, &mai, nullptr, &out.mem);
    vkBindBufferMemory(dev, out.buf, out.mem, 0);
    vkMapMemory(dev, out.mem, 0, sz, 0, &out.mapped);
    return out;
}

static void destroy_buf(VkDevice dev, VkBuf &b) {
    if (b.mapped) vkUnmapMemory(dev, b.mem);
    if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
    if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
    b = {};
}

static std::vector<uint32_t> load_spv(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return {};
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || (sz % 4) != 0) { fclose(fp); return {}; }
    std::vector<uint32_t> words((size_t)sz / 4);
    if (fread(words.data(), 1, (size_t)sz, fp) != (size_t)sz) words.clear();
    fclose(fp);
    return words;
}

int main(int argc, char **argv) {
    const char *spvPath = (argc > 1) ? argv[1] : "use_gpu_v2.spv";
    auto spv = load_spv(spvPath);
    if (spv.empty()) {
        fprintf(stderr, "Missing SPIR-V shader '%s'. Compile first: glslc -O use_gpu_v2.comp -o use_gpu_v2.spv\n", spvPath);
        return 1;
    }

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "use-gpu-vulkan";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
        fprintf(stderr, "vkCreateInstance failed.\n");
        return 1;
    }

    uint32_t devCnt = 0;
    vkEnumeratePhysicalDevices(instance, &devCnt, nullptr);
    if (devCnt == 0) { fprintf(stderr, "No Vulkan GPU found.\n"); return 1; }
    std::vector<VkPhysicalDevice> devs(devCnt);
    vkEnumeratePhysicalDevices(instance, &devCnt, devs.data());

    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties bestProps{};
    uint32_t qfIdx = UINT32_MAX;
    int bestRank = -1;
    for (auto d : devs) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(d, &p);
        int rank = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 3 :
                   (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 2 : 1;
        uint32_t qCnt = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(d, &qCnt, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qCnt);
        vkGetPhysicalDeviceQueueFamilyProperties(d, &qCnt, qfs.data());
        for (uint32_t q = 0; q < qCnt; q++) {
            if ((qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) && rank > bestRank) {
                bestRank = rank;
                phys = d;
                bestProps = p;
                qfIdx = q;
                break;
            }
        }
    }
    if (phys == VK_NULL_HANDLE) { fprintf(stderr, "No Vulkan compute queue found.\n"); return 1; }

    printf("=== use-gpu: Cross-Vendor Vulkan 1.2 Compute Ablation ===\n");
    printf("Device: %s (Vendor 0x%X, API %u.%u)\n",
           bestProps.deviceName, bestProps.vendorID,
           VK_VERSION_MAJOR(bestProps.apiVersion), VK_VERSION_MINOR(bestProps.apiVersion));
    printf("Dataset: %u rows (256 MB AoS -> 16 MB Auto-SoA) | Viewport: top-%u rows\n\n", N_ROWS, TOP_K);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfIdx; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev = VK_NULL_HANDLE;
    vkCreateDevice(phys, &dci, nullptr, &dev);
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qfIdx, 0, &queue);

    // Allocate persistent host-visible coherent SoA SSBOs (zero per-frame allocations)
    VkDeviceSize colBytes = (VkDeviceSize)N_ROWS * sizeof(uint32_t);
    uint32_t nGroups = (N_ROWS + 1023u) / 1024u;
    VkBuf bPrice = create_host_buf(dev, phys, colBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    VkBuf bDelta = create_host_buf(dev, phys, colBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    VkBuf bFlags = create_host_buf(dev, phys, colBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    VkBuf bId    = create_host_buf(dev, phys, colBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    VkBuf bBlockScores = create_host_buf(dev, phys, nGroups * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    VkBuf bBlockIds    = create_host_buf(dev, phys, nGroups * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    VkBuf bMatchCnt    = create_host_buf(dev, phys, sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    VkBuf bIndirect    = create_host_buf(dev, phys, 4 * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);

    std::vector<AppRowAoS> aos(N_ROWS);
    float *pP = (float *)bPrice.mapped;
    float *pD = (float *)bDelta.mapped;
    uint32_t *pF = (uint32_t *)bFlags.mapped;
    uint32_t *pI = (uint32_t *)bId.mapped;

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
        pP[i] = p; pD[i] = d; pF[i] = fl; pI[i] = i;
    }

    const uint32_t targetCat = 3u;
    const float weight = 1.35f;

    // Layer 0 baseline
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
        std::sort(filtered.begin(), filtered.end(), [](const RankedRow &a, const RankedRow &b) { return a.score > b.score; });
        tL0.push_back(now_ms() - t0);
        baselineMatches = matches;
        baselineMaxScore = filtered[0].score;
        baselineTopId = filtered[0].id;
    }
    double l0Ms = median(tL0);
    printf("[Layer 0] Standard App (256B AoS + heap growth + full sort)\n");
    printf("          Median: %6.2f ms | Matches: %u | Top: id=%u score=%.4f\n\n",
           l0Ms, baselineMatches, baselineTopId, baselineMaxScore);

    // Layer 3: Vulkan 1.2 Compute pipeline + pre-recorded reusable command buffer
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size() * sizeof(uint32_t);
    smci.pCode = spv.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    vkCreateShaderModule(dev, &smci, nullptr, &mod);

    VkDescriptorSetLayoutBinding bindings[8]{};
    for (uint32_t i = 0; i < 8; i++) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 8; dslci.pBindings = bindings;
    VkDescriptorSetLayout dsLayout = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsLayout);

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushParams)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsLayout;
    plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
    vkCreatePipelineLayout(dev, &plci, nullptr, &pipeLayout);

    VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pci.stage.module = mod;
    pci.stage.pName = "main";
    pci.layout = pipeLayout;
    VkPipeline pipe = VK_NULL_HANDLE;
    vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe);
    vkDestroyShaderModule(dev, mod, nullptr);

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool);

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsLayout;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    vkAllocateDescriptorSets(dev, &dsai, &dset);

    VkBuf *bufList[8] = { &bPrice, &bDelta, &bFlags, &bId, &bBlockScores, &bBlockIds, &bMatchCnt, &bIndirect };
    VkDescriptorBufferInfo dbis[8]{};
    VkWriteDescriptorSet writes[8]{};
    for (uint32_t i = 0; i < 8; i++) {
        dbis[i] = { bufList[i]->buf, 0, bufList[i]->size };
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = dset;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &dbis[i];
    }
    vkUpdateDescriptorSets(dev, 8, writes, 0, nullptr);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = qfIdx;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    vkCreateCommandPool(dev, &cpci, nullptr, &cmdPool);

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmdPool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(dev, &cbai, &cb);

    // Pre-record reusable command buffer (zero per-frame command encoding overhead!)
    PushParams pc{N_ROWS, targetCat, 0u, weight, TOP_K};
    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(cb, &cbbi);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout, 0, 1, &dset, 0, nullptr);
    vkCmdPushConstants(cb, pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, nGroups, 1, 1);
    vkEndCommandBuffer(cb);

    auto runVulkanFrame = [&](uint32_t &outMatches, RankedRow &outTop) -> double {
        double t0 = now_ms();
        *(uint32_t *)bMatchCnt.mapped = 0u;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        const float *bs = (const float *)bBlockScores.mapped;
        const uint32_t *bi = (const uint32_t *)bBlockIds.mapped;
        RankedRow best{bs[0], bi[0]};
        for (uint32_t g = 1; g < nGroups; g++) {
            if (bs[g] > best.score) best = {bs[g], bi[g]};
        }
        outMatches = *(const uint32_t *)bMatchCnt.mapped;
        outTop = best;
        return now_ms() - t0;
    };

    uint32_t gpuMatches = 0;
    RankedRow gpuTop{0.0f, 0u};
    for (int i = 0; i < 3; i++) runVulkanFrame(gpuMatches, gpuTop);
    std::vector<double> tL3;
    for (int i = 0; i < 15; i++) tL3.push_back(runVulkanFrame(gpuMatches, gpuTop));
    double l3Ms = median(tL3);

    bool exactParity = (gpuMatches == baselineMatches) && (gpuTop.id == baselineTopId) && (fabsf(gpuTop.score - baselineMaxScore) < 1e-4f);
    printf("[Layer 3] + Vulkan 1.2 Compute + Pre-Recorded CommandBuffer + Indirect Draw Args\n");
    printf("          Median: %6.3f ms (%.1fx vs L0) | FPS headroom: %.0f Hz | Mallocs: 0\n",
           l3Ms, l0Ms / l3Ms, 1000.0 / l3Ms);
    printf("          Parity: %s (matches=%u top_id=%u score=%.4f)\n",
           exactParity ? "EXACT MATCH" : "MISMATCH", gpuMatches, gpuTop.id, gpuTop.score);

    vkDestroyCommandPool(dev, cmdPool, nullptr);
    vkDestroyDescriptorPool(dev, dpool, nullptr);
    vkDestroyPipeline(dev, pipe, nullptr);
    vkDestroyPipelineLayout(dev, pipeLayout, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsLayout, nullptr);
    for (auto *b : bufList) destroy_buf(dev, *b);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(instance, nullptr);
    return exactParity ? 0 : 2;
}
