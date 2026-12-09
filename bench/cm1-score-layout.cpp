#include <vulkan/vulkan.h>

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {
constexpr uint32_t steps = 8, panels = 2, lanes = 64, groups = 4, blocks = groups * 4;
constexpr uint32_t max_slots = 16, row_size = 16, cells = row_size * row_size;
constexpr uint32_t scores_per_lane = 8;
constexpr uint32_t lane_words = 1 + panels * max_slots * 2 + scores_per_lane;
constexpr uint32_t input_halves = cells * steps * (1 + blocks * panels);
constexpr uint32_t output_words = blocks * lanes * lane_words;
constexpr VkDeviceSize bytes = input_halves * 2 + output_words * 4;

void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

void check(VkResult result, const char * operation) {
    if (result != VK_SUCCESS) {
        std::fprintf(stderr, "%s: %d\n", operation, int(result));
        throw std::runtime_error("A Vulkan call failed.");
    }
}

uint16_t half(uint32_t n) {
    if (n == 0) return 0;
    require(n < 2048, "The input does not fit in F16 exactly.");
    const uint32_t exponent = std::bit_width(n) - 1;
    return uint16_t(((exponent + 15) << 10) | ((n << (10 - exponent)) & 1023));
}

uint32_t permutation(uint32_t n, uint32_t seed) {
    return (n * (2 * seed + 1) + 71 * seed) % (panels * cells);
}

uint32_t tag(uint32_t block, uint32_t c, uint32_t r, uint32_t k, uint32_t seed) {
    return 1 + permutation(c * cells + r * row_size + k, seed + block);
}

uint32_t bits(uint32_t n) {
    return std::bit_cast<uint32_t>(float(n));
}

struct probe {
    VkInstance instance{};
    VkDevice device{};
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    VkShaderModule shader{};
    VkDescriptorSetLayout ds_layout{};
    VkPipelineLayout layout{};
    VkDescriptorPool pool{};
    VkPipeline pipeline{};
    VkCommandPool commands{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    VkQueue queue{};
    void * mapped{};
    bool submitted{};

    ~probe() {
        if (submitted) return;
        if (device) {
            if (mapped) vkUnmapMemory(device, memory);
            vkDestroyFence(device, fence, nullptr);
            vkDestroyCommandPool(device, commands, nullptr);
            vkDestroyPipeline(device, pipeline, nullptr);
            vkDestroyDescriptorPool(device, pool, nullptr);
            vkDestroyPipelineLayout(device, layout, nullptr);
            vkDestroyDescriptorSetLayout(device, ds_layout, nullptr);
            vkDestroyShaderModule(device, shader, nullptr);
            vkDestroyBuffer(device, buffer, nullptr);
            vkFreeMemory(device, memory, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance) vkDestroyInstance(instance, nullptr);
    }

    void initialize(const char * path) {
        const VkApplicationInfo app{.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
        const VkInstanceCreateInfo ci{.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
        check(vkCreateInstance(&ci, nullptr, &instance), "vkCreateInstance");
        uint32_t count = 0;
        check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "vkEnumeratePhysicalDevices");
        std::vector<VkPhysicalDevice> devices(count);
        check(vkEnumeratePhysicalDevices(instance, &count, devices.data()), "vkEnumeratePhysicalDevices");
        VkPhysicalDevice physical{};
        VkPhysicalDeviceDriverProperties driver{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceSubgroupSizeControlProperties size{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES, .pNext = &driver};
        VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &size};
        for (auto pd : devices) {
            vkGetPhysicalDeviceProperties2(pd, &properties);
            if (properties.properties.vendorID != 0x1002 || properties.properties.deviceID != 0x747e ||
                    driver.driverID != VK_DRIVER_ID_MESA_RADV) continue;
            require(!physical, "More than one RADV device has PCI ID 1002:747e.");
            physical = pd;
        }
        require(physical, "No RADV device has PCI ID 1002:747e.");
        vkGetPhysicalDeviceProperties2(physical, &properties);
        require(properties.properties.apiVersion >= VK_API_VERSION_1_3, "Vulkan 1.3 is required.");
        require(size.minSubgroupSize <= lanes && size.maxSubgroupSize >= lanes &&
            (size.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
            size.maxComputeWorkgroupSubgroups >= 4, "Full wave64 compute subgroups are required.");
        std::printf("device=%s driver=%s\n", properties.properties.deviceName, driver.driverInfo);

        VkPhysicalDeviceCooperativeMatrixMaintenance1FeaturesEXT maintenance{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_MAINTENANCE_1_FEATURES_EXT};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, .pNext = &maintenance};
        VkPhysicalDeviceVulkan13Features v13{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            .pNext = &matrix};
        VkPhysicalDeviceVulkan12Features v12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            .pNext = &v13};
        VkPhysicalDeviceFeatures2 features{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v12};
        vkGetPhysicalDeviceFeatures2(physical, &features);
        require(v12.shaderFloat16 && v12.vulkanMemoryModel && v13.subgroupSizeControl && v13.computeFullSubgroups &&
            matrix.cooperativeMatrix && maintenance.cooperativeMatrixGetCoordinate,
            "The required cooperative matrix and subgroup features are unavailable.");
        maintenance = {.sType = maintenance.sType, .cooperativeMatrixGetCoordinate = VK_TRUE};
        matrix = {.sType = matrix.sType, .pNext = &maintenance, .cooperativeMatrix = VK_TRUE};
        v13 = {.sType = v13.sType, .pNext = &matrix, .subgroupSizeControl = VK_TRUE, .computeFullSubgroups = VK_TRUE};
        v12 = {.sType = v12.sType, .pNext = &v13, .shaderFloat16 = VK_TRUE, .vulkanMemoryModel = VK_TRUE};
        const auto matrix_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        require(matrix_properties, "Could not query the cooperative matrix properties.");
        count = 0;
        check(matrix_properties(physical, &count, nullptr), "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        std::vector<VkCooperativeMatrixPropertiesKHR> tuples(count, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
        check(matrix_properties(physical, &count, tuples.data()), "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        bool tuple = false;
        for (const auto & t : tuples) {
            tuple |= t.scope == VK_SCOPE_SUBGROUP_KHR && t.MSize == 16 && t.NSize == 16 && t.KSize == 16 &&
                t.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && t.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                t.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && t.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                !t.saturatingAccumulation;
        }
        require(tuple, "The 16x16x16 F16/F16/F32/F32 tuple is unavailable.");
        count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
        uint32_t family = 0;
        while (family < count && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
        require(family < count, "No compute queue is available.");
        const float priority = 1;
        const VkDeviceQueueCreateInfo qci{.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = family,
            .queueCount = 1, .pQueuePriorities = &priority};
        const char * extensions[]{VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,
            VK_EXT_COOPERATIVE_MATRIX_MAINTENANCE_1_EXTENSION_NAME};
        const VkDeviceCreateInfo dci{.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &v12,
            .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci, .enabledExtensionCount = 2,
            .ppEnabledExtensionNames = extensions};
        check(vkCreateDevice(physical, &dci, nullptr, &device), "vkCreateDevice");
        vkGetDeviceQueue(device, family, 0, &queue);

        const VkBufferCreateInfo bci{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
        check(vkCreateBuffer(device, &bci, nullptr, &buffer), "vkCreateBuffer");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, buffer, &req);
        VkPhysicalDeviceMemoryProperties memories{};
        vkGetPhysicalDeviceMemoryProperties(physical, &memories);
        uint32_t type = 0;
        constexpr VkMemoryPropertyFlags coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (; type < memories.memoryTypeCount; ++type) {
            if ((req.memoryTypeBits & (1u << type)) && (memories.memoryTypes[type].propertyFlags & coherent) == coherent) break;
        }
        require(type < memories.memoryTypeCount, "No coherent host-visible memory type is available.");
        const VkMemoryAllocateInfo alloc{.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req.size, .memoryTypeIndex = type};
        check(vkAllocateMemory(device, &alloc, nullptr, &memory), "vkAllocateMemory");
        check(vkBindBufferMemory(device, buffer, memory, 0), "vkBindBufferMemory");
        check(vkMapMemory(device, memory, 0, bytes, 0, &mapped), "vkMapMemory");

        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const auto size_bytes = file.tellg();
        require(size_bytes > 0 && size_bytes % 4 == 0 && size_bytes <= 1024 * 1024, "Bad SPIR-V size.");
        std::vector<uint32_t> code(size_t(size_bytes) / 4);
        file.seekg(0);
        require(bool(file.read(reinterpret_cast<char *>(code.data()), size_bytes)), "Could not read the shader.");
        const VkShaderModuleCreateInfo sci{.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = size_t(size_bytes), .pCode = code.data()};
        check(vkCreateShaderModule(device, &sci, nullptr, &shader), "vkCreateShaderModule");
        const VkDescriptorSetLayoutBinding binding{.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
        const VkDescriptorSetLayoutCreateInfo dlci{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1, .pBindings = &binding};
        check(vkCreateDescriptorSetLayout(device, &dlci, nullptr, &ds_layout), "vkCreateDescriptorSetLayout");
        const VkPipelineLayoutCreateInfo lci{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1, .pSetLayouts = &ds_layout};
        check(vkCreatePipelineLayout(device, &lci, nullptr, &layout), "vkCreatePipelineLayout");
        const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wave{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, .requiredSubgroupSize = lanes};
        const VkComputePipelineCreateInfo pci{.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &wave,
                .flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = shader, .pName = "main"}, .layout = layout};
        check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pci, nullptr, &pipeline), "vkCreateComputePipelines");
        const VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
        const VkDescriptorPoolCreateInfo dpci{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1,
            .poolSizeCount = 1, .pPoolSizes = &ps};
        check(vkCreateDescriptorPool(device, &dpci, nullptr, &pool), "vkCreateDescriptorPool");
        VkDescriptorSet ds{};
        const VkDescriptorSetAllocateInfo da{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &ds_layout};
        check(vkAllocateDescriptorSets(device, &da, &ds), "vkAllocateDescriptorSets");
        const VkDescriptorBufferInfo db{.buffer = buffer, .offset = 0, .range = bytes};
        const VkWriteDescriptorSet wr{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds,
            .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db};
        vkUpdateDescriptorSets(device, 1, &wr, 0, nullptr);

        const VkCommandPoolCreateInfo cpci{.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family};
        check(vkCreateCommandPool(device, &cpci, nullptr, &commands), "vkCreateCommandPool");
        const VkCommandBufferAllocateInfo cbai{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
        check(vkAllocateCommandBuffers(device, &cbai, &cmd), "vkAllocateCommandBuffers");
        const VkCommandBufferBeginInfo begin{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(cmd, &begin), "vkBeginCommandBuffer");
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ds, 0, nullptr);
        vkCmdDispatch(cmd, groups, 1, 1);
        const VkMemoryBarrier barrier{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
            0, 1, &barrier, 0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
        const VkFenceCreateInfo fci{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(device, &fci, nullptr, &fence), "vkCreateFence");
    }

    const uint32_t * dispatch(uint32_t seed) {
        auto * input = static_cast<uint16_t *>(mapped);
        for (uint32_t d = 0; d < steps; ++d) {
            for (uint32_t r = 0; r < row_size; ++r) {
                for (uint32_t k = 0; k < row_size; ++k) {
                    input[d * cells + r * row_size + k] = half(k == (r + d + seed) % row_size ? 1 : 0);
                }
            }
        }
        for (uint32_t b = 0; b < blocks; ++b) {
            for (uint32_t d = 0; d < steps; ++d) {
                for (uint32_t c = 0; c < panels; ++c) {
                    for (uint32_t k = 0; k < row_size; ++k) {
                        for (uint32_t r = 0; r < row_size; ++r) {
                            const uint32_t src = (r + row_size - (d + seed) % row_size) % row_size;
                            const uint32_t value = d == (seed + b) % steps ? tag(b, c, src, k, seed) : d + 1;
                            input[steps * cells + ((b * steps + d) * panels + c) * cells + k * row_size + r] = half(value);
                        }
                    }
                }
            }
        }
        auto * out = static_cast<uint32_t *>(mapped) + input_halves / 2;
        for (uint32_t i = 0; i < output_words; ++i) out[i] = ~0u;
        const VkSubmitInfo submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
        check(vkResetFences(device, 1, &fence), "vkResetFences");
        check(vkQueueSubmit(queue, 1, &submit, fence), "vkQueueSubmit");
        submitted = true;
        check(vkWaitForFences(device, 1, &fence, VK_TRUE, 3'000'000'000), "vkWaitForFences");
        submitted = false;
        return out;
    }
};

using map_type = std::array<std::array<std::array<uint32_t, max_slots>, lanes>, panels>;

void verify(const uint32_t * out, uint32_t seed, map_type & map, uint32_t & slots, bool scores_only) {
    for (uint32_t b = 0; b < blocks; ++b) {
        std::array<std::array<uint32_t, cells>, panels> coverage{};
        const uint32_t add = steps * (steps + 1) / 2 - ((seed + b) % steps + 1);
        for (uint32_t lane = 0; lane < lanes; ++lane) {
            const uint32_t * row = out + (b * lanes + lane) * lane_words;
            for (uint32_t i = 0; i < scores_per_lane; ++i) {
                const uint32_t col = lane % 4 * scores_per_lane + i;
                require(row[1 + panels * max_slots * 2 + i] == bits(tag(b, col / row_size, lane / 4,
                    col % row_size, seed) + add), "The score differs from the CPU score.");
            }
            if (scores_only) continue;
            if (seed == 0 && b == 0 && lane == 0) slots = row[0];
            require(slots > 0 && slots <= max_slots && row[0] == slots, "Unexpected fragment length.");
            for (uint32_t c = 0; c < panels; ++c) {
                for (uint32_t k = 0; k < slots; ++k) {
                    const uint32_t addr = 1 + (c * max_slots + k) * 2;
                    const uint32_t rc = row[addr], r = rc >> 16, col = rc & 65535;
                    require(r < row_size && col < row_size, "A fragment coordinate is out of range.");
                    require(row[addr + 1] == bits(tag(b, c, r, col, seed) + add),
                        "The score in the fragment differs from the CPU score.");
                    ++coverage[c][r * row_size + col];
                    if (seed == 0 && b == 0) map[c][lane][k] = rc;
                    require(map[c][lane][k] == rc, "The fragment layout changed between subgroups or dispatches.");
                }
            }
        }
        if (scores_only) continue;
        for (const auto & panel : coverage) {
            for (uint32_t count : panel) require(count > 0, "A fragment coordinate is missing.");
        }
    }
}
} // namespace

int main(int argc, char ** argv) {
    const bool scores_only = argc == 3 && std::strcmp(argv[2], "scores-only") == 0;
    if (argc != 2 && !scores_only) {
        std::fprintf(stderr, "Usage: %s PROBE.spv [scores-only]\n", argv[0]);
        return 2;
    }
    try {
        probe p;
        p.initialize(argv[1]);
        map_type map{};
        uint32_t slots = 0;
        for (uint32_t seed = 0; seed < 4; ++seed) verify(p.dispatch(seed), seed, map, slots, scores_only);
        if (scores_only) {
            std::printf("pass dispatches=4 subgroups_per_dispatch=%u lanes=%u scores=%u\n",
                blocks, lanes, 4 * blocks * lanes * scores_per_lane);
            return 0;
        }
        bool gfx11_layout = slots == 4;
        for (uint32_t c = 0; c < panels; ++c) {
            for (uint32_t l = 0; l < lanes; ++l) {
                for (uint32_t k = 0; k < slots; ++k) {
                    gfx11_layout &= map[c][l][k] == (((l / 16 + 4 * k) << 16) | l % 16);
                }
            }
        }
        std::printf("pass dispatches=4 subgroups_per_dispatch=%u lanes=%u slots=%u gfx11_layout=%s\n",
            blocks, lanes, slots, gfx11_layout ? "yes" : "no");
        for (uint32_t l = 0; l < lanes; ++l) {
            for (uint32_t c = 0; c < panels; ++c) {
                std::printf("lane=%u panel=%u", l, c);
                for (uint32_t k = 0; k < slots; ++k) {
                    const uint32_t rc = map[c][l][k];
                    std::printf(" %u,%u", rc >> 16, rc & 65535);
                }
                std::putchar('\n');
            }
        }
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "%s\n", ex.what());
        return 1;
    }
}