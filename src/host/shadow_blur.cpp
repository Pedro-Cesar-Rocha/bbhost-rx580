// The shadow mask's depth-aware blur as a compute pass of ours
// (shaders/shadow_blur.comp), in place of the game's two full-screen draws of
// 061fbbf6+11ffdfb5 a frame, the same 13 taps both: from the mask's target
// into a second one, then back into the first. The draw's checks - what it reads and
// writes, that it writes all of its target, each pixel its own texel, its
// constants - are render.cpp's (shadow_blur_native_locked); this is the pass.
//
// The game's pixel shader fetched 13 texels a pixel and decoded and inverted
// each one's depth; a texel was fetched and decoded by 13 pixels. On an RX 580
// at 2560x1440 the two draws took ~0.97 ms of the frame, held up by the
// texture fetches and the reciprocals. The pass fetches each texel into shared
// memory once, with its reciprocal made there once, and runs the game's
// arithmetic for the weights in its order on that.
//
// BBHOST_SHADOW_BLUR: 1 (default) ours; 0 the game's draws; compare - the
// game's draws as asked, and ours into an image of its own beside each, the two
// compared texel by texel (copy_compare.cpp) and the counts logged.
#include "host/gpu_internal.h"
#include "host/shaders/shadow_blur.spv.h"
#include "host/shaders/shadow_blur_diff.spv.h"
#include "log.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <deque>

namespace gpu {
namespace {

VkDescriptorSetLayout g_set_layout = VK_NULL_HANDLE;
VkPipelineLayout g_layout = VK_NULL_HANDLE;
VkPipeline g_pipeline = VK_NULL_HANDLE;
bool g_tried = false;

bool make_pipeline_locked() {
    const VkDescriptorSetLayoutBinding binds[3] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo sli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sli.bindingCount = 3;
    sli.pBindings = binds;
    if (vkCreateDescriptorSetLayout(g.device, &sli, nullptr, &g_set_layout) != VK_SUCCESS) return false;
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ShadowBlurPush)};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &g_set_layout;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &range;
    if (vkCreatePipelineLayout(g.device, &pli, nullptr, &g_layout) != VK_SUCCESS) return false;
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = sizeof(k_shadow_blur_spv);
    smi.pCode = k_shadow_blur_spv;
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(g.device, &smi, nullptr, &module) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.layout = g_layout;
    const bool ok = vkCreateComputePipelines(g.device, g.cache, 1, &ci, nullptr, &g_pipeline) == VK_SUCCESS;
    vkDestroyShaderModule(g.device, module, nullptr);
    return ok;
}

// Compare mode's images, one for each of the frame's two draws: what our pass made of the draw's source.
struct Scratch {
    VkImage image = VK_NULL_HANDLE;
    ImageMemory memory;
    VkImageView view = VK_NULL_HANDLE;
    std::uint32_t width = 0, height = 0;
    bool initialised = false;
};
Scratch g_scratch[2];

void drop(Scratch& s) {
    if (s.view) defer_destroy_private_view(s.view);
    if (s.image) defer_destroy_image(s.image, s.memory);
    s = Scratch{};
}

bool make(Scratch& s, std::uint32_t w, std::uint32_t h) {
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(g.device, &ici, nullptr, &s.image) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(g.device, s.image, &req);
    if (!image_memory_alloc(req, s.memory, true)) {
        vkDestroyImage(g.device, s.image, nullptr);
        s.image = VK_NULL_HANDLE;
        return false;
    }
    vkBindImageMemory(g.device, s.image, s.memory.memory, s.memory.offset);
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = s.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = VK_FORMAT_R8G8B8A8_UNORM;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(g.device, &vci, nullptr, &s.view) != VK_SUCCESS) return false;
    s.width = w;
    s.height = h;
    return true;
}

// Compare mode's differences (shaders/shadow_blur_diff.comp): eight counters a slot, read once the submission ran.
constexpr std::uint32_t kDiffSlots = 256;
VkDescriptorSetLayout g_diff_set_layout = VK_NULL_HANDLE;
VkPipelineLayout g_diff_layout = VK_NULL_HANDLE;
VkPipeline g_diff_pipeline = VK_NULL_HANDLE;
DevBuffer g_diff_counts;
bool g_diff_tried = false;
std::uint32_t g_diff_next = 0;
struct DiffPending {
    std::uint32_t slot;
    std::uint64_t serial;
    int which;
};
std::deque<DiffPending> g_diff_pending;
struct DiffTally {
    std::uint64_t compares = 0, differing = 0, texels = 0, beyond_one = 0;
    std::uint32_t max[4] = {};
};
DiffTally g_diff_tally[2];

bool make_diff_locked() {
    const VkDescriptorSetLayoutBinding binds[4] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo sli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sli.bindingCount = 4;
    sli.pBindings = binds;
    if (vkCreateDescriptorSetLayout(g.device, &sli, nullptr, &g_diff_set_layout) != VK_SUCCESS) return false;
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &g_diff_set_layout;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &range;
    if (vkCreatePipelineLayout(g.device, &pli, nullptr, &g_diff_layout) != VK_SUCCESS) return false;
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = sizeof(k_shadow_blur_diff_spv);
    smi.pCode = k_shadow_blur_diff_spv;
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(g.device, &smi, nullptr, &module) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.layout = g_diff_layout;
    const bool ok = vkCreateComputePipelines(g.device, g.cache, 1, &ci, nullptr, &g_diff_pipeline) == VK_SUCCESS;
    vkDestroyShaderModule(g.device, module, nullptr);
    if (!ok) return false;
    MemOwner own_mem("shadow blur compares");
    if (!create_dev_buffer(g_diff_counts, (kDiffSlots * 8 + 512) * sizeof(std::uint32_t), true) || !g_diff_counts.map) return false;
    std::memset(g_diff_counts.map, 0, (kDiffSlots * 8 + 512) * sizeof(std::uint32_t));
    return true;
}

// Compares whose submissions have run: their counters added up.
void diff_harvest_locked() {
    while (!g_diff_pending.empty() && g_diff_pending.front().serial < g.completed_submits) {
        const DiffPending p = g_diff_pending.front();
        g_diff_pending.pop_front();
        const std::uint32_t* c = static_cast<const std::uint32_t*>(g_diff_counts.map) + p.slot * 8;
        DiffTally& t = g_diff_tally[p.which];
        ++t.compares;
        if (c[0]) ++t.differing;
        t.texels += c[0];
        t.beyond_one += c[1];
        for (int k = 0; k < 4; ++k) t.max[k] = std::max(t.max[k], c[2 + k]);
    }
}

}  // namespace

void shadow_blur_compare_record_locked(VkImageView game, VkImageView ours, std::uint32_t width, std::uint32_t height, int which) {
    if (!g_diff_tried) {
        g_diff_tried = true;
        if (!make_diff_locked()) g_diff_pipeline = VK_NULL_HANDLE;
    }
    if (!g_diff_pipeline) return;
    diff_harvest_locked();
    if (g_diff_pending.size() >= kDiffSlots) return;
    const VkDescriptorSet set = alloc_set_locked(g_diff_set_layout);
    if (!set) return;
    const std::uint32_t slot = g_diff_next++ % kDiffSlots;
    const VkDescriptorImageInfo ia{VK_NULL_HANDLE, game, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo ib{VK_NULL_HANDLE, ours, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo is{g.dummy_sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    const VkDescriptorBufferInfo ic{g_diff_counts.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w[4] = {};
    for (int k = 0; k < 4; ++k) {
        w[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[k].dstSet = set;
        w[k].dstBinding = static_cast<std::uint32_t>(k);
        w[k].descriptorCount = 1;
    }
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w[0].pImageInfo = &ia;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w[1].pImageInfo = &ib;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    w[2].pImageInfo = &is;
    w[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[3].pBufferInfo = &ic;
    vkUpdateDescriptorSets(g.device, 4, w, 0, nullptr);
    begin_recording_locked();
    render_end_pass_locked();
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                           nullptr, 0, nullptr);
    rec().fill_buffer(g_diff_counts.buffer, slot * 8 * sizeof(std::uint32_t), 8 * sizeof(std::uint32_t), 0);
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    const std::uint32_t push[4] = {width, height, slot, kDiffSlots};
    rec().bind_pipeline(VK_PIPELINE_BIND_POINT_COMPUTE, g_diff_pipeline);
    rec().bind_sets(VK_PIPELINE_BIND_POINT_COMPUTE, g_diff_layout, 0, 1, &set);
    rec().push_constants(g_diff_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
    rec().dispatch((width + 7) / 8, (height + 7) / 8, 1);
    mb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr,
                           0, nullptr);
    g_diff_pending.push_back({slot, g.flushes, which ? 1 : 0});
}

std::string shadow_blur_compare_report_locked() {
    diff_harvest_locked();
    std::string out;
    for (int k = 0; k < 2; ++k) {
        const DiffTally& t = g_diff_tally[k];
        char b[240];
        std::snprintf(b, sizeof(b), "%s%s draw: %llu compared, %llu differing, %llu texels (%llu by more than a level), largest r %u g %u b %u a %u",
                      k ? "; " : "", k ? "second" : "first", static_cast<unsigned long long>(t.compares), static_cast<unsigned long long>(t.differing),
                      static_cast<unsigned long long>(t.texels), static_cast<unsigned long long>(t.beyond_one), t.max[0], t.max[1], t.max[2], t.max[3]);
        out += b;
    }
    // The alpha's differences by our level: the game's above, below.
    const std::uint32_t* h = static_cast<const std::uint32_t*>(g_diff_counts.map) + kDiffSlots * 8;
    std::string up, down;
    for (int l = 0; l < 256; ++l) {
        char b[32];
        if (h[l]) {
            std::snprintf(b, sizeof(b), " %d:%u", l, h[l]);
            up += b;
        }
        if (h[256 + l]) {
            std::snprintf(b, sizeof(b), " %d:%u", l, h[256 + l]);
            down += b;
        }
    }
    out += "; the game's alpha a level above ours at our levels" + (up.empty() ? std::string(" none") : up) + "; below at" +
           (down.empty() ? std::string(" none") : down);
    return out;
}

int shadow_blur_mode() {
    static const int mode = [] {
        const char* e = std::getenv("BBHOST_SHADOW_BLUR");
        if (!e || !*e) return 1;
        if (std::strcmp(e, "compare") == 0) return 2;
        return e[0] == '0' ? 0 : 1;
    }();
    return mode;
}

bool shadow_blur_available_locked() {
    if (!shadow_blur_mode()) return false;
    if (!g_tried) {
        g_tried = true;
        const bool ok = make_pipeline_locked();
        if (!ok) g_pipeline = VK_NULL_HANDLE;
        host_log("render: the shadow mask's blur by a compute pass of ours %s",
                 ok ? (shadow_blur_mode() == 2 ? "ready (compare: beside the game's draws)" : "ready")
                    : "unavailable (pipeline creation failed); the game's draws");
    }
    return g_pipeline != VK_NULL_HANDLE;
}

bool shadow_blur_record_locked(VkImageView source, VkImageLayout source_layout, VkImageView target, const ShadowBlurPush& push) {
    const VkDescriptorSet set = alloc_set_locked(g_set_layout);
    if (!set) return false;
    const VkDescriptorImageInfo source_info{VK_NULL_HANDLE, source, source_layout};
    const VkDescriptorImageInfo sampler_info{g.dummy_sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    const VkDescriptorImageInfo target_info{VK_NULL_HANDLE, target, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[3] = {};
    for (int k = 0; k < 3; ++k) {
        w[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[k].dstSet = set;
        w[k].dstBinding = static_cast<std::uint32_t>(k);
        w[k].descriptorCount = 1;
    }
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w[0].pImageInfo = &source_info;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    w[1].pImageInfo = &sampler_info;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w[2].pImageInfo = &target_info;
    vkUpdateDescriptorSets(g.device, 3, w, 0, nullptr);
    rec().bind_pipeline(VK_PIPELINE_BIND_POINT_COMPUTE, g_pipeline);
    rec().bind_sets(VK_PIPELINE_BIND_POINT_COMPUTE, g_layout, 0, 1, &set);
    rec().push_constants(g_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    // A group a 32x32 tile of the output.
    rec().dispatch((static_cast<std::uint32_t>(push.size[0]) + 31) / 32, (static_cast<std::uint32_t>(push.size[1]) + 31) / 32, 1);
    return true;
}

bool shadow_blur_scratch_locked(int which, std::uint32_t width, std::uint32_t height, VkImage* image, VkImageView* view, bool* initialised) {
    Scratch& s = g_scratch[which ? 1 : 0];
    if (s.image && (s.width != width || s.height != height)) drop(s);
    if (!s.image && !make(s, width, height)) {
        drop(s);
        return false;
    }
    *image = s.image;
    *view = s.view;
    *initialised = s.initialised;
    s.initialised = true;
    return true;
}

}  // namespace gpu
