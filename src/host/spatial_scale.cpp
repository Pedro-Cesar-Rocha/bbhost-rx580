// The 3D brought up to the output size by an edge-adaptive pass, in place of YEBIS's copy stretching it bilinearly.
// Upscaling Off at a Resolution below the window's (engine/render_scale.cpp) draws the 3D at the Resolution and leaves
// the post chain's first pass - YEBIS's copy, at the output size - to stretch it, which at 1920x1080 on a 2560x1440
// screen (1.33x) gave a soft picture with stepped edges, the menus and the HUD, drawn at the window's size, beside it
// crisp. The pass here is FSR 1's EASU (shaders/spatial_scale.comp, MIT headers in shaders/fsr1/) over the scene, on its
// square roots - the scene is light, HDR, and EASU wants a perceptual picture - into an RGBA16F image of the output
// size, which render.cpp hands to the copy in the scene's place (as an upscaler's picture is). One compute pass a frame,
// recorded as the stream's ops: on an RX 580 at 1920x1080 to 2560x1440, 0.74 ms of GPU a frame and the copy's read of
// the larger picture 0.09 ms more (BBHOST_GPU_PROFILE=3 lists it as "spatial-scale"); the 3D's edges carry ~20% more
// high-frequency energy than the bilinear stretch's. BBHOST_SPATIAL_SCALE=1 turns it on; the plain bilinear stretch by default.
#include "host/gpu_internal.h"
#include "host/shaders/spatial_scale.spv.h"
#include "log.h"

#include <cstdlib>
#include <cstring>
#include <string>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wmissing-braces"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-braces"
#endif
#define A_CPU 1
#include <math.h>  // the CPU half of ffx_a.h calls fabs, floor, sqrt... from the C library
#include <stdint.h>
#include <string.h>
#include "host/shaders/fsr1/ffx_a.h"
#include "host/shaders/fsr1/ffx_fsr1.h"
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace gpu {
namespace {

struct Push {
    std::uint32_t con[16];
    std::uint32_t out_size[4];
};

struct Picture {
    VkImage image = VK_NULL_HANDLE;
    ImageMemory memory;
    VkImageView view = VK_NULL_HANDLE;
    std::uint32_t width = 0, height = 0;
    bool initialised = false;
};

VkDescriptorSetLayout g_set_layout = VK_NULL_HANDLE;
VkPipelineLayout g_layout = VK_NULL_HANDLE;
VkPipeline g_pipeline = VK_NULL_HANDLE;
VkSampler g_sampler = VK_NULL_HANDLE;
bool g_tried = false;
Picture g_picture;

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
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &g_set_layout;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &range;
    if (vkCreatePipelineLayout(g.device, &pli, nullptr, &g_layout) != VK_SUCCESS) return false;
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(g.device, &sci, nullptr, &g_sampler) != VK_SUCCESS) return false;
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = sizeof(k_spatial_scale_spv);
    smi.pCode = k_spatial_scale_spv;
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

void drop_picture() {
    if (g_picture.view) defer_destroy_private_view(g_picture.view);
    if (g_picture.image) defer_destroy_image(g_picture.image, g_picture.memory);
    g_picture = Picture{};
}

bool make_picture(std::uint32_t w, std::uint32_t h) {
    drop_picture();
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(g.device, &ici, nullptr, &g_picture.image) != VK_SUCCESS) {
        g_picture.image = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(g.device, g_picture.image, &req);
    if (!image_memory_alloc(req, g_picture.memory, true)) {
        vkDestroyImage(g.device, g_picture.image, nullptr);
        g_picture = Picture{};
        return false;
    }
    vkBindImageMemory(g.device, g_picture.image, g_picture.memory.memory, g_picture.memory.offset);
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = g_picture.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = ici.format;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(g.device, &vci, nullptr, &g_picture.view) != VK_SUCCESS) {
        g_picture.view = VK_NULL_HANDLE;
        drop_picture();
        return false;
    }
    g_picture.width = w;
    g_picture.height = h;
    return true;
}

}  // namespace

bool spatial_scale_wanted() {
    static const bool wanted = [] {
        const char* e = std::getenv("BBHOST_SPATIAL_SCALE");
        return e && e[0] == '1';  // off unless asked: the user wants the plain stretch, no upscaler
    }();
    return wanted;
}

// `scene`'s picture at out_w x out_h, as a view the copy samples (GENERAL); null when it cannot be made, and the copy
// stretches the scene itself. The scene is the render size, drawn and written; the caller has no pass of ours open.
VkImageView spatial_scale_locked(RtImage& scene, std::uint32_t out_w, std::uint32_t out_h) {
    if (!spatial_scale_wanted() || !scene.image || !scene.view || (scene.format != VK_FORMAT_R16G16B16A16_SFLOAT && scene.format != VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
         scene.format != VK_FORMAT_R32G32B32A32_SFLOAT) ||
        !scene.width ||
        !scene.height || !out_w || !out_h || scene.width > out_w || scene.height > out_h)  // brings up, never down
        return VK_NULL_HANDLE;
    if (!g_tried) {
        g_tried = true;
        const bool ok = make_pipeline_locked();
        if (!ok) g_pipeline = VK_NULL_HANDLE;
        host_log("render: the 3D brought up to the output by an edge-adaptive pass (EASU) %s", ok ? "ready" : "unavailable; stretched bilinearly");
    }
    if (!g_pipeline) return VK_NULL_HANDLE;
    if (g_picture.width != out_w || g_picture.height != out_h || !g_picture.image) {
        if (!make_picture(out_w, out_h)) {
            host_log("render: no image of %ux%u for the 3D's edge-adaptive upscale; stretched bilinearly", out_w, out_h);
            return VK_NULL_HANDLE;
        }
        host_log("render: the 3D brought up from %ux%u to %ux%u by EASU, in place of YEBIS's bilinear stretch", scene.width, scene.height, out_w,
                 out_h);
    }
    const VkDescriptorSet set = alloc_set_locked(g_set_layout);
    if (!set) return VK_NULL_HANDLE;
    begin_recording_locked();
    if (scene.view_clear) view_clear_apply_locked(scene);
    render_end_pass_locked();
    rt_set_layout_locked(scene, VK_IMAGE_LAYOUT_GENERAL);  // colour layouts: read here in GENERAL
    const VkDescriptorImageInfo src_info{VK_NULL_HANDLE, scene.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo smp_info{g_sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    const VkDescriptorImageInfo dst_info{VK_NULL_HANDLE, g_picture.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[3] = {};
    for (int k = 0; k < 3; ++k) {
        w[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[k].dstSet = set;
        w[k].dstBinding = static_cast<std::uint32_t>(k);
        w[k].descriptorCount = 1;
    }
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w[0].pImageInfo = &src_info;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    w[1].pImageInfo = &smp_info;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w[2].pImageInfo = &dst_info;
    vkUpdateDescriptorSets(g.device, 3, w, 0, nullptr);

    Push push{};
    FsrEasuCon(push.con, push.con + 4, push.con + 8, push.con + 12, static_cast<AF1>(scene.width), static_cast<AF1>(scene.height),
               static_cast<AF1>(scene.width), static_cast<AF1>(scene.height), static_cast<AF1>(out_w), static_cast<AF1>(out_h));
    push.out_size[0] = out_w;
    push.out_size[1] = out_h;

    // The scene as its draws left it (and the picture's last reader - the copy of the frame before - done) before the
    // pass; the picture's writes before the copy reads it.
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    VkImageMemoryBarrier to_write{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    to_write.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    to_write.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    to_write.oldLayout = g_picture.initialised ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED;
    to_write.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    to_write.srcQueueFamilyIndex = to_write.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_write.image = g_picture.image;
    to_write.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    rec().pipeline_barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 1, &to_write);
    rec().bind_pipeline(VK_PIPELINE_BIND_POINT_COMPUTE, g_pipeline);
    rec().bind_sets(VK_PIPELINE_BIND_POINT_COMPUTE, g_layout, 0, 1, &set);
    rec().push_constants(g_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    static const std::string profile_name = "spatial-scale";  // BBHOST_GPU_PROFILE: beside the draws
    profile_begin_locked(&profile_name);
    rec().dispatch((out_w + 15) / 16, (out_h + 15) / 16, 1);
    profile_end_locked();
    VkMemoryBarrier done{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    done.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    done.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_MEMORY_READ_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &done, 0, nullptr, 0, nullptr);
    g_picture.initialised = true;
    return g_picture.view;
}

}  // namespace gpu
