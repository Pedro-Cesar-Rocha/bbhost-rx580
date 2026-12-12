// Dynamic resolution within the targets: see drs_viewport.h.
#include "host/drs_viewport.h"

#include "gcn/translate.h"
#include "hle/modules.h"
#include "host/gpu_internal.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace {

const bool g_on = [] {
    const char* e = std::getenv("BBHOST_DRS_VIEWPORT");
    return !(e && e[0] == '0');
}();

std::atomic<std::uint32_t> g_want_bits{0x3f800000u};  // the controller's scale (float bits)
std::atomic<std::uint32_t> g_now_bits{0x3f800000u};   // latched at a frame's end in command order
std::atomic<std::uint32_t> g_scene_w{0}, g_scene_h{0};
std::atomic<std::uint64_t> g_heap_lo{0}, g_heap_hi{0};

float from_bits(std::uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
std::uint32_t to_bits(float f) {
    std::uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
}

// The part each scene image's picture is in, by its base: a few dozen
// images, written and read by the command processor and the list workers.
constexpr int kParts = 64;
struct Part {
    std::atomic<std::uint64_t> base{0};
    std::atomic<std::uint32_t> bits{0};
};
Part g_parts[kParts];

std::atomic<std::uint64_t> g_scaled_draws{0}, g_mixed_draws{0}, g_scaled_reads{0}, g_scaled_stores{0};

}  // namespace

bool drs_viewport_on() { return g_on; }

void drs_viewport_set_scale(float s) {
    s = std::clamp(s, 0.25f, 1.0f);
    g_want_bits.store(to_bits(s), std::memory_order_relaxed);
}

void drs_viewport_frame_end() { g_now_bits.store(g_want_bits.load(std::memory_order_relaxed), std::memory_order_relaxed); }

float drs_viewport_scale() { return g_on ? from_bits(g_now_bits.load(std::memory_order_relaxed)) : 1.0f; }

void drs_viewport_scene_size(std::uint32_t w, std::uint32_t h) {
    g_scene_w.store(w, std::memory_order_relaxed);
    g_scene_h.store(h, std::memory_order_relaxed);
}

void drs_viewport_yebis_heap(std::uint64_t lo, std::uint64_t hi) {
    g_heap_lo.store(lo, std::memory_order_relaxed);
    g_heap_hi.store(hi, std::memory_order_relaxed);
}

bool drs_viewport_scene_image(std::uint64_t base, std::uint32_t w, std::uint32_t h) {
    if (!g_on || !base) return false;
    if (w != g_scene_w.load(std::memory_order_relaxed) || h != g_scene_h.load(std::memory_order_relaxed)) return false;
    const std::uint64_t lo = g_heap_lo.load(std::memory_order_relaxed), hi = g_heap_hi.load(std::memory_order_relaxed);
    if (hi && base >= lo && base < hi) return false;  // YEBIS's own: the post chain at the output size
    return !hle_video_is_display_buffer(base);
}

float drs_viewport_part(std::uint64_t base) {
    if (!base) return 1.0f;
    for (Part& p : g_parts) {
        if (p.base.load(std::memory_order_relaxed) == base) {
            const std::uint32_t b = p.bits.load(std::memory_order_relaxed);
            return b ? from_bits(b) : 1.0f;
        }
    }
    return 1.0f;
}

void drs_viewport_wrote(std::uint64_t base, float part) {
    if (!base) return;
    const std::uint32_t bits = to_bits(part);
    for (Part& p : g_parts) {
        if (p.base.load(std::memory_order_relaxed) == base) {
            p.bits.store(bits, std::memory_order_relaxed);
            return;
        }
    }
    if (part >= 1.0f) return;  // the whole image: as one never seen
    for (Part& p : g_parts) {
        std::uint64_t none = 0;
        if (p.base.compare_exchange_strong(none, base, std::memory_order_relaxed)) {
            p.bits.store(bits, std::memory_order_relaxed);
            return;
        }
    }
    static std::atomic<int> logs{0};
    if (logs.fetch_add(1, std::memory_order_relaxed) < 4) host_log("drs: more than %d scene images drawn in part; 0x%llx is read whole", kParts,
                                                                   static_cast<unsigned long long>(base));
}

float drs_viewport_draw_scale(const std::uint64_t* bases, const std::uint32_t* ws, const std::uint32_t* hs, int n) {
    const float s = drs_viewport_scale();
    if (!g_on) return 1.0f;
    int scene = 0, any = 0;
    for (int k = 0; k < n; ++k) {
        if (!bases[k]) continue;
        ++any;
        scene += drs_viewport_scene_image(bases[k], ws[k], hs[k]) ? 1 : 0;
    }
    if (!scene) return 1.0f;
    const float d = scene == any ? s : 1.0f;
    if (scene != any) g_mixed_draws.fetch_add(1, std::memory_order_relaxed);
    if (d < 1.0f) g_scaled_draws.fetch_add(1, std::memory_order_relaxed);
    for (int k = 0; k < n; ++k) {
        if (bases[k] && drs_viewport_scene_image(bases[k], ws[k], hs[k])) drs_viewport_wrote(bases[k], d);
    }
    return d;
}

namespace gpu {

void drs_viewport_fill_params(gcn::StageParams& params, const gcn::TranslateResult& meta, const StageImages& images, float frag_scale,
                              bool compute) {
    if (!g_on) return;
    params.drs[gcn::kDrsFragInv] = to_bits(frag_scale > 0.0f ? 1.0f / frag_scale : 1.0f);
    const float now = drs_viewport_scale();
    for (std::size_t k = 0; k < meta.images.size() && k < 16 && k < images.images.size(); ++k) {
        const StageImages::Image& im = images.images[k];
        float part = 1.0f;
        if (im.resolved && im.w[0] != 0xffffffffu) {
            const std::uint64_t base = im.base ? im.base : tsharp_base(im.w);
            const std::uint32_t w = (im.w[2] & 0x3fff) + 1, h = ((im.w[2] >> 14) & 0x3fff) + 1;
            if (meta.images[k].storage && compute) {
                if (drs_viewport_scene_image(base, w, h)) {
                    part = now;  // a compute pass writes the scene image: into this frame's part
                    drs_viewport_wrote(base, part);
                    if (part < 1.0f) g_scaled_stores.fetch_add(1, std::memory_order_relaxed);
                }
            } else {
                // Any image whose picture is in part - a scene image, or a copy of one wherever it lives - read
                // at its whole size (a view of a level below, or another shape, reads it as it is).
                part = drs_viewport_part(base);
                if (part < 1.0f) {
                    if (w == g_scene_w.load(std::memory_order_relaxed) && h == g_scene_h.load(std::memory_order_relaxed))
                        g_scaled_reads.fetch_add(1, std::memory_order_relaxed);
                    else
                        part = 1.0f;
                }
            }
        }
        params.drs[gcn::kDrsImage + k] = to_bits(part);
    }
}

}  // namespace gpu

std::string drs_viewport_report() {
    char b[200];
    std::snprintf(b, sizeof(b), "drs: scale %.3f; draws in part %llu, mixed (drawn whole) %llu; reads of a part %llu, compute stores into one %llu",
                  static_cast<double>(drs_viewport_scale()), static_cast<unsigned long long>(g_scaled_draws.exchange(0)),
                  static_cast<unsigned long long>(g_mixed_draws.exchange(0)), static_cast<unsigned long long>(g_scaled_reads.exchange(0)),
                  static_cast<unsigned long long>(g_scaled_stores.exchange(0)));
    return b;
}
