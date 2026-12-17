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
std::atomic<bool> g_want_cb{false}, g_now_cb{false};   // the columns halved (checkerboard rendering), the same way
std::atomic<int> g_cb_phase{0};
std::atomic<std::uint32_t> g_scene_w{0}, g_scene_h{0};
std::atomic<std::uint64_t> g_heap_lo{0}, g_heap_hi{0};
constexpr int kUi = 8;  // the HUD's and menus' targets (drs_viewport_ui_image)
std::atomic<std::uint64_t> g_ui[kUi];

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
    std::atomic<std::uint64_t> bits{0};  // across (low word) and down, float bits
};
std::uint64_t part_bits(DrsPart p) { return static_cast<std::uint64_t>(to_bits(p.x)) | static_cast<std::uint64_t>(to_bits(p.y)) << 32; }
DrsPart part_of(std::uint64_t b) { return {from_bits(static_cast<std::uint32_t>(b)), from_bits(static_cast<std::uint32_t>(b >> 32))}; }
Part g_parts[kParts];
// Images added to the table so far (DrsDeps::absent).
std::atomic<std::uint64_t> g_parts_added{0};
// BBHOST_DRS_ABSENT_NOTE=0: an image the table does not hold noted as an entry of its own, as before.
const bool g_absent_note = [] {
    const char* e = std::getenv("BBHOST_DRS_ABSENT_NOTE");
    return !(e && e[0] == '0');
}();

void note_dep(std::uint64_t base, std::uint64_t bits) {
    DrsDeps* const d = t_drs_deps;
    if (!d || !base) return;
    for (std::uint32_t k = 0; k < d->n; ++k) {
        if (d->base[k] == base) {
            if (d->bits[k] != bits) d->full = true;  // (went by two states of one image: never spliced)
            return;
        }
    }
    if (d->n == DrsDeps::kMost) {
        d->full = true;
        return;
    }
    d->base[d->n] = base;
    d->bits[d->n] = bits;
    ++d->n;
}

std::atomic<std::uint64_t> g_scaled_draws{0}, g_mixed_draws{0}, g_scaled_reads{0}, g_scaled_stores{0}, g_shifted_draws{0};

}  // namespace

bool drs_viewport_on() { return g_on; }

void drs_viewport_note_shift() { g_shifted_draws.fetch_add(1, std::memory_order_relaxed); }

void drs_viewport_set_scale(float s, bool checkerboard) {
    s = std::clamp(s, 0.25f, 1.0f);
    g_want_bits.store(to_bits(s), std::memory_order_relaxed);
    g_want_cb.store(checkerboard, std::memory_order_relaxed);
}

void drs_viewport_frame_end() {
    g_now_bits.store(g_want_bits.load(std::memory_order_relaxed), std::memory_order_relaxed);
    g_now_cb.store(g_want_cb.load(std::memory_order_relaxed), std::memory_order_relaxed);
}

float drs_viewport_scale() { return g_on ? from_bits(g_now_bits.load(std::memory_order_relaxed)) : 1.0f; }

bool drs_viewport_checkerboard() { return g_on && g_now_cb.load(std::memory_order_relaxed); }

int drs_viewport_cb_phase() { return g_cb_phase.load(std::memory_order_relaxed); }
void drs_viewport_cb_next_phase() { g_cb_phase.fetch_xor(1, std::memory_order_relaxed); }

std::uint64_t drs_viewport_key() {
    if (!g_on) return 0;
    const bool cb = g_now_cb.load(std::memory_order_relaxed);
    return static_cast<std::uint64_t>(g_now_bits.load(std::memory_order_relaxed)) | (cb ? 1ull << 32 : 0) |
           (cb && g_cb_phase.load(std::memory_order_relaxed) ? 1ull << 33 : 0);
}

constexpr std::uint64_t kNotePhase = 1ull << 33, kNoteShifted = 1ull << 34;

// BBHOST_DRS_PHASE_NOTE=0: every draw held to the phase too, as before.
const bool g_phase_note = [] {
    const char* e = std::getenv("BBHOST_DRS_PHASE_NOTE");
    return !(e && e[0] == '0');
}();

std::uint64_t drs_viewport_note_key(bool shifted) {
    const std::uint64_t k = drs_viewport_key();
    return shifted || !g_phase_note ? k | kNoteShifted : k & ~kNotePhase;
}

// BBHOST_DRS_PHASE_PATCH=0: a draw moved onto the other phase's columns drawn in order.
const bool g_phase_patch = [] {
    const char* e = std::getenv("BBHOST_DRS_PHASE_PATCH");
    return !(e && e[0] == '0');
}();

bool drs_viewport_note_holds(std::uint64_t noted, float* dx) {
    if (noted == ~0ull) return false;
    const bool shifted = (noted & kNoteShifted) != 0;
    const std::uint64_t now = drs_viewport_note_key(shifted);
    if (noted == now) return true;
    if (!dx || !shifted || !g_phase_note || !g_phase_patch || !drs_viewport_checkerboard() || (noted & ~kNotePhase) != (now & ~kNotePhase))
        return false;
    // The other phase: its move undone, this one's made.
    const int then = (noted & kNotePhase) ? 1 : 0;
    *dx = gpu::upscale_checkerboard_shift_of(1 - then) - gpu::upscale_checkerboard_shift_of(then);
    return true;
}

bool drs_viewport_note_shifted(std::uint64_t noted) { return noted != ~0ull && (noted & kNoteShifted) != 0; }

std::uint64_t drs_viewport_note_merge(std::uint64_t a, std::uint64_t b) {
    if (a == b) return a;
    if (a == ~0ull || b == ~0ull) return ~0ull;
    const std::uint64_t ka = a & ~(kNotePhase | kNoteShifted), kb = b & ~(kNotePhase | kNoteShifted);
    if (ka != kb || ((a & kNoteShifted) && (b & kNoteShifted))) return ~0ull;  // (both moved, by other phases)
    return (a & kNoteShifted) ? a : b;
}

thread_local DrsDeps* t_drs_deps = nullptr;

bool drs_viewport_deps_hold(const std::uint64_t* base, const std::uint64_t* bits, std::uint32_t n) {
    for (std::uint32_t k = 0; k < n; ++k) {
        if (part_bits(drs_viewport_part(base[k])) != bits[k]) return false;
    }
    return true;
}

float drs_viewport_scale_x() { return drs_viewport_scale() * (drs_viewport_checkerboard() ? 0.5f : 1.0f); }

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
    for (const auto& u : g_ui) {
        if (u.load(std::memory_order_relaxed) == base) return false;  // the 2D's
    }
    return !hle_video_is_display_buffer(base);
}

void drs_viewport_ui_image(std::uint64_t base) {
    if (!base) return;
    for (const auto& u : g_ui) {
        if (u.load(std::memory_order_relaxed) == base) return;
    }
    for (auto& u : g_ui) {
        std::uint64_t none = 0;
        if (u.compare_exchange_strong(none, base, std::memory_order_relaxed)) {
            host_log("drs: 0x%llx is the 2D's (the HUD's and the menus': copied onto the screen), drawn whole", static_cast<unsigned long long>(base));
            drs_viewport_wrote(base, DrsPart{});
            return;
        }
    }
}

DrsPart drs_viewport_part(std::uint64_t base) {
    if (!base) return {};
    const std::uint64_t added = g_parts_added.load(std::memory_order_acquire);  // (before the walk: an addition during it moves it)
    for (Part& p : g_parts) {
        if (p.base.load(std::memory_order_acquire) == base) {
            const std::uint64_t b = p.bits.load(std::memory_order_relaxed);
            const DrsPart part = b ? part_of(b) : DrsPart{};
            note_dep(base, part_bits(part));
            return part;
        }
    }
    if (DrsDeps* const d = t_drs_deps; d && g_absent_note) {
        d->absent = std::min(d->absent, added);
    } else {
        note_dep(base, part_bits(DrsPart{}));
    }
    return {};
}

bool drs_viewport_absent_holds(std::uint64_t absent) {
    return absent == DrsDeps::kNoAbsent || g_parts_added.load(std::memory_order_acquire) == absent;
}

void drs_viewport_wrote(std::uint64_t base, DrsPart part) {
    if (!base) return;
    const std::uint64_t bits = part_bits(part);
    for (Part& p : g_parts) {
        if (p.base.load(std::memory_order_relaxed) == base) {
            p.bits.store(bits, std::memory_order_relaxed);
            return;
        }
    }
    if (part.whole()) return;  // the whole image: as one never seen
    for (Part& p : g_parts) {
        std::uint64_t none = 0;
        if (p.base.compare_exchange_strong(none, base, std::memory_order_relaxed)) {
            p.bits.store(bits, std::memory_order_relaxed);
            g_parts_added.fetch_add(1, std::memory_order_release);
            return;
        }
    }
    static std::atomic<int> logs{0};
    if (logs.fetch_add(1, std::memory_order_relaxed) < 4) host_log("drs: more than %d scene images drawn in part; 0x%llx is read whole", kParts,
                                                                   static_cast<unsigned long long>(base));
}

DrsPart drs_viewport_draw_scale(const std::uint64_t* bases, const std::uint32_t* ws, const std::uint32_t* hs, int n, bool ahead,
                                bool* would_change) {
    if (!g_on) return {};
    const DrsPart s{drs_viewport_scale_x(), drs_viewport_scale()};
    int scene = 0, any = 0;
    for (int k = 0; k < n; ++k) {
        if (!bases[k]) continue;
        ++any;
        scene += drs_viewport_scene_image(bases[k], ws[k], hs[k]) ? 1 : 0;
    }
    if (!scene) return {};
    const DrsPart d = scene == any ? s : DrsPart{};
    if (scene != any) g_mixed_draws.fetch_add(1, std::memory_order_relaxed);
    if (!d.whole()) g_scaled_draws.fetch_add(1, std::memory_order_relaxed);
    for (int k = 0; k < n; ++k) {
        if (!bases[k] || !drs_viewport_scene_image(bases[k], ws[k], hs[k])) continue;
        if (!ahead) {
            drs_viewport_wrote(bases[k], d);
        } else if (t_drs_deps) {
            note_dep(bases[k], part_bits(d));  // the list pool's: spliced only once the command order's table holds it
        } else if (part_bits(drs_viewport_part(bases[k])) != part_bits(d)) {
            if (would_change) *would_change = true;  // a run part's: drawn in order
        }
    }
    return d;
}

namespace gpu {

void drs_viewport_fill_params(gcn::StageParams& params, const gcn::TranslateResult& meta, const StageImages& images, DrsPart frag_scale,
                              bool compute) {
    if (!g_on) return;
    params.drs[gcn::kDrsFragInv] = to_bits(frag_scale.x > 0.0f ? 1.0f / frag_scale.x : 1.0f);
    params.drs[gcn::kDrsFragInvY] = to_bits(frag_scale.y > 0.0f ? 1.0f / frag_scale.y : 1.0f);
    const DrsPart now{drs_viewport_scale_x(), drs_viewport_scale()};
    for (std::size_t k = 0; k < meta.images.size() && k < 16 && k < images.images.size(); ++k) {
        const StageImages::Image& im = images.images[k];
        DrsPart part;
        if (im.resolved && im.w[0] != 0xffffffffu) {
            const std::uint64_t base = im.base ? im.base : tsharp_base(im.w);
            const std::uint32_t w = (im.w[2] & 0x3fff) + 1, h = ((im.w[2] >> 14) & 0x3fff) + 1;
            if (meta.images[k].storage && compute) {
                if (drs_viewport_scene_image(base, w, h)) {
                    part = now;  // a compute pass writes the scene image: into this frame's part
                    drs_viewport_wrote(base, part);
                    if (!part.whole()) g_scaled_stores.fetch_add(1, std::memory_order_relaxed);
                }
            } else {
                // Any image whose picture is in part - a scene image, or a copy of one wherever it lives - read
                // at its whole size (a view of a level below, or another shape, reads it as it is).
                part = drs_viewport_part(base);
                if (!part.whole()) {
                    if (w == g_scene_w.load(std::memory_order_relaxed) && h == g_scene_h.load(std::memory_order_relaxed))
                        g_scaled_reads.fetch_add(1, std::memory_order_relaxed);
                    else
                        part = {};
                }
            }
        }
        params.drs[gcn::kDrsImage + k] = to_bits(part.x);
        params.drs[gcn::kDrsImageY + k] = to_bits(part.y);
        if (!part.whole()) {  // half a texel inside the part's right and bottom edges
            const std::uint32_t w = (im.w[2] & 0x3fff) + 1, h = ((im.w[2] >> 14) & 0x3fff) + 1;
            params.drs[gcn::kDrsEdgeX + k] = to_bits(part.x - 0.5f / static_cast<float>(w));
            params.drs[gcn::kDrsEdgeY + k] = to_bits(part.y - 0.5f / static_cast<float>(h));
        }
    }
}

}  // namespace gpu

std::string drs_viewport_report() {
    char b[260];
    std::snprintf(b, sizeof(b), "drs: scale %.3f%s; draws in part %llu, mixed (drawn whole) %llu; reads of a part %llu, compute stores into one %llu, moved onto the columns %llu",
                  static_cast<double>(drs_viewport_scale()), drs_viewport_checkerboard() ? " checkerboard" : "",
                  static_cast<unsigned long long>(g_scaled_draws.exchange(0)),
                  static_cast<unsigned long long>(g_mixed_draws.exchange(0)), static_cast<unsigned long long>(g_scaled_reads.exchange(0)),
                  static_cast<unsigned long long>(g_scaled_stores.exchange(0)), static_cast<unsigned long long>(g_shifted_draws.exchange(0)));
    return b;
}
