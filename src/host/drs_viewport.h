#pragma once
// Dynamic resolution within the targets, as consoles do it: the game's scene
// stays at its full size (no rebuild, ever), and each frame draws its 3D into
// the top-left part of the scene's targets - the scale changing a frame at a
// time, at a frame's end in command order (host_gpu_frame_recorded), so one
// frame is one scale. The scene's targets are the images of the scene's size
// that are neither a display buffer nor YEBIS's (its heap: the post chain at
// the output size).
//
//   - A draw whose targets are all scene images gets its viewport and scissor
//     scaled, and its pixel shader sees the whole target's pixel
//     (gcn::set_viewport_drs: FragCoord divided by the scale).
//   - Each scene image remembers the part its picture was drawn in; a shader
//     that samples or loads it scales its coordinates into that part (kept
//     half a texel inside it), so last frame's picture at another scale reads
//     right too. YEBIS's copy to the output size samples the part: a plain
//     bilinear stretch, no upscaler.
//   - A compute pass storing into a scene image stores into this frame's part.
//
// BBHOST_DRS_VIEWPORT=0: off (the targets drawn whole; the guest-side
// resolution change of engine/render_scale.cpp is then the dynamic one).

#include <cstdint>
#include <string>

namespace gcn {
struct StageParams;
struct TranslateResult;
}  // namespace gcn

bool drs_viewport_on();
// The controller's scale (0.25..1, the 3D's lines over the scene's): taken at
// the next frame's start in command order.
void drs_viewport_set_scale(float s);
void drs_viewport_frame_end();
float drs_viewport_scale();  // this frame's
// The scene's size (its targets'), and YEBIS's heap [lo, hi).
void drs_viewport_scene_size(std::uint32_t w, std::uint32_t h);
void drs_viewport_yebis_heap(std::uint64_t lo, std::uint64_t hi);
bool drs_viewport_scene_image(std::uint64_t base, std::uint32_t w, std::uint32_t h);
// The part a scene image's picture is in (1: whole), and a write of it.
float drs_viewport_part(std::uint64_t base);
void drs_viewport_wrote(std::uint64_t base, float part);
// A draw into these targets (null bases skipped): the scale its viewport
// takes - this frame's when every target is a scene image, else 1 - noted as
// the part each scene target now holds.
float drs_viewport_draw_scale(const std::uint64_t* bases, const std::uint32_t* ws, const std::uint32_t* hs, int n);
std::string drs_viewport_report();

namespace gpu {
struct StageImages;
// StageParams::drs for a stage: 1 / the draw's scale, and each image
// binding's part (a compute stage's storage binding of a scene image: this
// frame's, noted as written).
void drs_viewport_fill_params(gcn::StageParams& params, const gcn::TranslateResult& meta, const StageImages& images, float frag_scale,
                              bool compute);
}  // namespace gpu
