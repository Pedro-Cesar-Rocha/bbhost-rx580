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
//
// Checkerboard rendering (Graphics > Checkerboard rendering) draws the part at
// half its width - every other column of the picture, the camera's draws moved
// half a column one way or the other frame by frame (host/render.cpp) - and
// the temporal pass at the upscaler's call point (host/upscale_pass.cpp
// record_checkerboard) rebuilds the whole part from this frame's columns and
// the last frames' picture, back into the scene: its part then as wide as tall.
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
void drs_viewport_note_shift();  // a camera draw moved onto this frame's columns (checkerboard), counted for the report
// The controller's scale (0.25..1, the 3D's lines over the scene's) and
// whether the columns are halved (checkerboard rendering): taken at the next
// frame's start in command order.
void drs_viewport_set_scale(float s, bool checkerboard = false);
void drs_viewport_frame_end();
float drs_viewport_scale();    // this frame's, down
float drs_viewport_scale_x();  // across: half the scale while checkerboarded
bool drs_viewport_checkerboard();  // this frame's columns halved
// Checkerboard rendering's columns this frame (0, 1: the picture's even or
// odd), moved on by its rebuild (host/upscale_pass.cpp), in command order.
int drs_viewport_cb_phase();
void drs_viewport_cb_next_phase();
// The state a draw takes its part and its columns' move from, as one number:
// a draw the list pool committed ahead of the command processor (render.cpp,
// host/gxvk_lists.h) with another is drawn again in order - else a frame
// after a change draws some of its draws at the last frame's size, its
// picture read at the new one: a frame or two of a shrunken, edged picture
// on screen (the flicker of a change).
std::uint64_t drs_viewport_key();
// What such a draw notes and is held to: this state without checkerboard
// rendering's phase (which turns every frame) - with it only for a draw moved
// onto this frame's columns (`shifted`: the camera's draws into the scene),
// the only draws it changes. Two draws' notes as one (a segment's), ~0 where
// they cannot hold together.
std::uint64_t drs_viewport_note_key(bool shifted);
// `dx` (a list draw's splice that can move its viewport): a draw moved onto
// the columns of the other phase holds too, moved across by *dx.
bool drs_viewport_note_holds(std::uint64_t noted, float* dx = nullptr);
std::uint64_t drs_viewport_note_merge(std::uint64_t a, std::uint64_t b);
bool drs_viewport_note_shifted(std::uint64_t noted);  // a note of a draw moved onto the columns
// And the parts' table entries such a draw went by (each image it samples, as
// it was; each target, as the draw leaves it): spliced only while every one
// stands - a draw ahead of the command order reads the table as the command
// order has it then, which the draws between may still change. Noted into
// t_drs_deps while it is set (the list pool's draw, render.cpp lists_commit).
// An image the table holds no entry for is read whole, as every texture of
// the game's own is: it is noted only as the table's additions so far
// (`absent`, the earliest), and holds while nothing was added since - not an
// entry each, which put a material's many textures past kMost (~55k list
// draws a window at the street's crowd in checkerboard, never spliced).
struct DrsDeps {
    static constexpr std::uint32_t kMost = 16;
    static constexpr std::uint64_t kNoAbsent = ~0ull;
    std::uint32_t n = 0;
    bool full = false;  // more than kMost: never spliced
    std::uint64_t absent = kNoAbsent;
    std::uint64_t base[kMost] = {};
    std::uint64_t bits[kMost] = {};
    void clear() {
        n = 0;
        full = false;
        absent = kNoAbsent;
    }
};
extern thread_local DrsDeps* t_drs_deps;
bool drs_viewport_deps_hold(const std::uint64_t* base, const std::uint64_t* bits, std::uint32_t n);
// Whether the table has had no image added since `absent` (DrsDeps::kNoAbsent: none noted).
bool drs_viewport_absent_holds(std::uint64_t absent);
inline bool drs_viewport_deps_hold(const DrsDeps& d) {
    return !d.full && drs_viewport_absent_holds(d.absent) && drs_viewport_deps_hold(d.base, d.bits, d.n);
}
// The scene's size (its targets'), and YEBIS's heap [lo, hi).
void drs_viewport_scene_size(std::uint32_t w, std::uint32_t h);
void drs_viewport_yebis_heap(std::uint64_t lo, std::uint64_t hi);
bool drs_viewport_scene_image(std::uint64_t base, std::uint32_t w, std::uint32_t h);
// An image the display buffer's last pass copies onto the screen - the HUD's
// and the menus' target, which at a Resolution the window's size is the
// scene's size too: the 2D, never drawn in part (from the next frame).
void drs_viewport_ui_image(std::uint64_t base);
// The part a scene image's picture is in, across and down (1: whole), and a
// write of it.
struct DrsPart {
    float x = 1.0f, y = 1.0f;
    bool whole() const { return x >= 1.0f && y >= 1.0f; }
};
DrsPart drs_viewport_part(std::uint64_t base);
void drs_viewport_wrote(std::uint64_t base, DrsPart part);
// A draw into these targets (null bases skipped): the scale its viewport
// takes - this frame's when every target is a scene image, else 1 - noted as
// the part each scene target now holds. A draw recorded ahead of the command
// processor (a run part's or the list pool's: `ahead`) notes nothing - the
// table is the command order's: the list pool's notes the part it leaves
// among its t_drs_deps (spliced only where the table holds it already), a run
// part's is told by `would_change` when the draw in order would change it (it
// is then drawn in order).
DrsPart drs_viewport_draw_scale(const std::uint64_t* bases, const std::uint32_t* ws, const std::uint32_t* hs, int n, bool ahead = false,
                                bool* would_change = nullptr);
std::string drs_viewport_report();

namespace gpu {
struct StageImages;
// StageParams::drs for a stage: 1 / the draw's scale (each way), and each image
// binding's part (a compute stage's storage binding of a scene image: this
// frame's, noted as written).
void drs_viewport_fill_params(gcn::StageParams& params, const gcn::TranslateResult& meta, const StageImages& images, DrsPart frag_scale,
                              bool compute);
}  // namespace gpu
