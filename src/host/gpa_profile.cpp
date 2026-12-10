// BBHOST_GPA (a measurement): AMD's GPU Performance API 3.17 - the last
// release that still knows GFX8 (Polaris) - reading the hardware's counters
// around each render pass that BBHOST_GPU_PROFILE=3 times. The DLL is not
// ours and not shipped: BBHOST_GPA_DLL names it (GPUPerfAPIVK-x64.dll from
// GPUOpen's GPUPerfAPI-3.17.0.19.zip). The device is made with the two
// extensions the API needs (VK_AMD_gpa_interface, VK_AMD_shader_core_properties).
//
// BBHOST_GPA="Counter,Counter;Counter,..." - groups separated by ';', each a
// session of its own over one frame (a group must fit in one pass of the
// hardware: one whose counters need more is logged and skipped). The first
// session starts BBHOST_GPA_FLIP flips into the world (default 1000), each next one ten
// flips after the last one's results. Each sample is one render pass of that
// run of BBHOST_GPA_PASSES passes (400, about three frames), in order; the results go to build/gpa-<group>.csv (index, the pass's
// profile name, one column a counter) and a summary line in the log.
// BBHOST_GPA_ONLY=<text>: one pass alone, the first of each frame whose name
// holds the text; a group may then need several of the hardware's passes, one
// frame each (the frames alike), summed into one row.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "hle/modules.h"
#include "log.h"

namespace gpu {

namespace {

using GpaStatus = int;
using GpaContextId = void*;
using GpaSessionId = void*;
using GpaCommandListId = void*;
struct GpaVkContextOpenInfo {
    VkInstance instance;
    VkPhysicalDevice physical_device;
    VkDevice device;
};
constexpr int kGpaStatusOk = 0;
constexpr int kGpaCommandListPrimary = 1;
constexpr int kGpaSessionSampleTypeDiscreteCounter = 0;
constexpr int kGpaDataTypeFloat64 = 0;
constexpr unsigned kGpaOpenContextClockModeNoneBit = 0x0008;
constexpr unsigned kGpaOpenContextEnableHardwareCountersBit = 0x0080;

struct Api {
    GpaStatus (*Initialize)(unsigned);
    GpaStatus (*OpenContext)(void*, unsigned, GpaContextId*);
    GpaStatus (*RegisterLoggingCallback)(int, void (*)(int, const char*));
    GpaStatus (*CreateSession)(GpaContextId, int, GpaSessionId*);
    GpaStatus (*DeleteSession)(GpaSessionId);
    GpaStatus (*BeginSession)(GpaSessionId);
    GpaStatus (*EndSession)(GpaSessionId);
    GpaStatus (*EnableCounterByName)(GpaSessionId, const char*);
    GpaStatus (*GetPassCount)(GpaSessionId, std::uint32_t*);
    GpaStatus (*GetNumEnabledCounters)(GpaSessionId, std::uint32_t*);
    GpaStatus (*GetEnabledIndex)(GpaSessionId, std::uint32_t, std::uint32_t*);
    GpaStatus (*GetCounterName)(GpaContextId, std::uint32_t, const char**);
    GpaStatus (*GetCounterDataType)(GpaContextId, std::uint32_t, int*);
    GpaStatus (*BeginCommandList)(GpaSessionId, std::uint32_t, void*, int, GpaCommandListId*);
    GpaStatus (*EndCommandList)(GpaCommandListId);
    GpaStatus (*BeginSample)(std::uint32_t, GpaCommandListId);
    GpaStatus (*EndSample)(GpaCommandListId);
    GpaStatus (*IsSessionComplete)(GpaSessionId);
    GpaStatus (*GetSampleResultSize)(GpaSessionId, std::uint32_t, std::size_t*);
    GpaStatus (*GetSampleResult)(GpaSessionId, std::uint32_t, std::size_t, void*);
    const char* (*GetStatusAsStr)(GpaStatus);
};

enum State { kOff, kIdle, kRecording, kEnding, kWaiting };

struct Gpa {
    Api api{};
    GpaContextId ctx = nullptr;
    GpaSessionId session = nullptr;
    State state = kOff;
    std::vector<std::vector<std::string>> groups;
    std::size_t group = 0;
    std::uint64_t next_flip = 3500, frame_flip = 0;
    std::size_t max_passes = 400;
    std::uint64_t after = 1000;
    bool world = false;
    std::unordered_map<VkCommandBuffer, GpaCommandListId> lists;
    std::unordered_map<VkCommandBuffer, std::uint32_t> list_pass;
    // BBHOST_GPA_ONLY: the one pass sampled, the first a frame whose name holds
    // this; a group may then take several of the hardware's passes, one frame each.
    std::string only;
    std::uint32_t npasses = 1, cur_pass = 0;
    std::uint64_t last_flip = ~0ull;
    GpaCommandListId open_sample = nullptr;
    std::vector<std::string> names;
};
Gpa g_gpa;

const char* status_str(GpaStatus s) { return g_gpa.api.GetStatusAsStr ? g_gpa.api.GetStatusAsStr(s) : "?"; }

void on_log(int type, const char* msg) { host_log("gpa: [%d] %s", type, msg); }

std::vector<std::vector<std::string>> parse_groups(const char* e) {
    std::vector<std::vector<std::string>> out(1);
    std::string cur;
    for (const char* c = e;; ++c) {
        if (*c == ',' || *c == ';' || !*c) {
            if (!cur.empty()) out.back().push_back(cur);
            cur.clear();
            if (*c == ';' && !out.back().empty()) out.emplace_back();
            if (!*c) break;
        } else if (*c != ' ') {
            cur += *c;
        }
    }
    if (out.back().empty()) out.pop_back();
    return out;
}

void finish_group() {
    if (g_gpa.session) g_gpa.api.DeleteSession(g_gpa.session);
    g_gpa.session = nullptr;
    g_gpa.lists.clear();
    g_gpa.list_pass.clear();
    g_gpa.cur_pass = 0;
    g_gpa.last_flip = ~0ull;
    g_gpa.open_sample = nullptr;
    g_gpa.names.clear();
    ++g_gpa.group;
    g_gpa.next_flip = hle_video_flip_count() + 10;
    g_gpa.state = g_gpa.group < g_gpa.groups.size() ? kIdle : kOff;
    if (g_gpa.state == kOff) host_log("gpa: every group read");
}

bool start_session() {
    Api& a = g_gpa.api;
    const std::vector<std::string>& want = g_gpa.groups[g_gpa.group];
    GpaStatus s = a.CreateSession(g_gpa.ctx, kGpaSessionSampleTypeDiscreteCounter, &g_gpa.session);
    if (s != kGpaStatusOk) {
        host_log("gpa: GpaCreateSession: %s", status_str(s));
        g_gpa.session = nullptr;
        return false;
    }
    for (const std::string& n : want) {
        if ((s = a.EnableCounterByName(g_gpa.session, n.c_str())) != kGpaStatusOk) host_log("gpa: counter %s: %s", n.c_str(), status_str(s));
    }
    std::uint32_t passes = 0;
    a.GetPassCount(g_gpa.session, &passes);
    g_gpa.npasses = passes;
    if (passes != 1 && g_gpa.only.empty()) {
        host_log("gpa: group %zu needs %u passes (one frame gives one); skipped", g_gpa.group, passes);
        return false;
    }
    if ((s = a.BeginSession(g_gpa.session)) != kGpaStatusOk) {
        host_log("gpa: GpaBeginSession: %s", status_str(s));
        return false;
    }
    return true;
}

void read_results() {
    Api& a = g_gpa.api;
    std::uint32_t n = 0;
    a.GetNumEnabledCounters(g_gpa.session, &n);
    std::vector<std::string> cname(n);
    std::vector<int> ctype(n);
    for (std::uint32_t k = 0; k < n; ++k) {
        std::uint32_t idx = 0;
        const char* nm = "?";
        a.GetEnabledIndex(g_gpa.session, k, &idx);
        a.GetCounterName(g_gpa.ctx, idx, &nm);
        a.GetCounterDataType(g_gpa.ctx, idx, &ctype[k]);
        cname[k] = nm;
    }
    char path[64];
    std::snprintf(path, sizeof path, "build/gpa-%zu.csv", g_gpa.group);
    FILE* f = std::fopen(path, "w");
    if (f) {
        std::fprintf(f, "index,pass");
        for (const std::string& c : cname) std::fprintf(f, ",%s", c.c_str());
        std::fprintf(f, "\n");
    }
    std::vector<double> total(n, 0.0);
    std::uint32_t read = 0;
    for (std::uint32_t i = 0; i < g_gpa.names.size(); ++i) {
        std::size_t size = 0;
        if (a.GetSampleResultSize(g_gpa.session, i, &size) != kGpaStatusOk || size < n * 8) continue;
        std::vector<std::uint64_t> raw(size / 8);
        if (a.GetSampleResult(g_gpa.session, i, size, raw.data()) != kGpaStatusOk) continue;
        ++read;
        if (f) std::fprintf(f, "%u,%s", i, g_gpa.names[i].c_str());
        for (std::uint32_t k = 0; k < n; ++k) {
            double v;
            if (ctype[k] == kGpaDataTypeFloat64) std::memcpy(&v, &raw[k], 8);
            else v = static_cast<double>(raw[k]);
            total[k] += v;
            if (f) std::fprintf(f, ",%.6g", v);
        }
        if (f) std::fprintf(f, "\n");
    }
    if (f) std::fclose(f);
    std::string sum;
    for (std::uint32_t k = 0; k < n; ++k) {
        char b[96];
        std::snprintf(b, sizeof b, " %s=%.6g", cname[k].c_str(), total[k]);
        sum += b;
    }
    host_log("gpa: group %zu, flip %llu: %u of %zu passes read into %s; sums:%s", g_gpa.group, static_cast<unsigned long long>(g_gpa.frame_flip), read,
             g_gpa.names.size(), path, sum.c_str());
}

}  // namespace

bool gpa_wanted() {
    static const bool on = std::getenv("BBHOST_GPA") != nullptr;
    return on;
}

void gpa_device_extensions(std::vector<const char*>& dext) {
    if (!gpa_wanted()) return;
    dext.push_back("VK_AMD_gpa_interface");
    dext.push_back("VK_AMD_shader_core_properties");
}

void gpa_device_created(VkInstance instance, VkPhysicalDevice phys, VkDevice device) {
    if (!gpa_wanted()) return;
    const char* dll = std::getenv("BBHOST_GPA_DLL");
    if (!dll) dll = "E:/bbhost-deps/gpa317/pkg/3_17/Bin/x64/GPUPerfAPIVK-x64.dll";
    HMODULE m = LoadLibraryA(dll);
    if (!m) {
        host_log("gpa: %s not loaded (error %lu)", dll, GetLastError());
        return;
    }
    Api& a = g_gpa.api;
    bool ok = true;
    const auto get = [&](auto& fn, const char* name) {
        fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(reinterpret_cast<void*>(GetProcAddress(m, name)));
        if (!fn) {
            host_log("gpa: %s missing", name);
            ok = false;
        }
    };
    get(a.Initialize, "GpaInitialize");
    get(a.OpenContext, "GpaOpenContext");
    get(a.RegisterLoggingCallback, "GpaRegisterLoggingCallback");
    get(a.CreateSession, "GpaCreateSession");
    get(a.DeleteSession, "GpaDeleteSession");
    get(a.BeginSession, "GpaBeginSession");
    get(a.EndSession, "GpaEndSession");
    get(a.EnableCounterByName, "GpaEnableCounterByName");
    get(a.GetPassCount, "GpaGetPassCount");
    get(a.GetNumEnabledCounters, "GpaGetNumEnabledCounters");
    get(a.GetEnabledIndex, "GpaGetEnabledIndex");
    get(a.GetCounterName, "GpaGetCounterName");
    get(a.GetCounterDataType, "GpaGetCounterDataType");
    get(a.BeginCommandList, "GpaBeginCommandList");
    get(a.EndCommandList, "GpaEndCommandList");
    get(a.BeginSample, "GpaBeginSample");
    get(a.EndSample, "GpaEndSample");
    get(a.IsSessionComplete, "GpaIsSessionComplete");
    get(a.GetSampleResultSize, "GpaGetSampleResultSize");
    get(a.GetSampleResult, "GpaGetSampleResult");
    get(a.GetStatusAsStr, "GpaGetStatusAsStr");
    if (!ok) return;
    a.RegisterLoggingCallback(1 | 2, on_log);  // errors and messages
    GpaStatus s = a.Initialize(0);
    if (s != kGpaStatusOk) {
        host_log("gpa: GpaInitialize: %s", status_str(s));
        return;
    }
    GpaVkContextOpenInfo info{instance, phys, device};
    // Clocks left as the driver runs them (the game's own), the hardware counters exposed.
    s = a.OpenContext(&info, kGpaOpenContextClockModeNoneBit | kGpaOpenContextEnableHardwareCountersBit, &g_gpa.ctx);
    if (s != kGpaStatusOk) {
        host_log("gpa: GpaOpenContext: %s", status_str(s));
        return;
    }
    g_gpa.groups = parse_groups(std::getenv("BBHOST_GPA"));
    if (const char* f = std::getenv("BBHOST_GPA_FLIP")) g_gpa.after = std::strtoull(f, nullptr, 10);
    if (const char* f = std::getenv("BBHOST_GPA_PASSES")) g_gpa.max_passes = std::max<std::size_t>(1, std::strtoull(f, nullptr, 10));
    if (const char* o = std::getenv("BBHOST_GPA_ONLY")) g_gpa.only = o;
    g_gpa.state = g_gpa.groups.empty() ? kOff : kIdle;
    host_log("gpa: context open, %zu groups, the first %llu flips into the world", g_gpa.groups.size(), static_cast<unsigned long long>(g_gpa.after));
}

bool gpa_active() { return g_gpa.state != kOff; }

// The first in-game frame (engine/loading.cpp): the first session starts
// BBHOST_GPA_FLIP flips later (default 1000), the title's flips not counted.
void gpa_world_reached() {
    if (g_gpa.state == kOff) return;
    g_gpa.next_flip = hle_video_flip_count() + g_gpa.after;
    g_gpa.world = true;
    host_log("gpa: the world reached; the first session at flip %llu", static_cast<unsigned long long>(g_gpa.next_flip));
}

// A render pass's samples (profile_begin_locked / profile_end_locked), on the
// command buffer recording now.
void gpa_pass_begin(VkCommandBuffer cmd, const std::string* name) {
    if (g_gpa.state == kOff) return;
    const std::uint64_t flip = hle_video_flip_count();
    Api& a = g_gpa.api;
    if (g_gpa.state == kWaiting) {
        const GpaStatus s = a.IsSessionComplete(g_gpa.session);
        if (s == kGpaStatusOk) {
            read_results();
            finish_group();
        }
        return;
    }
    if (g_gpa.state == kIdle) {
        if (!g_gpa.world || flip < g_gpa.next_flip) return;
        if (!start_session()) {
            finish_group();
            return;
        }
        g_gpa.state = kRecording;
        g_gpa.frame_flip = flip;
    }
    // The flip count moves ahead of the passes recorded for it: a session takes
    // a run of BBHOST_GPA_PASSES passes (default 400, about three frames).
    const bool only = !g_gpa.only.empty();
    if (!only && g_gpa.state == kRecording && g_gpa.names.size() >= g_gpa.max_passes) g_gpa.state = kEnding;
    if (g_gpa.state != kRecording) return;
    if (only) {
        if (!name || name->find(g_gpa.only) == std::string::npos || flip == g_gpa.last_flip || g_gpa.cur_pass >= g_gpa.npasses) return;
        if (auto it = g_gpa.list_pass.find(cmd); it != g_gpa.list_pass.end() && it->second != g_gpa.cur_pass) return;
    }
    GpaCommandListId& cl = g_gpa.lists[cmd];
    if (!cl) {
        const std::uint32_t pass = only ? g_gpa.cur_pass : 0;
        const GpaStatus s = a.BeginCommandList(g_gpa.session, pass, cmd, kGpaCommandListPrimary, &cl);
        if (s != kGpaStatusOk) {
            host_log("gpa: GpaBeginCommandList: %s", status_str(s));
            g_gpa.lists.erase(cmd);
            return;
        }
        g_gpa.list_pass[cmd] = pass;
    }
    const std::uint32_t id = only ? 0 : static_cast<std::uint32_t>(g_gpa.names.size());
    if (a.BeginSample(id, cl) != kGpaStatusOk) return;
    if (!only || g_gpa.names.empty()) g_gpa.names.push_back(name ? *name : std::string("?"));
    if (only) g_gpa.last_flip = flip;
    g_gpa.open_sample = cl;
}

void gpa_pass_end() {
    if (!g_gpa.open_sample) return;
    g_gpa.api.EndSample(g_gpa.open_sample);
    g_gpa.open_sample = nullptr;
    if (!g_gpa.only.empty() && ++g_gpa.cur_pass >= g_gpa.npasses) g_gpa.state = kEnding;
}

// Before the submission ends `cmd` (submit_locked): its command list ends, and
// once the sampled frame is over and every list of it ended, the session.
void gpa_cmd_ending(VkCommandBuffer cmd) {
    if (g_gpa.state != kRecording && g_gpa.state != kEnding) return;
    gpa_pass_end();
    if (auto it = g_gpa.lists.find(cmd); it != g_gpa.lists.end()) {
        if (it->second) g_gpa.api.EndCommandList(it->second);
        g_gpa.lists.erase(it);
        g_gpa.list_pass.erase(cmd);
    }
    if (g_gpa.only.empty() && g_gpa.state == kRecording && g_gpa.names.size() >= g_gpa.max_passes) g_gpa.state = kEnding;
    if (g_gpa.state == kEnding && g_gpa.lists.empty()) {
        const GpaStatus s = g_gpa.api.EndSession(g_gpa.session);
        if (s != kGpaStatusOk) {
            host_log("gpa: GpaEndSession: %s", status_str(s));
            finish_group();
            return;
        }
        g_gpa.state = kWaiting;
    }
}

}  // namespace gpu
