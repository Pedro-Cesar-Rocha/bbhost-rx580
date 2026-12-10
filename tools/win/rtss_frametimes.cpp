// Frame times of a running game as RivaTuner Statistics Server sees them: its
// hook in the game's present writes each frame's time to RTSS's shared memory
// (RTSSSharedMemoryV2), the same numbers its on-screen display and benchmark
// mode show - a real window's present-to-present times, compositor and all,
// where bbhost's own counters only see its side of the swapchain.
//
//   rtss_frametimes <exe name> <seconds> <out.csv> [from_s [to_s]]
//
// Waits (up to two minutes) for RTSS to list a running process of that name -
// with RTSS_NEW=1 one it did not list as this tool started, for a bench that
// starts the game after it (RTSS keeps an exited process's entry a while) - then
// for `seconds` writes one line a frame to out.csv - t_ms (when this tool
// read it, since its first read), the frame's time in microseconds as RTSS
// measured it, and the time between this tool's reads that found frames (on
// the last frame a read found; 0 on the others) - and at the end prints
// a summary of the frames from from_s to to_s seconds after the first (all of
// them by default): mean fps, the 1% and 0.1% lows (the fps of the 99th and
// 99.9th percentile frame time), the frame times' spread and the hitches -
// frames over twice the median, over 33.3 ms, over 50 ms and over 100 ms.
//
// RTSS must be running (it hooks the game when the game starts, so start RTSS
// first). Build: tools/win/build_rtss_frametimes.sh (the RTSS SDK's header).
#include <windows.h>
#include <mmsystem.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "RTSSSharedMemory.h"

namespace {

using AppEntry = RTSS_SHARED_MEMORY::RTSS_SHARED_MEMORY_APP_ENTRY;

double now_ms() {
    static LARGE_INTEGER f = [] {
        LARGE_INTEGER x;
        QueryPerformanceFrequency(&x);
        return x;
    }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return 1000.0 * static_cast<double>(c.QuadPart) / static_cast<double>(f.QuadPart);
}

std::string base_name(const char* path) {
    std::string s(path);
    const std::size_t at = s.find_last_of("\\/");
    if (at != std::string::npos) s = s.substr(at + 1);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool alive(DWORD pid) {
    HANDLE h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) return false;
    const bool running = WaitForSingleObject(h, 0) == WAIT_TIMEOUT;
    CloseHandle(h);
    return running;
}

// The app entry of process `pid`, or (pid 0) of a running process named
// `want` (lower case) that is not one of `old`; null if none. RTSS keeps a
// process's entry a while after it exits, and a bench's game starts while the
// last one's may still be listed: the capture follows the new one.
const AppEntry* find_app(const RTSS_SHARED_MEMORY* mem, const std::string& want, DWORD pid, const std::vector<DWORD>* old = nullptr) {
    if (mem->dwSignature != 'RTSS' || mem->dwVersion < 0x00020000) return nullptr;
    const auto* base = reinterpret_cast<const unsigned char*>(mem);
    for (DWORD i = 0; i < mem->dwAppArrSize; ++i) {
        const auto* e = reinterpret_cast<const AppEntry*>(base + mem->dwAppArrOffset + i * mem->dwAppEntrySize);
        if (!e->dwProcessID) continue;
        if (pid) {
            if (e->dwProcessID == pid) return e;
            continue;
        }
        if (base_name(e->szName) != want) continue;
        if (old && std::find(old->begin(), old->end(), e->dwProcessID) != old->end()) continue;
        if (alive(e->dwProcessID)) return e;
    }
    return nullptr;
}

// The processes named `want` RTSS lists now.
std::vector<DWORD> listed(const RTSS_SHARED_MEMORY* mem, const std::string& want) {
    std::vector<DWORD> pids;
    if (mem->dwSignature != 'RTSS' || mem->dwVersion < 0x00020000) return pids;
    const auto* base = reinterpret_cast<const unsigned char*>(mem);
    for (DWORD i = 0; i < mem->dwAppArrSize; ++i) {
        const auto* e = reinterpret_cast<const AppEntry*>(base + mem->dwAppArrOffset + i * mem->dwAppEntrySize);
        if (e->dwProcessID && base_name(e->szName) == want) pids.push_back(e->dwProcessID);
    }
    return pids;
}

struct Frame {
    double t_ms;       // when this tool saw it, from the first
    DWORD rtss_us;     // RTSS's frame time
    double seen_us;    // the time since the frame before, as this tool saw them
};

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const double at = p * static_cast<double>(v.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(at);
    const std::size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (at - static_cast<double>(lo));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: rtss_frametimes <exe name> <seconds> <out.csv> [from_s [to_s]]\n");
        return 2;
    }
    const std::string want = base_name(argv[1]);
    const double seconds = std::atof(argv[2]);
    const double from_s = argc > 4 ? std::atof(argv[4]) : 0.0;
    const double to_s = argc > 5 ? std::atof(argv[5]) : 1e9;
    timeBeginPeriod(1);

    // RTSS and the game: both may come up after this tool.
    HANDLE map = nullptr;
    const RTSS_SHARED_MEMORY* mem = nullptr;
    const AppEntry* app = nullptr;
    DWORD pid = 0;
    // RTSS_NEW=1: only a process that RTSS did not list as this tool started
    // (a bench starting the game after this tool); otherwise any running one.
    const bool want_new = std::getenv("RTSS_NEW") && std::getenv("RTSS_NEW")[0] == '1';
    std::vector<DWORD> old;
    bool old_taken = false;
    const double wait_until = now_ms() + 120000.0;
    while (now_ms() < wait_until) {
        if (!map) map = OpenFileMappingA(FILE_MAP_READ, FALSE, "RTSSSharedMemoryV2");
        if (map && !mem) mem = static_cast<const RTSS_SHARED_MEMORY*>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0));
        if (mem && want_new && !old_taken) {
            old = listed(mem, want);
            old_taken = true;
        }
        if (mem && (app = find_app(mem, want, 0, want_new ? &old : nullptr)) != nullptr && app->dwFrames) break;
        app = nullptr;
        Sleep(250);
    }
    if (!app) {
        std::fprintf(stderr, "rtss: %s\n", !map ? "RTSS is not running (no RTSSSharedMemoryV2)" : "RTSS never listed the process (is its hook on for it?)");
        return 1;
    }
    pid = app->dwProcessID;
    std::fprintf(stderr, "rtss: %s (pid %lu), shared memory v%lu.%lu\n", want.c_str(), static_cast<unsigned long>(pid),
                 static_cast<unsigned long>(mem->dwVersion >> 16), static_cast<unsigned long>(mem->dwVersion & 0xffff));
    if (std::getenv("RTSS_PROBE")) {  // which fields move each frame: every change for `seconds`
        const double until = now_ms() + seconds * 1000.0, t0 = now_ms();
        unsigned long long last[8] = {};
        while (now_ms() < until) {
            app = find_app(mem, want, pid);
            if (!app) break;
            const unsigned long long cur[8] = {app->dwFrameTime, app->dwFrames, app->dwTime1, app->dwStatFrameTimeBufPos,
                                               app->qwPresentStartTime, app->qwGpuRenderEndTime, app->dwStatFlags, app->dwStatFrameTimeCount};
            if (std::memcmp(cur, last, sizeof cur) != 0) {
                std::printf("%9.3f ft %llu frames %llu t1 %llu bufpos %llu present %llu gpuend %llu statflags %llu ftcount %llu\n", now_ms() - t0,
                            cur[0], cur[1], cur[2], cur[3], cur[4], cur[5], cur[6], cur[7]);
                std::memcpy(last, cur, sizeof cur);
            }
            Sleep(0);
        }
        return 0;
    }

    // Each frame steps dwStatFrameTimeCount and writes its time (microseconds)
    // to dwStatFrameTimeBuf[(count - 1) % 1024], a ring RTSS fills whether or
    // not its benchmark records: a poll every millisecond reads every frame,
    // however many came since the last. The newest one is taken once the ring's
    // position has caught up with the count (RTSS steps the count first).
    std::vector<Frame> frames;
    frames.reserve(static_cast<std::size_t>(seconds * 400));
    DWORD done = app->dwStatFrameTimeCount;
    double start = -1, last_seen = now_ms();
    std::size_t missed = 0;
    const double end_at = now_ms() + seconds * 1000.0;
    while (now_ms() < end_at) {
        Sleep(1);
        app = find_app(mem, want, pid);
        if (!app) break;  // the game exited
        DWORD count = app->dwStatFrameTimeCount;
        if (app->dwStatFrameTimeBufPos != count % 1024) --count;  // the newest not in the ring yet
        if (count == done || count - done > 0x7fffffffu) continue;
        if (count - done > 1000) {  // fell behind the ring
            missed += count - done - 1000;
            done = count - 1000;
        }
        const double t = now_ms();
        if (start < 0) start = t;
        for (DWORD k = done + 1; k <= count; ++k) {
            const DWORD ft = app->dwStatFrameTimeBuf[(k - 1) % 1024];
            frames.push_back({t - start, ft, k == count ? (t - last_seen) * 1000.0 : 0.0});
        }
        done = count;
        last_seen = t;
    }
    timeEndPeriod(1);

    if (FILE* f = std::fopen(argv[3], "w")) {
        std::fprintf(f, "t_ms,rtss_frame_us,seen_us\n");
        for (const Frame& fr : frames) std::fprintf(f, "%.3f,%lu,%.0f\n", fr.t_ms, static_cast<unsigned long>(fr.rtss_us), fr.seen_us);
        std::fclose(f);
    }

    std::vector<double> ms;
    for (std::size_t i = 1; i < frames.size(); ++i) {  // the first frame's time is from before the window
        const double t = frames[i].t_ms / 1000.0;
        if (t >= from_s && t <= to_s && frames[i].rtss_us) ms.push_back(frames[i].rtss_us / 1000.0);
    }
    if (ms.size() < 10) {
        std::printf("rtss: %zu frames in the window - too few for a summary\n", ms.size());
        return 1;
    }
    double sum = 0, sq = 0, worst = 0;
    for (double v : ms) {
        sum += v;
        sq += v * v;
        worst = std::max(worst, v);
    }
    const double mean = sum / static_cast<double>(ms.size());
    const double sd = std::sqrt(std::max(0.0, sq / static_cast<double>(ms.size()) - mean * mean));
    const double med = percentile(ms, 0.5), p99 = percentile(ms, 0.99), p999 = percentile(ms, 0.999);
    std::size_t over2x = 0, over33 = 0, over50 = 0, over100 = 0;
    double hitch_ms = 0;  // the time past the median that the hitches (over twice it) took
    for (double v : ms) {
        if (v > 2 * med) {
            ++over2x;
            hitch_ms += v - med;
        }
        over33 += v > 33.4;
        over50 += v > 50.0;
        over100 += v > 100.0;
    }
    // Frame-to-frame change: what the eye reads as uneven pacing even at a good mean.
    double jump = 0;
    for (std::size_t i = 1; i < ms.size(); ++i) jump += std::fabs(ms[i] - ms[i - 1]);
    jump /= static_cast<double>(ms.size() - 1);
    std::printf("rtss: %zu frames in %.1f s (from %.0f s): %.1f fps mean (median frame %.2f ms), 1%% low %.1f fps, 0.1%% low %.1f fps\n",
                ms.size(), sum / 1000.0, from_s, 1000.0 / mean, med, 1000.0 / p99, 1000.0 / p999);
    std::printf("rtss: frame time sd %.2f ms, mean change frame to frame %.2f ms, worst %.1f ms; hitches over 2x the median %zu (%.2f a second, "
                "%.0f ms lost), over 33 ms %zu, over 50 ms %zu, over 100 ms %zu; %zu frames lost behind RTSS's ring\n",
                sd, jump, worst, over2x, over2x / (sum / 1000.0), hitch_ms, over33, over50, over100, missed);
    return 0;
}
