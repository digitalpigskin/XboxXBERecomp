#include "app/last_game.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

#include <toml++/toml.hpp>

#include "app/app.h"
#include "core/log.h"
#include "gpu/backend.h"
#include "kernel/kernel.h"

namespace app {

namespace {

using Clock = std::chrono::steady_clock;

struct Second {
    float fps, gpu_ms;
};
std::mutex g_lock;  // the measurement, between the title's thread and the ones that write it
std::vector<Second> g_seconds;
LastGame g_setup;  // what those seconds ran with

std::mutex g_file_lock;

std::filesystem::path File() { return ExeDir() / "last-game.toml"; }

void Write(const LastGame& g) {
    const toml::table t{{"seconds", int64_t(g.seconds)},
                        {"dipped", int64_t(g.dipped)},
                        {"gpu_ms", double(g.gpu_ms)},
                        {"gpu_high_ms", double(g.gpu_high_ms)},
                        {"gpu_dip_ms", double(g.gpu_dip_ms)},
                        {"render_percent", int64_t(g.render_percent)},
                        {"msaa", int64_t(g.msaa)},
                        {"width", int64_t(g.width)},
                        {"height", int64_t(g.height)},
                        {"renderer", g.renderer},
                        {"slow_percent", int64_t(g.slow_percent)},
                        {"slow_msaa", int64_t(g.slow_msaa)},
                        {"declined", int64_t(g.declined)}};
    const std::filesystem::path file = File();
    std::filesystem::path part = file;
    part += ".part";
    {
        std::ofstream f(part);
        f << t << "\n";
        if (!f) return;
    }
    std::error_code ec;
    std::filesystem::rename(part, file, ec);  // whole or not at all
    if (ec) LOGW("last game: not written: %s", ec.message().c_str());
}

LastGame Read() {
    LastGame g;
    toml::table t;
    std::ifstream f(File(), std::ios::binary);  // toml++ takes a file name as a narrow string
    if (!f) return g;
    try {
        t = toml::parse(f);
    } catch (...) {
        return g;
    }
    g.seconds = t["seconds"].value_or(0u);
    g.dipped = t["dipped"].value_or(0u);
    g.gpu_ms = t["gpu_ms"].value_or(0.0f);
    g.gpu_high_ms = t["gpu_high_ms"].value_or(0.0f);
    g.gpu_dip_ms = t["gpu_dip_ms"].value_or(0.0f);
    g.render_percent = t["render_percent"].value_or(100u);
    g.msaa = t["msaa"].value_or(0u);
    g.width = t["width"].value_or(0u);
    g.height = t["height"].value_or(0u);
    g.renderer = t["renderer"].value_or(std::string());
    g.slow_percent = t["slow_percent"].value_or(0u);
    g.slow_msaa = t["slow_msaa"].value_or(0u);
    g.declined = t["declined"].value_or(0);
    return g;
}

float At(std::vector<float>& v, double share) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, size_t(double(v.size()) * share))];
}

LastGame Summary() {
    std::lock_guard lock(g_lock);
    LastGame g = g_setup;
    std::vector<float> all, dips;
    for (const Second& s : g_seconds) {
        if (s.gpu_ms > 0) all.push_back(s.gpu_ms);
        if (s.fps >= kSteadyFps) continue;
        g.dipped++;
        if (s.gpu_ms > 0) dips.push_back(s.gpu_ms);
    }
    g.seconds = uint32_t(g_seconds.size());
    g.gpu_ms = At(all, 0.5), g.gpu_high_ms = At(all, 0.95), g.gpu_dip_ms = At(dips, 0.5);
    return g;
}

LastGame Setup(uint32_t msaa, std::string renderer) {
    const Settings& s = Get();
    const Mode out = OutputPixels();
    LastGame g;
    g.render_percent = s.render_percent, g.msaa = msaa, g.width = out.width, g.height = out.height;
    g.renderer = std::move(renderer);
    return g;
}

// the window being measured, the title's thread only
bool g_open = false;
Clock::time_point g_from;
uint32_t g_frames = 0;
uint64_t g_gpu_from = 0;

}  // namespace

void NoteFrameBreak() { g_open = false; }

void NoteFrame() {
    if (!kGame.in_play || Instance() > 1) return;
    static const uint32_t msaa = Get().msaa;  // read at the renderer's start: a later change waits for the next one
    const Settings& s = Get();
    // only play at full speed with every frame shown says how the settings fit; temporal upscaling has its own cost
    if (!kGame.in_play() || s.frame_lock != 60 || s.fps_cap != 60 || s.temporal_upscaling || kernel::TimeScale() != 1.0) {
        g_open = false;
        return;
    }
    const Clock::time_point now = Clock::now();
    const uint64_t gpu = gpu::g_gpu_busy_ns.load(std::memory_order_relaxed);
    if (!g_open) {
        g_open = true, g_from = now, g_frames = 0, g_gpu_from = gpu;
        return;
    }
    g_frames++;
    const double sec = std::chrono::duration<double>(now - g_from).count();
    if (sec < 1) return;
    const LastGame setup = Setup(msaa, RendererName(ActiveRenderer()));
    size_t n = 0;
    {
        std::lock_guard lock(g_lock);
        // changed from the in-game panel (or the window resized): the seconds before say nothing of these settings
        if (!SameSetup(setup, g_setup) || setup.render_percent != g_setup.render_percent) g_seconds.clear();
        g_setup = setup;
        g_seconds.push_back({float(g_frames / sec), float(double(gpu - g_gpu_from) / 1e6 / g_frames)});
        n = g_seconds.size();
    }
    g_from = now, g_frames = 0, g_gpu_from = gpu;
    // a crash or a power cut keeps all but the last minute; written off this thread, so no frame waits for the disk
    if (n >= kLastGameMinSeconds && n % 60 == 0) std::thread(SaveLastGame).detach();
}

void SaveLastGame() {
    LastGame g = Summary();
    if (g.seconds < kLastGameMinSeconds) return;
    std::lock_guard lock(g_file_lock);
    const LastGame before = Read();
    if (SameSetup(before, g)) {
        g.slow_percent = before.slow_percent, g.slow_msaa = before.slow_msaa;
        if (before.render_percent == g.render_percent && before.msaa == g.msaa) g.declined = before.declined;
    }
    if (TooSlow(g)) g.slow_percent = g.render_percent, g.slow_msaa = g.msaa;
    Write(g);
    LOGR("last game: %u s in play, %u below %.0f fps; GPU %.1f ms a frame, 95th percentile %.1f, in the dips %.1f "
         "(%ux%u, scale %u%%, msaa %u, %s)", g.seconds, g.dipped, kSteadyFps, g.gpu_ms, g.gpu_high_ms, g.gpu_dip_ms,
         g.width, g.height, g.render_percent, g.msaa, g.renderer.c_str());
}

LastGame ReadLastGame() {
    std::lock_guard lock(g_file_lock);
    return Read();
}

LastGame CurrentSetup() { return Setup(Get().msaa, Get().renderer); }

void DeclineLastGame(int dir) {
    std::lock_guard lock(g_file_lock);
    LastGame g = Read();
    if (!g.seconds) return;
    g.declined = dir;
    Write(g);
}

}  // namespace app
