// XBE_SPLIT_IMAGE: the game module, the recompiled code, built from the player's own xbe on first start with
// the compiler and module-kit/ shipped beside the executable (cmake add_xbe_split_image), then loaded
// (cpu/x86_module.h). The executable itself holds none of the game's code.
#ifdef X86_SPLIT_HOST
#include <SDL3/SDL.h>

#include <imgui.h>

#include "app/imgui_frame.h"
#include <backends/imgui_impl_sdl3.h>
#include <backends/imgui_impl_sdlrenderer3.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "app/app.h"
#include "core/log.h"
#include "cpu/x86_module.h"
#include "menu/menu.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <spawn.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace app {
namespace {
namespace fs = std::filesystem;

#if defined(_WIN32)
constexpr const char* kModuleFile = "game.dll";
#else
constexpr const char* kModuleFile = "game.so";
#endif

std::string ReadText(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::vector<std::string> Lines(const std::string& text) {
    std::vector<std::string> out;
    std::stringstream ss(text);
    for (std::string l; std::getline(ss, l);) {
        while (!l.empty() && (l.back() == '\r' || l.back() == ' ')) l.pop_back();
        out.push_back(l);
    }
    return out;
}

std::vector<std::string> Words(const std::string& text) {
    std::vector<std::string> out;
    std::stringstream ss(text);
    for (std::string w; ss >> w;) out.push_back(w);
    return out;
}

// one command, its output (stdout and stderr) to a file
struct Job {
    std::vector<std::string> argv;
    fs::path log;
};

#if defined(_WIN32)
std::wstring Quote(const std::string& a) {
    std::wstring w = PathFromUtf8(a).wstring();
    if (!w.empty() && w.find_first_of(L" \t\"") == std::wstring::npos) return w;
    std::wstring q = L"\"";
    size_t bs = 0;
    for (wchar_t c : w) {
        if (c == L'\\') { bs++; continue; }
        if (c == L'"') q.append(bs * 2 + 1, L'\\');
        else q.append(bs, L'\\');
        bs = 0;
        q += c;
    }
    q.append(bs * 2, L'\\');
    return q + L"\"";
}

struct Running {
    HANDLE process;
    size_t job;
};

bool Start(const Job& j, Running& r) {
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE out = CreateFileW(j.log.wstring().c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS,
                             FILE_ATTRIBUTE_NORMAL, nullptr);
    if (out == INVALID_HANDLE_VALUE) return false;
    std::wstring cmd;
    for (auto& a : j.argv) cmd += (cmd.empty() ? L"" : L" ") + Quote(a);
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = out;
    si.hStdError = out;
    PROCESS_INFORMATION pi{};
    BOOL ok = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS,
                             nullptr, nullptr, &si, &pi);
    CloseHandle(out);
    if (!ok) return false;
    CloseHandle(pi.hThread);
    r.process = pi.hProcess;
    return true;
}

std::atomic<bool> g_cancel{false};  // the window was closed: stop the build

// waits for one of the running jobs, in steps so that a cancel is seen; its index in running and whether it
// succeeded, or running.size() once cancelled (every job stopped)
size_t WaitAny(std::vector<Running>& running, bool& ok) {
    std::vector<HANDLE> hs;
    for (auto& r : running) hs.push_back(r.process);
    for (;;) {
        DWORD w = WaitForMultipleObjects(DWORD(hs.size()), hs.data(), FALSE, 100);
        if (w == WAIT_TIMEOUT) {
            if (!g_cancel) continue;
            for (auto& r : running) {
                TerminateProcess(r.process, 1);
                WaitForSingleObject(r.process, INFINITE);
                CloseHandle(r.process);
            }
            return running.size();
        }
        size_t i = w - WAIT_OBJECT_0;
        DWORD code = 1;
        GetExitCodeProcess(running[i].process, &code);
        CloseHandle(running[i].process);
        ok = code == 0;
        return i;
    }
}
#else
struct Running {
    pid_t pid;
    size_t job;
};

bool Start(const Job& j, Running& r) {
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 1, j.log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    posix_spawn_file_actions_adddup2(&fa, 1, 2);
    std::vector<char*> argv;
    for (auto& a : j.argv) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    int rc = posix_spawnp(&r.pid, argv[0], &fa, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    return rc == 0;
}

std::atomic<bool> g_cancel{false};  // the window was closed: stop the build

size_t WaitAny(std::vector<Running>& running, bool& ok) {
    for (;;) {
        for (size_t i = 0; i < running.size(); i++) {
            int status = 0;
            if (waitpid(running[i].pid, &status, WNOHANG) == running[i].pid) {
                ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
                return i;
            }
        }
        if (g_cancel) {
            for (auto& r : running) kill(r.pid, SIGTERM);
            for (auto& r : running) waitpid(r.pid, nullptr, 0);
            return running.size();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}
#endif

// memory the system can still give, in MB (0: unknown)
uint64_t AvailableMB() {
#if defined(_WIN32)
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    return GlobalMemoryStatusEx(&m) ? m.ullAvailPhys >> 20 : 0;
#else
    std::ifstream f("/proc/meminfo");
    for (std::string key; f >> key;) {
        uint64_t kb = 0;
        f >> kb;
        if (key == "MemAvailable:") return kb >> 10;
        f.ignore(256, '\n');
    }
    return 0;
#endif
}
// a compile of one generated source peaks near 300 MB; this much free is kept per job started, so a machine
// short of memory builds with fewer jobs rather than running out
constexpr uint64_t kJobMB = 768;

// the build's state, written by its thread and read by the window's
std::atomic<float> g_fraction{0};
std::atomic<const char*> g_stage{""};

// runs the jobs, `parallel` at a time; false at the first failure (the rest finish first, failed its index) or a
// cancel. Each finished job moves the fraction from `from` towards `to`.
bool RunJobs(const std::vector<Job>& jobs, unsigned parallel, size_t& failed, float from, float to) {
    std::vector<Running> running;
    size_t next = 0, done = 0;
    bool ok_all = true;
    failed = jobs.size();
    while (done < jobs.size()) {
        while (ok_all && !g_cancel && next < jobs.size() && running.size() < parallel) {
            // beyond the first job, only with memory to spare (a job just started has not taken its share yet)
            if (!running.empty()) {
                uint64_t mb = AvailableMB();
                if (mb && mb < kJobMB) break;
            }
            Running r{};
            r.job = next;
            if (!Start(jobs[next], r)) {
                failed = next;
                ok_all = false;
                break;
            }
            running.push_back(r);
            next++;
        }
        if (running.empty()) break;
        bool ok = false;
        size_t i = WaitAny(running, ok);
        if (i == running.size()) return false;  // cancelled
        if (!ok && ok_all) {
            failed = running[i].job;
            ok_all = false;
        }
        running.erase(running.begin() + i);
        done++;
        g_fraction = from + (to - from) * float(done) / float(jobs.size());
        if (!ok_all && running.empty()) break;
    }
    return ok_all && !g_cancel;
}

struct Outcome {
    bool ok = false;
    std::string error;  // for the player, "" when cancelled
    fs::path log;       // the failed step's output
};

Outcome Failed(const std::string& what, const fs::path& log = {}) { return {false, what, log}; }

// recompiles the xbe and builds the module at `module` (in dir). A build stopped part way (the window closed, the
// machine shut down) carries on where it stopped at the next start: dir is named after the xbe and the kit, so what
// it holds was made from the same inputs. The recompiler's output counts once its stamp is written, an object once
// it exists (clang writes it under another name and renames it when done).
Outcome Build(std::vector<uint8_t> xbe, fs::path kit, fs::path dir, fs::path module, std::string cxx,
              std::vector<std::string> target_flags, std::vector<std::string> link_flags) {
    std::error_code ec;
    const fs::path work = dir / "build", gen = work / "gen", obj = work / "obj", logs = work / "logs";
    const fs::path recompiled = gen / "recompiled.stamp";
    for (auto& d : {gen, obj, logs}) fs::create_directories(d, ec);
    if (ec) return Failed("cannot write to " + Utf8(dir));
    {
        std::ofstream x(work / "default.xbe", std::ios::binary);
        x.write(reinterpret_cast<const char*>(xbe.data()), std::streamsize(xbe.size()));
        if (!x) return Failed("cannot write to " + Utf8(work));
    }

#if defined(_WIN32)
    const std::string recomp = Utf8(kit / "xbe_recomp.exe");
#else
    const std::string recomp = Utf8(kit / "xbe_recomp");
#endif
    // the share of the time each step takes, measured on Linux: recompiling 2 s of 58, linking about 1 s
    constexpr float kRecompiled = 0.04f, kCompiled = 0.98f;
    size_t failed = 0;
    g_stage = "Reading the game's code";
    std::vector<Job> step = {{{recomp, Utf8(kit / "config" / "game.toml"), Utf8(work / "default.xbe"), Utf8(gen),
                               "--xdk", Utf8(kit / "xdk"), "--host-funcs", Utf8(kit / "host_funcs.txt")},
                              logs / "recompile.log"}};
    if (!fs::exists(recompiled, ec)) {
        if (!RunJobs(step, 1, failed, 0, kRecompiled))
            return g_cancel ? Outcome{} : Failed("the recompiler failed", step[0].log);
        std::ofstream(recompiled) << "done\n";
    }

    std::vector<fs::path> sources;
    for (auto& e : fs::directory_iterator(gen, ec))
        if (e.path().extension() == ".cpp") sources.push_back(e.path());
    std::sort(sources.begin(), sources.end());
    sources.push_back(kit / "module" / "x86_module_main.cpp");

    // the flags the in-executable build gives the generated code (cmake add_xbe_image), without the C++ library:
    // every source of the module sees only runtime/cpu
    std::vector<std::string> flags = {cxx, "-std=gnu++20"};
    flags.insert(flags.end(), target_flags.begin(), target_flags.end());
    for (const char* f : {"-O2", "-fno-strict-aliasing", "-nostdinc", "-nostdinc++", "-fno-stack-protector",
                          "-DX86_FREESTANDING", "-w"})
        flags.push_back(f);
#if defined(_WIN32)
    for (const char* f : {"--target=x86_64-pc-windows-msvc", "-fms-extensions", "-fexceptions", "-fcxx-exceptions",
                          "-fms-omit-default-lib"})
        flags.push_back(f);
#else
    for (const char* f : {"-fPIC", "-fvisibility=hidden"}) flags.push_back(f);
#endif
    flags.push_back("-I" + Utf8(gen));
    flags.push_back("-I" + Utf8(kit / "runtime"));
    // a compile stopped by force (Windows ends it without notice) leaves clang's temporary output behind
    for (auto& e : fs::directory_iterator(obj, ec))
        if (e.path().extension() == ".tmp") fs::remove(e.path(), ec);
    std::vector<Job> compile;
    std::vector<std::string> objects;
    for (auto& src : sources) {
        const fs::path o = obj / (src.stem().string() + ".o");
        objects.push_back(Utf8(o));
        if (fs::exists(o, ec) && fs::file_size(o, ec) > 0) continue;  // built before the last start stopped
        Job j{flags, logs / (src.stem().string() + ".log")};
        j.argv.insert(j.argv.end(), {"-c", Utf8(src), "-o", Utf8(o)});
        compile.push_back(j);
    }
    const size_t kept = sources.size() - compile.size();
    if (kept) LOGR("game module: carrying on, %zu of %zu sources already built", kept, sources.size());
    const float from = kRecompiled + (kCompiled - kRecompiled) * float(kept) / float(sources.size());
    g_fraction = from;
    unsigned threads = (std::max)(1u, std::thread::hardware_concurrency());
    if (uint64_t mb = AvailableMB()) threads = unsigned((std::min)(uint64_t(threads), (std::max)(uint64_t(1), mb / kJobMB)));
    LOGR("game module: %zu sources to build, up to %u at a time (%llu MB free)", compile.size(), threads,
         (unsigned long long)AvailableMB());
    g_stage = "Building it for this computer";
    if (!compile.empty() && !RunJobs(compile, threads, failed, from, kCompiled))
        return g_cancel ? Outcome{} : Failed("the compiler failed", compile[failed].log);

    g_stage = "Finishing";
    fs::path tmp = dir / (module.filename().string() + ".tmp");
#if defined(_WIN32)
    Job link{{cxx, "--target=x86_64-pc-windows-msvc", "-shared", "-nostdlib", "-o", Utf8(tmp)}, logs / "link.log"};
    // the executable's import library (its x86_* entry points and hooks) and the C runtime's; no entry point and
    // no C runtime start-up (module/x86_module_main.cpp)
    for (const char* lib : {"host.lib", "vcruntime140.lib", "ucrtbase.lib"}) link.argv.push_back(Utf8(kit / "lib" / lib));
    for (const char* f : {"-Wl,/noentry", "-Wl,/nodefaultlib"}) link.argv.push_back(f);
#else
    Job link{{cxx, "-shared", "-nostdlib", "-o", Utf8(tmp)}, logs / "link.log"};
#endif
    link.argv.insert(link.argv.end(), link_flags.begin(), link_flags.end());
    link.argv.insert(link.argv.end(), objects.begin(), objects.end());
    if (!RunJobs({link}, 1, failed, kCompiled, 1)) return g_cancel ? Outcome{} : Failed("the linker failed", link.log);
    fs::rename(tmp, module, ec);
    if (ec) return Failed("cannot write " + Utf8(module));
    fs::remove_all(work, ec);
    return {true, "", {}};
}

// a window of the game's look while the build runs; false when it cannot open one (the build goes on without it)
bool ShowProgress(std::future<Outcome>& build, std::chrono::steady_clock::time_point t0) {
    if (std::getenv("XBE_HEADLESS") || std::getenv("NCAA_HEADLESS")) return false;
    if (const char* d = std::getenv("SDL_VIDEODRIVER"); d && (!std::strcmp(d, "dummy") || !std::strcmp(d, "offscreen")))
        return false;
    if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) return false;
    int w = 1280, h = 720;
    if (const SDL_DisplayMode* mode = SDL_GetDesktopDisplayMode(SDL_GetPrimaryDisplay()); mode && mode->h > 0) {
        h = mode->h * 2 / 3;
        w = h * 16 / 9;
    }
    std::string title = Utf8(fs::path(kGame.title));
    SDL_Window* window = SDL_CreateWindow(title.c_str(), w, h, SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
    SDL_Renderer* renderer = window ? SDL_CreateRenderer(window, nullptr) : nullptr;
    if (!renderer) {
        if (window) SDL_DestroyWindow(window);
        return false;
    }
    SDL_SetRenderVSync(renderer, 1);
    SDL_SetWindowPosition(window, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED);
    ImGuiContext* context = ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    ImGui_ImplSDL3_InitForSDLRenderer(window, renderer);
    ImGui_ImplSDLRenderer3_Init(renderer);

    auto draw = [](Prepare& p) {
        if (kGame.prepare) kGame.prepare(p);
        else menu::PrepareFrame(p, menu::DefaultLook());
    };
    Prepare p;
    int pw = 0, ph = 0;
    SDL_GetWindowSizeInPixels(window, &pw, &ph);
    p.width = float(pw), p.height = float(ph);
    p.setup = true;
    draw(p);
    p.setup = false;

    Uint64 next_frame = 0;
    for (int frame = 0; build.wait_for(std::chrono::seconds(0)) != std::future_status::ready; frame++) {
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            ImGui_ImplSDL3_ProcessEvent(&e);
            if (e.type == SDL_EVENT_QUIT || e.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) g_cancel = true;
        }
        SDL_GetWindowSizeInPixels(window, &pw, &ph);
        p.width = float(pw), p.height = float(ph);
        p.fraction = g_fraction;
        p.stage = g_stage;
        p.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ImGui_ImplSDLRenderer3_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        app::ImGuiNewFrame();  // app/imgui_frame.h
        draw(p);
        ImGui::Render();
        SDL_SetRenderScale(renderer, io.DisplayFramebufferScale.x, io.DisplayFramebufferScale.y);
        SDL_SetRenderDrawColor(renderer, 0, 0, 0, 255);
        SDL_RenderClear(renderer);
        ImGui_ImplSDLRenderer3_RenderDrawData(ImGui::GetDrawData(), renderer);
        LauncherShot(renderer, frame, "prepare");
        SDL_RenderPresent(renderer);
        // at most 60 frames a second: where the renderer ignores vsync (seen on a Steam Deck's desktop) the window
        // would otherwise take a core from the compiler
        const Uint64 now = SDL_GetTicksNS();
        if (now < next_frame) SDL_DelayNS(next_frame - now);
        next_frame = (std::max)(now, next_frame) + 16'666'667;
    }
    ImGui_ImplSDLRenderer3_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext(context);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_QuitSubSystem(SDL_INIT_VIDEO);
    return true;
}

bool Fail(const std::string& what, const fs::path& log = {}) {
    if (!log.empty()) {
        std::string tail;
        auto lines = Lines(ReadText(log));
        size_t from = lines.size() > 12 ? lines.size() - 12 : 0;
        for (size_t i = from; i < lines.size(); i++) tail += lines[i] + "\n";
        LOGE("game module: %s (%s)\n%s", what.c_str(), Utf8(log).c_str(), tail.c_str());
    } else {
        LOGE("game module: %s", what.c_str());
    }
    std::string msg = "The game could not be prepared from your disc: " + what + ".";
    if (!log.empty()) msg += "\n\nDetails are in " + Utf8(log) + ".";
    SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, Utf8(fs::path(kGame.short_title)).c_str(), msg.c_str(), nullptr);
    return false;
}

}  // namespace

bool PrepareGameModule(const GameFiles& game) {
    const fs::path kit = ExeDir() / "module-kit";
    std::vector<std::string> toolchain = Lines(ReadText(kit / "toolchain.txt"));
    if (toolchain.empty() || toolchain[0].empty()) return Fail("module-kit/toolchain.txt is missing");
    std::string cxx = toolchain[0];
    if (PathFromUtf8(cxx).is_relative()) cxx = Utf8(ExeDir() / PathFromUtf8(cxx));
    std::vector<std::string> target_flags = toolchain.size() > 1 ? Words(toolchain[1]) : std::vector<std::string>{};
    std::vector<std::string> link_flags = toolchain.size() > 2 ? Words(toolchain[2]) : std::vector<std::string>{};

    // what the module depends on beyond the xbe: rebuilt when any of it changes
    std::string kit_text = std::to_string(X86_MODULE_ABI) + "\n";
    for (auto& l : toolchain) kit_text += l + "\n";
    for (const char* f : {
#if defined(_WIN32)
             "lib/host.lib",
#endif
             "host_funcs.txt", "config/game.toml", "runtime/cpu/x86_ops.h", "runtime/cpu/x86_context.h",
             "runtime/cpu/x86_freestanding.h", "runtime/cpu/x86_module.h", "module/x86_module_main.cpp"}) {
        if (!fs::exists(kit / f)) return Fail(std::string("module-kit/") + f + " is missing");
        kit_text += ReadText(kit / f);
    }
    std::string xbe_sha = Sha1Hex(game.xbe);
    std::string kit_sha = Sha1Hex(std::vector<uint8_t>(kit_text.begin(), kit_text.end()));
    const fs::path dir = ExeDir() / "module" / (xbe_sha.substr(0, 12) + "-" + kit_sha.substr(0, 12));
    const fs::path module = dir / kModuleFile;

    std::error_code ec;
    if (!fs::exists(module, ec)) {
        LOGR("game module: building %s from the game's xbe (sha1 %s)", Utf8(module).c_str(), xbe_sha.c_str());
        auto t0 = std::chrono::steady_clock::now();
        g_cancel = false;
        g_fraction = 0;
        std::future<Outcome> build =
            std::async(std::launch::async, Build, game.xbe, kit, dir, module, cxx, target_flags, link_flags);
        if (!ShowProgress(build, t0)) {
            // no window: the progress on the console
            int last = -1;
            while (build.wait_for(std::chrono::milliseconds(250)) != std::future_status::ready) {
                int pct = int(g_fraction * 100);
                if (pct != last) std::fprintf(stderr, "\rPreparing the game from your disc: %d%%", last = pct);
            }
            std::fprintf(stderr, "\n");
        }
        Outcome r = build.get();
        if (!r.ok) {
            if (r.error.empty()) {
                LOGR("game module: stopped before it was built");
                return false;
            }
            return Fail(r.error, r.log);
        }
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        LOGR("game module: built in %.0f s", secs);
    }

    std::string err;
    if (!x86module::Load(module, err)) {
        // a module that no longer loads is rebuilt on the next start
        fs::remove(module, ec);
        return Fail("the game module did not load: " + err);
    }
    LOGR("game module: %s", Utf8(module).c_str());
    return true;
}

}  // namespace app
#endif
