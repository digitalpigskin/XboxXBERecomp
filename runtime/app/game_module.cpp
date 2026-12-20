// XBE_SPLIT_IMAGE: the game module, the recompiled code, built from the player's own xbe on first start with
// the compiler and module-kit/ shipped beside the executable (cmake add_xbe_split_image), then loaded
// (cpu/x86_module.h). The executable itself holds none of the game's code.
#ifdef X86_SPLIT_HOST
#include <SDL3/SDL_messagebox.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "app/app.h"
#include "core/log.h"
#include "cpu/x86_module.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <spawn.h>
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

// waits for one of the running jobs; its index in running and whether it succeeded
size_t WaitAny(std::vector<Running>& running, bool& ok) {
    std::vector<HANDLE> hs;
    for (auto& r : running) hs.push_back(r.process);
    DWORD w = WaitForMultipleObjects(DWORD(hs.size()), hs.data(), FALSE, INFINITE);
    size_t i = w - WAIT_OBJECT_0;
    DWORD code = 1;
    GetExitCodeProcess(running[i].process, &code);
    CloseHandle(running[i].process);
    ok = code == 0;
    return i;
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

size_t WaitAny(std::vector<Running>& running, bool& ok) {
    for (;;) {
        int status = 0;
        pid_t pid = waitpid(-1, &status, 0);
        if (pid < 0) {
            ok = false;
            return 0;
        }
        for (size_t i = 0; i < running.size(); i++)
            if (running[i].pid == pid) {
                ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
                return i;
            }
    }
}
#endif

// runs the jobs, `parallel` at a time; false at the first failure (the rest finish first), with its index
bool RunJobs(const std::vector<Job>& jobs, unsigned parallel, size_t& failed, void (*progress)(int, int), int base,
             int total) {
    std::vector<Running> running;
    size_t next = 0, done = 0;
    bool ok_all = true;
    while (done < jobs.size()) {
        while (ok_all && next < jobs.size() && running.size() < parallel) {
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
        if (!ok && ok_all) {
            failed = running[i].job;
            ok_all = false;
        }
        running.erase(running.begin() + i);
        done++;
        if (progress) progress(base + int(done), total);
        if (!ok_all && running.empty()) break;
    }
    return ok_all;
}

bool Fail(const std::string& what, const fs::path& log = {}) {
    std::string tail;
    if (!log.empty()) {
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

bool PrepareGameModule(const GameFiles& game, void (*progress)(int, int)) {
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
        auto t0 = std::chrono::steady_clock::now();
        const fs::path work = dir / "build", gen = work / "gen", obj = work / "obj", logs = work / "logs";
        fs::remove_all(work, ec);
        for (auto& d : {gen, obj, logs}) fs::create_directories(d, ec);
        if (ec) return Fail("cannot write to " + Utf8(dir));
        {
            std::ofstream x(work / "default.xbe", std::ios::binary);
            x.write(reinterpret_cast<const char*>(game.xbe.data()), std::streamsize(game.xbe.size()));
            if (!x) return Fail("cannot write to " + Utf8(work));
        }
        LOGR("game module: building %s from the game's xbe (sha1 %s)", Utf8(module).c_str(), xbe_sha.c_str());

#if defined(_WIN32)
        const std::string recomp = Utf8(kit / "xbe_recomp.exe");
#else
        const std::string recomp = Utf8(kit / "xbe_recomp");
#endif
        size_t failed = 0;
        std::vector<Job> step = {{{recomp, Utf8(kit / "config" / "game.toml"), Utf8(work / "default.xbe"), Utf8(gen),
                                   "--xdk", Utf8(kit / "xdk"), "--host-funcs", Utf8(kit / "host_funcs.txt")},
                                  logs / "recompile.log"}};
        if (progress) progress(0, 1);
        if (!RunJobs(step, 1, failed, nullptr, 0, 0)) return Fail("the recompiler failed", step[0].log);

        std::vector<fs::path> sources;
        for (auto& e : fs::directory_iterator(gen, ec))
            if (e.path().extension() == ".cpp") sources.push_back(e.path());
        std::sort(sources.begin(), sources.end());
        sources.push_back(kit / "module" / "x86_module_main.cpp");

        // the flags the in-executable build gives the generated code (cmake add_xbe_image), without the C++
        // library: every source of the module sees only runtime/cpu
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
        std::vector<Job> compile;
        std::vector<std::string> objects;
        for (auto& src : sources) {
            std::string o = Utf8(obj / (src.stem().string() + ".o"));
            Job j{flags, logs / (src.stem().string() + ".log")};
            j.argv.insert(j.argv.end(), {"-c", Utf8(src), "-o", o});
            compile.push_back(j);
            objects.push_back(o);
        }
        const int total = int(compile.size()) + 1;
        unsigned threads = std::max(1u, std::thread::hardware_concurrency());
        if (!RunJobs(compile, threads, failed, progress, 0, total)) return Fail("the compiler failed", compile[failed].log);

        fs::path tmp = dir / (std::string(kModuleFile) + ".tmp");
#if defined(_WIN32)
        Job link{{cxx, "--target=x86_64-pc-windows-msvc", "-shared", "-nostdlib", "-o", Utf8(tmp)}, logs / "link.log"};
        // the executable's import library (its x86_* entry points and hooks) and the C runtime's; no entry
        // point and no C runtime start-up (module/x86_module_main.cpp)
        for (const char* lib : {"host.lib", "vcruntime140.lib", "ucrtbase.lib"}) link.argv.push_back(Utf8(kit / "lib" / lib));
        for (const char* f : {"-Wl,/noentry", "-Wl,/nodefaultlib"}) link.argv.push_back(f);
#else
        Job link{{cxx, "-shared", "-nostdlib", "-o", Utf8(tmp)}, logs / "link.log"};
#endif
        link.argv.insert(link.argv.end(), link_flags.begin(), link_flags.end());
        link.argv.insert(link.argv.end(), objects.begin(), objects.end());
        if (!RunJobs({link}, 1, failed, nullptr, 0, 0)) return Fail("the linker failed", link.log);
        if (progress) progress(total, total);
        fs::rename(tmp, module, ec);
        if (ec) return Fail("cannot write " + Utf8(module));
        fs::remove_all(work, ec);
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        LOGR("game module: built in %.0f s with %u threads", secs, threads);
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
