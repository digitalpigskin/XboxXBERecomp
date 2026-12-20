// The executable's side of the game module (cpu/x86_module.h): only in a build without the recompiled code.
#ifdef X86_SPLIT_HOST
#include "x86_module.h"

#include <unordered_map>

#include "core/log.h"
#include "x86_ops.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

const X86FuncMapping* X86FuncMappings = nullptr;
const X86FuncMapping* X86ImpMappings = nullptr;
const uint32_t* X86Continuations = nullptr;
uint32_t X86CodeBase, X86CodeEnd, X86ImageBase, X86ImageEnd, X86EntryPoint, X86KernelThunk;

extern const X86Stub X86Stubs[];  // generated at link: every call the executable makes into the recompiled code

namespace {
void Unbound(X86Context& ctx, uint8_t*) { x86_trap(ctx, ctx.last_icall, "the executable calls a function the game module lacks"); }
}  // namespace

namespace x86module {

bool Load(const std::filesystem::path& file, std::string& err) {
    using InfoFn = const X86ModuleInfo* (*)();
    InfoFn info_fn = nullptr;
#if defined(_WIN32)
    HMODULE h = LoadLibraryW(file.wstring().c_str());
    if (!h) {
        err = "LoadLibrary failed, error " + std::to_string(GetLastError());
        return false;
    }
    info_fn = reinterpret_cast<InfoFn>(GetProcAddress(h, "x86_module_info"));
#else
    void* h = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        err = dlerror();
        return false;
    }
    info_fn = reinterpret_cast<InfoFn>(dlsym(h, "x86_module_info"));
#endif
    if (!info_fn) {
        err = "not a game module (no x86_module_info)";
        return false;
    }
    const X86ModuleInfo* m = info_fn();
    if (m->abi != X86_MODULE_ABI || m->size != sizeof(X86ModuleInfo)) {
        err = "built for another version (module ABI " + std::to_string(m->abi) + ", this executable " +
              std::to_string(X86_MODULE_ABI) + ")";
        return false;
    }
    X86FuncMappings = m->funcs;
    X86ImpMappings = m->imps;
    X86Continuations = m->continuations;
    X86CodeBase = m->code_base;
    X86CodeEnd = m->code_end;
    X86ImageBase = m->image_base;
    X86ImageEnd = m->image_end;
    X86EntryPoint = m->entry;
    X86KernelThunk = m->kernel_thunk;

    std::unordered_map<uint32_t, X86Func*> funcs, imps;
    for (const X86FuncMapping* f = m->funcs; f->host; f++) funcs.emplace(f->guest, f->host);
    for (const X86FuncMapping* f = m->imps; f->host; f++) imps.emplace(f->guest, f->host);
    size_t bound = 0, missing = 0;
    for (const X86Stub* s = X86Stubs; s->target; s++) {
        auto& table = s->imp ? imps : funcs;
        auto it = table.find(s->guest);
        if (it != table.end()) {
            *s->target = it->second;
            bound++;
        } else {
            *s->target = Unbound;
            missing++;
            LOGW("game module: no %ssub_%08X", s->imp ? "__imp__" : "", s->guest);
        }
    }
    LOGI("game module: %zu functions, %zu calls from the executable bound%s", funcs.size(), bound,
         missing ? ", some missing (see above)" : "");
    return true;
}

}  // namespace x86module
#endif
