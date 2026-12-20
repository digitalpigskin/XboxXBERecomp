#pragma once
// The game module: the recompiled code, built on the player's machine from their own disc and loaded by an
// executable built without it (X86_SPLIT_HOST). The module exports x86_module_info(); the executable binds
// its calls into the recompiled code (cpu/x86_stubs, generated at its link) to what the module holds.
#include "x86_context.h"

#define X86_MODULE_ABI 1

struct X86ModuleInfo {
    uint32_t abi;   // X86_MODULE_ABI
    uint32_t size;  // sizeof(X86ModuleInfo)
    uint32_t code_base, code_end, image_base, image_end, entry, kernel_thunk;
    const X86FuncMapping* funcs;     // sub_ entry points, the host's overrides among them
    const X86FuncMapping* imps;      // the recompiled bodies (__imp__)
    const uint32_t* continuations;   // zero terminated
};

#if defined(_WIN32)
#define X86_MODULE_EXPORT extern "C" __declspec(dllexport)
#else
#define X86_MODULE_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// one call from the executable into the recompiled code: a stub whose target is set when the module loads
struct X86Stub {
    uint32_t guest;
    bool imp;  // __imp__sub_ (the recompiled body) rather than sub_
    X86Func** target;
};

#ifdef X86_SPLIT_HOST
#include <filesystem>
#include <string>
namespace x86module {
// loads the module and binds the stubs; false with the cause in err
bool Load(const std::filesystem::path& file, std::string& err);
}
#endif
