// Built into the game module alongside the recompiled code: what the executable reads when it loads the module.
#include "cpu/x86_module.h"

X86_MODULE_EXPORT const X86ModuleInfo* x86_module_info() {
    // filled on each call rather than initialized once: the module has no C runtime start-up to run
    // initializers (on Windows it links with no entry point)
    static X86ModuleInfo info;
    info = {X86_MODULE_ABI, sizeof(X86ModuleInfo), X86CodeBase, X86CodeEnd, X86ImageBase, X86ImageEnd,
            X86EntryPoint, X86KernelThunk, X86FuncMappings, X86ImpMappings, X86Continuations};
    return &info;
}

#if defined(_WIN32)
// What the static part of the C runtime would define, linked without it: the marker floating-point code
// references, and type_info's vtable, which the exception type descriptors point at (exceptions are matched
// by type name, so it is never read).
extern "C" int _fltused = 0;
extern "C" const void* const x86_type_info_vtable[1] __asm__("??_7type_info@@6B@") = {nullptr};
#endif
