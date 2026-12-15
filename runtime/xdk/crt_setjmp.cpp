// MSVC setjmp/longjmp. _setjmp3 runs recompiled: it fills the guest jmp_buf (ebp, ebx, edi, esi, esp at the call,
// the return address, the SEH registration, the try level). longjmp cannot run recompiled: it jumps into the middle
// of the function that called _setjmp3, below host frames that are still live. The recompiler makes each return
// address of a _setjmp3 call a continuation and gives its caller a resume frame (SetjmpContinuations); this longjmp
// restores the registers and throws X86Resume there, which unwinds the host stack to that frame.
#include "core/log.h"
#include "xdk/hle.h"

#ifndef SYM_longjmp
#define SYM_longjmp FFFFFD20
#endif

// jmp_buf, as _setjmp3 fills it
namespace {
constexpr uint32_t kEbp = 0x00, kEbx = 0x04, kEdi = 0x08, kEsi = 0x0C, kEsp = 0x10, kRet = 0x14, kSeh = 0x18;
constexpr uint32_t kTryLevel = 0x1C, kMagic = 0x20, kUnwind = 0x24;
constexpr uint32_t kVc20 = 0x56433230;  // 'VC20': _setjmp3's layout
}  // namespace

// cdecl longjmp(jmp_buf buf, int value): never returns
X86_FUNC(GUEST(longjmp)) {
    const uint32_t buf = X86_MEM32(ctx.esp + 4);
    const uint32_t value = X86_MEM32(ctx.esp + 8);
    if (X86_MEM32(buf + kMagic) == kVc20 && X86_MEM32(buf + kUnwind))
        LOG_FIRST(4, "longjmp: jmp_buf %08X names an unwind function %08X (try level %d), not run", buf,
                  X86_MEM32(buf + kUnwind), int32_t(X86_MEM32(buf + kTryLevel)));
    ctx.ebp = X86_MEM32(buf + kEbp);
    ctx.ebx = X86_MEM32(buf + kEbx);
    ctx.edi = X86_MEM32(buf + kEdi);
    ctx.esi = X86_MEM32(buf + kEsi);
    ctx.eax = value ? value : 1;
    // the SEH chain as it was at the _setjmp3 call: frames registered since then are gone with their functions
    X86_MEM32(ctx.fs_base) = X86_MEM32(buf + kSeh);
    // esp at the call pointed at the return address, which the call's return pops
    throw X86Resume{X86_MEM32(buf + kRet), X86_MEM32(buf + kEsp) + 4};
}
