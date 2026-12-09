// XAPI functions that talk to hardware: controller ports and the hard disk cache partition
#include <chrono>

#include "core/input.h"
#include "xdk/hle.h"
#include "xdk/layout.h"

using namespace kernel;

namespace {

// XPP device type records: CurrentConnected, ChangeConnected, PreviousConnected
constexpr uint32_t kGamepadType = SYM(XPP_GamepadType);
constexpr uint32_t kMemoryUnitType = SYM(XPP_MemoryUnitType);

std::mutex g_ports_lock;
bool g_poller = false;

void UpdatePorts() {
    std::lock_guard<std::mutex> lock(g_ports_lock);
    uint32_t cur = 0;
    for (int p = 0; p < 4; p++)
        if (input::Poll(p).connected) cur |= 1u << p;
    uint32_t old = R32(kGamepadType + XDK_XPP_Current);
    if (cur != old) {
        W32(kGamepadType + XDK_XPP_Changed, R32(kGamepadType + XDK_XPP_Changed) | (cur ^ old));
        W32(kGamepadType + XDK_XPP_Current, cur);
        LOGI("xapi: controller ports now %X", cur);
    }
}

struct Handle {
    uint32_t port;
    uint32_t packet;
    input::Pad last;
};
std::unordered_map<uint32_t, Handle> g_handles;

}  // namespace

HLE_STDCALL(XMountUtilityDrive, 1) {
    CreateSymbolicLink("\\??\\Z:", "\\Device\\Harddisk0\\Partition5");
    return 1;
}

HLE_STDCALL(XInitDevices, 2) {
    XDK_REQUIRE("xapi", XDK_KEY(XPP_Current), XDK_KEY(XPP_Changed), XDK_KEY(XPP_Previous), XDK_DATA(XPP_GamepadType));
    W32(kGamepadType + XDK_XPP_Current, 0);
    W32(kGamepadType + XDK_XPP_Changed, 0);
    W32(kGamepadType + XDK_XPP_Previous, 0);
    if constexpr (HAS_XPP_MemoryUnitType != 0) {  // titles without memory unit support have no record
        W32(kMemoryUnitType + XDK_XPP_Current, 0);
        W32(kMemoryUnitType + XDK_XPP_Changed, 0);
        W32(kMemoryUnitType + XDK_XPP_Previous, 0);
    }
    UpdatePorts();
    if (!g_poller) {
        g_poller = true;
        std::thread([] {
            for (;;) {
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
                UpdatePorts();
            }
        }).detach();
    }
    return 0;
}

HLE_STDCALL(XInputOpen, 4) {
    uint32_t type = a[0], port = a[1];
    if (type != kGamepadType || port > 3) {
        LOGI("xapi: XInputOpen rejected type=0x%X (want 0x%X) port=%u", type, kGamepadType, port);
        return 0;
    }
    // A console fails XInputOpen on an empty port (NULL, ERROR_DEVICE_NOT_CONNECTED); a title that
    // opens all four ports counts the handles it got as the controllers present (NCAA Football
    // 2004's Select Controller drew three phantom pads). It opens the port again when
    // XGetDeviceChanges reports an insertion.
    if (!input::Poll(int(port)).connected) {
        LOGI("xapi: XInputOpen port=%u: no controller", port);
        return 0;
    }
    uint32_t h = mem::AllocSystem(16);
    std::lock_guard<std::mutex> lock(g_ports_lock);
    g_handles[h] = {port, 0, {}};
    LOGI("xapi: XInputOpen port=%u handle=0x%X", port, h);
    return h;
}

HLE_STDCALL(XInputClose, 1) {
    std::lock_guard<std::mutex> lock(g_ports_lock);
    g_handles.erase(a[0]);
    mem::FreeSystem(a[0]);
    return 0;
}

#include <atomic>
#include <chrono>
static std::atomic<bool> g_pad_suppress{false};
static std::atomic<int64_t> g_suppress_start_ms{0};
void PadSuppressSet(bool on) {
    using namespace std::chrono;
    g_pad_suppress = on;
    g_suppress_start_ms = duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}
int g_teamsel_stage2 = 0;
bool PadSuppressActive() {
    if (!g_pad_suppress) return false;
    using namespace std::chrono;
    const int64_t now = duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
    if (now - g_suppress_start_ms.load() > 70000) { g_pad_suppress = false; return false; }
    return true;
}

HLE_STDCALL(XInputGetState, 2) {
    uint32_t port;
    {
        std::lock_guard<std::mutex> lock(g_ports_lock);
        auto it = g_handles.find(a[0]);
        if (it == g_handles.end()) return 6;  // ERROR_INVALID_HANDLE
        port = it->second.port;
    }
    input::Pad p = input::Poll(int(port));
    {
        // Guest-side armed A: once the away-team value (set at stage one) is
        // non-zero, fire A for 2 polls the first time it reads the target.
        static const char* armEnv = std::getenv("XBE_ARM_A_TEAM");
        static unsigned lastTeam = 0, transitions = 0, neutralPolls = 0;
        static int aHold = 0, aAttempts = 0, aCooldown = 0;
        static bool aStarted = false, scrollStarted = false;
        if (armEnv && port == 0) {
            const unsigned target = (unsigned)std::strtoul(armEnv, nullptr, 0);
            const unsigned team = R32(0x466640u);
            if (team != 0) {
                if (!aStarted) { aStarted = true; PadSuppressSet(true); LOGE("SUPPRESS_START team=%u", team); }
            } else if (aStarted) {
                PadSuppressSet(false); LOGE("SUPPRESS_END reason=screen_exit");
                aStarted = false;
            }
            if (aStarted && team != lastTeam) {
                if (lastTeam == 51u && team != 51u) scrollStarted = true;
                lastTeam = team;
                transitions++;
            }
            const bool neutral = p.buttons == 0 && p.analog[0] == 0 && p.analog[1] == 0 &&
                                 p.analog[2] == 0 && p.analog[3] == 0 && p.lx == 0 && p.ly == 0 &&
                                 p.rx == 0 && p.ry == 0;
            neutralPolls = neutral ? neutralPolls + 1 : 0;
            if (aCooldown > 0) aCooldown--;
            // Arm only once the stage-one press is released (>=4 neutral polls)
            // and the scroll has produced at least one value transition.
            if (aHold == 0 && aCooldown == 0 && aAttempts < 3 && scrollStarted &&
                g_teamsel_stage2 == 0 && team == target) {
                aHold = 9;
                aAttempts++;
                LOGE("A_FIRED attempt=%d poll team=%u transitions=%u neutral=%u src=arm",
                     aAttempts, team, transitions, neutralPolls);
            }
            if (aHold > 0) {
                LOGE("A_HOLD team=%u left=%d", team, aHold);
                p.buttons = uint16_t(p.buttons | 0x1000);
                p.analog[0] = 0xFF;
                if (--aHold == 0) {
                    aCooldown = 30;
                    LOGE("A_RELEASED attempt=%d team=%u src=arm", aAttempts, team);
                }
            }
        }
    }
    if (!p.connected) {
        LOG_FIRST(4, "xapi: XInputGetState port=%u not connected", port);
        // A handle can outlive its controller's removal. Some titles copy the state without checking
        // the result (NCAA Football 2004's pad poll does), so give them a neutral pad instead of
        // their stack's leftovers.
        if (a[1]) std::memset(HostPtr(a[1]), 0, 22);
        return 1167;  // ERROR_DEVICE_NOT_CONNECTED
    }
    std::lock_guard<std::mutex> lock(g_ports_lock);
    Handle& h = g_handles[a[0]];
    const bool buttons_changed = p.buttons != h.last.buttons || std::memcmp(p.analog, h.last.analog, 8) != 0;
    // Pad has padding bytes, which are not part of the controller report and
    // need not have a stable value between polls.
    if (p.connected != h.last.connected || buttons_changed || p.lx != h.last.lx || p.ly != h.last.ly ||
        p.rx != h.last.rx || p.ry != h.last.ry)
        h.packet++;
    h.last = p;
    if (buttons_changed)
        LOGI("xapi: XInputGetState port=%u packet=%u wButtons=0x%04X analog=%02X %02X %02X %02X %02X %02X %02X %02X", port,
             h.packet, p.buttons, p.analog[0], p.analog[1], p.analog[2], p.analog[3], p.analog[4], p.analog[5], p.analog[6],
             p.analog[7]);
    else
        LOG_FIRST(2, "xapi: XInputGetState port=%u first state packet=%u wButtons=0x%04X", port, h.packet, p.buttons);
    uint32_t s = a[1];
    W32(s, h.packet);  // XINPUT_STATE: packet, buttons, 8 analog buttons, thumbs
    W16(s + 4, p.buttons);
    std::memcpy(HostPtr(s + 6), p.analog, 8);
    W16(s + 14, uint16_t(p.lx));
    W16(s + 16, uint16_t(p.ly));
    W16(s + 18, uint16_t(p.rx));
    W16(s + 20, uint16_t(p.ry));
    {
        static const bool padwin = std::getenv("XBE_TRACE_PADWIN") != nullptr;
        if (padwin) {
            const uint32_t* raw = static_cast<const uint32_t*>(HostPtr(s));
            LOGE("PADWIN port=%u pkt=%u btn=%04X an=%02X%02X%02X%02X%02X%02X%02X%02X "
                 "lx=%d ly=%d rx=%d ry=%d team=%u XPPc=%08X XPPx=%08X raw=%08X %08X %08X %08X",
                 port, h.packet, p.buttons, p.analog[0], p.analog[1], p.analog[2], p.analog[3],
                 p.analog[4], p.analog[5], p.analog[6], p.analog[7], int(p.lx), int(p.ly),
                 int(p.rx), int(p.ry), R32(0x466640u),
                 R32(kGamepadType + XDK_XPP_Current), R32(kGamepadType + XDK_XPP_Changed),
                 raw[0], raw[1], raw[2], raw[3]);
        }
    }
    return 0;
}

HLE_STDCALL(XInputSetState, 2) {
    uint32_t port;
    {
        std::lock_guard<std::mutex> lock(g_ports_lock);
        auto it = g_handles.find(a[0]);
        if (it == g_handles.end()) return 6;
        port = it->second.port;
    }
    uint32_t fb = a[1];
    // XINPUT_FEEDBACK_HEADER is dwStatus, hEvent and 58 reserved bytes, the rumble follows
    input::Rumble(int(port), R16(fb + 66), R16(fb + 68));
    W32(fb, 0);
    if (uint32_t ev = R32(fb + 4))
        if (ObjectRef o = FromHandle(ev)) SetEvent(*o);
    return 997;  // ERROR_IO_PENDING, already complete
}

// A recompiled image launches through the XAPI, then a process restart into its executable; any other
// (the dashboard, updates) is refused and the title stays in its menu.
X86_EXTERN_FUNC(GUEST_ORIG(XLaunchNewImageA));
X86_FUNC(GUEST(XLaunchNewImageA)) {
    std::string path = ReadCString(R32(ctx.esp + 4));
    if (ImageExe(path)) {
        GUEST_ORIG(XLaunchNewImageA)(ctx, base);
        return;
    }
    LOGW("xapi: launch of %s refused, it is not recompiled", path.c_str());
    Return(ctx, 2, 2);  // ERROR_FILE_NOT_FOUND
}
