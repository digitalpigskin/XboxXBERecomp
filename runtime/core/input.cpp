// controllers through SDL: Xbox, PlayStation and Switch pads read into the console controller's report
#include "core/input.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <mutex>
#include <string>

#include <SDL3/SDL.h>

#include "app/app.h"
#include "core/log.h"
#include "core/pad_setup.h"

namespace input {

namespace {

// a controller takes a free port when it is plugged in (AddPad) and keeps it until it is unplugged
std::mutex g_lock;
bool g_sdl = false;
bool g_host_pumps = false;
SDL_Gamepad* g_pads[4] = {};
// the controller a port last had, kept once it's unplugged so the same one gets the port back (a wireless pad that
// slept): its serial number where the pad reports one, and its GUID (the model)
struct Left {
    bool held = false;
    std::string serial;
    SDL_GUID guid{};
};
Left g_left[4];
Left g_had[4];  // the same, for the controller a port has now: read when it's plugged in, as SDL can't say once it's gone

const char* TypeName(SDL_GamepadType t) {
    switch (t) {
    case SDL_GAMEPAD_TYPE_XBOX360: return "xbox360";
    case SDL_GAMEPAD_TYPE_XBOXONE: return "xboxone";
    case SDL_GAMEPAD_TYPE_PS3: return "ps3";
    case SDL_GAMEPAD_TYPE_PS4: return "ps4";
    case SDL_GAMEPAD_TYPE_PS5: return "ps5";
    case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_PRO: return "switch-pro";
    case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_LEFT:
    case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_RIGHT:
    case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_PAIR: return "joycon";
    case SDL_GAMEPAD_TYPE_STANDARD: return "standard";
    default: return "unknown";
    }
}

// The port for a controller being plugged in:
// 1. the free port it had before, known by its serial number, or by its GUID when that matches only one free port
//    (two pads of one model without serials can't be told apart);
// 2. else the lowest free port no unplugged controller had;
// 3. else the lowest free port.
// So a pad that sleeps and wakes gets its player back, and a new pad doesn't take a sleeping one's port.
int ChoosePort(const std::string& serial, const SDL_GUID& guid, bool& back) {
    back = true;
    if (!serial.empty())
        for (int i = 0; i < 4; i++)
            if (!g_pads[i] && g_left[i].held && g_left[i].serial == serial) return i;
    int match = -1, matches = 0;
    for (int i = 0; i < 4; i++)
        if (!g_pads[i] && g_left[i].held && std::memcmp(&g_left[i].guid, &guid, sizeof guid) == 0 &&
            (serial.empty() || g_left[i].serial.empty()))
            match = matches++ ? match : i;
    if (matches == 1) return match;
    back = false;
    for (int i = 0; i < 4; i++)
        if (!g_pads[i] && !g_left[i].held) return i;
    for (int i = 0; i < 4; i++)
        if (!g_pads[i]) return i;
    return -1;
}

// A controller keeps its port until it is unplugged (ChoosePort above for which one). Its player index is set to
// the port, so pads whose lights SDL drives (PlayStation and Switch over HIDAPI) show the player; an Xbox pad's ring
// follows Windows' own slot, which no backend lets SDL set.
void AddPad(SDL_JoystickID id) {
    for (SDL_Gamepad* pad : g_pads)
        if (pad && SDL_GetGamepadID(pad) == id) return;
    SDL_Gamepad* opened = SDL_OpenGamepad(id);
    if (!opened) {
        LOGW("input: a controller failed to open: %s", SDL_GetError());
        return;
    }
    const char* serial_c = SDL_GetGamepadSerial(opened);
    const std::string serial = serial_c ? serial_c : "";
    const SDL_GUID model = SDL_GetJoystickGUIDForID(id);
    bool back = false;
    const int port = ChoosePort(serial, model, back);
    if (port < 0) {
        const char* name = SDL_GetGamepadName(opened);
        LOGW("input: %s not used: all four ports are taken", name ? name : "a controller");
        SDL_CloseGamepad(opened);
        return;
    }
    g_left[port] = {};
    g_had[port] = {true, serial, model};
    SDL_Gamepad** slot = &g_pads[port];
    *slot = opened;
    SDL_SetGamepadPlayerIndex(*slot, port);
    if (back) LOGI("input: controller %d back on its port", port + 1);
    const char* name = SDL_GetGamepadName(*slot);
    char guid[33] = {};
    SDL_GUIDToString(SDL_GetJoystickGUIDForID(id), guid, sizeof guid);
    // a Steam Input virtual pad has a Steam handle: the player's Steam controller configuration applies
    const bool steam = SDL_GetGamepadSteamHandle(*slot) != 0;
    LOGI("input: controller %d plugged in: %s (%s, %04X:%04X%s, guid %s)", port + 1, name ? name : "(unnamed)",
         TypeName(SDL_GetGamepadType(*slot)), SDL_GetGamepadVendor(*slot), SDL_GetGamepadProduct(*slot),
         steam ? ", Steam Input" : "", guid);
}

// a joystick SDL has no controller mapping for cannot be read as a pad: say so, and how to add one
void NoteJoystick(SDL_JoystickID id) {
    if (SDL_IsGamepad(id)) return;
    const char* name = SDL_GetJoystickNameForID(id);
    char guid[33] = {};
    SDL_GUIDToString(SDL_GetJoystickGUIDForID(id), guid, sizeof guid);
    LOGW("input: %s (guid %s) has no controller mapping, so it is not used. Set it up in the "
         "launcher (Set up controller), or map it in Steam Input",
         name ? name : "a joystick", guid);
}

// XBE_TEST_PADS=N (testing): N virtual controllers (1 to 4) attached at start, for checking ports with no hardware.
// XBE_TEST_PADS_SCRIPT, e.g. "8:2+start,9:2-start,12:1x,16:1+": at second 8 controller 2 presses Start, at 9 lets
// go; at 12 controller 1 is unplugged, at 16 plugged in again. Run from Poll on whichever thread reads pads.
// XBE_TEST_PADS_RAW=1 (testing): the first test pad is one SDL has no mapping for, with 12 buttons, 6 axes (the last
// two rest at -32768, as triggers do) and a hat, for checking the launcher's controller setup.
struct TestPad {
    SDL_JoystickID id = 0;
    SDL_Joystick* joy = nullptr;
};
TestPad g_test[4];
int g_test_count = 0;

void AttachTestPad(int i) {
    SDL_VirtualJoystickDesc d;
    SDL_INIT_INTERFACE(&d);
    d.type = SDL_JOYSTICK_TYPE_GAMEPAD;
    d.naxes = SDL_GAMEPAD_AXIS_COUNT;
    d.nbuttons = SDL_GAMEPAD_BUTTON_COUNT;
    // the name's start goes into the GUID SDL matches mappings by: names alike there would share one mapping, name too
    static const char* kNames[] = {"Pad 1 (test)", "Pad 2 (test)", "Pad 3 (test)", "Pad 4 (test)"};
    d.name = kNames[i];
    const char* raw_env = std::getenv("XBE_TEST_PADS_RAW");
    const bool raw = i == 0 && raw_env && *raw_env && *raw_env != '0';
    if (raw) d.type = SDL_JOYSTICK_TYPE_UNKNOWN, d.nbuttons = 12, d.nhats = 1, d.name = "Generic USB pad (test)";
    g_test[i].id = SDL_AttachVirtualJoystick(&d);
    g_test[i].joy = g_test[i].id ? SDL_OpenJoystick(g_test[i].id) : nullptr;
    if (!g_test[i].joy) LOGW("input: test pad %d: %s", i + 1, SDL_GetError());
    if (raw && g_test[i].joy)
        for (int a : {4, 5}) SDL_SetJoystickVirtualAxis(g_test[i].joy, a, -32768);
}

void DetachTestPad(int i) {
    if (g_test[i].joy) SDL_CloseJoystick(g_test[i].joy);
    if (g_test[i].id) SDL_DetachVirtualJoystick(g_test[i].id);
    g_test[i] = {};
}

void StartTestPadsLocked() {
    const char* v = std::getenv("XBE_TEST_PADS");
    if (!v) return;
    g_test_count = std::clamp(std::atoi(v), 0, 4);
    for (int i = 0; i < g_test_count; i++)
        if (!g_test[i].joy) AttachTestPad(i);
    LOGI("input: %d test pads attached", g_test_count);
}

// XBE_TEST_PADS_CMD=<file> (testing): live presses on test pad 1, for a tester driving the launcher and the game
// from outside. The file holds one line, "<n> <inputs> <seconds>": a new <n> presses <inputs> (SDL button names
// joined by +, e.g. a, b, start, back, dpup, leftshoulder; lt / rt for a full trigger; lsup / lsdown / lsleft /
// lsright for the left stick, rsup ... for the right) for <seconds>, then lets go. Read every 50 ms at most.
// For XBE_TEST_PADS_RAW, by number: #b3 a button, #a2+ / #a2- an axis to its end, #h4 the hat (SDL_HAT_*).
struct Held {
    std::string inputs;
    uint64_t until = 0;
};
Held g_held;

void ApplyInputs(const std::string& inputs, bool down) {
    SDL_Joystick* joy = g_test[0].joy;
    if (!joy) return;
    size_t at = 0;
    while (at <= inputs.size()) {
        size_t end = inputs.find('+', at);
        std::string in = inputs.substr(at, end == std::string::npos ? std::string::npos : end - at);
        at = end == std::string::npos ? inputs.size() + 1 : end + 1;
        if (in.empty()) continue;
        const int16_t full = down ? 32767 : 0, neg = down ? -32768 : 0;
        if (in[0] == '#') {
            const int n = in.size() > 2 ? std::atoi(in.c_str() + 2) : 0;
            const int16_t rest = n >= 4 ? -32768 : 0;
            if (in[1] == 'b') SDL_SetJoystickVirtualButton(joy, n, down);
            else if (in[1] == 'a') SDL_SetJoystickVirtualAxis(joy, n, !down ? rest : in.back() == '-' ? -32768 : 32767);
            else if (in[1] == 'h') SDL_SetJoystickVirtualHat(joy, 0, down ? uint8_t(n) : uint8_t(SDL_HAT_CENTERED));
        }
        else if (in == "lt") SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_LEFT_TRIGGER, down ? 32767 : -32768);
        else if (in == "rt") SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER, down ? 32767 : -32768);
        else if (in == "lsup") SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_LEFTY, neg);
        else if (in == "lsdown") SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_LEFTY, full);
        else if (in == "lsleft") SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_LEFTX, neg);
        else if (in == "lsright") SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_LEFTX, full);
        else if (in == "rsup") SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_RIGHTY, neg);
        else if (in == "rsdown") SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_RIGHTY, full);
        else if (in == "rsleft") SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_RIGHTX, neg);
        else if (in == "rsright") SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_RIGHTX, full);
        else if (SDL_GamepadButton b = SDL_GetGamepadButtonFromString(in.c_str()); b != SDL_GAMEPAD_BUTTON_INVALID)
            SDL_SetJoystickVirtualButton(joy, b, down);
        else if (down) LOGW("input: test command input \"%s\" unknown", in.c_str());
    }
}

void RunTestCommands() {
    static const char* path = std::getenv("XBE_TEST_PADS_CMD");
    if (!path || !g_test[0].joy) return;
    static uint64_t last_read = 0;
    static long last_n = -1;
    const uint64_t now = SDL_GetTicks();
    if (g_held.until && now >= g_held.until) {
        ApplyInputs(g_held.inputs, false);
        g_held = {};
    }
    if (now - last_read < 50) return;
    last_read = now;
    FILE* f = std::fopen(path, "r");
    if (!f) return;
    long n = -1;
    char inputs[128] = {};
    double seconds = 0.2;
    int got = std::fscanf(f, "%ld %127s %lf", &n, inputs, &seconds);
    std::fclose(f);
    if (got < 2 || n == last_n) return;
    last_n = n;
    if (g_held.until) ApplyInputs(g_held.inputs, false);
    g_held = {inputs, now + uint64_t(std::clamp(seconds, 0.05, 30.0) * 1000.0)};
    ApplyInputs(g_held.inputs, true);
    LOGI("input: test command %ld %s %.2f", n, inputs, seconds);
}

void RunTestScript();  // below

void TickTestPadsLocked() {
    if (!g_test_count) return;
    RunTestScript();
    RunTestCommands();
}

// the script's steps not yet run; each is "second:pad" then + / - and a button name, or x (unplug) / + alone (plug)
void RunTestScript() {
    static std::string script = [] {
        const char* s = std::getenv("XBE_TEST_PADS_SCRIPT");
        return std::string(s ? s : "");
    }();
    static uint64_t start = SDL_GetTicks();
    while (!script.empty()) {
        size_t end = script.find(',');
        std::string step = script.substr(0, end);
        unsigned sec = 0, pad = 0;
        char rest[32] = {};
        if (std::sscanf(step.c_str(), "%u:%u%31s", &sec, &pad, rest) < 3 || pad < 1 || pad > 4) {
            LOGW("input: test script step \"%s\" not understood", step.c_str());
        } else if (SDL_GetTicks() - start < sec * 1000ull) {
            return;
        } else {
            const int i = int(pad) - 1;
            std::string r = rest;
            if (r == "x") DetachTestPad(i);
            else if (r == "+" && !g_test[i].joy) AttachTestPad(i);
            else if (g_test[i].joy && (r[0] == '+' || r[0] == '-')) {
                SDL_GamepadButton b = SDL_GetGamepadButtonFromString(r.c_str() + 1);
                if (b == SDL_GAMEPAD_BUTTON_INVALID) LOGW("input: test script button \"%s\" unknown", r.c_str() + 1);
                else SDL_SetJoystickVirtualButton(g_test[i].joy, b, r[0] == '+');
            }
            LOGI("input: test script %s", step.c_str());
        }
        script = end == std::string::npos ? std::string() : script.substr(end + 1);
    }
}

void RemovePad(SDL_JoystickID id) {
    for (int i = 0; i < 4; i++) {
        if (!g_pads[i] || SDL_GetGamepadID(g_pads[i]) != id) continue;
        g_left[i] = g_had[i];
        SDL_CloseGamepad(g_pads[i]);
        g_pads[i] = nullptr;
        LOGI("input: controller %d unplugged", i + 1);
    }
}

// once a millisecond at most, however many ports and threads read
void UpdatePads() {
    static uint64_t last = 0;
    uint64_t now = SDL_GetTicks();
    if (!g_sdl || now == last) return;
    last = now;
    TickTestPadsLocked();
    if (g_host_pumps) {
        // SDL_PumpEvents is for the main thread, and draining the queue here would take the
        // window's events (quit, close, focus, keys) from the window loop. SDL_UpdateGamepads
        // may run on any thread and refreshes pad state without touching the queue.
        SDL_UpdateGamepads();
        return;
    }
    SDL_PumpEvents();
    SDL_Event e;
    while (SDL_PeepEvents(&e, 1, SDL_GETEVENT, SDL_EVENT_FIRST, SDL_EVENT_LAST) == 1) {
        if (e.type == SDL_EVENT_GAMEPAD_ADDED) AddPad(e.gdevice.which);
        else if (e.type == SDL_EVENT_GAMEPAD_REMOVED) RemovePad(e.gdevice.which);
        else if (e.type == SDL_EVENT_JOYSTICK_ADDED) NoteJoystick(e.jdevice.which);
    }
}

}  // namespace

void Init(bool host_pumps_events) {
    // Reads come from the guest's threads, so SDL's own thread takes the device notices.
    // Windows backends are SDL's defaults: HIDAPI takes PlayStation and Switch pads, XInput takes Xbox pads (triggers
    // apart), and DirectInput takes every other pad (generic pads, arcade sticks), skipping the XInput ones, so each
    // pad is listed once. Turning XInput and DirectInput off for WGI dropped DirectInput-only pads entirely, and
    // DirectInput alone would claim Xbox pads with both triggers on one axis (college-football-2004#12).
    SDL_SetHint(SDL_HINT_JOYSTICK_THREAD, "1");
    SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
    if (!SDL_Init(SDL_INIT_GAMEPAD)) {
        LOGE("input: SDL failed to start, no controllers: %s", SDL_GetError());
        return;
    }
    int v = SDL_GetVersion();
    LOGI("input: SDL %d.%d.%d", SDL_VERSIONNUM_MAJOR(v), SDL_VERSIONNUM_MINOR(v), SDL_VERSIONNUM_MICRO(v));
    std::lock_guard lock(g_lock);
    g_sdl = true;
    g_host_pumps = host_pumps_events;
    LoadUserMappings();
    StartTestPadsLocked();
    int count = 0;
    if (SDL_JoystickID* ids = SDL_GetJoysticks(&count)) {
        for (int i = 0; i < count; i++) NoteJoystick(ids[i]);
        SDL_free(ids);
    }
    if (SDL_JoystickID* ids = SDL_GetGamepads(&count)) {
        for (int i = 0; i < count; i++) AddPad(ids[i]);
        SDL_free(ids);
    }
}

void StartTestPads() {
    std::lock_guard lock(g_lock);
    StartTestPadsLocked();
}

void TickTestPads() {
    std::lock_guard lock(g_lock);
    TickTestPadsLocked();
}

void StopTestPads() {
    std::lock_guard lock(g_lock);
    for (int i = 0; i < 4; i++) DetachTestPad(i);
    g_held = {};
}

void OnDeviceEvent(uint32_t type, uint32_t which) {
    std::lock_guard lock(g_lock);
    if (!g_sdl) return;
    if (type == SDL_EVENT_GAMEPAD_ADDED) AddPad(SDL_JoystickID(which));
    else if (type == SDL_EVENT_GAMEPAD_REMOVED) RemovePad(SDL_JoystickID(which));
    else if (type == SDL_EVENT_JOYSTICK_ADDED) NoteJoystick(SDL_JoystickID(which));
}

std::atomic<bool> g_withheld{false};
std::atomic<uint32_t> g_until_released{0};  // a bit per port: at rest until let go

void Withhold(bool withhold) {
    g_withheld.store(withhold, std::memory_order_relaxed);
    if (!withhold) g_until_released.store(0xF, std::memory_order_relaxed);
}

namespace {
bool AtRest(const Pad& p) {
    constexpr int kDead = 8000;  // a stick near the middle
    if (p.buttons) return false;
    for (uint8_t a : p.analog)
        if (a > 30) return false;
    for (int16_t v : {p.lx, p.ly, p.rx, p.ry})
        if (v > kDead || v < -kDead) return false;
    return true;
}
}  // namespace

Pad Poll(int port) {
    Pad p = PollPad(port);
    if (port < 0 || port >= 4) return p;
    const uint32_t bit = 1u << port;
    const bool hold = g_withheld.load(std::memory_order_relaxed) ||
                      ((g_until_released.load(std::memory_order_relaxed) & bit) && !AtRest(p));
    if (!hold) {
        g_until_released.fetch_and(~bit, std::memory_order_relaxed);
        return p;
    }
    Pad rest;
    rest.connected = p.connected;
    return rest;
}

Pad PollPad(int port) {
    Pad p;
    {
        std::lock_guard lock(g_lock);
        UpdatePads();
        if (SDL_Gamepad* pad = port >= 0 && port < 4 ? g_pads[port] : nullptr) {
            p.connected = true;
            constexpr SDL_GamepadButton kButtons[] = {
                SDL_GAMEPAD_BUTTON_DPAD_UP,   SDL_GAMEPAD_BUTTON_DPAD_DOWN,  SDL_GAMEPAD_BUTTON_DPAD_LEFT,
                SDL_GAMEPAD_BUTTON_DPAD_RIGHT, SDL_GAMEPAD_BUTTON_START,     SDL_GAMEPAD_BUTTON_BACK,
                SDL_GAMEPAD_BUTTON_LEFT_STICK, SDL_GAMEPAD_BUTTON_RIGHT_STICK};
            for (int i = 0; i < 8; i++) p.buttons |= uint16_t(SDL_GetGamepadButton(pad, kButtons[i]) << i);
            // A B X Y black white
            constexpr SDL_GamepadButton kAnalog[] = {SDL_GAMEPAD_BUTTON_SOUTH, SDL_GAMEPAD_BUTTON_EAST,
                                                     SDL_GAMEPAD_BUTTON_WEST,  SDL_GAMEPAD_BUTTON_NORTH,
                                                     SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER};
            for (int i = 0; i < 6; i++) p.analog[i] = SDL_GetGamepadButton(pad, kAnalog[i]) ? 0xFF : 0;
            auto axis = [&](SDL_GamepadAxis a) { return int(SDL_GetGamepadAxis(pad, a)); };
            // 0 to 32767 into 0 to 255
            p.analog[6] = uint8_t(std::max(axis(SDL_GAMEPAD_AXIS_LEFT_TRIGGER), 0) >> 7);
            p.analog[7] = uint8_t(std::max(axis(SDL_GAMEPAD_AXIS_RIGHT_TRIGGER), 0) >> 7);
            // SDL's sticks have y down
            // not plain negation: -32768 has no positive
            p.lx = int16_t(axis(SDL_GAMEPAD_AXIS_LEFTX));
            p.ly = int16_t(-1 - axis(SDL_GAMEPAD_AXIS_LEFTY));
            p.rx = int16_t(axis(SDL_GAMEPAD_AXIS_RIGHTX));
            p.ry = int16_t(-1 - axis(SDL_GAMEPAD_AXIS_RIGHTY));
        }
    }
    if (app::kGame.pad) app::kGame.pad(port, p);
    return p;
}

// the motors run until set again
void Rumble(int port, uint16_t left, uint16_t right) {
    if (app::kGame.rumble) app::kGame.rumble(port, left, right);
    std::lock_guard lock(g_lock);
    if (port >= 0 && port < 4 && g_pads[port]) SDL_RumbleGamepad(g_pads[port], left, right, 0);
}

}  // namespace input
