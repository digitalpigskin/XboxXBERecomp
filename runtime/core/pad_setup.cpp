// controller setup (pad_setup.h): the SDL side of it, reading an unmapped joystick and saving its mapping
#include "core/pad_setup.h"

#include <filesystem>
#include <fstream>
#include <iterator>

#include <SDL3/SDL.h>

#include "app/app.h"
#include "core/log.h"

namespace input {

namespace {

std::filesystem::path MappingFile() { return app::ExeDir() / "gamecontrollerdb.txt"; }

std::string ReadMappingFile() {
    std::ifstream f(MappingFile(), std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// the GUID as mappings give it: without the checksum of the name SDL keeps in bytes 2 and 3
std::string MappingGuid(SDL_JoystickID id) {
    SDL_GUID guid = SDL_GetJoystickGUIDForID(id);
    guid.data[2] = guid.data[3] = 0;
    char text[33] = {};
    SDL_GUIDToString(guid, text, sizeof text);
    return text;
}

bool InFile(const std::string& file, const std::string& guid) {
    const std::string platform = SDL_GetPlatform();
    for (size_t at = 0; at < file.size();) {
        size_t end = file.find('\n', at);
        if (end == std::string::npos) end = file.size();
        if (MapsPad(file.substr(at, end - at), guid, platform)) return true;
        at = end + 1;
    }
    return false;
}

// wheels, flight sticks and the like aren't offered as the game's controller, nor is anything without buttons for one
bool Offered(SDL_JoystickID id) {
    switch (SDL_GetJoystickTypeForID(id)) {
    case SDL_JOYSTICK_TYPE_UNKNOWN:
    case SDL_JOYSTICK_TYPE_GAMEPAD:
    case SDL_JOYSTICK_TYPE_ARCADE_STICK:
    case SDL_JOYSTICK_TYPE_ARCADE_PAD: break;
    default: return false;
    }
    SDL_Joystick* joy = SDL_OpenJoystick(id);
    if (!joy) return false;
    const bool enough = SDL_GetNumJoystickButtons(joy) >= 4;
    SDL_CloseJoystick(joy);
    return enough;
}

RawPad Read(SDL_Joystick* joy) {
    RawPad p;
    for (int i = 0, n = SDL_GetNumJoystickAxes(joy); i < n; i++) p.axes.push_back(SDL_GetJoystickAxis(joy, i));
    for (int i = 0, n = SDL_GetNumJoystickButtons(joy); i < n; i++) p.buttons.push_back(SDL_GetJoystickButton(joy, i) ? 1 : 0);
    for (int i = 0, n = SDL_GetNumJoystickHats(joy); i < n; i++) p.hats.push_back(SDL_GetJoystickHat(joy, i));
    return p;
}

bool g_look_again = true;  // the list is out of date: a mapping was saved

}  // namespace

// Mappings for controllers SDL does not know, in SDL's format. SDL already reads SDL_GAMECONTROLLERCONFIG (which
// Steam sets with the player's own mappings) at start.
void LoadUserMappings() {
    const std::string path = app::Utf8(MappingFile());
    SDL_IOStream* io = SDL_IOFromFile(path.c_str(), "rb");
    if (!io) return;
    const int n = SDL_AddGamepadMappingsFromIO(io, true);
    if (n < 0) LOGW("input: %s: %s", path.c_str(), SDL_GetError());
    else LOGI("input: %d controller mappings from %s", n, path.c_str());
}

const std::vector<SetupPad>& SetupPads() {
    static std::vector<SetupPad> pads;
    static std::vector<SDL_JoystickID> seen;
    int count = 0;
    SDL_JoystickID* ids = SDL_GetJoysticks(&count);
    std::vector<SDL_JoystickID> now(ids, ids ? ids + count : ids);
    SDL_free(ids);
    if (now == seen && !g_look_again) return pads;
    seen = now, g_look_again = false;
    pads.clear();
    const std::string file = ReadMappingFile();
    for (SDL_JoystickID id : now) {
        const bool mapped = SDL_IsGamepad(id);
        if (mapped ? !InFile(file, MappingGuid(id)) : !Offered(id)) continue;
        const char* name = SDL_GetJoystickNameForID(id);
        pads.push_back({id, name && *name ? name : "Controller", mapped});
        if (!mapped) LOGR("launcher: %s has no mapping: controller setup offered", pads.back().name.c_str());
    }
    return pads;
}

bool PadSetup::Begin(const SetupPad& pad) {
    Close();
    SDL_Joystick* joy = SDL_OpenJoystick(pad.id);
    if (!joy) {
        LOGW("launcher: controller setup: %s", SDL_GetError());
        return false;
    }
    joy_ = joy, id_ = pad.id, name = pad.name;
    state = State::Asking, step = 0, note.clear(), held = false;
    binds.assign(size_t(kSetupStepCount), {});
    capture_.Start(Read(joy));
    last_ = SDL_GetTicks();
    LOGR("launcher: controller setup: %s, %d buttons, %d axes, %d hats", name.c_str(), SDL_GetNumJoystickButtons(joy),
         SDL_GetNumJoystickAxes(joy), SDL_GetNumJoystickHats(joy));
    return true;
}

void PadSetup::Update() {
    if (state != State::Asking) return;
    SDL_Joystick* joy = static_cast<SDL_Joystick*>(joy_);
    if (!SDL_JoystickConnected(joy)) {
        LOGR("launcher: controller setup: %s unplugged", name.c_str());
        Close();
        state = State::Lost;
        return;
    }
    const uint64_t now = SDL_GetTicks();
    const int ms = int(now - last_);
    last_ = now;
    const SetupStep& s = kSetupSteps[step];
    Bind got;
    const bool done = capture_.Update(Read(joy), s.want, ms, got);
    held = capture_.Held();
    if (!done) return;
    if (got.kind == Bind::Kind::None) {
        note = "That was a button, not a stick. Try again, or skip it.";
        return;
    }
    for (int i = 0; i < step; i++)
        if (binds[size_t(i)].Overlaps(got)) {
            note = "That one is already in use. Try another, or skip it.";
            return;
        }
    LOGR("launcher: controller setup: %s = %s", s.sdl, got.Text().c_str());
    note.clear();
    binds[size_t(step)] = got;
    if (++step == kSetupStepCount) Finish();
}

void PadSetup::Skip() {
    if (state != State::Asking) return;
    note.clear();
    binds[size_t(step)] = {};
    capture_.Next();
    if (++step == kSetupStepCount) Finish();
}

void PadSetup::Previous() {
    if (state != State::Asking || step == 0) return;
    note.clear();
    binds[size_t(--step)] = {};
    capture_.Next();
}

void PadSetup::Cancel() {
    Close();
    state = State::Idle;
}

void PadSetup::Finish() {
    bool any = false;
    for (const Bind& b : binds) any = any || b.kind != Bind::Kind::None;
    if (!any) {  // every one skipped: nothing to save
        LOGR("launcher: controller setup: nothing set");
        Cancel();
        return;
    }
    const std::string guid = MappingGuid(id_), platform = SDL_GetPlatform();
    const std::string line = MappingLine(guid, name, binds, platform);
    const std::string file = WithMapping(ReadMappingFile(), line, guid, platform);
    // written beside the old file and moved over it, so a full disk or a crash can't lose the other mappings
    std::filesystem::path tmp = MappingFile();
    tmp += ".tmp";
    std::error_code ec;
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f << file;
        f.close();
        if (!f) ec = std::make_error_code(std::errc::io_error);
    }
    if (!ec) std::filesystem::rename(tmp, MappingFile(), ec);
    if (ec) LOGW("launcher: controller setup: gamecontrollerdb.txt not written: %s", ec.message().c_str());
    // the pad works from here on, saved or not: SDL reports it as a gamepad and the launcher takes its presses
    const bool added = SDL_AddGamepadMapping(line.c_str()) >= 0;
    if (!added) LOGW("launcher: controller setup: SDL refused the mapping: %s", SDL_GetError());
    LOGR("launcher: controller setup: %s", line.c_str());
    Close();
    g_look_again = true;
    state = added && !ec ? State::Done : State::Failed;
}

void PadSetup::Close() {
    if (joy_) SDL_CloseJoystick(static_cast<SDL_Joystick*>(joy_));
    joy_ = nullptr;
    held = false;
}

}  // namespace input
