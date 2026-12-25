// The launcher (app.h): a window of its own before the game's, drawn by the game's GameInfo::launcher with ImGui
// on SDL's 2D renderer, so nothing of the Vulkan backend starts until the player chooses to play. When it closes,
// its window, renderer and ImGui context are gone and main goes on exactly as without it.
#include <SDL3/SDL.h>

#include <imgui.h>

#include "app/imgui_frame.h"
#include <backends/imgui_impl_sdl3.h>
#include <backends/imgui_impl_sdlrenderer3.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "core/input.h"
#include "core/pad_setup.h"
#include "app/app.h"
#include "core/log.h"

namespace app {

namespace {

SDL_Window* g_launcher_window = nullptr;

// SDL's dialogs answer on any thread (on Windows another one): the answer is kept here and taken by the
// next frame on the launcher's thread
std::mutex g_pick_mutex;
bool g_pick_ready = false, g_pick_open = false;
std::string g_pick_path;
SDL_DialogFileFilter g_filter;
std::string g_filter_name, g_filter_pattern;

void SDLCALL OnPicked(void*, const char* const* files, int) {
    std::lock_guard<std::mutex> lock(g_pick_mutex);
    g_pick_path = files && files[0] ? files[0] : "";
    if (!files) LOGW("launcher: file dialog failed: %s", SDL_GetError());
    g_pick_ready = true;
    g_pick_open = false;
}

// XBE_LAUNCHER_KEYS (diagnostic, off by default): a comma list of keys (up, down, left, right, a, b) or pad buttons
// (pad_up, pad_down, pad_left, pad_right, pad_a, pad_b, pad_x, pad_y, pad_lb, pad_rb), click:X:Y (window units),
// close (the window's close button), drop:PATH (a file or folder dropped on the window; no commas in PATH), or a
// touch: tap:X:Y, or swipe:X:Y1:Y2 (a drag from Y1 to Y2); wheel:N turns the mouse wheel N notches
// pressed one each 20 frames
// from frame 60, to drive the launcher without a desktop
void ScriptedKeys(int frame) {
    static std::vector<std::string> keys = [] {
        std::vector<std::string> out;
        const char* v = std::getenv("XBE_LAUNCHER_KEYS");  // e.g. down,a,pad_b
        std::string list = v ? v : "", cur;
        for (char ch : list + ",")
            if (ch == ',') {
                if (!cur.empty()) out.push_back(cur);
                cur.clear();
            } else {
                cur += ch;
            }
        return out;
    }();
    if (keys.empty()) return;
    // ImGui drops pad buttons while the backend reports no pad; the scripted presses stand in for one
    ImGui::GetIO().BackendFlags |= ImGuiBackendFlags_HasGamepad;
    if (frame < 60) return;
    const size_t i = size_t((frame - 60) / 20);
    if (i >= keys.size()) return;
    const std::string& k = keys[i];
    const int at = (frame - 60) % 20;  // the frame within this key's 20
    // tap:X:Y, a touch at X,Y in window units; swipe:X:Y1:Y2, a finger down at Y1, moved to Y2 over 15 frames
    // and lifted. Sent as a touch screen's pointer, as SDL turns a finger into one.
    if (k.rfind("tap:", 0) == 0 || k.rfind("swipe:", 0) == 0) {
        const bool swipe = k[0] == 's';
        float x = 0, y1 = 0, y2 = 0;
        const int got = std::sscanf(k.c_str() + (swipe ? 6 : 4), "%f:%f:%f", &x, &y1, &y2);
        if (got < 2 || (swipe && got < 3)) return;
        if (!swipe) y2 = y1;
        ImGuiIO& io = ImGui::GetIO();
        io.ConfigInputTrickleEventQueue = false;
        if (at > 16) return;
        io.AddMouseSourceEvent(ImGuiMouseSource_TouchScreen);
        io.AddMousePosEvent(x, y1 + (y2 - y1) * float(std::min(at, 15)) / 15.0f);
        io.AddMouseButtonEvent(0, at < 16);
        return;
    }
    if (at > 1) return;
    // keyboard names, or pad_ names for the pad's buttons as ImGui sees them
    static const std::pair<const char*, ImGuiKey> kNames[] = {
        {"up", ImGuiKey_UpArrow}, {"down", ImGuiKey_DownArrow}, {"left", ImGuiKey_LeftArrow}, {"right", ImGuiKey_RightArrow},
        {"a", ImGuiKey_Enter}, {"b", ImGuiKey_Escape}, {"space", ImGuiKey_Space}, {"backspace", ImGuiKey_Backspace},
        {"pad_up", ImGuiKey_GamepadDpadUp}, {"pad_down", ImGuiKey_GamepadDpadDown},
        {"pad_left", ImGuiKey_GamepadDpadLeft}, {"pad_right", ImGuiKey_GamepadDpadRight}, {"pad_a", ImGuiKey_GamepadFaceDown},
        {"pad_b", ImGuiKey_GamepadFaceRight}, {"pad_x", ImGuiKey_GamepadFaceLeft}, {"pad_y", ImGuiKey_GamepadFaceUp},
        {"pad_lb", ImGuiKey_GamepadL1}, {"pad_rb", ImGuiKey_GamepadR1}};
    // close: the window's close button
    if (k == "close") {
        if ((frame - 60) % 20 == 0 && g_launcher_window) {
            SDL_Event ev{};
            ev.type = SDL_EVENT_WINDOW_CLOSE_REQUESTED;
            ev.window.windowID = SDL_GetWindowID(g_launcher_window);
            SDL_PushEvent(&ev);
        }
        return;
    }
    // drop:PATH, a file or folder dropped on the window
    if (k.rfind("drop:", 0) == 0) {
        if ((frame - 60) % 20 == 0 && g_launcher_window) {
            SDL_Event ev{};
            ev.type = SDL_EVENT_DROP_FILE;
            ev.drop.windowID = SDL_GetWindowID(g_launcher_window);
            static std::string path;  // SDL reads it when the event is polled, later this frame
            path = k.substr(5);
            ev.drop.data = path.c_str();
            SDL_PushEvent(&ev);
        }
        return;
    }
    // wheel:N, the mouse wheel turned N notches (negative: down, toward the list's end)
    if (k.rfind("wheel:", 0) == 0) {
        if (at == 0) ImGui::GetIO().AddMouseWheelEvent(0, std::strtof(k.c_str() + 6, nullptr));
        return;
    }
    // click:X:Y, a left click at X,Y in window units
    if (k.rfind("click:", 0) == 0) {
        float x = 0, y = 0;
        if (std::sscanf(k.c_str() + 6, "%f:%f", &x, &y) == 2) {
            // the backend sends the real pointer each frame; this comes after it, and with the queue not
            // trickled the move and the press land in the same frame
            ImGuiIO& io = ImGui::GetIO();
            io.ConfigInputTrickleEventQueue = false;
            io.AddMousePosEvent(x, y);
            io.AddMouseButtonEvent(0, (frame - 60) % 20 == 0);
        }
        return;
    }
    ImGuiKey key = ImGuiKey_None;
    for (const auto& [name, k2] : kNames)
        if (k == name) key = k2;
    if (key == ImGuiKey_None) return;
    ImGui::GetIO().AddKeyEvent(key, (frame - 60) % 20 == 0);
}

void Shot(SDL_Renderer* renderer, int frame) { LauncherShot(renderer, frame, "launcher"); }

// XBE_LAUNCHER_PICK (diagnostic, off by default): paths separated by '|' answered to the launcher's file and
// folder dialogs in turn, instead of showing them; for testing without a desktop
bool ScriptedPick() {
    static std::vector<std::string> picks = [] {
        std::vector<std::string> out;
        const char* v = std::getenv("XBE_LAUNCHER_PICK");  // e.g. /games/disc.iso|/tmp/roster.csv
        std::string list = v ? v : "", cur;
        for (char ch : list + "|")
            if (ch == '|') {
                if (!cur.empty()) out.push_back(cur);
                cur.clear();
            } else {
                cur += ch;
            }
        return out;
    }();
    static size_t next = 0;
    if (next >= picks.size()) return false;
    std::lock_guard<std::mutex> lock(g_pick_mutex);
    g_pick_path = picks[next++];
    g_pick_ready = true;
    LOGR("launcher: scripted pick %s", g_pick_path.c_str());
    return true;
}

bool Wanted() {
    if (!kGame.launcher) return false;
    if (!GameArgument().empty()) return false;
    // XBE_NO_LAUNCHER=1: straight into the game, as with --game
    if (const char* v = std::getenv("XBE_NO_LAUNCHER"); v && *v == '1') return false;
    // a headless run (XBE_HEADLESS, or the older NCAA_HEADLESS) never shows the launcher
    if (std::getenv("XBE_HEADLESS") || std::getenv("NCAA_HEADLESS")) return false;
    if (const char* d = std::getenv("SDL_VIDEODRIVER"); d && (std::strcmp(d, "dummy") == 0 || std::strcmp(d, "offscreen") == 0))
        return false;
    return !kGame.launcher_wanted || kGame.launcher_wanted();
}

}  // namespace

void Launcher::PickFile(const char* filter_name, const char* filters) {
    if (ScriptedPick()) return;
    {
        std::lock_guard<std::mutex> lock(g_pick_mutex);
        if (g_pick_open) return;
        g_pick_open = true;
        g_filter_name = filter_name ? filter_name : "";
        g_filter_pattern = filters ? filters : "";
        g_filter = {g_filter_name.c_str(), g_filter_pattern.c_str()};
    }
    SDL_ShowOpenFileDialog(OnPicked, nullptr, g_launcher_window, filters ? &g_filter : nullptr, filters ? 1 : 0,
                           nullptr, false);
}

void Launcher::PickSaveFile(const char* filter_name, const char* filters) {
    if (ScriptedPick()) return;
    {
        std::lock_guard<std::mutex> lock(g_pick_mutex);
        if (g_pick_open) return;
        g_pick_open = true;
        g_filter_name = filter_name ? filter_name : "";
        g_filter_pattern = filters ? filters : "";
        g_filter = {g_filter_name.c_str(), g_filter_pattern.c_str()};
    }
    SDL_ShowSaveFileDialog(OnPicked, nullptr, g_launcher_window, filters ? &g_filter : nullptr, filters ? 1 : 0, nullptr);
}

void Launcher::PickFolder() {
    if (ScriptedPick()) return;
    {
        std::lock_guard<std::mutex> lock(g_pick_mutex);
        if (g_pick_open) return;
        g_pick_open = true;
    }
    SDL_ShowOpenFolderDialog(OnPicked, nullptr, g_launcher_window, nullptr, false);
}

bool Launcher::Picked(std::string& path) {
    std::lock_guard<std::mutex> lock(g_pick_mutex);
    if (!g_pick_ready) return false;
    g_pick_ready = false;
    path = std::move(g_pick_path);
    return true;
}

void Launcher::Play() { state = 1; }
void Launcher::Quit() { state = 2; }

// XBE_LAUNCHER_SHOT=<dir> (diagnostic, off by default): the launcher's picture as launcher_NNNN.bmp each 30 frames
// (and the first start's window as prepare_NNNN.bmp)
void LauncherShot(SDL_Renderer* renderer, int frame, const char* what) {
    static const char* dir = std::getenv("XBE_LAUNCHER_SHOT");  // a folder for the BMPs
    if (!dir || !*dir || frame % 30) return;
    SDL_Surface* s = SDL_RenderReadPixels(renderer, nullptr);
    if (!s) return;
    char name[64];
    std::snprintf(name, sizeof name, "/%s_%04d.bmp", what, frame);
    SDL_SaveBMP(s, (std::string(dir) + name).c_str());
    SDL_DestroySurface(s);
}

bool RunLauncher() {
    if (!Wanted()) return true;
    // a pad drives the launcher even when its window is not focused (started from a pad-first front end), as in the game
    SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
    if (!SDL_InitSubSystem(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD)) {
        LOGW("launcher: SDL failed to start (%s), going straight to the game", SDL_GetError());
        return true;
    }
    input::LoadUserMappings();  // before the pads are listed, so a pad set up earlier drives the launcher
    input::StartTestPads();  // testing only (XBE_TEST_PADS)
    // the size of the game window's default, 16:9 at two thirds of the desktop's height
    int w = 1280, h = 720;
    if (const SDL_DisplayMode* mode = SDL_GetDesktopDisplayMode(SDL_GetPrimaryDisplay()); mode && mode->h > 0) {
        h = mode->h * 2 / 3;
        w = h * 16 / 9;
    }
    std::string title = Utf8(std::filesystem::path(kGame.title));
    SDL_Window* window = SDL_CreateWindow(title.c_str(), w, h, SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_HIDDEN);
    SDL_Renderer* renderer = window ? SDL_CreateRenderer(window, nullptr) : nullptr;
    if (!renderer) {
        LOGW("launcher: no window (%s), going straight to the game", SDL_GetError());
        if (window) SDL_DestroyWindow(window);
        SDL_QuitSubSystem(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD);
        return true;
    }
    SDL_SetRenderVSync(renderer, 1);
    SDL_SetWindowPosition(window, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED);
    // a TV or a pad-first device: the whole screen (Settings, Interface: Desktop gives a window)
    Device device = ActiveDevice();
    LOGR("launcher: interface %s (setting %s)", DeviceName(device), Get().interface_mode.c_str());
    auto full_screen = [](Device d) { return d == Device::Tv || PadFirst(d); };
    if (full_screen(device)) SDL_SetWindowFullscreen(window, true);
    g_launcher_window = window;
    LOGR("launcher: open (%s renderer)", SDL_GetRendererName(renderer));

    IMGUI_CHECKVERSION();
    ImGuiContext* context = ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad;
    ImGui_ImplSDL3_InitForSDLRenderer(window, renderer);
    ImGui_ImplSDLRenderer3_Init(renderer);
    ImGui_ImplSDL3_SetGamepadMode(ImGui_ImplSDL3_GamepadMode_AutoAll);  // every pad, not only the first SDL lists

    Launcher launcher;
    int pw = 0, ph = 0;
    SDL_GetWindowSizeInPixels(window, &pw, &ph);
    launcher.width = float(pw), launcher.height = float(ph);
    launcher.setup = true;
    kGame.launcher(launcher);
    launcher.setup = false;
    // SDL turns closing the last window into a quit; with confirm_close the launcher answers the close itself
    if (launcher.confirm_close) SDL_SetHint(SDL_HINT_QUIT_ON_LAST_WINDOW_CLOSE, "0");
    SDL_ShowWindow(window);

    for (int frame = 0; launcher.state == 0; frame++) {
        // the system's dialog: not on a pad-first device, and on a TV only while windowed (it can open behind)
        // and the window follows a change of the Interface setting
        {
            const Device d = ActiveDevice();
            if (d != device) {
                if (full_screen(d) != full_screen(device)) SDL_SetWindowFullscreen(window, full_screen(d));
                LOGR("launcher: interface %s", DeviceName(d));
                device = d;
            }
            const bool full = (SDL_GetWindowFlags(window) & SDL_WINDOW_FULLSCREEN) != 0;
            launcher.system_picker = !PadFirst(d) && !(d == Device::Tv && full);
        }
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            ImGui_ImplSDL3_ProcessEvent(&e);
            if (e.type == SDL_EVENT_GAMEPAD_ADDED) {
                const char* name = SDL_GetGamepadNameForID(e.gdevice.which);
                LOGR("launcher: pad %u: %s", unsigned(e.gdevice.which), name ? name : "(unnamed)");
            }
            if (e.type == SDL_EVENT_QUIT) launcher.state = 2;
            if (e.type == SDL_EVENT_DROP_FILE && e.drop.data) {  // the last of several dropped at once wins
                launcher.dropped = e.drop.data;
                LOGR("launcher: dropped %s", launcher.dropped.c_str());
            }
            if (e.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED && e.window.windowID == SDL_GetWindowID(window)) {
                if (launcher.confirm_close) launcher.close_requested = true;
                else launcher.state = 2;
            }
        }
        if (SDL_GetWindowFlags(window) & SDL_WINDOW_MINIMIZED) {
            SDL_Delay(16);
            continue;
        }
        SDL_GetWindowSizeInPixels(window, &pw, &ph);
        launcher.width = float(pw), launcher.height = float(ph);
        ImGui_ImplSDLRenderer3_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ScriptedKeys(frame);
        input::TickTestPads();
        app::ImGuiNewFrame();  // app/imgui_frame.h
        kGame.launcher(launcher);
        launcher.dropped.clear();
        ImGui::Render();
        // ImGui works in window units; the renderer draws in pixels
        SDL_SetRenderScale(renderer, io.DisplayFramebufferScale.x, io.DisplayFramebufferScale.y);
        SDL_SetRenderDrawColor(renderer, 0, 0, 0, 255);
        SDL_RenderClear(renderer);
        ImGui_ImplSDLRenderer3_RenderDrawData(ImGui::GetDrawData(), renderer);
        Shot(renderer, frame);
        SDL_RenderPresent(renderer);
    }
    const bool play = launcher.state == 1;
    LOGR("launcher: %s", play ? "play" : "quit");
    SDL_ResetHint(SDL_HINT_QUIT_ON_LAST_WINDOW_CLOSE);  // the game window's host sets its own (main_sdl.cpp)

    ImGui_ImplSDLRenderer3_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext(context);
    g_launcher_window = nullptr;
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    input::StopTestPads();
    SDL_QuitSubSystem(SDL_INIT_GAMEPAD);  // video stays up: main's SDL_Init comes next
    if (play) Save();
    return play;
}

}  // namespace app
