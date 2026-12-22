#pragma once
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace input {
struct Pad;
}

// the host side: window, settings
namespace app {

enum class DisplayMode : uint32_t { Fullscreen, Borderless, Windowed };

struct Settings {
    DisplayMode display_mode = DisplayMode::Borderless;
    uint32_t width = 0, height = 0;  // 0 is the desktop mode
    uint32_t render_percent = 100;   // of the output height
    uint32_t fps_cap = 60;           // 0 unlimited
    // 30: the title still takes its steps at the cap, but only frames ending two or more vblanks after the last one
    // shown are drawn and shown (xdk/d3d8.cpp), for a GPU that cannot draw 60 a second. 60 draws every frame.
    uint32_t frame_lock = 60;
    bool vsync = true;
    uint32_t aniso = 0;              // 0 as the game asks; else at least this where the game filters with mips or asks for it
    // Multisampling of the frame-sized colour and depth targets: 0 or 1 draws them as the console did; 2, 4 or 8
    // smooths edges and lines thinner than a pixel
    uint32_t msaa = 0;
    // Temporal upscaling (Vulkan): the frame-sized targets are drawn a fraction of a pixel apart each frame and
    // gathered over frames along the motion of the scene, to the output resolution. Read at start; needs msaa 0 or 1.
    bool temporal_upscaling = false;
    // texture packs (gpu/texture_pack.h): draw textures/<hash>.png in place of the title's own, and write the
    // title's textures to textures/dump for making one. Both off by default; either may change while running.
    bool texture_pack = false;
    bool texture_dump = false;
    // the shape the frame is drawn and shown at: auto is the real output aspect, else 4:3, 16:9, 16:10, 21:9 or 32:9.
    // A chosen shape also sets what the title is told: 4:3 is the console's framing, the others widescreen.
    // Set before the title starts (settings file, launcher); nothing changes it while the title runs.
    std::string aspect_ratio = "auto";
    bool ultrawide = true;  // false: the frame stays 16:9 and every number below is exactly what it was
    std::string join_ip;                   // co-op: a host past the LAN the system link search also asks
    // HDR output (gpu/d3d12.cpp): off never, auto when the window's display is in HDR in Windows, on always
    std::string hdr = "off";
    uint32_t hdr_paper_white = 200;  // nits the game's white is shown at in HDR
    uint32_t hdr_peak = 0;           // nits nothing goes past in HDR, 0 the display's own maximum
    std::string game;  // UTF-8: the game chosen in the launcher (a disc image, a folder or an xbe); "" looks in assets
    // Windows: "vulkan" (the default) or "d3d12", read at start (a change applies on the next launch).
    // Other platforms have only Vulkan; a "renderer" line there is ignored, with a log line.
    std::string renderer = "vulkan";
    // the startup menu's device (Device below): auto detects it, else desktop, tv or handheld
    std::string interface_mode = "auto";
};

// The renderer this run uses: the setting, unless it could not start (main_sdl.cpp), or the host's only one.
enum class Renderer { Vulkan, D3D12 };
Renderer ActiveRenderer();
void SetActiveRenderer(Renderer r);
const char* RendererName(Renderer r);  // "vulkan" or "d3d12", as the settings file has them
// The host window as the OS knows it (an HWND on Windows, the SDL window elsewhere), for a renderer that
// makes its own swap chain on it; null with no window (headless).
void* NativeWindowHandle();
// The ImGui platform layer's NewFrame (SDL3 or Win32), for a renderer that builds the overlay frame.
void UiPlatformNewFrame();

Settings& Get();
void Load();
void Save();
void LogSettings();  // every setting, as the settings file has them
void LogSystem();    // the machine and the settings, at a run's start
// What the machine has, for recommending settings (hardware.cpp): read on the window thread with SDL's video up
// (the launcher's), before the renderer starts. Logged locally; nothing is sent anywhere.
struct Hardware {
    enum class Gpu { Unknown, Discrete, Integrated, Software };
    Gpu gpu = Gpu::Unknown;
    std::string gpu_name;
    uint64_t gpu_mib = 0;  // the largest device-local heap; shared with the system on an integrated GPU
    uint64_t ram_mib = 0;
    uint32_t cpus = 0;     // logical processors
    uint32_t display_w = 0, display_h = 0;  // the primary display in pixels
    float refresh = 0;     // Hz, 0 unknown
    bool steam_deck = false, big_picture = false;
};
Hardware DetectHardware();
// Where the startup menu runs (hardware.cpp): it decides which file browser leads, where it starts and whether the
// window opens full screen. Detected from Steam's and gamescope's environment and the machine's product name, read
// once and logged; Settings::interface_mode overrides it.
enum class Device { Desktop, Tv, DeckGaming, DeckDesktop, Handheld };
Device DetectedDevice();
Device ActiveDevice();             // the setting, else the detected device
const char* DeviceName(Device d);  // "Steam Deck, Gaming Mode"
// a pad-first device: the menu's own browser only (the system's dialog can't be used under gamescope), the
// handheld's places first, and a full-screen window
bool PadFirst(Device d);
uint64_t ThreadCpuNs();  // CPU time the calling thread has used, in ns (diagnostics)
// XBE_PROF_TITLE (Linux): samples the calling thread's instruction pointer every ~1 ms of its CPU time.
// TitleProfileArm targets the calling thread (call it once a frame from the presenting thread);
// TitleProfileDump logs the samples taken since fromNs (steady_clock ns) as module offsets, for nm.
bool TitleProfileOn();
void TitleProfileArm();
void TitleProfileDump(uint64_t fromNs, unsigned frame, double ms);
void ApplyDisplay();  // any thread
struct Mode {
    uint32_t width, height;
};
Mode Desktop();
Mode Output();
// Output() in pixels: on a scaled display (e.g. 125 %) the window is sized in the desktop's
// logical units but drawn at full resolution, so its pixel size is Output() x the density
Mode OutputPixels();
float RenderScale(uint32_t guest_height);
// the output is 3:2 or wider: the console reports a widescreen TV and the frame is shown 16:9, else 4:3 as on a 4:3 TV
bool Widescreen();
// how much wider than 16:9 the frame is rendered, 1 to 4; exactly 1 when ultrawide is off, the output is not
// widescreen, or the chosen aspect is no wider than 16:9. widening moves the viewport offset, never its scale,
// so the extra width is extra world at the sides: Hor+ at an unchanged vertical field of view
float AspectWiden();
// the aspect the frame is presented at: the widened 16:9 on a widescreen output, else 4:3
float TargetAspect();
// Where the last presented frame sits in the window, for overlays drawn over the game (GameInfo::ui): the rectangle
// in window pixels, and the guest frame coordinates at its edges (a widened frame starts left of guest x 0; a
// picture of some rows starts below guest y 0). w is 0 until a frame is presented.
struct Picture {
    float x = 0, y = 0, w = 0, h = 0;
    float gx0 = 0, gy0 = 0, gx1 = 0, gy1 = 0;
};
Picture LastPicture();
void SetPicture(const Picture& p);  // the renderer, at each present

// HDR output: the settings read each present, so a change shows at once without app::ApplyDisplay
enum class HdrMode { Off, Auto, On };
HdrMode HdrWanted();        // the setting, parsed: anything but "auto" and "on" is off
uint32_t PaperWhiteNits();  // the setting, clamped to 80-480 nits, the range Windows offers SDR content in HDR
uint32_t PeakNits();        // the setting, 0 means the display decides, else clamped to 80-10000 nits
// set by the renderer each time the swap chain is made or the window's display changes, read by the UI
struct HdrStatus {
    bool active;                // the swap chain is FP16 scRGB
    bool display_capable;       // the window's display is in HDR in Windows: DXGI reports it in PQ
    uint32_t display_max_nits;  // that display's peak as it reports it, also when HDR is off; 0 unknown
    // never null, lowercase without a full stop: why HDR is off, or, active on a display Windows runs in SDR, why
    // the picture stays at SDR brightness; "" when active on an HDR display
    const char* why;
};
HdrStatus Hdr();
void SetHdr(const HdrStatus&);

std::filesystem::path ExeDir();
// the game in assets (game_files.cpp): its folder and this executable's xbe, from the extracted files or a disc
// image (.iso), which it mounts as D:; false after telling the player what is missing
struct GameFiles {
    std::filesystem::path dir;
    std::vector<uint8_t> xbe;
};
// where: --game on the command line, else Settings::game, else the assets folder found beside the executable
bool FindGame(GameFiles& game);
std::string Sha1Hex(const std::vector<uint8_t>& data);  // lowercase hex
// XBE_SPLIT_IMAGE (app/game_module.cpp): builds the game module from the game's xbe the first time, in the
// module folder beside the executable, then loads it; false after telling the player what went wrong.
// A window (Prepare) shows the build; closing it stops the build and returns false.
bool PrepareGameModule(const GameFiles& game);
// what a disc image, folder or xbe holds, without mounting it or asking anything (the launcher's check)
enum class GameMatch { None, This, Incomplete, Other };  // This: the release this build was made from
struct GameProbe {
    GameMatch match;
    std::filesystem::path name;  // the image or folder the answer is about
    std::string what;            // a few words for the player; for None, the cause when one is known
    std::string fix;             // what the player can do about it, "" when there is nothing to add
};
GameProbe ProbeGame(const std::filesystem::path& where);
std::filesystem::path AssetsDir();  // the assets folder beside the executable or above it, empty without one
std::string GameArgument();  // --game <path> or --game=<path> on the command line, UTF-8; "" without
// paths as UTF-8 text and back, the same on every platform (a narrow std::string is the ANSI code page on Windows)
std::filesystem::path PathFromUtf8(const std::string& utf8);
std::string Utf8(const std::filesystem::path& path);
std::filesystem::path HddDir();  // the emulated hard disk: hdd beside the executable, hddN for --instance N

// The launcher (launcher_sdl.cpp): a window before the game's, where the game's own UI
// (GameInfo::launcher, drawn with ImGui) picks the game and anything else to settle before boot.
struct Launcher {
    bool setup = false;  // the first call, before any frame: add fonts and style; draw nothing
    float width = 0, height = 0;  // the window's size in pixels, each frame
    // a file or folder dialog; the choice, UTF-8, comes back in a later frame through Picked. filters: "iso;xiso"
    void PickFile(const char* filter_name, const char* filters);
    void PickSaveFile(const char* filter_name, const char* filters);  // a file to write, its name chosen
    void PickFolder();
    bool Picked(std::string& path);  // true once with the choice (also "" when the dialog was cancelled)
    void Play();  // leave the launcher and boot the game, from Settings::game when set
    void Quit();  // leave without starting the game
    // Set at setup to handle the window's close button: the host then sets close_requested instead of quitting, and
    // the launcher asks (and clears it). A quit from the system (a shutdown, SIGTERM or SIGINT) still quits at once.
    bool confirm_close = false;
    bool close_requested = false;
    // a file or folder dropped on the window (UTF-8), set by the host for one frame; the launcher takes it
    std::string dropped;
    // false where the system's file dialog can't be used or can open behind the window (a pad-first device, or a TV
    // with the window full screen): the menu then offers only its own browser. Set by the host each frame.
    bool system_picker = true;
    // the host's side
    int state = 0;  // 0 running, 1 play, 2 quit
};
// The first start of a build without the game's code (XBE_SPLIT_IMAGE, app/game_module.cpp): a window up while the
// game is built from the player's disc, drawn by GameInfo::prepare (menu::PrepareFrame with the game's look) or, when
// that is null, by the SDK's own look. Only the drawing is the game's: the window closes when the build ends.
struct Prepare {
    bool setup = false;           // the first call, before any frame: add fonts; draw nothing
    float width = 0, height = 0;  // the window's size in pixels, each frame
    float fraction = 0;           // of the whole build, 0 to 1
    const char* stage = "";       // what it is doing, for the player
    double seconds = 0;           // since the build began
};
// XBE_LAUNCHER_SHOT=<dir> (diagnostic): the picture of a launcher or prepare window as <name>_NNNN.bmp each 30 frames
void LauncherShot(struct SDL_Renderer* renderer, int frame, const char* name);
// false: quit. Not shown when GameInfo::launcher is null, launcher_wanted says no, --game is on the command line,
// XBE_NO_LAUNCHER=1, or SDL's video driver is dummy or offscreen; main does not call it for a relaunch
bool RunLauncher();
int Instance();  // --instance N on the command line, 0 without: a second copy on this PC for system link tests
void* Window();  // HWND
void RequestQuit();  // any thread: leave the way closing the game window does
// boot splash: GameInfo::splash .bmp or .png beside the exe, up before the game window
bool OpenSplash();        // window thread, at launch; false without one, and the game window opens at once
void SplashFirstFrame();  // the game's first Swap: waits out the splash's minimum, then opens the game window
void CloseSplash();       // window thread
void OpenGameWindow(bool apply = true);  // any thread but the window thread's; returns once the window is up
// relaunched: the previous instance keeps its window up until this one has shown its first frames (handover.cpp)
bool StartHandover();   // window thread, at launch; true: the game window starts hidden
bool HandingOver();
void FinishHandover();  // any thread but the window thread's: opens the game window, lets the old instance go

// held around ImGui: the window thread's messages and the renderer's frame
std::recursive_mutex& UiLock();

// The in-game panel (opt-in; a game's GameInfo::ui draws it, menu::PausePanel). While paused the game stands still:
// its clocks, sound and vertical blanks stop, its pads read at rest, and its present holds, showing its last frame
// again with the panel over it. Changes that rebuild the frame's targets (render scale, aspect) wait for the resume.
bool Paused();
void SetPaused(bool paused);  // any thread
// The game window's close button (and Alt+F4) while the game runs, on the window thread: when set and it returns
// true, the close was taken (the panel's quit confirm opened). Null, or false: the window closes.
extern std::function<bool()> close_requested;

// what the game repo defines once
struct Option {  // a setting in the settings file, flag or value
    const char* key;
    bool* flag;
    uint32_t* value;
};
struct GameInfo {
    const wchar_t* title;        // window and splash
    const wchar_t* short_title;  // message boxes
    const wchar_t* name;         // window classes, crash dumps, handover event
    const char* log;             // log prefix
    const char* settings;        // settings file beside the exe
    const wchar_t* splash;       // .bmp or .png beside the exe
    const wchar_t* missing;      // message when neither the game files nor a disc image are found
    std::vector<std::pair<const char*, const char*>> images;  // xbe file name, executable name
    std::vector<Option> options;
    // the settings file's toml::table, for what options cannot hold
    void (*load)(const void* table);
    void (*save)(void* table);
    void (*init)();                // after the settings load, before the window and boot
    void (*launcher)(Launcher&);   // each launcher frame inside an ImGui frame (see Launcher); null: no launcher
    bool (*launcher_wanted)();     // checked before the launcher opens, null means yes (automation says no)
    void (*loaded)();              // image in memory, before its entry runs
    void (*window)(void* hwnd);    // the game window is up, before boot
    // window thread, each message after ImGui's; true returns result instead of the host's handling
    bool (*message)(void* hwnd, uint32_t msg, uintptr_t wp, intptr_t lp, intptr_t* result);
    void (*ui)(double fps);        // each frame inside the ImGui frame, UiLock held
    void (*pad)(int port, input::Pad& pad);  // a polled pad before the game gets it
    void (*rumble)(int port, uint16_t& left, uint16_t& right);
    // The rows of the console's frame that hold picture. A TV overscanned the 480-line signal, so a
    // title could draw a shorter picture inside the frame and no console ever showed the dead rows;
    // a PC window has no overscan and shows them as black bars at the top and bottom. The host
    // presents these rows alone, scaled to the output. Height 0 presents the whole frame.
    uint32_t picture_top = 0, picture_height = 0;
    // the pointer in window coordinates and the right and middle buttons, sampled on
    // the event-loop thread each iteration (SDL_GetMouseState may only be called there). The game
    // caches them for its pad hook. Null: the mouse is not sampled.
    void (*mouse)(float x, float y, bool right, bool middle) = nullptr;
    void (*prepare)(Prepare&) = nullptr;  // each frame of the first start's window (see Prepare); null: the SDK's look
    // the player is in play (not in menus or a load), asked on the title's thread each frame: those seconds are
    // measured for the last game's summary (app/last_game.h). Null: nothing is measured.
    bool (*in_play)() = nullptr;
};
extern const GameInfo kGame;

// sleeps out the rest of the frame for the fps cap
void Pace(uint32_t vblanks = 1);  // the frame limiter: one game frame of vblanks at the cap

}  // namespace app
