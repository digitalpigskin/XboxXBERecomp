#pragma once
// The startup menu's building blocks (the Recomp Menu System): a game's menu before the game starts, drawn with
// ImGui's draw lists on a 960 x 540 canvas scaled to the window. The SDK draws Home, Settings, Graphics, the
// recommended-settings offer and the exit sequence; a game supplies its look (menu::Theme, a backdrop and a title
// lockup), its rules for recommended settings, extra Home items and screens of its own, through menu::Game.
// A game's GameInfo::launcher calls menu::Frame(launcher, game) every frame.
#include <imgui.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

#include "app/app.h"

namespace menu_fonts {  // sdk/res/fonts, SIL Open Font License 1.1; compiled in by cmake/XbeRecomp.cmake
extern const uint8_t BarlowCondensed_BoldItalic[];
extern const size_t BarlowCondensed_BoldItalic_size;
extern const uint8_t BarlowCondensed_SemiBoldItalic[];
extern const size_t BarlowCondensed_SemiBoldItalic_size;
extern const uint8_t BarlowCondensed_SemiBold[];
extern const size_t BarlowCondensed_SemiBold_size;
extern const uint8_t BarlowCondensed_Bold[];
extern const size_t BarlowCondensed_Bold_size;
extern const uint8_t Barlow_Regular[];
extern const size_t Barlow_Regular_size;
extern const uint8_t Barlow_Medium[];
extern const size_t Barlow_Medium_size;
}  // namespace menu_fonts

namespace menu {

// the canvas, in the design's units: scaled to fit the window and centred; the backdrop and the hint band at the
// foot fill the whole window
constexpr float kW = 960, kH = 540;
constexpr float kBand = 64;                      // the hint band
constexpr float kPanelBottom = kH - kBand - 32;  // panels end this far above the band
// type sizes (the design's display-l, menu-item, row, body, eyebrow and caption styles)
constexpr float kTitlePx = 44, kMenuPx = 32, kRowPx = 20, kBodyPx = 16, kEyebrowPx = 13, kCaptionPx = 12;

// a theme's colour tokens (the design system's tokens.json)
struct Theme {
    ImU32 bg, surface, raised, hairline, ink, ink_faint, accent, accent_ink, brand, brand2, good, bad, warn, scrim;
};

struct Canvas {
    ImDrawList* dl = nullptr;
    ImVec2 origin{0, 0};
    float s = 1, win_w = kW, win_h = kH;
    ImVec2 P(float x, float y) const { return {origin.x + x * s, origin.y + y * s}; }
    float S(float v) const { return v * s; }
};
extern Canvas canvas;

struct Fonts {
    ImFont* title = nullptr;   // Barlow Condensed SemiBold: screen titles, menu entries, eyebrows, keys
    ImFont* heavy = nullptr;   // Barlow Condensed Bold: a title lockup
    ImFont* number = nullptr;  // Barlow Condensed Bold Italic: a lockup's number
    ImFont* body = nullptr;    // Barlow Regular: descriptions
    ImFont* medium = nullptr;  // Barlow Medium: rows and values
};
extern Fonts fonts;

const Theme& CurrentTheme();

// ---- drawing ----
ImU32 Alpha(ImU32 col, float a);
void Text(ImFont* f, float px, float x, float y, ImU32 col, const std::string& t, float wrap = 0);
float TextWidth(ImFont* f, float px, const std::string& t);
float WrappedHeight(ImFont* f, float px, const std::string& t, float wrap);  // lines wrapped to a width
std::string Upper(std::string s);
void Glow(ImVec2 centre, ImVec2 radius, ImU32 col, float strength);  // a soft glow: stacked ellipses
void Eyebrow(float x, float y, const std::string& t, ImU32 col = 0);  // small capitals; 0: the theme's ink_faint
void DrawTitle(const std::string& title, const std::string& crumb = "Home");  // a screen's title and trail

struct Hint {
    char button;      // A, B, X, Y, or '<' for left and right
    const char* key;  // the keyboard's key for it, or nullptr
    const char* label;
};
// The hint band: one hint per action, the pad's button and the keyboard's key side by side ("A / Enter"), the
// action named once underneath. The first hint is the primary action. A dialog's hints replace the screen's.
void DrawBar(std::initializer_list<Hint> hints, bool dialog = false);

struct Item {
    std::string label;
    bool enabled = true;
    std::string value;  // a setting's value: shown at the right, changed with left and right
};
enum class Style { Home, Rows };
// Home's menu column (Style::Home) or a panel of setting rows (Style::Rows). Returns the item chosen this frame, or
// -1; a row with a value is also chosen by left and right, and Dir() says which way.
int Menu(int& focus, const std::vector<Item>& items, bool input, Style style = Style::Rows);
int Dir();  // the direction of the last choice: -1 from left, else +1

// the panel at the right: a small heading and lines of text; bold lines are the facts, plain ones explain
struct Line {
    std::string text;
    ImU32 col = 0;  // 0: the theme's ink_faint (ink for a bold line)
    bool bold = false;
};
void Panel(const std::string& heading, const std::vector<Line>& lines, float x = 600, float w = 312);

// ---- input ----
bool Key(std::initializer_list<ImGuiKey> keys);      // pressed, with repeat
bool KeyOnce(std::initializer_list<ImGuiKey> keys);  // pressed, without repeat
bool Clicked(char button);                           // a click on that button's hint, this frame
bool Back(bool input);                               // B, Esc or Backspace

// a setting changed: saved to the settings file at once, logged and shown with a "Saved" toast
void SaveNow(const char* what);

// ---- screens ----
// the screen shown: Home, the SDK's own (negative), or a game's (1 and up)
constexpr int kHome = 0, kSettings = -1, kGraphics = -2, kFirstRun = -3, kDetect = -4;
extern int screen;

// recommended settings for a machine, from the game's table of rules
struct Recommendation {
    app::DisplayMode display = app::DisplayMode::Borderless;
    uint32_t render_percent = 100, msaa = 0, aniso = 0, frame_lock = 60;
    bool vsync = true;
    std::string basis;  // where the values come from, in a line
};
// A rule: the first that matches the machine gives the values. A row whose basis says it wasn't measured is a
// starting guess.
struct Rule {
    enum class Machine { SteamDeck, Discrete, Integrated, Any } machine = Machine::Any;
    uint64_t min_gpu_mib = 0;    // at least this much graphics memory (0: any)
    uint32_t max_display_h = 0;  // a display at most this many lines tall (0: any)
    Recommendation values;
};
struct Rules {
    std::vector<Rule> rows;  // the first match wins; none: the defaults with no_match as the basis
    std::string no_match;
    uint64_t low_ram_mib = 0;  // under this much memory, anti-aliasing is capped
    uint32_t low_ram_max_msaa = 0;
};
Recommendation Recommend(const Rules& rules, const app::Hardware& hw);

// an entry on Home between Play and Settings: a game's own screen or action
struct HomeItem {
    std::string label;
    std::function<bool()> enabled;            // null: always
    std::string heading;                      // the panel's heading while it has the focus
    std::function<std::vector<Line>()> lines;  // the panel's lines
    std::function<void()> chosen;
};

struct Game {
    Theme theme;
    std::function<void()> backdrop;                                   // over the whole window; null: the theme's bg
    std::function<void(float x, float y, const char* eyebrow)> lockup;  // the title lockup on Home and the first start
    bool* show_fps = nullptr;          // the game's frame rate counter setting
    bool* hardware_checked = nullptr;  // the first-start offer has been answered (a game setting)
    Rules rules;
    std::string msaa_text, aniso_text;  // Graphics: what anti-aliasing and texture filtering do in this game
    // Home: Play, the game's items, Settings, Graphics, Exit
    std::function<bool()> play_enabled;
    std::function<std::vector<Line>()> play_status;  // the Play panel's first lines (is the game found)
    std::function<std::vector<Line>()> play_extra;   // its last lines
    std::function<void(app::Launcher&)> play;
    std::vector<HomeItem> items;
    std::function<void(app::Launcher&)> setup;  // the first call, after the fonts
    std::function<void(app::Launcher&)> poll;   // every frame, before drawing: finished work, dialog answers
    std::function<bool()> busy;                 // input waits (a slow step or a system dialog)
    std::function<bool()> ready;                // the game is found: the first-start offer may open
    std::function<void(app::Launcher&, int screen, bool input)> draw;  // a screen of the game's (1 and up)
};

// the whole menu, one frame: GameInfo::launcher's body
void Frame(app::Launcher& l, const Game& g);

}  // namespace menu
