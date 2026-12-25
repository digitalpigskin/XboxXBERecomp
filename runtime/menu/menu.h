#pragma once
// The startup menu's building blocks (the Recomp Menu System): a game's menu before the game starts, drawn with
// ImGui's draw lists on a 960 x 540 canvas scaled to the window. The SDK draws Home, Choose Game, the file browser,
// Settings, Graphics, the recommended-settings offer and the exit sequence; a game supplies its look (menu::Theme, a
// backdrop and a title lockup), its rules for recommended settings, extra Home items, browse modes and screens of its
// own, through menu::Game and menu::BrowseMode.
// A game's GameInfo::launcher calls menu::Frame(launcher, game) every frame.
#include <imgui.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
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
constexpr float kPanelWrap = 312 - 2 * 22;       // the text width of a Panel at its default width
// type sizes (the design's display-l, menu-item, row, body, eyebrow and caption styles)
constexpr float kTitlePx = 44, kMenuPx = 32, kRowPx = 20, kBodyPx = 16, kEyebrowPx = 13, kCaptionPx = 12;

// a theme's colour tokens (the design system's tokens.json), and its type's spacing
struct Theme {
    ImU32 bg, surface, raised, hairline, ink, ink_faint, accent, accent_ink, brand, brand2, good, bad, warn, scrim;
    float eyebrow_tracking = 0;  // the small capitals' letter-spacing, a fraction of their size (0: none)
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
// a path broken into lines that fit a width, after its separators where it can: ImGui's wrap breaks only at spaces,
// so a path without them was cut mid-name
std::string PathLines(ImFont* f, float px, const std::string& path, float wrap);
std::string Upper(std::string s);
// a soft glow with no edge: alpha `strength` at the centre, falling as (1 - r)^2 to nothing at the rim
void Glow(ImVec2 centre, ImVec2 radius, ImU32 col, float strength);
// text with its letters spaced apart by a fraction of the size; returns the x after the last letter and its space
float Tracked(ImFont* f, float px, float x, float y, ImU32 col, const std::string& t, float tracking);
void Eyebrow(float x, float y, const std::string& t, ImU32 col = 0);  // small capitals; 0: the theme's ink_faint
// a screen's title. crumb is no longer drawn (B and the hint band say how to go back); kept for old callers
void DrawTitle(const std::string& title, const std::string& crumb = "");

struct Hint {
    char button;      // A, B, X, Y, '<' for left and right, or 'P' for the shoulder buttons (a page)
    const char* key;  // the keyboard's key for it, or nullptr
    const char* label;
};
// The hint band: one hint per action, the button of the input used last (PadLast: the pad's "A", else the keyboard's
// "Enter"), the action named underneath. The first hint is the primary action. A dialog's hints replace the screen's.
void DrawBar(std::initializer_list<Hint> hints, bool dialog = false);
// a pad was the last input (a press), not the keyboard or mouse; before any input, true on a TV or pad-first device
bool PadLast();
// a short note at the right of the hint band ("Saved automatically"), said once instead of in every panel
void DrawNote(const char* text);

struct Item {
    std::string label;
    bool enabled = true;
    std::string value;  // a setting's value: shown at the right, changed with left and right
    bool apart = false;  // an action among settings ("Recommended settings"): a rule above it sets it apart
    const char* tag = nullptr;  // a small word after the label ("After restart"); null: none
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
// the pointer moved this frame: by the player, not because the window changed size (a display mode change) or moved
// under a still pointer, which would otherwise move the focus to whatever row is now under it
bool MouseMoved();

// a setting changed: saved to the settings file at once, logged and shown with a "Saved" toast
void SaveNow(const char* what);

// ---- screens ----
// the screen shown: Home, the SDK's own (negative), or a game's (1 and up)
constexpr int kHome = 0, kSettings = -1, kGraphics = -2, kFirstRun = -3, kDetect = -4, kChooseGame = -5, kBrowse = -6,
              kController = -7;
extern int screen;

// ---- choosing files: the browser, which a pad can drive; the system's dialog is one button away (Y / F3) ----
// A mode is what a pick is for: the files it shows and what happens to the choice. The game's disc image is the
// SDK's own mode (Choose Game); a game adds its own, kept alive for as long as the menu runs.
struct BrowseMode {
    std::string title, crumb;             // the screen's title and its trail ("Home · Rosters")
    std::vector<std::string> extensions;  // the files shown, upper case with the dot (".CSV"); none: folders only
    // of those files, the ones to show; none: all of them
    std::function<bool(const std::filesystem::path&)> shown;
    std::string choose_label;             // an entry, last in every folder, that chooses the folder itself; "": none
    std::string choose_hint;              // a word on what choose_label is for, at its right ("For extracted files")
    // a file's kind by its extension, at its row's right ({".ISO", "Disc image"}); none: no word
    std::vector<std::pair<std::string, std::string>> kinds;
    std::string help;                     // the panel's line on what to choose
    std::string history;                  // modes with the same history start in the same last folder
    std::string dialog_name, dialog_filters;  // the system's dialog: the kind's name and its filters ("csv")
    bool dialog_save = false;                 // the dialog asks for a file to write
    // the choice, UTF-8: a file, or a folder through choose_label; from the dialog it may be a file not yet written.
    // It sets menu::screen to where the menu goes next.
    std::function<void(const std::string& path, bool from_dialog)> chosen;
};
void Browse(const BrowseMode& mode, int back);  // open the browser; B from its list of places goes to `back`

// the game: where it is looked for, and whether it's the release this build is for (app::ProbeGame)
bool GameFound();
const std::string& GamePath();  // UTF-8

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
    // the title lockup on Home and the first start; returns its bottom edge (canvas units, 0: not said), and Home's
    // menu starts lockup_gap below it, at y 212 or lower, but never so low that its last row reaches the hint band
    std::function<float(float x, float y, const char* eyebrow)> lockup;
    float lockup_gap = 28;
    bool number_upright = false;  // fonts.number: Barlow Condensed Bold Italic, or upright Bold
    float number_px = 76;         // fonts.number's size
    bool* show_fps = nullptr;          // the game's frame rate counter setting
    bool* hardware_checked = nullptr;  // the first-start offer has been answered (a game setting)
    Rules rules;
    std::string msaa_text, aniso_text;  // Graphics: what anti-aliasing and texture filtering do in this game
    std::string other_release;          // Choose Game: a line for a different release of the game; "": none
    // Home: Play, Game (choosing it), the game's items, Settings, Graphics, Exit; and Set up controller before Settings
    // while a controller that can't be used yet is plugged in
    std::string game_item = "Game disc";           // the label of the entry that chooses the game, and its title
    std::function<std::vector<Line>()> play_extra;  // the Play panel's last lines
    std::vector<HomeItem> items;
    std::function<void(app::Launcher&)> setup;  // the first call, after the fonts and the first look for the game
    std::function<void(app::Launcher&)> poll;   // every frame, before drawing: the game's finished work
    std::function<bool()> busy;                 // input waits for a slow step of the game's
    std::function<void(app::Launcher&, int screen, bool input)> draw;  // a screen of the game's (1 and up)
};

// the whole menu, one frame: GameInfo::launcher's body
void Frame(app::Launcher& l, const Game& g);

// ---- the first start of a build without the game's code (app::Prepare): its window, one frame ----
// GameInfo::prepare's body, with the game's menu::Game; DefaultLook() when a game supplies none
void PrepareFrame(app::Prepare& p, const Game& g);
const Game& DefaultLook();

// ---- the in-game panel: Resume, Settings, Graphics and Quit to desktop, over the paused game (app::SetPaused) ----
// Opens with F1, or both stick clicks held for half a second; B, Esc or F1 resume. Settings and Graphics are the
// launcher's own pages; a change that needs a restart says so. The window's close button asks before quitting.
// A game opts in: PauseSetup from GameInfo::window (the overlay's ImGui context, before a renderer builds its font
// texture), then PausePanel from GameInfo::ui every frame, first. While it returns true, draw nothing else.
void PauseSetup(const Game& g);
bool PausePanel(const Game& g);

}  // namespace menu
