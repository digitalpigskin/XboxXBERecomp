// The startup menu's building blocks and its shared screens (menu.h): Home, Settings, Graphics, the
// recommended-settings offer and the exit sequence; Choose Game and the file browser are in choose.cpp. Pad, keyboard
// and mouse all work.
#include "menu/menu.h"
#include "menu/choose.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdio>

#include "app/last_game.h"
#include "core/log.h"
#include "core/pad_setup.h"

namespace menu {

Canvas canvas;
Fonts fonts;
int screen = kHome;

namespace {

Canvas& c = canvas;
const Game* g_game = nullptr;  // the game being drawn, for the theme
const Theme kFallback{};

int g_dir = 1;                     // the direction of the last choice: -1 from left, else +1 (A, a click, right)
char g_click_next = 0, g_click = 0;  // a click on a hint presses that button: seen by the next frame's input
bool g_dialog_up = false;          // a dialog draws its own hints; the screen under it draws none
double g_saved_at = -10;           // "Saved": shown at the top right for a moment after a setting changes

const Theme& T() { return g_game ? g_game->theme : kFallback; }

}  // namespace

const Theme& CurrentTheme() { return T(); }

// ---- drawing ----

ImU32 Alpha(ImU32 col, float a) {
    return (col & 0x00FFFFFFu) | (ImU32(std::clamp(a, 0.f, 1.f) * float(col >> 24) + 0.5f) << 24);
}

void Text(ImFont* f, float px, float x, float y, ImU32 col, const std::string& t, float wrap) {
    c.dl->AddText(f, c.S(px), c.P(x, y), col, t.c_str(), nullptr, c.S(wrap));
}

float TextWidth(ImFont* f, float px, const std::string& t) { return f->CalcTextSizeA(px, FLT_MAX, 0, t.c_str()).x; }

float WrappedHeight(ImFont* f, float px, const std::string& t, float wrap) {
    return f->CalcTextSizeA(px, FLT_MAX, wrap, t.c_str()).y;
}

std::string PathLines(ImFont* f, float px, const std::string& path, float wrap) {
    std::string out, line;
    size_t i = 0;
    while (i < path.size()) {
        // the next piece: up to and including a separator, or the rest
        size_t j = path.find_first_of("/\\", i);
        j = j == std::string::npos ? path.size() : j + 1;
        const std::string piece = path.substr(i, j - i);
        i = j;
        if (!line.empty() && TextWidth(f, px, line + piece) > wrap) out += line + "\n", line.clear();
        // a piece wider than the line by itself: cut where it fills the line, keeping UTF-8 characters whole
        std::string rest = piece;
        while (TextWidth(f, px, line + rest) > wrap && rest.size() > 1) {
            size_t k = 1;
            while (k < rest.size() && TextWidth(f, px, line + rest.substr(0, k + 1)) <= wrap) k++;
            while (k < rest.size() && (uint8_t(rest[k]) & 0xC0) == 0x80) k--;
            // after the last _, -, . or space that fits, if there is one
            const size_t soft = rest.find_last_of("_-. ", k - 1);
            if (soft != std::string::npos && soft > 0) k = soft + 1;
            if (k == 0) k = 1;
            out += line + rest.substr(0, k) + "\n", line.clear(), rest.erase(0, k);
        }
        line += rest;
    }
    return out + line;
}

std::string Upper(std::string s) {
    for (char& ch : s) ch = char(std::toupper(uint8_t(ch)));
    return s;
}

// One mesh of rings around the centre, its alpha falling as (1 - r)^2 and blended between rings by the GPU, so
// there is no rim and no banding: stacked translucent ellipses showed both on a large, faint glow. About 1,500
// vertices, where stacked shapes took tens of thousands.
void Glow(ImVec2 centre, ImVec2 radius, ImU32 col, float strength) {
    constexpr int kRings = 24, kSeg = 64;
    const ImVec2 uv = ImGui::GetFontTexUvWhitePixel();
    c.dl->PrimReserve(kSeg * 3 + (kRings - 1) * kSeg * 6, 1 + kRings * kSeg);
    const unsigned base = c.dl->_VtxCurrentIdx;
    c.dl->PrimWriteVtx(centre, uv, Alpha(col, strength));
    for (int r = 1; r <= kRings; r++) {
        const float t = float(r) / kRings, a = strength * (1 - t) * (1 - t);
        for (int k = 0; k < kSeg; k++) {
            const float ang = 6.2831853f * float(k) / kSeg;
            c.dl->PrimWriteVtx({centre.x + radius.x * t * std::cos(ang), centre.y + radius.y * t * std::sin(ang)}, uv,
                               Alpha(col, a));
        }
    }
    auto ring = [&](int r, int k) { return ImDrawIdx(base + 1 + unsigned((r - 1) * kSeg + k % kSeg)); };
    for (int k = 0; k < kSeg; k++) {
        c.dl->PrimWriteIdx(ImDrawIdx(base));
        c.dl->PrimWriteIdx(ring(1, k));
        c.dl->PrimWriteIdx(ring(1, k + 1));
    }
    for (int r = 1; r < kRings; r++)
        for (int k = 0; k < kSeg; k++) {
            const ImDrawIdx a0 = ring(r, k), a1 = ring(r, k + 1), b0 = ring(r + 1, k), b1 = ring(r + 1, k + 1);
            for (ImDrawIdx i : {a0, b0, b1, a0, b1, a1}) c.dl->PrimWriteIdx(i);
        }
}

float Tracked(ImFont* f, float px, float x, float y, ImU32 col, const std::string& t, float tracking) {
    // a letter at a time (UTF-8 sequences kept whole), so the spacing goes between letters
    for (size_t i = 0; i < t.size();) {
        size_t n = 1;
        while (i + n < t.size() && (uint8_t(t[i + n]) & 0xC0) == 0x80) n++;
        const std::string one = t.substr(i, n);
        Text(f, px, x, y, col, one);
        x += TextWidth(f, px, one) + px * tracking;
        i += n;
    }
    return x;
}

void Eyebrow(float x, float y, const std::string& t, ImU32 col) {
    const ImU32 ink = col ? col : T().ink_faint;
    // no tracking: the whole string at once, as before (a theme without it draws exactly the same)
    if (T().eyebrow_tracking <= 0) Text(fonts.title, kEyebrowPx, x, y, ink, Upper(t));
    else Tracked(fonts.title, kEyebrowPx, x, y, ink, Upper(t), T().eyebrow_tracking);
}

void DrawTitle(const std::string& title, const std::string&) { Text(fonts.title, kTitlePx, 48, 36, T().ink, Upper(title)); }

namespace {

// a key cap: a rounded pill with a letter, or "<>" for left and right (drawn, the font has no arrows)
float KeyCap(float x, float cy, const std::string& t, bool primary, bool draw = true) {
    const Theme& th_ = T();
    const float h = 22, px = 14;
    const bool arrows = t == "<>" || t == "<->";
    const float w = arrows ? 42 : std::max(h, TextWidth(fonts.title, px, t) + 14);
    if (!draw) return w;
    const ImVec2 a = c.P(x, cy - h / 2), b = c.P(x + w, cy + h / 2);
    c.dl->AddRectFilled(a, b, primary ? th_.accent : th_.raised, c.S(h / 2));
    if (!primary) c.dl->AddRect(a, b, th_.hairline, c.S(h / 2), 0, c.S(1));
    const ImU32 ink = primary ? th_.accent_ink : th_.ink;
    if (t == "<>") {  // the pad's left and right: two filled triangles
        const float m = x + w / 2;
        c.dl->AddTriangleFilled(c.P(m - 4, cy - 6), c.P(m - 4, cy + 6), c.P(m - 13, cy), ink);
        c.dl->AddTriangleFilled(c.P(m + 4, cy - 6), c.P(m + 4, cy + 6), c.P(m + 13, cy), ink);
    } else if (t == "<->") {  // the keyboard's arrow keys: two line arrows
        const float m = x + w / 2, th = c.S(2.0f);
        c.dl->AddLine(c.P(m - 12, cy), c.P(m - 3, cy), ink, th);
        c.dl->AddLine(c.P(m - 12, cy), c.P(m - 8, cy - 4), ink, th);
        c.dl->AddLine(c.P(m - 12, cy), c.P(m - 8, cy + 4), ink, th);
        c.dl->AddLine(c.P(m + 3, cy), c.P(m + 12, cy), ink, th);
        c.dl->AddLine(c.P(m + 12, cy), c.P(m + 8, cy - 4), ink, th);
        c.dl->AddLine(c.P(m + 12, cy), c.P(m + 8, cy + 4), ink, th);
    } else {
        Text(fonts.title, px, x + (w - TextWidth(fonts.title, px, t)) / 2, cy - px * 0.62f, ink, t);
    }
    return w;
}

}  // namespace

namespace {

// The hints show the buttons of what was used last: a pad's after a pad press, the keyboard's after a key press, a
// click or a mouse move. Before any input, the pad's on a TV or pad-first device, else the keyboard's.
bool g_pad_last = false;

void TrackInput() {
    static int seen = -1;
    if (seen == ImGui::GetFrameCount()) return;
    if (seen < 0) {
        const app::Device d = app::ActiveDevice();
        g_pad_last = d == app::Device::Tv || app::PadFirst(d);
    }
    seen = ImGui::GetFrameCount();
    for (int k = ImGuiKey_GamepadStart; k <= ImGuiKey_GamepadRStickDown; k++)
        if (ImGui::IsKeyPressed(ImGuiKey(k), false)) {
            if (!g_pad_last) LOGR("menu: hints for the pad");
            g_pad_last = true;
            return;
        }
    // a touch is neither: on a Deck the hints stay with its buttons
    bool keys = ImGui::GetIO().MouseSource != ImGuiMouseSource_TouchScreen &&
                (MouseMoved() || ImGui::IsMouseClicked(ImGuiMouseButton_Left));
    for (int k = ImGuiKey_NamedKey_BEGIN; !keys && k < ImGuiKey_GamepadStart; k++) keys = ImGui::IsKeyPressed(ImGuiKey(k), false);
    if (keys && g_pad_last) LOGR("menu: hints for the keyboard and mouse");
    if (keys) g_pad_last = false;
}

}  // namespace

bool PadLast() {
    TrackInput();
    return g_pad_last;
}

void DrawBar(std::initializer_list<Hint> hints, bool dialog) {
    if (g_dialog_up && !dialog) return;
    const bool pad_hints = PadLast();
    const Theme& th = T();
    const float top = c.win_h - c.S(kBand);
    c.dl->AddRectFilled({0, top}, {c.win_w, c.win_h}, Alpha(th.bg, 0.7f));
    c.dl->AddLine({0, top}, {c.win_w, top}, th.hairline, 1.0f);
    const float cy = (top - c.origin.y) / c.s + 24, ly = cy + 13;  // canvas units
    float x = 48;
    bool first = true;
    for (const Hint& h : hints) {
        // one cap: the pad's button, or the keyboard's key where the hint has one
        const std::string pad = h.button == '<' ? "<>" : h.button == 'P' ? "LB  RB" : std::string(1, h.button);
        const std::string cap = pad_hints || !h.key ? pad : std::string(h.key);
        const float keys_w = KeyCap(0, 0, cap, false, false);
        const float label_w = TextWidth(fonts.medium, kCaptionPx, h.label), w = std::max(keys_w, label_w);
        const ImVec2 ha = c.P(x - 6, cy - 16), hb = c.P(x + w + 6, ly + 16);
        if (h.button != '<' && h.button != 'P' && ImGui::IsMouseHoveringRect(ha, hb, false)) {
            c.dl->AddRectFilled(ha, hb, Alpha(th.ink, 0.08f), c.S(6));
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) g_click_next = h.button;
        }
        KeyCap(x + (w - keys_w) / 2, cy, cap, first);
        Text(fonts.medium, kCaptionPx, x + (w - label_w) / 2, ly, th.ink_faint, h.label);
        x += w + 28;
        first = false;
    }
}

void DrawNote(const char* text) {
    if (g_dialog_up) return;
    const float top = (c.win_h - c.S(kBand) - c.origin.y) / c.s;  // the band's top, canvas units
    Text(fonts.medium, kCaptionPx + 1, kW - 48 - TextWidth(fonts.medium, kCaptionPx + 1, text), top + 26, T().ink_faint, text);
}

int Dir() { return g_dir; }

float g_home_y = 212;  // Home's first row: below the game's lockup

int Menu(int& focus, const std::vector<Item>& items, bool input, Style style) {
    const Theme& th = T();
    const bool home = style == Style::Home;
    const float x = 48, w = home ? 380 : 520, step = home ? 42 : 44;
    // Home: below the lockup, and its panel (6 past the last row) ends 6 above the hint band
    const float y0 = home ? std::min(g_home_y, kH - kBand - 12 - float(items.size()) * step) : 106 + 10;
    if (input) {
        auto move = [&](int d) {
            for (size_t n = 0; n < items.size(); n++) {
                focus = int((focus + d + int(items.size())) % int(items.size()));
                if (items[size_t(focus)].enabled) break;
            }
        };
        if (Key({ImGuiKey_UpArrow, ImGuiKey_GamepadDpadUp, ImGuiKey_GamepadLStickUp})) move(-1);
        if (Key({ImGuiKey_DownArrow, ImGuiKey_GamepadDpadDown, ImGuiKey_GamepadLStickDown})) move(1);
    }
    if (!items[size_t(focus)].enabled)
        for (size_t i = 0; i < items.size(); i++)
            if (items[i].enabled) {
                focus = int(i);
                break;
            }
    int chosen = -1;
    g_dir = 1;
    for (size_t i = 0; input && i < items.size(); i++) {
        const float y = y0 + float(i) * step;
        if (!items[i].enabled || !ImGui::IsMouseHoveringRect(c.P(x, y), c.P(x + w, y + step - 4), false)) continue;
        if (MouseMoved()) focus = int(i);
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) focus = chosen = int(i);
    }
    if (!home) {
        const float ph = float(items.size()) * step + 16;
        c.dl->AddRectFilled(c.P(x - 10, y0 - 10), c.P(x + w + 10, y0 - 10 + ph), th.surface, c.S(12));
        c.dl->AddRect(c.P(x - 10, y0 - 10), c.P(x + w + 10, y0 - 10 + ph), th.hairline, c.S(12), 0, c.S(1));
    }
    for (size_t i = 0; i < items.size(); i++) {
        const float y = y0 + float(i) * step;
        const bool f = focus == int(i);
        const ImVec2 a = c.P(x, y), b = c.P(x + w, y + step - 4);
        if (items[i].apart && i > 0) c.dl->AddLine(c.P(x + 12, y - 2), c.P(x + w - 12, y - 2), th.hairline, c.S(1));
        if (f) {
            c.dl->AddRectFilled(a, b, th.raised, c.S(6));
            c.dl->AddRect(a, b, Alpha(th.accent, 0.25f), c.S(6), 0, c.S(1));
            c.dl->AddRectFilled(c.P(x, y + 8), c.P(x + 4, y + step - 12), th.accent, c.S(2));
        }
        const ImU32 col = !items[i].enabled ? Alpha(th.ink_faint, 0.45f) : f ? th.ink : home ? th.ink_faint : th.ink;
        if (home) {
            Text(fonts.title, kMenuPx, x + (f ? 24 : 16), y + (step - 4 - kMenuPx) / 2 - 1, col, Upper(items[i].label));
            continue;
        }
        const float ty = y + (step - 4 - kRowPx) / 2 - 1;
        Text(fonts.medium, kRowPx, x + 20, ty, col, items[i].label);
        if (items[i].tag) {  // a small pill after the label
            const float tx = x + 20 + TextWidth(fonts.medium, kRowPx, items[i].label) + 12, tw = TextWidth(fonts.medium, kCaptionPx, items[i].tag) + 14;
            const float cy = y + (step - 4) / 2;
            c.dl->AddRect(c.P(tx, cy - 10), c.P(tx + tw, cy + 10), Alpha(th.warn, 0.7f), c.S(10), 0, c.S(1));
            Text(fonts.medium, kCaptionPx, tx + 7, cy - 8, th.warn, items[i].tag);
        }
        if (!items[i].value.empty()) {
            const std::string& v = items[i].value;
            const float vw = TextWidth(fonts.medium, kRowPx, v), vx = x + w - 20 - vw - (f ? 18 : 0);
            Text(fonts.medium, kRowPx, vx, ty, f ? th.accent : th.ink_faint, v);
            if (f) {
                const float cy = y + (step - 4) / 2;
                c.dl->AddTriangleFilled(c.P(vx - 8, cy - 5), c.P(vx - 8, cy + 5), c.P(vx - 15, cy), th.ink_faint);
                c.dl->AddTriangleFilled(c.P(x + w - 30, cy - 5), c.P(x + w - 30, cy + 5), c.P(x + w - 23, cy), th.ink_faint);
            }
        }
    }
    if (input && chosen < 0 && (KeyOnce({ImGuiKey_Enter, ImGuiKey_KeypadEnter, ImGuiKey_Space, ImGuiKey_GamepadFaceDown}) || Clicked('A')))
        chosen = focus;
    if (input && chosen < 0 && !items[size_t(focus)].value.empty()) {
        if (Key({ImGuiKey_LeftArrow, ImGuiKey_GamepadDpadLeft, ImGuiKey_GamepadLStickLeft})) chosen = focus, g_dir = -1;
        else if (Key({ImGuiKey_RightArrow, ImGuiKey_GamepadDpadRight, ImGuiKey_GamepadLStickRight})) chosen = focus;
    }
    if (chosen >= 0 && !items[size_t(chosen)].enabled) chosen = -1;
    return chosen;
}

float g_panel_top = 106;  // the panel's top: the list's, beside the row it explains (Home sets its own)
float g_panel_end = 0;    // the last panel's bottom edge

void Panel(const std::string& heading, const std::vector<Line>& lines, float x, float w) {
    const Theme& th = T();
    const float pad = 22, wrap = w - 2 * pad, y = g_panel_top;
    float h = pad + 22;
    for (const Line& l : lines) {
        if (l.text.empty()) h += 8;
        else h += WrappedHeight(l.bold ? fonts.medium : fonts.body, l.bold ? 18 : kBodyPx, l.text, wrap) + 6;
    }
    h = std::min(h + pad - 6, kPanelBottom - y);
    g_panel_end = y + h;
    c.dl->AddRectFilled(c.P(x + 4, y + 14), c.P(x + w + 4, y + h + 18), IM_COL32(0, 0, 0, 60), c.S(14));
    c.dl->AddRectFilled(c.P(x, y), c.P(x + w, y + h), th.surface, c.S(12));
    c.dl->AddRect(c.P(x, y), c.P(x + w, y + h), th.hairline, c.S(12), 0, c.S(1));
    Eyebrow(x + pad, y + pad - 2, heading);
    float ty = y + pad + 22;
    for (const Line& l : lines) {
        if (l.text.empty()) {
            ty += 8;
            continue;
        }
        ImFont* f = l.bold ? fonts.medium : fonts.body;
        const float px = l.bold ? 18 : kBodyPx;
        const float lh = WrappedHeight(f, px, l.text, wrap);
        if (ty + lh > y + h - pad + 4) {
            Text(fonts.body, kBodyPx, x + pad, ty, th.ink_faint, "...");
            break;
        }
        const ImU32 col = l.col ? l.col : th.ink_faint;
        Text(f, px, x + pad, ty, col == th.ink_faint && l.bold ? th.ink : col, l.text, wrap);
        ty += lh + 6;
    }
}

// ---- input ----

bool Key(std::initializer_list<ImGuiKey> keys) {
    for (ImGuiKey k : keys)
        if (ImGui::IsKeyPressed(k, true)) return true;
    return false;
}

bool KeyOnce(std::initializer_list<ImGuiKey> keys) {
    for (ImGuiKey k : keys)
        if (ImGui::IsKeyPressed(k, false)) return true;
    return false;
}

bool Clicked(char button) { return g_click == button; }

bool MouseMoved() {
    static ImVec2 size{0, 0};
    static int changed = -100;  // the frame the window's size last changed
    const ImGuiIO& io = ImGui::GetIO();
    const int frame = ImGui::GetFrameCount();
    if (io.DisplaySize.x != size.x || io.DisplaySize.y != size.y) size = io.DisplaySize, changed = frame;
    return frame - changed > 10 && (io.MouseDelta.x != 0 || io.MouseDelta.y != 0);
}

bool Back(bool input) { return input && (KeyOnce({ImGuiKey_Escape, ImGuiKey_Backspace, ImGuiKey_GamepadFaceRight}) || Clicked('B')); }

// Settings are written to the settings file as soon as one changes, so a change holds however the menu is left
// (Play, Exit or closing the window). The host reads them when the game starts, so they apply from the next Play.
void SaveNow(const char* what) {
    app::Save();
    LOGR("launcher: %s, saved", what);
    g_saved_at = ImGui::GetTime();
}

Recommendation Recommend(const Rules& rules, const app::Hardware& hw) {
    using G = app::Hardware::Gpu;
    using M = Rule::Machine;
    Recommendation r;
    r.basis = rules.no_match;
    for (const Rule& row : rules.rows) {
        bool match = false;
        switch (row.machine) {
        case M::SteamDeck: match = hw.steam_deck; break;
        case M::Discrete: match = !hw.steam_deck && hw.gpu == G::Discrete; break;
        case M::Integrated: match = !hw.steam_deck && hw.gpu == G::Integrated; break;
        case M::Any: match = true; break;
        }
        if (!match || hw.gpu_mib < row.min_gpu_mib || (row.max_display_h && hw.display_h > row.max_display_h)) continue;
        r = row.values;
        break;
    }
    if (rules.low_ram_mib && hw.ram_mib && hw.ram_mib < rules.low_ram_mib)
        r.msaa = std::min<uint32_t>(r.msaa, rules.low_ram_max_msaa);
    return r;
}

namespace {

// ---- the shared settings ----

const std::vector<uint32_t> kScales = {50, 75, 100, 125, 150, 200};
const std::vector<uint32_t> kMsaa = {0, 2, 4, 8};
const std::vector<uint32_t> kAniso = {0, 2, 4, 8, 16};
int g_focus_home = 0, g_focus_settings = 0, g_focus_graphics = 0;
bool g_in_game = false;           // the in-game panel draws the pages, not the launcher
bool g_restart_pending = false;   // in game: a setting changed that the game reads only at its start
const char* kAfterRestart = "After restart";
const char* AfterRestart() { return g_in_game ? kAfterRestart : nullptr; }
// in game, a line for the panel of a setting that waits for the next start
void RestartNote(std::vector<Line>& lines) {
    if (!g_in_game) return;
    lines.push_back({""});
    lines.push_back({"Takes effect the next time you start the game.", CurrentTheme().warn});
}
void RestartChanged() { if (g_in_game) g_restart_pending = true; }

bool D3D12Chosen() { return app::Get().renderer == "d3d12"; }
bool Locked30() { return app::Get().frame_lock == 30; }
bool ShowFps() { return g_game && g_game->show_fps && *g_game->show_fps; }
std::string OnOff(bool on) { return on ? "On" : "Off"; }
std::string RendererLine() { return std::string("Renderer: ") + (D3D12Chosen() ? "Direct3D 12" : "Vulkan"); }
std::string FpsLine() { return std::string("Frame rate counter: ") + (ShowFps() ? "On" : "Off"); }
std::string LockLine() { return std::string("Frame rate: ") + (Locked30() ? "30" : "60"); }

std::string ModeName(app::DisplayMode m) {
    return m == app::DisplayMode::Fullscreen ? "Fullscreen" : m == app::DisplayMode::Windowed ? "Window" : "Borderless";
}
std::string DisplayName() { return ModeName(app::Get().display_mode); }
std::string DisplayLine() { return "Display: " + DisplayName(); }
// the size the game is drawn at for a render scale: the output's pixel height times the scale, at the shape of the
// picture the game draws (16:9 at full width on a widescreen output, else 4:3), rounded to even as the renderer does
std::string ScaleSize(uint32_t percent) {
    app::Mode px = app::OutputPixels();
    uint32_t h = uint32_t(px.height * (percent / 100.0f) + 0.5f) & ~1u;
    float aspect = app::Widescreen() ? 16.0f / 9.0f : 4.0f / 3.0f;
    uint32_t w = uint32_t(h * aspect + 0.5f) & ~1u;
    return std::to_string(w) + " \xC3\x97 " + std::to_string(h);  // U+00D7, in the fonts
}
std::string ScaleName(uint32_t percent) { return std::to_string(percent) + "% (" + ScaleSize(percent) + ")"; }
std::string ScaleLine() { return "Render scale: " + ScaleName(app::Get().render_percent); }
// aspect_ratio: auto follows the output (16:9 on one 3:2 or wider, else 4:3); 16:9 and 4:3 set it. Other values
// from the settings file (16:10, 21:9, 32:9) are shown as they are, and the next select goes back to Auto.
std::string ShapeName() {
    const std::string& a = app::Get().aspect_ratio;
    if (a == "auto") return std::string("Auto (") + (app::Widescreen() ? "16:9" : "4:3") + ")";
    return a;
}
std::string ShapeLine() { return "Aspect ratio: " + ShapeName(); }
void StepShape() {
    static const char* kShapes[] = {"auto", "16:9", "4:3"};
    std::string& a = app::Get().aspect_ratio;
    int i = 0;
    while (i < 3 && a != kShapes[i]) i++;
    a = kShapes[i == 3 ? 0 : (i + 3 + g_dir) % 3];
}
std::string MsaaWords(uint32_t m) { return m >= 2 ? std::to_string(m) + "x MSAA" : "Off"; }
std::string AnisoWords(uint32_t a) { return a >= 2 ? std::to_string(a) + "x" : "Game default"; }
std::string MsaaName() { return MsaaWords(app::Get().msaa); }
std::string MsaaLine() { return "Anti-aliasing: " + MsaaName(); }
std::string AnisoName() { return AnisoWords(app::Get().aniso); }
std::string AnisoLine() { return "Texture filtering: " + AnisoName(); }
std::string VsyncLine() { return std::string("V-sync: ") + (app::Get().vsync ? "On" : "Off"); }

// the value before or after cur in a list, in the direction of the last choice
uint32_t StepOf(const std::vector<uint32_t>& list, uint32_t cur, uint32_t fallback) {
    for (size_t i = 0; i < list.size(); i++)
        if (list[i] == cur) return list[(i + list.size() + size_t(g_dir)) % list.size()];
    return fallback;
}

std::string Cycle(const std::vector<std::string>& list, const std::string& cur) {
    for (size_t i = 0; i < list.size(); i++)
        if (list[i] == cur) return list[(i + list.size() + size_t(g_dir)) % list.size()];
    return list.front();
}

// the interface setting as the menu names it
std::string InterfaceName(const std::string& mode) {
    return mode == "desktop" ? "Desktop" : mode == "tv" ? "TV" : mode == "handheld" ? "Handheld" : "Auto";
}

app::Hardware g_hw;      // the machine, read when an offer of settings is first drawn
bool g_hw_read = false;
bool g_offered = false;  // the first-start offer was shown this session

// Display mode, picture shape, render scale, anti-aliasing, texture filtering and v-sync: the host's display settings.
void GraphicsScreen(const Game& g, bool input) {
    const Theme& th = g.theme;
    DrawTitle("Graphics");
    app::Settings& st = app::Get();
    std::vector<Item> items = {{"Display mode", true, DisplayName()},       {"Aspect ratio", true, ShapeName()},
                               {"Render scale", true, ScaleName(st.render_percent)}, {"Anti-aliasing", true, MsaaName(), false, AfterRestart()},
                               {"Texture filtering", true, AnisoName()},    {"V-sync", true, st.vsync ? "On" : "Off"},
                               {"Recommended settings", true, "", true}};
    enum { kDisplay, kShape, kScale, kMsaaRow, kAnisoRow, kVsync, kDetectRow };
    const int chosen = Menu(g_focus_graphics, items, input);
    switch (g_focus_graphics) {
    case kDisplay:
        Panel("Display mode", {{DisplayName(), th.ink, true}, {""},
                               {"Borderless fills the screen in a window without edges and switches away quickly. "
                                "Fullscreen takes over the display. Window opens a resizable window."}});
        break;
    case kShape:
        Panel("Aspect ratio", {{ShapeName() + (st.aspect_ratio == "auto" ? " (default)" : ""), th.ink, true}, {""},
                                {"Auto plays widescreen on a widescreen display and 4:3 on an older, squarer one. "
                                 "4:3 is the original framing, with bars at the sides. 16:9 plays widescreen on any "
                                 "display, with bars above and below on a squarer one."}});
        break;
    case kScale:
        Panel("Render scale", {{ScaleSize(st.render_percent), th.ink, true}, {""},
                               {"The game is drawn at this size, a share of your screen's height, then fitted to it. "
                                "100% matches your display. Higher is sharper and costs more of the graphics card; "
                                "lower is faster."}});
        break;
    case kMsaaRow:
    {
        std::vector<Line> lines = {{MsaaName() + (st.msaa < 2 ? " (default)" : ""), th.ink, true}, {""}, {g.msaa_text}};
        RestartNote(lines);
        Panel("Anti-aliasing", lines);
        break;
    }
    case kAnisoRow:
        Panel("Texture filtering", {{AnisoName() + (st.aniso < 2 ? " (default)" : ""), th.ink, true}, {""},
                                    {g.aniso_text}});
        break;
    case kDetectRow:
        Panel("Recommended settings", {{"Check this PC again", th.ink, true}, {""},
                                       {"Shows what it would change. Nothing changes until you choose Apply."}});
        break;
    default:
        Panel("V-sync", {{st.vsync ? "On (default)" : "Off", th.ink, true}, {""},
                         {"On shows each frame in step with your display, so the picture never tears. Off can "
                          "tear, for a little less input delay."}});
        break;
    }
    if (g_focus_graphics == kDetectRow) DrawBar({{'A', "Enter", "Check"}, {'B', "Esc", "Back"}});
    else DrawBar({{'<', "<->", "Change"}, {'B', "Esc", "Back"}});
    DrawNote("Saved automatically");
    switch (chosen) {
    case kDisplay: {
        static const app::DisplayMode kModes[] = {app::DisplayMode::Borderless, app::DisplayMode::Fullscreen,
                                                  app::DisplayMode::Windowed};
        int i = 0;
        while (i < 2 && kModes[i] != st.display_mode) i++;
        st.display_mode = kModes[(i + 3 + g_dir) % 3];
        SaveNow(("display " + DisplayName()).c_str());
        if (g_in_game) app::ApplyDisplay();  // the game window changes at once
        break;
    }
    case kScale: st.render_percent = StepOf(kScales, st.render_percent, 100); SaveNow(ScaleLine().c_str()); break;
    case kMsaaRow: st.msaa = StepOf(kMsaa, st.msaa, 0); SaveNow(MsaaLine().c_str()); RestartChanged(); break;
    case kAnisoRow: st.aniso = StepOf(kAniso, st.aniso, 0); SaveNow(AnisoLine().c_str()); break;
    case kVsync: st.vsync = !st.vsync; SaveNow(VsyncLine().c_str()); break;
    case kShape: StepShape(); SaveNow(ShapeLine().c_str()); break;
    case kDetectRow:
        if (g_dir > 0) g_hw_read = false, screen = kDetect;  // read the machine again
        break;
    default: break;
    }
    if (Back(input)) screen = kHome;
}

// The renderer (Windows only: Vulkan, the default, or Direct3D 12), the frame rate (60, or locked to 30 by showing
// every second frame), the frame rate counter, and texture packs.
// ---- controller setup: a controller SDL doesn't know, set up by pressing each button when asked ----

bool g_in_launcher = false;  // drawn by the launcher, not the in-game panel
input::PadSetup g_setup;
int g_setup_back = kHome;  // where it was opened from

// the controller to set up: one that can't be used yet before one set up earlier
const input::SetupPad* PadToSetUp() {
    const std::vector<input::SetupPad>& pads = input::SetupPads();
    for (const input::SetupPad& p : pads)
        if (!p.mapped) return &p;
    return pads.empty() ? nullptr : &pads.front();
}

std::vector<Line> SetupLines() {
    const input::SetupPad* p = PadToSetUp();
    if (!p) return {};
    if (p->mapped) return {{p->name, T().ink, true}, {""}, {"Set up here before. Choose this to do it again, if a button does the wrong thing."}};
    return {{p->name, T().ink, true},
            {""},
            {"This controller isn't one the game knows, so it can't be used yet."},
            {""},
            {"Choose this and press each button when asked. It takes about a minute, once."}};
}

void StartSetup(int back) {
    const input::SetupPad* p = PadToSetUp();
    if (p && g_setup.Begin(*p)) g_setup_back = back, screen = kController;
}

// a plain controller, the input asked for in the accent colour; x, y its top left, 300 x 190
void DrawPad(float x, float y, const std::string& ask) {
    const Theme& th = T();
    auto is = [&](std::initializer_list<const char*> names) {
        for (const char* n : names)
            if (ask == n) return true;
        return false;
    };
    auto fill = [&](bool on) { return on ? th.accent : th.raised; };
    auto edge = [&](bool on) { return on ? th.accent : th.hairline; };
    auto box = [&](float bx, float by, float w, float h, float r, bool on) {
        c.dl->AddRectFilled(c.P(x + bx, y + by), c.P(x + bx + w, y + by + h), fill(on), c.S(r));
        c.dl->AddRect(c.P(x + bx, y + by), c.P(x + bx + w, y + by + h), edge(on), c.S(r), 0, c.S(1.5f));
    };
    auto disc = [&](float cx, float cy, float r, bool on) {
        c.dl->AddCircleFilled(c.P(x + cx, y + cy), c.S(r), fill(on), 48);
        c.dl->AddCircle(c.P(x + cx, y + cy), c.S(r), edge(on), 48, c.S(1.5f));
    };
    box(48, 0, 52, 20, 7, is({"lefttrigger"}));
    box(200, 0, 52, 20, 7, is({"righttrigger"}));
    box(38, 24, 72, 14, 6, is({"leftshoulder"}));
    box(190, 24, 72, 14, 6, is({"rightshoulder"}));
    // the body: two grips and the middle between them, one outline colour under one fill
    for (int pass = 0; pass < 2; pass++) {
        const float g = pass ? 0.0f : 1.5f;
        const ImU32 col = pass ? th.bg : th.hairline;
        c.dl->AddRectFilled(c.P(x + 20 - g, y + 42 - g), c.P(x + 280 + g, y + 152 + g), col, c.S(44 + g));
        c.dl->AddCircleFilled(c.P(x + 48, y + 138), c.S(42 + g), col, 64);
        c.dl->AddCircleFilled(c.P(x + 252, y + 138), c.S(42 + g), col, 64);
        c.dl->AddCircleFilled(c.P(x + 66, y + 88), c.S(46 + g), col, 64);
        c.dl->AddCircleFilled(c.P(x + 234, y + 88), c.S(46 + g), col, 64);
    }
    auto stick = [&](float cx, float cy, bool right, bool down, bool click) {
        disc(cx, cy, 21, false);
        disc(cx + (right ? 9.0f : 0.0f), cy + (down ? 9.0f : 0.0f), 14, right || down || click);
    };
    stick(66, 82, is({"leftx"}), is({"lefty"}), is({"leftstick"}));
    stick(190, 124, is({"rightx"}), is({"righty"}), is({"rightstick"}));
    // the D-pad: four arms round a middle
    const float dx = 110, dy = 124, a = 12;
    box(dx - a / 2 - 1, dy - 21, a + 2, 16, 3, is({"dpup"}));
    box(dx - a / 2 - 1, dy + 5, a + 2, 16, 3, is({"dpdown"}));
    box(dx - 21, dy - a / 2 - 1, 16, a + 2, 3, is({"dpleft"}));
    box(dx + 5, dy - a / 2 - 1, 16, a + 2, 3, is({"dpright"}));
    box(126, 74, 16, 9, 4, is({"back"}));
    box(158, 74, 16, 9, 4, is({"start"}));
    const struct { const char* id; const char* label; float cx, cy; } face[] = {
        {"a", "A", 234, 106}, {"b", "B", 257, 83}, {"x", "X", 211, 83}, {"y", "Y", 234, 60}};
    for (const auto& f : face) {
        const bool on = is({f.id});
        disc(f.cx, f.cy, 11, on);
        Text(fonts.title, 14, x + f.cx - TextWidth(fonts.title, 14, f.label) / 2, y + f.cy - 8.5f, on ? th.accent_ink : th.ink_faint, f.label);
    }
}

void ControllerScreen(bool input) {
    using S = input::PadSetup::State;
    const Theme& th = T();
    DrawTitle("Set up controller");
    if (input) g_setup.Update();
    const bool asking = g_setup.state == S::Asking;
    const float x = 38, y = 106, w = 540, h = kPanelBottom - y;
    c.dl->AddRectFilled(c.P(x, y), c.P(x + w, y + h), th.surface, c.S(12));
    c.dl->AddRect(c.P(x, y), c.P(x + w, y + h), th.hairline, c.S(12), 0, c.S(1));
    std::string head, body;
    switch (g_setup.state) {
    case S::Asking: head = input::kSetupSteps[g_setup.step].ask, body = input::kSetupSteps[g_setup.step].where; break;
    case S::Done: head = "Ready to play", body = "Your controller works in this menu now, and in the game."; break;
    case S::Failed: head = "It couldn't be saved", body = "The game's folder can't be written to. Move the game to a folder of your own and try again."; break;
    default: head = "Controller unplugged", body = "Plug it in and start again. Nothing was saved."; break;
    }
    Text(fonts.title, 34, x + 26, y + 20, g_setup.held ? th.accent : th.ink, head);
    Text(fonts.body, kBodyPx, x + 26, y + 62, th.ink_faint, body, w - 52);
    DrawPad(x + (w - 300) / 2, y + 104, asking ? input::kSetupSteps[g_setup.step].sdl : "");
    if (asking) {  // how far along: a bar along the card's foot
        const float bx = x + 26, bw = w - 52, by = y + h - 20;
        c.dl->AddRectFilled(c.P(bx, by), c.P(bx + bw, by + 4), th.raised, c.S(2));
        if (g_setup.step) c.dl->AddRectFilled(c.P(bx, by), c.P(bx + bw * float(g_setup.step) / input::kSetupStepCount, by + 4), th.accent, c.S(2));
    }
    std::vector<Line> lines = {{g_setup.name, th.ink, true}};
    if (asking) {
        lines.push_back({std::to_string(g_setup.step + 1) + " of " + std::to_string(input::kSetupStepCount)});
        lines.push_back({""});
        lines.push_back(g_setup.note.empty() ? Line{"Press what is asked for on the controller, then let go."} : Line{g_setup.note, th.warn});
        lines.push_back({""});
        lines.push_back({"Not on your controller? Skip it with the keyboard."});
    } else if (g_setup.state == S::Done) {
        lines.push_back({""});
        lines.push_back({"To do this again later, go to Settings."});
    }
    Panel("Controller", lines, 600);
    if (asking) {
        // the controller's own presses are answers here, so only the keyboard and mouse steer, and the hints say so
        g_pad_last = false;
        DrawBar({{'A', "Space", "Skip"}, {'X', "Backspace", "Previous"}, {'B', "Esc", "Cancel"}});
        if (!input) return;
        if (KeyOnce({ImGuiKey_Space}) || Clicked('A')) g_setup.Skip();
        else if (KeyOnce({ImGuiKey_Backspace}) || Clicked('X')) g_setup.Previous();
        else if (KeyOnce({ImGuiKey_Escape}) || Clicked('B')) g_setup.Cancel();
        if (g_setup.state == S::Idle) screen = g_setup_back;  // cancelled, or every input skipped
        return;
    }
    DrawBar({{'A', "Enter", "Done"}, {'X', "R", "Set up again"}});
    if (!input) return;
    if (KeyOnce({ImGuiKey_R, ImGuiKey_GamepadFaceLeft}) || Clicked('X')) {
        g_setup.Cancel();
        if (PadToSetUp()) StartSetup(g_setup_back);
        else screen = g_setup_back;
    } else if (KeyOnce({ImGuiKey_Enter, ImGuiKey_KeypadEnter, ImGuiKey_Space, ImGuiKey_GamepadFaceDown}) || Clicked('A') || Back(input)) {
        g_setup.Cancel();
        screen = g_setup_back;
        if (screen == kHome) g_focus_home = 0;  // on to Play
    }
}

void SettingsScreen(const Game& g, bool input) {
    const Theme& th = g.theme;
    DrawTitle("Settings");
    app::Settings& st = app::Get();
    std::vector<Item> items;
#if defined(_WIN32)
    const int kRenderer = int(items.size());
    items.push_back({"Renderer", true, D3D12Chosen() ? "Direct3D 12" : "Vulkan", false, AfterRestart()});
#else
    const int kRenderer = -2;  // never a menu index, nor Menu's -1 for "nothing chosen"
#endif
    const int kLock = int(items.size());
    items.push_back({"Frame rate", true, Locked30() ? "30" : "60"});
    const int kFps = int(items.size());
    items.push_back({"Frame rate counter", true, OnOff(ShowFps())});
    const int kPack = int(items.size());
    items.push_back({"Texture pack", true, OnOff(st.texture_pack), false, AfterRestart()});
    const int kInterface = int(items.size());
    items.push_back({"Interface", true, InterfaceName(st.interface_mode)});
    // a controller that was set up here, or needs to be: only in the launcher, as the game holds the pads
    const int kSetup = g_in_launcher && !input::SetupPads().empty() ? int(items.size()) : -2;
    if (kSetup >= 0) items.push_back({"Set up controller", true, "", true});
    if (g_focus_settings >= int(items.size())) g_focus_settings = int(items.size()) - 1;  // it was unplugged
    // Dump textures, for making a pack, is a settings-file switch (texture_dump), not a player's setting
    const int chosen = Menu(g_focus_settings, items, input);
    if (g_focus_settings == kRenderer) {
        std::vector<Line> lines = {{D3D12Chosen() ? "Direct3D 12" : "Vulkan (default)", th.ink, true},
                                   {""},
                                   {"Vulkan is the default and the more tested renderer. Switch back to it if a scene looks "
                                    "wrong on Direct3D 12. HDR output works only with Direct3D 12."},
                                   {""},
                                   {"If the chosen renderer can't start, the game uses the other one."}};
        RestartNote(lines);
        Panel("Renderer", lines);
    }
    else if (g_focus_settings == kLock)
        Panel("Frame rate", {{Locked30() ? "30" : "60 (default)", th.ink, true},
                             {""},
                             {"Choose 30 only if the game stutters at 60. It still runs at full speed, drawing "
                              "every second frame, which halves the work for the graphics card."}});
    else if (g_focus_settings == kFps)
        Panel("Frame rate counter", {{ShowFps() ? "On" : "Off (default)", th.ink, true},
                                     {""},
                                     {"Shows a small frame rate readout in the top right corner of the game."}});
    else if (g_focus_settings == kInterface)
        Panel("Interface", {{st.interface_mode == "auto" ? std::string("Auto (default)") : InterfaceName(st.interface_mode),
                             th.ink, true},
                            {std::string("Detected: ") + app::DeviceName(app::DetectedDevice())},
                            {""},
                            {"How this menu fits the screen. TV and Handheld fill the screen and use this menu's own "
                             "file browser, for a controller. Choose one if Auto guesses wrong."}});
    else if (g_focus_settings == kSetup)
        Panel("Set up controller", SetupLines());
    else {
        std::vector<Line> lines = {{st.texture_pack ? "On" : "Off (default)", th.ink, true},
                                   {""},
                                   {"Draws replacement images from the textures folder in place of the game's own, where "
                                    "a pack has one."}};
        RestartNote(lines);
        Panel("Texture pack", lines);
    }
    if (g_focus_settings == kSetup) DrawBar({{'A', "Enter", "Select"}, {'B', "Esc", "Back"}});
    else DrawBar({{'<', "<->", "Change"}, {'B', "Esc", "Back"}});
    DrawNote("Saved automatically");
    if (chosen == kSetup) {
        StartSetup(kSettings);
        return;
    }
    if (chosen == kRenderer) {
        st.renderer = D3D12Chosen() ? "vulkan" : "d3d12";
        SaveNow(("renderer " + st.renderer).c_str());
        RestartChanged();
    } else if (chosen == kLock) {
        st.frame_lock = Locked30() ? 60 : 30;
        SaveNow(LockLine().c_str());
    } else if (chosen == kFps) {
        if (g.show_fps) *g.show_fps = !*g.show_fps;
        SaveNow(FpsLine().c_str());
    } else if (chosen == kPack) {
        st.texture_pack = !st.texture_pack;
        SaveNow(st.texture_pack ? "texture pack on" : "texture pack off");
        RestartChanged();
    } else if (chosen == kInterface) {
        static const std::vector<std::string> kInterfaces = {"auto", "desktop", "tv", "handheld"};
        st.interface_mode = Cycle(kInterfaces, st.interface_mode);
        SaveNow(("interface " + st.interface_mode).c_str());
    }
    if (Back(input)) screen = kHome;
}

// ---- the exit sequence: a confirm, then a short fade to black, then the menu closes ----

enum class Leaving { No, Asking, Fading };
Leaving g_leaving = Leaving::No;
int g_leave_focus = 0;  // 0 Stay, 1 Exit
double g_fade_from = 0;
double g_guard_until = 0;  // input is ignored until then: a screen just opened by a press isn't answered by the next
double g_confirm_guard = 0;  // the same for a confirm: a mashed button doesn't answer it

// A confirm before leaving, the one look for the launcher's Exit and the game's Quit to desktop: a title, a line, and
// two buttons, staying (the focus, in the accent) and leaving (in the theme's bad colour). Returns 0 to stay, 1 to
// leave, -1 while it asks. Input waits until guard_until.
int Confirm(const char* title, const char* body, const char* stay, const char* leave, int& focus, double guard_until, bool input) {
    const Theme& th = T();
    input = input && ImGui::GetTime() >= guard_until;
    c.dl->AddRectFilled({0, 0}, {c.win_w, c.win_h}, th.scrim);
    const float w = 440, h = 176, x = (kW - w) / 2, y = (kH - kBand - h) / 2;
    c.dl->AddRectFilled(c.P(x, y), c.P(x + w, y + h), th.surface, c.S(12));
    c.dl->AddRect(c.P(x, y), c.P(x + w, y + h), th.hairline, c.S(12), 0, c.S(1));
    Text(fonts.title, 30, x + 28, y + 24, th.ink, Upper(title));
    Text(fonts.body, kBodyPx, x + 28, y + 62, th.ink_faint, body);
    const std::string labels[2] = {Upper(stay), Upper(leave)};
    float bx = x + 28;
    int chosen = -1;
    for (int i = 0; i < 2; i++) {
        const float bw = std::max(110.0f, TextWidth(fonts.title, 20, labels[i]) + 40), by = y + 110, bh = 40;
        const bool f = focus == i;
        // the mouse moves the focus only when it moves, so a pointer resting on a button doesn't take it
        if (input && ImGui::IsMouseHoveringRect(c.P(bx, by), c.P(bx + bw, by + bh), false)) {
            if (MouseMoved()) focus = i;
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) chosen = i;
        }
        const ImU32 fill = i == 1 ? th.bad : th.accent;
        c.dl->AddRectFilled(c.P(bx, by), c.P(bx + bw, by + bh), f ? fill : th.raised, c.S(6));
        c.dl->AddRect(c.P(bx, by), c.P(bx + bw, by + bh), f ? fill : i == 1 ? Alpha(th.bad, 0.6f) : th.hairline, c.S(6), 0, c.S(1));
        const ImU32 ink = f ? (i == 1 ? IM_COL32(255, 255, 255, 255) : th.accent_ink) : i == 1 ? th.bad : th.ink;
        Text(fonts.title, 20, bx + (bw - TextWidth(fonts.title, 20, labels[i])) / 2, by + 9, ink, labels[i]);
        bx += bw + 12;
    }
    static std::string stay_hint;
    stay_hint = stay;
    DrawBar({{'A', "Enter", "Choose"}, {'B', "Esc", stay_hint.c_str()}}, true);
    if (input) {
        if (Key({ImGuiKey_LeftArrow, ImGuiKey_GamepadDpadLeft, ImGuiKey_GamepadLStickLeft})) focus = 0;
        if (Key({ImGuiKey_RightArrow, ImGuiKey_GamepadDpadRight, ImGuiKey_GamepadLStickRight})) focus = 1;
        if (KeyOnce({ImGuiKey_Enter, ImGuiKey_KeypadEnter, ImGuiKey_Space, ImGuiKey_GamepadFaceDown}) || Clicked('A'))
            chosen = focus;
        if (Back(input)) chosen = 0;
    }
    return chosen;
}

void Ask() { g_leaving = Leaving::Asking, g_leave_focus = 0, g_confirm_guard = ImGui::GetTime() + 0.5; }

// the confirm over the current screen, then a short fade to black; true while it is up
bool ExitDialog(app::Launcher& l, bool input) {
    if (g_leaving == Leaving::No) return false;
    if (g_leaving == Leaving::Fading) {
        c.dl->AddRectFilled({0, 0}, {c.win_w, c.win_h}, T().scrim);
        const double t = (ImGui::GetTime() - g_fade_from) / 0.5;
        c.dl->AddRectFilled({0, 0}, {c.win_w, c.win_h}, IM_COL32(0, 0, 0, int(std::clamp(t, 0.0, 1.0) * 255)));
        if (t >= 1.0) l.Quit();
        return true;
    }
    const int chosen = Confirm("Leave the game?", "Your settings are already saved.", "Stay", "Exit", g_leave_focus, g_confirm_guard, input);
    if (chosen == 1) {
        g_leaving = Leaving::Fading;
        g_fade_from = ImGui::GetTime();
        LOGR("launcher: exit");
    } else if (chosen == 0) {
        g_leaving = Leaving::No;
    }
    return true;
}

// ---- recommended settings: the machine, the game's rules, and the screen that offers them ----

// The system reports a little under the installed memory (firmware and graphics keep some): 31996 MiB on a
// 32 GB machine. Round up to the next whole 2 GB above 2, the sizes memory is sold in.
uint64_t InstalledGb(uint64_t mib) {
    const uint64_t gb = (mib + 1023) / 1024;
    return gb > 2 ? (gb + 1) / 2 * 2 : gb;
}

std::string GpuWords(const app::Hardware& hw) {
    using G = app::Hardware::Gpu;
    const char* kind = hw.gpu == G::Discrete ? "Discrete" : hw.gpu == G::Integrated ? "Integrated" : hw.gpu == G::Software ? "Software" : "Unknown";
    if (hw.gpu == G::Unknown) return kind;
    if (hw.gpu == G::Integrated) return std::string(kind) + ", shared memory";
    return std::string(kind) + ", " + std::to_string((hw.gpu_mib + 512) / 1024) + " GB";
}

// The offer: the machine on the left, the proposed values on the right. A value that differs from the current one
// shows both (current struck through, proposed in the accent). first: the first start (Use these / Choose myself),
// else Detect again from Graphics (Apply / Keep mine).
void OfferScreen(const Game& g, bool input, bool first) {
    const Theme& th = g.theme;
    if (!g_hw_read) g_hw = app::DetectHardware(), g_hw_read = true;
    const Recommendation r = Recommend(g.rules, g_hw);
    app::Settings& st = app::Get();
    if (first) {
        if (g.lockup) g.lockup(48, 44, "First start");
    } else {
        DrawTitle("Detect again", "Home · Graphics");
    }
    // this PC
    {
        const float x = 48, w = 400, h = 118, y = kPanelBottom - h;
        c.dl->AddRectFilled(c.P(x, y), c.P(x + w, y + h), th.surface, c.S(12));
        c.dl->AddRect(c.P(x, y), c.P(x + w, y + h), th.hairline, c.S(12), 0, c.S(1));
        Eyebrow(x + 22, y + 18, "This PC");
        const std::string rows[3][2] = {
            {"Graphics", GpuWords(g_hw)},
            {"Display", g_hw.display_w ? std::to_string(g_hw.display_w) + " × " + std::to_string(g_hw.display_h) +
                                             (g_hw.refresh > 0 ? " at " + std::to_string(int(g_hw.refresh + 0.5f)) + " Hz" : "")
                                       : "Unknown"},
            {"Memory", g_hw.ram_mib ? std::to_string(InstalledGb(g_hw.ram_mib)) + " GB" : "Unknown"}};
        for (int i = 0; i < 3; i++) {
            Text(fonts.body, kBodyPx, x + 22, y + 40 + i * 22, th.ink_faint, rows[i][0]);
            Text(fonts.body, kBodyPx, x + 110, y + 40 + i * 22, th.ink, rows[i][1]);
        }
    }
    // the proposal
    struct Row { const char* name; std::string now, next; };
    const Row rows[] = {{"Display mode", ModeName(st.display_mode), ModeName(r.display)},
                        {"Render scale", std::to_string(st.render_percent) + "%", std::to_string(r.render_percent) + "%"},
                        {"Anti-aliasing", MsaaWords(st.msaa), MsaaWords(r.msaa)},
                        {"Texture filtering", AnisoWords(st.aniso), AnisoWords(r.aniso)},
                        {"Frame rate", std::to_string(st.frame_lock), std::to_string(r.frame_lock)},
                        {"V-sync", st.vsync ? "On" : "Off", r.vsync ? "On" : "Off"}};
    bool changes = false;
    for (const Row& row : rows) changes |= row.now != row.next;
    const float x = 488, w = 424, h = 330, y = kPanelBottom - h;
    c.dl->AddRectFilled(c.P(x, y), c.P(x + w, y + h), th.surface, c.S(12));
    c.dl->AddRect(c.P(x, y), c.P(x + w, y + h), th.hairline, c.S(12), 0, c.S(1));
    Text(fonts.title, 26, x + 22, y + 18, th.ink, first ? "RECOMMENDED FOR THIS PC" : "RECOMMENDED NOW");
    const float ty = y + 58;
    c.dl->AddRectFilled(c.P(x + 22, ty), c.P(x + w - 22, ty + 6 * 24 + 16), th.raised, c.S(6));
    for (int i = 0; i < 6; i++) {
        const Row& row = rows[i];
        const float ry = ty + 8 + i * 24, right = x + w - 36;
        Text(fonts.body, 17, x + 34, ry, th.ink, row.name);
        const float nw = TextWidth(fonts.medium, 17, row.next);
        Text(fonts.medium, 17, right - nw, ry, th.accent, row.next);
        if (row.now != row.next) {
            const float ow = TextWidth(fonts.body, 15, row.now), ox = right - nw - 30 - ow;
            Text(fonts.body, 15, ox, ry + 1, th.ink_faint, row.now);
            c.dl->AddLine(c.P(ox - 1, ry + 10), c.P(ox + ow + 1, ry + 10), th.ink_faint, c.S(1));
            Text(fonts.body, 15, right - nw - 20, ry + 1, th.ink_faint, ">");
        }
    }
    Text(fonts.body, 14, x + 22, ty + 6 * 24 + 28, th.ink_faint, changes || first ? r.basis : "Your settings already fit this PC.", w - 44);
    // the buttons: Use these / Choose myself (or Apply / Keep mine)
    static int focus = 0;
    const char* labels[2] = {first ? "USE THESE" : "APPLY", first ? "CHOOSE MYSELF" : "KEEP MINE"};
    float bx = x + 22;
    int chosen = -1;
    for (int i = 0; i < 2; i++) {
        const float bw = TextWidth(fonts.title, 18, labels[i]) + 36, by = y + h - 58, bh = 38;
        const bool f = focus == i;
        if (input && ImGui::IsMouseHoveringRect(c.P(bx, by), c.P(bx + bw, by + bh), false)) {
            if (MouseMoved()) focus = i;
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) chosen = i;
        }
        c.dl->AddRectFilled(c.P(bx, by), c.P(bx + bw, by + bh), f ? th.accent : th.raised, c.S(6));
        if (!f) c.dl->AddRect(c.P(bx, by), c.P(bx + bw, by + bh), th.hairline, c.S(6), 0, c.S(1));
        Text(fonts.title, 18, bx + 18, by + 9, f ? th.accent_ink : th.ink, labels[i]);
        bx += bw + 12;
    }
    if (first) DrawBar({{'A', "Enter", "Choose"}});
    else DrawBar({{'A', "Enter", "Choose"}, {'B', "Esc", "Back"}});
    if (input) {
        if (Key({ImGuiKey_LeftArrow, ImGuiKey_GamepadDpadLeft, ImGuiKey_GamepadLStickLeft})) focus = 0;
        if (Key({ImGuiKey_RightArrow, ImGuiKey_GamepadDpadRight, ImGuiKey_GamepadLStickRight})) focus = 1;
        if (KeyOnce({ImGuiKey_Enter, ImGuiKey_KeypadEnter, ImGuiKey_Space, ImGuiKey_GamepadFaceDown}) || Clicked('A')) chosen = focus;
        if (!first && Back(input)) chosen = 1;
    }
    if (chosen < 0) return;
    if (chosen == 0) {
        st.display_mode = r.display, st.render_percent = r.render_percent, st.msaa = r.msaa, st.aniso = r.aniso;
        st.frame_lock = r.frame_lock, st.vsync = r.vsync;
    }
    if (g.hardware_checked) *g.hardware_checked = true;
    SaveNow(chosen == 0 ? "recommended settings applied" : "recommended settings declined");
    focus = 0;
    screen = first && chosen == 1 ? kGraphics : first ? kHome : kGraphics;
    // Choose myself lands on Graphics, whose rows change on Enter or A: a second press made in haste would change one
    if (screen == kGraphics) g_guard_until = ImGui::GetTime() + 0.5;
}

// ---- the last game's advice: under the Play panel, one step of settings to try, or to keep what there is ----

app::LastGame g_last_game;
bool g_last_game_read = false;

app::Advice LastGameAdvice(const Game& g) {
    if (!g_last_game_read) g_last_game = app::ReadLastGame(), g_last_game_read = true;
    const app::Settings& st = app::Get();
    if (st.temporal_upscaling || st.frame_lock != 60) return {};
    const app::LastGame now = app::CurrentSetup();
    app::Advice a = app::Advise(g_last_game, now, 8);
    // more anti-aliasing takes memory: the machine is read only when that's what is offered
    if (a.dir > 0 && a.msaa && g.rules.low_ram_mib) {
        if (!g_hw_read) g_hw = app::DetectHardware(), g_hw_read = true;
        if (g_hw.ram_mib && g_hw.ram_mib < g.rules.low_ram_mib) a = app::Advise(g_last_game, now, g.rules.low_ram_max_msaa);
    }
    return a;
}

std::string AdviceValue(const app::Advice& a, uint32_t v) {
    if (!a.msaa) return std::to_string(v) + "% render scale";
    return v >= 2 ? std::to_string(v) + "x anti-aliasing" : "no anti-aliasing";
}

// the short form, for the hint band: "4x", "100%"
std::string AdviceShort(const app::Advice& a, uint32_t v) {
    return !a.msaa ? std::to_string(v) + "%" : v >= 2 ? std::to_string(v) + "x" : "off";
}

void AdviceCard(const app::Advice& a, float x, float w) {
    const Theme& th = T();
    const bool down = a.dir < 0;
    std::string body;
    if (down) {
        const uint32_t pct = (g_last_game.dipped * 100 + g_last_game.seconds / 2) / g_last_game.seconds;
        body = "Under 60 for " + std::to_string(pct) + "% of play. Try " + AdviceValue(a, a.to) + "?";
    } else {
        body = "Your graphics card has room to spare. Try " + AdviceValue(a, a.to) + "?";
    }
    const float pad = 22, wrap = w - 2 * pad, h = pad + 22 + 28 + WrappedHeight(fonts.body, kBodyPx, body, wrap) + pad - 2;
    const float y = std::min(g_panel_end + 14, kPanelBottom - h);
    c.dl->AddRectFilled(c.P(x + 4, y + 14), c.P(x + w + 4, y + h + 18), IM_COL32(0, 0, 0, 60), c.S(14));
    c.dl->AddRectFilled(c.P(x, y), c.P(x + w, y + h), th.surface, c.S(12));
    c.dl->AddRect(c.P(x, y), c.P(x + w, y + h), Alpha(down ? th.warn : th.good, 0.5f), c.S(12), 0, c.S(1));
    Eyebrow(x + pad, y + pad - 2, "Your last game");
    Text(fonts.medium, 18, x + pad, y + pad + 22, th.ink, down ? "Dipped below 60" : "Held a steady 60");
    Text(fonts.body, kBodyPx, x + pad, y + pad + 50, th.ink_faint, body, wrap);
}

void AnswerAdvice(const app::Advice& a, bool yes) {
    if (yes) {
        app::Settings& st = app::Get();
        (a.msaa ? st.msaa : st.render_percent) = a.to;
        SaveNow(("the last game's advice taken: " + AdviceValue(a, a.to)).c_str());
    } else {
        app::DeclineLastGame(a.dir);
        g_last_game.declined = a.dir;
        LOGR("launcher: the last game's advice declined: %s", AdviceValue(a, a.to).c_str());
    }
}

// ---- Home: Play, Game, the game's items, Settings, Graphics, Exit ----

void HomeScreen(app::Launcher& l, const Game& g, bool input) {
    const Theme& th = g.theme;
    // no eyebrow on Home ("Static recompilation" meant nothing to players): the lockup moves up into its place
    const float bottom = g.lockup ? g.lockup(48, 24, "") : 0;
    g_home_y = std::max(212.0f, bottom > 0 ? bottom + g.lockup_gap : 0);
    std::vector<Item> items = {{"Play", choose::PlayEnabled(g)}, {g.game_item}};
    for (const HomeItem& it : g.items) items.push_back({it.label, !it.enabled || it.enabled()});
    // a controller that can't be used yet: an entry of its own while it's plugged in. The focus stays on its entry
    // when this one comes or goes above it
    const input::SetupPad* pad = PadToSetUp();
    const bool offer_setup = pad && !pad->mapped;
    static bool offered = false;
    if (offer_setup != offered) {
        if (g_focus_home > int(items.size()) || (offer_setup && g_focus_home == int(items.size()))) g_focus_home += offer_setup ? 1 : -1;
        offered = offer_setup;
    }
    const int kSetupItem = offer_setup ? int(items.size()) : -2;
    if (offer_setup) items.push_back({"Set up controller"});
    const int kSettingsItem = int(items.size());
    items.push_back({"Settings"});
    items.push_back({"Graphics"});
    items.push_back({"Exit"});
    const int kGraphicsItem = kSettingsItem + 1, kExit = kSettingsItem + 2;
    const int chosen = Menu(g_focus_home, items, input, Style::Home);
    const float px = 488, pw = 424;
    const app::Advice advice = g_focus_home == 0 && choose::PlayEnabled(g) ? LastGameAdvice(g) : app::Advice{};
    g_panel_top = std::min(g_home_y, kH - kBand - 12 - float(items.size()) * 42) - 10;  // the menu's top, as Menu has it
    if (g_focus_home == 0) {
        std::vector<Line> lines = choose::PlayLines(g);
        if (g.play_extra && !advice.dir) {  // the advice needs the room until it's answered
            lines.push_back({""});
            for (Line& x : g.play_extra()) lines.push_back(std::move(x));
        }
        Panel("Play", lines, px, pw);
        if (advice.dir) AdviceCard(advice, px, pw);
    } else if (g_focus_home == 1) {
        Panel(g.game_item, choose::Lines(g), px, pw);
    } else if (g_focus_home == kSetupItem) {
        Panel("Set up controller", SetupLines(), px, pw);
    } else if (g_focus_home < kSettingsItem) {
        const HomeItem& it = g.items[size_t(g_focus_home - 2)];
        Panel(it.heading, it.lines ? it.lines() : std::vector<Line>{}, px, pw);
    } else if (g_focus_home == kSettingsItem) {
        Panel("Settings", {{LockLine(), th.ink, true}, {FpsLine(), th.ink, true},
#if defined(_WIN32)
                           {RendererLine(), th.ink, true},
#endif
                           {""}, {"Frame rate, the frame rate counter and texture packs."}}, px, pw);
    } else if (g_focus_home == kGraphicsItem) {
        Panel("Graphics", {{DisplayLine(), th.ink, true}, {ShapeLine(), th.ink, true}, {ScaleLine(), th.ink, true},
                           {MsaaLine(), th.ink, true}, {AnisoLine(), th.ink, true}, {VsyncLine(), th.ink, true}}, px, pw);
    } else {
        Panel("Exit", {{"Close without starting the game."}}, px, pw);
    }
    if (advice.dir) {
        const std::string to = AdviceShort(advice, advice.to), from = AdviceShort(advice, advice.from);
        DrawBar({{'A', "Enter", "Select"}, {'Y', "T", ("Try " + to).c_str()}, {'X', "K", ("Keep " + from).c_str()}});
        if (input && chosen < 0) {
            if (KeyOnce({ImGuiKey_T, ImGuiKey_GamepadFaceUp}) || Clicked('Y')) AnswerAdvice(advice, true);
            else if (KeyOnce({ImGuiKey_K, ImGuiKey_GamepadFaceLeft}) || Clicked('X')) AnswerAdvice(advice, false);
        }
    } else {
        DrawBar({{'A', "Enter", "Select"}});
    }
    if (chosen < 0) return;
    if (chosen == 0) {
        choose::Play(l);
    } else if (chosen == 1) {
        screen = kChooseGame;
    } else if (chosen == kSetupItem) {
        StartSetup(kHome);
    } else if (chosen < kSettingsItem) {
        const HomeItem& it = g.items[size_t(chosen - 2)];
        if (it.chosen) it.chosen();
    } else if (chosen == kSettingsItem) {
        screen = kSettings;
    } else if (chosen == kGraphicsItem) {
        screen = kGraphics;
    } else if (chosen == kExit) {
        Ask();
    }
}

// fonts rasterised at px times the size they are drawn at on the canvas; text is scaled from there
void AddFonts(const Game& g, float px) {
    ImGuiIO& io = ImGui::GetIO();
    ImFontConfig cfg;
    cfg.FontDataOwnedByAtlas = false;
    cfg.OversampleH = 2;
    // Barlow's Latin (accented letters in folder and file names); other scripts show as '?'
    static const ImWchar kRanges[] = {0x0020, 0x024F, 0x2000, 0x206F, 0x20AC, 0x20AC, 0};
    cfg.GlyphRanges = kRanges;
    auto add = [&](const uint8_t* data, size_t size, float size_px) {
        return io.Fonts->AddFontFromMemoryTTF(const_cast<uint8_t*>(data), int(size), size_px * px, &cfg);
    };
    fonts.title = add(menu_fonts::BarlowCondensed_SemiBold, menu_fonts::BarlowCondensed_SemiBold_size, kTitlePx);
    fonts.heavy = add(menu_fonts::BarlowCondensed_Bold, menu_fonts::BarlowCondensed_Bold_size, 58);
    fonts.number = g.number_upright ? add(menu_fonts::BarlowCondensed_Bold, menu_fonts::BarlowCondensed_Bold_size, g.number_px)
                                    : add(menu_fonts::BarlowCondensed_BoldItalic, menu_fonts::BarlowCondensed_BoldItalic_size, g.number_px);
    fonts.body = add(menu_fonts::Barlow_Regular, menu_fonts::Barlow_Regular_size, 18);
    fonts.medium = add(menu_fonts::Barlow_Medium, menu_fonts::Barlow_Medium_size, kRowPx);
    if (!fonts.title || !fonts.heavy || !fonts.number || !fonts.body || !fonts.medium) {
        LOGW("launcher: fonts failed to load; using ImGui's");
        fonts.title = fonts.heavy = fonts.number = fonts.body = fonts.medium = io.Fonts->AddFontDefault();
    }
}

void Setup(app::Launcher& l, const Game& g) {
    l.confirm_close = true;  // the window's close button asks, as Exit does
    AddFonts(g, std::max(1.0f, l.height / kH));
}

// a window over the whole display, with the canvas fitted to it
void BeginCanvas(const char* name) {
    const ImGuiIO& io = ImGui::GetIO();
    ImGui::SetNextWindowPos({0, 0});
    ImGui::SetNextWindowSize(io.DisplaySize);
    ImGui::Begin(name, nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoBackground |
                     ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoBringToFrontOnFocus);
    c.dl = ImGui::GetWindowDrawList();
    c.win_w = io.DisplaySize.x, c.win_h = io.DisplaySize.y;
    c.s = std::min(c.win_w / kW, c.win_h / kH);
    c.origin = {(c.win_w - kW * c.s) / 2, (c.win_h - kH * c.s) / 2};
}

void DrawToast() {
    const Theme& th = T();
    const double age = ImGui::GetTime() - g_saved_at;
    if (age > 1.6) return;
    const float a = age < 1.2 ? 1.0f : float((1.6 - age) / 0.4);
    const float w = 92, h = 30, x = kW - 48 - w, y = 36;
    c.dl->AddRectFilled(c.P(x, y), c.P(x + w, y + h), Alpha(th.raised, a), c.S(6));
    c.dl->AddRect(c.P(x, y), c.P(x + w, y + h), Alpha(th.hairline, a), c.S(6), 0, c.S(1));
    const float thk = c.S(2);
    c.dl->AddLine(c.P(x + 14, y + 15), c.P(x + 19, y + 20), Alpha(th.good, a), thk);
    c.dl->AddLine(c.P(x + 19, y + 20), c.P(x + 28, y + 10), Alpha(th.good, a), thk);
    Text(fonts.medium, 14, x + 38, y + 6, Alpha(th.ink, a), "Saved");
}

}  // namespace

void Frame(app::Launcher& l, const Game& g) {
    g_game = &g;
    if (l.setup) {
        Setup(l, g);
        choose::Setup();
        if (g.setup) g.setup(l);
        return;
    }
    choose::Poll(l);
    // Home's focus goes on to Play once the game chosen under it is found
    static bool found = false;
    if (GameFound() && !found && g_focus_home == 1) g_focus_home = 0;
    found = GameFound();
    if (g.poll) g.poll(l);
    choose::TakePick(l);
    // the window's close button: the same confirm as Exit; pressed again while it asks, it closes
    if (l.close_requested) {
        l.close_requested = false;
        if (g_leaving == Leaving::No) Ask();
        else if (g_leaving == Leaving::Asking) l.Quit();
    }

    g_in_launcher = true;
    BeginCanvas("##launcher");

    const bool busy = (g.busy && g.busy()) || choose::Busy();
    // the first start: once the game is found, offer settings for this PC (answered once, remembered)
    if (g.hardware_checked && !*g.hardware_checked && !g_offered && screen == kHome && GameFound())
        g_offered = true, screen = kFirstRun;
    const bool input = !busy && g_leaving == Leaving::No && ImGui::GetTime() >= g_guard_until;
    g_panel_top = 106;
    g_click = input ? g_click_next : 0;
    g_click_next = 0;
    g_dialog_up = g_leaving != Leaving::No;
    if (g.backdrop) g.backdrop();
    else c.dl->AddRectFilled({0, 0}, {c.win_w, c.win_h}, g.theme.bg);
    switch (screen) {
    case kHome: HomeScreen(l, g, input); break;
    case kSettings: SettingsScreen(g, input); break;
    case kGraphics: GraphicsScreen(g, input); break;
    case kFirstRun: OfferScreen(g, input, true); break;
    case kDetect: OfferScreen(g, input, false); break;
    case kController: ControllerScreen(input); break;
    case kChooseGame: choose::GameScreen(g, input); break;
    case kBrowse: choose::BrowserScreen(l, input); break;
    default:
        if (g.draw) g.draw(l, screen, input);
        break;
    }
    DrawToast();
    ExitDialog(l, !((g.busy && g.busy()) || choose::Busy()));  // again: a screen may have started a slow step this frame
    ImGui::End();
}

// ---- the first start of a build without the game's code ----

const Game& DefaultLook() {
    static const Game g = [] {
        Game m;
        m.theme = {IM_COL32(16, 18, 24, 255),   IM_COL32(28, 31, 40, 255),  IM_COL32(38, 42, 54, 255),
                   IM_COL32(255, 255, 255, 28), IM_COL32(236, 238, 244, 255), IM_COL32(150, 156, 172, 255),
                   IM_COL32(96, 156, 255, 255), IM_COL32(10, 14, 24, 255),  IM_COL32(60, 96, 200, 255),
                   IM_COL32(40, 60, 140, 255),  IM_COL32(96, 200, 140, 255), IM_COL32(240, 96, 96, 255),
                   IM_COL32(240, 190, 90, 255), IM_COL32(0, 0, 0, 160)};
        return m;
    }();
    return g;
}

void PrepareFrame(app::Prepare& p, const Game& g) {
    g_game = &g;
    if (p.setup) {
        AddFonts(g, std::max(1.0f, p.height / kH));
        return;
    }
    BeginCanvas("##prepare");
    const Theme& th = g.theme;
    if (g.backdrop) g.backdrop();
    else c.dl->AddRectFilled({0, 0}, {c.win_w, c.win_h}, th.bg);

    const float x = 48, w = 520;
    float y = 0;
    if (g.lockup) y = g.lockup(x, 64, "First start");
    if (y <= 0) {
        Eyebrow(x, 64, "First start");
        y = 84;
    }
    y = std::max(y + 40, 250.0f);
    Text(fonts.title, kMenuPx, x, y, th.ink, Upper("Preparing the game from your disc"));
    Text(fonts.body, kBodyPx, x, y + 46, th.ink_faint,
         "This happens once, and takes a few minutes. Later starts go straight to the game.", w);

    // the bar, with the stage beneath it and the share done at its right
    const float by = y + 112, bh = 6, f = std::clamp(p.fraction, 0.0f, 1.0f);
    c.dl->AddRectFilled(c.P(x, by), c.P(x + w, by + bh), th.surface, c.S(bh / 2));
    if (f > 0) c.dl->AddRectFilled(c.P(x, by), c.P(x + w * f, by + bh), th.accent, c.S(bh / 2));
    // a light running along the filled part while it works
    const float run = float(std::fmod(ImGui::GetTime() * 0.6, 1.0));
    if (f > 0.02f && f < 1) {
        const float cx = x + w * f * run;
        c.dl->AddRectFilledMultiColor(c.P(std::max(x, cx - 40), by), c.P(cx, by + bh), Alpha(th.ink, 0), Alpha(th.ink, 0.35f),
                                      Alpha(th.ink, 0.35f), Alpha(th.ink, 0));
    }
    Text(fonts.medium, kRowPx - 4, x, by + 18, th.ink, p.stage);
    const std::string pct = std::to_string(int(f * 100 + 0.5f)) + "%";
    Text(fonts.medium, kRowPx - 4, x + w - TextWidth(fonts.medium, kRowPx - 4, pct), by + 18, th.ink, pct);
    const int secs = int(p.seconds);
    char elapsed[32];
    std::snprintf(elapsed, sizeof elapsed, "%d:%02d", secs / 60, secs % 60);
    Text(fonts.body, kCaptionPx + 1, x, by + 44, th.ink_faint, elapsed);

    const char* note = "Closing the window stops it; it carries on from there next time.";
    const float top = (c.win_h - c.S(kBand) - c.origin.y) / c.s;
    Text(fonts.medium, kCaptionPx + 1, kW - 48 - TextWidth(fonts.medium, kCaptionPx + 1, note), top + 26, th.ink_faint, note);
    ImGui::End();
}

// ---- the in-game panel ----

namespace {

bool g_pause_open = false;
int g_pause_focus = 0;
double g_sticks_since = -1;   // both stick clicks held since then; -1: not held
bool g_sticks_spent = false;  // the hold that opened (or closed) the panel: let go before it counts again
enum class Quit { No, Asking };
Quit g_quit = Quit::No;
int g_quit_focus = 0;  // 0 Keep playing, 1 Quit
std::atomic<bool> g_close_asked{false};  // the window's close button, from the window thread
std::atomic<bool> g_quit_up{false};      // the confirm is up: a second close closes the window
bool g_quit_from_play = false;           // the window's close opened it during play: Keep playing goes back to the game

void OpenPause() {
    g_pause_open = true, g_pause_focus = 0, screen = kHome;
    g_guard_until = ImGui::GetTime() + 0.25;  // the press that opened it doesn't choose
    app::SetPaused(true);
}

void ClosePause() {
    g_pause_open = false, g_quit = Quit::No, g_quit_up = false;
    app::SetPaused(false);
}

void AskQuit() {
    g_quit = Quit::Asking, g_quit_focus = 0, g_quit_up = true, g_quit_from_play = false;
    g_confirm_guard = ImGui::GetTime() + 0.5;  // a mashed button doesn't answer it
}

// F1, or both stick clicks held for half a second
bool Toggled() {
    bool toggled = ImGui::IsKeyPressed(ImGuiKey_F1, false);
    if (ImGui::IsKeyDown(ImGuiKey_GamepadL3) && ImGui::IsKeyDown(ImGuiKey_GamepadR3)) {
        if (g_sticks_since < 0) g_sticks_since = ImGui::GetTime();
        if (!g_sticks_spent && ImGui::GetTime() - g_sticks_since >= 0.5) toggled = true, g_sticks_spent = true;
    } else {
        g_sticks_since = -1, g_sticks_spent = false;
    }
    return toggled;
}

void PauseHome(const Game& g, bool input) {
    const Theme& th = g.theme;
    DrawTitle("Paused");
    const std::vector<Item> items = {{"Resume"}, {"Settings"}, {"Graphics"}, {"Quit to desktop", true, "", true}};
    const int chosen = Menu(g_pause_focus, items, input);
    std::vector<Line> lines;
    const char* heading = items[size_t(g_pause_focus)].label.c_str();
    switch (g_pause_focus) {
    case 0: lines = {{"Back to the game, where you left it."}}; break;
    case 1:
        lines = {{LockLine(), th.ink, true}, {FpsLine(), th.ink, true},
#if defined(_WIN32)
                 {RendererLine(), th.ink, true},
#endif
                 {""}, {"Frame rate, the frame rate counter and texture packs."}};
        break;
    case 2:
        lines = {{DisplayLine(), th.ink, true}, {ShapeLine(), th.ink, true}, {ScaleLine(), th.ink, true},
                 {MsaaLine(), th.ink, true}, {AnisoLine(), th.ink, true}, {VsyncLine(), th.ink, true}};
        break;
    default: lines = {{"Close the game. Anything since your last save in the game is lost."}}; break;
    }
    if (g_restart_pending && g_pause_focus != 3) {
        lines.push_back({""});
        lines.push_back({"Some of your changes take effect the next time you start the game.", th.warn});
    }
    Panel(heading, lines);
    DrawBar({{'A', "Enter", "Select"}, {'B', "Esc", "Resume"}});
    if (chosen == 0) ClosePause();
    else if (chosen == 1) screen = kSettings, g_focus_settings = 0;
    else if (chosen == 2) screen = kGraphics, g_focus_graphics = 0;
    else if (chosen == 3) AskQuit();
    else if (g_pause_open && Back(input)) ClosePause();
}

// Quit to desktop? Keep playing (the focus) or Quit (in the danger colour), as the launcher's Exit asks
void QuitDialog(bool input) {
    const int chosen = Confirm("Quit to desktop?", "Anything since your last save in the game is lost.", "Keep playing", "Quit",
                               g_quit_focus, g_confirm_guard, input);
    if (chosen == 0) {
        g_quit = Quit::No, g_quit_up = false;
        if (g_quit_from_play) ClosePause();
    } else if (chosen == 1) {
        LOGR("game: quit to desktop from the in-game panel");
        app::RequestQuit();
    }
}

}  // namespace

void PauseSetup(const Game& g) {
    if (!ImGui::GetCurrentContext()) return;
    g_game = &g;
    g_in_game = true;
    // the overlay's fonts are baked once: at the display's size, so they are only ever scaled down in a window
    const app::Mode out = app::OutputPixels();
    AddFonts(g, std::clamp(float(out.height ? out.height : 1080) / kH, 1.0f, 2.5f));
    // the window's close button opens the quit confirm; pressed again while it asks, the window closes
    app::close_requested = [] {
        if (g_quit_up.load()) return false;
        g_close_asked = true;
        return true;
    };
}

bool PausePanel(const Game& g) {
    g_game = &g;
    g_in_game = true;
    if (!fonts.title) return false;  // PauseSetup hasn't run
    bool toggled = Toggled();
    if (g_close_asked.exchange(false)) {
        const bool playing = !g_pause_open;
        if (playing) OpenPause();
        AskQuit();
        g_quit_from_play = playing;
        toggled = false;
    }
    if (toggled) {
        if (g_pause_open) ClosePause();
        else OpenPause();
    }
    if (!g_pause_open) return false;
    g_in_launcher = false;
    BeginCanvas("##pause");
    const Theme& th = g.theme;
    c.dl->AddRectFilled({0, 0}, {c.win_w, c.win_h}, Alpha(th.bg, 0.86f));  // the paused game, dimmed behind the pages
    const bool input = ImGui::GetTime() >= g_guard_until;
    g_panel_top = 106;
    g_click = input ? g_click_next : 0;
    g_click_next = 0;
    g_dialog_up = g_quit == Quit::Asking;
    const bool pages = input && !g_dialog_up;
    switch (screen) {
    case kSettings: SettingsScreen(g, pages); break;
    case kGraphics: GraphicsScreen(g, pages); break;
    case kDetect: OfferScreen(g, pages, false); break;
    default: PauseHome(g, pages); break;
    }
    DrawToast();
    if (g_quit == Quit::Asking) QuitDialog(input);
    ImGui::End();
    return g_pause_open;
}

}  // namespace menu
