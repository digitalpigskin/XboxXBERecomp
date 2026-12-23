// Choosing files in the startup menu (menu.h): where the game is and whether it's the right one (the Choose Game
// screen, app::ProbeGame), and the file browser every pick goes through. The browser works from a pad; the system's
// own dialog stays one button away (Y / F3) where it can be used (app::Launcher::system_picker). Browse modes are
// data: the game's disc image is the SDK's own mode, and a game adds its own (menu::BrowseMode, menu::Browse).
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "menu/choose.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>

#include "core/log.h"

namespace menu {

namespace {

namespace fs = std::filesystem;
Canvas& c = canvas;

// ---- the game: where it is looked for, and what was found there ----

std::string g_where;          // UTF-8: the place the game is looked for
bool g_chosen = false;        // from the menu or the settings file, not the assets folder
app::GameProbe g_probe{app::GameMatch::None, {}, "looking for the game..."};
std::future<app::GameProbe> g_probing;
int g_focus_game = 0;

void Probe(std::string where) {
    g_where = where;
    g_probe = {app::GameMatch::None, {}, "checking..."};
    g_probing = std::async(std::launch::async, [where] { return app::ProbeGame(app::PathFromUtf8(where)); });
}

bool Probing() { return g_probing.valid() && g_probing.wait_for(std::chrono::seconds(0)) != std::future_status::ready; }

// "name  (folder)" on one line of a panel (w wide, in the panel's body text): the folder is shortened from its start,
// then the name from its middle, so the line never wraps inside the path
std::string ShortPath(const std::string& p, float w = 268) {
    fs::path path = app::PathFromUtf8(p);
    std::string name = app::Utf8(path.filename());
    std::string parent = app::Utf8(path.parent_path());
    auto fits = [&](const std::string& t) { return TextWidth(fonts.body, kBodyPx, t) <= w; };
    auto utf8_start = [](const std::string& s, size_t i) {  // not inside a multi-byte character
        while (i < s.size() && (uint8_t(s[i]) & 0xC0) == 0x80) i++;
        return i;
    };
    std::string line = name + "  (" + parent + ")";
    for (size_t cut = 0; !fits(line) && cut < parent.size(); cut += 2) {
        cut = utf8_start(parent, cut);
        line = name + "  (..." + parent.substr(cut) + ")";
    }
    if (fits(line)) return line;
    // the name alone is too long: keep its start and its end (the extension)
    for (size_t keep = name.size(); keep > 8; keep--) {
        const size_t head = utf8_start(name, keep / 2), tail = utf8_start(name, name.size() - keep / 2);
        line = name.substr(0, head) + "..." + name.substr(tail);
        if (fits(line)) return line;
    }
    return line;
}

// ---- the browser ----

struct Entry {
    enum Kind { Choose, Up, Folder, File, Place } kind;
    std::string label;
    fs::path path;
};

struct Browser {
    const BrowseMode* mode = nullptr;
    int back = kHome;     // where B leaves to
    bool places = false;  // the list of starting places rather than a folder
    fs::path dir;
    std::vector<Entry> entries;
    int focus = 0, top = 0;
    std::string error;
} g_br;

std::map<std::string, fs::path> g_last_dirs;  // this session's last folder, per mode history
const BrowseMode* g_pick = nullptr;           // a system dialog is open for this mode

fs::path& LastDir(const BrowseMode& mode) { return g_last_dirs[mode.history]; }

// the SDK's own mode: the game itself
const BrowseMode& GameMode() {
    static const BrowseMode m = [] {
        BrowseMode b;
        b.title = "Choose your disc";
        b.extensions = {".ISO", ".XISO", ".XBE"};
        b.choose_label = "Use this folder";
        b.choose_hint = "For extracted files";
        b.kinds = {{".ISO", "Disc image"}, {".XISO", "Disc image"}, {".XBE", "Extracted game"}};
        b.help = "Pick your disc image (.iso, .xiso), or the folder you extracted it to.";
        b.history = "game";
        b.dialog_name = "Disc images and xbe";
        b.dialog_filters = "iso;xiso;xbe";
        b.chosen = [](const std::string& path, bool) {
            g_chosen = true;
            Probe(path);
            screen = kChooseGame;
        };
        return b;
    }();
    return m;
}

fs::path HomeDir() {
    for (const char* v : {"USERPROFILE", "HOME"})
        if (const char* h = std::getenv(v); h && *h) return app::PathFromUtf8(h);
    return {};
}

bool Matches(const BrowseMode& mode, const fs::path& p) {
    const std::string ext = Upper(app::Utf8(p.extension()));
    return std::find(mode.extensions.begin(), mode.extensions.end(), ext) != mode.extensions.end() && (!mode.shown || mode.shown(p));
}

// The places the browser starts from, in the device's order (app::ActiveDevice): on a Deck or handheld its cards and
// internal storage lead, with an emulation folder's Xbox games where one exists; on a TV the removable drives lead
void LoadPlaces() {
    g_br.places = true;
    g_br.error.clear();
    g_br.entries.clear();
    std::error_code ec;
    auto add = [&](const std::string& label, const fs::path& p) {
        if (p.empty() || !fs::is_directory(p, ec)) return;
        for (const Entry& e : g_br.entries)
            if (e.path == p) return;
        g_br.entries.push_back({Entry::Place, label, p});
    };
    const app::Device device = app::ActiveDevice();
    const bool deck = device == app::Device::DeckGaming || device == app::Device::DeckDesktop;
    const bool handheld = deck || app::PadFirst(device);
    const fs::path home = HomeDir();
    // a common emulation-folder layout keeps the Xbox games here, in the home folder or on a card
    auto emulation = [&](const std::string& label, const fs::path& root) { add(label, root / "Emulation" / "roms" / "xbox"); };

    struct Drive {
        std::string label;
        fs::path path;
        bool removable;
    };
    std::vector<Drive> drives;
#if defined(_WIN32)
    // drive letters from the system's list, without touching the media: probing an empty card reader or a
    // disconnected network drive can block for seconds. Network drives are listed, not checked.
    const DWORD letters = GetLogicalDrives();
    for (int d = 0; d < 26; d++) {
        if (!(letters & (1u << d))) continue;
        const wchar_t root[] = {wchar_t(L'A' + d), L':', L'\\', 0};
        const UINT type = GetDriveTypeW(root);
        if (type == DRIVE_NO_ROOT_DIR || type == DRIVE_UNKNOWN) continue;
        const std::string letter = std::string(1, char('A' + d)) + ":";
        const char* kind = type == DRIVE_REMOTE ? "Network " : type == DRIVE_REMOVABLE ? "Removable " : type == DRIVE_CDROM ? "Disc " : "Drive ";
        drives.push_back({kind + letter, fs::path(root), type == DRIVE_REMOVABLE});
    }
#else
    // removable media mounts under /run/media/<user> (and, on older SteamOS, a card straight under /run/media), or
    // /media; other mounted drives under /mnt
    // a card in a card slot (an SD reader's mmcblk device, as /proc/mounts lists the mount) is named as one
    std::map<std::string, std::string> sources;  // mount point -> device
    {
        std::ifstream mounts("/proc/mounts");
        std::string dev, point, rest;
        while (mounts >> dev >> point && std::getline(mounts, rest)) {
            // the file writes a space in a name as \040 (a card's label often has one)
            for (size_t at; (at = point.find("\\040")) != std::string::npos;) point.replace(at, 4, " ");
            sources[point] = dev;
        }
    }
    auto card = [&](const fs::path& p) { return sources[p.string()].starts_with("/dev/mmcblk"); };
    const fs::path user_media = fs::path("/run/media") / app::PathFromUtf8(std::getenv("USER") ? std::getenv("USER") : "");
    for (const fs::path base : {user_media, fs::path("/run/media"), fs::path("/media"), fs::path("/mnt")})
        for (const auto& e : fs::directory_iterator(base, fs::directory_options::skip_permission_denied, ec)) {
            if (!e.is_directory(ec) || e.path() == user_media) continue;
            if (base == fs::path("/run/media") && !e.path().filename().string().starts_with("mmcblk")) continue;  // a user's folder
            const bool removable = base != fs::path("/mnt");
            drives.push_back({(card(e.path()) ? "microSD " : "Drive ") + app::Utf8(e.path().filename()), e.path(), removable});
        }
#endif

    if (!LastDir(*g_br.mode).empty()) add("Last Folder Used", LastDir(*g_br.mode));
    if (!g_where.empty()) {
        fs::path gp = app::PathFromUtf8(g_where);
        add("Where Your Game Is", fs::is_directory(gp, ec) ? gp : gp.parent_path());
    }
    // a drive: on Windows listed without checking its media (above), so only by path
    auto drive = [&](const Drive& d) {
#if defined(_WIN32)
        if (std::none_of(g_br.entries.begin(), g_br.entries.end(), [&](const Entry& e) { return e.path == d.path; }))
            g_br.entries.push_back({Entry::Place, d.label, d.path});
#else
        add(d.label, d.path);
#endif
    };
    if (handheld) {
        for (const Drive& d : drives)
            if (d.removable) drive(d);
        add(deck ? "Internal Storage" : "Home", home);
        add("Downloads", home / "Downloads");
#if !defined(_WIN32)  // a card's folders are looked at only where that can't block (above)
        for (const Drive& d : drives)
            if (d.removable) emulation("Xbox Games on " + d.label, d.path);
#endif
        emulation("Xbox Games (Emulation)", home);
    } else if (device == app::Device::Tv) {
        for (const Drive& d : drives)
            if (d.removable) drive(d);
    }
    add("Home", home);
    for (const char* sub : {"Desktop", "Documents", "Downloads", "Games"}) add(sub, home / sub);
    add("This Program's Folder", app::ExeDir());
    for (const Drive& d : drives) drive(d);
#if !defined(_WIN32)
    add("Computer (/)", fs::path("/"));
#endif
    g_br.focus = g_br.top = 0;
}

void LoadDir(const fs::path& dir) {
    g_br.places = false;
    g_br.dir = dir;
    g_br.error.clear();
    g_br.entries.clear();
    {
        const fs::path parent = dir.parent_path();
        const bool top = parent.empty() || parent == dir;
        std::string pname = top ? std::string() : app::Utf8(parent.filename());
        if (!top && pname.empty()) pname = app::Utf8(parent);  // a drive or /
        g_br.entries.push_back({Entry::Up, top ? "Up to places" : "Up one folder", top ? fs::path() : parent});
    }
    std::vector<Entry> folders, files;
    std::error_code ec;
    fs::directory_iterator it(dir, fs::directory_options::skip_permission_denied, ec), end;
    if (ec) g_br.error = "This folder cannot be opened.";
    for (; !ec && it != end; it.increment(ec)) {
        std::error_code ec2;
        const std::string name = app::Utf8(it->path().filename());
        if (name.empty() || name[0] == '.' || name[0] == '$') continue;  // hidden and system entries
#if defined(_WIN32)
        // and Windows' own: hidden or system (the profile's junctions to old folder names open to nothing)
        if (const DWORD a = GetFileAttributesW(it->path().c_str());
            a != INVALID_FILE_ATTRIBUTES && (a & (FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM)))
            continue;
#endif
        if (it->is_directory(ec2)) folders.push_back({Entry::Folder, name, it->path()});
        else if (it->is_regular_file(ec2) && Matches(*g_br.mode, it->path())) files.push_back({Entry::File, name, it->path()});
    }
    auto by_name = [](const Entry& a, const Entry& b) { return Upper(a.label) < Upper(b.label); };
    std::sort(folders.begin(), folders.end(), by_name);
    std::sort(files.begin(), files.end(), by_name);
    // what can be chosen first, then where to look: files, folders, and choosing the folder itself last
    for (auto* v : {&files, &folders}) g_br.entries.insert(g_br.entries.end(), v->begin(), v->end());
    if (!g_br.mode->choose_label.empty()) g_br.entries.push_back({Entry::Choose, g_br.mode->choose_label, dir});
    // The focus on the file a player most likely wants, so A at once takes it: the one in use (the game chosen
    // before), else the first of the mode's first kind (a disc image before the default.xbe beside it).
    g_br.focus = 0;
    const std::string current = GamePath();
    size_t best = SIZE_MAX;
    for (size_t i = 0; i < files.size(); i++) {
        if (!current.empty() && app::Utf8(files[i].path) == current) {
            g_br.focus = int(i) + 1;
            break;
        }
        const std::string ext = Upper(app::Utf8(files[i].path.extension()));
        const size_t rank = size_t(std::find(g_br.mode->extensions.begin(), g_br.mode->extensions.end(), ext) - g_br.mode->extensions.begin());
        if (rank < best) best = rank, g_br.focus = int(i) + 1;
    }
    g_br.top = 0;
}

// a path chosen in the browser or the system's dialog: the mode's folder is remembered, then the mode answers
void Chosen(const BrowseMode& mode, const fs::path& path, bool from_dialog) {
    std::error_code ec;
    LastDir(mode) = fs::is_directory(path, ec) ? path : path.parent_path();
    if (mode.chosen) mode.chosen(app::Utf8(path), from_dialog);
}

std::string Fit(ImFont* f, float px, std::string t, float w) {
    if (TextWidth(f, px, t) <= w) return t;
    while (!t.empty() && TextWidth(f, px, t + "...") > w) t.pop_back();
    return t + "...";
}

// the strip above the list: where the browser is, as a trail of folders; a click on one goes there
void Location(bool input) {
    const Theme& th = CurrentTheme();
    const float x0 = 48, y = 100, h = 32, x1 = 568;
    c.dl->AddRectFilled(c.P(x0, y), c.P(x1, y + h), th.surface, c.S(6));
    c.dl->AddRect(c.P(x0, y), c.P(x1, y + h), th.hairline, c.S(6), 0, c.S(1));
    if (g_br.places) {
        Eyebrow(x0 + 14, y + 9, "Places");
        return;
    }
    // the folders from the root down; as many of the last ones as fit, the current one last and brightest
    std::vector<std::pair<std::string, fs::path>> trail;
    for (fs::path p = g_br.dir;; p = p.parent_path()) {
        std::string name = app::Utf8(p.filename());
        if (name.empty()) name = app::Utf8(p);  // the root: C:\ or /
        trail.insert(trail.begin(), {name, p});
        if (p.parent_path().empty() || p.parent_path() == p) break;
    }
    const std::string sep = "  >  ";
    const float px = kBodyPx, room = x1 - x0 - 28;
    size_t first = trail.size() - 1;
    float used = TextWidth(fonts.medium, px, Fit(fonts.medium, px, trail.back().first, room));
    while (first > 0) {
        const float add = TextWidth(fonts.body, px, trail[first - 1].first + sep);
        if (used + add + TextWidth(fonts.body, px, "...  >  ") > room) break;
        used += add;
        first--;
    }
    float tx = x0 + 14;
    if (first > 0) {
        Text(fonts.body, px, tx, y + 6, th.ink_faint, "..." + sep);
        tx += TextWidth(fonts.body, px, "..." + sep);
    }
    for (size_t i = first; i < trail.size(); i++) {
        const bool last = i + 1 == trail.size();
        const std::string name = last ? Fit(fonts.medium, px, trail[i].first, x1 - 14 - tx) : trail[i].first;
        ImFont* f = last ? fonts.medium : fonts.body;
        const float tw = TextWidth(f, px, name);
        const bool hover = input && !last && ImGui::IsMouseHoveringRect(c.P(tx - 4, y + 2), c.P(tx + tw + 4, y + h - 2), false);
        if (hover) c.dl->AddRectFilled(c.P(tx - 4, y + 4), c.P(tx + tw + 4, y + h - 4), Alpha(th.ink, 0.08f), c.S(4));
        Text(f, px, tx, y + 6, last ? th.ink : hover ? th.ink : th.ink_faint, name);
        tx += tw;
        if (!last) {
            Text(fonts.body, px, tx, y + 6, Alpha(th.ink_faint, 0.7f), sep);
            tx += TextWidth(fonts.body, px, sep);
        }
        if (hover && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            const fs::path to = trail[i].second;
            LoadDir(to);
            return;
        }
    }
}

}  // namespace

void Browse(const BrowseMode& mode, int back) {
    g_br.mode = &mode;
    g_br.back = back;
    screen = kBrowse;
    fs::path start = LastDir(mode);
    std::error_code ec;
    if (start.empty() && &mode == &GameMode() && !g_where.empty()) {
        fs::path gp = app::PathFromUtf8(g_where);
        start = fs::is_directory(gp, ec) ? gp : gp.parent_path();
    }
    if (!start.empty() && fs::is_directory(start, ec)) LoadDir(start);
    else LoadPlaces();
}

bool GameFound() { return g_probe.match == app::GameMatch::This; }
const std::string& GamePath() { return g_where; }

namespace choose {

void Setup() {
    std::string where = app::Get().game;
    g_chosen = !where.empty();
    if (where.empty()) where = app::Utf8(app::AssetsDir());
    if (!where.empty()) Probe(where);
    else g_probe = {app::GameMatch::None, {}, "no game chosen"};
}

void Poll(app::Launcher& l) {
    // a file or folder dropped on the window, on any screen: taken as the game, as if chosen in the browser
    if (!l.dropped.empty() && !Probing() && !g_pick) GameMode().chosen(l.dropped, true);
    if (g_probing.valid() && g_probing.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        g_probe = g_probing.get();
        LOGR("launcher: %s: %s", g_where.c_str(), g_probe.what.c_str());
        // a game chosen is kept at once, like every other setting: leaving with Exit doesn't lose it
        if (g_chosen && g_probe.match != app::GameMatch::None && app::Get().game != g_where) {
            app::Get().game = g_where;
            app::Save();
        }
    }
}

// the system's dialog (Y in the browser): its answer, a frame or more later
void TakePick(app::Launcher& l) {
    std::string path;
    if (!l.Picked(path)) return;
    const BrowseMode* mode = g_pick;
    g_pick = nullptr;
    if (path.empty() || !mode) return;  // cancelled: still in the browser
    Chosen(*mode, app::PathFromUtf8(path), true);
}

bool Busy() { return Probing() || g_pick != nullptr; }

bool PlayEnabled(const Game& g) { return g_probe.match != app::GameMatch::None || Probing() || (g.busy && g.busy()); }

std::vector<Line> Lines(const Game& g) {
    const Theme& th = g.theme;
    std::vector<Line> l;
    if (g_where.empty()) {
        l.push_back({"No game chosen yet.", th.bad, true});
        l.push_back({"Choose your disc image (.iso, .xiso), or the folder you extracted it to."});
        return l;
    }
    const bool busy = Probing() || (g.busy && g.busy());
    switch (g_probe.match) {
    case app::GameMatch::This: l.push_back({"Ready: " + g_probe.what, th.good, true}); break;
    case app::GameMatch::Other: l.push_back({"A different release of the game", th.warn, true}); break;
    case app::GameMatch::Incomplete: l.push_back({"The game's data files are missing", th.warn, true}); break;
    case app::GameMatch::None:
        l.push_back({busy ? "Checking..." : g_probe.fix.empty() ? "No game found here" : g_probe.what, busy ? th.ink : th.bad, true});
        break;
    }
    l.push_back({ShortPath(app::Utf8(g_probe.name.empty() ? app::PathFromUtf8(g_where) : g_probe.name))});
    if (g_probe.match == app::GameMatch::Other && !g.other_release.empty()) l.push_back({g.other_release});
    if (!busy && g_probe.match == app::GameMatch::None && !g_probe.fix.empty()) l.push_back({g_probe.fix});
    if (g_probe.match == app::GameMatch::Incomplete)
        l.push_back({"Only default.xbe is here. Choose the disc image instead, or extract all of the disc's files."});
    return l;
}

std::vector<Line> PlayLines(const Game& g) {
    if (g_where.empty() || g_probe.match != app::GameMatch::This || Probing()) return Lines(g);
    return {{"Disc found", g.theme.good, true}, {app::Utf8(g_probe.name.empty() ? app::PathFromUtf8(g_where).filename() : g_probe.name.filename())}};
}

void Play(app::Launcher& l) {
    // a game found only in the assets folder stays found that way; a chosen one is remembered
    app::Get().game = g_chosen ? g_where : std::string();
    l.Play();
}

// the disc you have, as a card, and one action under it: choose another (or choose one, with none yet)
void GameScreen(const Game& g, bool input) {
    const Theme& th = g.theme;
    DrawTitle(g.game_item);
    const float x = 48, w = 520, pad = 22, wrap = w - 2 * pad;
    const std::vector<Line> lines = Lines(g);
    float h = pad;
    for (const Line& l : lines) h += WrappedHeight(l.bold ? fonts.medium : fonts.body, l.bold ? 19 : kBodyPx, l.text, wrap) + 6;
    const float ry = 106 + h + 8, rh = 40, bottom = ry + rh + 10;
    c.dl->AddRectFilled(c.P(x - 10, 96), c.P(x + w + 10, bottom), th.surface, c.S(12));
    c.dl->AddRect(c.P(x - 10, 96), c.P(x + w + 10, bottom), th.hairline, c.S(12), 0, c.S(1));
    float ty = 96 + pad;
    for (const Line& l : lines) {
        ImFont* f = l.bold ? fonts.medium : fonts.body;
        const float px = l.bold ? 19 : kBodyPx;
        Text(f, px, x + 12, ty, l.col ? l.col : l.bold ? th.ink : th.ink_faint, l.text, wrap);
        ty += WrappedHeight(f, px, l.text, wrap) + 6;
    }
    const std::string action = g_where.empty() ? "Choose your disc..." : "Choose another...";
    const ImVec2 a = c.P(x, ry), b = c.P(x + w, ry + rh);
    c.dl->AddRectFilled(a, b, th.raised, c.S(6));
    c.dl->AddRect(a, b, Alpha(th.accent, 0.25f), c.S(6), 0, c.S(1));
    c.dl->AddRectFilled(c.P(x, ry + 8), c.P(x + 4, ry + rh - 8), th.accent, c.S(2));
    Text(fonts.medium, kRowPx, x + 20, ry + (rh - kRowPx) / 2 - 1, th.ink, action);
    Text(fonts.body, kBodyPx, x, bottom + 16, th.ink_faint,
         "A disc image (.iso, .xiso), or the folder you extracted it to. You can also drop one on this window.", w);
    DrawBar({{'A', "Enter", g_where.empty() ? "Choose" : "Choose another"}, {'B', "Esc", "Back"}});
    const bool clicked = input && ImGui::IsMouseHoveringRect(a, b, false) && ImGui::IsMouseClicked(ImGuiMouseButton_Left);
    if (input && (clicked || KeyOnce({ImGuiKey_Enter, ImGuiKey_KeypadEnter, ImGuiKey_Space, ImGuiKey_GamepadFaceDown}) || Clicked('A')))
        Browse(GameMode(), kChooseGame);
    else if (Back(input)) screen = kHome;
}

void BrowserScreen(app::Launcher& l, bool input) {
    const Theme& th = CurrentTheme();
    const BrowseMode& mode = *g_br.mode;
    DrawTitle(mode.title, mode.crumb);
    Location(input);  // first: a click there loads another folder before the list is counted
    const float x = 48, y0 = 146, row = 34, w = 520;
    const int rows = 9, n = int(g_br.entries.size());
    if (input && n > 0) {
        if (Key({ImGuiKey_UpArrow, ImGuiKey_GamepadDpadUp, ImGuiKey_GamepadLStickUp})) g_br.focus = (g_br.focus + n - 1) % n;
        if (Key({ImGuiKey_DownArrow, ImGuiKey_GamepadDpadDown, ImGuiKey_GamepadLStickDown})) g_br.focus = (g_br.focus + 1) % n;
        if (Key({ImGuiKey_PageUp, ImGuiKey_GamepadL1, ImGuiKey_LeftArrow, ImGuiKey_GamepadDpadLeft}))
            g_br.focus = std::max(0, g_br.focus - (rows - 1));
        if (Key({ImGuiKey_PageDown, ImGuiKey_GamepadR1, ImGuiKey_RightArrow, ImGuiKey_GamepadDpadRight}))
            g_br.focus = std::min(n - 1, g_br.focus + (rows - 1));
        if (KeyOnce({ImGuiKey_Home})) g_br.focus = 0;
        if (KeyOnce({ImGuiKey_End})) g_br.focus = n - 1;
        const float wheel = ImGui::GetIO().MouseWheel;
        // the focus moves into view with the list, else the view would be put back on it below
        if (wheel != 0) {
            g_br.top = std::clamp(g_br.top - int(wheel * 3), 0, std::max(0, n - rows));
            g_br.focus = std::clamp(g_br.focus, g_br.top, std::min(n, g_br.top + rows) - 1);
        }
    }
    if (g_br.focus < g_br.top) g_br.top = g_br.focus;
    if (g_br.focus >= g_br.top + rows) g_br.top = g_br.focus - rows + 1;
    // a touch screen (a Deck's): a drag on the list scrolls it, and a tap opens a row when the finger lifts
    const ImGuiIO& io = ImGui::GetIO();
    const bool touch = io.MouseSource == ImGuiMouseSource_TouchScreen;
    static bool dragged = false;  // this touch has scrolled, so its lift opens nothing
    static float drag_rows = 0;   // the part of a row dragged so far
    const bool on_list = ImGui::IsMouseHoveringRect(c.P(x - 12, y0 - 2), c.P(x + w, y0 + float(rows) * row), false);
    if (input && touch && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) dragged = false, drag_rows = 0;
    if (input && touch && on_list && ImGui::IsMouseDragging(ImGuiMouseButton_Left, c.S(8))) {
        dragged = true;
        drag_rows += io.MouseDelta.y / c.S(row);
        const int by = int(drag_rows);
        if (by != 0) {
            drag_rows -= float(by);
            g_br.top = std::clamp(g_br.top - by, 0, std::max(0, n - rows));
            g_br.focus = std::clamp(g_br.focus, g_br.top, std::min(n, g_br.top + rows) - 1);
        }
    }
    int chosen = -1;
    // the mouse first, so the whole list is drawn with one focus
    for (int i = g_br.top; input && i < std::min(n, g_br.top + rows); i++) {
        const float y = y0 + float(i - g_br.top) * row;
        if (!ImGui::IsMouseHoveringRect(c.P(x - 12, y - 2), c.P(x + w, y + row - 6), false)) continue;
        if (touch) {
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) g_br.focus = i;
            if (ImGui::IsMouseReleased(ImGuiMouseButton_Left) && !dragged) g_br.focus = chosen = i;
            continue;
        }
        if (MouseMoved()) g_br.focus = i;
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) g_br.focus = chosen = i;
    }
    for (int i = g_br.top; i < std::min(n, g_br.top + rows); i++) {
        const Entry& e = g_br.entries[size_t(i)];
        const float y = y0 + float(i - g_br.top) * row;
        const ImVec2 a = c.P(x - 12, y - 2), b = c.P(x + w, y + row - 6);
        const bool f = g_br.focus == i;
        if (f) {
            c.dl->AddRectFilled(a, b, th.raised, c.S(6));
            c.dl->AddRect(a, b, Alpha(th.accent, 0.25f), c.S(6), 0, c.S(1));
            c.dl->AddRectFilled(c.P(x - 12, y + 4), c.P(x - 8, y + row - 12), th.accent, c.S(2));
        }
        const ImU32 col = e.kind == Entry::Choose ? th.accent : f ? th.ink : Alpha(th.ink, 0.85f);
        // a small mark for the kind: folder tab, page, arrow
        const float ix = x + 2, iy = y + 5;
        if (e.kind == Entry::Folder || e.kind == Entry::Place) {
            c.dl->AddRectFilled(c.P(ix, iy + 4), c.P(ix + 24, iy + 20), col, c.S(2));
            c.dl->AddRectFilled(c.P(ix, iy), c.P(ix + 10, iy + 6), col, c.S(1));
        } else if (e.kind == Entry::File) {  // a disc: a ring with its hole (a page's outline read as a checkbox)
            c.dl->AddCircle(c.P(ix + 12, iy + 10), c.S(10), col, 0, c.S(2));
            c.dl->AddCircleFilled(c.P(ix + 12, iy + 10), c.S(2.5f), col);
        } else if (e.kind == Entry::Up) {
            c.dl->AddTriangleFilled(c.P(ix + 12, iy - 1), c.P(ix + 2, iy + 12), c.P(ix + 22, iy + 12), col);
            c.dl->AddRectFilled(c.P(ix + 8, iy + 12), c.P(ix + 16, iy + 21), col);
        } else {  // choosing the folder: a tick
            const float thk = c.S(2.5f);
            c.dl->AddLine(c.P(ix + 3, iy + 10), c.P(ix + 10, iy + 17), col, thk);
            c.dl->AddLine(c.P(ix + 10, iy + 17), c.P(ix + 22, iy + 2), col, thk);
        }
        // its kind at the right, in small type: "Disc image", "Folder", what choosing the folder is for
        std::string kind;
        if (e.kind == Entry::Folder) kind = "Folder";
        else if (e.kind == Entry::Choose) kind = mode.choose_hint;
        else if (e.kind == Entry::File)
            for (const auto& [ext, words] : mode.kinds)
                if (Upper(app::Utf8(e.path.extension())) == ext) kind = words;
        const float kw = kind.empty() ? 0 : TextWidth(fonts.medium, 13, kind) + 16;
        if (!kind.empty()) Text(fonts.medium, 13, x + w - 12 - kw + 16, y + 6, f ? th.accent : th.ink_faint, kind);
        ImFont* font = e.kind == Entry::File || e.kind == Entry::Folder ? fonts.body : fonts.medium;
        Text(font, 18, x + 38, y + 3, col, Fit(font, 18, e.label, w - 50 - kw));
    }
    if (n > rows) {  // where the window is in the list
        const float h = rows * row - 8, bar = std::max(30.f, h * rows / n), at = (h - bar) * g_br.top / std::max(1, n - rows);
        c.dl->AddRectFilled(c.P(x + w + 8, y0), c.P(x + w + 14, y0 + h), th.raised, c.S(3));
        c.dl->AddRectFilled(c.P(x + w + 8, y0 + at), c.P(x + w + 14, y0 + at + bar), th.accent, c.S(3));
    }
    if (input && chosen < 0 && n > 0 && (KeyOnce({ImGuiKey_Enter, ImGuiKey_KeypadEnter, ImGuiKey_Space, ImGuiKey_GamepadFaceDown}) || Clicked('A')))
        chosen = g_br.focus;

    std::vector<Line> lines;
    lines.push_back({g_br.places ? "Choose where to start." : PathLines(fonts.medium, 18, app::Utf8(g_br.dir), kPanelWrap),
                     th.ink, true});
    if (!g_br.error.empty()) lines.push_back({g_br.error, th.bad});
    lines.push_back({""});
    lines.push_back({mode.help});
    // the focused name in full, where its row had to cut it short
    if (n > 0 && (g_br.entries[size_t(g_br.focus)].kind == Entry::File || g_br.entries[size_t(g_br.focus)].kind == Entry::Folder) &&
        TextWidth(fonts.body, 18, g_br.entries[size_t(g_br.focus)].label) > w - 150)
        lines.push_back({""}), lines.push_back({g_br.entries[size_t(g_br.focus)].label});
    Panel(g_br.places ? "Places" : "This Folder", lines);
    // the system's dialog where the host offers it (app::Launcher::system_picker)
    if (g_br.places && l.system_picker)
        DrawBar({{'A', "Enter", "Open"}, {'B', "Esc", "Back"}, {'P', "PgUp  PgDn", "Page"}, {'Y', "F3", "System file picker"}});
    else if (g_br.places) DrawBar({{'A', "Enter", "Open"}, {'B', "Esc", "Back"}, {'P', "PgUp  PgDn", "Page"}});
    else if (l.system_picker)
        DrawBar({{'A', "Enter", "Open"}, {'B', "Esc", "Up one folder"}, {'P', "PgUp  PgDn", "Page"}, {'X', "F2", "Places"},
                 {'Y', "F3", "System file picker"}});
    else DrawBar({{'A', "Enter", "Open"}, {'B', "Esc", "Up one folder"}, {'P', "PgUp  PgDn", "Page"}, {'X', "F2", "Places"}});

    if (chosen >= 0) {
        const Entry e = g_br.entries[size_t(chosen)];
        switch (e.kind) {
        case Entry::Choose:
        case Entry::File: Chosen(mode, e.path, false); break;
        case Entry::Up:
            if (e.path.empty() || e.path == g_br.dir) LoadPlaces();
            else LoadDir(e.path);
            break;
        case Entry::Folder:
        case Entry::Place: LoadDir(e.path); break;
        }
        return;
    }
    if (Back(input)) {
        // B: up a folder, from the top of a drive to the places, from the places out
        if (g_br.places) screen = g_br.back;
        else if (g_br.dir.parent_path().empty() || g_br.dir.parent_path() == g_br.dir) LoadPlaces();
        else LoadDir(g_br.dir.parent_path());
    }
    if (input && (KeyOnce({ImGuiKey_GamepadFaceLeft, ImGuiKey_F2}) || Clicked('X'))) LoadPlaces();
    if (input && l.system_picker && (KeyOnce({ImGuiKey_GamepadFaceUp, ImGuiKey_F3}) || Clicked('Y'))) {
        g_pick = &mode;
        if (mode.dialog_save) l.PickSaveFile(mode.dialog_name.c_str(), mode.dialog_filters.c_str());
        else l.PickFile(mode.dialog_name.c_str(), mode.dialog_filters.c_str());
    }
}

}  // namespace choose

}  // namespace menu
