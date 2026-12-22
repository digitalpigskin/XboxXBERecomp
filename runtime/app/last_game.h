#pragma once
// How the last game ran, for the startup menu to offer one step of settings down or up (issue #11 of the game).
// While the title says the player is in play (GameInfo::in_play), each second's presents and GPU time are counted;
// the summary is a small file beside the settings, on this PC only. Nothing changes until the player says yes.
#include <cstdint>
#include <string>

namespace app {

struct LastGame {
    uint32_t seconds = 0;  // in play; 0: no game measured yet
    uint32_t dipped = 0;   // of those, the ones below kSteadyFps
    // GPU time per frame over those seconds: the median, the 95th percentile, and the median of the dipped ones.
    // 0: not measured
    float gpu_ms = 0, gpu_high_ms = 0, gpu_dip_ms = 0;
    // what it ran with
    uint32_t render_percent = 100, msaa = 0, width = 0, height = 0;
    std::string renderer;
    // the last settings (at this size and renderer) the graphics card couldn't hold: never offered again; percent 0: none
    uint32_t slow_percent = 0, slow_msaa = 0;
    int declined = 0;  // the player kept these settings when offered a step: -1 down, 1 up
};

constexpr double kSteadyFps = 57;
constexpr uint32_t kLastGameMinSeconds = 120;  // less play than this says too little, and leaves the last file alone

// a step of settings: anti-aliasing or the render scale, from one value to another
struct Advice {
    int dir = 0;  // -1 down, 1 up, 0 none
    bool msaa = false;
    uint32_t from = 0, to = 0;
};

inline bool SameSetup(const LastGame& a, const LastGame& b) {
    return a.width == b.width && a.height == b.height && a.renderer == b.renderer;
}

// more than 5 % of the seconds dipped, and the graphics card was busy for most of the frame in them: a dip with the
// card idle is the processor's or the display's, which a step down wouldn't cure
inline bool TooSlow(const LastGame& g) {
    return g.seconds >= kLastGameMinSeconds && g.dipped * 20 > g.seconds && g.gpu_dip_ms >= 14;
}

// The step the last game suggests for settings `now` (its render_percent, msaa, size and renderer are read).
// max_msaa: the most this PC is offered (its memory). One step at a time, the next game measures the result.
inline Advice Advise(const LastGame& g, const LastGame& now, uint32_t max_msaa) {
    const uint32_t msaa = g.msaa < 2 ? 0 : g.msaa;
    if (g.seconds < kLastGameMinSeconds || !SameSetup(g, now)) return {};
    if (g.render_percent != now.render_percent || msaa != (now.msaa < 2 ? 0 : now.msaa)) return {};
    if (TooSlow(g)) {
        if (g.declined == -1) return {};
        const uint32_t p = g.render_percent;
        if (p > 100) return {-1, false, p, p > 150 ? 150u : p > 125 ? 125u : 100u};
        if (msaa) return {-1, true, msaa, msaa > 4 ? 4u : msaa > 2 ? 2u : 0u};
        if (p > 50) return {-1, false, p, p > 75 ? 75u : 50u};
        return {};
    }
    // a steady 60 (at most 1 % dipped) over a longer game, with the card busy for well under half of the frame
    if (g.declined == 1 || g.seconds < 300 || g.dipped * 100 > g.seconds || g.gpu_high_ms <= 0 || g.gpu_high_ms > 7) return {};
    Advice a;
    if (g.render_percent < 100) a = {1, false, g.render_percent, g.render_percent < 75 ? 75u : 100u};
    else if (msaa < 8) a = {1, true, msaa, msaa ? msaa * 2 : 2u};
    else return {};
    if (a.msaa && a.to > max_msaa) return {};
    const uint32_t to_percent = a.msaa ? g.render_percent : a.to, to_msaa = a.msaa ? a.to : msaa;
    if (g.slow_percent && to_percent >= g.slow_percent && to_msaa >= g.slow_msaa) return {};
    return a;
}

// ---- measuring (last_game.cpp) ----
void NoteFrame();       // the title's thread, once a presented frame
void NoteFrameBreak();  // this frame's time isn't play's (the in-game panel was up)
void SaveLastGame();    // at exit
// ---- the menu ----
LastGame ReadLastGame();
LastGame CurrentSetup();  // the settings, size and renderer now
void DeclineLastGame(int dir);

}  // namespace app
