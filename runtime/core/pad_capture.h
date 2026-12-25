#pragma once
// Controller setup's logic, apart from SDL and the screen (core/pad_setup.cpp, menu/menu.cpp): which input of an
// unknown controller answers "press A", and the mapping line that comes of it. Header only, so a host tool can test it.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace input {

// what the controller reports at one moment, in SDL's numbering
struct RawPad {
    std::vector<int> axes;         // -32768 to 32767
    std::vector<uint8_t> buttons;  // 0 or 1
    std::vector<uint8_t> hats;     // SDL_HAT_*: 1 up, 2 right, 4 down, 8 left
};

// one input of the controller, as a mapping names it
struct Bind {
    enum class Kind { None, Button, Hat, Axis } kind = Kind::None;
    int index = 0;
    int mask = 0;   // Hat: the direction
    int sign = 1;   // Axis: the way it moved
    bool full = false;  // Axis: it rests at one end (a trigger of its own) or is a stick's whole axis, not half of one

    // "b3", "h0.4", "a1", "a1~" (reversed), "+a2", "-a2"
    std::string Text() const {
        const std::string n = std::to_string(index);
        switch (kind) {
        case Kind::Button: return "b" + n;
        case Kind::Hat: return "h" + n + "." + std::to_string(mask);
        case Kind::Axis:
            if (full) return "a" + n + (sign < 0 ? "~" : "");
            return (sign < 0 ? "-a" : "+a") + n;
        default: return "";
        }
    }
    // the same input of the controller, or part of it
    bool Overlaps(const Bind& o) const {
        if (kind != o.kind || kind == Kind::None || index != o.index) return false;
        if (kind == Kind::Hat) return mask == o.mask;
        if (kind == Kind::Axis) return full || o.full || sign == o.sign;
        return true;
    }
};

enum class Want { Button, Trigger, Stick };  // a stick is asked for right or down, SDL's positive ways

// Watches the controller through one press: waits for it to be at rest, for an input, and for its release, then says
// which input it was. Judged on release, as a trigger can report an axis and a button, the button first.
class Capture {
public:
    void Start(const RawPad& now) { rest_ = now.axes, seen_ = {}, armed_ = false, still_ = 0, calm_ = 0, last_ = now.axes; }

    // the next press, keeping what is known of the axes' rest
    void Next() { armed_ = false, seen_ = {}, still_ = 0, calm_ = 0; }

    bool Held() const { return armed_ && seen_.any; }

    // ms: the time since the last call. True once an input was pressed and let go; got says which, None when it isn't
    // of the kind wanted (a button for a stick).
    bool Update(const RawPad& now, Want want, int ms, Bind& got) {
        if (rest_.size() != now.axes.size()) Start(now);
        const bool pressed = Digital(now);
        if (!armed_) {
            Settle(now, pressed, ms);
            if (pressed || Moved(now, kRest)) return false;
            armed_ = true;
            seen_ = {};
            seen_.first.assign(now.axes.size(), 0), seen_.low = seen_.high = now.axes;
            return false;
        }
        for (size_t i = 0; i < now.buttons.size(); i++)
            if (now.buttons[i] && seen_.button < 0) seen_.button = int(i), seen_.any = true;
        for (size_t i = 0; i < now.hats.size(); i++)
            if (OneWay(now.hats[i]) && seen_.hat < 0) seen_.hat = int(i), seen_.mask = now.hats[i], seen_.any = true;
        for (size_t i = 0; i < now.axes.size(); i++) {
            const int v = now.axes[i];
            if (v < seen_.low[i]) seen_.low[i] = v;
            if (v > seen_.high[i]) seen_.high[i] = v;
            if (!seen_.first[i] && std::abs(v - rest_[i]) > kPress) seen_.first[i] = v > rest_[i] ? 1 : -1, seen_.any = true;
            // an axis that went to one end and then the other is a trigger whose rest was not known (SDL and some
            // drivers report 0 until it first moves): the end it went to first is its rest
            if (seen_.first[i] && std::abs(rest_[i]) < kEnd && seen_.low[i] < -kEnd && seen_.high[i] > kEnd &&
                want == Want::Trigger)
                rest_[i] = seen_.first[i] < 0 ? -32768 : 32767, seen_.first[i] = -seen_.first[i];
        }
        // let go, and for a moment: a trigger whose rest isn't known yet passes the middle on its way
        calm_ = !seen_.any || pressed || Moved(now, kRest) ? 0 : calm_ + ms;
        if (calm_ < kCalmMs) return false;
        got = Choose(want);
        Next();
        return true;
    }

private:
    static constexpr int kPress = 20000;  // an axis this far from its rest was pressed
    static constexpr int kRest = 9000;    // and this near is let go
    static constexpr int kCalmMs = 100;   // for this long
    static constexpr int kEnd = 28000;    // this far out is an end of its travel
    struct Seen {
        bool any = false;
        int button = -1, hat = -1, mask = 0;
        std::vector<int> first, low, high;  // per axis: the way it first went (0: it didn't), and how far
    };

    static bool OneWay(uint8_t h) { return h == 1 || h == 2 || h == 4 || h == 8; }
    static bool Digital(const RawPad& p) {
        for (uint8_t b : p.buttons)
            if (b) return true;
        for (uint8_t h : p.hats)
            if (h) return true;
        return false;
    }
    bool Moved(const RawPad& p, int by) const {
        for (size_t i = 0; i < p.axes.size(); i++)
            if (std::abs(p.axes[i] - rest_[i]) > by) return true;
        return false;
    }
    // an axis that stays put away from its rest for a second, with nothing pressed: that is its rest
    void Settle(const RawPad& now, bool pressed, int ms) {
        bool still = !pressed && last_.size() == now.axes.size();
        for (size_t i = 0; still && i < now.axes.size(); i++) still = std::abs(now.axes[i] - last_[i]) < 1500;
        if (!still) last_ = now.axes, still_ = 0;
        else if ((still_ += ms) > 1000) rest_ = now.axes;
    }
    Bind Choose(Want want) const {
        Bind b;
        int axis = -1, far = 0;
        for (size_t i = 0; i < rest_.size(); i++) {
            const int d = seen_.first[i] > 0 ? seen_.high[i] - rest_[i] : seen_.first[i] < 0 ? rest_[i] - seen_.low[i] : 0;
            if (d > far) far = d, axis = int(i);
        }
        if (axis >= 0 && (want != Want::Button || (seen_.button < 0 && seen_.hat < 0))) {
            b.kind = Bind::Kind::Axis, b.index = axis, b.sign = seen_.first[size_t(axis)];
            b.full = want == Want::Stick || std::abs(rest_[size_t(axis)]) > 20000;
        } else if (want == Want::Stick) {
            return b;
        } else if (seen_.button >= 0) {
            b.kind = Bind::Kind::Button, b.index = seen_.button;
        } else if (seen_.hat >= 0) {
            b.kind = Bind::Kind::Hat, b.index = seen_.hat, b.mask = seen_.mask;
        }
        return b;
    }

    std::vector<int> rest_, last_;
    Seen seen_;
    bool armed_ = false;
    int still_ = 0, calm_ = 0;
};

// what a setup asks for, in order. The names are SDL's; the game's Black and White are the shoulder buttons.
struct SetupStep {
    const char* sdl;
    Want want;
    const char* ask;    // "Press A"
    const char* where;  // where it is on most controllers
};
constexpr SetupStep kSetupSteps[] = {
    {"a", Want::Button, "Press A", "The bottom one of the four face buttons."},
    {"b", Want::Button, "Press B", "The right one of the four face buttons."},
    {"x", Want::Button, "Press X", "The left one of the four face buttons."},
    {"y", Want::Button, "Press Y", "The top one of the four face buttons."},
    {"dpup", Want::Button, "Press up on the D-pad", "The cross, not the stick."},
    {"dpdown", Want::Button, "Press down on the D-pad", "The cross, not the stick."},
    {"dpleft", Want::Button, "Press left on the D-pad", "The cross, not the stick."},
    {"dpright", Want::Button, "Press right on the D-pad", "The cross, not the stick."},
    {"start", Want::Button, "Press Start", "The right one of the two small buttons in the middle."},
    {"back", Want::Button, "Press Back", "The left one of the two small buttons in the middle."},
    {"leftx", Want::Stick, "Push the left stick right", "All the way, then let go."},
    {"lefty", Want::Stick, "Pull the left stick down", "All the way, then let go."},
    {"rightx", Want::Stick, "Push the right stick right", "All the way, then let go."},
    {"righty", Want::Stick, "Pull the right stick down", "All the way, then let go."},
    {"lefttrigger", Want::Trigger, "Pull the left trigger", "The lower one on the left shoulder. All the way, then let go."},
    {"righttrigger", Want::Trigger, "Pull the right trigger", "The lower one on the right shoulder. All the way, then let go."},
    {"leftshoulder", Want::Button, "Press the left shoulder button", "The upper one on the left. White in the game."},
    {"rightshoulder", Want::Button, "Press the right shoulder button", "The upper one on the right. Black in the game."},
    {"leftstick", Want::Button, "Click the left stick", "Press the stick itself in."},
    {"rightstick", Want::Button, "Click the right stick", "Press the stick itself in."},
};
constexpr int kSetupStepCount = int(sizeof kSetupSteps / sizeof kSetupSteps[0]);

// a line of gamecontrollerdb.txt: binds in kSetupSteps' order, the skipped ones None
inline std::string MappingLine(const std::string& guid, std::string name, const std::vector<Bind>& binds, const std::string& platform) {
    for (char& ch : name)
        if (ch == ',' || ch == '\n' || ch == '\r') ch = ' ';
    std::string line = guid + "," + (name.empty() ? "Controller" : name) + ",";
    for (size_t i = 0; i < binds.size() && i < size_t(kSetupStepCount); i++)
        if (binds[i].kind != Bind::Kind::None) line += std::string(kSetupSteps[i].sdl) + ":" + binds[i].Text() + ",";
    return line + "platform:" + platform + ",";
}

// whether a line of the file maps this controller on this platform (a line without a platform is for all)
inline bool MapsPad(const std::string& line, const std::string& guid, const std::string& platform) {
    if (line.compare(0, guid.size() + 1, guid + ",") != 0) return false;
    const size_t at = line.find("platform:");
    return at == std::string::npos || line.compare(at + 9, platform.size() + 1, platform + ",") == 0 || line.substr(at + 9) == platform;
}

// the file with this controller's line replaced, or added at the end; every other line stays as it is
inline std::string WithMapping(const std::string& file, const std::string& line, const std::string& guid, const std::string& platform) {
    std::string out;
    for (size_t at = 0; at < file.size();) {
        size_t end = file.find('\n', at);
        if (end == std::string::npos) end = file.size();
        std::string l = file.substr(at, end - at);
        at = end + 1;
        std::string bare = l;
        if (!bare.empty() && bare.back() == '\r') bare.pop_back();
        if (!MapsPad(bare, guid, platform)) out += l + "\n";
    }
    return out + line + "\n";
}

}  // namespace input
