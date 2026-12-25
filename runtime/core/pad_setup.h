#pragma once
// Controller setup, for the launcher: a controller SDL has no mapping for is set up by pressing each button when
// asked, and the mapping is kept in gamecontrollerdb.txt beside the settings file, where the game reads it too.
// The launcher's thread only.
#include <cstdint>
#include <string>
#include <vector>

#include "core/pad_capture.h"

namespace input {

// gamecontrollerdb.txt, if there is one: at the launcher's start and the game's
void LoadUserMappings();

struct SetupPad {
    uint32_t id = 0;
    std::string name;
    bool mapped = false;  // set up here before (its mapping is in the file); false: it can't be used yet
};
// the controllers plugged in that need setting up, or were set up here and can be again
const std::vector<SetupPad>& SetupPads();

// one setup, from Begin to Done or Cancel
struct PadSetup {
    bool Begin(const SetupPad& pad);
    void Update();  // every frame
    void Skip();
    void Previous();
    void Cancel();
    enum class State { Idle, Asking, Done, Lost, Failed } state = State::Idle;  // Lost: unplugged; Failed: not saved
    std::string name;
    int step = 0;
    std::vector<Bind> binds;
    std::string note;  // why the last press wasn't taken
    bool held = false;  // an input is down: waiting for its release

private:
    void Finish();
    void Close();
    Capture capture_;
    uint64_t last_ = 0;
    uint32_t id_ = 0;
    void* joy_ = nullptr;
};

}  // namespace input
