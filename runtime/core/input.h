#pragma once
#include <cstdint>

namespace input {

// the console controller's report, analog buttons are 0-255
struct Pad {
    bool connected = false;
    uint16_t buttons = 0;  // dpad up/down/left/right, start, back, left thumb, right thumb
    uint8_t analog[8] = {};  // A B X Y black white left trigger right trigger
    int16_t lx = 0, ly = 0, rx = 0, ry = 0;
};

// window thread, before boot. host_pumps_events: the host's window loop alone pumps and drains SDL's
// event queue and passes controller plug events to OnDeviceEvent; Poll then only refreshes pad state.
// Without it (a host with no SDL event loop) Poll pumps the queue itself.
void Init(bool host_pumps_events = false);
// window thread: SDL_EVENT_GAMEPAD_ADDED / _REMOVED and SDL_EVENT_JOYSTICK_ADDED (to name an unmapped
// joystick), with the event's gdevice.which
void OnDeviceEvent(uint32_t type, uint32_t which);
// the controller on that port, then GameInfo::pad; at rest while withheld (Withhold)
Pad Poll(int port);
Pad PollPad(int port);  // the same, never withheld
void Rumble(int port, uint16_t left, uint16_t right);
// the in-game panel: while withheld the game reads every pad at rest; after, each pad stays at rest until all of its
// buttons and sticks are let go, so the press that closed the panel doesn't reach the game
void Withhold(bool withhold);
// Testing (XBE_TEST_PADS, XBE_TEST_PADS_SCRIPT, XBE_TEST_PADS_CMD): virtual pads for the launcher, which runs
// before Init with its own gamepad subsystem. Start after that subsystem is up, tick once a frame, stop before
// it shuts down; Init attaches them again for the game. Without XBE_TEST_PADS all three do nothing.
void StartTestPads();
void TickTestPads();
void StopTestPads();

}  // namespace input
