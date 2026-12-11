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
// Without it (the Win32 host has no SDL event loop) Poll pumps the queue itself.
void Init(bool host_pumps_events = false);
// window thread: SDL_EVENT_GAMEPAD_ADDED / SDL_EVENT_GAMEPAD_REMOVED and the event's gdevice.which
void OnDeviceEvent(uint32_t type, uint32_t which);
// the controller on that port, then GameInfo::pad
Pad Poll(int port);
void Rumble(int port, uint16_t left, uint16_t right);

}  // namespace input
