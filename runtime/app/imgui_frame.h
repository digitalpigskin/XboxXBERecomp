// ImGui::NewFrame for the SDK's windows (the launcher, the first start's build window, the in-game overlay), with a
// guard for an ImGui 1.91.9 fault: a pad's X (ImGui's nav menu button) starts window switching and leaves its layer
// toggle set with no keyboard key behind it. A key pressed later then asks for the release of ImGuiKey_None, which
// fails an assertion inside NewFrame (the program aborts). Nothing here uses ImGui's window switching or menu layer,
// so a toggle with no key is dropped before each frame.
#pragma once

#include <imgui.h>
#include <imgui_internal.h>

namespace app {

inline void ImGuiNewFrame() {
    if (ImGuiContext* g = ImGui::GetCurrentContext(); g && g->NavWindowingToggleKey == ImGuiKey_None)
        g->NavWindowingToggleLayer = false;
    ImGui::NewFrame();
}

}  // namespace app
