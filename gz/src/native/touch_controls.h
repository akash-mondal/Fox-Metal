// On-screen gamepad for touch screens (Android): a synthetic input device the SDK merges into
// guest user 0, and its overlay, drawn with the native renderer's ImGui pass.
#pragma once

#include <memory>

struct ImDrawList;

namespace rex::input {
class InputDriver;
}

namespace mgsv::native::touch {

// The touch device; added to the SDK's input system in MgsvGzApp::OnPreSetup.
std::unique_ptr<rex::input::InputDriver> CreateDriver();

// Whether the overlay is shown (cvar mgsv_touch_controls, hidden while a real pad is connected).
bool Visible();

// The lower edge, in pixels of a screen h high, of the overlay's Menu button (it stays on screen
// while the settings menu is open); 0 while the overlay is hidden.
float MenuButtonBottom(float h);

// Debug command "pad <hex buttons> <ms>": hold these XInput buttons for ms (needs the overlay on).
void DebugPress(uint32_t buttons, int ms);  // bit 16: left trigger (aim)

// Draws the controls into the overlay (swap chain size w x h pixels).
void Draw(ImDrawList* list, float w, float h);

}  // namespace mgsv::native::touch
