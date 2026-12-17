// mgsv_gz - ReXGlue Recompiled Project

#include "generated/default/mgsv_gz_init.h"

#include "mgsv_gz_app.h"

// Test runs (MGSV_HIDDEN=1) start as a background app: no Dock icon, never activated, so they
// never take focus from the user's apps. Set before SDL initialises.
static const bool g_background_hint = [] {
  if (const char* h = std::getenv("MGSV_HIDDEN"); h && *h == '1') SDL_SetHint(SDL_HINT_MAC_BACKGROUND_APP, "1");
  return true;
}();

REX_DEFINE_APP(mgsv_gz, MgsvGzApp::Create)
