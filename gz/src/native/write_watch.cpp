// mgsv - guest physical page write tracking (see write_watch.h). macOS and iOS give no cheap way to
// ask which pages were written (no userfaultfd), so tracking is off and the texture and buffer
// caches hash their guest bytes instead; these are the calls they make.

#include "write_watch.h"

namespace mgsv::native::write_watch {

bool Enabled() { return false; }
void Harvest() {}
uint64_t Watch(uint32_t, uint32_t) { return 0; }
bool Pending(uint32_t, uint32_t) { return false; }
bool Clean(uint32_t, uint32_t, uint64_t) { return false; }
void Touch(uint32_t, uint32_t) {}
Stats TakeStats() { return {}; }

}  // namespace mgsv::native::write_watch
