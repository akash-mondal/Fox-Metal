// mgsv - GPU fence wake-up. The earlier port hooked its own fence-wait loop; Ground Zeroes keeps the
// SDK's default wait for now, so nothing needs waking.
#include "gpu_fence_wait.h"

namespace mgsv {
void FenceWritten() {}
}  // namespace mgsv
