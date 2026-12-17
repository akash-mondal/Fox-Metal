// mgsv - name the native threads so profilers (Instruments, sample) can tell them apart; the
// renderer's record thread used to show up under the guest D3D thread's name ("XThread...").
#pragma once

#include <pthread.h>
#include <time.h>

namespace mgsv::native {
inline void NameThread(const char* name) {
  pthread_setname_np(name);
}
// CPU time the calling thread has used, in ms (0 where there is no cheap per-thread clock).
inline double ThreadCpuMs() {
  timespec ts{};
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) return 0.0;
  return double(ts.tv_sec) * 1e3 + double(ts.tv_nsec) * 1e-6;
}
}  // namespace mgsv::native
