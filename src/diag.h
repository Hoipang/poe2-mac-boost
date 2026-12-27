// Diagnostics for bug reports (diag.m): what Mac, GPU, displays, game version and settings boost ran with, how the
// game ran (fps, GPU time, GPU errors, how often each part acted), and changes that matter (thermal state, Low Power
// Mode, displays, the game's graphics settings). All of it goes to the log; nothing leaves the Mac.
#pragma once
#include <stdatomic.h>
#include <stdbool.h>
#include "settings.h"
#import <Metal/Metal.h>

// How often each part acted, for the health lines. Incremented by the parts, relaxed.
extern _Atomic unsigned long diag_small_passes;         // small passes run as compute (passes.m)
extern _Atomic unsigned long diag_merged_passes;        // render passes continued instead of started (passes.m)
extern _Atomic unsigned long diag_concurrent_encoders;  // the game's compute encoders made concurrent (compute.m)
static inline void diag_count(_Atomic unsigned long *c) { atomic_fetch_add_explicit(c, 1, memory_order_relaxed); }

// Call on the main queue after launch, enabled or not: logs the Mac, GPU, displays, game version and settings, and
// boost's switches, and starts watching for changes. With on (boost enabled), also logs a health line every 5 minutes
// and a session summary at exit; the counts come from diag_install's hooks.
void diag_start(boost_settings_t s, bool on);

// Call from boost_metal_start before any other command-buffer hook, so the others wrap these: counts GPU time and GPU
// errors per command buffer, and frames (drawables presented).
void diag_install(Class cb_class, id<MTLDevice> dev);
