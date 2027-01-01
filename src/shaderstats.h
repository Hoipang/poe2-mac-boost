// Shader compile diagnostics (shaderstats.m): how long the game's shader libraries, specialised functions and pipelines
// take to build, on which threads and how many at once, to tell whether a stall when new effects appear (Breach,
// Delirium, Ritual) is Metal compiling or the game's own work; and, with compile priority on, the QoS compiles run at.
// Nothing the game gets back changes.
#pragma once
#import <Metal/Metal.h>
#include <stdbool.h>

// Call from boost_metal_early, before any other device hook (shaderid's then wrap these, so its hashing is not timed).
// Swaps every compile method the device and library classes have (timing only, so a missing one is logged and
// skipped), logs "boost: shader stats on (<n> compile methods)" and the Metal shader cache's size, and starts a
// 1-second check that counts the seconds with a lot of compile work; with shader_log (settings.json, off by default)
// it also logs a "boost: shaders burst" line for each of them.
// compile_priority: also run each compile at user-initiated QoS at least (settings.json compile_priority; see
// shaderstats.m), and log "boost: shader compile priority on".
void shaderstats_install(id<MTLDevice> device, bool shader_log, bool compile_priority);

// Logs "boost: shaders <what>: ..." with the compile totals: since the last health line for "health" (and the Metal
// shader cache's size, off the calling thread), the whole session for "session". Nothing if not installed.
void shaderstats_log(const char *what);
